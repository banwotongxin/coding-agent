"""F 模块存储层测试：多租户隔离、分域迁移、runs 账本、交互挂起唤醒、反馈、策略灰度与任务队列。"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import threading
import time
import unittest
from pathlib import Path

from jitcode.domain.context import compute_scoped_project_hash
from jitcode.storage import BackendStorage, Database, POSTGRES_SCHEMA_SQL


class StorageTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "app"
        self.root.mkdir()
        self.db_path = Path(self._tmp.name) / "memory.sqlite3"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_multi_tenant_isolation_same_path_never_collides(self) -> None:
        self.assertNotEqual(
            compute_scoped_project_hash("/workspace/app", "tenant_a"),
            compute_scoped_project_hash("/workspace/app", "tenant_b"),
        )
        store = BackendStorage(self.root, self.db_path, tenant_id="tenant_a")
        store_b = store.for_tenant("tenant_b")
        try:
            store.sessions.save("s1", {"dialog": ["A 公司机密"], "status": "completed"})
            store_b.sessions.save("s1", {"dialog": ["B 公司任务"], "status": "completed"})
            self.assertEqual(store.sessions.load("s1")["dialog"], ["A 公司机密"])
            self.assertEqual(store_b.sessions.load("s1")["dialog"], ["B 公司任务"])
            self.assertEqual(len(store.sessions.list_sessions()), 1)
            self.assertEqual(store.sessions.list_sessions()[0]["tenant_id"], "tenant_a")
            self.assertTrue(store.sessions.rename("s1", "新标题"))
            self.assertEqual(store.sessions.list_sessions(query="新标题")[0]["session_id"], "s1")
        finally:
            store.close()

    def test_migrates_legacy_sessions_and_uses_domain_versions(self) -> None:
        legacy_hash = compute_scoped_project_hash(self.root, "local")
        conn = sqlite3.connect(str(self.db_path))
        conn.execute(
            "CREATE TABLE sessions (id INTEGER PRIMARY KEY, project TEXT NOT NULL, sid TEXT NOT NULL, data TEXT NOT NULL, UNIQUE(project, sid))"
        )
        conn.execute(
            "INSERT INTO sessions(project, sid, data) VALUES(?, ?, ?)",
            (legacy_hash, "old-1", json.dumps({"dialog": ["旧会话"], "status": "finished"})),
        )
        conn.commit()
        conn.close()

        store = BackendStorage(self.root, self.db_path, tenant_id="local")
        try:
            self.assertEqual(store.database.version("sessions"), 2)
            self.assertEqual(store.database.version("runs"), 1)
            self.assertEqual(store.sessions.load("old-1")["dialog"], ["旧会话"])
            self.assertEqual(store.sessions.list_sessions()[0]["title"], "旧会话")
            backup = store.database.backup(Path(self._tmp.name) / "backup.sqlite3")
            self.assertTrue(backup.exists())
        finally:
            store.close()

    def test_runs_idempotency_lease_reaper_and_stats(self) -> None:
        store = BackendStorage(self.root, self.db_path, tenant_id="t1")
        try:
            store.runs.create({
                "run_id": "r1",
                "session_id": "s1",
                "status": "running",
                "idempotency_key": "idem-1",
                "estimated_cost": 1.25,
                "steps": 4,
                "input_tokens": 1000,
                "output_tokens": 200,
                "lease_expires_at": time.time() - 5,
            })
            self.assertEqual(store.runs.find_by_idempotency_key("idem-1")["run_id"], "r1")
            reaped = store.runs.reap_stale_runs()
            self.assertEqual(reaped, ["r1"])
            r1 = store.runs.get("r1")
            self.assertEqual(r1["status"], "blocked")
            self.assertEqual(r1["error_type"], "worker_lost")

            store.runs.create({
                "run_id": "r2",
                "session_id": "s1",
                "status": "completed",
                "verified": True,
                "estimated_cost": 0.75,
                "steps": 2,
                "input_tokens": 500,
                "output_tokens": 100,
            })
            stats = store.runs.stats()
            self.assertEqual(stats["total"], 2)
            self.assertEqual(stats["success_rate"], 0.5)
            self.assertAlmostEqual(store.runs.spent_since(time.time() - 60), 2.0, places=4)
        finally:
            store.close()

    def test_interaction_store_id_routing_no_drop_and_cancel(self) -> None:
        store = BackendStorage(self.root, self.db_path, tenant_id="t1")
        try:
            store.interactions.create("a1", run_id="r1", kind="approval", payload={"desc": "edit a"})
            store.interactions.create("a2", run_id="r1", kind="clarification", payload={"q": "选哪个？"})

            # 乱序先回 a2 再回 a1，两者都不得丢失。
            store.interactions.respond("a2", {"choice": "opt1"}, responded_by="u1")
            res1: dict = {}

            def wait_a1():
                res1["out"] = store.interactions.wait("a1", threading.Event(), timeout=2.0)

            t = threading.Thread(target=wait_a1)
            t.start()
            time.sleep(0.05)
            store.interactions.respond("a1", {"allow": True}, responded_by="u1")
            t.join(timeout=2.0)
            self.assertEqual(res1["out"], ("responded", {"allow": True}))
            self.assertEqual(store.interactions.get("a2")["response"], {"choice": "opt1"})

            store.interactions.create("a3", run_id="r2", kind="approval", payload={})
            self.assertEqual(store.interactions.cancel_for_run("r2"), 1)
            self.assertEqual(store.interactions.get("a3")["status"], "cancelled")
        finally:
            store.close()

    def test_feedback_policy_rollout_rollback_and_queue(self) -> None:
        store = BackendStorage(self.root, self.db_path, tenant_id="t1")
        try:
            fb = store.feedback.add(run_id="r1", kind="undo", score=-1.0, comment="改错文件")
            self.assertEqual(store.feedback.list_for_run("r1")[0]["id"], fb["id"])

            store.policies.create("p1", kind="prompt", scope="global")
            store.policies.transition("p1", "active")
            store.policies.create("p2", kind="prompt", scope="global", eval_report={"gate_passed": True})
            store.policies.transition("p2", "canary", rollout_pct=20)
            self.assertEqual(store.policies.resolve("prompt", bucket=5)["version_id"], "p2")
            self.assertEqual(store.policies.resolve("prompt", bucket=50)["version_id"], "p1")

            store.policies.transition("p2", "active")
            self.assertEqual(store.policies.resolve("prompt", bucket=90)["version_id"], "p2")
            rolled = store.policies.rollback_active("prompt")
            self.assertEqual(rolled["version_id"], "p1")

            store.queue.enqueue("job1", tenant_id="t1", payload={"x": 1})
            store.queue.enqueue("job2", tenant_id="t1", payload={"x": 2})
            c2 = store.queue.claim_by_id("job2", "w2")
            self.assertEqual(c2["run_id"], "job2")
            self.assertEqual(store.queue.pending_count(), 1)
            self.assertIn("ROW LEVEL SECURITY", POSTGRES_SCHEMA_SQL)
        finally:
            store.close()


if __name__ == "__main__":
    unittest.main()
