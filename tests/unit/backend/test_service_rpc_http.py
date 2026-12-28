"""F 模块服务层测试：鉴权、TaskService、RPC 1.1、自迭代五关门禁、HTTP REST+SSE。"""
from __future__ import annotations

import io
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from jitcode.agent.status import STATUS_COMPLETED, TaskResult
from jitcode.backend import (
    ApiKeyAuthProvider,
    AuthError,
    GateThresholds,
    IterationPipeline,
    JwtAuthProvider,
    PROTOCOL_VERSION,
    TaskService,
    create_http_server,
    encode_hs256_jwt,
)
from jitcode.config import Settings
from jitcode.domain.context import RequestContext
from jitcode.interfaces.rpc_server import serve
from jitcode.storage import BackendStorage


class _DummyAgent:
    def __init__(self, root: Path, approve: Any, emit: Any, *, store: Any, **_kwargs: Any):
        self.root = root
        self.approve = approve
        self.emit = emit
        self.store = store
        self.cancel = threading.Event()
        self.last_result: TaskResult | None = None

    def change(self, sid: str, revert: bool = False) -> str:
        data = self.store.load(sid)
        return f"revert:{sid}" if revert else f"diff:{len(data.get('changes', {}))}"

    def run(self, prompt: str, sid: str | None = None, readonly: bool = False) -> str:
        sid = sid or "s-dummy"
        self.emit("session.started", session_id=sid)
        self.emit("message.delta", text="working...")
        self.emit("usage", input_tokens=100, output_tokens=50, model="gpt-4.1-mini")
        if "APPROVAL" in prompt:
            allowed = self.approve("批准修改？")
            if not allowed:
                raise InterruptedError("用户拒绝")
        self.store.save(sid, {"dialog": [prompt], "status": STATUS_COMPLETED, "changes": {"a.py": ["1", "2"]}})
        self.last_result = TaskResult(
            status=STATUS_COMPLETED,
            verified=True,
            answer=f"done:{prompt}",
            verdict="测试进程退出码为 0，请核对覆盖范围",
            session_id=sid,
            steps=2,
            tokens=150,
        )
        self.emit("task.finished", **self.last_result.to_dict())
        return self.last_result.format_reply()


class BackendServiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "repo"
        self.root.mkdir()
        self.db_path = Path(self._tmp.name) / "backend.sqlite3"
        self.trace_dir = Path(self._tmp.name) / "traces"

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_auth_providers_api_key_and_jwt(self) -> None:
        api = ApiKeyAuthProvider({"secret-k1": {"tenant_id": "t_acme", "user_id": "u1", "allow_training": True}})
        ctx = api.authenticate({"X-API-Key": "secret-k1", "Idempotency-Key": "ik-1"})
        self.assertEqual((ctx.tenant_id, ctx.user_id, ctx.allow_training, ctx.idempotency_key), ("t_acme", "u1", True, "ik-1"))
        with self.assertRaises(AuthError):
            api.authenticate({"X-API-Key": "wrong"})

        secret = "0123456789abcdef_secret"
        jwt_auth = JwtAuthProvider(secret)
        tok = encode_hs256_jwt({"tenant_id": "t2", "sub": "u2", "exp": time.time() + 60}, secret)
        ctx2 = jwt_auth.authenticate({"Authorization": f"Bearer {tok}"})
        self.assertEqual((ctx2.tenant_id, ctx2.user_id), ("t2", "u2"))
        expired = encode_hs256_jwt({"tenant_id": "t2", "sub": "u2", "exp": time.time() - 5}, secret)
        with self.assertRaises(AuthError):
            jwt_auth.authenticate({"Authorization": f"Bearer {expired}"})

    def test_service_idempotency_unblocked_diff_approval_and_feedback(self) -> None:
        settings = Settings(
            db_path=str(self.db_path),
            trace_enabled=True,
            trace_dir=str(self.trace_dir),
            allow_training=True,
            approval_timeout_seconds=5.0,
        )
        svc = TaskService(self.root, settings=settings, agent_factory=_DummyAgent)
        try:
            ctx = RequestContext(tenant_id="t1", user_id="u1", allow_training=True)
            # 先写一个已存在会话，验证运行中 diff 不会被阻塞。
            svc._tenant_storage(ctx).sessions.save("existing", {"dialog": ["init"], "changes": {"x.py": ["1", "2"]}})

            started = svc.create_task(ctx, "APPROVAL task", session_id="s-appr", idempotency_key="ik-100")
            dup = svc.create_task(ctx, "APPROVAL task", session_id="s-appr", idempotency_key="ik-100")
            self.assertTrue(dup["deduplicated"])
            self.assertEqual(started["run_id"], dup["run_id"])

            # 等待审批产生，并在审批阻塞期间并发查询只读 diff 与 status。
            pending = []
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                pending = svc.list_pending_interactions(ctx, run_id=started["run_id"])
                if pending:
                    break
                time.sleep(0.02)
            self.assertEqual(len(pending), 1)
            self.assertEqual(svc.diff_session(ctx, "existing"), "diff:1")
            self.assertTrue(svc.status(ctx)["busy"])

            svc.respond_interaction(ctx, pending[0]["id"], {"allow": True})
            final = svc.wait_for_run(started["run_id"], timeout=5.0)
            self.assertEqual(final["status"], "completed")
            self.assertTrue(final["verified"])
            self.assertGreater(final["estimated_cost"], 0.0)
            self.assertTrue(final["trace_uri"])

            fb = svc.submit_feedback(ctx, started["run_id"], kind="accept", score=1.0)
            self.assertEqual(fb["kind"], "accept")
            self.assertEqual(svc.run_stats(ctx)["success_rate"], 1.0)
        finally:
            svc.close()

    def test_iteration_pipeline_five_gates(self) -> None:
        store = BackendStorage(self.root, self.db_path, tenant_id="t1")
        try:
            store.runs.create({"run_id": "ok", "session_id": "s", "status": "completed", "verified": True, "allow_training": True})
            store.runs.create({"run_id": "private", "session_id": "s", "status": "completed", "verified": True, "allow_training": False})
            store.runs.create({"run_id": "cancel", "session_id": "s", "status": "cancelled", "verified": False, "allow_training": True})
            store.runs.create({"run_id": "err", "session_id": "s", "status": "blocked", "verified": False, "error_type": "timeout", "error_tool": "run_tests", "allow_training": True})
            store.feedback.add(run_id="err", kind="undo", score=-1.0)

            pipe = IterationPipeline(store.runs, store.feedback, store.policies, require_manual_promote=True)
            eligible = pipe.filter_eligible_runs()
            self.assertEqual({r["run_id"] for r in eligible}, {"ok", "err"})
            attr = pipe.attribute(eligible)
            self.assertEqual(attr["top_error_types"][0], ("timeout", 1))
            self.assertEqual(attr["feedback_counts"], {"undo": 1})

            # 未过门槛的候选禁止晋升
            _, bad_gate = pipe.propose_candidate(
                "v_bad",
                kind="prompt",
                baseline_eval={"success_rate": 0.7, "avg_cost": 1.0, "avg_steps": 5.0},
                candidate_eval={"success_rate": 0.75, "new_regressions": 1, "avg_cost": 1.0, "avg_steps": 5.0},
            )
            self.assertFalse(bad_gate.passed)
            with self.assertRaisesRegex(ValueError, "禁止晋升"):
                pipe.promote("v_bad", "canary", rollout_pct=10)

            # 通过门槛后需手动晋升，并支持一键回滚
            _, good_gate = pipe.propose_candidate(
                "v1",
                kind="prompt",
                baseline_eval={"success_rate": 0.6, "avg_cost": 1.0, "avg_steps": 5.0},
                candidate_eval={"success_rate": 0.8, "new_regressions": 0, "avg_cost": 1.1, "avg_steps": 5.0},
                thresholds=GateThresholds(),
            )
            self.assertTrue(good_gate.passed)
            pipe.promote("v1", "active")
            pipe.propose_candidate(
                "v2",
                kind="prompt",
                baseline_eval={"success_rate": 0.8, "avg_cost": 1.0, "avg_steps": 5.0},
                candidate_eval={"success_rate": 0.9, "new_regressions": 0, "avg_cost": 1.0, "avg_steps": 4.0},
            )
            pipe.promote("v2", "active")
            self.assertEqual(pipe.rollback("prompt")["version_id"], "v1")
        finally:
            store.close()

    def test_rpc_server_v1_and_legacy_compat(self) -> None:
        lines = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "protocol.hello", "params": {"protocol_version": "1.0"}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "task.ping"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "task.start", "params": {"prompt": "hi", "session_id": "s1"}}),
        ]
        out = io.StringIO()
        opts = SimpleNamespace(
            root=self.root, steps=5, readonly=False, no_memory=True,
            db_path=str(self.db_path), trace_dir=None, config=None,
        )
        # 用自定义 stdin 让 worker 有机会跑完再关闭（disconnect_cancels=True）。
        inp = io.StringIO("\n".join(lines) + "\n")
        serve(opts, stdin=inp, stdout=out, agent_factory=_DummyAgent)
        msgs = [json.loads(l) for l in out.getvalue().splitlines() if l.strip()]
        by_id = {m["id"]: m for m in msgs if "id" in m}
        self.assertEqual(by_id[1]["result"]["protocol_version"], PROTOCOL_VERSION)
        self.assertTrue(by_id[1]["result"]["compatible"])
        self.assertTrue(by_id[2]["result"]["pong"])
        self.assertTrue(by_id[3]["result"])

    def test_http_rest_and_sse_server(self) -> None:
        secret = "http_test_secret_123456"
        settings = Settings(db_path=str(self.db_path), allow_training=True)
        svc = TaskService(self.root, settings=settings, agent_factory=_DummyAgent)
        try:
            server = create_http_server("127.0.0.1", 0, svc, auth=JwtAuthProvider(secret))
        except PermissionError:
            svc.close()
            self.skipTest("沙箱禁止绑定本地回环端口")
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        base = f"http://127.0.0.1:{port}"
        tok = encode_hs256_jwt({"tenant_id": "t_http", "sub": "u_http", "exp": time.time() + 60}, secret)
        headers = {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}
        try:
            # 静态前端资源无需鉴权即可加载，且禁止路径穿越。
            with urllib.request.urlopen(f"{base}/", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/html", resp.headers.get("Content-Type", ""))
                self.assertIn("JitCode", resp.read().decode("utf-8"))
            with urllib.request.urlopen(f"{base}/styles.css", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("text/css", resp.headers.get("Content-Type", ""))
            with urllib.request.urlopen(f"{base}/app.js", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                self.assertIn("javascript", resp.headers.get("Content-Type", ""))
            with self.assertRaises(urllib.error.HTTPError) as traversal_err:
                urllib.request.urlopen(f"{base}/../models.py", timeout=3)
            self.assertEqual(traversal_err.exception.code, 401)
            traversal_req = urllib.request.Request(f"{base}/../models.py", headers=headers)
            with self.assertRaises(urllib.error.HTTPError) as traversal_auth_err:
                urllib.request.urlopen(traversal_req, timeout=3)
            self.assertEqual(traversal_auth_err.exception.code, 404)

            with urllib.request.urlopen(f"{base}/v1/health", timeout=3) as resp:
                self.assertTrue(json.loads(resp.read())["ok"])

            with self.assertRaises(urllib.error.HTTPError) as err:
                urllib.request.urlopen(f"{base}/v1/sessions", timeout=3)
            self.assertEqual(err.exception.code, 401)

            req = urllib.request.Request(
                f"{base}/v1/tasks",
                data=json.dumps({"prompt": "http task"}).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 202)
                created = json.loads(resp.read())
            run_id = created["run_id"]

            sse_req = urllib.request.Request(f"{base}/v1/tasks/{run_id}/events", headers=headers)
            with urllib.request.urlopen(sse_req, timeout=5) as resp:
                body = resp.read().decode("utf-8")
            self.assertIn("event: task.completed", body)
            self.assertIn("completed", body)

            with urllib.request.urlopen(f"{base}/v1/metrics", timeout=3) as resp:
                metrics = resp.read().decode("utf-8")
            self.assertIn("jitcode_tokens_total", metrics)
        finally:
            server.shutdown()
            server.server_close()
            svc.close()


if __name__ == "__main__":
    unittest.main()
