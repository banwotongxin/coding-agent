"""D1/D3/D4 动作经验库单测：细粒度精准重排、开局零假阳性、安全白名单、GC 与审计。"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from jitcode.learning.action_memory import (
    DEFAULT_MAX_EXPERIENCE_ROWS,
    ActionExperienceStore,
)
from jitcode.learning.audit import (
    REASON_ADVANTAGE_MATCHED,
    REASON_NO_SIMILAR_EPISODE,
    REASON_NON_READONLY_BATCH,
    REASON_POLICY_DISABLED,
    InterventionLog,
    LearningPolicy,
)
from jitcode.learning.features import FEATURE_VERSION, action_base, tokens_to_json
from jitcode.learning import Store
from jitcode.storage.session_store import compute_project_hash

TASK = "修复购物车结算运费错误 checkout_total shipping_fee"
FAIL_OUTPUT = (
    "Traceback (most recent call last):\n"
    '  File "cart.py", line 12, in checkout_total\n'
    "    return subtotal + shipping_fee\n"
    "AssertionError: expected 0 but was 30\n"
)
FAILURE_HISTORY = [{"name": "run_tests", "ok": False, "output": FAIL_OUTPUT, "exit_code": 1}]

CANDIDATES = [
    {"id": "doc", "name": "read_file", "args": {"path": "README.md"}},
    {"id": "target", "name": "read_file", "args": {"path": "cart.py"}},
    {"id": "test", "name": "read_file", "args": {"path": "tests/test_cart.py"}},
]


class StoreFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.store = Store(self.root, ":memory:", policy=LearningPolicy("full"))
        self.mem = self.store.experience

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def seed(
        self,
        signature: str,
        reward: float,
        episode: bytes,
        *,
        task: str = TASK,
        history=None,
    ):
        history = FAILURE_HISTORY if history is None else history
        state, trace = self.mem._context(history)
        self.store.db.execute(
            """INSERT INTO experience
               (project, task, state, trace, action, reward, episode,
                action_base, action_key, feature_version, model_version,
                session_id, step_index)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                self.mem.project,
                tokens_to_json(self.mem._features(task)),
                tokens_to_json(state),
                json.dumps(trace, ensure_ascii=False),
                signature,
                reward,
                episode,
                action_base(signature),
                signature,
                FEATURE_VERSION,
                "test-model",
                "seed-session",
                1,
            ),
        )
        self.store.db.commit()


class RankPrecisionTests(StoreFixture):
    def test_empty_database_preserves_order_and_audits(self):
        ordered = self.store.rank(TASK, FAILURE_HISTORY, [dict(c) for c in CANDIDATES], sid="s1")
        self.assertEqual([c["id"] for c in ordered], ["doc", "target", "test"])
        records = self.store.get_interventions("s1")
        rank_records = [r for r in records if r.stage == "rank"]
        self.assertEqual(len(rank_records), 1)
        self.assertFalse(rank_records[0].intervened)
        self.assertEqual(rank_records[0].reason, REASON_NO_SIMILAR_EPISODE)

    def test_fine_grained_error_target_ranked_first(self):
        # 4 个高相似历史回合：报错源码读取高分，文档/测试读取样本不足或低分。
        self.seed("read_file:error_target", 0.90, b"episode-0001")
        self.seed("read_file:error_target", 0.80, b"episode-0002")
        self.seed("read_file:doc_config", -0.20, b"episode-0003")
        self.seed("read_file:test", 0.10, b"episode-0004")

        original = [dict(c) for c in CANDIDATES]
        ordered = self.store.rank(TASK, FAILURE_HISTORY, original, sid="s2", step=3)

        # 严格排列组合：不增删、不改写候选对象。
        self.assertEqual(sorted(c["id"] for c in ordered), ["doc", "target", "test"])
        target_obj = next(c for c in original if c["id"] == "target")
        self.assertIs(ordered[0], target_obj)
        self.assertEqual([c["id"] for c in ordered][0], "target")
        # 同分候选保持模型原始相对顺序（doc 在 test 前）。
        self.assertEqual([c["id"] for c in ordered][1:], ["doc", "test"])

        record = [r for r in self.store.get_interventions("s2") if r.stage == "rank"][-1]
        self.assertTrue(record.intervened)
        self.assertEqual(record.reason, REASON_ADVANTAGE_MATCHED)
        self.assertEqual(record.matched_episodes, 4)
        self.assertEqual(record.before_order, ("doc", "target", "test"))
        self.assertEqual(record.after_order, ("target", "doc", "test"))
        self.assertIn("read_file:error_target", record.scores)
        self.assertGreater(record.scores["read_file:error_target"], 0.10)

    def test_full_learn_pipeline_ranks_error_target_first(self):
        # 端到端走 learn()：每个成功回合中真正带来高奖励的是报错源码读取，
        # 检索时只有该步骤的 state/trace 与当前局面高相似（同质证据），
        # 分层回退折扣必须保证目标文件仍排在仅能借用基础分的文档/测试之前。
        for i in range(4):
            history = [
                dict(FAILURE_HISTORY[0]),
                {"name": "read_file", "ok": True, "args": {"path": "cart.py"}, "output": "code"},
                {"name": "edit_file", "ok": True, "args": {"path": "cart.py"}, "output": "ok"},
                {"name": "run_tests", "ok": True, "exit_code": 0, "output": "OK", "args": {}},
            ]
            written = self.store.learn(TASK, history, True, sid=f"train-{i}")
            self.assertEqual(written, 4)

        ordered = self.store.rank(TASK, FAILURE_HISTORY, [dict(c) for c in CANDIDATES], sid="pipe")
        self.assertEqual([c["id"] for c in ordered], ["target", "doc", "test"])
        record = [r for r in self.store.get_interventions("pipe") if r.stage == "rank"][-1]
        self.assertTrue(record.intervened)
        self.assertEqual(record.reason, REASON_ADVANTAGE_MATCHED)
        # 直接证据分高于回退折后分。
        self.assertGreater(
            record.scores["read_file:error_target"],
            record.scores["read_file:doc_config"],
        )

    def test_non_readonly_batch_never_reordered(self):
        self.seed("read_file:error_target", 0.95, b"episode-0001")
        mixed = [
            {"id": "r", "name": "read_file", "args": {"path": "cart.py"}},
            {"id": "e", "name": "edit_file", "args": {"path": "cart.py"}},
        ]
        ordered = self.store.rank(TASK, FAILURE_HISTORY, mixed, sid="s3")
        self.assertIs(ordered, mixed)
        record = [r for r in self.store.get_interventions("s3") if r.stage == "rank"][-1]
        self.assertFalse(record.intervened)
        self.assertEqual(record.reason, REASON_NON_READONLY_BATCH)

    def test_all_seven_readonly_tools_whitelisted(self):
        for name in ("list_dir", "search", "read_file", "git_status", "git_diff", "git_log", "git_show"):
            candidates = [
                {"id": f"{name}-a", "name": name, "args": {}},
                {"id": f"{name}-b", "name": name, "args": {}},
            ]
            ordered = self.store.rank(TASK, FAILURE_HISTORY, candidates, sid="s4")
            self.assertEqual(len(ordered), 2)
        reasons = {
            r.reason
            for r in self.store.get_interventions("s4")
            if r.stage == "rank"
        }
        self.assertNotIn(REASON_NON_READONLY_BATCH, reasons)

    def test_invalid_candidates_returned_untouched(self):
        bad = "not-a-list"
        self.assertIs(self.store.rank(TASK, [], bad), bad)
        bad_items = [{"name": "read_file"}, "nope"]
        self.assertIs(self.store.rank(TASK, [], bad_items), bad_items)

    def test_single_candidate_not_ranked(self):
        single = [{"id": "only", "name": "read_file", "args": {"path": "a.py"}}]
        self.assertIs(self.store.rank(TASK, [], single), single)


class NoFalsePositiveTests(StoreFixture):
    def test_unrelated_initial_task_does_not_match(self):
        # 经验库里只有一条毫不相干任务的第 1 步经验（双方 state/trace 均为空）。
        self.store.learn(
            "修复购物车结算运费错误 checkout_total",
            [{"name": "list_dir", "ok": True, "args": {"path": "."}, "output": "cart.py tests"}],
            True,
            sid="old",
        )
        hints = self.store.hints("编写行星轨道模拟动画 planet orbit simulation", [], sid="new")
        self.assertEqual(hints, "")
        ordered = self.store.rank(
            "编写行星轨道模拟动画 planet orbit simulation",
            [],
            [dict(c) for c in CANDIDATES],
            sid="new",
        )
        self.assertEqual([c["id"] for c in ordered], ["doc", "target", "test"])

    def test_hints_are_controlled_language_and_bounded(self):
        self.seed("read_file:error_target", 0.90, b"episode-0001")
        self.seed("read_file:error_target", 0.85, b"episode-0002")
        self.seed("read_file:error_target", 0.80, b"episode-0003")
        self.seed("read_file:error_target", 0.75, b"episode-0004")
        hints = self.store.hints(TASK, FAILURE_HISTORY, sid="h1")
        self.assertTrue(hints.startswith("相似任务经验："))
        self.assertLessEqual(len(hints), 120)
        self.assertIn("读取报错定位源码", hints)
        # 绝不把文件路径/原始报错等不可信文本拼进提示。
        self.assertNotIn("cart.py", hints)
        self.assertNotIn("AssertionError", hints)


class PolicyAndAuditTests(StoreFixture):
    def test_off_policy_blocks_everything_and_writes(self):
        store = Store(self.root, ":memory:", policy=LearningPolicy("off"))
        self.addCleanup(store.close)
        written = store.learn(TASK, [{"name": "x", "ok": True}], True, sid="off")
        self.assertEqual(written, 0)
        self.assertEqual(store.hints(TASK, FAILURE_HISTORY, sid="off"), "")
        candidates = [dict(c) for c in CANDIDATES[:2]]
        self.assertIs(store.rank(TASK, FAILURE_HISTORY, candidates, sid="off"), candidates)
        reasons = {r.reason for r in store.get_interventions("off")}
        self.assertIn(REASON_POLICY_DISABLED, reasons)

    def test_hints_only_disables_rank(self):
        db = self.store.db
        audit = InterventionLog(db)
        mem = ActionExperienceStore(
            self.store.project, db, audit=audit, policy=LearningPolicy("hints_only")
        )
        self.seed("read_file:error_target", 0.9, b"episode-0001")
        self.seed("read_file:error_target", 0.8, b"episode-0002")
        # 换一个绑定 hints_only 策略的同库门面视角：直接用 mem 验证。
        candidates = [dict(c) for c in CANDIDATES]
        ordered = mem.rank(TASK, FAILURE_HISTORY, candidates, sid="ho")
        self.assertIs(ordered, candidates)
        self.assertTrue(any(r.reason == REASON_POLICY_DISABLED for r in audit.list("ho")))
        # hints 通道仍然工作（经验由 full 门面写入同一内存库）。
        hints = mem.hints(TASK, FAILURE_HISTORY, sid="ho")
        self.assertNotEqual(hints, "")

    def test_rank_only_disables_hints(self):
        audit = InterventionLog(self.store.db)
        mem = ActionExperienceStore(
            self.store.project, self.store.db, audit=audit, policy=LearningPolicy("rank_only")
        )
        self.seed("read_file:error_target", 0.9, b"episode-0001")
        self.seed("read_file:error_target", 0.8, b"episode-0002")
        self.assertEqual(mem.hints(TASK, FAILURE_HISTORY, sid="ro"), "")
        candidates = [dict(c) for c in CANDIDATES]
        mem.rank(TASK, FAILURE_HISTORY, candidates, sid="ro")
        self.assertFalse(
            any(r.stage == "rank" and r.reason == REASON_POLICY_DISABLED for r in audit.list("ro"))
        )

    def test_intervention_records_persisted_to_sqlite(self):
        self.store.hints(TASK, [], sid="audit-db")
        rows = self.store.db.execute(
            "SELECT stage, intervened, reason FROM learning_interventions WHERE session_id = ?",
            ("audit-db",),
        ).fetchall()
        self.assertTrue(rows)
        self.assertEqual(rows[0][0], "hints")


class LearnAndGCTests(unittest.TestCase):
    def test_learn_writes_discounted_rewards_and_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = Store(root, ":memory:", policy=LearningPolicy("full"))
            self.addCleanup(store.close)
            history = [
                {"name": "run_tests", "ok": False, "output": FAIL_OUTPUT, "exit_code": 1, "args": {}},
                {"name": "read_file", "ok": True, "args": {"path": "cart.py"}, "output": "code"},
                {"name": "edit_file", "ok": True, "args": {"path": "cart.py"}, "output": "ok"},
            ]
            count = store.learn(TASK, history, True, sid="sess-x", model_version="m-1")
            self.assertEqual(count, 3)
            row = store.db.execute(
                """SELECT action, action_base, feature_version, model_version, session_id,
                          step_index, reward FROM experience ORDER BY step_index LIMIT 1"""
            ).fetchone()
            self.assertEqual(row[0], "run_tests")
            self.assertEqual(row[1], "run_tests")
            self.assertEqual(row[2], FEATURE_VERSION)
            self.assertEqual(row[3], "m-1")
            self.assertEqual(row[4], "sess-x")
            self.assertEqual(row[5], 0)
            self.assertGreaterEqual(row[6], -1.0)
            self.assertLessEqual(row[6], 1.0)

    def test_none_verified_or_empty_history_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp), ":memory:")
            self.addCleanup(store.close)
            self.assertEqual(store.learn(TASK, [{"name": "x"}], None), 0)
            self.assertEqual(store.learn(TASK, [], True), 0)

    def test_sliding_window_gc_keeps_latest_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = compute_project_hash(Path(tmp))
            db = sqlite3.connect(":memory:")
            audit = InterventionLog(db)
            mem = ActionExperienceStore(project, db, audit=audit, max_rows=10)
            for i in range(25):
                db.execute(
                    "INSERT INTO experience (project, episode) VALUES (?, ?)",
                    (project, f"ep-{i}".encode()),
                )
            db.commit()
            mem._garbage_collect()
            count = db.execute("SELECT COUNT(*) FROM experience WHERE project = ?", (project,)).fetchone()[0]
            self.assertEqual(count, 10)
            latest = db.execute(
                "SELECT episode FROM experience WHERE project = ? ORDER BY id DESC LIMIT 1",
                (project,),
            ).fetchone()[0]
            self.assertEqual(latest, b"ep-24")
            db.close()

    def test_default_gc_constant_is_5000(self):
        self.assertEqual(DEFAULT_MAX_EXPERIENCE_ROWS, 5000)


if __name__ == "__main__":
    unittest.main()
