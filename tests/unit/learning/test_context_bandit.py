"""D3 上下文 Bandit 单测：五重门控、配对采集、硬隔离、审计与安全回退。"""
from __future__ import annotations

import sqlite3
import unittest

from jitcode.domain import CandidateBlock, ContextState
from jitcode.learning.audit import (
    REASON_ADVANTAGE_MATCHED,
    REASON_ONLINE_SWITCH_DISABLED,
    REASON_POLICY_DISABLED,
    REASON_STORE_ERROR,
    InterventionLog,
    LearningPolicy,
)
from jitcode.learning.context_bandit import (
    ContextExperimentStore,
    LearnedContextStrategy,
)

STATE_DICT = {
    "error_kind": "test_failure",
    "candidate_symbols": ["checkout_total", "shipping_fee"],
    "optional_budget_ratio": 0.65,
    "duplicate_source_ratio": 0.10,
}


def context_state(workspace_id: str = "ws_a") -> ContextState:
    return ContextState(
        workspace_id=workspace_id,
        error_kind="test_failure",
        candidate_symbols=("checkout_total", "shipping_fee"),
        limit_tokens=10_000,
        remaining_tokens=6_500,
        optional_budget_ratio=0.65,
        duplicate_source_ratio=0.10,
    )


def candidates():
    return [
        CandidateBlock(id="c1", kind="retrieved_code", priority_tier=2, freshness_seq=1, full_content="x"),
        CandidateBlock(
            id="c2",
            kind="retrieved_code",
            priority_tier=1,
            freshness_seq=2,
            full_content="y",
            touches_error_location=True,
        ),
    ]


class FiveGatesTests(unittest.TestCase):
    def setUp(self):
        self.store = ContextExperimentStore(":memory:", workspace_id="ws_a", model_version="m1")

    def tearDown(self):
        self.store.close()

    def _add(self, idx, fixed=0.80, candidate=0.92, fail=False, group=None, template="error_first"):
        self.store.add_pair(
            experiment_id="exp1",
            task_group_id=group or f"task_{idx}",
            template=template,
            state=STATE_DICT,
            fixed_reward=fixed,
            candidate_reward=candidate,
            has_new_failure=fail,
        )

    def test_gate1_no_history(self):
        evaluation = self.store.evaluate_best_template(context_state())
        self.assertEqual(evaluation.reason, "no_history")
        self.assertEqual(evaluation.template, "fixed")

    def test_gate2_effective_sample_size(self):
        for idx in range(3):
            self._add(idx)
        evaluation = self.store.evaluate_best_template(context_state())
        self.assertEqual(evaluation.reason, "effective_sample_size_insufficient")

    def test_gate4_advantage_or_win_rate(self):
        # 7 个独立任务，但优势只有 0.01（<= 0.02），收益/胜率门控不通过。
        for idx in range(7):
            self._add(idx, fixed=0.80, candidate=0.81)
        evaluation = self.store.evaluate_best_template(context_state())
        self.assertEqual(evaluation.reason, "advantage_or_win_rate_insufficient")

    def test_gate5_bootstrap_ci_includes_zero(self):
        # 5 个 +0.10 与 2 个 -0.10：均值 +0.043、胜率 5/7 均过关，
        # 但负样本的 Bootstrap 重采样尾部使 95% 置信下界跨越 0。
        for idx in range(5):
            self._add(idx, fixed=0.80, candidate=0.90)
        self._add(5, fixed=0.90, candidate=0.80)
        self._add(6, fixed=0.90, candidate=0.80)
        evaluation = self.store.evaluate_best_template(context_state())
        self.assertEqual(evaluation.reason, "confidence_interval_includes_zero")

    def test_gate3_regression_veto(self):
        for idx in range(7):
            self._add(idx)
        self._add(99, fixed=0.90, candidate=0.30, fail=True, group="task_reg")
        evaluation = self.store.evaluate_best_template(context_state())
        self.assertEqual(evaluation.reason, "new_regression_observed")

    def test_all_gates_pass_accepts_error_first(self):
        for idx in range(7):
            self._add(idx)
        evaluation = self.store.evaluate_best_template(context_state())
        self.assertEqual(evaluation.reason, "accepted")
        self.assertEqual(evaluation.template, "error_first")
        self.assertGreaterEqual(evaluation.independent_tasks, 7)
        self.assertGreater(evaluation.effective_n, 5.0)
        self.assertGreater(evaluation.advantage, 0.02)

        decision = LearnedContextStrategy(self.store, allow_online_switch=True).decide(
            context_state(), candidates()
        )
        self.assertEqual(decision.strategy_name, "error_first")
        self.assertEqual(decision.ordered_candidate_ids[0], "c2")
        self.assertEqual(decision.fallback_reason, "")

    def test_repeated_groups_merged_as_one_independent_task(self):
        # 同一 task_group 重复 7 次只能算 1 个独立任务，有效样本量仍然不足。
        for repeat in range(7):
            self.store.add_pair(
                experiment_id="exp1",
                task_group_id="same_task",
                template="error_first",
                state=STATE_DICT,
                fixed_reward=0.80,
                candidate_reward=0.92,
                repeat_id=repeat,
            )
        evaluation = self.store.evaluate_best_template(context_state())
        self.assertEqual(evaluation.independent_tasks, 1)
        self.assertEqual(evaluation.reason, "effective_sample_size_insufficient")


class PairedRunsTests(unittest.TestCase):
    def test_record_paired_runs_computes_ctx_reward(self):
        store = ContextExperimentStore(":memory:", workspace_id="ws_a")
        self.addCleanup(store.close)
        result = store.record_paired_runs(
            experiment_id="exp-pair",
            task_group_id="group-1",
            template="coverage_first",
            state=STATE_DICT,
            fixed_outcome={"passed": True, "used_tokens": 80, "task_limit": 100, "reread_count": 1},
            candidate_outcome={"passed": True, "used_tokens": 50, "task_limit": 100},
        )
        self.assertAlmostEqual(result["fixed_reward"], 0.83)
        self.assertAlmostEqual(result["candidate_reward"], 0.925)
        self.assertAlmostEqual(result["delta"], 0.095)
        row = store.db.execute(
            "SELECT fixed_reward, candidate_reward, delta FROM context_pairs WHERE task_group_id = ?",
            ("group-1",),
        ).fetchone()
        self.assertAlmostEqual(row[2], 0.095)


class IsolationTests(unittest.TestCase):
    def test_workspace_model_feature_hard_isolation(self):
        store_a = ContextExperimentStore(":memory:", workspace_id="ws_a", model_version="m1")
        for idx in range(7):
            store_a.add_pair(
                experiment_id="exp1", task_group_id=f"t{idx}", template="error_first",
                state=STATE_DICT, fixed_reward=0.8, candidate_reward=0.92,
            )
        # 不同 workspace 看不到 ws_a 的经验。
        store_b = ContextExperimentStore(":memory:", workspace_id="ws_b", model_version="m1")
        self.assertEqual(store_b.evaluate_best_template(context_state("ws_b")).reason, "no_history")
        store_b.close()

        # 同 workspace 不同 model_version 同样硬隔离。
        store_m2 = ContextExperimentStore(":memory:", workspace_id="ws_a", model_version="m2")
        self.assertEqual(store_m2.evaluate_best_template(context_state()).reason, "no_history")
        store_m2.close()
        store_a.close()


class StrategyGuardAndAuditTests(unittest.TestCase):
    def setUp(self):
        self.store = ContextExperimentStore(":memory:", workspace_id="ws_a", model_version="m1")
        self.audit = InterventionLog(self.store.db)

    def tearDown(self):
        self.store.close()

    def test_switch_disabled_falls_back_and_audits(self):
        strategy = LearnedContextStrategy(
            self.store, allow_online_switch=False, audit=self.audit, session_id="sid-1"
        )
        decision = strategy.decide(context_state(), candidates())
        self.assertEqual(decision.strategy_name, "fixed")
        self.assertEqual(decision.fallback_reason, REASON_ONLINE_SWITCH_DISABLED)
        records = self.audit.list("sid-1")
        self.assertEqual(len(records), 1)
        self.assertFalse(records[0].intervened)
        self.assertEqual(records[0].stage, "context_strategy")

    def test_policy_off_falls_back(self):
        strategy = LearnedContextStrategy(
            self.store,
            allow_online_switch=True,
            audit=self.audit,
            policy=LearningPolicy("off"),
            session_id="sid-2",
        )
        decision = strategy.decide(context_state(), candidates())
        self.assertEqual(decision.fallback_reason, REASON_POLICY_DISABLED)
        self.assertEqual(self.audit.list("sid-2")[0].reason, REASON_POLICY_DISABLED)

    def test_store_error_safe_fallback(self):
        broken = ContextExperimentStore(":memory:", workspace_id="ws_a")
        # 审计账本使用独立连接：经验库关闭后，回退决策的审计记录仍可落库检查。
        audit = InterventionLog(sqlite3.connect(":memory:"))
        broken.db.close()
        strategy = LearnedContextStrategy(
            broken, allow_online_switch=True, audit=audit, session_id="sid-3"
        )
        decision = strategy.decide(context_state(), candidates())
        self.assertEqual(decision.strategy_name, "fixed")
        self.assertEqual(decision.fallback_reason, REASON_STORE_ERROR)
        self.assertEqual(audit.list("sid-3")[0].reason, REASON_STORE_ERROR)

    def test_accepted_switch_audited_as_intervention(self):
        for idx in range(7):
            self.store.add_pair(
                experiment_id="exp1", task_group_id=f"t{idx}", template="error_first",
                state=STATE_DICT, fixed_reward=0.8, candidate_reward=0.92,
            )
        strategy = LearnedContextStrategy(
            self.store, allow_online_switch=True, audit=self.audit, session_id="sid-4"
        )
        decision = strategy.decide(context_state(), candidates())
        self.assertEqual(decision.strategy_name, "error_first")
        record = self.audit.list("sid-4")[-1]
        self.assertTrue(record.intervened)
        self.assertEqual(record.reason, REASON_ADVANTAGE_MATCHED)
        self.assertEqual(record.before_order, ("c1", "c2"))
        self.assertEqual(record.after_order[0], "c2")


if __name__ == "__main__":
    unittest.main()
