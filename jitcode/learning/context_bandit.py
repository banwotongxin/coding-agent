"""上下文级 JitRL 插件（属于 learning 学习域，通过 ContextStrategyPort 与 B 模块解耦）。

在学习域维护脱敏决策轨迹与离线配对实验数据，实现项目/模型硬性隔离、非空符号 Jaccard、
同任务重复试验合并、零新增回归检查与 Bootstrap 置信下界筛选。
"""
from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from ..context.strategies import CoverageFirstStrategy, ErrorFirstStrategy, FixedStrategy
from ..domain.ports import (
    CandidateBlock,
    ContextDecisionTrace,
    ContextState,
    ContextStrategyPort,
    StrategyDecision,
)
from .audit import (
    REASON_ADVANTAGE_MATCHED,
    REASON_ONLINE_SWITCH_DISABLED,
    REASON_POLICY_DISABLED,
    REASON_STORE_ERROR,
    STAGE_CONTEXT,
    InterventionLog,
    InterventionRecord,
    LearningPolicy,
)
from .features import nonempty_jaccard
from .reward import context_reward

CANDIDATE_TEMPLATES = ("error_first", "coverage_first")
SIMILARITY_THRESHOLD = 0.70
DEFAULT_K = 20
MIN_EFFECTIVE_N = 5.0
MIN_ADVANTAGE = 0.02
MIN_WIN_RATE = 0.50
BOOTSTRAP_REPEATS = 2000

__all__ = [
    "CANDIDATE_TEMPLATES",
    "ContextExperimentStore",
    "LearnedContextStrategy",
    "TemplateEvaluation",
    "compute_state_similarity",
    "nonempty_jaccard",
    "context_reward",
]


def compute_state_similarity(left: dict[str, Any], right: dict[str, Any]) -> float:
    """按有效可比特征计算状态相似度，对缺失或未知特征移除并做余下权重归一化。"""
    active_scores: list[tuple[float, float]] = []

    l_err = str(left.get("error_kind") or left.get("error_type") or "")
    r_err = str(right.get("error_kind") or right.get("error_type") or "")
    if l_err and l_err != "none" and r_err and r_err != "none":
        active_scores.append((0.35, 1.0 if l_err == r_err else 0.0))

    l_syms = set(left.get("candidate_symbols") or left.get("symbols") or ())
    r_syms = set(right.get("candidate_symbols") or right.get("symbols") or ())
    sym_jac = nonempty_jaccard(l_syms, r_syms)
    if sym_jac is not None:
        active_scores.append((0.25, sym_jac))

    for key, weight in (("optional_budget_ratio", 0.20), ("duplicate_source_ratio", 0.20)):
        fallback_key = "budget_ratio" if key == "optional_budget_ratio" else "repeat_ratio"
        lv = left.get(key, left.get(fallback_key))
        rv = right.get(key, right.get(fallback_key))
        if isinstance(lv, (int, float)) and isinstance(rv, (int, float)):
            diff = min(1.0, abs(float(lv) - float(rv)))
            active_scores.append((weight, 1.0 - diff))

    total_weight = sum(w for w, _ in active_scores)
    if total_weight <= 0:
        return 0.0
    return sum(w * score for w, score in active_scores) / total_weight


@dataclass(frozen=True)
class TemplateEvaluation:
    template: str = "fixed"
    independent_tasks: int = 0
    effective_n: float = 0.0
    advantage: float = 0.0
    reason: str = "default_fixed"


class ContextExperimentStore:
    """存储脱敏上下文决策轨迹、任务验收结果与项目隔离的配对实验收益。"""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS context_decisions (
        id INTEGER PRIMARY KEY,
        task_id TEXT NOT NULL,
        step INTEGER NOT NULL,
        attempt INTEGER NOT NULL DEFAULT 0,
        workspace_id TEXT NOT NULL,
        model_version TEXT NOT NULL,
        feature_version TEXT NOT NULL,
        state_json TEXT NOT NULL,
        candidate_ids_json TEXT NOT NULL,
        planned_strategy TEXT NOT NULL,
        applied_strategy TEXT NOT NULL,
        selected_ids_json TEXT NOT NULL,
        measured_cost INTEGER NOT NULL,
        limit_cost INTEGER NOT NULL,
        counter_mode TEXT NOT NULL,
        fallback_reason TEXT NOT NULL DEFAULT '',
        equivalent_to_fixed INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(task_id, step, attempt)
    );

    CREATE TABLE IF NOT EXISTS context_outcomes (
        task_id TEXT PRIMARY KEY,
        workspace_id TEXT NOT NULL,
        passed INTEGER NOT NULL,
        regression INTEGER,
        input_tokens INTEGER,
        output_tokens INTEGER,
        total_tokens INTEGER,
        reread_count INTEGER NOT NULL DEFAULT 0,
        usage_source TEXT NOT NULL DEFAULT 'unknown',
        summary_json TEXT NOT NULL DEFAULT '{}',
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );

    CREATE TABLE IF NOT EXISTS context_pairs (
        id INTEGER PRIMARY KEY,
        workspace_id TEXT NOT NULL,
        model_version TEXT NOT NULL,
        feature_version TEXT NOT NULL,
        experiment_id TEXT NOT NULL,
        task_group_id TEXT NOT NULL,
        template TEXT NOT NULL,
        repeat_id INTEGER NOT NULL DEFAULT 0,
        state_json TEXT NOT NULL,
        fixed_reward REAL NOT NULL,
        candidate_reward REAL NOT NULL,
        delta REAL NOT NULL,
        has_new_failure INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(workspace_id, experiment_id, task_group_id, template, repeat_id)
    );

    CREATE INDEX IF NOT EXISTS idx_pairs_isolation
        ON context_pairs(workspace_id, model_version, feature_version, template);
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        workspace_id: str = "default",
        model_version: str = "unknown",
        feature_version: str = "v2",
    ):
        if path is None:
            path = Path.home() / ".jitcode" / "context_learning.sqlite3"
        self.path = Path(path)
        if str(path) != ":memory:":
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(self.path))
        else:
            self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.workspace_id = workspace_id
        self.model_version = model_version
        self.feature_version = feature_version
        self.db.executescript(self.SCHEMA)
        self.db.commit()

    def record_trace(
        self,
        *,
        task_id: str,
        step: int,
        trace: ContextDecisionTrace,
        attempt: int = 0,
    ) -> None:
        state_dict = {
            "error_kind": trace.state.error_kind,
            "candidate_symbols": list(trace.state.candidate_symbols),
            "limit_tokens": trace.state.limit_tokens,
            "remaining_tokens": trace.state.remaining_tokens,
            "optional_budget_ratio": trace.state.optional_budget_ratio,
            "duplicate_source_ratio": trace.state.duplicate_source_ratio,
        }
        with self.db:
            self.db.execute(
                """
                INSERT OR REPLACE INTO context_decisions
                    (task_id, step, attempt, workspace_id, model_version, feature_version,
                     state_json, candidate_ids_json, planned_strategy, applied_strategy,
                     selected_ids_json, measured_cost, limit_cost, counter_mode,
                     fallback_reason, equivalent_to_fixed)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    task_id,
                    step,
                    attempt,
                    self.workspace_id,
                    self.model_version,
                    self.feature_version,
                    json.dumps(state_dict, ensure_ascii=False, sort_keys=True),
                    json.dumps(list(trace.candidate_ids)),
                    trace.planned_strategy,
                    trace.applied_strategy,
                    json.dumps(list(trace.selected_ids)),
                    trace.measured_cost,
                    trace.limit_cost,
                    trace.counter_mode,
                    trace.fallback_reason,
                    1 if trace.equivalent_to_fixed else 0,
                ),
            )

    def record_outcome(
        self,
        task_id: str,
        *,
        passed: bool,
        regression: bool | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        total_tokens: int | None = None,
        reread_count: int = 0,
        usage_source: str = "unknown",
        summary: dict[str, Any] | None = None,
    ) -> None:
        with self.db:
            self.db.execute(
                """
                INSERT OR REPLACE INTO context_outcomes
                    (task_id, workspace_id, passed, regression, input_tokens, output_tokens,
                     total_tokens, reread_count, usage_source, summary_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                (
                    task_id,
                    self.workspace_id,
                    int(passed),
                    None if regression is None else int(regression),
                    input_tokens,
                    output_tokens,
                    total_tokens,
                    reread_count,
                    usage_source,
                    json.dumps(summary or {}, ensure_ascii=False, sort_keys=True),
                ),
            )

    def add_pair(
        self,
        *,
        experiment_id: str,
        task_group_id: str,
        template: str,
        state: dict[str, Any],
        fixed_reward: float,
        candidate_reward: float,
        has_new_failure: bool = False,
        repeat_id: int = 0,
    ) -> None:
        if template not in CANDIDATE_TEMPLATES:
            raise ValueError(f"配对实验模板必须是 {CANDIDATE_TEMPLATES} 之一")
        with self.db:
            self.db.execute(
                """
                INSERT OR REPLACE INTO context_pairs
                    (workspace_id, model_version, feature_version, experiment_id, task_group_id,
                     template, repeat_id, state_json, fixed_reward, candidate_reward, delta, has_new_failure)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self.workspace_id,
                    self.model_version,
                    self.feature_version,
                    experiment_id,
                    task_group_id,
                    template,
                    repeat_id,
                    json.dumps(state, ensure_ascii=False, sort_keys=True),
                    fixed_reward,
                    candidate_reward,
                    candidate_reward - fixed_reward,
                    1 if has_new_failure else 0,
                ),
            )

    def record_paired_runs(
        self,
        *,
        experiment_id: str,
        task_group_id: str,
        template: str,
        state: dict[str, Any],
        fixed_outcome: dict[str, Any],
        candidate_outcome: dict[str, Any],
        repeat_id: int = 0,
        task_limit: int | None = None,
        has_new_failure: bool | None = None,
    ) -> dict[str, float]:
        """采集同一任务在 ``fixed`` 与候选策略下的两次运行结果。

        两份 outcome 支持字段：``passed``、``has_new_failure``/``regression``、
        ``used_tokens``/``total_tokens``、``task_limit``、``reread_count``。
        自动按 module-d.md 4.2 的 ``R_ctx`` 公式算分并写入 ``context_pairs``。
        """

        def _reward(outcome: dict[str, Any]) -> float:
            limit = outcome.get("task_limit", task_limit or 0) or 0
            used = outcome.get("used_tokens", outcome.get("total_tokens", 0)) or 0
            new_failure = outcome.get("has_new_failure", outcome.get("regression", False))
            return context_reward(
                passed=bool(outcome.get("passed")),
                has_new_failure=bool(new_failure),
                used_tokens=int(used),
                task_limit=int(limit),
                reread_count=int(outcome.get("reread_count", 0) or 0),
            )

        fixed_reward = _reward(fixed_outcome)
        candidate_reward = _reward(candidate_outcome)
        if has_new_failure is None:
            has_new_failure = bool(
                candidate_outcome.get(
                    "has_new_failure", candidate_outcome.get("regression", False)
                )
            )

        self.add_pair(
            experiment_id=experiment_id,
            task_group_id=task_group_id,
            template=template,
            state=state,
            fixed_reward=fixed_reward,
            candidate_reward=candidate_reward,
            has_new_failure=bool(has_new_failure),
            repeat_id=repeat_id,
        )
        return {
            "fixed_reward": fixed_reward,
            "candidate_reward": candidate_reward,
            "delta": candidate_reward - fixed_reward,
        }

    def _similar_independent_tasks(
        self,
        template: str,
        state_dict: dict[str, Any],
        k: int,
    ) -> list[tuple[float, float, bool]]:
        """硬性隔离 workspace/model/feature，并先按独立 task_group_id 合并重复试验均值。"""
        rows = self.db.execute(
            """
            SELECT task_group_id, state_json, delta, has_new_failure
            FROM context_pairs
            WHERE workspace_id = ? AND model_version = ? AND feature_version = ? AND template = ?
            ORDER BY id DESC LIMIT 2000
            """,
            (self.workspace_id, self.model_version, self.feature_version, template),
        ).fetchall()

        grouped: dict[str, list[tuple[float, float, bool]]] = {}
        for row in rows:
            try:
                past_state = json.loads(row["state_json"])
            except json.JSONDecodeError:
                continue
            sim = compute_state_similarity(state_dict, past_state)
            if sim >= SIMILARITY_THRESHOLD:
                grouped.setdefault(row["task_group_id"], []).append(
                    (sim, float(row["delta"]), bool(row["has_new_failure"]))
                )

        aggregated: list[tuple[float, float, bool]] = []
        for entries in grouped.values():
            mean_sim = sum(e[0] for e in entries) / len(entries)
            mean_delta = sum(e[1] for e in entries) / len(entries)
            any_fail = any(e[2] for e in entries)
            aggregated.append((mean_sim, mean_delta, any_fail))

        aggregated.sort(key=lambda item: item[0], reverse=True)
        return aggregated[: max(1, k)]

    @staticmethod
    def _weighted_stats(tasks: Sequence[tuple[float, float, bool]]) -> tuple[float, float, float]:
        if not tasks:
            return 0.0, 0.0, 0.0
        weights = [sim * sim for sim, _, _ in tasks]
        total_w = sum(weights)
        if total_w <= 0:
            return 0.0, 0.0, 0.0
        advantage = sum(w * delta for w, (_, delta, _) in zip(weights, tasks)) / total_w
        effective_n = (total_w * total_w) / sum(w * w for w in weights)
        win_rate = sum(1 for _, delta, _ in tasks if delta > 0) / len(tasks)
        return advantage, effective_n, win_rate

    @staticmethod
    def _bootstrap_ci_lower(
        tasks: Sequence[tuple[float, float, bool]],
        *,
        repeats: int = BOOTSTRAP_REPEATS,
        seed: int = 20261222,
    ) -> float:
        if not tasks:
            return float("-inf")
        rng = random.Random(seed)
        samples: list[float] = []
        n = len(tasks)
        for _ in range(repeats):
            drawn = [tasks[rng.randrange(n)] for _ in range(n)]
            adv, _, _ = ContextExperimentStore._weighted_stats(drawn)
            samples.append(adv)
        samples.sort()
        return samples[int(0.025 * (len(samples) - 1))]

    def evaluate_best_template(
        self,
        state: ContextState,
        *,
        k: int = DEFAULT_K,
    ) -> TemplateEvaluation:
        state_dict = {
            "error_kind": state.error_kind,
            "candidate_symbols": list(state.candidate_symbols),
            "optional_budget_ratio": state.optional_budget_ratio,
            "duplicate_source_ratio": state.duplicate_source_ratio,
        }
        best: TemplateEvaluation | None = None
        last_reason = "no_history"
        # 即使最终回退 fixed，也保留最近一次候选模板的统计量用于审计/可观测。
        last_stats: tuple[int, float, float] = (0, 0.0, 0.0)

        for template in CANDIDATE_TEMPLATES:
            matched = self._similar_independent_tasks(template, state_dict, k)
            if not matched:
                continue
            advantage, effective_n, win_rate = self._weighted_stats(matched)
            last_stats = (len(matched), effective_n, advantage)
            if any(has_fail for _, _, has_fail in matched):
                last_reason = "new_regression_observed"
                continue
            if effective_n < MIN_EFFECTIVE_N:
                last_reason = "effective_sample_size_insufficient"
                continue
            # 第 4 关：收益与胜率双达标（任一不足都回退，原因合并记录）。
            if advantage <= MIN_ADVANTAGE or win_rate <= MIN_WIN_RATE:
                last_reason = "advantage_or_win_rate_insufficient"
                continue
            if self._bootstrap_ci_lower(matched) <= 0.0:
                last_reason = "confidence_interval_includes_zero"
                continue
            cand = TemplateEvaluation(template, len(matched), effective_n, advantage, "accepted")
            if best is None or cand.advantage > best.advantage:
                best = cand

        if best is not None:
            return best
        tasks, effective_n, advantage = last_stats
        return TemplateEvaluation(
            template="fixed",
            independent_tasks=tasks,
            effective_n=effective_n,
            advantage=advantage,
            reason=last_reason,
        )

    def close(self) -> None:
        self.db.close()


class LearnedContextStrategy:
    """实现 domain.ports.ContextStrategyPort，将历史经验策略无缝桥接到 ContextBuilder。

    安全保证：
    - 五重统计门控任一未过都回退 ``fixed`` 并记录 ``fallback_reason``；
    - 策略被 ``LearningPolicy`` 关闭、在线切换未开启或经验库异常时，无感回退 ``fixed``；
    - 每次决策（含回退）都向 ``InterventionLog`` 写入 ``context_strategy`` 审计记录。
    """

    def __init__(
        self,
        store: ContextExperimentStore | None,
        *,
        allow_online_switch: bool = False,
        audit: InterventionLog | None = None,
        policy: LearningPolicy | None = None,
        session_id: str = "",
    ):
        self.store = store
        self.allow_online_switch = allow_online_switch
        self.audit = audit
        self.policy = policy
        self.session_id = session_id
        self._delegates: dict[str, ContextStrategyPort] = {
            "fixed": FixedStrategy(),
            "error_first": ErrorFirstStrategy(),
            "coverage_first": CoverageFirstStrategy(),
        }

    @property
    def name(self) -> str:
        return "jitrl_learned"

    def _audit(
        self,
        *,
        step: int,
        intervened: bool,
        reason: str,
        evaluation: TemplateEvaluation | None = None,
        before: tuple[str, ...] = (),
        after: tuple[str, ...] = (),
    ) -> None:
        if self.audit is None:
            return
        scores = {"advantage": round(evaluation.advantage, 4)} if evaluation is not None else {}
        try:
            self.audit.record(
                InterventionRecord(
                    session_id=self.session_id or "",
                    step=step,
                    stage=STAGE_CONTEXT,
                    intervened=intervened,
                    reason=reason,
                    matched_episodes=evaluation.independent_tasks if evaluation is not None else 0,
                    scores=scores,
                    before_order=tuple(before),
                    after_order=tuple(after),
                )
            )
        except sqlite3.Error:
            # 审计账本损坏/关闭永远不能影响上下文决策主流程。
            pass

    def decide(self, state: ContextState, candidates: Sequence[CandidateBlock]) -> StrategyDecision:
        before = tuple(getattr(c, "id", str(index)) for index, c in enumerate(candidates))

        def fixed_fallback(reason: str, *, evaluation: TemplateEvaluation | None = None) -> StrategyDecision:
            base = self._delegates["fixed"].decide(state, candidates)
            after = base.ordered_candidate_ids
            self._audit(
                step=0,
                intervened=False,
                reason=reason,
                evaluation=evaluation,
                before=before,
                after=after,
            )
            return StrategyDecision(
                strategy_name="fixed",
                ordered_candidate_ids=after,
                fallback_reason=reason,
                metadata=(
                    {
                        "independent_tasks": evaluation.independent_tasks,
                        "effective_n": round(evaluation.effective_n, 3),
                        "advantage": round(evaluation.advantage, 4),
                    }
                    if evaluation is not None
                    else {}
                ),
            )

        if self.policy is not None and not self.policy.context_enabled:
            return fixed_fallback(REASON_POLICY_DISABLED)

        if not self.allow_online_switch or self.store is None:
            return fixed_fallback(REASON_ONLINE_SWITCH_DISABLED)

        try:
            evaluation = self.store.evaluate_best_template(state)
            delegate = self._delegates.get(evaluation.template, self._delegates["fixed"])
            chosen = delegate.decide(state, candidates)
        except (sqlite3.Error, OSError, ValueError, RuntimeError, TypeError):
            # 经验库损坏/锁定/查询异常绝不阻塞主流程，安全回退固定策略。
            return fixed_fallback(REASON_STORE_ERROR)

        accepted = evaluation.reason == "accepted"
        switched = accepted and chosen.strategy_name != "fixed"
        decision = StrategyDecision(
            strategy_name=chosen.strategy_name,
            ordered_candidate_ids=chosen.ordered_candidate_ids,
            prefer_compact_first_ids=chosen.prefer_compact_first_ids,
            fallback_reason="" if accepted else evaluation.reason,
            metadata={
                "independent_tasks": evaluation.independent_tasks,
                "effective_n": round(evaluation.effective_n, 3),
                "advantage": round(evaluation.advantage, 4),
            },
        )
        self._audit(
            step=0,
            intervened=switched,
            reason=REASON_ADVANTAGE_MATCHED if switched else evaluation.reason,
            evaluation=evaluation,
            before=before,
            after=decision.ordered_candidate_ids,
        )
        return decision
