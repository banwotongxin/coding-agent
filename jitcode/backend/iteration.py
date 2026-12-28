"""F 模块：离线五关门禁自迭代管道（N10）。

标准流程：
1. Filter（数据清洗）：仅纳入 allow_training=True 且具备可信终态或强反馈的运行；排除 cancelled。
2. Attribute（归因统计）：聚合 (status, error_type, error_tool, intent_kind, feedback) 分布。
3. Candidate（候选生成）：注册带版本号的 policy_versions(status='candidate')。
4. Regression Gate（G 基准回归门槛）：成功率不下降、无新增回归、成本/步数未超阈值。
5. Rollout / Rollback（影子 -> 灰度 -> 全量；默认需人工审校晋升；指标劣化一键回滚）。
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

from ..storage.feedback import FeedbackStore
from ..storage.policies import PolicyVersionStore
from ..storage.runs import RunStore


@dataclass(frozen=True)
class GateThresholds:
    min_success_delta: float = 0.0
    max_new_regressions: int = 0
    max_cost_ratio: float = 1.25
    max_step_ratio: float = 1.25


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    reasons: tuple[str, ...]
    metrics: dict[str, Any]


def evaluate_regression_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    thresholds: GateThresholds = GateThresholds(),
) -> GateDecision:
    """对比基线与候选评测指标，决定是否允许进入影子/灰度发布。"""
    reasons: list[str] = []
    b_rate = float(baseline.get("success_rate", 0.0))
    c_rate = float(candidate.get("success_rate", 0.0))
    new_reg = int(candidate.get("new_regressions", 0))
    b_cost = float(baseline.get("avg_cost", 0.0))
    c_cost = float(candidate.get("avg_cost", 0.0))
    b_steps = float(baseline.get("avg_steps", 0.0))
    c_steps = float(candidate.get("avg_steps", 0.0))

    if c_rate - b_rate < thresholds.min_success_delta:
        reasons.append(f"成功率未达门槛（{c_rate:.4f} vs 基线 {b_rate:.4f}）")
    if new_reg > thresholds.max_new_regressions:
        reasons.append(f"存在新增回归（{new_reg} > 允许 {thresholds.max_new_regressions}）")
    if b_cost > 0 and c_cost > b_cost * thresholds.max_cost_ratio:
        reasons.append(f"平均成本超限（{c_cost:.4f} > {b_cost * thresholds.max_cost_ratio:.4f}）")
    if b_steps > 0 and c_steps > b_steps * thresholds.max_step_ratio:
        reasons.append(f"平均步数超限（{c_steps:.2f} > {b_steps * thresholds.max_step_ratio:.2f}）")

    return GateDecision(
        passed=not reasons,
        reasons=tuple(reasons),
        metrics={
            "baseline_success_rate": b_rate,
            "candidate_success_rate": c_rate,
            "success_delta": round(c_rate - b_rate, 4),
            "new_regressions": new_reg,
        },
    )


class IterationPipeline:
    """协调轨迹过滤、归因报告、候选登记、回归门槛与灰度/回滚。"""

    def __init__(
        self,
        runs: RunStore,
        feedback: FeedbackStore,
        policies: PolicyVersionStore,
        *,
        require_manual_promote: bool = True,
    ):
        self.runs = runs
        self.feedback = feedback
        self.policies = policies
        self.require_manual_promote = bool(require_manual_promote)

    def filter_eligible_runs(self, *, limit: int = 500) -> list[dict[str, Any]]:
        """只筛选 allow_training=True、非 cancelled 且具备验证结果或强反馈的运行。"""
        eligible: list[dict[str, Any]] = []
        for run in self.runs.list_runs(limit=limit):
            if not run.get("allow_training"):
                continue
            status = run.get("status")
            if status in ("cancelled", "queued", "running"):
                continue
            fb = self.feedback.list_for_run(run["run_id"])
            has_strong_signal = (
                status == "completed"
                or run.get("verified") is False
                or any(item["kind"] in ("accept", "reject", "undo", "rating") for item in fb)
            )
            if has_strong_signal:
                item = dict(run)
                item["feedback"] = fb
                eligible.append(item)
        return eligible

    def attribute(self, runs: list[dict[str, Any]]) -> dict[str, Any]:
        """对一批运行做结构化故障与反馈归因汇总。"""
        status_counts: Counter[str] = Counter()
        error_types: Counter[str] = Counter()
        error_tools: Counter[str] = Counter()
        feedback_kinds: Counter[str] = Counter()
        for r in runs:
            status_counts[str(r.get("status") or "unknown")] += 1
            if r.get("error_type"):
                error_types[str(r["error_type"])] += 1
            if r.get("error_tool"):
                error_tools[str(r["error_tool"])] += 1
            for f in r.get("feedback") or ():
                feedback_kinds[str(f.get("kind") or "")] += 1
        total = len(runs)
        completed = status_counts.get("completed", 0)
        return {
            "total": total,
            "completed_rate": round(completed / total, 4) if total else 0.0,
            "by_status": dict(status_counts),
            "top_error_types": error_types.most_common(10),
            "top_error_tools": error_tools.most_common(10),
            "feedback_counts": dict(feedback_kinds),
        }

    def propose_candidate(
        self,
        version_id: str,
        *,
        kind: str,
        scope: str = "global",
        artifact_uri: str = "",
        baseline_eval: dict[str, Any],
        candidate_eval: dict[str, Any],
        thresholds: GateThresholds = GateThresholds(),
        created_by: str = "pipeline",
    ) -> tuple[dict[str, Any], GateDecision]:
        decision = evaluate_regression_gate(baseline_eval, candidate_eval, thresholds)
        report = {
            "gate_passed": decision.passed,
            "reasons": list(decision.reasons),
            "metrics": decision.metrics,
        }
        record = self.policies.create(
            version_id,
            kind=kind,
            scope=scope,
            artifact_uri=artifact_uri,
            eval_report=report,
            created_by=created_by,
        )
        if decision.passed and not self.require_manual_promote:
            record = self.policies.transition(version_id, "canary", rollout_pct=10)
        return record, decision

    def promote(self, version_id: str, target_status: str, *, rollout_pct: int | None = None) -> dict[str, Any]:
        record = self.policies.get(version_id)
        if record is None:
            raise KeyError(f"策略版本不存在: {version_id}")
        if target_status in ("canary", "active") and not record["eval_report"].get("gate_passed"):
            raise ValueError("候选版本未通过回归门槛，禁止晋升灰度或全量")
        return self.policies.transition(version_id, target_status, rollout_pct=rollout_pct)

    def rollback(self, kind: str, *, scope: str = "global") -> dict[str, Any] | None:
        return self.policies.rollback_active(kind, scope=scope)
