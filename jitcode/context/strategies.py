"""内置确定性上下文选材策略（零随机哈希，跨进程字节级可复现）。

所有策略均实现 domain.ports.ContextStrategyPort，可与外部学习策略无缝替换。
"""
from __future__ import annotations

from typing import Sequence

from ..domain.ports import CandidateBlock, ContextState, ContextStrategyPort, StrategyDecision

BUILTIN_STRATEGY_NAMES = frozenset({"fixed", "error_first", "coverage_first"})


def _span_start(block: CandidateBlock) -> int:
    return block.span.start_line if block.span is not None else 0


class FixedStrategy:
    """稳健基准策略：按证据优先级分层 -> 新鲜度倒序 -> 检索融合分 -> 稳定字典序。"""

    @property
    def name(self) -> str:
        return "fixed"

    def decide(self, state: ContextState, candidates: Sequence[CandidateBlock]) -> StrategyDecision:
        ordered = sorted(
            candidates,
            key=lambda c: (
                c.priority_tier,
                -c.freshness_seq,
                -round(c.rrf_score, 8),
                c.rel_path,
                _span_start(c),
                c.id,
            ),
        )
        return StrategyDecision(
            strategy_name=self.name,
            ordered_candidate_ids=tuple(c.id for c in ordered),
        )


class ErrorFirstStrategy:
    """故障定位优先策略：优先排入最新报错位置实现、一跳调用者与失败轮次，再排其余材料。"""

    @property
    def name(self) -> str:
        return "error_first"

    def decide(self, state: ContextState, candidates: Sequence[CandidateBlock]) -> StrategyDecision:
        def sort_key(c: CandidateBlock) -> tuple:
            if c.touches_error_location or c.is_caller_related:
                bucket = 1
            elif c.kind == "tool_round" and c.has_failure:
                bucket = 2
            elif c.kind == "tool_round" and c.priority_tier <= 1:
                bucket = 3
            elif c.kind == "retrieved_code":
                bucket = 4
            elif c.kind == "tool_round":
                bucket = 5
            else:
                bucket = 6
            return (
                bucket,
                -round(c.rrf_score, 8),
                -c.freshness_seq,
                c.rel_path,
                _span_start(c),
                c.id,
            )

        ordered = sorted(candidates, key=sort_key)
        return StrategyDecision(
            strategy_name=self.name,
            ordered_candidate_ids=tuple(c.id for c in ordered),
        )


class CoverageFirstStrategy:
    """跨文件覆盖优先策略：先为每个不同文件选出最高分符号块（保证拓扑广度），再按排名补充其余块与轮次。"""

    @property
    def name(self) -> str:
        return "coverage_first"

    def decide(self, state: ContextState, candidates: Sequence[CandidateBlock]) -> StrategyDecision:
        code_blocks = sorted(
            [c for c in candidates if c.kind == "retrieved_code"],
            key=lambda c: (-round(c.rrf_score, 8), c.rel_path, _span_start(c), c.id),
        )
        seen_files: set[str] = set()
        primary_per_file: list[CandidateBlock] = []
        secondary_code: list[CandidateBlock] = []

        for block in code_blocks:
            key = block.rel_path or block.id
            if key not in seen_files:
                seen_files.add(key)
                primary_per_file.append(block)
            else:
                secondary_code.append(block)

        error_rounds = sorted(
            [c for c in candidates if c.kind == "tool_round" and (c.touches_error_location or c.has_failure)],
            key=lambda c: (-c.freshness_seq, c.id),
        )
        other_rounds = sorted(
            [c for c in candidates if c.kind == "tool_round" and not (c.touches_error_location or c.has_failure)],
            key=lambda c: (-c.freshness_seq, c.id),
        )
        aux_blocks = sorted(
            [c for c in candidates if c.kind not in ("retrieved_code", "tool_round")],
            key=lambda c: (c.priority_tier, -c.freshness_seq, c.id),
        )

        # 若可选预算较紧（占比 < 0.35），指示装配器对次要多文件块优先用紧凑签名/摘要保证覆盖面
        compact_first = (
            frozenset(c.id for c in secondary_code if c.supports_compact)
            if state.optional_budget_ratio < 0.35
            else frozenset()
        )
        final_order = [*primary_per_file, *error_rounds, *secondary_code, *other_rounds, *aux_blocks]
        return StrategyDecision(
            strategy_name=self.name,
            ordered_candidate_ids=tuple(c.id for c in final_order),
            prefer_compact_first_ids=compact_first,
        )


def resolve_strategy(
    requested: ContextStrategyPort | str | None,
    *,
    is_compat_mode: bool = False,
) -> tuple[ContextStrategyPort, str]:
    """解析策略实例；兼容模式下按规范强制固定使用 FixedStrategy 并记录回退原因。"""
    if is_compat_mode:
        if requested is None or requested == "fixed" or (
            isinstance(requested, ContextStrategyPort) and requested.name == "fixed"
        ):
            return FixedStrategy(), ""
        return FixedStrategy(), "compatibility_mode_fixed"

    if isinstance(requested, ContextStrategyPort):
        return requested, ""
    name = (requested or "fixed").strip().lower() if isinstance(requested, str) else "fixed"
    if name == "error_first":
        return ErrorFirstStrategy(), ""
    if name == "coverage_first":
        return CoverageFirstStrategy(), ""
    if name != "fixed":
        return FixedStrategy(), f"unknown_strategy_{name}"
    return FixedStrategy(), ""
