"""跨模块端口协议（Ports）：隔离工作区访问与上下文选材策略扩展点。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Protocol, Sequence, runtime_checkable

from .coordinates import FileSnapshot, FileStat, LineSpan


@runtime_checkable
class WorkspaceReaderPort(Protocol):
    """由 runtime 实现，供 codebase 与 context 在授权边界内只读访问工作区。"""

    @property
    def workspace_id(self) -> str: ...

    def list_authorized_files(self) -> Iterable[FileStat]: ...

    def stat_authorized_file(self, rel_path: str) -> FileStat | None: ...

    def read_authorized_file(self, rel_path: str) -> FileSnapshot | None: ...


@dataclass(frozen=True)
class CandidateBlock:
    """进入上下文可选池的统一候选单元（工具轮次、检索代码块、历史摘要、经验提示）。"""

    id: str
    kind: str  # "tool_round" | "retrieved_code" | "omitted_summary" | "session_previous" | "memory_hints"
    priority_tier: int
    freshness_seq: int
    full_content: Any
    compact_content: Any = None
    supports_compact: bool = False
    rel_path: str = ""
    span: LineSpan | None = None
    file_sha256: str = ""
    symbol: str = ""
    rrf_score: float = 0.0
    has_failure: bool = False
    touches_error_location: bool = False
    is_caller_related: bool = False
    call_ids: tuple[str, ...] = ()
    source_tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContextState:
    """固定必要区计量后生成的只读状态特征（仅包含决策前可观测信息）。"""

    workspace_id: str
    error_kind: str
    candidate_symbols: tuple[str, ...]
    limit_tokens: int
    remaining_tokens: int
    optional_budget_ratio: float
    duplicate_source_ratio: float


@dataclass(frozen=True)
class StrategyDecision:
    """策略选择器返回的确定性候选排序结果。"""

    strategy_name: str
    ordered_candidate_ids: tuple[str, ...]
    prefer_compact_first_ids: frozenset[str] = field(default_factory=frozenset)
    fallback_reason: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ContextDecisionTrace:
    """脱敏的上下文决策轨迹（不含代码正文、密钥与用户提示原文），供学习模块按需落库。"""

    state: ContextState
    candidate_ids: tuple[str, ...]
    planned_strategy: str
    applied_strategy: str
    selected_ids: tuple[str, ...]
    representations: dict[str, str]
    omitted_ids: tuple[str, ...]
    measured_cost: int
    limit_cost: int
    counter_mode: str
    fallback_reason: str = ""
    equivalent_to_fixed: bool = True


@runtime_checkable
class ContextStrategyPort(Protocol):
    """上下文选材策略扩展接口。默认由 context 内置策略实现，learning 模块可注入自适应策略。"""

    @property
    def name(self) -> str: ...

    def decide(
        self,
        state: ContextState,
        candidates: Sequence[CandidateBlock],
    ) -> StrategyDecision: ...
