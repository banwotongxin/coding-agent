"""上下文管理领域模型：证据、工具轮次、任务预算快照与装配结果。"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Sequence

from ..codebase.ranker import RetrievedSnippet
from ..domain.coordinates import LineSpan
from ..domain.ports import ContextDecisionTrace, ContextStrategyPort, WorkspaceReaderPort
from ..llm.config import ModelProfile


@dataclass(frozen=True)
class Evidence:
    """带可追溯来源与 1-based 闭区间坐标的结构化线索。"""

    id: str
    source: str
    call_id: str
    kind: str
    text: str
    priority: int = 3
    required: bool = False
    rel_path: str = ""
    span: LineSpan | None = None
    file_sha256: str = ""
    stale: bool = False

    @property
    def path(self) -> str:
        return self.rel_path

    @property
    def lines(self) -> tuple[int, int] | None:
        return self.span.to_tuple() if self.span is not None else None

    @property
    def revision(self) -> str:
        return self.file_sha256

    def with_status(
        self,
        *,
        required: bool | None = None,
        stale: bool | None = None,
    ) -> "Evidence":
        return replace(
            self,
            required=self.required if required is None else required,
            stale=self.stale if stale is None else stale,
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "call_id": self.call_id,
            "kind": self.kind,
            "text": self.text,
            "priority": self.priority,
            "required": self.required,
            "path": self.rel_path,
            "lines": list(self.span.to_tuple()) if self.span is not None else None,
            "revision": self.file_sha256,
            "stale": self.stale,
        }


@dataclass(frozen=True)
class ToolRound:
    """一组完整的助手工具调用及其按声明顺序排列的响应集合。"""

    sequence: int
    assistant_message: dict[str, Any]
    ordered_tool_messages: tuple[dict[str, Any], ...]
    call_ids: tuple[str, ...]
    tool_names: tuple[str, ...]
    has_failure: bool

    def to_messages(self) -> list[dict[str, Any]]:
        return [self.assistant_message, *self.ordered_tool_messages]


@dataclass(frozen=True)
class TaskBudgetSnapshot:
    """编排层在每次请求（含重试）前提供的任务累计预算只读快照。"""

    total_limit_tokens: int = 250_000
    used_tokens: int = 0
    input_tokens_left: int | None = None

    @property
    def total_tokens_left(self) -> int:
        return self.total_limit_tokens - max(0, self.used_tokens)


@dataclass(frozen=True)
class ContextBuildRequest:
    """上下文构建器的标准输入契约。系统指令与不可信参考数据在此显式分离。"""

    rules: str
    mode_instruction: str
    user_prompt: str
    rounds: Sequence[Sequence[dict[str, Any]]] = ()
    tools: Sequence[dict[str, Any]] = ()
    evidence: Sequence[Evidence] = ()
    retrieved_chunks: Sequence[RetrievedSnippet | dict[str, Any]] = ()
    history: Sequence[dict[str, Any]] = ()
    previous_summary: str = ""
    memory_hints: str = ""
    active_constraints: Sequence[str] = ()
    workspace_reader: WorkspaceReaderPort | None = None
    model_profile: ModelProfile | None = None
    task_budget: TaskBudgetSnapshot = field(default_factory=TaskBudgetSnapshot)
    strategy: ContextStrategyPort | str | None = None


@dataclass(frozen=True)
class ContextBuildResult:
    """单次模型请求的上下文视图、审计报告、精确入选 ID 与脱敏决策轨迹。"""

    messages: list[dict[str, Any]]
    report: dict[str, Any]
    selected_ids: list[str]
    decision_trace: ContextDecisionTrace | None = None


# 向后兼容别名
BuildResult = ContextBuildResult
