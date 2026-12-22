"""B 模块子包 3：结构化证据提取、双账本预算管理与确定性上下文装配。"""
from ..domain.errors import (
    BudgetConstraintError,
    ContextOverflow,
    ContextOverflowError,
    ContextPairingError,
    ContextProtocolError,
    DualBudgetExceededError,
    RebuildRequired,
    StaleWorkspaceError,
    TaskBudgetExceeded,
    TaskBudgetExceededError,
)
from .budget import COMPAT_CHAR_LIMIT, ContextBudget, DualLimits, classify_budget_error, compute_dual_limits
from .builder import ContextBuilder, build_context
from .extractor import MAX_TOOL_JSON_CHARS, extract_evidence, make_evidence, pack_json, prepare_tool_result
from .models import BuildResult, ContextBuildRequest, ContextBuildResult, Evidence, TaskBudgetSnapshot, ToolRound
from .renderer import build_system_message, render_messages, summarize_omitted_history
from .strategies import (
    BUILTIN_STRATEGY_NAMES,
    CoverageFirstStrategy,
    ErrorFirstStrategy,
    FixedStrategy,
    resolve_strategy,
)
from .tracker import EvidenceTracker, compact_tool_round, filter_fresh_evidence, merge_and_build_candidates

__all__ = [
    "BUILTIN_STRATEGY_NAMES",
    "BuildResult",
    "BudgetConstraintError",
    "COMPAT_CHAR_LIMIT",
    "ContextBudget",
    "ContextBuildRequest",
    "ContextBuildResult",
    "ContextBuilder",
    "ContextOverflow",
    "ContextOverflowError",
    "ContextPairingError",
    "ContextProtocolError",
    "CoverageFirstStrategy",
    "DualBudgetExceededError",
    "DualLimits",
    "ErrorFirstStrategy",
    "Evidence",
    "EvidenceTracker",
    "FixedStrategy",
    "MAX_TOOL_JSON_CHARS",
    "RebuildRequired",
    "StaleWorkspaceError",
    "TaskBudgetExceeded",
    "TaskBudgetExceededError",
    "TaskBudgetSnapshot",
    "ToolRound",
    "build_context",
    "build_system_message",
    "classify_budget_error",
    "compact_tool_round",
    "compute_dual_limits",
    "extract_evidence",
    "filter_fresh_evidence",
    "make_evidence",
    "merge_and_build_candidates",
    "pack_json",
    "prepare_tool_result",
    "render_messages",
    "resolve_strategy",
    "summarize_omitted_history",
]
