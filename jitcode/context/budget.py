"""双账本预算模型：同时约束单次模型窗口（或兼容字符上限）与整个任务的剩余累计 Token 额度。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from ..domain.errors import (
    BudgetConstraintError,
    ContextOverflowError,
    DualBudgetExceededError,
    TaskBudgetExceededError,
)
from ..llm.config import ModelProfile
from ..llm.tokenizer import TokenCounter, count_serialized_chars, create_token_counter
from .models import TaskBudgetSnapshot

COMPAT_CHAR_LIMIT = 60_000


@dataclass(frozen=True)
class ContextBudget:
    """兼容式预算配置对象（可与 ModelProfile 互转）。"""

    window: int | None = None
    max_output: int = 4_096
    margin: int = 1_024
    task_limit: int = 250_000
    char_limit: int = COMPAT_CHAR_LIMIT
    tokenizer_name: str = "auto"
    model_name: str = "gpt-4.1-mini"

    @classmethod
    def from_env(cls) -> "ContextBudget":
        import os

        profile = ModelProfile.from_env()
        raw_task = os.getenv("JITCODE_TASK_TOKEN_LIMIT", "250000").strip()
        try:
            task_lim = int(raw_task) if int(raw_task) > 0 else 250_000
        except ValueError:
            task_lim = 250_000
        return cls(
            window=profile.context_window,
            max_output=profile.max_output_tokens,
            margin=profile.safety_margin_tokens,
            task_limit=task_lim,
            char_limit=profile.compat_char_limit,
            tokenizer_name=profile.tokenizer_name,
            model_name=profile.model_name,
        )

    @classmethod
    def from_profile(cls, profile: ModelProfile, task_limit: int = 250_000) -> "ContextBudget":
        return cls(
            window=profile.context_window,
            max_output=profile.max_output_tokens,
            margin=profile.safety_margin_tokens,
            task_limit=task_limit,
            char_limit=profile.compat_char_limit,
            tokenizer_name=profile.tokenizer_name,
            model_name=profile.model_name,
        )

    @property
    def compatibility_mode(self) -> bool:
        return self.window is None


@dataclass(frozen=True)
class DualLimits:
    """单次构建计算的冻结双账本限额快照。"""

    is_compat_mode: bool
    window_limit: int         # Token 模式下为单次输入 Token 上限；兼容模式下为本地字符上限
    task_token_limit: int     # 任务剩余可用输入 Token 上限（可以为非正数，代表额度已耗尽）
    effective_limit: int      # 主装配循环的目标上限（Token 模式下取 min(window, task)；兼容模式下为字符上限）
    counter: TokenCounter

    @property
    def mode_name(self) -> str:
        if self.is_compat_mode:
            return "character_compatibility"
        if self.counter.mode.startswith("tiktoken:"):
            return "exact_token"
        return "estimated_token"

    def measure_primary(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        if self.is_compat_mode:
            return count_serialized_chars(messages, tools)
        return self.counter.count_request(messages, tools)

    def measure_tokens(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        return self.counter.count_request(messages, tools)

    def fits(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> bool:
        primary = self.measure_primary(messages, tools)
        if primary > self.window_limit:
            return False
        tok = primary if not self.is_compat_mode else self.measure_tokens(messages, tools)
        return tok <= self.task_token_limit


def compute_dual_limits(
    budget: ContextBudget,
    task_snapshot: TaskBudgetSnapshot,
    counter: TokenCounter | None = None,
) -> DualLimits:
    token_counter = counter or create_token_counter(budget.tokenizer_name, budget.model_name)
    raw_task_left = task_snapshot.total_tokens_left - budget.max_output
    if task_snapshot.input_tokens_left is not None:
        task_input_limit = min(raw_task_left, task_snapshot.input_tokens_left)
    else:
        task_input_limit = raw_task_left

    if budget.compatibility_mode:
        return DualLimits(
            is_compat_mode=True,
            window_limit=budget.char_limit,
            task_token_limit=task_input_limit,
            effective_limit=budget.char_limit,
            counter=token_counter,
        )

    assert budget.window is not None
    window_input_limit = budget.window - budget.max_output - budget.margin
    return DualLimits(
        is_compat_mode=False,
        window_limit=window_input_limit,
        task_token_limit=task_input_limit,
        effective_limit=min(window_input_limit, task_input_limit),
        counter=token_counter,
    )


def classify_budget_error(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None,
    limits: DualLimits,
    *,
    detail: str = "必要上下文超出预算约束",
) -> BudgetConstraintError:
    """精确区分单次窗口溢出（ContextOverflowError）、任务总额度不足（TaskBudgetExceededError）与双重超限。"""
    primary_cost = limits.measure_primary(messages, tools)
    token_cost = primary_cost if not limits.is_compat_mode else limits.measure_tokens(messages, tools)

    win_exceeded = primary_cost > limits.window_limit
    task_exceeded = token_cost > limits.task_token_limit
    unit = "chars" if limits.is_compat_mode else "tokens"

    if win_exceeded and task_exceeded:
        return DualBudgetExceededError(
            f"{detail}：同时超出单次窗口 ({primary_cost} > {limits.window_limit} {unit}) "
            f"与任务剩余额度 ({token_cost} > {limits.task_token_limit} tokens)",
            measured=primary_cost,
            window_limit=limits.window_limit,
            task_limit=limits.task_token_limit,
            unit=unit,
        )
    if task_exceeded and not win_exceeded:
        return TaskBudgetExceededError(
            f"{detail}：超出任务剩余输入额度 ({token_cost} > {limits.task_token_limit} tokens)",
            measured=token_cost,
            window_limit=limits.window_limit,
            task_limit=limits.task_token_limit,
            unit="tokens",
        )
    return ContextOverflowError(
        f"{detail}：超出单次{'本地字符上限' if limits.is_compat_mode else '模型窗口'} "
        f"({primary_cost} > {limits.window_limit} {unit})",
        measured=primary_cost,
        window_limit=limits.window_limit,
        task_limit=limits.task_token_limit,
        unit=unit,
    )
