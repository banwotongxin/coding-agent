"""F 模块：双口径费用统计（current_run / lifetime）与三级配额熔断（N8）。"""
from __future__ import annotations

import threading
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .bus import Event, EventBus


class QuotaExceededError(RuntimeError):
    """触发租户日/月额度或平台全局熔断开关时抛出。"""


@dataclass
class _Bucket:
    total_tokens: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    estimated_cost: float = 0.0
    tool_calls: int = 0
    tool_failures: int = 0
    events: Counter = field(default_factory=Counter)
    started_at: float | None = None
    ended_at: float | None = None

    def snapshot(self) -> dict[str, Any]:
        elapsed = None
        if self.started_at is not None:
            end = self.ended_at if self.ended_at is not None else time.time()
            elapsed = round(max(0.0, end - self.started_at), 3)
        return {
            "total_tokens": self.total_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cached_tokens": self.cached_tokens,
            "estimated_cost": round(self.estimated_cost, 6),
            "tool_calls": self.tool_calls,
            "tool_failures": self.tool_failures,
            "elapsed_seconds": elapsed,
            "event_counts": dict(self.events),
        }


class CostTracker:
    """区分 current_run（随 session.started 重置）与 lifetime（进程累计）。"""

    def __init__(
        self,
        *,
        model_name: str = "",
        cost_map: dict[str, dict[str, float]] | None = None,
        cost_input_per_1m: float = 0.0,
        cost_output_per_1m: float = 0.0,
        cost_total_per_1m: float = 0.0,
    ):
        self.model_name = model_name
        self.cost_map = {k: dict(v) for k, v in (cost_map or {}).items()}
        self.cost_input_per_1m = float(cost_input_per_1m)
        self.cost_output_per_1m = float(cost_output_per_1m)
        self.cost_total_per_1m = float(cost_total_per_1m)
        self._lock = threading.Lock()
        self._current = _Bucket()
        self._lifetime = _Bucket()

    def _prices(self, model_name: str = "") -> tuple[float, float, float, float]:
        key = model_name or self.model_name
        entry = self.cost_map.get(key)
        if entry:
            return (
                float(entry.get("input", self.cost_input_per_1m)),
                float(entry.get("output", self.cost_output_per_1m)),
                float(entry.get("cached", 0.0)),
                float(entry.get("total", self.cost_total_per_1m)),
            )
        return (
            self.cost_input_per_1m,
            self.cost_output_per_1m,
            0.0,
            self.cost_total_per_1m,
        )

    def _compute_delta(
        self,
        *,
        tokens: int,
        input_tokens: int,
        output_tokens: int,
        cached_tokens: int,
        model_name: str,
    ) -> float:
        p_in, p_out, p_cached, p_total = self._prices(model_name)
        if input_tokens or output_tokens or cached_tokens:
            cost = (
                input_tokens * p_in
                + output_tokens * p_out
                + cached_tokens * p_cached
            ) / 1_000_000.0
            if cost > 0:
                return cost
        return tokens * p_total / 1_000_000.0

    def attach(self, bus: EventBus):
        return bus.subscribe("*", self.handle)

    def handle(self, event: Event) -> None:
        with self._lock:
            name = event.name
            params = event.params
            if name == "session.started":
                self._current = _Bucket(started_at=event.ts)
                if self._lifetime.started_at is None:
                    self._lifetime.started_at = event.ts
            self._current.events[name] += 1
            self._lifetime.events[name] += 1

            if name in ("task.completed", "task.failed", "task.finished"):
                self._current.ended_at = event.ts
                self._lifetime.ended_at = event.ts
            elif name == "usage":
                tokens = params.get("tokens") if type(params.get("tokens")) is int and params.get("tokens") > 0 else 0
                pt = params.get("input_tokens")
                if pt is None:
                    pt = params.get("prompt_tokens")
                in_tok = pt if type(pt) is int and pt > 0 else 0
                ct = params.get("output_tokens")
                if ct is None:
                    ct = params.get("completion_tokens")
                out_tok = ct if type(ct) is int and ct > 0 else 0
                ch = params.get("cached_tokens")
                cached_tok = ch if type(ch) is int and ch > 0 else 0
                if not tokens and (in_tok or out_tok):
                    tokens = in_tok + out_tok
                model = str(params.get("model") or self.model_name)
                delta = self._compute_delta(
                    tokens=tokens,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cached_tokens=cached_tok,
                    model_name=model,
                )
                for bucket in (self._current, self._lifetime):
                    bucket.total_tokens += tokens
                    bucket.input_tokens += in_tok
                    bucket.output_tokens += out_tok
                    bucket.cached_tokens += cached_tok
                    bucket.estimated_cost += delta
            elif name == "tool.completed":
                for bucket in (self._current, self._lifetime):
                    bucket.tool_calls += 1
                    if not params.get("ok"):
                        bucket.tool_failures += 1

    def current_summary(self) -> dict[str, Any]:
        with self._lock:
            return self._current.snapshot()

    def lifetime_summary(self) -> dict[str, Any]:
        with self._lock:
            return self._lifetime.snapshot()

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "current_run": self._current.snapshot(),
                "lifetime": self._lifetime.snapshot(),
            }


class QuotaGuard:
    """三级配额检查：全局紧急熔断 -> 租户日额度 -> 租户月额度。"""

    def __init__(
        self,
        *,
        max_daily_cost: float = 50.0,
        max_monthly_cost: float = 500.0,
        global_circuit_breaker: bool = False,
    ):
        self.max_daily_cost = float(max_daily_cost)
        self.max_monthly_cost = float(max_monthly_cost)
        self.global_circuit_breaker = bool(global_circuit_breaker)

    def check(self, tenant_id: str, *, daily_spent: float, monthly_spent: float) -> None:
        if self.global_circuit_breaker:
            raise QuotaExceededError("平台全局配额熔断已开启，暂停接收新任务")
        if self.max_daily_cost > 0 and daily_spent >= self.max_daily_cost:
            raise QuotaExceededError(
                f"租户 {tenant_id} 已达日额度上限（{daily_spent:.4f} >= {self.max_daily_cost:.4f}）"
            )
        if self.max_monthly_cost > 0 and monthly_spent >= self.max_monthly_cost:
            raise QuotaExceededError(
                f"租户 {tenant_id} 已达月额度上限（{monthly_spent:.4f} >= {self.max_monthly_cost:.4f}）"
            )
