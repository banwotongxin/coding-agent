"""F 板块：Token 与费用统计订阅器。"""
from __future__ import annotations

import threading
import time
from collections import Counter

from .bus import Event, EventBus


class CostTracker:
    def __init__(
        self,
        *,
        cost_total_per_1m: float = 0.0,
        cost_input_per_1m: float = 0.0,
        cost_output_per_1m: float = 0.0,
    ):
        self.cost_total_per_1m = float(cost_total_per_1m)
        self.cost_input_per_1m = float(cost_input_per_1m)
        self.cost_output_per_1m = float(cost_output_per_1m)
        self._lock = threading.Lock()
        self.total_tokens = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.tool_calls = 0
        self.tool_failures = 0
        self.events: Counter = Counter()
        self._started_at: float | None = None
        self._ended_at: float | None = None

    def attach(self, bus: EventBus):
        return bus.subscribe('*', self.handle)

    def handle(self, event: Event) -> None:
        with self._lock:
            self.events[event.name] += 1
            params = event.params
            if event.name == 'session.started':
                self._started_at = event.ts
                self._ended_at = None
            elif event.name in ('task.completed', 'task.failed'):
                self._ended_at = event.ts
            elif event.name == 'usage':
                tokens = params.get('tokens')
                if type(tokens) is int and tokens > 0:
                    self.total_tokens += tokens
                pt = params.get('prompt_tokens')
                if type(pt) is int and pt > 0:
                    self.prompt_tokens += pt
                ct = params.get('completion_tokens')
                if type(ct) is int and ct > 0:
                    self.completion_tokens += ct
            elif event.name == 'tool.completed':
                self.tool_calls += 1
                if not params.get('ok'):
                    self.tool_failures += 1

    def estimate_cost(self) -> float:
        with self._lock:
            if self.prompt_tokens or self.completion_tokens:
                cost = (self.prompt_tokens * self.cost_input_per_1m
                        + self.completion_tokens * self.cost_output_per_1m) / 1_000_000
                if cost > 0:
                    return round(cost, 6)
            return round(self.total_tokens * self.cost_total_per_1m / 1_000_000, 6)

    def summary(self) -> dict:
        with self._lock:
            elapsed = None
            if self._started_at is not None:
                end = self._ended_at if self._ended_at is not None else time.time()
                elapsed = round(max(0.0, end - self._started_at), 3)
            data = {
                'total_tokens': self.total_tokens,
                'prompt_tokens': self.prompt_tokens,
                'completion_tokens': self.completion_tokens,
                'tool_calls': self.tool_calls,
                'tool_failures': self.tool_failures,
                'elapsed_seconds': elapsed,
                'event_counts': dict(self.events),
            }
        data['estimated_cost'] = self.estimate_cost()
        return data
