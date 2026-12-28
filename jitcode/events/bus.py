"""F 模块：线程安全的同步事件总线（I9）。

支持精确与 '*' 通配订阅、取消订阅、有界错误缓冲（输出到 stderr，绝不污染 stdout JSON-RPC），
并提供 as_emit() 兼容旧 emit(event, /, **params) 回调。
"""
from __future__ import annotations

import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable

Handler = Callable[["Event"], None]


@dataclass(frozen=True)
class Event:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {"event": self.name, "ts": self.ts, "params": dict(self.params)}


class EventBus:
    def __init__(self, *, max_errors: int = 100, log_errors: bool = True):
        self._lock = threading.RLock()
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self.errors: deque[tuple[str, Exception]] = deque(maxlen=max(1, int(max_errors)))
        self.log_errors = bool(log_errors)

    def subscribe(self, name: str, handler: Handler) -> Callable[[], None]:
        with self._lock:
            self._handlers[name].append(handler)

        def unsubscribe() -> None:
            with self._lock:
                handlers = self._handlers.get(name)
                if handlers and handler in handlers:
                    handlers.remove(handler)

        return unsubscribe

    def publish(self, name: str, /, **params: Any) -> Event:
        event = Event(name=name, params=params)
        with self._lock:
            targets = list(self._handlers.get(name, ())) + list(self._handlers.get("*", ()))
        for handler in targets:
            try:
                handler(event)
            except Exception as exc:
                with self._lock:
                    self.errors.append((name, exc))
                if self.log_errors:
                    try:
                        sys.stderr.write(f"[EventBus] 订阅者处理 {name} 异常: {type(exc).__name__}: {exc}\n")
                    except OSError:
                        pass
        return event

    def as_emit(self) -> Callable[..., None]:
        def emit(name: str, /, **params: Any) -> None:
            self.publish(name, **params)

        return emit
