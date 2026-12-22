"""F 板块：线程安全的事件总线。

上层（CLI / RPC / Trace / Cost）订阅事件，下层通过 publish 或 as_emit() 发布事件，
单一订阅者异常不会阻断任务执行或其他订阅者。
"""
from __future__ import annotations

import threading
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

Handler = Callable[['Event'], None]


@dataclass(frozen=True)
class Event:
    name: str
    params: dict[str, Any] = field(default_factory=dict)
    ts: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {'event': self.name, 'ts': self.ts, 'params': dict(self.params)}


class EventBus:
    def __init__(self):
        self._lock = threading.RLock()
        self._handlers: dict[str, list[Handler]] = defaultdict(list)
        self.errors: list[tuple[str, Exception]] = []

    def subscribe(self, name: str, handler: Handler) -> Callable[[], None]:
        """订阅指定事件名或 '*' 通配全部事件，返回取消订阅函数。"""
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
            targets = list(self._handlers.get(name, ())) + list(self._handlers.get('*', ()))
        for handler in targets:
            try:
                handler(event)
            except Exception as exc:  # 订阅者故障不应打断主流程
                with self._lock:
                    self.errors.append((name, exc))
        return event

    def as_emit(self) -> Callable[..., None]:
        """返回兼容旧 emit(event, **params) 签名的回调函数。"""
        def emit(name: str, /, **params: Any) -> None:
            self.publish(name, **params)
        return emit
