"""F 模块：带序号与 Last-Event-ID 续传的内存事件流（云端对应 Redis Streams / PG run_events，I9）。"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class StreamEvent:
    seq: int
    name: str
    params: dict[str, Any]
    ts: float

    def to_dict(self) -> dict[str, Any]:
        return {"seq": self.seq, "event": self.name, "ts": self.ts, "params": dict(self.params)}

    def to_sse(self) -> str:
        import json

        payload = json.dumps(self.to_dict(), ensure_ascii=False)
        return f"id: {self.seq}\nevent: {self.name}\ndata: {payload}\n\n"


class RunEventStream:
    """单任务的有序事件环形缓冲，支持 SSE 断线重连（Last-Event-ID）与阻塞等待。"""

    def __init__(self, *, max_events: int = 2000):
        self._cond = threading.Condition()
        self._events: deque[StreamEvent] = deque(maxlen=max(1, int(max_events)))
        self._next_seq = 1
        self._closed = False

    def append(self, name: str, /, **params: Any) -> StreamEvent:
        with self._cond:
            ev = StreamEvent(seq=self._next_seq, name=name, params=dict(params), ts=time.time())
            self._next_seq += 1
            self._events.append(ev)
            self._cond.notify_all()
            return ev

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    def replay(self, after_seq: int = 0) -> list[StreamEvent]:
        with self._cond:
            return [ev for ev in self._events if ev.seq > after_seq]

    def wait_next(self, after_seq: int = 0, timeout: float = 15.0) -> tuple[list[StreamEvent], bool]:
        """返回 (新事件列表, 是否已关闭)。"""
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                items = [ev for ev in self._events if ev.seq > after_seq]
                if items:
                    return items, self._closed
                if self._closed:
                    return [], True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return [], False
                self._cond.wait(timeout=remaining)

    @property
    def closed(self) -> bool:
        with self._cond:
            return self._closed
