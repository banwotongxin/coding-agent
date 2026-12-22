"""流式与可观测性事件常量定义。"""
from __future__ import annotations

from typing import Callable

EVENT_SESSION_STARTED = "session.started"
EVENT_MESSAGE_DELTA = "message.delta"
EVENT_USAGE = "usage"
EVENT_CONTEXT_BUILT = "context.built"
EVENT_RETRIEVAL_UNAVAILABLE = "retrieval.unavailable"
EVENT_TOOL_STARTED = "tool.started"
EVENT_TOOL_COMPLETED = "tool.completed"

EventCallback = Callable[..., None]
