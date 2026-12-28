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
EVENT_PLAN_UPDATED = "plan.updated"
EVENT_AGENT_NOTICE = "agent.notice"
EVENT_TASK_FINISHED = "task.finished"
EVENT_SUBAGENT_STARTED = "subagent.started"
EVENT_SUBAGENT_TOOL = "subagent.tool"
EVENT_SUBAGENT_COMPLETED = "subagent.completed"
EVENT_CLARIFICATION_REQUIRED = "clarification.required"
EVENT_APPROVAL_REQUIRED = "approval.required"
EVENT_TASK_QUEUED = "task.queued"
EVENT_TASK_SUMMARY = "task.summary"

EventCallback = Callable[..., None]
