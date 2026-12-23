"""A 板块：README 标准的四态任务结果模型（completed / unverified / blocked / cancelled）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

STATUS_COMPLETED = "completed"
STATUS_UNVERIFIED = "unverified"
STATUS_BLOCKED = "blocked"
STATUS_CANCELLED = "cancelled"

ALL_STATUSES = (STATUS_COMPLETED, STATUS_UNVERIFIED, STATUS_BLOCKED, STATUS_CANCELLED)


@dataclass
class TaskResult:
    """一次 Agent.run() 的结构化结果，同时保存在 agent.last_result 中。"""

    status: str
    verified: bool
    answer: str
    verdict: str
    session_id: str
    steps: int = 0
    tokens: int = 0
    reason: str = ""
    error_type: str = ""
    error_tool: str = ""
    error_step: int | None = None

    def format_reply(self) -> str:
        return f"{self.answer}\n[{self.verdict}]" if self.answer else f"[{self.verdict}]"

    def __str__(self) -> str:
        return self.format_reply()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verified": self.verified,
            "answer": self.answer,
            "verdict": self.verdict,
            "reason": self.reason,
            "session_id": self.session_id,
            "steps": self.steps,
            "tokens": self.tokens,
            "error_type": self.error_type,
            "error_tool": self.error_tool,
            "error_step": self.error_step,
        }


def verdict_for_tests(tests: bool | None) -> tuple[str, bool, str]:
    """根据最近一次测试状态返回 (status, verified, verdict_text)。"""
    if tests is True:
        return STATUS_COMPLETED, True, "测试进程退出码为 0，请核对覆盖范围"
    if tests is False:
        return STATUS_BLOCKED, False, "受阻：最近一次测试未通过"
    return STATUS_UNVERIFIED, False, "未运行有效验证"
