"""A 板块：并发只读子智能体与可选自动审查把关。"""
from __future__ import annotations

import re
import time
import uuid
from typing import Any

from ..runtime import Runtime

MAX_TASK = 8000
MAX_RESULT = 8000

ROLE_PROMPTS: dict[str, str] = {
    "explore": (
        "你是只读探索子智能体，受主智能体委派。快速定位与任务相关的文件、符号和调用关系，"
        "用要点回复结论，并附上 文件:行号 作为证据；不要修改任何内容。"
    ),
    "review": (
        "你是只读审查子智能体，受主智能体委派。检查指定代码或改动中的缺陷、遗漏的边界情况和测试缺口，"
        "按严重程度列出问题，每条附 文件:行号 证据；没有发现问题时明确说明；不要修改任何内容。"
    ),
}

DELEGATE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "delegate",
        "description": (
            "把只读的探索或审查子任务交给全新上下文的子智能体，返回其结论摘要。"
            "子智能体看不到当前对话，task 需写清背景、范围与期望输出。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task": {"type": "string"},
                "role": {"type": "string", "enum": sorted(ROLE_PROMPTS)},
            },
            "required": ["task"],
            "additionalProperties": False,
        },
    },
}

_REJECTION_RE = re.compile(
    r"^(?:[\s*`_#>\-\u2022]*(?:审查(?:结果|结论)?|结论|review(?:\s+verdict)?|verdict)\s*[:：]\s*)?"
    r"[\s*`_#>\-\u2022]*(?:(?:NEEDS_WORK|FAIL|REJECT)\b|(?:需继续|不通过|未通过))",
    re.IGNORECASE,
)


def is_review_rejection(output: str) -> bool:
    """兼容 Markdown 包裹与中文前缀的审查结论解析。"""
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        return bool(_REJECTION_RE.match(stripped))
    return False


def delegate(parent: Any, args: dict[str, Any], emit: Any, parent_task: Any = None, *, share: int = 1) -> dict[str, Any]:
    """运行只读子智能体，返回工具结果字典。"""
    from .loop import Agent, Budget, Task

    if set(args) - {"task", "role"}:
        raise ValueError("delegate 只接受 task 和 role 参数")
    text, role = args.get("task"), args.get("role", "explore")
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TASK:
        raise ValueError(f"task 必须是 1 至 {MAX_TASK} 字符的字符串")
    if role not in ROLE_PROMPTS:
        raise ValueError("role 必须是 " + "/".join(sorted(ROLE_PROMPTS)))

    child_budget = Budget(steps=12, tokens=80_000, seconds=600)
    if parent_task is not None:
        with parent_task.token_lock:
            remaining_tokens = parent_task.budget.tokens - parent_task.tokens
        remaining_seconds = parent_task.budget.seconds - (time.monotonic() - parent_task.start)
        if remaining_tokens <= 0 or remaining_seconds <= 0:
            return {"ok": False, "output": "父任务剩余预算不足，无法启动子智能体", "steps": 0}
        divisor = max(1, int(share))
        allocated_tokens = max(1, remaining_tokens // divisor) if remaining_tokens >= divisor else remaining_tokens
        child_budget = Budget(
            steps=child_budget.steps,
            tokens=min(child_budget.tokens, allocated_tokens),
            seconds=min(child_budget.seconds, remaining_seconds),
        )

    subagent_id = uuid.uuid4().hex[:8]

    def child_emit(event: str, /, **params: Any) -> None:
        if event == "usage":
            emit("usage", **params)
        elif event == "tool.completed":
            emit(
                "subagent.tool",
                subagent_id=subagent_id,
                role=role,
                name=params["name"],
                ok=params["ok"],
            )

    child = Agent(
        parent.root,
        lambda _description: False,
        child_emit,
        model=parent.model,
        store=parent.store,
        learning=False,
        depth=parent.depth + 1,
        max_depth=parent.max_depth,
        budget=child_budget,
        auto_review=False,
    )
    child.cancel = parent.cancel
    task = Task(
        prompt=text.strip(),
        readonly=True,
        previous_summary="",
        runtime=Runtime(parent.root, child.approve, parent.cancel, True),
        budget=child.budget,
        role=role,
        planning=False,
    )
    emit("subagent.started", subagent_id=subagent_id, role=role, task=text.strip()[:200])
    try:
        answer = child.execute(task)
    except Exception as exc:
        if parent.cancel.is_set():
            raise
        emit("subagent.completed", subagent_id=subagent_id, role=role, ok=False)
        return {"ok": False, "output": f"子智能体未完成：{exc}", "steps": len(task.history)}
    emit("subagent.completed", subagent_id=subagent_id, role=role, ok=True)
    if len(answer) > MAX_RESULT:
        answer = answer[:MAX_RESULT] + "\n[子智能体结论已截断]"
    return {"ok": True, "output": answer, "steps": len(task.history)}


def review_before_finish(parent: Any, task: Any, answer: str, emit: Any) -> str | None:
    """可选自动审查：仅在 auto_review 开启、有改动且非已知测试失败时运行。"""
    if (
        not parent.auto_review
        or task.readonly
        or not task.mutated
        or task.tests is False
        or not parent._can_delegate()
        or "review" in task.nudged
    ):
        return None
    if len(task.history) >= task.budget.steps:
        return None
    with task.token_lock:
        if task.tokens >= task.budget.tokens:
            return None
    if time.monotonic() - task.start >= task.budget.seconds:
        return None
    task.nudged.add("review")
    changed = list(task.runtime.changes.keys())[:20]
    changed_desc = str(changed) if changed else "无文件工具记录（可能通过命令修改，请自行检查）"
    review_prompt = (
        f"请独立审查本次任务的改动与验证情况。\n"
        f"原始任务：{task.prompt[:1000]}\n"
        f"已修改文件：{changed_desc}\n"
        f"测试状态：{task.tests}\n"
        f"主智能体结论：{answer[:1500]}\n"
        f"请在第一行输出 PASS（通过）或 NEEDS_WORK（需继续修改），并在后续给出理由与 文件:行号 证据。"
    )
    result = delegate(parent, {"role": "review", "task": review_prompt}, emit, parent_task=task)
    if not result.get("ok"):
        emit("agent.notice", text=f"自动审查已降级放行：{result.get('output', '')}")
        return None
    output = str(result.get("output") or "")
    if is_review_rejection(output):
        return "自动代码审查提出以下需处理的问题，请核查修复或说明原因后再结束：\n" + output[:2000]
    return None
