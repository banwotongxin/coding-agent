"""A 板块：只读子智能体委派。

主智能体通过 delegate 工具把探索或审查交给全新上下文的子智能体。子智能体只读、无需审批、
预算独立且更小，不能再委派；token 消耗计入主任务预算，取消信号与主任务共享。
"""
from __future__ import annotations

import time

from ..runtime import Runtime
from .prompts import ROLE_PROMPTS

MAX_TASK = 8000
MAX_RESULT = 8000

DELEGATE_TOOL = {
    'type': 'function',
    'function': {
        'name': 'delegate',
        'description': ('把只读的探索或审查子任务交给全新上下文的子智能体，返回其结论摘要。'
                        '子智能体看不到当前对话，task 需写清背景、范围与期望输出。'),
        'parameters': {
            'type': 'object',
            'properties': {
                'task': {'type': 'string'},
                'role': {'type': 'string', 'enum': sorted(ROLE_PROMPTS)},
            },
            'required': ['task'],
            'additionalProperties': False,
        },
    },
}


def delegate(parent, args: dict, emit, parent_task=None) -> dict:
    """在当前线程同步运行子智能体。emit 为父任务的事件函数，用于累计 token。"""
    from .loop import Agent, Budget, Task  # 避免循环导入

    if set(args) - {'task', 'role'}:
        raise ValueError('delegate 只接受 task 和 role 参数')
    text, role = args.get('task'), args.get('role', 'explore')
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_TASK:
        raise ValueError(f'task 必须是 1 至 {MAX_TASK} 字符的字符串')
    if role not in ROLE_PROMPTS:
        raise ValueError('role 必须是 ' + '/'.join(sorted(ROLE_PROMPTS)))

    child_budget = Budget(steps=12, tokens=80000, seconds=600)
    if parent_task is not None:
        remaining_tokens = parent_task.budget.tokens - parent_task.tokens
        remaining_seconds = parent_task.budget.seconds - (time.monotonic() - parent_task.start)
        if remaining_tokens <= 0 or remaining_seconds <= 0:
            return {'ok': False, 'output': '父任务剩余预算不足，无法启动子智能体', 'steps': 0}
        child_budget = Budget(
            steps=child_budget.steps,
            tokens=min(child_budget.tokens, remaining_tokens),
            seconds=min(child_budget.seconds, remaining_seconds),
        )

    def child_emit(event, **params):
        if event == 'usage':
            emit('usage', **params)
        elif event == 'tool.completed':
            parent.emit('subagent.tool', role=role, name=params['name'], ok=params['ok'])
        # 子智能体的流式文本不直接展示，结论通过工具结果返回给主智能体。

    child = Agent(parent.root, lambda _description: False, child_emit,
                  model=parent.model, store=parent.store, learning=False,
                  depth=parent.depth + 1, max_depth=parent.max_depth,
                  budget=child_budget)
    child.cancel = parent.cancel
    task = Task(prompt=text.strip(), readonly=True, previous='',
                runtime=Runtime(parent.root, child.approve, parent.cancel, True),
                budget=child.budget, role=role, planning=False)
    parent.emit('subagent.started', role=role, task=text.strip()[:200])
    try:
        answer = child.execute(task)
    except Exception as exc:
        if parent.cancel.is_set():
            raise
        parent.emit('subagent.completed', role=role, ok=False)
        return {'ok': False, 'output': f'子智能体未完成：{exc}', 'steps': len(task.history)}
    parent.emit('subagent.completed', role=role, ok=True)
    if len(answer) > MAX_RESULT:
        answer = answer[:MAX_RESULT] + '\n[子智能体结论已截断]'
    return {'ok': True, 'output': answer, 'steps': len(task.history)}
