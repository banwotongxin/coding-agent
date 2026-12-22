"""A 板块：自主决策守卫。

- 执行前：连续失败熔断、相同调用死循环熔断。
- 执行后：对无效重复调用给出提示，引导模型换思路。
- 结束前：测试失败、改动未验证、计划未完成时各提醒一次，避免过早结束。
"""
from __future__ import annotations

import json
from collections import Counter

READ_TOOLS = frozenset({'list_dir', 'search', 'read_file'})
MUTATING = frozenset({'edit_file', 'write_file', 'run_command'})
AGENT_TOOLS = frozenset({'update_plan'})  # 不计入预算与执行历史

REPEAT_WARN = 2
REPEAT_STOP = 4
REPEAT_NOTE = '[提示] 该调用与之前的调用参数完全相同且期间工作区未变化，结果不会不同；请换一种思路，或直接回复当前结论。'


def _key(action: dict) -> tuple:
    args = action.get('args')
    try:
        text = json.dumps(args, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        text = repr(args)
    return action['name'], text


class Guard:
    def __init__(self):
        self.seen: Counter = Counter()

    def before(self, batch: list[dict], history: list[dict]) -> None:
        pending: Counter = Counter()
        for action in batch:
            name = action['name']
            if name in AGENT_TOOLS:
                continue
            if len(history) >= 3 and all(h['name'] == name and not h['ok'] for h in history[-3:]):
                raise RuntimeError(f'{name} 连续失败三次，停止重试')
            key = _key(action)
            pending[key] += 1
            if self.seen[key] + pending[key] >= REPEAT_STOP:
                raise RuntimeError(f'{name} 以相同参数重复调用 {REPEAT_STOP} 次，判定陷入循环，停止执行')

    def after(self, action: dict, ok: bool) -> str:
        name = action['name']
        if name in AGENT_TOOLS:
            return ''
        if ok and name in MUTATING:
            # 工作区可能已变化，之前的读取结果不再可信，允许重新读取。
            self.seen.clear()
            return ''
        key = _key(action)
        self.seen[key] += 1
        return REPEAT_NOTE if self.seen[key] >= REPEAT_WARN else ''


def finish_nudge(task) -> str | None:
    """模型准备结束时检查一次性提醒条件，返回需要追加给模型的提示。"""
    tests = task.verifier.tests
    has_steps = len(task.history) < task.budget.steps
    if has_steps and tests is False and 'tests' not in task.nudged:
        task.nudged.add('tests')
        return ('最近一次 run_tests 未通过。请根据失败信息继续修复并重新验证；'
                '若确实无法修复，请说明原因和剩余问题后再结束。')
    if has_steps and not task.readonly and task.mutated and tests is None and 'verify' not in task.nudged:
        task.nudged.add('verify')
        return ('本次任务修改了工作区，但修改后尚未用 run_tests 运行相关测试。'
                '请运行真实的相关测试；若项目确实没有可运行的测试，请说明原因后再结束。')
    if task.plan.open and 'plan' not in task.nudged:
        task.nudged.add('plan')
        titles = '；'.join(item['title'] for item in task.plan.open[:5])
        return (f'计划中仍有未完成项：{titles}。请继续完成，'
                '或用 update_plan 将不再需要的项标记为 skipped 后再结束。')
    return None
