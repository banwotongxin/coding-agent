"""A 板块：智能体执行循环。

模型只能提议动作，所有副作用由 Runtime 处理。本模块负责：会话装载与持久化、预算控制、
工具批次调度（互不依赖的读取并行执行）、计划与子智能体等智能体级工具、决策守卫和结束前验收提醒。
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from ..memory import Store
from ..models import Model
from ..runtime import Runtime
from .context import context, pack
from .decision import AGENT_TOOLS, MUTATING, READ_TOOLS, Guard, finish_nudge
from .planner import PLAN_TOOL, Plan
from .prompts import build_system
from .subagent import DELEGATE_TOOL, delegate
from .verifier import Verifier

MAX_PROMPT = 24000
MAX_PARALLEL = 4
RESULT_LIMIT = 12000


@dataclass
class Budget:
    steps: int = 32
    tokens: int = 250000
    seconds: float = 1800


@dataclass
class Task:
    """一次执行的全部可变状态；主任务与子智能体共用。"""
    prompt: str
    readonly: bool
    previous: str
    runtime: Runtime
    budget: Budget
    plan: Plan = field(default_factory=Plan)
    role: str = ''
    planning: bool = True
    history: list = field(default_factory=list)
    rounds: list = field(default_factory=list)
    tokens: int = 0
    start: float = field(default_factory=time.monotonic)
    verifier: Verifier = field(default_factory=Verifier)
    guard: Guard = field(default_factory=Guard)
    nudged: set = field(default_factory=set)
    mutated: bool = False


def _noop():
    pass


class Agent:
    def __init__(self, root, approve, emit, *, model=None, store=None, steps=32, learning=True,
                 depth=0, max_depth=1, budget=None, max_parallel=MAX_PARALLEL,
                 result_limit=RESULT_LIMIT, event_bus=None):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise ValueError('工作区必须是目录')
        self.model = model or Model()
        self.store = store or Store(self.root)
        self.event_bus = event_bus
        self.emit = event_bus.as_emit() if event_bus is not None else emit
        self.approve = approve
        self.cancel = threading.Event()
        self.budget = budget or Budget(steps=steps)
        self.steps = self.budget.steps
        self.learning = learning
        self.depth, self.max_depth = depth, max_depth
        self.max_parallel = max(1, int(max_parallel))
        self.result_limit = max(500, int(result_limit))

    # ---- 会话变更 -------------------------------------------------------
    def change(self, sid, revert=False):
        data = self.store.load(sid)
        rt = Runtime(self.root, self.approve, self.cancel, False)
        rt.changes = data['changes']
        if not revert:
            return rt.diff()
        try:
            return rt.undo()
        finally:
            data['changes'] = rt.changes
            data['dialog'].append('用户请求撤销，重新检查文件状态。')
            self.store.save(sid, data)

    # ---- 会话级入口 -----------------------------------------------------
    def run(self, prompt, sid=None, readonly=False):
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > MAX_PROMPT:
            raise ValueError(f'请输入 1 至 {MAX_PROMPT} 字符的任务')
        data = self.store.load(sid) if sid else {'dialog': [], 'changes': {}}
        sid = sid or uuid.uuid4().hex
        self.emit('session.started', session_id=sid)
        rt = Runtime(self.root, self.approve, self.cancel, readonly)
        rt.changes = data['changes']
        plan = Plan.from_data(data.get('plan'))
        if not plan.open:
            plan = Plan()  # 已完成的计划不带入新任务
        task = Task(prompt=prompt, readonly=readonly, previous=self._previous(data, plan),
                    runtime=rt, budget=self.budget, plan=plan)
        data.pop('verified', None)
        data.update(status='running', history=task.history, dialog=data['dialog'][-7:] + [prompt])

        def save():
            data.update(changes=rt.changes, tokens=task.tokens, plan=task.plan.to_data())
            self.store.save(sid, data)

        save()
        try:
            answer = self.execute(task, save)
            tests = task.verifier.tests
            verdict = task.verifier.verdict()
            data.update(status='finished', verified=bool(tests))
            data['dialog'].append(answer[:4000] + '\n' + verdict)
            if self.learning and task.history and tests is not None:
                self.store.learn(prompt, task.history, tests)
            return answer + '\n[' + verdict + ']'
        except BaseException as exc:
            data.update(status='interrupted', verified=False)
            data['dialog'].append('上次未完成，重新检查工作区：' + str(exc)[:500])
            if self.learning and task.verifier.tests is False:
                self.store.learn(prompt, task.history, False)
            raise
        finally:
            save()

    @staticmethod
    def _previous(data: dict, plan: Plan) -> str:
        previous = '\n'.join(data['dialog'])[-6000:]
        if data.get('status') == 'running':
            previous += '\n上次任务中断，先检查实际状态，不重复执行未知结果的操作。'
        if data.get('history'):
            previous += '\n上次工具摘要：' + pack([(h['name'], h['ok']) for h in data['history'][-12:]])
        if data['changes']:
            previous += '\n会话内修改的文件：' + pack(list(data['changes']))[:2000]
        if plan.open:
            previous += '\n上次计划尚未完成，可继续推进或用 update_plan 调整。'
        return previous

    # ---- 执行循环 -------------------------------------------------------
    def execute(self, task: Task, save=_noop) -> str:
        """运行到模型给出最终回复为止，返回回复文本（不含验收结论）。"""
        def emit(event, **params):
            if event == 'usage':
                task.tokens += params['tokens']
            self.emit(event, **params)

        tools = self._tools(task)
        while True:
            self._check(task)
            hints = self.store.hints(task.prompt, task.history) if self.learning else ''
            system = build_system(readonly=task.readonly, hints=hints, plan=task.plan.render(),
                                  planning=task.planning, delegate=self._can_delegate(), role=task.role)
            request = ('旧对话（仅参考）：\n' + task.previous + '\n当前任务：\n' + task.prompt
                       if task.previous else task.prompt)
            msg = self.model.chat(context(system, request, task.rounds, task.history), tools, emit, self.cancel)
            self._check(task)
            calls = msg.get('tool_calls') or []
            if not calls:
                answer = (msg.get('content') or '').strip()
                if not answer:
                    raise RuntimeError('模型未返回回复或动作')
                nudge = finish_nudge(task)
                if nudge is None:
                    return answer
                task.rounds.append([msg, {'role': 'user', 'content': nudge}])
                self.emit('agent.notice', text=nudge)
                continue
            group = [msg]
            for batch in self._batches(self._candidates(task, calls)):
                group.extend(self._run_batch(task, batch, emit, save))
            task.rounds.append(group)

    def _check(self, task: Task) -> None:
        if self.cancel.is_set():
            raise InterruptedError('任务已取消')
        budget = task.budget
        if (len(task.history) > budget.steps or task.tokens >= budget.tokens
                or time.monotonic() - task.start > budget.seconds):
            raise RuntimeError('任务预算耗尽，请检查差异后继续')

    def _can_delegate(self) -> bool:
        return self.depth < self.max_depth

    def _tools(self, task: Task) -> list[dict]:
        tools = list(task.runtime.tools)
        if task.planning:
            tools.append(PLAN_TOOL)
        if self._can_delegate():
            tools.append(DELEGATE_TOOL)
        return tools

    def _candidates(self, task: Task, calls: list[dict]) -> list[dict]:
        candidates = []
        for call in calls:
            fn = call['function']
            try:
                args = json.loads(fn['arguments'])
            except (TypeError, ValueError):
                args = None
            candidates.append(dict(name=fn['name'], args=args, id=call['id']))
        if self.learning and len(candidates) > 1 and all(c['name'] in READ_TOOLS for c in candidates):
            candidates = self.store.rank(task.prompt, task.history, candidates)
        return candidates

    @staticmethod
    def _batches(candidates: list[dict]) -> list[list[dict]]:
        """连续的只读调用合并为一批并行执行；其余调用按原顺序逐个执行，保证读写先后关系。"""
        batches: list[list[dict]] = []
        for action in candidates:
            if action['name'] in READ_TOOLS and batches and all(a['name'] in READ_TOOLS for a in batches[-1]):
                batches[-1].append(action)
            else:
                batches.append([action])
        return batches

    def _run_batch(self, task: Task, batch: list[dict], emit, save) -> list[dict]:
        self._check(task)
        counted = sum(a['name'] not in AGENT_TOOLS for a in batch)
        if counted and len(task.history) + counted > task.budget.steps:
            raise RuntimeError('已达到工具调用上限')
        task.guard.before(batch, task.history)
        for action in batch:
            emit('tool.started', name=action['name'])
        if len(batch) > 1:
            with ThreadPoolExecutor(max_workers=min(self.max_parallel, len(batch))) as pool:
                results = list(pool.map(lambda a: self._dispatch(task, a, emit), batch))
        else:
            results = [self._dispatch(task, batch[0], emit)]

        messages = []
        for action, result in zip(batch, results):
            name, ok = action['name'], bool(result['ok'])
            text = pack(result)
            note = task.guard.after(action, ok)
            if name not in AGENT_TOOLS:
                task.verifier.observe(name, result)
                task.history.append(dict(name=name, ok=ok, output=text[:500]))
                if ok and name in MUTATING:
                    task.mutated = True
            save()
            emit('tool.completed', name=name, ok=ok, output=text[:500])
            if len(text) > self.result_limit:
                head = int(self.result_limit * 2 / 3)
                tail = self.result_limit - head
                text = text[:head] + '\n[已截断，请分段读取]\n' + text[-tail:]
            if note:
                text += '\n' + note
            messages.append(dict(role='tool', tool_call_id=action['id'], content=text))
        return messages

    def _dispatch(self, task: Task, action: dict, emit) -> dict:
        name, args = action['name'], action['args']
        try:
            if not isinstance(args, dict):
                raise ValueError('工具参数必须是 JSON 对象')
            if name == 'update_plan':
                if not task.planning:
                    raise PermissionError('当前任务不支持计划工具')
                text = task.plan.update(args)
                self.emit('plan.updated', items=task.plan.to_data())
                return {'ok': True, 'output': text}
            if name == 'delegate':
                if not self._can_delegate():
                    raise PermissionError('子智能体不能再委派')
                return delegate(self, args, emit, parent_task=task)
            return task.runtime.execute(name, args)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            return {'ok': False, 'output': str(exc)}
