"""F 板块：逐行 JSON-RPC 2.0 服务端。

标准输入输出仅传输逐行 JSON-RPC；工作线程等待授权时主线程仍可取消或查询会话状态。
"""
from __future__ import annotations

import json
import sys
import threading
import uuid
from pathlib import Path
from queue import Empty, Queue

from ...agent import Agent, Budget
from ...config import DEFAULT_TRACE_DIR, load_settings
from ...events import CostTracker, EventBus, TraceRecorder
from ...memory import Store
from .protocol import (
    ERR_BUSY,
    ERR_INVALID_PARAMS,
    ERR_METHOD_NOT_FOUND,
    ERR_NOT_FOUND,
    ERR_TASK_FAILED,
    RpcError,
    make_error,
    make_event,
    make_result,
    negotiate_version,
    parse_request,
)


def _require_str(params: dict, key: str) -> str:
    value = params.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RpcError(ERR_INVALID_PARAMS, f'{key} 必须是非空字符串')
    return value


def _require_int(params: dict, key: str, default: int, *, minimum: int = 1, maximum: int = 500) -> int:
    value = params.get(key, default)
    if type(value) is not int or not minimum <= value <= maximum:
        raise RpcError(ERR_INVALID_PARAMS, f'{key} 必须是 {minimum} 至 {maximum} 的整数')
    return value


def serve(options, *, stdin=None, stdout=None, agent_factory=Agent, store_factory=Store):
    inp = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout
    root = Path(options.root).resolve(strict=True)
    cli_overrides = {
        'steps': getattr(options, 'steps', None),
        'readonly': True if getattr(options, 'readonly', False) else None,
        'learning': False if getattr(options, 'no_memory', False) else None,
        'db_path': getattr(options, 'db_path', None),
        'trace_dir': getattr(options, 'trace_dir', None),
        'trace_enabled': True if getattr(options, 'trace_dir', None) else None,
    }
    settings = load_settings(
        root,
        global_path=getattr(options, 'config', None),
        cli_overrides=cli_overrides,
    )
    store = store_factory(root, settings.db_path) if settings.db_path else store_factory(root)

    lock = threading.Lock()
    state_lock = threading.Lock()
    decisions: Queue = Queue()
    busy = threading.Event()
    current: threading.Event | None = None
    active_session: str | None = None
    active_method: str | None = None
    last_tracker = CostTracker(
        cost_total_per_1m=settings.cost_total_per_1m,
        cost_input_per_1m=settings.cost_input_per_1m,
        cost_output_per_1m=settings.cost_output_per_1m,
    )

    def send(payload: dict) -> None:
        with lock:
            out.write(json.dumps(payload, ensure_ascii=False) + '\n')
            out.flush()

    def build_bus() -> tuple[EventBus, CostTracker, TraceRecorder | None]:
        bus = EventBus()
        tracker = CostTracker(
            cost_total_per_1m=settings.cost_total_per_1m,
            cost_input_per_1m=settings.cost_input_per_1m,
            cost_output_per_1m=settings.cost_output_per_1m,
        )
        tracker.attach(bus)
        recorder = None
        if settings.trace_enabled:
            trace_dir = Path(settings.trace_dir) if settings.trace_dir else DEFAULT_TRACE_DIR
            recorder = TraceRecorder.in_directory(trace_dir, project=store.project)
            recorder.attach(bus)

        def forward(event) -> None:
            nonlocal active_session
            if event.name == 'session.started' and 'session_id' in event.params:
                with state_lock:
                    active_session = event.params['session_id']
            send(make_event(event.name, event.params))

        bus.subscribe('*', forward)
        return bus, tracker, recorder

    def approve(bus: EventBus, cancel: threading.Event, description: str) -> bool:
        key = uuid.uuid4().hex
        bus.publish('approval.required', id=key, description=description)
        while not cancel.is_set():
            try:
                received, allow = decisions.get(timeout=0.25)
                if received == key:
                    return allow is True
            except Empty:
                continue
        return False

    def worker(method: str, params: dict, rid, cancel: threading.Event) -> None:
        nonlocal active_session, active_method, last_tracker
        bus, tracker, recorder = build_bus()
        with state_lock:
            last_tracker = tracker
            active_method = method
        emit = bus.as_emit()
        try:
            budget = Budget(steps=settings.steps, tokens=settings.tokens, seconds=settings.seconds)
            agent = agent_factory(
                root,
                lambda desc: approve(bus, cancel, desc),
                emit,
                store=store,
                steps=settings.steps,
                learning=settings.learning,
                max_depth=settings.max_depth,
                budget=budget,
            )
            agent.cancel = cancel
            if method == 'task.start':
                prompt = _require_str(params, 'prompt')
                result = agent.run(
                    prompt,
                    params.get('session_id'),
                    settings.readonly or bool(params.get('readonly', False)),
                )
            else:
                if method == 'change.revert' and settings.readonly:
                    raise ValueError('只读模式')
                sid = _require_str(params, 'session_id')
                result = agent.change(sid, method == 'change.revert')
        except Exception as exc:
            if method == 'task.start':
                bus.publish('task.failed', text=str(exc))
            else:
                send(make_error(rid, ERR_TASK_FAILED, str(exc)))
        else:
            if method == 'task.start':
                bus.publish('task.completed', text=result)
            else:
                send(make_result(rid, result))
        finally:
            if recorder is not None:
                recorder.close()
            with state_lock:
                active_session = None
                active_method = None
            busy.clear()

    def handle_sync(method: str, params: dict):
        if method == 'protocol.hello':
            return negotiate_version(params.get('protocol_version'))
        if method == 'task.cancel':
            if current is not None:
                current.set()
            return True
        if method == 'task.approve':
            if 'id' not in params or 'allow' not in params:
                raise RpcError(ERR_INVALID_PARAMS, 'task.approve 需要 id 和 allow 参数')
            decisions.put((params['id'], params['allow']))
            return True
        if method == 'task.status':
            with state_lock:
                return {
                    'busy': busy.is_set(),
                    'method': active_method,
                    'session_id': active_session,
                    'usage': last_tracker.summary(),
                }
        if method == 'session.list':
            limit = _require_int(params, 'limit', settings.recent_sessions_limit)
            return store.list_sessions(limit)
        if method == 'session.get':
            sid = _require_str(params, 'session_id')
            try:
                return store.load(sid)
            except ValueError as exc:
                raise RpcError(ERR_NOT_FOUND, str(exc)) from None
        if method == 'session.delete':
            sid = _require_str(params, 'session_id')
            with state_lock:
                if busy.is_set() and active_session == sid:
                    raise RpcError(ERR_BUSY, '不能删除正在运行的会话')
            deleted = store.delete(sid)
            if not deleted:
                raise RpcError(ERR_NOT_FOUND, f'会话不存在: {sid}')
            return True
        raise RpcError(ERR_METHOD_NOT_FOUND, f'未知方法：{method}')

    thread = None
    try:
        for line in inp:
            rid = None
            try:
                rid, method, params = parse_request(line)
                if method in ('task.start', 'change.diff', 'change.revert'):
                    if busy.is_set():
                        raise RpcError(ERR_BUSY, '工作区忙')
                    if method == 'task.start':
                        _require_str(params, 'prompt')
                    else:
                        _require_str(params, 'session_id')
                    busy.set()
                    current = threading.Event()
                    thread = threading.Thread(target=worker, args=(method, params, rid, current), daemon=True)
                    if method == 'task.start':
                        send(make_result(rid, True))
                    thread.start()
                    continue
                result = handle_sync(method, params)
                if rid is not None:
                    send(make_result(rid, result))
            except RpcError as exc:
                send(make_error(exc.rid if exc.rid is not None else rid, exc.code, exc.message))
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                send(make_error(rid, ERR_INVALID_PARAMS, str(exc)))
    finally:
        if thread:
            current.set()
            thread.join(3)
        store.close()
