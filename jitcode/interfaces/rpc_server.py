"""IDE 标准输入输出逐行 JSON-RPC 2.0 通信服务。"""
from __future__ import annotations

import json
import sys
import threading
import uuid
from queue import Empty, Queue
from typing import Any

from ..agent import Agent


def serve(options: Any) -> int:
    lock = threading.Lock()
    decisions: Queue[tuple[str, Any]] = Queue()
    busy = threading.Event()
    current: threading.Event | None = None

    def send(**payload: Any) -> None:
        with lock:
            print(json.dumps({"jsonrpc": "2.0", **payload}), flush=True)

    def emit(method: str, **params: Any) -> None:
        send(method=method, params=params)

    def approve(description: str) -> bool:
        assert current is not None
        key = uuid.uuid4().hex
        emit("approval.required", id=key, description=description)
        while not current.is_set():
            try:
                received, allow = decisions.get(timeout=0.25)
                if received == key:
                    return allow is True
            except Empty:
                continue
        return False

    def worker(method: str, params: dict[str, Any], rid: Any) -> None:
        nonlocal current
        try:
            agent = Agent(
                options.root,
                approve,
                emit,
                steps=options.steps,
                learning=not options.no_memory,
            )
            assert current is not None
            agent.cancel = current
            if method == "task.start":
                result = agent.run(
                    params["prompt"],
                    params.get("session_id"),
                    options.readonly or params.get("readonly", False),
                )
            else:
                if method == "change.revert" and options.readonly:
                    raise ValueError("只读模式")
                result = agent.change(params["session_id"], method == "change.revert")
        except Exception as exc:
            if method == "task.start":
                emit("task.failed", text=str(exc))
            else:
                send(id=rid, error={"code": -32000, "message": str(exc)})
        else:
            if method == "task.start":
                emit("task.completed", text=result)
            else:
                send(id=rid, result=result)
        finally:
            busy.clear()

    thread: threading.Thread | None = None
    for line in sys.stdin:
        rid = None
        try:
            request = json.loads(line)
            rid = request.get("id")
            method = request["method"]
            params = request.get("params") or {}
            if method == "task.cancel":
                if current is not None:
                    current.set()
            elif method == "task.approve":
                decisions.put((params["id"], params["allow"]))
            elif method in ("task.start", "change.diff", "change.revert"):
                if busy.is_set():
                    raise ValueError("工作区忙")
                busy.set()
                current = threading.Event()
                thread = threading.Thread(target=worker, args=(method, params, rid), daemon=True)
                if method == "task.start":
                    send(id=rid, result=True)
                thread.start()
                continue
            else:
                raise ValueError("未知方法")
            if rid is not None:
                send(id=rid, result=True)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            send(id=rid, error={"code": -32600, "message": str(exc)})
    if thread and current is not None:
        current.set()
        thread.join(3)
    return 0
