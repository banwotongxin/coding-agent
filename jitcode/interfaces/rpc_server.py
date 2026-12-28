"""IDE 标准输入输出逐行 JSON-RPC 2.0 通信服务（基于统一 TaskService，兼容旧 5 方法）。"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

from ..agent import Agent
from ..backend import TaskService
from ..backend.protocol import (
    ERR_INVALID_PARAMS,
    ERR_METHOD_NOT_FOUND,
    ProtocolError,
    make_error,
    make_event,
    make_result,
    negotiate_version,
    parse_jsonrpc_line,
)
from ..config import ConfigProvider
from ..domain.context import RequestContext
from ..learning import Store
from ..storage import BackendStorage


def _require_str(params: dict[str, Any], key: str) -> str:
    val = params.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ProtocolError(ERR_INVALID_PARAMS, f"{key} 必须是非空字符串")
    return val


def serve(
    options: Any,
    *,
    stdin: Any = None,
    stdout: Any = None,
    agent_factory: Any = Agent,
    store_factory: Any = Store,
) -> int:
    inp = stdin if stdin is not None else sys.stdin
    out = stdout if stdout is not None else sys.stdout
    root = Path(options.root).resolve(strict=True)
    cli_overrides = {
        "steps": getattr(options, "steps", None),
        "readonly": True if getattr(options, "readonly", False) else None,
        "learning": False if getattr(options, "no_memory", False) else None,
        "db_path": getattr(options, "db_path", None),
        "trace_dir": getattr(options, "trace_dir", None),
        "trace_enabled": True if getattr(options, "trace_dir", None) else None,
    }
    provider = ConfigProvider(root, global_path=getattr(options, "config", None), cli_overrides=cli_overrides)
    settings = provider.get()
    storage = BackendStorage(root, path=settings.db_path)

    lock = threading.Lock()
    ctx = RequestContext(allow_training=settings.allow_training)
    last_run_id: list[str] = []

    def send(payload: dict[str, Any]) -> None:
        with lock:
            out.write(json.dumps(payload, ensure_ascii=False) + "\n")
            out.flush()

    def on_event(run_id: str, name: str, params: dict[str, Any]) -> None:
        if name == "task.queued":
            return
        send(make_event(name, params))

    service = TaskService(
        root,
        config_provider=provider,
        storage=storage,
        agent_factory=agent_factory,
        store_factory=store_factory,
        disconnect_cancels=True,
        on_event=on_event,
    )

    try:
        for line in inp:
            rid = None
            try:
                rid, method, params = parse_jsonrpc_line(line)
                if method == "protocol.hello":
                    result: Any = negotiate_version(params.get("protocol_version"))
                elif method == "task.ping":
                    result = {"pong": True, "ts": time.time()}
                elif method == "task.start":
                    prompt = _require_str(params, "prompt")
                    started = service.create_task(
                        ctx,
                        prompt,
                        session_id=params.get("session_id"),
                        readonly=bool(params.get("readonly", False)),
                        idempotency_key=str(params.get("idempotency_key") or ""),
                    )
                    last_run_id[:] = [started["run_id"]]
                    if rid is not None:
                        # 保持与现有 VS Code 插件兼容：task.start 先回 result=True，再异步推送事件。
                        send(make_result(rid, True))
                    continue
                elif method == "task.cancel":
                    target_run = params.get("run_id") or (last_run_id[0] if last_run_id else None)
                    service.cancel_task(ctx, run_id=target_run, session_id=params.get("session_id"))
                    result = True
                elif method == "task.status":
                    result = service.status(ctx)
                elif method == "task.approve":
                    if "id" not in params or "allow" not in params:
                        raise ProtocolError(ERR_INVALID_PARAMS, "task.approve 需要 id 和 allow 参数")
                    service.respond_interaction(ctx, str(params["id"]), {"allow": params["allow"] is True})
                    result = True
                elif method == "task.clarify":
                    req_id = _require_str(params, "id")
                    service.respond_interaction(ctx, req_id, dict(params.get("response") or {}))
                    result = True
                elif method == "interaction.list":
                    result = service.list_pending_interactions(ctx, run_id=params.get("run_id"))
                elif method == "interaction.respond":
                    req_id = _require_str(params, "id")
                    result = service.respond_interaction(ctx, req_id, dict(params.get("response") or {}))
                elif method == "change.diff":
                    # 只读操作：绝不抢全局运行锁。
                    result = service.diff_session(ctx, _require_str(params, "session_id"))
                elif method == "change.revert":
                    result = service.revert_session(ctx, _require_str(params, "session_id"), approve=lambda _d: True)
                elif method == "session.list":
                    result = service.list_sessions(
                        ctx,
                        limit=int(params.get("limit", settings.recent_sessions_limit)),
                        offset=int(params.get("offset", 0)),
                        status=params.get("status"),
                        query=params.get("query"),
                    )
                elif method == "session.get":
                    result = service.get_session(ctx, _require_str(params, "session_id"))
                elif method == "session.rename":
                    result = service.rename_session(ctx, _require_str(params, "session_id"), _require_str(params, "title"))
                elif method == "session.delete":
                    result = service.delete_session(ctx, _require_str(params, "session_id"))
                elif method == "runs.list":
                    result = service.list_runs(
                        ctx,
                        session_id=params.get("session_id"),
                        status=params.get("status"),
                        limit=int(params.get("limit", 50)),
                    )
                elif method == "runs.stats":
                    result = service.run_stats(ctx, since=params.get("since"))
                elif method == "feedback.submit":
                    result = service.submit_feedback(
                        ctx,
                        _require_str(params, "run_id"),
                        kind=_require_str(params, "kind"),
                        score=params.get("score"),
                        comment=str(params.get("comment") or ""),
                        metadata=params.get("metadata"),
                    )
                elif method == "config.get":
                    result = service.get_config_view(ctx)
                else:
                    raise ProtocolError(ERR_METHOD_NOT_FOUND, f"未知方法：{method}")
                if rid is not None:
                    send(make_result(rid, result))
            except ProtocolError as exc:
                send(make_error(exc.rid if exc.rid is not None else rid, exc.code, exc.message))
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                send(make_error(rid, ERR_INVALID_PARAMS, str(exc)))
    finally:
        service.close()
        storage.close()
    return 0
