"""F 模块：版本化 API / RPC 契约定义（I2）。"""
from __future__ import annotations

import json
from typing import Any

API_VERSION = "v1"
PROTOCOL_VERSION = "1.1"
JSONRPC_VERSION = "2.0"

CAPABILITIES = (
    "protocol.hello",
    "task.lifecycle",
    "task.four_state",
    "task.approval",
    "task.clarification",
    "task.streaming_sse",
    "session.management",
    "change.diff_revert",
    "runs.ledger",
    "feedback.submit",
    "config.read",
    "policy.rollout",
    "events.plan",
    "events.subagent",
    "events.notice",
)

# JSON-RPC 2.0 标准与业务错误码
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_TASK_FAILED = -32000
ERR_BUSY = -32001
ERR_QUOTA_EXCEEDED = -32002
ERR_UNAUTHORIZED = -32003
ERR_NOT_FOUND = -32004
ERR_CONFLICT = -32009

RPC_METHODS = frozenset({
    "protocol.hello",
    "task.ping",
    "task.start",
    "task.cancel",
    "task.status",
    "task.approve",
    "task.clarify",
    "interaction.list",
    "interaction.respond",
    "change.diff",
    "change.revert",
    "session.list",
    "session.get",
    "session.rename",
    "session.delete",
    "runs.list",
    "runs.stats",
    "feedback.submit",
    "config.get",
})


class ProtocolError(Exception):
    def __init__(self, code: int, message: str, *, rid: Any = None, http_status: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.rid = rid
        self.http_status = http_status


def make_result(rid: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": rid, "result": result}


def make_error(rid: Any, code: int, message: str) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "id": rid, "error": {"code": code, "message": str(message)}}


def make_event(method: str, params: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": JSONRPC_VERSION, "method": method, "params": params}


def parse_jsonrpc_line(line: str) -> tuple[Any, str, dict[str, Any]]:
    try:
        request = json.loads(line)
    except ValueError as exc:
        raise ProtocolError(ERR_PARSE, f"无效的 JSON：{exc}") from None
    if not isinstance(request, dict):
        raise ProtocolError(ERR_INVALID_REQUEST, "请求必须是 JSON 对象")
    rid = request.get("id")
    if "jsonrpc" in request and request["jsonrpc"] != JSONRPC_VERSION:
        raise ProtocolError(ERR_INVALID_REQUEST, "仅支持 JSON-RPC 2.0", rid=rid)
    method = request.get("method")
    if not isinstance(method, str) or not method:
        raise ProtocolError(ERR_INVALID_REQUEST, "缺少有效的 method", rid=rid)
    params = request.get("params")
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ProtocolError(ERR_INVALID_PARAMS, "params 必须是 JSON 对象", rid=rid)
    return rid, method, params


def negotiate_version(client_version: Any) -> dict[str, Any]:
    major = PROTOCOL_VERSION.split(".")[0]
    compatible = True
    if client_version is not None:
        if not isinstance(client_version, str) or not client_version.strip():
            raise ProtocolError(ERR_INVALID_PARAMS, "protocol_version 必须是非空字符串")
        compatible = client_version.strip().split(".")[0] == major
    return {
        "api_version": API_VERSION,
        "protocol_version": PROTOCOL_VERSION,
        "compatible": compatible,
        "capabilities": list(CAPABILITIES),
    }
