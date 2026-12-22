"""F 板块：JSON-RPC 2.0 协议定义与校验。"""
from __future__ import annotations

import json

PROTOCOL_VERSION = '1.0'
JSONRPC_VERSION = '2.0'

CAPABILITIES = (
    'protocol.hello',
    'task.lifecycle',
    'task.approval',
    'session.management',
    'change.diff_revert',
    'events.plan',
    'events.subagent',
    'events.notice',
)

# JSON-RPC 2.0 标准与自定义错误码
ERR_PARSE = -32700
ERR_INVALID_REQUEST = -32600
ERR_METHOD_NOT_FOUND = -32601
ERR_INVALID_PARAMS = -32602
ERR_TASK_FAILED = -32000
ERR_BUSY = -32001
ERR_NOT_FOUND = -32004

METHODS = frozenset({
    'protocol.hello',
    'task.start',
    'task.cancel',
    'task.approve',
    'task.status',
    'change.diff',
    'change.revert',
    'session.list',
    'session.get',
    'session.delete',
})

EVENTS = frozenset({
    'session.started',
    'message.delta',
    'usage',
    'tool.started',
    'tool.completed',
    'approval.required',
    'plan.updated',
    'agent.notice',
    'subagent.started',
    'subagent.tool',
    'subagent.completed',
    'task.completed',
    'task.failed',
})


def make_result(rid, result) -> dict:
    return {'jsonrpc': JSONRPC_VERSION, 'id': rid, 'result': result}


def make_error(rid, code: int, message: str) -> dict:
    return {'jsonrpc': JSONRPC_VERSION, 'id': rid, 'error': {'code': code, 'message': str(message)}}


def make_event(method: str, params: dict) -> dict:
    return {'jsonrpc': JSONRPC_VERSION, 'method': method, 'params': params}


def parse_request(line: str) -> tuple[object, str, dict]:
    """解析并校验单行 JSON-RPC 请求，返回 (id, method, params)。"""
    try:
        request = json.loads(line)
    except ValueError as exc:
        raise RpcError(ERR_PARSE, f'无效的 JSON：{exc}') from None
    if not isinstance(request, dict):
        raise RpcError(ERR_INVALID_REQUEST, '请求必须是 JSON 对象')
    rid = request.get('id')
    if 'jsonrpc' in request and request['jsonrpc'] != JSONRPC_VERSION:
        raise RpcError(ERR_INVALID_REQUEST, '仅支持 JSON-RPC 2.0', rid=rid)
    method = request.get('method')
    if not isinstance(method, str) or not method:
        raise RpcError(ERR_INVALID_REQUEST, '缺少有效的 method', rid=rid)
    params = request.get('params')
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise RpcError(ERR_INVALID_PARAMS, 'params 必须是 JSON 对象', rid=rid)
    return rid, method, params


def negotiate_version(client_version) -> dict:
    """版本协商：返回服务端协议版本、兼容状态及能力清单。"""
    supported_major = PROTOCOL_VERSION.split('.')[0]
    compatible = True
    if client_version is not None:
        if not isinstance(client_version, str) or not client_version.strip():
            raise RpcError(ERR_INVALID_PARAMS, 'protocol_version 必须是非空字符串')
        compatible = client_version.strip().split('.')[0] == supported_major
    return {
        'protocol_version': PROTOCOL_VERSION,
        'compatible': compatible,
        'capabilities': list(CAPABILITIES),
    }


class RpcError(Exception):
    def __init__(self, code: int, message: str, *, rid=None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.rid = rid
