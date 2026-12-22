"""F 板块：JSON-RPC 接口层。"""
from .protocol import CAPABILITIES, EVENTS, METHODS, PROTOCOL_VERSION, RpcError
from .server import serve

__all__ = ['CAPABILITIES', 'EVENTS', 'METHODS', 'PROTOCOL_VERSION', 'RpcError', 'serve']
