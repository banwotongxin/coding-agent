"""向后兼容导出层：IDE JSON-RPC 服务已拆分至 jitcode.interfaces.rpc_server。"""
from .interfaces.rpc_server import serve

__all__ = ["serve"]
