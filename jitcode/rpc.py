"""兼容入口：实现已迁移到 jitcode.interfaces.rpc。"""
from .interfaces.rpc import PROTOCOL_VERSION, serve

__all__ = ['PROTOCOL_VERSION', 'serve']
