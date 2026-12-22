"""向后兼容导出层：Agent 核心循环已拆分至 jitcode.agent。"""
from .agent import Agent, RULES, context, pack

__all__ = ["Agent", "RULES", "context", "pack"]
