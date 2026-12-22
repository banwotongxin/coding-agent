"""兼容入口：实现已迁移到 jitcode.agent。"""
from .agent import Agent
from .agent.context import context, pack
from .agent.prompts import RULES

__all__ = ['Agent', 'RULES', 'context', 'pack']
