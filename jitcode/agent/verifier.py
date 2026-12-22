"""验收状态（迁移自原 core.py）。

模块划分中归属 D 板块：后续由 D 在此实现可信测试判定与奖励信号，A 只依赖 tests / observe / verdict。
"""
from __future__ import annotations

from .decision import MUTATING


class Verifier:
    def __init__(self):
        # True：最近一次测试在最近一次改动之后通过；False：未通过；None：改动后未验证。
        self.tests: bool | None = None

    def observe(self, name: str, result: dict) -> None:
        if name == 'run_tests':
            self.tests = bool(result.get('ok')) and result.get('exit_code') == 0
        elif name in MUTATING:
            self.tests = None

    def verdict(self) -> str:
        if self.tests:
            return '测试进程退出码为 0，请核对覆盖范围'
        if self.tests is False:
            return '最近一次测试未通过'
        return '未运行有效验证'
