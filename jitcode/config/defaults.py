"""F 板块：集中管理默认运行参数。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_HOME_DIR = Path.home() / '.jitcode'
DEFAULT_CONFIG_PATH = DEFAULT_HOME_DIR / 'config.json'
DEFAULT_DB_PATH = DEFAULT_HOME_DIR / 'memory.sqlite3'
DEFAULT_TRACE_DIR = DEFAULT_HOME_DIR / 'traces'

# 项目级配置允许覆盖的白名单字段（不含凭据、数据库路径等敏感项）。
PROJECT_ALLOWED_KEYS = frozenset({
    'steps',
    'tokens',
    'seconds',
    'max_parallel',
    'max_depth',
    'context_budget_chars',
    'result_limit',
    'learning',
    'readonly',
    'recent_sessions_limit',
})

GLOBAL_ALLOWED_KEYS = PROJECT_ALLOWED_KEYS | frozenset({
    'db_path',
    'trace_enabled',
    'trace_dir',
    'cost_input_per_1m',
    'cost_output_per_1m',
    'cost_total_per_1m',
})


@dataclass
class Settings:
    steps: int = 32
    tokens: int = 250000
    seconds: float = 1800.0
    max_parallel: int = 4
    max_depth: int = 1
    context_budget_chars: int = 60000
    result_limit: int = 12000
    learning: bool = True
    readonly: bool = False
    recent_sessions_limit: int = 20
    db_path: str | None = None
    trace_enabled: bool = False
    trace_dir: str | None = None
    cost_input_per_1m: float = 0.0
    cost_output_per_1m: float = 0.0
    cost_total_per_1m: float = 0.0
    sources: list[str] = field(default_factory=list)
