"""F 模块：默认运行参数、模型价格表与白名单定义。"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_HOME_DIR = Path.home() / ".jitcode"
DEFAULT_CONFIG_PATH = DEFAULT_HOME_DIR / "config.json"
DEFAULT_DB_PATH = DEFAULT_HOME_DIR / "memory.sqlite3"
DEFAULT_TRACE_DIR = DEFAULT_HOME_DIR / "traces"

# 内置参考单价（美元 / 1M tokens），仅用于成本估算与配额熔断。
DEFAULT_COST_MAP: dict[str, dict[str, float]] = {
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60, "cached": 0.10, "total": 0.80},
    "gpt-4.1": {"input": 2.00, "output": 8.00, "cached": 0.50, "total": 4.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60, "cached": 0.075, "total": 0.30},
    "gpt-4o": {"input": 2.50, "output": 10.00, "cached": 1.25, "total": 5.00},
}

# 项目级配置允许覆盖的白名单（严禁覆盖密钥、数据库路径、Trace 目录、沙箱等级、训练授权）。
PROJECT_ALLOWED_KEYS = frozenset({
    "steps",
    "tokens",
    "seconds",
    "max_parallel",
    "max_depth",
    "context_budget_chars",
    "result_limit",
    "learning",
    "readonly",
    "auto_review",
    "recent_sessions_limit",
})

GLOBAL_ALLOWED_KEYS = PROJECT_ALLOWED_KEYS | frozenset({
    "db_path",
    "trace_enabled",
    "trace_dir",
    "trace_max_bytes",
    "trace_max_files",
    "trace_redact",
    "allow_training",
    "agent_version",
    "prompt_version",
    "policy_version",
    "sandbox_mode",
    "max_concurrent_tasks",
    "approval_timeout_seconds",
    "clarification_timeout_seconds",
    "lease_seconds",
    "max_daily_cost",
    "max_monthly_cost",
    "global_circuit_breaker",
    "cost_input_per_1m",
    "cost_output_per_1m",
    "cost_total_per_1m",
    "cost_map",
    "auth_mode",
    "event_buffer_size",
})


@dataclass
class Settings:
    steps: int = 32
    tokens: int = 250_000
    seconds: float = 1800.0
    max_parallel: int = 4
    max_depth: int = 1
    context_budget_chars: int = 60_000
    result_limit: int = 12_000
    learning: bool = True
    readonly: bool = False
    auto_review: bool = False
    recent_sessions_limit: int = 20

    db_path: str | None = None
    trace_enabled: bool = False
    trace_dir: str | None = None
    trace_max_bytes: int = 10 * 1024 * 1024
    trace_max_files: int = 50
    trace_redact: bool = True
    allow_training: bool = False

    agent_version: str = "0.2.0"
    prompt_version: str = "p1"
    policy_version: str = "default"
    sandbox_mode: str = "auto"

    max_concurrent_tasks: int = 4
    approval_timeout_seconds: float = 600.0
    clarification_timeout_seconds: float = 3600.0
    lease_seconds: float = 30.0

    max_daily_cost: float = 50.0
    max_monthly_cost: float = 500.0
    global_circuit_breaker: bool = False

    cost_input_per_1m: float = 0.0
    cost_output_per_1m: float = 0.0
    cost_total_per_1m: float = 0.0
    cost_map: dict[str, dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_COST_MAP.items()}
    )

    auth_mode: str = "local"  # local | api_key | jwt
    event_buffer_size: int = 2000
    sources: list[str] = field(default_factory=list)
