"""F 模块：分层配置加载、校验与灰度策略路由（ConfigProvider）。

优先级：默认值 -> 全局配置 -> 平台动态覆盖 -> 项目白名单配置 -> 环境变量 -> CLI/任务覆盖。
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from .defaults import (
    DEFAULT_CONFIG_PATH,
    GLOBAL_ALLOWED_KEYS,
    PROJECT_ALLOWED_KEYS,
    Settings,
)

_INT_LIMITS = {
    "steps": (1, 1000),
    "tokens": (1000, 10_000_000),
    "max_parallel": (1, 16),
    "max_depth": (0, 4),
    "context_budget_chars": (4000, 500_000),
    "result_limit": (500, 100_000),
    "recent_sessions_limit": (1, 500),
    "trace_max_bytes": (1024, 500 * 1024 * 1024),
    "trace_max_files": (1, 5000),
    "max_concurrent_tasks": (1, 128),
    "event_buffer_size": (50, 100_000),
}
_FLOAT_LIMITS = {
    "seconds": (1.0, 86400.0),
    "approval_timeout_seconds": (1.0, 86400.0 * 7),
    "clarification_timeout_seconds": (1.0, 86400.0 * 30),
    "lease_seconds": (5.0, 3600.0),
    "max_daily_cost": (0.0, 100_000.0),
    "max_monthly_cost": (0.0, 1_000_000.0),
    "cost_input_per_1m": (0.0, 1000.0),
    "cost_output_per_1m": (0.0, 1000.0),
    "cost_total_per_1m": (0.0, 1000.0),
}
_BOOL_KEYS = frozenset({
    "learning",
    "readonly",
    "auto_review",
    "trace_enabled",
    "trace_redact",
    "allow_training",
    "global_circuit_breaker",
})
_STR_KEYS = frozenset({
    "db_path",
    "trace_dir",
    "agent_version",
    "prompt_version",
    "policy_version",
    "sandbox_mode",
    "auth_mode",
})


def _validate_cost_map(value: Any, source: str) -> dict[str, dict[str, float]]:
    if not isinstance(value, dict):
        raise ValueError(f"配置项 cost_map（来自 {source}）必须是 JSON 对象")
    cleaned: dict[str, dict[str, float]] = {}
    for model, prices in value.items():
        if not isinstance(model, str) or not model.strip() or not isinstance(prices, dict):
            raise ValueError(f"cost_map[{model!r}] 格式无效（来自 {source}）")
        entry: dict[str, float] = {}
        for field_name in ("input", "output", "cached", "total"):
            if field_name in prices:
                num = prices[field_name]
                if isinstance(num, bool) or not isinstance(num, (int, float)) or float(num) < 0:
                    raise ValueError(f"cost_map[{model}].{field_name} 必须是非负数值")
                entry[field_name] = float(num)
        cleaned[model.strip()] = entry
    return cleaned


def _validate(key: str, value: Any, source: str) -> Any:
    if key == "cost_map":
        return _validate_cost_map(value, source)
    if key in _INT_LIMITS:
        low, high = _INT_LIMITS[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f"配置项 {key}（来自 {source}）必须是 {low} 至 {high} 的整数")
        return value
    if key in _FLOAT_LIMITS:
        low, high = _FLOAT_LIMITS[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= float(value) <= high:
            raise ValueError(f"配置项 {key}（来自 {source}）必须是 {low} 至 {high} 的数值")
        return float(value)
    if key in _BOOL_KEYS:
        if not isinstance(value, bool):
            raise ValueError(f"配置项 {key}（来自 {source}）必须是布尔值")
        return value
    if key in _STR_KEYS:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"配置项 {key}（来自 {source}）必须是非空字符串或 null")
        val = value.strip()
        if key == "auth_mode" and val not in ("local", "api_key", "jwt"):
            raise ValueError(f"auth_mode 必须是 local/api_key/jwt（来自 {source}）")
        return val
    raise ValueError(f"未知配置项：{key}")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        raw = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f"配置文件必须是 JSON 对象：{path}")
    return data


def _apply(
    settings: Settings,
    data: dict[str, Any],
    allowed: frozenset[str],
    source: str,
    *,
    strict: bool = True,
) -> None:
    if not data:
        return
    applied = False
    for key, value in data.items():
        if key not in allowed:
            if strict:
                raise ValueError(f"配置项 {key} 不允许在 {source} 中设置")
            continue
        validated = _validate(key, value, source)
        if key == "cost_map":
            merged = {k: dict(v) for k, v in settings.cost_map.items()}
            for m, p in validated.items():
                merged[m] = p
            settings.cost_map = merged
        else:
            setattr(settings, key, validated)
        applied = True
    if applied:
        settings.sources.append(source)


def _apply_env(settings: Settings) -> None:
    touched = False
    env_db = os.getenv("JITCODE_DB_PATH", "").strip()
    if env_db:
        settings.db_path = _validate("db_path", env_db, "env")
        touched = True
    env_trace = os.getenv("JITCODE_TRACE_DIR", "").strip()
    if env_trace:
        settings.trace_dir = _validate("trace_dir", env_trace, "env")
        settings.trace_enabled = True
        touched = True
    env_auth = os.getenv("JITCODE_AUTH_MODE", "").strip().lower()
    if env_auth:
        settings.auth_mode = _validate("auth_mode", env_auth, "env")
        touched = True
    if os.getenv("JITCODE_ALLOW_TRAINING", "").strip().lower() in ("1", "true", "yes", "on"):
        settings.allow_training = True
        touched = True
    if os.getenv("JITCODE_CIRCUIT_BREAKER", "").strip().lower() in ("1", "true", "yes", "on"):
        settings.global_circuit_breaker = True
        touched = True
    if touched:
        settings.sources.append("env")


def load_settings(
    root: Path | None = None,
    *,
    global_path: Path | None = None,
    platform_overrides: dict[str, Any] | None = None,
    cli_overrides: dict[str, Any] | None = None,
    load_project: bool = True,
) -> Settings:
    settings = Settings()
    gpath = (global_path or DEFAULT_CONFIG_PATH).expanduser()
    _apply(settings, _read_json(gpath), GLOBAL_ALLOWED_KEYS, str(gpath), strict=True)

    if platform_overrides:
        _apply(settings, platform_overrides, GLOBAL_ALLOWED_KEYS, "platform", strict=True)

    if load_project and root is not None:
        ppath = Path(root).resolve() / ".jitcode" / "config.json"
        _apply(settings, _read_json(ppath), PROJECT_ALLOWED_KEYS, str(ppath), strict=True)

    _apply_env(settings)

    if cli_overrides:
        filtered = {k: v for k, v in cli_overrides.items() if v is not None}
        _apply(settings, filtered, GLOBAL_ALLOWED_KEYS, "cli", strict=True)

    return settings


def bucket_percent(tenant_id: str, project_id: str = "") -> int:
    """确定性灰度分桶（0..99），同一租户/项目始终命中同一桶。"""
    digest = hashlib.sha256(f"{tenant_id}:{project_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:2], "big") % 100


class ConfigProvider:
    """支持热重载与动态灰度覆盖的配置提供器。"""

    def __init__(
        self,
        root: Path | None = None,
        *,
        global_path: Path | None = None,
        cli_overrides: dict[str, Any] | None = None,
    ):
        self.root = Path(root).resolve() if root is not None else None
        self.global_path = global_path
        self.cli_overrides = dict(cli_overrides or {})
        self._settings = self.reload()

    def get(self) -> Settings:
        return self._settings

    def reload(self, *, platform_overrides: dict[str, Any] | None = None) -> Settings:
        self._settings = load_settings(
            self.root,
            global_path=self.global_path,
            platform_overrides=platform_overrides,
            cli_overrides=self.cli_overrides,
        )
        return self._settings
