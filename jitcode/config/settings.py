"""F 板块：分层配置加载（默认值 -> 全局配置 -> 项目配置 -> CLI 参数）。

安全约定：不自动读取工作区内的 API Key、Base URL 或外部路径配置，
项目级配置仅接受白名单内的纯运行参数。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .defaults import (
    DEFAULT_CONFIG_PATH,
    GLOBAL_ALLOWED_KEYS,
    PROJECT_ALLOWED_KEYS,
    Settings,
)

_INT_LIMITS = {
    'steps': (1, 1000),
    'tokens': (1000, 10_000_000),
    'max_parallel': (1, 16),
    'max_depth': (0, 4),
    'context_budget_chars': (4000, 500_000),
    'result_limit': (500, 100_000),
    'recent_sessions_limit': (1, 500),
}
_FLOAT_LIMITS = {
    'seconds': (1.0, 86400.0),
    'cost_input_per_1m': (0.0, 1000.0),
    'cost_output_per_1m': (0.0, 1000.0),
    'cost_total_per_1m': (0.0, 1000.0),
}
_BOOL_KEYS = frozenset({'learning', 'readonly', 'trace_enabled'})
_STR_KEYS = frozenset({'db_path', 'trace_dir'})


def _validate(key: str, value, source: str):
    if key in _INT_LIMITS:
        low, high = _INT_LIMITS[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'配置项 {key}（来自 {source}）必须是 {low} 至 {high} 的整数')
        return value
    if key in _FLOAT_LIMITS:
        low, high = _FLOAT_LIMITS[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= float(value) <= high:
            raise ValueError(f'配置项 {key}（来自 {source}）必须是 {low} 至 {high} 的数值')
        return float(value)
    if key in _BOOL_KEYS:
        if not isinstance(value, bool):
            raise ValueError(f'配置项 {key}（来自 {source}）必须是布尔值')
        return value
    if key in _STR_KEYS:
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip() or '\x00' in value:
            raise ValueError(f'配置项 {key}（来自 {source}）必须是非空字符串或 null')
        return value.strip()
    raise ValueError(f'未知配置项：{key}')


def _read_json(path: Path) -> dict:
    try:
        raw = path.read_text(encoding='utf-8-sig')
    except FileNotFoundError:
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError(f'配置文件必须是 JSON 对象：{path}')
    return data


def _apply(settings: Settings, data: dict, allowed: frozenset[str], source: str, *, strict: bool = False) -> None:
    if not data:
        return
    applied = False
    for key, value in data.items():
        if key not in allowed:
            if strict:
                raise ValueError(f'配置项 {key} 不允许在 {source} 中设置')
            continue
        setattr(settings, key, _validate(key, value, source))
        applied = True
    if applied:
        settings.sources.append(source)


def _apply_env(settings: Settings) -> None:
    env_db = os.getenv('JITCODE_DB_PATH', '').strip()
    if env_db:
        settings.db_path = _validate('db_path', env_db, 'env')
        settings.sources.append('env')
    env_trace = os.getenv('JITCODE_TRACE_DIR', '').strip()
    if env_trace:
        settings.trace_dir = _validate('trace_dir', env_trace, 'env')
        settings.trace_enabled = True
        if 'env' not in settings.sources:
            settings.sources.append('env')


def load_settings(
    root: Path | None = None,
    *,
    global_path: Path | None = None,
    cli_overrides: dict | None = None,
    load_project: bool = True,
) -> Settings:
    """加载分层配置：默认值 -> 全局文件 -> 项目文件 -> 环境变量 -> CLI 参数。"""
    settings = Settings()
    gpath = (global_path or DEFAULT_CONFIG_PATH).expanduser()
    gdata = _read_json(gpath)
    _apply(settings, gdata, GLOBAL_ALLOWED_KEYS, str(gpath), strict=True)

    if load_project and root is not None:
        ppath = Path(root).resolve() / '.jitcode' / 'config.json'
        pdata = _read_json(ppath)
        _apply(settings, pdata, PROJECT_ALLOWED_KEYS, str(ppath), strict=True)

    _apply_env(settings)

    if cli_overrides:
        filtered = {k: v for k, v in cli_overrides.items() if v is not None}
        _apply(settings, filtered, GLOBAL_ALLOWED_KEYS, 'cli', strict=True)

    return settings
