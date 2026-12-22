"""F 板块：分层配置管理。"""
from .defaults import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DB_PATH,
    DEFAULT_HOME_DIR,
    DEFAULT_TRACE_DIR,
    GLOBAL_ALLOWED_KEYS,
    PROJECT_ALLOWED_KEYS,
    Settings,
)
from .settings import load_settings

__all__ = [
    'DEFAULT_CONFIG_PATH',
    'DEFAULT_DB_PATH',
    'DEFAULT_HOME_DIR',
    'DEFAULT_TRACE_DIR',
    'GLOBAL_ALLOWED_KEYS',
    'PROJECT_ALLOWED_KEYS',
    'Settings',
    'load_settings',
]
