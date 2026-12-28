"""F 模块：分层配置、价格表与灰度分桶。"""
from .defaults import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_COST_MAP,
    DEFAULT_DB_PATH,
    DEFAULT_HOME_DIR,
    DEFAULT_TRACE_DIR,
    GLOBAL_ALLOWED_KEYS,
    PROJECT_ALLOWED_KEYS,
    Settings,
)
from .settings import ConfigProvider, bucket_percent, load_settings

__all__ = [
    "ConfigProvider",
    "DEFAULT_CONFIG_PATH",
    "DEFAULT_COST_MAP",
    "DEFAULT_DB_PATH",
    "DEFAULT_HOME_DIR",
    "DEFAULT_TRACE_DIR",
    "GLOBAL_ALLOWED_KEYS",
    "PROJECT_ALLOWED_KEYS",
    "Settings",
    "bucket_percent",
    "load_settings",
]
