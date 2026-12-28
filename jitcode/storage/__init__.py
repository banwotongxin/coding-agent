"""持久化存储子包（F 模块：线程安全 SQLite / Repository 端口 / 多租户表 / 云端 PG DDL）。"""
from .backend import BackendStorage
from .db import Database
from .feedback import FeedbackStore, VALID_FEEDBACK_KINDS
from .interactions import InteractionStore
from .migrations_sql import POSTGRES_SCHEMA_SQL
from .policies import POLICY_STATUSES, PolicyVersionStore
from .ports import (
    FeedbackRepo,
    InteractionRepo,
    PolicyVersionRepo,
    RunRepo,
    SessionRepo,
    TaskQueuePort,
)
from .queue import SqliteTaskQueue
from .runs import RunStore
from .session_store import SessionStore, compute_project_hash

__all__ = [
    "BackendStorage",
    "Database",
    "FeedbackRepo",
    "FeedbackStore",
    "InteractionRepo",
    "InteractionStore",
    "POLICY_STATUSES",
    "POSTGRES_SCHEMA_SQL",
    "PolicyVersionRepo",
    "PolicyVersionStore",
    "RunRepo",
    "RunStore",
    "SessionRepo",
    "SessionStore",
    "SqliteTaskQueue",
    "TaskQueuePort",
    "VALID_FEEDBACK_KINDS",
    "compute_project_hash",
]
