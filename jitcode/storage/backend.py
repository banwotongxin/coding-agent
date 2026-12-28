"""F 模块：聚合全部后端 Repository 的统一门面（BackendStorage）。"""
from __future__ import annotations

from pathlib import Path

from ..domain.context import DEFAULT_TENANT_ID, compute_scoped_project_hash
from .db import Database
from .feedback import FeedbackStore
from .interactions import InteractionStore
from .policies import PolicyVersionStore
from .queue import SqliteTaskQueue
from .runs import RunStore
from .session_store import SessionStore


class BackendStorage:
    """在单一线程安全 Database 上聚合 F 全部仓储，同时保留向 D 模块共享 db+lock 的能力。"""

    def __init__(
        self,
        root: str | Path,
        path: str | Path | None = None,
        *,
        tenant_id: str = DEFAULT_TENANT_ID,
        database: Database | None = None,
    ):
        self.root = Path(root).resolve()
        self.tenant_id = (tenant_id or DEFAULT_TENANT_ID).strip()
        self.project = compute_scoped_project_hash(self.root, tenant_id=self.tenant_id)
        self.database = database or Database(path)
        self._owns_db = database is None
        self.sessions = SessionStore(self.root, database=self.database, tenant_id=self.tenant_id)
        self.runs = RunStore(self.database, self.project, tenant_id=self.tenant_id)
        self.interactions = InteractionStore(self.database, tenant_id=self.tenant_id)
        self.feedback = FeedbackStore(self.database, tenant_id=self.tenant_id)
        self.policies = PolicyVersionStore(self.database)
        self.queue = SqliteTaskQueue(self.database)

    def for_tenant(self, tenant_id: str) -> "BackendStorage":
        """返回共享同一 Database 但隔离到指定租户的存储视图。"""
        return BackendStorage(self.root, tenant_id=tenant_id, database=self.database)

    def close(self) -> None:
        if self._owns_db:
            self.database.close()
