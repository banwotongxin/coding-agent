"""项目隔离的会话与动作经验存储。

保持 jitcode.memory.Store 与原单文件实现完全兼容，底层拆分为 db / sessions / experience。
"""
from __future__ import annotations

from pathlib import Path

from .db import SCHEMA_VERSION, Database, project_id
from .experience import Experience
from .sessions import SessionStore


class Store:
    def __init__(self, root: Path, path=None):
        self.project = project_id(Path(root))
        self.database = Database(path)
        self.db = self.database.conn  # 兼容旧代码直接访问 store.db
        self.sessions = SessionStore(self.database, self.project)
        self.experience = Experience(self.database, self.project)

    # ---- 会话管理（F 板块） ---------------------------------------------
    def save(self, session_id: str, data: dict) -> None:
        self.sessions.save(session_id, data)

    def load(self, session_id: str) -> dict:
        return self.sessions.load(session_id)

    def exists(self, session_id: str) -> bool:
        return self.sessions.exists(session_id)

    def delete(self, session_id: str) -> bool:
        return self.sessions.delete(session_id)

    def recent(self, limit: int = 10) -> list[str]:
        return self.sessions.recent(limit)

    def list_sessions(self, limit: int = 20) -> list[dict]:
        return self.sessions.list_sessions(limit)

    # ---- 经验学习（D 板块） ---------------------------------------------
    def learn(self, task: str, history: list[dict], verified: bool) -> None:
        self.experience.learn(task, history, verified)

    def rank(self, task: str, history: list[dict], candidates: list[dict]) -> list[dict]:
        return self.experience.rank(task, history, candidates)

    def hints(self, task: str, history: list[dict]) -> str:
        return self.experience.hints(task, history)

    def schema_version(self) -> int:
        return self.database.version()

    def close(self) -> None:
        self.database.close()


__all__ = ['Database', 'Experience', 'SCHEMA_VERSION', 'SessionStore', 'Store', 'project_id']
