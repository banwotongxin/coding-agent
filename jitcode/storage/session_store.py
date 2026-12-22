"""项目隔离的 SQLite 会话持久化仓储。"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any


def compute_project_hash(root: Path) -> str:
    norm = os.path.normcase(str(Path(root).resolve()))
    return hashlib.sha256(os.fsencode(norm)).hexdigest()


class SessionStore:
    """负责会话状态读写，与强化学习经验表解耦但支持共享同一 SQLite 连接。"""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY,
        project TEXT NOT NULL,
        sid TEXT NOT NULL,
        data TEXT NOT NULL,
        UNIQUE(project, sid)
    );
    """

    def __init__(self, root: Path, db: sqlite3.Connection | None = None, path: str | Path | None = None):
        self.project = compute_project_hash(root)
        if db is not None:
            self.db = db
            self._owns_db = False
        else:
            if path is None:
                path = Path.home() / ".jitcode" / "memory.sqlite3"
            if str(path) != ":memory:":
                resolved = Path(path).expanduser()
                resolved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                self.db = sqlite3.connect(str(resolved))
            else:
                self.db = sqlite3.connect(":memory:")
            self._owns_db = True
        self.db.executescript(self.SCHEMA)
        self.db.commit()

    def save(self, session_id: str, data: dict[str, Any]) -> None:
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO sessions(project, sid, data) VALUES(?, ?, ?)",
                (self.project, session_id, json.dumps(data, ensure_ascii=False)),
            )

    def load(self, session_id: str) -> dict[str, Any]:
        row = self.db.execute(
            "SELECT data FROM sessions WHERE project = ? AND sid = ?",
            (self.project, session_id),
        ).fetchone()
        if row is None:
            raise ValueError(f"会话不存在: {session_id}")
        return json.loads(row[0])

    def recent(self, limit: int = 10) -> list[str]:
        rows = self.db.execute(
            "SELECT sid FROM sessions WHERE project = ? ORDER BY id DESC LIMIT ?",
            (self.project, max(1, limit)),
        ).fetchall()
        return [row[0] for row in rows]

    def close(self) -> None:
        if self._owns_db:
            self.db.close()
