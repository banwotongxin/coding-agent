"""项目隔离与多租户兼容的 SQLite 会话持久化仓储（I5 / I6 / I7）。"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

from ..domain.context import DEFAULT_TENANT_ID, DEFAULT_USER_ID, compute_scoped_project_hash
from .db import Database, table_columns


def compute_project_hash(root: Path, tenant_id: str = DEFAULT_TENANT_ID) -> str:
    return compute_scoped_project_hash(root, tenant_id=tenant_id)


def _derive_title(data: dict[str, Any]) -> str:
    dialog = data.get("dialog")
    if isinstance(dialog, list) and dialog:
        first_line = str(dialog[0]).strip().splitlines()[0].strip()
        return first_line[:80]
    return ""


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY,
            project TEXT NOT NULL,
            sid TEXT NOT NULL,
            data TEXT NOT NULL,
            UNIQUE(project, sid)
        );
        """
    )


def _migrate_v2(conn: sqlite3.Connection) -> None:
    existing = table_columns(conn, "sessions")
    additions = {
        "tenant_id": "TEXT NOT NULL DEFAULT 'local'",
        "user_id": "TEXT NOT NULL DEFAULT 'local'",
        "title": "TEXT NOT NULL DEFAULT ''",
        "status": "TEXT NOT NULL DEFAULT ''",
        "created_at": "REAL NOT NULL DEFAULT 0",
        "updated_at": "REAL NOT NULL DEFAULT 0",
    }
    for col, ddl in additions.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE sessions ADD COLUMN {col} {ddl}")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS sessions_tenant_project_updated "
        "ON sessions(tenant_id, project, updated_at DESC, id DESC)"
    )


SESSION_MIGRATIONS = [
    (1, _migrate_v1),
    (2, _migrate_v2),
]


class SessionStore:
    """保持与原 SessionStore(root, db=None, path=None) 构造完全兼容，新增锁/WAL/多租户/检索/清理。"""

    DOMAIN = "sessions"

    def __init__(
        self,
        root: Path,
        db: sqlite3.Connection | None = None,
        path: str | Path | None = None,
        *,
        database: Database | None = None,
        tenant_id: str = DEFAULT_TENANT_ID,
        lock: threading.RLock | None = None,
    ):
        self.tenant_id = (tenant_id or DEFAULT_TENANT_ID).strip()
        self.project = compute_project_hash(root, tenant_id=self.tenant_id)
        if database is not None:
            self.database = database
            self._owns_db = False
        elif db is not None:
            self.database = Database(conn=db, lock=lock)
            self._owns_db = False
        else:
            self.database = Database(path=path, lock=lock)
            self._owns_db = True
        self.db = self.database.conn
        self.database.apply_migrations(self.DOMAIN, SESSION_MIGRATIONS)

    def save(self, session_id: str, data: dict[str, Any], *, user_id: str = DEFAULT_USER_ID) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id 必须是非空字符串")
        now = time.time()
        title = _derive_title(data)
        status = str(data.get("status") or "")
        payload = json.dumps(data, ensure_ascii=False)
        with self.database.lock, self.database.conn:
            row = self.database.conn.execute(
                "SELECT created_at, title FROM sessions WHERE project = ? AND sid = ? AND tenant_id = ?",
                (self.project, session_id, self.tenant_id),
            ).fetchone()
            created_at = row[0] if row and row[0] else now
            final_title = row[1] if row and row[1] else title
            if row is None:
                self.database.conn.execute(
                    """INSERT INTO sessions(project, sid, data, tenant_id, user_id, title, status, created_at, updated_at)
                       VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (self.project, session_id, payload, self.tenant_id, user_id, final_title, status, created_at, now),
                )
            else:
                self.database.conn.execute(
                    """UPDATE sessions
                       SET data = ?, user_id = ?, title = ?, status = ?, created_at = ?, updated_at = ?
                       WHERE project = ? AND sid = ? AND tenant_id = ?""",
                    (payload, user_id, final_title, status, created_at, now, self.project, session_id, self.tenant_id),
                )

    def load(self, session_id: str) -> dict[str, Any]:
        with self.database.lock:
            row = self.database.conn.execute(
                "SELECT data FROM sessions WHERE project = ? AND sid = ? AND tenant_id = ?",
                (self.project, session_id, self.tenant_id),
            ).fetchone()
        if row is None:
            raise ValueError(f"会话不存在: {session_id}")
        return json.loads(row[0])

    def exists(self, session_id: str) -> bool:
        with self.database.lock:
            row = self.database.conn.execute(
                "SELECT 1 FROM sessions WHERE project = ? AND sid = ? AND tenant_id = ?",
                (self.project, session_id, self.tenant_id),
            ).fetchone()
        return row is not None

    def rename(self, session_id: str, title: str) -> bool:
        cleaned = " ".join(str(title or "").split())[:80]
        if not cleaned:
            raise ValueError("title 必须是非空字符串")
        with self.database.lock, self.database.conn:
            cursor = self.database.conn.execute(
                "UPDATE sessions SET title = ?, updated_at = ? WHERE project = ? AND sid = ? AND tenant_id = ?",
                (cleaned, time.time(), self.project, session_id, self.tenant_id),
            )
            return cursor.rowcount > 0

    def delete(self, session_id: str) -> bool:
        with self.database.lock, self.database.conn:
            cursor = self.database.conn.execute(
                "DELETE FROM sessions WHERE project = ? AND sid = ? AND tenant_id = ?",
                (self.project, session_id, self.tenant_id),
            )
            return cursor.rowcount > 0

    def recent(self, limit: int = 10) -> list[str]:
        with self.database.lock:
            rows = self.database.conn.execute(
                """SELECT sid FROM sessions
                   WHERE project = ? AND tenant_id = ?
                   ORDER BY updated_at DESC, id DESC LIMIT ?""",
                (self.project, self.tenant_id, max(1, int(limit))),
            ).fetchall()
        return [row[0] for row in rows]

    def list_sessions(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses = ["project = ?", "tenant_id = ?"]
        params: list[Any] = [self.project, self.tenant_id]
        if status:
            clauses.append("status = ?")
            params.append(status)
        if query and query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(title LIKE ? OR data LIKE ?)")
            params.extend([like, like])
        params.extend([max(1, int(limit)), max(0, int(offset))])
        sql = f"""SELECT sid, user_id, title, status, created_at, updated_at, data
                  FROM sessions WHERE {' AND '.join(clauses)}
                  ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?"""
        with self.database.lock:
            rows = self.database.conn.execute(sql, params).fetchall()
        items: list[dict[str, Any]] = []
        for sid, user_id, title, st, created_at, updated_at, raw in rows:
            try:
                data = json.loads(raw)
            except (TypeError, ValueError):
                data = {}
            changes = data.get("changes")
            items.append(
                {
                    "session_id": sid,
                    "tenant_id": self.tenant_id,
                    "user_id": user_id,
                    "title": title or _derive_title(data),
                    "status": st or str(data.get("status") or ""),
                    "verified": data.get("verified"),
                    "tokens": data.get("tokens", 0),
                    "changed_files": len(changes) if isinstance(changes, dict) else 0,
                    "created_at": created_at or 0.0,
                    "updated_at": updated_at or 0.0,
                }
            )
        return items

    def prune(self, *, max_sessions: int | None = None, max_age_days: float | None = None) -> int:
        deleted = 0
        with self.database.lock, self.database.conn:
            if max_age_days is not None and max_age_days >= 0:
                cutoff = time.time() - max_age_days * 86400.0
                cur = self.database.conn.execute(
                    "DELETE FROM sessions WHERE project = ? AND tenant_id = ? AND updated_at > 0 AND updated_at < ?",
                    (self.project, self.tenant_id, cutoff),
                )
                deleted += cur.rowcount
            if max_sessions is not None and max_sessions >= 0:
                cur = self.database.conn.execute(
                    """DELETE FROM sessions WHERE project = ? AND tenant_id = ? AND id NOT IN (
                           SELECT id FROM sessions WHERE project = ? AND tenant_id = ?
                           ORDER BY updated_at DESC, id DESC LIMIT ?
                       )""",
                    (self.project, self.tenant_id, self.project, self.tenant_id, int(max_sessions)),
                )
                deleted += cur.rowcount
        return deleted

    def close(self) -> None:
        if self._owns_db:
            self.database.close()
