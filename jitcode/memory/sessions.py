"""F 板块：项目隔离的会话持久化与管理。"""
from __future__ import annotations

import json
import time

from .db import Database


def _derive_title(data: dict) -> str:
    dialog = data.get('dialog')
    if isinstance(dialog, list) and dialog:
        first = str(dialog[0]).strip().splitlines()[0].strip()
        return first[:80]
    return ''


class SessionStore:
    def __init__(self, database: Database, project: str):
        self.database = database
        self.project = project

    def save(self, session_id: str, data: dict) -> None:
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError('session_id 必须是非空字符串')
        now = time.time()
        title = _derive_title(data)
        status = str(data.get('status') or '')
        payload = json.dumps(data, ensure_ascii=False)
        with self.database.lock, self.database.conn:
            existing = self.database.conn.execute(
                'SELECT created_at FROM sessions WHERE project=? AND sid=?',
                (self.project, session_id),
            ).fetchone()
            created_at = existing[0] if existing and existing[0] else now
            if existing is None:
                self.database.conn.execute(
                    '''INSERT INTO sessions(project, sid, data, title, status, created_at, updated_at)
                       VALUES(?, ?, ?, ?, ?, ?, ?)''',
                    (self.project, session_id, payload, title, status, created_at, now),
                )
            else:
                self.database.conn.execute(
                    '''UPDATE sessions SET data=?, title=?, status=?, created_at=?, updated_at=?
                       WHERE project=? AND sid=?''',
                    (payload, title, status, created_at, now, self.project, session_id),
                )

    def load(self, session_id: str) -> dict:
        with self.database.lock:
            row = self.database.conn.execute(
                'SELECT data FROM sessions WHERE project=? AND sid=?',
                (self.project, session_id),
            ).fetchone()
        if row is None:
            raise ValueError(f'会话不存在: {session_id}')
        return json.loads(row[0])

    def exists(self, session_id: str) -> bool:
        with self.database.lock:
            row = self.database.conn.execute(
                'SELECT 1 FROM sessions WHERE project=? AND sid=?',
                (self.project, session_id),
            ).fetchone()
        return row is not None

    def delete(self, session_id: str) -> bool:
        with self.database.lock, self.database.conn:
            cursor = self.database.conn.execute(
                'DELETE FROM sessions WHERE project=? AND sid=?',
                (self.project, session_id),
            )
            return cursor.rowcount > 0

    def recent(self, limit: int = 10) -> list[str]:
        with self.database.lock:
            rows = self.database.conn.execute(
                '''SELECT sid FROM sessions WHERE project=?
                   ORDER BY updated_at DESC, id DESC LIMIT ?''',
                (self.project, max(1, int(limit))),
            ).fetchall()
        return [row[0] for row in rows]

    def list_sessions(self, limit: int = 20) -> list[dict]:
        with self.database.lock:
            rows = self.database.conn.execute(
                '''SELECT sid, title, status, created_at, updated_at, data
                   FROM sessions WHERE project=?
                   ORDER BY updated_at DESC, id DESC LIMIT ?''',
                (self.project, max(1, int(limit))),
            ).fetchall()
        items = []
        for sid, title, status, created_at, updated_at, raw in rows:
            try:
                data = json.loads(raw)
            except (TypeError, ValueError):
                data = {}
            changes = data.get('changes')
            items.append({
                'session_id': sid,
                'title': title or _derive_title(data),
                'status': status or str(data.get('status') or ''),
                'verified': data.get('verified'),
                'tokens': data.get('tokens', 0),
                'changed_files': len(changes) if isinstance(changes, dict) else 0,
                'created_at': created_at or 0.0,
                'updated_at': updated_at or 0.0,
            })
        return items
