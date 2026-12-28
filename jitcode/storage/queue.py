"""F 模块：SQLite 原子租约任务队列（语义对齐 PostgreSQL FOR UPDATE SKIP LOCKED，N2 / N11）。"""
from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from .db import Database


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS task_queue (
            run_id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL DEFAULT 'local',
            payload_json TEXT NOT NULL,
            priority INTEGER NOT NULL DEFAULT 0,
            status TEXT NOT NULL DEFAULT 'queued',
            worker_id TEXT NOT NULL DEFAULT '',
            lease_expires_at REAL,
            attempts INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS task_queue_claim
            ON task_queue(status, priority DESC, created_at ASC);
        """
    )


class SqliteTaskQueue:
    DOMAIN = "task_queue"

    def __init__(self, database: Database):
        self.database = database
        self.database.apply_migrations(self.DOMAIN, [(1, _migrate_v1)])

    def enqueue(
        self,
        run_id: str,
        *,
        tenant_id: str = "local",
        payload: dict[str, Any],
        priority: int = 0,
    ) -> None:
        now = time.time()
        with self.database.lock, self.database.conn:
            self.database.conn.execute(
                """INSERT OR IGNORE INTO task_queue
                   (run_id, tenant_id, payload_json, priority, status, attempts, created_at, updated_at)
                   VALUES(?, ?, ?, ?, 'queued', 0, ?, ?)""",
                (run_id, tenant_id, json.dumps(payload, ensure_ascii=False), int(priority), now, now),
            )

    def claim(self, worker_id: str, *, lease_seconds: float = 30.0) -> dict[str, Any] | None:
        now = time.time()
        expires_at = now + max(5.0, float(lease_seconds))
        with self.database.lock:
            try:
                self.database.conn.execute("BEGIN IMMEDIATE")
                row = self.database.conn.execute(
                    """SELECT run_id, tenant_id, payload_json, attempts
                       FROM task_queue
                       WHERE status = 'queued'
                          OR (status = 'claimed' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?)
                       ORDER BY priority DESC, created_at ASC LIMIT 1""",
                    (now,),
                ).fetchone()
                if row is None:
                    self.database.conn.commit()
                    return None
                run_id, tenant_id, payload_json, attempts = row
                self.database.conn.execute(
                    """UPDATE task_queue
                       SET status = 'claimed', worker_id = ?, lease_expires_at = ?,
                           attempts = ?, updated_at = ?
                       WHERE run_id = ?""",
                    (worker_id, expires_at, attempts + 1, now, run_id),
                )
                self.database.conn.commit()
            except Exception:
                self.database.conn.rollback()
                raise
        return {
            "run_id": run_id,
            "tenant_id": tenant_id,
            "payload": json.loads(payload_json),
            "attempts": attempts + 1,
            "lease_expires_at": expires_at,
        }

    def claim_by_id(self, run_id: str, worker_id: str, *, lease_seconds: float = 30.0) -> dict[str, Any] | None:
        now = time.time()
        expires_at = now + max(5.0, float(lease_seconds))
        with self.database.lock:
            try:
                self.database.conn.execute("BEGIN IMMEDIATE")
                row = self.database.conn.execute(
                    """SELECT tenant_id, payload_json, attempts
                       FROM task_queue
                       WHERE run_id = ?
                         AND (status = 'queued' OR (status = 'claimed' AND lease_expires_at IS NOT NULL AND lease_expires_at < ?))""",
                    (run_id, now),
                ).fetchone()
                if row is None:
                    self.database.conn.commit()
                    return None
                tenant_id, payload_json, attempts = row
                self.database.conn.execute(
                    """UPDATE task_queue
                       SET status = 'claimed', worker_id = ?, lease_expires_at = ?,
                           attempts = ?, updated_at = ?
                       WHERE run_id = ?""",
                    (worker_id, expires_at, attempts + 1, now, run_id),
                )
                self.database.conn.commit()
            except Exception:
                self.database.conn.rollback()
                raise
        return {
            "run_id": run_id,
            "tenant_id": tenant_id,
            "payload": json.loads(payload_json),
            "attempts": attempts + 1,
            "lease_expires_at": expires_at,
        }

    def complete(self, run_id: str, *, status: str = "done") -> None:
        with self.database.lock, self.database.conn:
            self.database.conn.execute(
                "UPDATE task_queue SET status = ?, lease_expires_at = NULL, updated_at = ? WHERE run_id = ?",
                (status, time.time(), run_id),
            )

    def cancel(self, run_id: str) -> bool:
        with self.database.lock, self.database.conn:
            cur = self.database.conn.execute(
                "UPDATE task_queue SET status = 'cancelled', lease_expires_at = NULL, updated_at = ? WHERE run_id = ? AND status IN ('queued', 'claimed')",
                (time.time(), run_id),
            )
            return cur.rowcount > 0

    def pending_count(self) -> int:
        with self.database.lock:
            row = self.database.conn.execute(
                "SELECT COUNT(*) FROM task_queue WHERE status = 'queued'"
            ).fetchone()
        return int(row[0] or 0)
