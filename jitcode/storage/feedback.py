"""F 模块：显式与隐式用户反馈表（自迭代监督信号，N6）。"""
from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from .db import Database

VALID_FEEDBACK_KINDS = frozenset({
    "accept",
    "reject",
    "undo",
    "rating",
    "manual_edit_diff",
})


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY,
            tenant_id TEXT NOT NULL DEFAULT 'local',
            user_id TEXT NOT NULL DEFAULT 'local',
            run_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            score REAL,
            comment TEXT NOT NULL DEFAULT '',
            metadata_json TEXT NOT NULL DEFAULT '{}',
            created_at REAL NOT NULL
        );
        CREATE INDEX IF NOT EXISTS feedback_tenant_run ON feedback(tenant_id, run_id, id DESC);
        """
    )


class FeedbackStore:
    DOMAIN = "feedback"

    def __init__(self, database: Database, *, tenant_id: str = "local"):
        self.database = database
        self.tenant_id = tenant_id
        self.database.apply_migrations(self.DOMAIN, [(1, _migrate_v1)])

    def add(
        self,
        *,
        run_id: str,
        kind: str,
        user_id: str = "local",
        score: float | None = None,
        comment: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if kind not in VALID_FEEDBACK_KINDS:
            raise ValueError(f"feedback kind 必须是 {sorted(VALID_FEEDBACK_KINDS)}")
        if score is not None and not (-1.0 <= float(score) <= 5.0):
            raise ValueError("score 必须在 -1.0 至 5.0 之间")
        now = time.time()
        meta = metadata or {}
        with self.database.lock, self.database.conn:
            cur = self.database.conn.execute(
                """INSERT INTO feedback
                   (tenant_id, user_id, run_id, kind, score, comment, metadata_json, created_at)
                   VALUES(?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.tenant_id,
                    user_id,
                    run_id,
                    kind,
                    None if score is None else float(score),
                    str(comment or "")[:2000],
                    json.dumps(meta, ensure_ascii=False),
                    now,
                ),
            )
            fid = cur.lastrowid
        return {
            "id": fid,
            "tenant_id": self.tenant_id,
            "user_id": user_id,
            "run_id": run_id,
            "kind": kind,
            "score": score,
            "comment": str(comment or "")[:2000],
            "metadata": meta,
            "created_at": now,
        }

    def list_for_run(self, run_id: str) -> list[dict[str, Any]]:
        with self.database.lock:
            rows = self.database.conn.execute(
                """SELECT id, tenant_id, user_id, run_id, kind, score, comment, metadata_json, created_at
                   FROM feedback WHERE tenant_id = ? AND run_id = ? ORDER BY id DESC""",
                (self.tenant_id, run_id),
            ).fetchall()
        return [
            {
                "id": r[0],
                "tenant_id": r[1],
                "user_id": r[2],
                "run_id": r[3],
                "kind": r[4],
                "score": r[5],
                "comment": r[6],
                "metadata": json.loads(r[7]) if r[7] else {},
                "created_at": r[8],
            }
            for r in rows
        ]

    def list_recent(self, *, limit: int = 100) -> list[dict[str, Any]]:
        with self.database.lock:
            rows = self.database.conn.execute(
                """SELECT id, tenant_id, user_id, run_id, kind, score, comment, metadata_json, created_at
                   FROM feedback WHERE tenant_id = ? ORDER BY id DESC LIMIT ?""",
                (self.tenant_id, max(1, int(limit))),
            ).fetchall()
        return [
            {
                "id": r[0],
                "tenant_id": r[1],
                "user_id": r[2],
                "run_id": r[3],
                "kind": r[4],
                "score": r[5],
                "comment": r[6],
                "metadata": json.loads(r[7]) if r[7] else {},
                "created_at": r[8],
            }
            for r in rows
        ]
