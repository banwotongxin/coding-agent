"""F 模块：持久化审批与意图澄清通道（按 ID 精确唤醒，零丢包/零轮询，I4 / N3）。"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from typing import Any

from .db import Database


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS interaction_requests (
            id TEXT PRIMARY KEY,
            tenant_id TEXT NOT NULL DEFAULT 'local',
            run_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL,
            response_json TEXT NOT NULL DEFAULT '',
            responded_by TEXT NOT NULL DEFAULT '',
            expires_at REAL NOT NULL,
            created_at REAL NOT NULL,
            responded_at REAL
        );
        CREATE INDEX IF NOT EXISTS interactions_tenant_status
            ON interaction_requests(tenant_id, status, expires_at);
        CREATE INDEX IF NOT EXISTS interactions_run
            ON interaction_requests(tenant_id, run_id);
        """
    )


@dataclass
class _Waiter:
    event: threading.Event = field(default_factory=threading.Event)
    status: str = "pending"
    response: dict[str, Any] | None = None


class InteractionStore:
    """统一承接 approval（高危审批）与 clarification（意图澄清反问）。"""

    DOMAIN = "interactions"

    def __init__(self, database: Database, *, tenant_id: str = "local"):
        self.database = database
        self.tenant_id = tenant_id
        self._waiter_lock = threading.Lock()
        self._waiters: dict[str, _Waiter] = {}
        self.database.apply_migrations(self.DOMAIN, [(1, _migrate_v1)])

    def create(
        self,
        request_id: str,
        *,
        run_id: str,
        kind: str,
        payload: dict[str, Any],
        ttl_seconds: float = 600.0,
    ) -> dict[str, Any]:
        if kind not in ("approval", "clarification"):
            raise ValueError("kind 必须是 approval 或 clarification")
        now = time.time()
        expires_at = now + max(1.0, float(ttl_seconds))
        with self.database.lock, self.database.conn:
            self.database.conn.execute(
                """INSERT INTO interaction_requests
                   (id, tenant_id, run_id, kind, payload_json, status, expires_at, created_at)
                   VALUES(?, ?, ?, ?, ?, 'pending', ?, ?)""",
                (request_id, self.tenant_id, run_id, kind, json.dumps(payload, ensure_ascii=False), expires_at, now),
            )
        with self._waiter_lock:
            self._waiters[request_id] = _Waiter()
        return {
            "id": request_id,
            "tenant_id": self.tenant_id,
            "run_id": run_id,
            "kind": kind,
            "payload": payload,
            "status": "pending",
            "expires_at": expires_at,
            "created_at": now,
        }

    def get(self, request_id: str) -> dict[str, Any] | None:
        with self.database.lock:
            row = self.database.conn.execute(
                """SELECT id, tenant_id, run_id, kind, payload_json, status,
                          response_json, responded_by, expires_at, created_at, responded_at
                   FROM interaction_requests WHERE id = ? AND tenant_id = ?""",
                (request_id, self.tenant_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": row[0],
            "tenant_id": row[1],
            "run_id": row[2],
            "kind": row[3],
            "payload": json.loads(row[4]),
            "status": row[5],
            "response": json.loads(row[6]) if row[6] else None,
            "responded_by": row[7],
            "expires_at": row[8],
            "created_at": row[9],
            "responded_at": row[10],
        }

    def respond(
        self,
        request_id: str,
        response: dict[str, Any],
        *,
        responded_by: str = "",
    ) -> dict[str, Any]:
        now = time.time()
        with self.database.lock, self.database.conn:
            row = self.database.conn.execute(
                "SELECT status, expires_at FROM interaction_requests WHERE id = ? AND tenant_id = ?",
                (request_id, self.tenant_id),
            ).fetchone()
            if row is None:
                raise KeyError(f"交互请求不存在: {request_id}")
            status, expires_at = row
            if status != "pending":
                raise ValueError(f"交互请求已结束（当前状态：{status}）")
            if expires_at < now:
                self.database.conn.execute(
                    "UPDATE interaction_requests SET status = 'expired' WHERE id = ? AND tenant_id = ?",
                    (request_id, self.tenant_id),
                )
                raise TimeoutError("交互请求已过期")
            self.database.conn.execute(
                """UPDATE interaction_requests
                   SET status = 'responded', response_json = ?, responded_by = ?, responded_at = ?
                   WHERE id = ? AND tenant_id = ?""",
                (json.dumps(response, ensure_ascii=False), responded_by, now, request_id, self.tenant_id),
            )
        with self._waiter_lock:
            waiter = self._waiters.get(request_id)
            if waiter is not None:
                waiter.status = "responded"
                waiter.response = dict(response)
                waiter.event.set()
        updated = self.get(request_id)
        assert updated is not None
        return updated

    def wait(
        self,
        request_id: str,
        cancel: threading.Event,
        *,
        timeout: float = 600.0,
    ) -> tuple[str, dict[str, Any] | None]:
        """阻塞等待指定 ID 的响应（零轮询 Event 唤醒 + 取消检查 + TTL 过期）。"""
        deadline = time.monotonic() + max(0.05, float(timeout))
        with self._waiter_lock:
            waiter = self._waiters.get(request_id)
        try:
            while True:
                if cancel.is_set():
                    self._mark_status(request_id, "cancelled")
                    return "cancelled", None
                if waiter is not None and waiter.event.is_set():
                    return waiter.status, waiter.response
                # 兜底：若响应来自另一进程/实例（共享数据库），短间隔检查一次 DB。
                current = self.get(request_id)
                if current is not None and current["status"] != "pending":
                    return current["status"], current["response"]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._mark_status(request_id, "expired")
                    return "expired", None
                step = min(0.5, remaining)
                if waiter is not None:
                    waiter.event.wait(timeout=step)
                else:
                    cancel.wait(timeout=step)
        finally:
            with self._waiter_lock:
                self._waiters.pop(request_id, None)

    def _mark_status(self, request_id: str, status: str) -> None:
        with self.database.lock, self.database.conn:
            self.database.conn.execute(
                "UPDATE interaction_requests SET status = ? WHERE id = ? AND tenant_id = ? AND status = 'pending'",
                (status, request_id, self.tenant_id),
            )
        with self._waiter_lock:
            waiter = self._waiters.get(request_id)
            if waiter is not None:
                waiter.status = status
                waiter.event.set()

    def list_pending(self, *, run_id: str | None = None) -> list[dict[str, Any]]:
        now = time.time()
        clauses = ["tenant_id = ?", "status = 'pending'", "expires_at >= ?"]
        params: list[Any] = [self.tenant_id, now]
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        with self.database.lock:
            rows = self.database.conn.execute(
                f"""SELECT id, tenant_id, run_id, kind, payload_json, status, expires_at, created_at
                    FROM interaction_requests WHERE {' AND '.join(clauses)} ORDER BY created_at ASC""",
                params,
            ).fetchall()
        return [
            {
                "id": r[0],
                "tenant_id": r[1],
                "run_id": r[2],
                "kind": r[3],
                "payload": json.loads(r[4]),
                "status": r[5],
                "expires_at": r[6],
                "created_at": r[7],
            }
            for r in rows
        ]

    def cancel_for_run(self, run_id: str) -> int:
        with self.database.lock, self.database.conn:
            rows = self.database.conn.execute(
                "SELECT id FROM interaction_requests WHERE tenant_id = ? AND run_id = ? AND status = 'pending'",
                (self.tenant_id, run_id),
            ).fetchall()
            ids = [r[0] for r in rows]
            if ids:
                placeholders = ",".join("?" for _ in ids)
                self.database.conn.execute(
                    f"UPDATE interaction_requests SET status = 'cancelled' WHERE tenant_id = ? AND id IN ({placeholders})",
                    [self.tenant_id, *ids],
                )
        with self._waiter_lock:
            for req_id in ids:
                waiter = self._waiters.get(req_id)
                if waiter is not None:
                    waiter.status = "cancelled"
                    waiter.event.set()
        return len(ids)

    def expire_overdue(self) -> int:
        now = time.time()
        with self.database.lock, self.database.conn:
            cur = self.database.conn.execute(
                "UPDATE interaction_requests SET status = 'expired' WHERE tenant_id = ? AND status = 'pending' AND expires_at < ?",
                (self.tenant_id, now),
            )
            return cur.rowcount
