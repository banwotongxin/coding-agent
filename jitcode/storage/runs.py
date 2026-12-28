"""F 模块：runs 执行账本表与 Worker 租约/统计（N5 / N11）。"""
from __future__ import annotations

import sqlite3
import time
from typing import Any

from .db import Database

_RUN_COLUMNS = (
    "run_id",
    "tenant_id",
    "user_id",
    "project",
    "session_id",
    "parent_run_id",
    "intent_kind",
    "status",
    "verified",
    "agent_version",
    "prompt_version",
    "model_name",
    "policy_version",
    "prompt",
    "steps",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "estimated_cost",
    "error_type",
    "error_tool",
    "error_step",
    "error_summary",
    "trace_uri",
    "idempotency_key",
    "allow_training",
    "started_at",
    "finished_at",
    "lease_owner",
    "lease_expires_at",
)

_ALLOWED_UPDATE_FIELDS = frozenset({
    "status",
    "verified",
    "intent_kind",
    "steps",
    "input_tokens",
    "output_tokens",
    "cached_tokens",
    "estimated_cost",
    "error_type",
    "error_tool",
    "error_step",
    "error_summary",
    "trace_uri",
    "finished_at",
    "lease_owner",
    "lease_expires_at",
})


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY,
            run_id TEXT NOT NULL UNIQUE,
            tenant_id TEXT NOT NULL DEFAULT 'local',
            user_id TEXT NOT NULL DEFAULT 'local',
            project TEXT NOT NULL,
            session_id TEXT NOT NULL,
            parent_run_id TEXT NOT NULL DEFAULT '',
            intent_kind TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            verified INTEGER,
            agent_version TEXT NOT NULL DEFAULT '',
            prompt_version TEXT NOT NULL DEFAULT '',
            model_name TEXT NOT NULL DEFAULT '',
            policy_version TEXT NOT NULL DEFAULT '',
            prompt TEXT NOT NULL DEFAULT '',
            steps INTEGER NOT NULL DEFAULT 0,
            input_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            cached_tokens INTEGER NOT NULL DEFAULT 0,
            estimated_cost REAL NOT NULL DEFAULT 0,
            error_type TEXT NOT NULL DEFAULT '',
            error_tool TEXT NOT NULL DEFAULT '',
            error_step INTEGER,
            error_summary TEXT NOT NULL DEFAULT '',
            trace_uri TEXT NOT NULL DEFAULT '',
            idempotency_key TEXT NOT NULL DEFAULT '',
            allow_training INTEGER NOT NULL DEFAULT 0,
            started_at REAL NOT NULL,
            finished_at REAL,
            lease_owner TEXT NOT NULL DEFAULT '',
            lease_expires_at REAL
        );
        CREATE INDEX IF NOT EXISTS runs_tenant_time ON runs(tenant_id, project, started_at DESC, id DESC);
        CREATE INDEX IF NOT EXISTS runs_session ON runs(tenant_id, project, session_id, id DESC);
        CREATE INDEX IF NOT EXISTS runs_idempotency ON runs(tenant_id, idempotency_key);
        CREATE INDEX IF NOT EXISTS runs_lease ON runs(status, lease_expires_at);
        """
    )


def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    data = dict(zip(_RUN_COLUMNS, row))
    data["verified"] = None if data["verified"] is None else bool(data["verified"])
    data["allow_training"] = bool(data["allow_training"])
    return data


class RunStore:
    DOMAIN = "runs"

    def __init__(self, database: Database, project: str, *, tenant_id: str = "local"):
        self.database = database
        self.project = project
        self.tenant_id = tenant_id
        self.database.apply_migrations(self.DOMAIN, [(1, _migrate_v1)])

    def create(self, run: dict[str, Any]) -> None:
        now = time.time()
        values = (
            run["run_id"],
            run.get("tenant_id") or self.tenant_id,
            run.get("user_id") or "local",
            run.get("project") or self.project,
            run["session_id"],
            run.get("parent_run_id") or "",
            run.get("intent_kind") or "",
            run.get("status") or "queued",
            None if run.get("verified") is None else (1 if run["verified"] else 0),
            run.get("agent_version") or "",
            run.get("prompt_version") or "",
            run.get("model_name") or "",
            run.get("policy_version") or "",
            str(run.get("prompt") or "")[:4000],
            int(run.get("steps") or 0),
            int(run.get("input_tokens") or 0),
            int(run.get("output_tokens") or 0),
            int(run.get("cached_tokens") or 0),
            float(run.get("estimated_cost") or 0.0),
            run.get("error_type") or "",
            run.get("error_tool") or "",
            run.get("error_step"),
            str(run.get("error_summary") or "")[:1000],
            run.get("trace_uri") or "",
            run.get("idempotency_key") or "",
            1 if run.get("allow_training") else 0,
            float(run.get("started_at") or now),
            run.get("finished_at"),
            run.get("lease_owner") or "",
            run.get("lease_expires_at"),
        )
        placeholders = ",".join("?" for _ in _RUN_COLUMNS)
        cols = ",".join(_RUN_COLUMNS)
        with self.database.lock, self.database.conn:
            self.database.conn.execute(f"INSERT INTO runs({cols}) VALUES({placeholders})", values)

    def get(self, run_id: str) -> dict[str, Any] | None:
        cols = ",".join(_RUN_COLUMNS)
        with self.database.lock:
            row = self.database.conn.execute(
                f"SELECT {cols} FROM runs WHERE run_id = ? AND tenant_id = ?",
                (run_id, self.tenant_id),
            ).fetchone()
        return _row_to_dict(row) if row else None

    def find_by_idempotency_key(self, idempotency_key: str) -> dict[str, Any] | None:
        if not idempotency_key:
            return None
        cols = ",".join(_RUN_COLUMNS)
        with self.database.lock:
            row = self.database.conn.execute(
                f"SELECT {cols} FROM runs WHERE tenant_id = ? AND idempotency_key = ? ORDER BY id DESC LIMIT 1",
                (self.tenant_id, idempotency_key),
            ).fetchone()
        return _row_to_dict(row) if row else None

    def update(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        assignments: list[str] = []
        params: list[Any] = []
        for key, value in fields.items():
            if key not in _ALLOWED_UPDATE_FIELDS:
                raise ValueError(f"不允许更新 runs 字段：{key}")
            if key == "verified":
                value = None if value is None else (1 if value else 0)
            elif key == "error_summary":
                value = str(value or "")[:1000]
            assignments.append(f"{key} = ?")
            params.append(value)
        params.extend([run_id, self.tenant_id])
        with self.database.lock, self.database.conn:
            self.database.conn.execute(
                f"UPDATE runs SET {', '.join(assignments)} WHERE run_id = ? AND tenant_id = ?",
                params,
            )

    def heartbeat_lease(self, run_id: str, worker_id: str, *, lease_seconds: float = 30.0) -> bool:
        expires_at = time.time() + max(5.0, float(lease_seconds))
        with self.database.lock, self.database.conn:
            cur = self.database.conn.execute(
                """UPDATE runs SET lease_owner = ?, lease_expires_at = ?
                   WHERE run_id = ? AND tenant_id = ? AND status = 'running'""",
                (worker_id, expires_at, run_id, self.tenant_id),
            )
            return cur.rowcount > 0

    def reap_stale_runs(self, *, now: float | None = None) -> list[str]:
        ts = time.time() if now is None else now
        with self.database.lock, self.database.conn:
            rows = self.database.conn.execute(
                """SELECT run_id FROM runs
                   WHERE tenant_id = ? AND status = 'running'
                     AND lease_expires_at IS NOT NULL AND lease_expires_at < ?""",
                (self.tenant_id, ts),
            ).fetchall()
            reaped = [row[0] for row in rows]
            if reaped:
                placeholders = ",".join("?" for _ in reaped)
                self.database.conn.execute(
                    f"""UPDATE runs
                        SET status = 'blocked', verified = 0, error_type = 'worker_lost',
                            error_summary = 'Worker 心跳租约超时，请检查工作区实际状态',
                            finished_at = ?, lease_expires_at = NULL
                        WHERE tenant_id = ? AND run_id IN ({placeholders})""",
                    [ts, self.tenant_id, *reaped],
                )
        return reaped

    def list_runs(
        self,
        *,
        session_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses = ["tenant_id = ?", "project = ?"]
        params: list[Any] = [self.tenant_id, self.project]
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        params.append(max(1, int(limit)))
        cols = ",".join(_RUN_COLUMNS)
        with self.database.lock:
            rows = self.database.conn.execute(
                f"SELECT {cols} FROM runs WHERE {' AND '.join(clauses)} ORDER BY started_at DESC, id DESC LIMIT ?",
                params,
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def stats(self, *, since: float | None = None) -> dict[str, Any]:
        clauses = ["tenant_id = ?", "project = ?"]
        params: list[Any] = [self.tenant_id, self.project]
        if since is not None:
            clauses.append("started_at >= ?")
            params.append(float(since))
        where = " AND ".join(clauses)
        with self.database.lock:
            rows = self.database.conn.execute(
                f"SELECT status, COUNT(*), COALESCE(AVG(steps), 0), COALESCE(SUM(estimated_cost), 0), COALESCE(SUM(input_tokens + output_tokens), 0) FROM runs WHERE {where} GROUP BY status",
                params,
            ).fetchall()
        by_status: dict[str, int] = {}
        total = 0
        total_cost = 0.0
        total_tokens = 0
        weighted_steps = 0.0
        for st, cnt, avg_steps, cost, toks in rows:
            by_status[st] = int(cnt)
            total += int(cnt)
            weighted_steps += float(avg_steps) * int(cnt)
            total_cost += float(cost)
            total_tokens += int(toks)
        completed = by_status.get("completed", 0)
        return {
            "total": total,
            "by_status": by_status,
            "success_rate": round(completed / total, 4) if total else 0.0,
            "avg_steps": round(weighted_steps / total, 2) if total else 0.0,
            "total_tokens": total_tokens,
            "total_estimated_cost": round(total_cost, 6),
        }

    def spent_since(self, since: float) -> float:
        with self.database.lock:
            row = self.database.conn.execute(
                "SELECT COALESCE(SUM(estimated_cost), 0) FROM runs WHERE tenant_id = ? AND started_at >= ?",
                (self.tenant_id, float(since)),
            ).fetchone()
        return float(row[0] or 0.0)
