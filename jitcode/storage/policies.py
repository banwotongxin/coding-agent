"""F 模块：策略/提示/经验发布版本库（灰度发布与一键回滚，N9 / N10）。"""
from __future__ import annotations

import json
import sqlite3
import time
from typing import Any

from .db import Database

POLICY_STATUSES = ("candidate", "shadow", "canary", "active", "rolled_back")


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS policy_versions (
            version_id TEXT PRIMARY KEY,
            kind TEXT NOT NULL,
            scope TEXT NOT NULL DEFAULT 'global',
            status TEXT NOT NULL DEFAULT 'candidate',
            artifact_uri TEXT NOT NULL DEFAULT '',
            eval_report_json TEXT NOT NULL DEFAULT '{}',
            rollout_pct INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL,
            promoted_at REAL,
            created_by TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS policy_kind_scope_status
            ON policy_versions(kind, scope, status, created_at DESC);
        """
    )


def _row_to_dict(row: tuple[Any, ...]) -> dict[str, Any]:
    return {
        "version_id": row[0],
        "kind": row[1],
        "scope": row[2],
        "status": row[3],
        "artifact_uri": row[4],
        "eval_report": json.loads(row[5]) if row[5] else {},
        "rollout_pct": row[6],
        "created_at": row[7],
        "promoted_at": row[8],
        "created_by": row[9],
    }


class PolicyVersionStore:
    DOMAIN = "policies"

    def __init__(self, database: Database):
        self.database = database
        self.database.apply_migrations(self.DOMAIN, [(1, _migrate_v1)])

    def create(
        self,
        version_id: str,
        *,
        kind: str,
        scope: str = "global",
        artifact_uri: str = "",
        eval_report: dict[str, Any] | None = None,
        created_by: str = "",
    ) -> dict[str, Any]:
        now = time.time()
        report = eval_report or {}
        with self.database.lock, self.database.conn:
            self.database.conn.execute(
                """INSERT INTO policy_versions
                   (version_id, kind, scope, status, artifact_uri, eval_report_json, rollout_pct, created_at, created_by)
                   VALUES(?, ?, ?, 'candidate', ?, ?, 0, ?, ?)""",
                (version_id, kind, scope, artifact_uri, json.dumps(report, ensure_ascii=False), now, created_by),
            )
        return self.get(version_id)  # type: ignore[return-value]

    def get(self, version_id: str) -> dict[str, Any] | None:
        with self.database.lock:
            row = self.database.conn.execute(
                """SELECT version_id, kind, scope, status, artifact_uri, eval_report_json,
                          rollout_pct, created_at, promoted_at, created_by
                   FROM policy_versions WHERE version_id = ?""",
                (version_id,),
            ).fetchone()
        return _row_to_dict(row) if row else None

    def transition(
        self,
        version_id: str,
        status: str,
        *,
        rollout_pct: int | None = None,
        eval_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if status not in POLICY_STATUSES:
            raise ValueError(f"status 必须是 {POLICY_STATUSES}")
        now = time.time()
        with self.database.lock, self.database.conn:
            current = self.get(version_id)
            if current is None:
                raise KeyError(f"策略版本不存在: {version_id}")
            pct = current["rollout_pct"] if rollout_pct is None else max(0, min(100, int(rollout_pct)))
            report = current["eval_report"] if eval_report is None else eval_report
            promoted_at = current["promoted_at"]
            if status == "active":
                pct = 100
                promoted_at = now
                # 同一 kind + scope 下原 active 降级为 rolled_back，保障唯一 active。
                self.database.conn.execute(
                    """UPDATE policy_versions SET status = 'rolled_back', rollout_pct = 0
                       WHERE kind = ? AND scope = ? AND status = 'active' AND version_id != ?""",
                    (current["kind"], current["scope"], version_id),
                )
            elif status == "rolled_back":
                pct = 0
            self.database.conn.execute(
                """UPDATE policy_versions
                   SET status = ?, rollout_pct = ?, eval_report_json = ?, promoted_at = ?
                   WHERE version_id = ?""",
                (status, pct, json.dumps(report, ensure_ascii=False), promoted_at, version_id),
            )
        return self.get(version_id)  # type: ignore[return-value]

    def rollback_active(self, kind: str, *, scope: str = "global") -> dict[str, Any] | None:
        """一键回滚当前 active 到最近一个非 candidate 的历史版本。"""
        with self.database.lock, self.database.conn:
            rows = self.database.conn.execute(
                """SELECT version_id, status FROM policy_versions
                   WHERE kind = ? AND scope = ? AND status IN ('active', 'rolled_back')
                   ORDER BY COALESCE(promoted_at, created_at) DESC, created_at DESC""",
                (kind, scope),
            ).fetchall()
        active_id = next((r[0] for r in rows if r[1] == "active"), None)
        prev_id = next((r[0] for r in rows if r[0] != active_id and r[1] == "rolled_back"), None)
        if active_id is None:
            return None
        self.transition(active_id, "rolled_back")
        if prev_id is not None:
            return self.transition(prev_id, "active")
        return None

    def resolve(self, kind: str, *, scope: str = "global", bucket: int = 0) -> dict[str, Any] | None:
        """优先命中灰度 canary（bucket < rollout_pct），否则回退到 active。"""
        versions = self.list_versions(kind=kind, scope=scope)
        for v in versions:
            if v["status"] == "canary" and 0 <= bucket < v["rollout_pct"]:
                return v
        for v in versions:
            if v["status"] == "active":
                return v
        return None

    def list_versions(self, *, kind: str | None = None, scope: str | None = None) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if kind is not None:
            clauses.append("kind = ?")
            params.append(kind)
        if scope is not None:
            clauses.append("scope = ?")
            params.append(scope)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self.database.lock:
            rows = self.database.conn.execute(
                f"""SELECT version_id, kind, scope, status, artifact_uri, eval_report_json,
                           rollout_pct, created_at, promoted_at, created_by
                    FROM policy_versions {where} ORDER BY created_at DESC""",
                params,
            ).fetchall()
        return [_row_to_dict(row) for row in rows]
