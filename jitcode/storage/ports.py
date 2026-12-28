"""F 模块：存储与队列端口协议（用于 SQLite -> PostgreSQL 零重写切换，I5 / N2）。"""
from __future__ import annotations

from typing import Any, Protocol


class SessionRepo(Protocol):
    def save(self, session_id: str, data: dict[str, Any], *, user_id: str = "local") -> None: ...
    def load(self, session_id: str) -> dict[str, Any]: ...
    def exists(self, session_id: str) -> bool: ...
    def delete(self, session_id: str) -> bool: ...
    def rename(self, session_id: str, title: str) -> bool: ...
    def recent(self, limit: int = 10) -> list[str]: ...
    def list_sessions(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]: ...


class RunRepo(Protocol):
    def create(self, run: dict[str, Any]) -> None: ...
    def get(self, run_id: str) -> dict[str, Any] | None: ...
    def update(self, run_id: str, **fields: Any) -> None: ...
    def list_runs(
        self,
        *,
        session_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]: ...
    def stats(self, *, since: float | None = None) -> dict[str, Any]: ...
    def spent_since(self, since: float) -> float: ...


class InteractionRepo(Protocol):
    def create(
        self,
        request_id: str,
        *,
        run_id: str,
        kind: str,
        payload: dict[str, Any],
        ttl_seconds: float,
    ) -> dict[str, Any]: ...
    def respond(self, request_id: str, response: dict[str, Any], *, responded_by: str = "") -> dict[str, Any]: ...
    def get(self, request_id: str) -> dict[str, Any] | None: ...
    def list_pending(self, *, run_id: str | None = None) -> list[dict[str, Any]]: ...
    def cancel_for_run(self, run_id: str) -> int: ...


class FeedbackRepo(Protocol):
    def add(
        self,
        *,
        run_id: str,
        kind: str,
        user_id: str = "local",
        score: float | None = None,
        comment: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    def list_for_run(self, run_id: str) -> list[dict[str, Any]]: ...
    def list_recent(self, *, limit: int = 100) -> list[dict[str, Any]]: ...


class PolicyVersionRepo(Protocol):
    def create(
        self,
        version_id: str,
        *,
        kind: str,
        scope: str = "global",
        artifact_uri: str = "",
        eval_report: dict[str, Any] | None = None,
        created_by: str = "",
    ) -> dict[str, Any]: ...
    def transition(
        self,
        version_id: str,
        status: str,
        *,
        rollout_pct: int | None = None,
        eval_report: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...
    def resolve(self, kind: str, *, scope: str = "global", bucket: int = 0) -> dict[str, Any] | None: ...
    def list_versions(self, *, kind: str | None = None, scope: str | None = None) -> list[dict[str, Any]]: ...


class TaskQueuePort(Protocol):
    def enqueue(self, run_id: str, *, tenant_id: str, payload: dict[str, Any], priority: int = 0) -> None: ...
    def claim(self, worker_id: str, *, lease_seconds: float = 30.0) -> dict[str, Any] | None: ...
    def complete(self, run_id: str, *, status: str = "done") -> None: ...
    def cancel(self, run_id: str) -> bool: ...
