"""F 模块：统一后端业务服务 TaskService（同时服务 stdio JSON-RPC 与 HTTP REST+SSE）。"""
from __future__ import annotations

import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from ..agent import Agent, Budget
from ..config import ConfigProvider, DEFAULT_TRACE_DIR, Settings, bucket_percent
from ..domain.context import DEFAULT_TENANT_ID, RequestContext, compute_scoped_project_hash
from ..domain.events import (
    EVENT_APPROVAL_REQUIRED,
    EVENT_CLARIFICATION_REQUIRED,
    EVENT_TASK_FINISHED,
    EVENT_TASK_QUEUED,
    EVENT_TASK_SUMMARY,
)
from ..events import CostTracker, EventBus, LocalJsonlTraceSink, QuotaExceededError, QuotaGuard, RunEventStream
from ..learning import Store
from ..storage import BackendStorage
from .protocol import (
    ERR_BUSY,
    ERR_INVALID_PARAMS,
    ERR_NOT_FOUND,
    ERR_QUOTA_EXCEEDED,
    ERR_TASK_FAILED,
    ProtocolError,
)


@dataclass
class _RunningTask:
    run_id: str
    tenant_id: str
    session_id: str
    cancel: threading.Event = field(default_factory=threading.Event)
    stream: RunEventStream = field(default_factory=RunEventStream)
    tracker: CostTracker | None = None
    started_at: float = field(default_factory=time.time)


class TaskService:
    """统一控制面 + Worker 执行编排（P1 同进程线程池 + SQLite 队列，P2 可换独立 Worker + PG）。"""

    def __init__(
        self,
        root: str | Path,
        *,
        settings: Settings | None = None,
        config_provider: ConfigProvider | None = None,
        storage: BackendStorage | None = None,
        agent_factory: Callable[..., Any] = Agent,
        store_factory: Callable[..., Any] = Store,
        worker_id: str | None = None,
        max_workers: int | None = None,
        disconnect_cancels: bool = False,
        on_event: Callable[[str, str, dict[str, Any]], None] | None = None,
    ):
        self.root = Path(root).resolve(strict=True)
        self.config_provider = config_provider or ConfigProvider(self.root)
        self._explicit_settings = settings
        active = self.settings()
        self.storage = storage or BackendStorage(self.root, path=active.db_path)
        self._owns_storage = storage is None
        self.agent_factory = agent_factory
        self.store_factory = store_factory
        self.worker_id = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self.disconnect_cancels = bool(disconnect_cancels)
        self.on_event = on_event

        self._lock = threading.RLock()
        self._running: dict[str, _RunningTask] = {}
        self._streams: dict[str, RunEventStream] = {}
        self._run_tenants: dict[str, str] = {}
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, int(max_workers or active.max_concurrent_tasks)),
            thread_name_prefix="jitcode-worker",
        )
        self._lifetime_tracker = CostTracker(
            cost_map=active.cost_map,
            cost_input_per_1m=active.cost_input_per_1m,
            cost_output_per_1m=active.cost_output_per_1m,
            cost_total_per_1m=active.cost_total_per_1m,
        )
        self._closed = False

    def settings(self) -> Settings:
        return self._explicit_settings or self.config_provider.get()

    def _tenant_storage(self, ctx: RequestContext) -> BackendStorage:
        if ctx.tenant_id == self.storage.tenant_id:
            return self.storage
        return self.storage.for_tenant(ctx.tenant_id)

    def _make_agent_store(self, ctx: RequestContext) -> Any:
        # 严格传递 tenant_id，保证多租户隔离与 BackendStorage 一致。
        db_path = None if self.storage.database.is_memory else self.storage.database.path
        try:
            return self.store_factory(self.root, path=db_path, tenant_id=ctx.tenant_id)
        except TypeError:
            try:
                return self.store_factory(self.root, path=db_path)
            except TypeError:
                return self.store_factory(self.root)

    def _resolve_policy_version(self, ctx: RequestContext, settings: Settings) -> str:
        bucket = bucket_percent(ctx.tenant_id, ctx.project_id or self.storage.project)
        picked = self.storage.policies.resolve("prompt", scope=f"tenant:{ctx.tenant_id}", bucket=bucket)
        if picked is None:
            picked = self.storage.policies.resolve("prompt", scope="global", bucket=bucket)
        return picked["version_id"] if picked else settings.prompt_version

    def _check_quota(self, ctx: RequestContext, ts: BackendStorage, settings: Settings) -> None:
        now = time.time()
        guard = QuotaGuard(
            max_daily_cost=settings.max_daily_cost,
            max_monthly_cost=settings.max_monthly_cost,
            global_circuit_breaker=settings.global_circuit_breaker,
        )
        daily = ts.runs.spent_since(now - 86400.0)
        monthly = ts.runs.spent_since(now - 30 * 86400.0)
        try:
            guard.check(ctx.tenant_id, daily_spent=daily, monthly_spent=monthly)
        except QuotaExceededError as exc:
            raise ProtocolError(ERR_QUOTA_EXCEEDED, str(exc), http_status=429) from None

    # ---- 任务创建 / 执行 / 取消 -----------------------------------------

    def create_task(
        self,
        ctx: RequestContext,
        prompt: str,
        *,
        session_id: str | None = None,
        readonly: bool = False,
        idempotency_key: str = "",
        intent_kind: str = "",
        sync_return: bool = False,
    ) -> dict[str, Any]:
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 24_000:
            raise ProtocolError(ERR_INVALID_PARAMS, "prompt 必须是 1 至 24000 字符的非空字符串")
        settings = self.settings()
        ts = self._tenant_storage(ctx)
        idem = idempotency_key or ctx.idempotency_key
        if idem:
            existing = ts.runs.find_by_idempotency_key(idem)
            if existing is not None:
                return {
                    "run_id": existing["run_id"],
                    "session_id": existing["session_id"],
                    "status": existing["status"],
                    "deduplicated": True,
                }

        self._check_quota(ctx, ts, settings)
        sid = session_id or uuid.uuid4().hex
        run_id = uuid.uuid4().hex
        policy_version = self._resolve_policy_version(ctx, settings)
        allow_training = bool(ctx.allow_training or settings.allow_training)
        effective_readonly = bool(settings.readonly or readonly)

        run_record = {
            "run_id": run_id,
            "tenant_id": ctx.tenant_id,
            "user_id": ctx.user_id,
            "project": ts.project,
            "session_id": sid,
            "intent_kind": intent_kind,
            "status": "queued",
            "agent_version": settings.agent_version,
            "prompt_version": settings.prompt_version,
            "policy_version": policy_version,
            "prompt": prompt,
            "idempotency_key": idem,
            "allow_training": allow_training,
        }
        ts.runs.create(run_record)
        ts.queue.enqueue(
            run_id,
            tenant_id=ctx.tenant_id,
            payload={
                "prompt": prompt,
                "session_id": sid,
                "readonly": effective_readonly,
                "user_id": ctx.user_id,
                "allow_training": allow_training,
                "policy_version": policy_version,
            },
        )
        stream = RunEventStream(max_events=settings.event_buffer_size)
        stream.append(EVENT_TASK_QUEUED, run_id=run_id, session_id=sid, status="queued")
        with self._lock:
            self._streams[run_id] = stream
            self._run_tenants[run_id] = ctx.tenant_id
        if self.on_event is not None:
            self.on_event(run_id, EVENT_TASK_QUEUED, {"run_id": run_id, "session_id": sid, "status": "queued"})

        future = self._pool.submit(self._run_worker, ctx, run_id, stream)
        if sync_return:
            future.result()
        return {"run_id": run_id, "session_id": sid, "status": "queued", "deduplicated": False}

    def _run_worker(self, ctx: RequestContext, run_id: str, stream: RunEventStream) -> None:
        settings = self.settings()
        ts = self._tenant_storage(ctx)
        claimed = ts.queue.claim_by_id(run_id, self.worker_id, lease_seconds=settings.lease_seconds)
        if claimed is None:
            stream.close()
            return
        payload = claimed["payload"]

        sid = payload["session_id"]
        cancel = threading.Event()
        tracker = CostTracker(
            cost_map=settings.cost_map,
            cost_input_per_1m=settings.cost_input_per_1m,
            cost_output_per_1m=settings.cost_output_per_1m,
            cost_total_per_1m=settings.cost_total_per_1m,
        )
        running = _RunningTask(
            run_id=run_id,
            tenant_id=ctx.tenant_id,
            session_id=sid,
            cancel=cancel,
            stream=stream,
            tracker=tracker,
        )
        with self._lock:
            self._running[run_id] = running

        ts.runs.update(
            run_id,
            status="running",
            lease_owner=self.worker_id,
            lease_expires_at=time.time() + settings.lease_seconds,
        )

        stop_hb = threading.Event()

        def heartbeat() -> None:
            interval = max(1.0, settings.lease_seconds / 3.0)
            while not stop_hb.wait(timeout=interval):
                ts.runs.heartbeat_lease(run_id, self.worker_id, lease_seconds=settings.lease_seconds)

        hb_thread = threading.Thread(target=heartbeat, daemon=True)
        hb_thread.start()

        bus = EventBus()
        tracker.attach(bus)
        self._lifetime_tracker.attach(bus)
        sink: LocalJsonlTraceSink | None = None
        if settings.trace_enabled:
            trace_dir = Path(settings.trace_dir) if settings.trace_dir else DEFAULT_TRACE_DIR
            sink = LocalJsonlTraceSink.in_directory(
                trace_dir,
                run_id=run_id,
                session_id=sid,
                tenant_id=ctx.tenant_id,
                project_id=ts.project,
                allow_training=bool(payload.get("allow_training", False)),
                redact=settings.trace_redact,
                max_bytes=settings.trace_max_bytes,
                max_files=settings.trace_max_files,
            )
            sink.attach(bus)

        def forward(event: Any) -> None:
            stream.append(event.name, **event.params)
            if self.on_event is not None:
                self.on_event(run_id, event.name, dict(event.params))

        bus.subscribe("*", forward)

        def approve(description: str) -> bool:
            req_id = uuid.uuid4().hex
            ts.interactions.create(
                req_id,
                run_id=run_id,
                kind="approval",
                payload={"description": description, "session_id": sid},
                ttl_seconds=settings.approval_timeout_seconds,
            )
            bus.publish(EVENT_APPROVAL_REQUIRED, id=req_id, run_id=run_id, description=description)
            st, resp = ts.interactions.wait(req_id, cancel, timeout=settings.approval_timeout_seconds)
            return st == "responded" and bool(resp and resp.get("allow") is True)

        def clarify(questions: list[dict[str, Any]]) -> dict[str, Any] | None:
            req_id = uuid.uuid4().hex
            ts.interactions.create(
                req_id,
                run_id=run_id,
                kind="clarification",
                payload={"questions": questions, "session_id": sid},
                ttl_seconds=settings.clarification_timeout_seconds,
            )
            bus.publish(EVENT_CLARIFICATION_REQUIRED, id=req_id, run_id=run_id, questions=questions)
            st, resp = ts.interactions.wait(req_id, cancel, timeout=settings.clarification_timeout_seconds)
            return resp if st == "responded" else None

        agent_store = self._make_agent_store(ctx)
        final_status = "blocked"
        final_verified = False
        error_type = ""
        error_tool = ""
        error_step: int | None = None
        error_summary = ""
        reply_text = ""
        steps_count = 0

        try:
            agent = self.agent_factory(
                self.root,
                approve,
                bus.as_emit(),
                store=agent_store,
                steps=settings.steps,
                learning=settings.learning,
                max_depth=settings.max_depth,
                budget=Budget(steps=settings.steps, tokens=settings.tokens, seconds=settings.seconds),
                max_parallel=settings.max_parallel,
                auto_review=settings.auto_review,
            )
            agent.cancel = cancel
            # 预留澄清回调，供后续 A 模块意图澄清门禁直接调用。
            setattr(agent, "clarify", clarify)
            reply_text = agent.run(payload["prompt"], sid, bool(payload.get("readonly", False)))
            last_res = getattr(agent, "last_result", None)
            if last_res is not None:
                final_status = str(last_res.status)
                final_verified = bool(last_res.verified)
                steps_count = int(last_res.steps)
                error_type = str(last_res.error_type or "")
                error_tool = str(last_res.error_tool or "")
                error_step = last_res.error_step
                error_summary = str(last_res.reason or "")
            else:
                final_status = "completed"
                final_verified = True
        except InterruptedError as exc:
            final_status = "cancelled"
            final_verified = False
            error_type = "cancelled"
            error_summary = str(exc)
            bus.publish("task.failed", run_id=run_id, status="cancelled", text=str(exc))
        except Exception as exc:
            final_status = "blocked"
            final_verified = False
            error_type = type(exc).__name__
            error_summary = str(exc)
            bus.publish("task.failed", run_id=run_id, status="blocked", text=str(exc))
        else:
            bus.publish(
                "task.completed",
                run_id=run_id,
                session_id=sid,
                status=final_status,
                verified=final_verified,
                text=reply_text,
            )
        finally:
            stop_hb.set()
            hb_thread.join(timeout=2)
            usage = tracker.current_summary()
            trace_uri = sink.uri() if sink is not None else ""
            if sink is not None:
                bus.publish(
                    EVENT_TASK_SUMMARY,
                    run_id=run_id,
                    session_id=sid,
                    status=final_status,
                    verified=final_verified,
                    steps=steps_count,
                    input_tokens=usage["input_tokens"],
                    output_tokens=usage["output_tokens"],
                    total_tokens=usage["total_tokens"],
                    estimated_cost=usage["estimated_cost"],
                    error_type=error_type,
                    error_tool=error_tool,
                    error_step=error_step,
                )
                sink.close()
            ts.runs.update(
                run_id,
                status=final_status,
                verified=final_verified,
                steps=steps_count,
                input_tokens=usage["input_tokens"],
                output_tokens=usage["output_tokens"],
                cached_tokens=usage["cached_tokens"],
                estimated_cost=usage["estimated_cost"],
                error_type=error_type,
                error_tool=error_tool,
                error_step=error_step,
                error_summary=error_summary,
                trace_uri=trace_uri,
                finished_at=time.time(),
                lease_expires_at=None,
            )
            ts.queue.complete(run_id, status="done" if final_status in ("completed", "unverified") else final_status)
            with self._lock:
                self._running.pop(run_id, None)
            stream.close()
            if hasattr(agent_store, "close") and agent_store is not None:
                try:
                    agent_store.close()
                except Exception:
                    pass

    def cancel_task(self, ctx: RequestContext, *, run_id: str | None = None, session_id: str | None = None) -> bool:
        ts = self._tenant_storage(ctx)
        cancelled = False
        with self._lock:
            targets = [
                rt for rt in self._running.values()
                if rt.tenant_id == ctx.tenant_id
                and (run_id is None or rt.run_id == run_id)
                and (session_id is None or rt.session_id == session_id)
            ]
        for rt in targets:
            rt.cancel.set()
            ts.interactions.cancel_for_run(rt.run_id)
            ts.queue.cancel(rt.run_id)
            cancelled = True
        if run_id and not cancelled:
            cancelled = ts.queue.cancel(run_id)
            if cancelled:
                ts.runs.update(run_id, status="cancelled", verified=False, error_type="cancelled", finished_at=time.time())
        return cancelled

    def wait_for_run(self, run_id: str, timeout: float = 10.0, *, ctx: RequestContext | None = None) -> dict[str, Any] | None:
        stream = self.get_stream(run_id)
        if ctx is not None:
            ts = self._tenant_storage(ctx)
        else:
            with self._lock:
                tid = self._run_tenants.get(run_id, self.storage.tenant_id)
            ts = self.storage if tid == self.storage.tenant_id else self.storage.for_tenant(tid)
        if stream is None:
            return ts.runs.get(run_id)
        deadline = time.monotonic() + timeout
        seq = 0
        while time.monotonic() < deadline:
            events, closed = stream.wait_next(after_seq=seq, timeout=min(0.2, deadline - time.monotonic()))
            if events:
                seq = events[-1].seq
            if closed:
                break
        return ts.runs.get(run_id)

    def get_stream(self, run_id: str) -> RunEventStream | None:
        with self._lock:
            return self._streams.get(run_id)

    # ---- 只读查询与会话管理（绝不阻塞在运行锁上） ----------------------

    def get_task(self, ctx: RequestContext, run_id: str) -> dict[str, Any]:
        ts = self._tenant_storage(ctx)
        info = ts.runs.get(run_id)
        if info is None:
            raise ProtocolError(ERR_NOT_FOUND, f"任务不存在: {run_id}", http_status=404)
        return info

    def status(self, ctx: RequestContext) -> dict[str, Any]:
        with self._lock:
            active = [
                {"run_id": rt.run_id, "session_id": rt.session_id, "started_at": rt.started_at}
                for rt in self._running.values()
                if rt.tenant_id == ctx.tenant_id
            ]
        return {
            "busy": bool(active),
            "active_runs": active,
            "pending_queue": self.storage.queue.pending_count(),
            "lifetime_usage": self._lifetime_tracker.lifetime_summary(),
        }

    def list_sessions(
        self,
        ctx: RequestContext,
        *,
        limit: int = 20,
        offset: int = 0,
        status: str | None = None,
        query: str | None = None,
    ) -> list[dict[str, Any]]:
        return self._tenant_storage(ctx).sessions.list_sessions(
            limit=limit, offset=offset, status=status, query=query
        )

    def get_session(self, ctx: RequestContext, session_id: str) -> dict[str, Any]:
        try:
            return self._tenant_storage(ctx).sessions.load(session_id)
        except ValueError as exc:
            raise ProtocolError(ERR_NOT_FOUND, str(exc), http_status=404) from None

    def rename_session(self, ctx: RequestContext, session_id: str, title: str) -> bool:
        try:
            ok = self._tenant_storage(ctx).sessions.rename(session_id, title)
        except ValueError as exc:
            raise ProtocolError(ERR_INVALID_PARAMS, str(exc), http_status=400) from None
        if not ok:
            raise ProtocolError(ERR_NOT_FOUND, f"会话不存在: {session_id}", http_status=404)
        return True

    def delete_session(self, ctx: RequestContext, session_id: str) -> bool:
        with self._lock:
            if any(rt.tenant_id == ctx.tenant_id and rt.session_id == session_id for rt in self._running.values()):
                raise ProtocolError(ERR_BUSY, "不能删除正在运行的会话", http_status=409)
        ok = self._tenant_storage(ctx).sessions.delete(session_id)
        if not ok:
            raise ProtocolError(ERR_NOT_FOUND, f"会话不存在: {session_id}", http_status=404)
        return True

    def diff_session(self, ctx: RequestContext, session_id: str) -> str:
        """纯只读操作：绝不抢运行锁，任务执行中也可查看差异。"""
        agent_store = self._make_agent_store(ctx)
        try:
            agent = self.agent_factory(self.root, lambda _d: False, lambda *_a, **_k: None, store=agent_store)
            return agent.change(session_id, revert=False)
        except ValueError as exc:
            raise ProtocolError(ERR_NOT_FOUND, str(exc), http_status=404) from None
        finally:
            if hasattr(agent_store, "close") and agent_store is not None:
                try:
                    agent_store.close()
                except Exception:
                    pass

    def revert_session(self, ctx: RequestContext, session_id: str, *, approve: Callable[[str], bool] | None = None) -> str:
        settings = self.settings()
        if settings.readonly:
            raise ProtocolError(ERR_INVALID_PARAMS, "只读模式禁止撤销", http_status=403)
        with self._lock:
            if any(rt.tenant_id == ctx.tenant_id and rt.session_id == session_id for rt in self._running.values()):
                raise ProtocolError(ERR_BUSY, "会话正在运行，无法撤销", http_status=409)
        agent_store = self._make_agent_store(ctx)
        try:
            agent = self.agent_factory(
                self.root,
                approve or (lambda _d: False),
                lambda *_a, **_k: None,
                store=agent_store,
            )
            return agent.change(session_id, revert=True)
        except ValueError as exc:
            raise ProtocolError(ERR_NOT_FOUND, str(exc), http_status=404) from None
        finally:
            if hasattr(agent_store, "close") and agent_store is not None:
                try:
                    agent_store.close()
                except Exception:
                    pass

    # ---- 交互响应（审批 + 意图澄清） / 反馈 / 配置 / 运维指标 ----------

    def list_pending_interactions(self, ctx: RequestContext, *, run_id: str | None = None) -> list[dict[str, Any]]:
        return self._tenant_storage(ctx).interactions.list_pending(run_id=run_id)

    def respond_interaction(self, ctx: RequestContext, request_id: str, response: dict[str, Any]) -> dict[str, Any]:
        try:
            return self._tenant_storage(ctx).interactions.respond(request_id, response, responded_by=ctx.user_id)
        except KeyError as exc:
            raise ProtocolError(ERR_NOT_FOUND, str(exc), http_status=404) from None
        except TimeoutError as exc:
            raise ProtocolError(ERR_CONFLICT, str(exc), http_status=409) from None
        except ValueError as exc:
            raise ProtocolError(ERR_INVALID_PARAMS, str(exc), http_status=400) from None

    def list_runs(
        self,
        ctx: RequestContext,
        *,
        session_id: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        return self._tenant_storage(ctx).runs.list_runs(session_id=session_id, status=status, limit=limit)

    def run_stats(self, ctx: RequestContext, *, since: float | None = None) -> dict[str, Any]:
        return self._tenant_storage(ctx).runs.stats(since=since)

    def submit_feedback(
        self,
        ctx: RequestContext,
        run_id: str,
        *,
        kind: str,
        score: float | None = None,
        comment: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = self._tenant_storage(ctx)
        if ts.runs.get(run_id) is None:
            raise ProtocolError(ERR_NOT_FOUND, f"运行记录不存在: {run_id}", http_status=404)
        try:
            return ts.feedback.add(
                run_id=run_id,
                kind=kind,
                user_id=ctx.user_id,
                score=score,
                comment=comment,
                metadata=metadata,
            )
        except ValueError as exc:
            raise ProtocolError(ERR_INVALID_PARAMS, str(exc), http_status=400) from None

    def get_config_view(self, ctx: RequestContext) -> dict[str, Any]:
        s = self.settings()
        return {
            "tenant_id": ctx.tenant_id,
            "agent_version": s.agent_version,
            "prompt_version": s.prompt_version,
            "policy_version": self._resolve_policy_version(ctx, s),
            "steps": s.steps,
            "tokens": s.tokens,
            "seconds": s.seconds,
            "max_parallel": s.max_parallel,
            "readonly": s.readonly,
            "learning": s.learning,
            "auto_review": s.auto_review,
            "allow_training": bool(ctx.allow_training or s.allow_training),
            "sources": list(s.sources),
        }

    def health(self) -> dict[str, Any]:
        return {"ok": not self._closed, "worker_id": self.worker_id, "ts": time.time()}

    def prometheus_metrics(self) -> str:
        life = self._lifetime_tracker.lifetime_summary()
        with self._lock:
            active_count = len(self._running)
        pending = self.storage.queue.pending_count()
        lines = [
            "# HELP jitcode_active_runs Currently running tasks",
            "# TYPE jitcode_active_runs gauge",
            f"jitcode_active_runs {active_count}",
            "# HELP jitcode_queue_pending Pending queued tasks",
            "# TYPE jitcode_queue_pending gauge",
            f"jitcode_queue_pending {pending}",
            "# HELP jitcode_tokens_total Cumulative tokens used",
            "# TYPE jitcode_tokens_total counter",
            f"jitcode_tokens_total {life['total_tokens']}",
            "# HELP jitcode_estimated_cost_usd Cumulative estimated cost in USD",
            "# TYPE jitcode_estimated_cost_usd counter",
            f"jitcode_estimated_cost_usd {life['estimated_cost']}",
            "# HELP jitcode_tool_calls_total Cumulative tool calls",
            "# TYPE jitcode_tool_calls_total counter",
            f"jitcode_tool_calls_total {life['tool_calls']}",
            "# HELP jitcode_tool_failures_total Cumulative failed tool calls",
            "# TYPE jitcode_tool_failures_total counter",
            f"jitcode_tool_failures_total {life['tool_failures']}",
        ]
        return "\n".join(lines) + "\n"

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            running_list = list(self._running.values())
        if self.disconnect_cancels:
            for rt in running_list:
                rt.cancel.set()
                self.storage.interactions.cancel_for_run(rt.run_id)
        self._pool.shutdown(wait=True)
        if self._owns_storage:
            self.storage.close()
