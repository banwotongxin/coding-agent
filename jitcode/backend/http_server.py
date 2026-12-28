"""F 模块：云端 /v1 REST + SSE API 网关（零依赖 stdlib 实现 + 可选 FastAPI 工厂，N1 / I2）。"""
from __future__ import annotations

import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .auth import AuthError, AuthProvider, LocalAuthProvider
from .protocol import API_VERSION, ProtocolError
from .service import TaskService

_WEB_DIR = Path(__file__).resolve().parent.parent / "web"
_STATIC_ASSETS: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "application/javascript; charset=utf-8"),
}

_RUN_RE = re.compile(r"^/v1/tasks/([^/]+)$")
_RUN_CANCEL_RE = re.compile(r"^/v1/tasks/([^/]+)/cancel$")
_RUN_EVENTS_RE = re.compile(r"^/v1/tasks/([^/]+)/events$")
_PROMPT_RESPOND_RE = re.compile(r"^/v1/prompts/([^/]+)/respond$")
_SESSION_RE = re.compile(r"^/v1/sessions/([^/]+)$")
_SESSION_DIFF_RE = re.compile(r"^/v1/sessions/([^/]+)/diff$")
_SESSION_REVERT_RE = re.compile(r"^/v1/sessions/([^/]+)/revert$")
_FEEDBACK_RE = re.compile(r"^/v1/runs/([^/]+)/feedback$")


def create_http_server(
    host: str,
    port: int,
    service: TaskService,
    *,
    auth: AuthProvider | None = None,
) -> ThreadingHTTPServer:
    """创建零外部依赖的 /v1 REST + SSE 服务（测试和本地云模式可直接启动）。"""
    auth_provider = auth or LocalAuthProvider(allow_training=service.settings().allow_training)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, _format: str, *_args: Any) -> None:
            pass

        def _send_json(self, status: int, body: Any) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_text(self, status: int, text: str, content_type: str = "text/plain; charset=utf-8") -> None:
            raw = text.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, data: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _try_serve_static(self, method: str, path: str) -> bool:
            if method != "GET":
                return False
            asset = _STATIC_ASSETS.get(path)
            if asset is None:
                return False
            filename, content_type = asset
            target = (_WEB_DIR / filename).resolve()
            try:
                target.relative_to(_WEB_DIR.resolve())
            except ValueError:
                self._send_json(404, {"error": f"未找到资源: {path}"})
                return True
            if not target.is_file():
                self._send_json(404, {"error": f"静态资源缺失: {filename}"})
                return True
            self._send_bytes(200, target.read_bytes(), content_type)
            return True

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length == 0:
                return {}
            raw = self.rfile.read(min(length, 2 * 1024 * 1024))
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ProtocolError(-32600, "请求体必须是 JSON 对象", http_status=400)
            return data

        def _auth_ctx(self):
            headers = {k: v for k, v in self.headers.items()}
            return auth_provider.authenticate(headers)

        def _handle_sse(self, run_id: str, last_event_id: int) -> None:
            stream = service.get_stream(run_id)
            if stream is None:
                self._send_json(404, {"error": f"事件流不存在: {run_id}"})
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            seq = last_event_id
            while True:
                events, closed = stream.wait_next(after_seq=seq, timeout=5.0)
                try:
                    for ev in events:
                        seq = ev.seq
                        self.wfile.write(ev.to_sse().encode("utf-8"))
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                if closed:
                    break

        def _dispatch(self, method: str) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path
            qs = parse_qs(parsed.query)
            try:
                if self._try_serve_static(method, path):
                    return
                if method == "GET" and path == f"/{API_VERSION}/health":
                    self._send_json(200, service.health())
                    return
                if method == "GET" and path == f"/{API_VERSION}/metrics":
                    self._send_text(200, service.prometheus_metrics())
                    return

                ctx = self._auth_ctx()

                if method == "GET" and path == f"/{API_VERSION}/config":
                    self._send_json(200, service.get_config_view(ctx))
                    return
                if method == "GET" and path == f"/{API_VERSION}/status":
                    self._send_json(200, service.status(ctx))
                    return
                if method == "POST" and path == f"/{API_VERSION}/tasks":
                    body = self._read_json()
                    res = service.create_task(
                        ctx,
                        body.get("prompt", ""),
                        session_id=body.get("session_id"),
                        readonly=bool(body.get("readonly", False)),
                        idempotency_key=str(body.get("idempotency_key") or ctx.idempotency_key),
                        intent_kind=str(body.get("intent_kind") or ""),
                    )
                    self._send_json(202, res)
                    return

                m = _RUN_EVENTS_RE.match(path)
                if method == "GET" and m:
                    raw_last = self.headers.get("Last-Event-ID") or (qs.get("after") or ["0"])[0]
                    try:
                        last_seq = int(raw_last or 0)
                    except ValueError:
                        last_seq = 0
                    self._handle_sse(m.group(1), last_seq)
                    return

                m = _RUN_CANCEL_RE.match(path)
                if method == "POST" and m:
                    ok = service.cancel_task(ctx, run_id=m.group(1))
                    self._send_json(200, {"cancelled": ok})
                    return

                m = _RUN_RE.match(path)
                if method == "GET" and m:
                    self._send_json(200, service.get_task(ctx, m.group(1)))
                    return

                if method == "GET" and path == f"/{API_VERSION}/prompts/pending":
                    rid = (qs.get("run_id") or [None])[0]
                    self._send_json(200, service.list_pending_interactions(ctx, run_id=rid))
                    return

                m = _PROMPT_RESPOND_RE.match(path)
                if method == "POST" and m:
                    body = self._read_json()
                    self._send_json(200, service.respond_interaction(ctx, m.group(1), body))
                    return

                if method == "GET" and path == f"/{API_VERSION}/sessions":
                    limit = int((qs.get("limit") or ["20"])[0])
                    offset = int((qs.get("offset") or ["0"])[0])
                    status = (qs.get("status") or [None])[0]
                    query = (qs.get("q") or [None])[0]
                    self._send_json(200, service.list_sessions(ctx, limit=limit, offset=offset, status=status, query=query))
                    return

                m = _SESSION_DIFF_RE.match(path)
                if method == "GET" and m:
                    self._send_json(200, {"diff": service.diff_session(ctx, m.group(1))})
                    return

                m = _SESSION_REVERT_RE.match(path)
                if method == "POST" and m:
                    self._send_json(200, {"result": service.revert_session(ctx, m.group(1), approve=lambda _d: True)})
                    return

                m = _SESSION_RE.match(path)
                if method == "GET" and m:
                    self._send_json(200, service.get_session(ctx, m.group(1)))
                    return
                if method == "DELETE" and m:
                    self._send_json(200, {"deleted": service.delete_session(ctx, m.group(1))})
                    return

                if method == "GET" and path == f"/{API_VERSION}/runs":
                    sid = (qs.get("session_id") or [None])[0]
                    status = (qs.get("status") or [None])[0]
                    limit = int((qs.get("limit") or ["50"])[0])
                    self._send_json(200, service.list_runs(ctx, session_id=sid, status=status, limit=limit))
                    return

                m = _FEEDBACK_RE.match(path)
                if method == "POST" and m:
                    body = self._read_json()
                    res = service.submit_feedback(
                        ctx,
                        m.group(1),
                        kind=body.get("kind", ""),
                        score=body.get("score"),
                        comment=body.get("comment", ""),
                        metadata=body.get("metadata"),
                    )
                    self._send_json(201, res)
                    return

                self._send_json(404, {"error": f"未找到路由: {method} {path}"})
            except AuthError as exc:
                self._send_json(401, {"error": str(exc)})
            except ProtocolError as exc:
                self._send_json(exc.http_status, {"code": exc.code, "error": exc.message})
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                self._send_json(400, {"error": str(exc)})

        def do_GET(self) -> None:
            self._dispatch("GET")

        def do_POST(self) -> None:
            self._dispatch("POST")

        def do_DELETE(self) -> None:
            self._dispatch("DELETE")

    return ThreadingHTTPServer((host, port), Handler)


def create_fastapi_app(service: TaskService, *, auth: AuthProvider | None = None):
    """可选云端 FastAPI 适配器（仅在安装 fastapi 时使用，保持核心零依赖）。"""
    from fastapi import Depends, FastAPI, Header, HTTPException, Request  # type: ignore
    from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse  # type: ignore

    auth_provider = auth or LocalAuthProvider(allow_training=service.settings().allow_training)
    app = FastAPI(title="JitCode Cloud API", version="1.1.0")

    def _static_response(filename: str, media_type: str):
        target = (_WEB_DIR / filename).resolve()
        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"静态资源缺失: {filename}")
        return FileResponse(target, media_type=media_type)

    @app.get("/", include_in_schema=False)
    def web_index():
        return _static_response("index.html", "text/html; charset=utf-8")

    @app.get("/index.html", include_in_schema=False)
    def web_index_html():
        return _static_response("index.html", "text/html; charset=utf-8")

    @app.get("/styles.css", include_in_schema=False)
    def web_styles():
        return _static_response("styles.css", "text/css; charset=utf-8")

    @app.get("/app.js", include_in_schema=False)
    def web_app_js():
        return _static_response("app.js", "application/javascript; charset=utf-8")

    def get_ctx(request: Request):
        try:
            return auth_provider.authenticate(dict(request.headers))
        except AuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from None

    @app.get(f"/{API_VERSION}/health")
    def health():
        return service.health()

    @app.get(f"/{API_VERSION}/metrics", response_class=PlainTextResponse)
    def metrics():
        return service.prometheus_metrics()

    @app.post(f"/{API_VERSION}/tasks", status_code=202)
    def create_task(body: dict[str, Any], ctx=Depends(get_ctx)):
        try:
            return service.create_task(
                ctx,
                body.get("prompt", ""),
                session_id=body.get("session_id"),
                readonly=bool(body.get("readonly", False)),
                idempotency_key=str(body.get("idempotency_key") or ctx.idempotency_key),
                intent_kind=str(body.get("intent_kind") or ""),
            )
        except ProtocolError as exc:
            raise HTTPException(status_code=exc.http_status, detail=exc.message) from None

    @app.get(f"/{API_VERSION}/tasks/{{run_id}}/events")
    def stream_events(run_id: str, last_event_id: str | None = Header(default=None)):
        stream = service.get_stream(run_id)
        if stream is None:
            raise HTTPException(status_code=404, detail="事件流不存在")
        start_seq = int(last_event_id) if (last_event_id and last_event_id.isdigit()) else 0

        def gen():
            seq = start_seq
            while True:
                events, closed = stream.wait_next(after_seq=seq, timeout=5.0)
                for ev in events:
                    seq = ev.seq
                    yield ev.to_sse()
                if closed:
                    break

        return StreamingResponse(gen(), media_type="text/event-stream")

    return app
