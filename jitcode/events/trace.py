"""F 模块：默认强脱敏 + 自动轮转的轨迹采集（TraceSink，N7）。"""
from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Protocol

from .bus import Event, EventBus

_REDACTED = "[REDACTED]"
_REDACT_PATTERNS = (
    re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._\-+/=]{12,}"),
    re.compile(r"\b(sk-[A-Za-z0-9_\-]{12,})"),
    re.compile(r"\b(gh[pousr]_[A-Za-z0-9]{16,})"),
    re.compile(r"\b(github_pat_[A-Za-z0-9_]{20,})"),
    re.compile(r"\b(AKIA[0-9A-Z]{16})\b"),
    re.compile(r"(?i)((?:api[_-]?key|secret|token|password|passwd|authorization)\s*[:=]\s*['\"]?)([^'\"\s,&}]{6,})"),
    re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"),
)


def redact_text(text: str) -> str:
    result = _REDACT_PATTERNS[6].sub(_REDACTED, text)
    result = _REDACT_PATTERNS[0].sub(rf"\1{_REDACTED}", result)
    for idx in (1, 2, 3, 4):
        result = _REDACT_PATTERNS[idx].sub(_REDACTED, result)
    result = _REDACT_PATTERNS[5].sub(rf"\1{_REDACTED}", result)
    return result


def redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for k, v in value.items():
            key_lower = str(k).lower()
            if any(tok in key_lower for tok in ("api_key", "secret", "password", "authorization", "private_key")):
                sanitized[k] = _REDACTED
            else:
                sanitized[k] = redact_value(v)
        return sanitized
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_value(item) for item in value]
    return value


class TraceSink(Protocol):
    """轨迹存储端口：本地实现写 JSONL，云端可替换为 S3/OSS 上传适配器。"""

    def record(self, event: Event) -> None: ...
    def close(self) -> None: ...


class LocalJsonlTraceSink:
    """线程安全、默认强脱敏、支持文件大小与数量轮转的本地 JSONL Trace 落盘实现。"""

    def __init__(
        self,
        path: Path,
        *,
        run_id: str = "",
        session_id: str = "",
        tenant_id: str = "local",
        project_id: str = "",
        allow_training: bool = False,
        redact: bool = True,
        max_bytes: int = 10 * 1024 * 1024,
        max_files: int = 50,
    ):
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.run_id = run_id
        self.session_id = session_id
        self.tenant_id = tenant_id
        self.project_id = project_id
        self.allow_training = bool(allow_training)
        self.redact = bool(redact)
        self.max_bytes = max(1024, int(max_bytes))
        self.max_files = max(1, int(max_files))
        self._lock = threading.Lock()
        self._bytes = self.path.stat().st_size if self.path.exists() else 0
        self._part = 0
        self._file = self.path.open("a", encoding="utf-8")
        self._closed = False
        self._prune_old_files()

    @classmethod
    def in_directory(
        cls,
        directory: Path,
        *,
        run_id: str = "",
        session_id: str = "",
        tenant_id: str = "local",
        project_id: str = "",
        allow_training: bool = False,
        redact: bool = True,
        max_bytes: int = 10 * 1024 * 1024,
        max_files: int = 50,
    ) -> "LocalJsonlTraceSink":
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tag = run_id or session_id or "run"
        safe_tenant = re.sub(r"[^a-zA-Z0-9._\-]", "_", tenant_id or "local")
        target = Path(directory) / safe_tenant / f"{stamp}-{tag}.jsonl"
        return cls(
            target,
            run_id=run_id,
            session_id=session_id,
            tenant_id=tenant_id,
            project_id=project_id,
            allow_training=allow_training,
            redact=redact,
            max_bytes=max_bytes,
            max_files=max_files,
        )

    def _prune_old_files(self) -> None:
        files = sorted(
            self.path.parent.glob("*.jsonl"),
            key=lambda p: (p.stat().st_mtime, p.name),
        )
        excess = len(files) - self.max_files
        for old in files[: max(0, excess)]:
            if old != self.path:
                try:
                    old.unlink()
                except OSError:
                    pass

    def _rotate_if_needed(self, next_bytes: int) -> None:
        if self._bytes + next_bytes <= self.max_bytes:
            return
        self._file.close()
        self._part += 1
        stem = self.path.stem.split(".part")[0]
        self.path = self.path.with_name(f"{stem}.part{self._part}.jsonl")
        self._bytes = 0
        self._file = self.path.open("a", encoding="utf-8")
        self._prune_old_files()

    def attach(self, bus: EventBus):
        return bus.subscribe("*", self.record)

    def record(self, event: Event) -> None:
        if event.name == "session.started" and "session_id" in event.params:
            self.session_id = str(event.params["session_id"])
        params = redact_value(event.params) if self.redact else event.params
        entry: dict[str, Any] = {
            "ts": event.ts,
            "event": event.name,
            "tenant_id": self.tenant_id,
            "project_id": self.project_id,
            "session_id": self.session_id,
            "run_id": self.run_id,
            "allow_training": self.allow_training,
            "params": params,
        }
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        encoded_len = len(line.encode("utf-8"))
        with self._lock:
            if not self._closed:
                self._rotate_if_needed(encoded_len)
                self._file.write(line)
                self._file.flush()
                self._bytes += encoded_len

    def uri(self) -> str:
        return self.path.resolve().as_uri()

    def close(self) -> None:
        with self._lock:
            if not self._closed:
                self._closed = True
                self._file.close()

    def __enter__(self) -> "LocalJsonlTraceSink":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


TraceRecorder = LocalJsonlTraceSink
