"""批量文本向量化客户端与带冷却窗口的状态机熔断器。"""
from __future__ import annotations

import http.client as http
import json
import math
import time
from collections.abc import Callable
from typing import Literal

from ..domain.errors import LLMAuthError, LLMProtocolError, LLMTransportError
from .config import EmbeddingProfile, validate_service_endpoint

CircuitState = Literal["closed", "open", "half_open"]


class CircuitBreaker:
    """防止瞬时网络抖动永久禁用语义检索，同时避免故障期重复阻塞主链路。"""

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        cooldown_sec: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.failure_threshold = max(1, failure_threshold)
        self.cooldown_sec = max(0.1, cooldown_sec)
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._state: CircuitState = "closed"

    @property
    def state(self) -> CircuitState:
        if self._state == "open" and self._opened_at is not None:
            if self._clock() - self._opened_at >= self.cooldown_sec:
                self._state = "half_open"
        return self._state

    def allow_request(self) -> bool:
        return self.state in ("closed", "half_open")

    def record_success(self) -> None:
        self._failures = 0
        self._opened_at = None
        self._state = "closed"

    def record_failure(self) -> None:
        self._failures += 1
        if self._state == "half_open" or self._failures >= self.failure_threshold:
            self._state = "open"
            self._opened_at = self._clock()


class EmbeddingClient:
    """OpenAI 兼容 /embeddings 批量向量客户端。"""

    def __init__(
        self,
        profile: EmbeddingProfile,
        *,
        breaker: CircuitBreaker | None = None,
    ):
        self.profile = profile
        self.breaker = breaker or CircuitBreaker(
            failure_threshold=profile.failure_threshold,
            cooldown_sec=profile.cooldown_sec,
        )

    @classmethod
    def from_env(cls) -> "EmbeddingClient | None":
        profile = EmbeddingProfile.from_env()
        return cls(profile) if profile is not None else None

    @property
    def model_name(self) -> str:
        return self.profile.model_name

    @property
    def is_available(self) -> bool:
        return self.breaker.allow_request()

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if not self.breaker.allow_request():
            raise LLMTransportError("Embedding 服务处于熔断冷却期")
        try:
            vectors: list[list[float]] = []
            step = self.profile.batch_size
            for start in range(0, len(texts), step):
                batch = texts[start : start + step]
                vectors.extend(self._embed_batch(batch))
        except Exception:
            self.breaker.record_failure()
            raise
        self.breaker.record_success()
        return vectors

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        url, _ = validate_service_endpoint(
            self.profile.base_url,
            self.profile.api_key,
            label="EMBEDDING_BASE_URL",
        )
        path = url.path.rstrip("/") + "/embeddings"
        body = json.dumps({"model": self.profile.model_name, "input": texts}, ensure_ascii=False).encode("utf-8")
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.profile.api_key:
            headers["Authorization"] = "Bearer " + self.profile.api_key
        connection_cls = http.HTTPSConnection if url.scheme == "https" else http.HTTPConnection
        conn = connection_cls(url.hostname, url.port, timeout=self.profile.timeout_sec)
        try:
            conn.request("POST", path, body, headers)
            with conn.getresponse() as response:
                if 300 <= response.status < 400:
                    raise LLMTransportError(f"拒绝 Embedding 服务重定向 HTTP {response.status}")
                raw = response.read(16 * 1024 * 1024 + 1)
                if len(raw) > 16 * 1024 * 1024:
                    raise LLMProtocolError("Embedding 响应超过 16 MiB 上限")
                if response.status in (401, 403):
                    raise LLMAuthError(f"Embedding 鉴权失败 HTTP {response.status}")
                if not 200 <= response.status < 300:
                    raise LLMTransportError(f"Embedding HTTP {response.status}")
                payload = json.loads(raw.decode("utf-8"))
        except (OSError, http.HTTPException) as exc:
            raise LLMTransportError(f"Embedding 网络请求失败：{type(exc).__name__}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMProtocolError("Embedding 返回无效 JSON") from exc
        finally:
            conn.close()

        rows = sorted(payload.get("data") or [], key=lambda item: item.get("index", 0))
        vectors: list[list[float]] = []
        expected_dim: int | None = None
        for row in rows:
            vec = row.get("embedding") if isinstance(row, dict) else None
            if not isinstance(vec, list) or not vec:
                raise LLMProtocolError("Embedding 向量为空或类型无效")
            floats = [float(x) for x in vec]
            if any(not math.isfinite(x) for x in floats):
                raise LLMProtocolError("Embedding 向量包含 NaN 或 Inf")
            if expected_dim is None:
                expected_dim = len(floats)
            elif len(floats) != expected_dim:
                raise LLMProtocolError("同批次 Embedding 向量维度不一致")
            vectors.append(floats)
        if len(vectors) != len(texts):
            raise LLMProtocolError("Embedding 返回向量条数与输入不符")
        return vectors
