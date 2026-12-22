"""大模型与向量服务不可变配置及端点安全校验。"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Literal
from urllib.parse import SplitResult, urlsplit

from ..domain.errors import LLMAuthError

OutputParamStyle = Literal["max_completion_tokens", "max_tokens", "omit"]
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def _env_int(*names: str, default: int | None = None) -> int | None:
    for name in names:
        raw = os.getenv(name)
        if raw and raw.strip():
            try:
                value = int(raw.strip())
            except ValueError:
                continue
            if value > 0:
                return value
    return default


def _env_float(*names: str, default: float) -> float:
    for name in names:
        raw = os.getenv(name)
        if raw and raw.strip():
            try:
                value = float(raw.strip())
            except ValueError:
                continue
            if value > 0:
                return value
    return default


def validate_service_endpoint(base_url: str, api_key: str, *, label: str = "OPENAI_BASE_URL") -> tuple[SplitResult, bool]:
    """校验 HTTP(S) 服务地址与密钥安全性，非本地服务强制要求 HTTPS 与合法 API Key。"""
    url = urlsplit((base_url or "").strip())
    if (
        url.scheme not in ("http", "https")
        or not url.hostname
        or url.username is not None
        or url.password is not None
        or url.query
        or url.fragment
    ):
        raise LLMAuthError(f"{label} 必须是无凭据、查询参数和片段的 HTTP(S) 地址")
    is_local = url.hostname in _LOCAL_HOSTS
    if not is_local and not api_key:
        raise LLMAuthError("非本地模型服务需要设置有效的 API Key")
    if not is_local and url.scheme != "https":
        raise LLMAuthError("非本地模型服务必须使用 HTTPS")
    if api_key and (not api_key.isascii() or not api_key.isprintable()):
        raise LLMAuthError("API Key 含非法字符")
    return url, is_local


@dataclass(frozen=True)
class ModelProfile:
    """聊天推理模型配置与窗口预算参数。"""

    base_url: str = "https://api.openai.com/v1"
    api_key: str = ""
    model_name: str = "gpt-4.1-mini"
    context_window: int | None = None
    max_output_tokens: int = 4_096
    safety_margin_tokens: int = 1_024
    output_param_style: OutputParamStyle = "max_tokens"
    tokenizer_name: str = "auto"
    compat_char_limit: int = 60_000
    connect_timeout_sec: float = 30.0
    request_deadline_sec: float = 180.0
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "ModelProfile":
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        base_url = (
            os.getenv("OPENAI_BASE_URL")
            or os.getenv("LLM_BASE_URL")
            or "https://api.openai.com/v1"
        ).strip()
        model_name = (
            os.getenv("OPENAI_MODEL")
            or os.getenv("LLM_MODEL")
            or "gpt-4.1-mini"
        ).strip()
        raw_style = os.getenv("JITCODE_OUTPUT_PARAM_STYLE", "max_tokens").strip().lower()
        style: OutputParamStyle = (
            raw_style  # type: ignore[assignment]
            if raw_style in {"max_completion_tokens", "max_tokens", "omit"}
            else "max_tokens"
        )
        return cls(
            base_url=base_url,
            api_key=api_key,
            model_name=model_name,
            context_window=_env_int("JITCODE_MODEL_WINDOW", "OPENAI_CONTEXT_WINDOW"),
            max_output_tokens=_env_int("JITCODE_MAX_OUTPUT", default=4_096) or 4_096,
            safety_margin_tokens=_env_int("JITCODE_SAFETY_MARGIN", default=1_024) or 1_024,
            output_param_style=style,
            tokenizer_name=os.getenv("JITCODE_TOKENIZER", "auto").strip() or "auto",
            compat_char_limit=_env_int("JITCODE_CHAR_LIMIT", default=60_000) or 60_000,
            connect_timeout_sec=_env_float("JITCODE_CONNECT_TIMEOUT", default=30.0),
            request_deadline_sec=_env_float("JITCODE_REQUEST_DEADLINE", default=180.0),
            max_retries=max(0, int(os.getenv("JITCODE_LLM_RETRIES", "2") or "2")),
        )

    @property
    def compatibility_mode(self) -> bool:
        return self.context_window is None


@dataclass(frozen=True)
class EmbeddingProfile:
    """代码与查询向量化服务配置。"""

    base_url: str
    api_key: str
    model_name: str
    batch_size: int = 16
    max_input_tokens: int = 512
    timeout_sec: float = 60.0
    failure_threshold: int = 2
    cooldown_sec: float = 60.0
    calibrated_min_score: float | None = None

    @classmethod
    def from_env(cls) -> "EmbeddingProfile | None":
        model_name = os.getenv("EMBEDDING_MODEL", "").strip()
        if not model_name:
            return None
        base_url = (os.getenv("EMBEDDING_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "").strip()
        api_key = (os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
        if not base_url:
            return None
        try:
            validate_service_endpoint(base_url, api_key, label="EMBEDDING_BASE_URL")
        except LLMAuthError:
            return None

        calibrated: float | None = None
        raw_threshold = os.getenv("JITCODE_SEMANTIC_THRESHOLD", "").strip()
        if raw_threshold:
            try:
                value = float(raw_threshold)
                if 0.0 < value <= 1.0:
                    calibrated = value
            except ValueError:
                calibrated = None

        batch_size = _env_int("JITCODE_EMBEDDING_BATCH_SIZE", default=16) or 16
        return cls(
            base_url=base_url.rstrip("/"),
            api_key=api_key,
            model_name=model_name,
            batch_size=max(1, min(64, batch_size)),
            max_input_tokens=_env_int("JITCODE_EMBEDDING_MAX_TOKENS", default=512) or 512,
            timeout_sec=_env_float("JITCODE_EMBEDDING_TIMEOUT", default=60.0),
            failure_threshold=_env_int("JITCODE_EMBEDDING_FAILURE_THRESHOLD", default=2) or 2,
            cooldown_sec=_env_float("JITCODE_EMBEDDING_COOLDOWN_SEC", default=60.0),
            calibrated_min_score=calibrated,
        )
