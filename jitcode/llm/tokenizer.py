"""Token 计量器：支持 tiktoken 精确分词（默认仅离线读取本地缓存，零隐式外连）与零依赖分段保守上界估算。"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Protocol, Sequence, runtime_checkable

_ASCII_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_KNOWN_TIKTOKEN_BLOB_URLS: dict[str, str] = {
    "o200k_base": "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken",
    "cl100k_base": "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
}


def serialize_compact(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _tiktoken_cache_dir() -> Path | None:
    if "TIKTOKEN_CACHE_DIR" in os.environ:
        raw = os.environ["TIKTOKEN_CACHE_DIR"]
        return Path(raw) if raw else None
    if "DATA_GYM_CACHE_DIR" in os.environ:
        raw = os.environ["DATA_GYM_CACHE_DIR"]
        return Path(raw) if raw else None
    return Path(tempfile.gettempdir()) / "data-gym-cache"


def _is_tiktoken_cached_locally(encoding_name: str) -> bool:
    blob_url = _KNOWN_TIKTOKEN_BLOB_URLS.get(encoding_name)
    cache_dir = _tiktoken_cache_dir()
    if not blob_url or cache_dir is None:
        return False
    cache_key = hashlib.sha1(blob_url.encode("utf-8")).hexdigest()
    cache_file = cache_dir / cache_key
    try:
        return cache_file.is_file() and cache_file.stat().st_size > 1024
    except OSError:
        return False


@runtime_checkable
class TokenCounter(Protocol):
    """统一的文本与完整 Chat Completions 请求计量接口。"""

    @property
    def mode(self) -> str: ...

    def count_text(self, text: str) -> int: ...

    def count_request(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> int: ...


class ConservativeBoundCounter:
    """零第三方依赖的分段保守上界估算器。

    针对英文标识符、ASCII 标点/JSON 结构符与非 ASCII 多字节字符（如中文）分别设定上界，
    防止简单按 UTF-8 字节除 3 在符号密集 JSON 或短标识符上低估真实 Token 开销。
    """

    @property
    def mode(self) -> str:
        return "conservative_bound"

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        ascii_chars: list[str] = []
        non_ascii_tokens = 0
        for ch in text:
            if ord(ch) < 128:
                ascii_chars.append(ch)
            else:
                non_ascii_tokens += (len(ch.encode("utf-8", errors="replace")) + 1) // 2

        ascii_segment = "".join(ascii_chars)
        word_tokens = 0
        word_chars = 0
        for match in _ASCII_WORD_RE.finditer(ascii_segment):
            span_len = match.end() - match.start()
            word_chars += span_len
            word_tokens += (span_len + 2) // 3

        punct_and_space = max(0, len(ascii_segment) - word_chars)
        punct_tokens = (punct_and_space * 2 + 2) // 3
        return non_ascii_tokens + word_tokens + punct_tokens

    def count_request(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        total = 4
        for msg in messages:
            total += 6
            total += self.count_text(str(msg.get("role", "")))
            content = msg.get("content")
            if content:
                total += self.count_text(content if isinstance(content, str) else serialize_compact(content))
            if msg.get("tool_call_id"):
                total += 2 + self.count_text(str(msg["tool_call_id"]))
            for call in msg.get("tool_calls") or ():
                if isinstance(call, dict):
                    total += 8
                    total += self.count_text(str(call.get("id", "")))
                    fn = call.get("function") or {}
                    total += self.count_text(str(fn.get("name", "")))
                    total += self.count_text(str(fn.get("arguments", "")))
        if tools:
            total += 16 + self.count_text(serialize_compact(list(tools)))
        return total


class TiktokenCounter:
    """基于 tiktoken 的精确分词与 ChatML 协议开销计量器。"""

    def __init__(self, encoding: Any, encoding_name: str):
        self._encoding = encoding
        self._encoding_name = encoding_name

    @property
    def mode(self) -> str:
        return f"tiktoken:{self._encoding_name}"

    def count_text(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text, disallowed_special=()))

    def count_request(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None = None,
    ) -> int:
        total = 3
        for msg in messages:
            total += 4
            total += self.count_text(str(msg.get("role", "")))
            content = msg.get("content")
            if content:
                total += self.count_text(content if isinstance(content, str) else serialize_compact(content))
            if msg.get("tool_call_id"):
                total += 2 + self.count_text(str(msg["tool_call_id"]))
            for call in msg.get("tool_calls") or ():
                if isinstance(call, dict):
                    total += 7
                    total += self.count_text(str(call.get("id", "")))
                    fn = call.get("function") or {}
                    total += self.count_text(str(fn.get("name", "")))
                    total += self.count_text(str(fn.get("arguments", "")))
        if tools:
            total += 12 + self.count_text(serialize_compact(list(tools)))
        return total


@functools.lru_cache(maxsize=32)
def _resolve_counter_cached(
    requested: str,
    model_name: str,
    allow_download: bool,
    cache_dir_str: str,
) -> TokenCounter:
    if requested in {"byte_bound", "conservative", "conservative_bound"}:
        return ConservativeBoundCounter()
    try:
        import tiktoken  # type: ignore
    except ImportError:
        return ConservativeBoundCounter()

    candidates: list[str] = []
    if requested != "auto":
        candidates.append(requested)
    else:
        try:
            mapped = tiktoken.encoding_name_for_model(model_name)
            candidates.append(mapped)
        except KeyError:
            pass
        for fallback in ("o200k_base", "cl100k_base"):
            if fallback not in candidates:
                candidates.append(fallback)

    for enc_name in candidates:
        if not allow_download and not _is_tiktoken_cached_locally(enc_name):
            continue
        try:
            enc = tiktoken.get_encoding(enc_name)
            return TiktokenCounter(enc, enc.name)
        except Exception:
            continue

    return ConservativeBoundCounter()


def create_token_counter(tokenizer_name: str = "auto", model_name: str = "gpt-4.1-mini") -> TokenCounter:
    """创建分词器。默认仅在本地已缓存 BPE 词表时启用 tiktoken，杜绝隐式外连微软服务器造成阻塞。"""
    requested = (tokenizer_name or "auto").strip().lower()
    allow_download = os.getenv("JITCODE_ALLOW_TIKTOKEN_DOWNLOAD", "").strip().lower() in {
        "1", "true", "yes", "on",
    }
    cache_dir = _tiktoken_cache_dir()
    return _resolve_counter_cached(
        requested,
        model_name,
        allow_download,
        str(cache_dir) if cache_dir is not None else "",
    )


def count_serialized_chars(
    messages: Sequence[dict[str, Any]],
    tools: Sequence[dict[str, Any]] | None = None,
) -> int:
    """兼容模式下计算完整请求载荷的 JSON 字符长度（工具定义同样只计一次）。"""
    return len(json.dumps({"messages": list(messages), "tools": list(tools or ())}, ensure_ascii=False, default=str))
