"""同步 JSON 与 SSE 流式帧解析器及多工具调用分片聚合状态机。"""
from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from ..domain.errors import LLMContextLengthError, LLMProtocolError, LLMTransportError
from ..domain.events import EVENT_MESSAGE_DELTA, EventCallback

MAX_JSON_RESPONSE_BYTES = 16 * 1024 * 1024
MAX_SSE_LINE_BYTES = 1 * 1024 * 1024

_CONTEXT_LENGTH_HINTS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "prompt is too long",
    "too many tokens",
)


def is_context_length_error_payload(text_or_obj: Any) -> bool:
    haystack = (
        text_or_obj
        if isinstance(text_or_obj, str)
        else json.dumps(text_or_obj, ensure_ascii=False, default=str)
    ).lower()
    return any(marker in haystack for marker in _CONTEXT_LENGTH_HINTS)


def iter_response_chunks(response: Any, check_guard: Callable[[], None]) -> Iterator[dict[str, Any]]:
    """从 http.client.HTTPResponse 解析普通 JSON 或 text/event-stream 数据帧。"""
    content_type = response.headers.get_content_type()
    if content_type != "text/event-stream":
        raw = response.read(MAX_JSON_RESPONSE_BYTES + 1)
        check_guard()
        if len(raw) > MAX_JSON_RESPONSE_BYTES:
            raise LLMProtocolError("模型 JSON 响应超过 16 MiB 上限")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LLMProtocolError("模型返回的 JSON 无法解析") from exc
        if not isinstance(parsed, dict):
            raise LLMProtocolError("模型返回的顶层 JSON 不是对象")
        yield parsed
        return

    data_lines: list[str] = []
    while True:
        raw_line = response.readline(MAX_SSE_LINE_BYTES + 1)
        check_guard()
        if len(raw_line) > MAX_SSE_LINE_BYTES:
            raise LLMProtocolError("模型 SSE 单行超过 1 MiB 上限")
        try:
            line = raw_line.decode("utf-8").rstrip("\r\n")
        except UnicodeDecodeError as exc:
            raise LLMProtocolError("模型 SSE 流包含非法 UTF-8 字节") from exc

        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip(" "))
        if not line and data_lines:
            payload = "\n".join(data_lines).strip()
            data_lines.clear()
            if payload == "[DONE]":
                return
            if payload:
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError as exc:
                    raise LLMProtocolError("模型 SSE data 帧不是有效 JSON") from exc
                if not isinstance(chunk, dict):
                    raise LLMProtocolError("模型 SSE data 帧顶层不是 JSON 对象")
                yield chunk
        if not raw_line:
            raise LLMTransportError("模型 SSE 流意外中断，未收到 [DONE]")


def assemble_assistant_response(
    chunks: Iterable[dict[str, Any]],
    emit: EventCallback,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """聚合流式文本增量与交错的工具调用分片，并在完整结束后校验工具调用结构与 JSON 参数。"""
    text_parts: list[str] = []
    tool_calls_by_index: dict[int, dict[str, Any]] = {}
    latest_usage: dict[str, Any] | None = None

    for chunk in chunks:
        if chunk.get("error"):
            err_obj = chunk["error"]
            if is_context_length_error_payload(err_obj):
                raise LLMContextLengthError("模型服务报告请求超出上下文窗口限制")
            raise LLMTransportError("模型流式响应返回 error，请求未完成")

        choices = chunk.get("choices")
        if isinstance(choices, list) and choices:
            choice = choices[0] if isinstance(choices[0], dict) else {}
            finish_reason = choice.get("finish_reason")
            delta = choice.get("delta") or choice.get("message") or {}
            if not isinstance(delta, dict):
                raise LLMProtocolError("模型 choice.delta/message 结构无效")

            text = delta.get("content")
            if text is not None and text != "":
                if not isinstance(text, str):
                    raise LLMProtocolError("模型 content 字段不是字符串")
                text_parts.append(text)
                emit(EVENT_MESSAGE_DELTA, text=text)

            raw_calls = delta.get("tool_calls")
            if raw_calls is not None:
                if not isinstance(raw_calls, list):
                    raise LLMProtocolError("模型 tool_calls 字段不是列表")
                for pos, fragment in enumerate(raw_calls):
                    if not isinstance(fragment, dict):
                        raise LLMProtocolError("模型 tool_call 分片不是对象")
                    raw_idx = fragment.get("index", pos)
                    index = raw_idx if isinstance(raw_idx, int) and not isinstance(raw_idx, bool) else pos
                    slot = tool_calls_by_index.setdefault(
                        index,
                        {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                    )
                    frag_id = fragment.get("id")
                    if frag_id:
                        if not isinstance(frag_id, str):
                            raise LLMProtocolError("模型 tool_call.id 不是字符串")
                        slot["id"] += frag_id
                    fn = fragment.get("function")
                    if fn is not None:
                        if not isinstance(fn, dict):
                            raise LLMProtocolError("模型 tool_call.function 不是对象")
                        for field_name in ("name", "arguments"):
                            piece = fn.get(field_name)
                            if piece:
                                if not isinstance(piece, str):
                                    raise LLMProtocolError(f"模型 tool_call.function.{field_name} 不是字符串")
                                slot["function"][field_name] += piece

            if finish_reason == "length" and tool_calls_by_index:
                raise LLMTransportError("模型输出达到长度上限被截断，已丢弃未完成的工具调用")

        usage = chunk.get("usage")
        if isinstance(usage, dict) and usage:
            latest_usage = usage

    if not text_parts and not tool_calls_by_index:
        raise LLMProtocolError("模型未返回文本或工具调用")

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(text_parts) or None,
    }
    if tool_calls_by_index:
        ordered_calls: list[dict[str, Any]] = []
        for idx in sorted(tool_calls_by_index):
            call = tool_calls_by_index[idx]
            call_id = call["id"].strip()
            fn_name = call["function"]["name"].strip()
            raw_args = call["function"]["arguments"].strip() or "{}"
            if not call_id or not fn_name:
                raise LLMProtocolError("模型工具调用缺少 id 或函数名")
            try:
                parsed_args = json.loads(raw_args)
            except json.JSONDecodeError as exc:
                raise LLMProtocolError(f"工具 {fn_name} 的参数不是完整合法的 JSON") from exc
            if not isinstance(parsed_args, dict):
                raise LLMProtocolError(f"工具 {fn_name} 的参数必须是 JSON 对象")
            call["id"] = call_id
            call["function"]["name"] = fn_name
            call["function"]["arguments"] = raw_args
            ordered_calls.append(call)
        message["tool_calls"] = ordered_calls

    return message, latest_usage
