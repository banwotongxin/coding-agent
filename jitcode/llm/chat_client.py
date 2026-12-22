"""同步 OpenAI 兼容 Chat Completions 客户端与向后兼容 Model 适配器。"""
from __future__ import annotations

import http.client as http
import json
import uuid
from concurrent.futures import CancelledError
from threading import Event
from time import monotonic
from typing import Any, Sequence

from ..domain.errors import (
    LLMAuthError,
    LLMContextLengthError,
    LLMError,
    LLMProtocolError,
    LLMRateLimitError,
    LLMTransportError,
)
from ..domain.events import EVENT_MESSAGE_DELTA, EVENT_USAGE, EventCallback
from .config import ModelProfile, OutputParamStyle, validate_service_endpoint
from .stream import assemble_assistant_response, is_context_length_error_payload, iter_response_chunks
from .tokenizer import TokenCounter, create_token_counter, serialize_compact
from .usage import UsageRecord, resolve_usage_record


def _parse_retry_after(header_value: str | None) -> float | None:
    if not header_value:
        return None
    try:
        val = float(header_value.strip())
        return max(0.0, min(30.0, val))
    except ValueError:
        return None


def _is_unsupported_output_param_error(error_body: str, param_name: str) -> bool:
    lowered = error_body.lower()
    return param_name.lower() in lowered and any(
        hint in lowered for hint in ("unsupported", "unknown", "unrecognized", "extra_forbidden", "not permitted")
    )


class ChatClient:
    """支持输出上限参数协商、流式工具重组、三态用量结算与瞬时错误重试的模型客户端。"""

    def __init__(self, profile: ModelProfile | None = None, counter: TokenCounter | None = None):
        self.profile = profile or ModelProfile.from_env()
        self.counter = counter or create_token_counter(self.profile.tokenizer_name, self.profile.model_name)
        self._negotiated_output_style: OutputParamStyle = self.profile.output_param_style

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        emit: EventCallback,
        cancel: Event,
    ) -> dict[str, Any]:
        message, _ = self.chat_with_usage(messages, tools, emit, cancel)
        return message

    def chat_with_usage(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        emit: EventCallback,
        cancel: Event,
    ) -> tuple[dict[str, Any], UsageRecord]:
        deadline = monotonic() + self.profile.request_deadline_sec

        def check_guard() -> None:
            if cancel.is_set():
                raise CancelledError("模型请求已取消")
            if monotonic() >= deadline:
                raise TimeoutError(f"模型请求超过 {int(self.profile.request_deadline_sec)} 秒")

        check_guard()
        url, _ = validate_service_endpoint(self.profile.base_url, self.profile.api_key)
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream, application/json",
        }
        if self.profile.api_key:
            headers["Authorization"] = "Bearer " + self.profile.api_key

        estimated_input = self.counter.count_request(messages, tools)
        path = url.path.rstrip("/") + "/chat/completions"
        attempts_left = self.profile.max_retries + 1
        backoff_sec = 0.5

        while True:
            attempts_left -= 1
            attempt_id = uuid.uuid4().hex[:16]
            emitted_delta = False

            def tracked_emit(event: str, **params: Any) -> None:
                nonlocal emitted_delta
                if event == EVENT_MESSAGE_DELTA:
                    emitted_delta = True
                emit(event, **params)

            body: dict[str, Any] = {
                "model": self.profile.model_name,
                "messages": list(messages),
                "stream": True,
                "stream_options": {"include_usage": True},
            }
            if tools:
                body["tools"] = list(tools)
            if self._negotiated_output_style != "omit" and self.profile.max_output_tokens > 0:
                body[self._negotiated_output_style] = self.profile.max_output_tokens

            connection_cls = http.HTTPSConnection if url.scheme == "https" else http.HTTPConnection
            conn = connection_cls(url.hostname, url.port, timeout=self.profile.connect_timeout_sec)
            try:
                payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
                conn.request("POST", path, payload, headers)
                with conn.getresponse() as response:
                    check_guard()
                    status = response.status
                    if 300 <= status < 400:
                        raise LLMTransportError(f"拒绝模型服务重定向 HTTP {status}")
                    if not 200 <= status < 300:
                        err_raw = response.read(65536).decode("utf-8", errors="replace")
                        if (
                            status == 400
                            and self._negotiated_output_style == "max_completion_tokens"
                            and _is_unsupported_output_param_error(err_raw, "max_completion_tokens")
                        ):
                            self._negotiated_output_style = "max_tokens"
                            attempts_left += 1
                            continue
                        if (
                            status == 400
                            and self._negotiated_output_style == "max_tokens"
                            and _is_unsupported_output_param_error(err_raw, "max_tokens")
                        ):
                            self._negotiated_output_style = "max_completion_tokens"
                            attempts_left += 1
                            continue
                        if status == 400 and "stream_options" in err_raw.lower():
                            # 兼容不支持 stream_options 的本地网关
                            body.pop("stream_options", None)
                        raise self._classify_http_error(status, err_raw, response.getheader("Retry-After"))

                    assistant_msg, raw_usage = assemble_assistant_response(
                        iter_response_chunks(response, check_guard),
                        tracked_emit,
                    )
                    check_guard()
                    estimated_output = self._estimate_assistant_output(assistant_msg)
                    usage_record = resolve_usage_record(
                        attempt_id,
                        raw_usage,
                        estimated_input=estimated_input,
                        estimated_output=estimated_output,
                    )
                    emit(EVENT_USAGE, **usage_record.as_event_params())
                    return assistant_msg, usage_record
            except (CancelledError, LLMAuthError, LLMContextLengthError, LLMProtocolError):
                raise
            except TimeoutError:
                check_guard()
                err: Exception = TimeoutError(f"模型连接或读取超时（{int(self.profile.connect_timeout_sec)} 秒）")
                if emitted_delta or attempts_left <= 0:
                    raise err from None
                self._wait_retry(cancel, backoff_sec, deadline)
                backoff_sec = min(4.0, backoff_sec * 2)
            except LLMRateLimitError as exc:
                check_guard()
                if emitted_delta or attempts_left <= 0:
                    raise
                wait_time = exc.retry_after if exc.retry_after is not None else backoff_sec
                self._wait_retry(cancel, wait_time, deadline)
                backoff_sec = min(8.0, backoff_sec * 2)
            except LLMTransportError:
                check_guard()
                if emitted_delta or attempts_left <= 0:
                    raise
                self._wait_retry(cancel, backoff_sec, deadline)
                backoff_sec = min(4.0, backoff_sec * 2)
            except (OSError, http.HTTPException) as exc:
                check_guard()
                transport_err = LLMTransportError(f"模型网络请求失败：{type(exc).__name__}")
                if emitted_delta or attempts_left <= 0:
                    raise transport_err from None
                self._wait_retry(cancel, backoff_sec, deadline)
                backoff_sec = min(4.0, backoff_sec * 2)
            except (TypeError, AttributeError, KeyError) as exc:
                raise LLMProtocolError("模型返回的消息结构无效") from exc
            finally:
                conn.close()

    def _estimate_assistant_output(self, assistant_msg: dict[str, Any]) -> int:
        total = 0
        if assistant_msg.get("content"):
            total += self.counter.count_text(str(assistant_msg["content"]))
        if assistant_msg.get("tool_calls"):
            total += self.counter.count_text(serialize_compact(assistant_msg["tool_calls"]))
        return max(1, total)

    @staticmethod
    def _classify_http_error(status: int, err_body: str, retry_after_header: str | None) -> LLMError:
        reason = http.responses.get(status, "请求失败")
        if status in (401, 403):
            return LLMAuthError(f"模型服务鉴权失败 HTTP {status}: {reason}")
        if status == 429:
            return LLMRateLimitError(
                f"模型服务触发限流 HTTP 429: {reason}",
                retry_after=_parse_retry_after(retry_after_header),
            )
        if status == 400 and is_context_length_error_payload(err_body):
            return LLMContextLengthError("模型服务报告请求超出上下文长度限制 (HTTP 400)")
        if 400 <= status < 500:
            return LLMProtocolError(f"模型请求被拒绝 HTTP {status}: {reason}")
        return LLMTransportError(f"模型服务异常 HTTP {status}: {reason}")

    @staticmethod
    def _wait_retry(cancel: Event, delay_sec: float, deadline: float) -> None:
        remaining = max(0.0, deadline - monotonic())
        actual_wait = min(delay_sec, remaining)
        if actual_wait > 0 and cancel.wait(actual_wait):
            raise CancelledError("模型请求已取消")
        if monotonic() >= deadline:
            raise TimeoutError("模型请求在重试等待期间超时")


class Model:
    """与原 jitcode.models.Model 完全兼容的门面类。"""

    def __init__(self, profile: ModelProfile | None = None):
        self._profile = profile or ModelProfile.from_env()
        self.api_key = self._profile.api_key
        self.base_url = self._profile.base_url
        self.model = self._profile.model_name
        self.client = ChatClient(self._profile)

    @property
    def profile(self) -> ModelProfile:
        if (
            self.api_key != self._profile.api_key
            or self.base_url != self._profile.base_url
            or self.model != self._profile.model_name
        ):
            self._profile = ModelProfile(
                base_url=self.base_url,
                api_key=self.api_key,
                model_name=self.model,
                context_window=self._profile.context_window,
                max_output_tokens=self._profile.max_output_tokens,
                safety_margin_tokens=self._profile.safety_margin_tokens,
                output_param_style=self._profile.output_param_style,
                tokenizer_name=self._profile.tokenizer_name,
                compat_char_limit=self._profile.compat_char_limit,
                connect_timeout_sec=self._profile.connect_timeout_sec,
                request_deadline_sec=self._profile.request_deadline_sec,
                max_retries=self._profile.max_retries,
            )
            self.client = ChatClient(self._profile)
        return self._profile

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        tools: Sequence[dict[str, Any]] | None,
        emit: EventCallback,
        cancel: Event,
    ) -> dict[str, Any]:
        return self.client.chat(messages, tools, emit, cancel)
