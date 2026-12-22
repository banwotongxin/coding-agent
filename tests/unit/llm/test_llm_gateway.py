from __future__ import annotations

import io
import json
import threading
import unittest
from email.message import Message
from http.server import BaseHTTPRequestHandler, HTTPServer

from jitcode.domain import (
    LLMAuthError,
    LLMContextLengthError,
    LLMProtocolError,
    LLMTransportError,
    LineSpan,
    stable_id,
)
from jitcode.llm import (
    ChatClient,
    CircuitBreaker,
    ConservativeBoundCounter,
    EmbeddingClient,
    EmbeddingProfile,
    ModelProfile,
    assemble_assistant_response,
    create_token_counter,
    iter_response_chunks,
    resolve_usage_record,
)


class _FakeHTTPResponse:
    def __init__(self, body: bytes, content_type: str = "text/event-stream"):
        self._buf = io.BytesIO(body)
        self.headers = Message()
        self.headers["Content-Type"] = content_type

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def readline(self, limit: int = -1) -> bytes:
        return self._buf.readline(limit)


class LLMGatewayTests(unittest.TestCase):
    def test_linespan_closed_interval_and_stable_id(self) -> None:
        single = LineSpan(10, 10)
        self.assertEqual(single.line_count, 1)
        self.assertEqual(single.format_compact(), "10")
        lines = [f"line_{i}" for i in range(1, 30)]
        self.assertEqual(single.slice_lines(lines), "line_10")

        left = LineSpan(5, 15)
        right = LineSpan(12, 25)
        self.assertTrue(left.overlaps_or_adjacent(right))
        self.assertEqual(left.merge(right), LineSpan(5, 25))
        self.assertFalse(LineSpan(1, 4).overlaps_or_adjacent(LineSpan(6, 10), gap=0))
        self.assertTrue(LineSpan(1, 4).overlaps_or_adjacent(LineSpan(5, 10), gap=1))

        with self.assertRaises(ValueError):
            LineSpan(0, 5)
        with self.assertRaises(ValueError):
            LineSpan(8, 7)

        self.assertEqual(stable_id("ev", "a", 1), stable_id("ev", "a", 1))
        self.assertNotEqual(stable_id("ev", "a", 1), stable_id("ev", "a", 2))

    def test_token_counters_do_not_underestimate_cjk_or_json(self) -> None:
        conservative = ConservativeBoundCounter()
        auto_counter = create_token_counter("auto", "gpt-4.1-mini")

        class _MockBPE:
            def encode(self, text: str, disallowed_special: tuple = ()) -> list[int]:
                # 模拟典型 BPE：约每 3.5 个 UTF-8 字节 1 个 Token
                data = text.encode("utf-8")
                return list(range(max(1, (len(data) + 3) // 4))) if data else []

        from jitcode.llm import TiktokenCounter

        tik = TiktokenCounter(_MockBPE(), "mock_bpe")
        sample_msgs = [
            {"role": "system", "content": "你是本地编程助手，不要修改测试。"},
            {"role": "user", "content": '{"expected": 12, "got": 10, "symbols": ["a","b","c","d"]}'},
        ]
        tools = [{"type": "function", "function": {"name": "run_tests", "parameters": {"type": "object"}}}]
        c_count = conservative.count_request(sample_msgs, tools)
        t_count = tik.count_request(sample_msgs, tools)
        a_count = auto_counter.count_request(sample_msgs, tools)
        self.assertGreaterEqual(c_count, t_count)
        self.assertGreater(a_count, 0)

    def test_sse_interleaved_tool_calls_and_truncation_guards(self) -> None:
        frames = [
            'data: {"choices":[{"delta":{"content":"先检查"}}]}\n\n',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_","arguments":"{\\"pa"}},{"index":1,"id":"c2","function":{"name":"search","arguments":"{\\"query\\":\\"fee\\"}"}}]}}]}\n\n',
            'data: {"choices":[{"delta":{"content":"文件","tool_calls":[{"index":0,"function":{"name":"file","arguments":"th\\":\\"cart.py\\"}"}}]}}]}\n\n',
            'data: {"usage":{"prompt_tokens":100,"completion_tokens":25,"total_tokens":125}}\n\n',
            "data: [DONE]\n\n",
        ]
        resp = _FakeHTTPResponse("".join(frames).encode("utf-8"))
        deltas: list[str] = []
        msg, raw_usage = assemble_assistant_response(
            iter_response_chunks(resp, lambda: None),
            lambda ev, **kw: deltas.append(kw["text"]) if ev == "message.delta" else None,
        )
        self.assertEqual("".join(deltas), "先检查文件")
        self.assertEqual(msg["content"], "先检查文件")
        self.assertEqual(len(msg["tool_calls"]), 2)
        self.assertEqual(msg["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"path": "cart.py"})
        self.assertEqual(msg["tool_calls"][1]["id"], "c2")

        usage = resolve_usage_record("att_1", raw_usage, estimated_input=90, estimated_output=20)
        self.assertEqual(usage.source, "measured")
        self.assertEqual(usage.total_tokens, 125)

        # 未收到 [DONE] 的中断流必须抛出 LLMTransportError，绝不返回半截调用
        broken_resp = _FakeHTTPResponse(frames[0].encode("utf-8"))
        with self.assertRaises(LLMTransportError):
            assemble_assistant_response(iter_response_chunks(broken_resp, lambda: None), lambda *a, **k: None)

        # 半截非法 JSON 参数必须抛出 LLMProtocolError
        bad_json_frames = (
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"read_file","arguments":"{\\"path\\":"}}]}}]}\n\n'
            "data: [DONE]\n\n"
        )
        with self.assertRaises(LLMProtocolError):
            assemble_assistant_response(
                iter_response_chunks(_FakeHTTPResponse(bad_json_frames.encode("utf-8")), lambda: None),
                lambda *a, **k: None,
            )

    def test_chat_client_output_param_negotiation_and_error_classification(self) -> None:
        received_bodies: list[dict] = []

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: object) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                received_bodies.append(body)
                if "max_completion_tokens" in body:
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":{"message":"Unsupported parameter: max_completion_tokens"}}')
                    return
                if body.get("messages", [{}])[0].get("content") == "TRIGGER_CTX_OVERFLOW":
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"error":{"code":"context_length_exceeded","message":"maximum context length"}}')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                reply = {"choices": [{"message": {"role": "assistant", "content": "ok"}}]}
                self.wfile.write(json.dumps(reply).encode("utf-8"))

        server = HTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            port = server.server_port
            profile = ModelProfile(
                base_url=f"http://127.0.0.1:{port}/v1",
                api_key="",
                model_name="test-local",
                max_output_tokens=1024,
                output_param_style="max_completion_tokens",
                max_retries=0,
            )
            client = ChatClient(profile)
            usage_events: list[dict] = []
            msg = client.chat(
                [{"role": "user", "content": "hi"}],
                None,
                lambda ev, **kw: usage_events.append(kw) if ev == "usage" else None,
                threading.Event(),
            )
            self.assertEqual(msg["content"], "ok")
            self.assertEqual(len(received_bodies), 2)
            self.assertIn("max_completion_tokens", received_bodies[0])
            self.assertEqual(received_bodies[1].get("max_tokens"), 1024)
            # 服务端未返回 usage 时自动结算一次 estimated 用量，绝不当作 0 消耗
            self.assertEqual(len(usage_events), 1)
            self.assertEqual(usage_events[0]["usage_source"], "estimated")
            self.assertGreater(usage_events[0]["tokens"], 0)

            with self.assertRaises(LLMContextLengthError):
                client.chat(
                    [{"role": "user", "content": "TRIGGER_CTX_OVERFLOW"}],
                    None,
                    lambda *a, **k: None,
                    threading.Event(),
                )
        finally:
            server.shutdown()
            server.server_close()

        # 非本地地址未走 HTTPS 必须立即拒绝
        insecure = ChatClient(ModelProfile(base_url="http://example.com/v1", api_key="sk-test"))
        with self.assertRaises(LLMAuthError):
            insecure.chat([{"role": "user", "content": "hi"}], None, lambda *a, **k: None, threading.Event())

    def test_circuit_breaker_recovers_after_cooldown(self) -> None:
        now = [100.0]
        breaker = CircuitBreaker(failure_threshold=2, cooldown_sec=30.0, clock=lambda: now[0])
        profile = EmbeddingProfile(base_url="http://127.0.0.1:9/v1", api_key="", model_name="emb-test")
        emb = EmbeddingClient(profile, breaker=breaker)

        for _ in range(2):
            with self.assertRaises(LLMTransportError):
                emb.embed(["hello"])
        self.assertEqual(breaker.state, "open")
        self.assertFalse(emb.is_available)

        # 冷却期满后自动进入 half_open 恢复可用探测，而非永久失效
        now[0] += 31.0
        self.assertEqual(breaker.state, "half_open")
        self.assertTrue(emb.is_available)


if __name__ == "__main__":
    unittest.main()
