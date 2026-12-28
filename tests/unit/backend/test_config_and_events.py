"""F 模块基础设施测试：分层配置、事件总线、双口径费用/配额、脱敏轮转 Trace、有序事件流。"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from jitcode.config import ConfigProvider, bucket_percent, load_settings
from jitcode.events import (
    CostTracker,
    EventBus,
    LocalJsonlTraceSink,
    QuotaExceededError,
    QuotaGuard,
    RunEventStream,
    redact_text,
)


class ConfigAndEventsTests(unittest.TestCase):
    def test_layered_config_and_project_whitelist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            root.mkdir()
            gpath = Path(tmp) / "global.json"
            gpath.write_text(json.dumps({"steps": 24, "max_daily_cost": 12.5}), encoding="utf-8")
            pdir = root / ".jitcode"
            pdir.mkdir()
            (pdir / "config.json").write_text(json.dumps({"steps": 12, "auto_review": True}), encoding="utf-8")

            provider = ConfigProvider(root, global_path=gpath, cli_overrides={"steps": 8})
            s = provider.get()
            self.assertEqual(s.steps, 8)
            self.assertTrue(s.auto_review)
            self.assertEqual(s.max_daily_cost, 12.5)
            self.assertFalse(s.allow_training)  # 默认安全：不允许训练

            # 项目配置禁止覆盖敏感项
            (pdir / "config.json").write_text(json.dumps({"allow_training": True}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "不允许"):
                load_settings(root, global_path=gpath)

            # 确定性灰度分桶 0..99
            b = bucket_percent("tenant_a", "proj_1")
            self.assertTrue(0 <= b < 100)
            self.assertEqual(b, bucket_percent("tenant_a", "proj_1"))

    def test_event_bus_bounded_errors_and_positional_name(self) -> None:
        bus = EventBus(max_errors=3, log_errors=False)
        seen: list[str] = []
        bus.subscribe("tool.started", lambda e: seen.append(e.params["name"]))

        def boom(_e):
            raise RuntimeError("subscriber fail")

        bus.subscribe("*", boom)
        for i in range(5):
            bus.publish("tool.started", name=f"t{i}")
        self.assertEqual(len(seen), 5)
        self.assertEqual(len(bus.errors), 3)  # 有界缓冲不泄漏

    def test_dual_ledger_cost_tracker_and_quota_guard(self) -> None:
        bus = EventBus(log_errors=False)
        tracker = CostTracker(
            model_name="gpt-4.1-mini",
            cost_map={"gpt-4.1-mini": {"input": 1.0, "output": 2.0, "cached": 0.5, "total": 1.5}},
        )
        tracker.attach(bus)

        bus.publish("session.started", session_id="s1")
        bus.publish("usage", input_tokens=1_000_000, output_tokens=500_000, cached_tokens=200_000)
        bus.publish("tool.completed", name="read_file", ok=True)
        self.assertAlmostEqual(tracker.current_summary()["estimated_cost"], 2.1, places=5)

        bus.publish("session.started", session_id="s2")
        bus.publish("usage", input_tokens=500_000, output_tokens=0)
        self.assertAlmostEqual(tracker.current_summary()["estimated_cost"], 0.5, places=5)
        self.assertAlmostEqual(tracker.lifetime_summary()["estimated_cost"], 2.6, places=5)

        guard = QuotaGuard(max_daily_cost=10.0, max_monthly_cost=20.0)
        guard.check("t1", daily_spent=5.0, monthly_spent=10.0)
        with self.assertRaises(QuotaExceededError):
            guard.check("t1", daily_spent=10.0, monthly_spent=10.0)
        with self.assertRaises(QuotaExceededError):
            QuotaGuard(global_circuit_breaker=True).check("t1", daily_spent=0.0, monthly_spent=0.0)

    def test_trace_sink_redaction_and_rotation(self) -> None:
        self.assertNotIn("sk-secret1234567890abcdef", redact_text("key=sk-secret1234567890abcdef"))
        self.assertNotIn("ghp_1234567890abcdefghij", redact_text("Authorization: Bearer ghp_1234567890abcdefghij"))
        with tempfile.TemporaryDirectory() as tmp:
            bus = EventBus(log_errors=False)
            with LocalJsonlTraceSink.in_directory(
                Path(tmp),
                run_id="r1",
                tenant_id="tenant_a",
                allow_training=False,
                max_bytes=1024,
                max_files=2,
            ) as sink:
                sink.attach(bus)
                for i in range(20):
                    bus.publish(
                        "tool.completed",
                        name="read_file",
                        ok=True,
                        output=f"api_key=supersecret_{i} " + ("x" * 120),
                    )
                folder = sink.path.parent
            files = list(folder.glob("*.jsonl"))
            self.assertLessEqual(len(files), 2)
            text = "\n".join(f.read_text(encoding="utf-8") for f in files)
            self.assertIn("[REDACTED]", text)
            self.assertNotIn("supersecret_", text)
            self.assertIn('"allow_training": false', text)

    def test_run_event_stream_replay_last_event_id(self) -> None:
        stream = RunEventStream(max_events=10)
        e1 = stream.append("a", n=1)
        e2 = stream.append("b", n=2)
        e3 = stream.append("c", n=3)
        self.assertEqual([e.seq for e in stream.replay(after_seq=e1.seq)], [e2.seq, e3.seq])
        self.assertIn(f"id: {e2.seq}", e2.to_sse())
        stream.close()
        items, closed = stream.wait_next(after_seq=e3.seq, timeout=0.1)
        self.assertEqual(items, [])
        self.assertTrue(closed)


if __name__ == "__main__":
    unittest.main()
