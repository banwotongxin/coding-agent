"""A 板块单元测试：规划、决策守卫、错误分级、四态验收、并发子智能体与中断恢复。"""
from __future__ import annotations

import copy
import itertools
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any

from jitcode.agent import (
    Agent,
    Budget,
    Plan,
    STATUS_BLOCKED,
    STATUS_CANCELLED,
    STATUS_COMPLETED,
    STATUS_UNVERIFIED,
)
from jitcode.agent.decision import (
    PERMISSION_DENIED_NOTE,
    REPEAT_NOTE,
    USER_DENIED_NOTE,
    Guard,
    classify_error,
)
from jitcode.agent.subagent import is_review_rejection
from jitcode.learning import Store
from jitcode.runtime import Runtime

_ids = itertools.count(1)


def say(text: str) -> dict[str, Any]:
    return {"role": "assistant", "content": text}


def call(*specs: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": f"call_{next(_ids)}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for name, args in specs
        ],
    }


def act(name: str, **args: Any) -> dict[str, Any]:
    return {"name": name, "args": args, "id": "x"}


class FakeModel:
    def __init__(self, script: list[Any], tokens: int = 10):
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []
        self.tokens = tokens

    def chat(self, messages: Any, tools: Any, emit: Any, cancel: Any) -> dict[str, Any]:
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": [t["function"]["name"] for t in tools],
            }
        )
        if not self.script:
            raise AssertionError("模型脚本已用完")
        step = self.script.pop(0)
        if callable(step):
            step = step(messages, tools)
        emit("usage", tokens=self.tokens)
        return step


class PlanAndGuardTests(unittest.TestCase):
    def test_plan_validation_and_corrupt_recovery(self) -> None:
        plan = Plan()
        plan.update({"items": [{"title": "读代码", "status": "done"}, {"title": "修复", "status": "in_progress"}]})
        self.assertEqual(len(plan.open), 1)
        self.assertIn("[x] 读代码", plan.render())
        with self.assertRaises(ValueError):
            plan.update({"items": [{"title": "a", "status": "in_progress"}, {"title": "b", "status": "in_progress"}]})
        self.assertEqual(Plan.from_data("corrupt").items, [])

    def test_fingerprint_isolates_files_and_workspace_version(self) -> None:
        guard = Guard()
        ra, rb = act("read_file", path="a.py"), act("read_file", path="b.py")
        self.assertEqual(guard.after(ra, True), "")
        self.assertEqual(guard.after(rb, True), "")
        guard.after(act("edit_file", path="./a.py", old="1", new="2"), True)
        self.assertEqual(guard.after(ra, True), "")
        self.assertEqual(guard.after(rb, True), REPEAT_NOTE)
        guard.after(act("run_command", argv=["echo", "ok"]), True)
        self.assertEqual(guard.after(rb, True), "")

    def test_error_classification_denied_scope_and_last_error_reset(self) -> None:
        self.assertEqual(classify_error("edit_file", {"output": "只读或未获批准"}), "user_denied")
        self.assertEqual(classify_error("read_file", {"output": "禁止访问受保护路径"}), "permission_denied")
        self.assertEqual(classify_error("run_tests", {"exit_code": 1, "output": "FAIL"}), "command_error")
        self.assertEqual(classify_error("x", {"error_code": "custom"}), "custom")

        guard = Guard()
        deny_a = act("edit_file", path="a.py", old="1", new="2")
        write_a = act("write_file", path="a.py", content="x")
        edit_b = act("edit_file", path="b.py", old="2", new="3")
        self.assertEqual(guard.after(deny_a, False, error_code="user_denied"), USER_DENIED_NOTE)
        # 禁止重试同一路径（包括换 write_file 绕过），但不误伤 b.py
        with self.assertRaisesRegex(RuntimeError, "已被用户拒绝"):
            guard.before([deny_a], [])
        with self.assertRaisesRegex(RuntimeError, "已被用户拒绝"):
            guard.before([write_a], [])
        guard.before([edit_b], [])
        # 成功后必须清空 last_error_*
        self.assertEqual(guard.after(edit_b, True), "")
        self.assertEqual(guard.last_error_code, "")
        self.assertEqual(guard.last_error_tool, "")

        # 相同参数失败 2 次时，USER_DENIED / PERMISSION / REPEAT / failure_hint 正确组合
        g2 = Guard()
        miss = act("read_file", path="missing.py")
        g2.after(miss, False, error_code="io_error")
        note2 = g2.after(miss, False, error_code="io_error")
        self.assertIn(REPEAT_NOTE, note2)
        self.assertEqual(
            Guard().after(act("read_file", path=".env"), False, error_code="permission_denied"),
            PERMISSION_DENIED_NOTE,
        )

    def test_duplicate_in_same_batch_and_invalid_args_threshold(self) -> None:
        r = act("read_file", path="a.py")
        with self.assertRaisesRegex(RuntimeError, "陷入循环"):
            Guard().before([r, r, r, r], [])

        arg_hist = [{"name": "edit_file", "ok": False, "error_code": "invalid_args"}] * 3
        Guard().before([act("edit_file", path="a.py")], arg_hist)
        with self.assertRaisesRegex(RuntimeError, "连续失败 4 次"):
            Guard().before([act("edit_file", path="a.py")], arg_hist + [arg_hist[0]])

    def test_review_rejection_parses_markdown_and_prefixes(self) -> None:
        self.assertTrue(is_review_rejection("NEEDS_WORK\n缺少测试"))
        self.assertTrue(is_review_rejection("**NEEDS_WORK** 缺少边界检查"))
        self.assertTrue(is_review_rejection("审查结论：`NEEDS_WORK`"))
        self.assertTrue(is_review_rejection("需继续修改 a.py:10"))
        self.assertFalse(is_review_rejection("PASS\n没有发现问题"))
        self.assertFalse(is_review_rejection("通过：代码整洁"))


class AgentCoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / "a.py").write_text("A = 1\n", encoding="utf-8")
        (self.root / "b.py").write_text("B = 2\n", encoding="utf-8")
        self.store = Store(self.root, ":memory:")
        self.events: list[tuple[str, dict[str, Any]]] = []

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def make_agent(self, script: list[Any], approve: Any = None, **kwargs: Any) -> Agent:
        self.model = FakeModel(script)
        return Agent(
            self.root,
            approve or (lambda _d: True),
            lambda ev, **kw: self.events.append((ev, kw)),
            model=self.model,
            store=self.store,
            **kwargs,
        )

    def evs(self, name: str) -> list[dict[str, Any]]:
        return [kw for ev, kw in self.events if ev == name]

    def test_four_states_completed_unverified_blocked_cancelled(self) -> None:
        # 1) 未运行测试 -> unverified，绝不报告通过
        agent = self.make_agent([say("只读分析完成")], learning=False)
        reply = agent.run("分析代码", readonly=True)
        self.assertIn("未运行有效验证", reply)
        self.assertEqual(agent.last_result.status, STATUS_UNVERIFIED)
        self.assertFalse(agent.last_result.verified)

        # 2) 测试失败 -> 引导修复并复测通过 -> completed
        fail_cmd = [sys.executable, "-c", "raise SystemExit(1)"]
        pass_cmd = [sys.executable, "-c", "pass"]
        agent = self.make_agent(
            [
                call(("run_tests", {"argv": fail_cmd})),
                say("失败了"),
                call(("edit_file", {"path": "a.py", "old": "A = 1", "new": "A = 2"})),
                call(("run_tests", {"argv": pass_cmd})),
                say("已修复并通过"),
            ],
            learning=False,
        )
        reply = agent.run("修复失败测试")
        self.assertIn("测试进程退出码为 0", reply)
        self.assertEqual(agent.last_result.status, STATUS_COMPLETED)
        self.assertTrue(agent.last_result.verified)
        self.assertTrue(any("run_tests 未通过" in e["text"] for e in self.evs("agent.notice")))

        # 3) 测试失败且无法修复 -> 诚实标为 blocked（不抛异常崩溃）
        agent = self.make_agent(
            [call(("run_tests", {"argv": fail_cmd})), say("失败"), say("缺少依赖无法修复")],
            learning=False,
        )
        reply = agent.run("跑测试")
        self.assertIn("受阻", reply)
        self.assertEqual(agent.last_result.status, STATUS_BLOCKED)
        self.assertFalse(agent.last_result.verified)

        # 4) 用户取消 -> cancelled，且不向经验库写负奖励
        learned: list[Any] = []
        orig_learn = self.store.learn
        self.store.learn = lambda *a, **k: learned.append((a, k))  # type: ignore[method-assign]
        try:
            def cancel_after_fail(_msgs: Any, _tools: Any) -> dict[str, Any]:
                agent.cancel.set()
                return say("准备取消")

            agent = self.make_agent([call(("run_tests", {"argv": fail_cmd})), cancel_after_fail], learning=True)
            with self.assertRaises(InterruptedError):
                agent.run("运行后取消")
            self.assertEqual(agent.last_result.status, STATUS_CANCELLED)
            self.assertEqual(learned, [])
        finally:
            self.store.learn = orig_learn  # type: ignore[method-assign]

    def test_plan_does_not_spend_budget_and_resumes(self) -> None:
        plan = {"items": [{"title": "检查", "status": "done"}, {"title": "修复", "status": "in_progress"}]}
        done = {"items": [{"title": "检查", "status": "done"}, {"title": "修复", "status": "done"}]}
        agent = self.make_agent([call(("update_plan", plan)), call(("update_plan", done)), say("完")], steps=1, learning=False)
        agent.run("多步任务")
        self.assertEqual(len(self.evs("plan.updated")), 2)
        sid = self.evs("session.started")[-1]["session_id"]
        self.assertEqual(self.store.load(sid)["history"], [])

    def test_failure_hint_not_shadowed_by_repeat_note(self) -> None:
        miss = ("read_file", {"path": "nope.py"})
        agent = self.make_agent([call(miss), call(miss), say("找不到文件")], learning=False)
        agent.run("找文件")
        tool_msgs = [m for m in self.model.calls[2]["messages"] if m["role"] == "tool"]
        payload = json.loads(tool_msgs[-1]["content"])
        self.assertIn("agent_note", payload)
        self.assertIn(REPEAT_NOTE, payload["agent_note"])
        self.assertIn("连续失败 2 次", payload["agent_note"])

    def test_last_error_cleared_before_later_cancel(self) -> None:
        agent = self.make_agent(
            [
                call(("read_file", {"path": "nope.py"})),
                call(("read_file", {"path": "a.py"})),
                lambda _m, _t: (agent.cancel.set() or say("取消")),
            ],
            learning=False,
        )
        with self.assertRaises(InterruptedError):
            agent.run("先错后成再取消")
        self.assertEqual(agent.last_result.error_type, "cancelled")
        self.assertEqual(agent.last_result.error_tool, "")

    def test_parallel_delegates_and_budget_share(self) -> None:
        barrier = threading.Barrier(2, timeout=5)

        def child_step(msgs: Any, _tools: Any) -> dict[str, Any]:
            barrier.wait()
            return say("done:" + msgs[1]["content"])

        agent = self.make_agent(
            [call(("delegate", {"task": "t1"}), ("delegate", {"task": "t2"})), child_step, child_step, say("合并")],
            budget=Budget(steps=10, tokens=20_000, seconds=60),
            learning=False,
        )
        reply = agent.run("并行探索")
        self.assertTrue(reply.startswith("合并"))
        started = self.evs("subagent.started")
        self.assertEqual(len(started), 2)
        self.assertNotEqual(started[0]["subagent_id"], started[1]["subagent_id"])

    def test_auto_review_skips_failing_tests_and_parses_rejection(self) -> None:
        fail_cmd = [sys.executable, "-c", "raise SystemExit(1)"]
        pass_cmd = [sys.executable, "-c", "pass"]
        edit = ("edit_file", {"path": "a.py", "old": "A = 1", "new": "A = 2"})
        # 测试失败时不应浪费 token 跑自动审查
        agent = self.make_agent(
            [call(edit), call(("run_tests", {"argv": fail_cmd})), say("失败"), say("放弃")],
            auto_review=True,
            learning=False,
        )
        agent.run("改但测不过")
        self.assertEqual(self.evs("subagent.started"), [])

        # 测试通过时自动审查触发一次，Markdown 打回被正确识别
        (self.root / "a.py").write_text("A = 1\n", encoding="utf-8")
        self.events.clear()
        agent = self.make_agent(
            [
                call(edit),
                call(("run_tests", {"argv": pass_cmd})),
                say("初版完成"),
                say("**NEEDS_WORK** 缺少边界说明"),
                say("已补说明"),
            ],
            auto_review=True,
            learning=False,
        )
        reply = agent.run("改 A")
        self.assertTrue(reply.startswith("已补说明"))
        self.assertEqual(len(self.evs("subagent.started")), 1)
        self.assertTrue(any("自动代码审查提出" in e["text"] for e in self.evs("agent.notice")))

    def test_soft_budget_notice_at_80_percent(self) -> None:
        agent = self.make_agent(
            [
                call(("read_file", {"path": "a.py"})),
                call(("read_file", {"path": "b.py"})),
                call(("read_file", {"path": "a.py"})),
                say("收尾"),
            ],
            budget=Budget(steps=3, tokens=10000, seconds=60),
            learning=False,
        )
        agent.run("读")
        self.assertEqual(len([e for e in self.evs("agent.notice") if "预算提醒" in e["text"]]), 1)

    def test_malformed_tool_return_is_handled_safely(self) -> None:
        orig_exec = Runtime.execute

        def bad_exec(rt: Any, name: str, args: dict[str, Any]) -> Any:
            return None if name == "read_file" else orig_exec(rt, name, args)

        Runtime.execute = bad_exec  # type: ignore[method-assign]
        try:
            agent = self.make_agent([call(("read_file", {"path": "a.py"})), say("处理了异常返回")], learning=False)
            agent.run("读")
            self.assertFalse(agent.last_result.verified)
            sid = self.evs("session.started")[-1]["session_id"]
            self.assertFalse(self.store.load(sid)["history"][0]["ok"])
        finally:
            Runtime.execute = orig_exec  # type: ignore[method-assign]


if __name__ == "__main__":
    unittest.main()
