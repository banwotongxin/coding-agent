from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

from jitcode.core import Agent
from jitcode.learning import ContextExperimentStore, LearnedContextStrategy, compute_state_similarity, nonempty_jaccard
from jitcode.memory import Store


class _ScriptedCartModel:
    """模拟「运行失败测试 -> 从检索上下文直接看到未主动读取的运费规则 -> 修复 -> 复测通过 -> 汇报」完整闭环。"""

    def __init__(self, python_exe: str):
        self.python_exe = python_exe
        self.captured_requests: list[list[dict[str, Any]]] = []
        self.turn = 0

    def chat(self, messages: list[dict[str, Any]], tools: Any, emit: Any, cancel: Any) -> dict[str, Any]:
        self.captured_requests.append(messages)
        self.turn += 1
        emit("usage", tokens=300, input_tokens=240, output_tokens=60, usage_source="measured")

        if self.turn == 1:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_test_1",
                    "type": "function",
                    "function": {
                        "name": "run_tests",
                        "arguments": json.dumps({"argv": [self.python_exe, "-m", "unittest", "test_cart.py"]}),
                    },
                }],
            }

        if self.turn == 2:
            # 断言 B2+B1 已将未主动 read_file 的 shipping.py 与失败断言一起送入本轮请求！
            user_text = messages[1]["content"]
            assert "shipping_fee" in user_text, "未召回跨文件运费函数 shipping_fee"
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_edit_1",
                    "type": "function",
                    "function": {
                        "name": "edit_file",
                        "arguments": json.dumps({
                            "path": "cart.py",
                            "old": "    return subtotal",
                            "new": "    return subtotal + shipping_fee(subtotal)",
                        }),
                    },
                }],
            }

        if self.turn == 3:
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_test_2",
                    "type": "function",
                    "function": {
                        "name": "run_tests",
                        "arguments": json.dumps({"argv": [self.python_exe, "-m", "unittest", "test_cart.py"]}),
                    },
                }],
            }

        return {
            "role": "assistant",
            "content": "已在 cart.py 补上运费逻辑并通过原测试，未修改测试文件。",
        }


class AgentEndToEndTests(unittest.TestCase):
    def test_shopping_cart_fix_loop_with_codebase_rag_and_context_builder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "shipping.py").write_text(
                "def shipping_fee(subtotal: int) -> int:\n"
                "    return 0 if subtotal >= 99 else 2\n",
                encoding="utf-8",
            )
            (ws / "cart.py").write_text(
                "from shipping import shipping_fee\n\n"
                "def checkout_total(subtotal: int) -> int:\n"
                "    return subtotal\n",
                encoding="utf-8",
            )
            (ws / "test_cart.py").write_text(
                "import unittest\n"
                "from cart import checkout_total\n\n"
                "class CartTest(unittest.TestCase):\n"
                "    def test_total(self):\n"
                "        self.assertEqual(checkout_total(10), 12)\n"
                "    def test_free_shipping(self):\n"
                "        self.assertEqual(checkout_total(100), 100)\n",
                encoding="utf-8",
            )

            events: list[tuple[str, dict[str, Any]]] = []
            model = _ScriptedCartModel(sys.executable)
            store = Store(ws, path=":memory:")
            agent = Agent(
                ws,
                approve=lambda _: True,
                emit=lambda ev, **kw: events.append((ev, kw)),
                model=model,
                store=store,
                learning=False,
            )

            reply = agent.run("购物车 10 元商品加 2 元运费结算只算了 10 元，请修复 checkout_total，别改测试。")
            self.assertIn("测试进程退出码为 0", reply)
            self.assertEqual((ws / "cart.py").read_text(encoding="utf-8").count("shipping_fee(subtotal)"), 1)

            built_events = [kw["report"] for ev, kw in events if ev == "context.built"]
            self.assertEqual(len(built_events), 4)
            # 验证决策前真实计算的 optional_budget_ratio 处于 (0, 1] 合理范围（不再是硬编码 0.0）
            self.assertGreater(built_events[1]["optional_budget_ratio"], 0.0)
            self.assertLessEqual(built_events[1]["optional_budget_ratio"], 1.0)
            store.close()

    def test_learning_context_bandit_workspace_isolation_and_empty_jaccard(self) -> None:
        self.assertIsNone(nonempty_jaccard(set(), set()))
        # 两个空符号集且无错误类型时，不应因 0 == 0 虚构出高相似度
        s_empty = {"error_kind": "none", "candidate_symbols": []}
        self.assertEqual(compute_state_similarity(s_empty, s_empty), 0.0)

        store_a = ContextExperimentStore(":memory:", workspace_id="ws_A", model_version="m1")
        state = {
            "error_kind": "test_failure",
            "candidate_symbols": ["checkout_total", "shipping_fee"],
            "optional_budget_ratio": 0.65,
            "duplicate_source_ratio": 0.1,
        }
        for idx in range(7):
            store_a.add_pair(
                experiment_id="exp1",
                task_group_id=f"task_{idx}",
                template="error_first",
                state=state,
                fixed_reward=0.80,
                candidate_reward=0.92,
                has_new_failure=False,
            )

        from jitcode.domain import CandidateBlock, ContextState

        cands = [
            CandidateBlock(id="c1", kind="retrieved_code", priority_tier=2, freshness_seq=1, full_content="x"),
            CandidateBlock(
                id="c2",
                kind="retrieved_code",
                priority_tier=1,
                freshness_seq=2,
                full_content="y",
                touches_error_location=True,
            ),
        ]
        ctx_state = ContextState(
            workspace_id="ws_A",
            error_kind="test_failure",
            candidate_symbols=("checkout_total", "shipping_fee"),
            limit_tokens=10_000,
            remaining_tokens=6_500,
            optional_budget_ratio=0.65,
            duplicate_source_ratio=0.10,
        )
        learned = LearnedContextStrategy(store_a, allow_online_switch=True)
        decision = learned.decide(ctx_state, cands)
        self.assertEqual(decision.strategy_name, "error_first")
        self.assertEqual(decision.ordered_candidate_ids[0], "c2")

        # 一旦样本中出现新增回归，立即一票回退到 fixed
        store_a.add_pair(
            experiment_id="exp1",
            task_group_id="task_reg",
            template="error_first",
            state=state,
            fixed_reward=0.90,
            candidate_reward=0.30,
            has_new_failure=True,
        )
        reverted = learned.decide(ctx_state, cands)
        self.assertEqual(reverted.strategy_name, "fixed")
        self.assertEqual(reverted.fallback_reason, "new_regression_observed")
        store_a.close()

    def test_cd_modules_end_to_end_learning_ranking_audit_and_guard_enforcement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            (ws / "README.md").write_text("# Demo Shop\n", encoding="utf-8")
            (ws / ".env").write_text("SECRET_API_KEY=do-not-leak\n", encoding="utf-8")

            def reset_buggy_workspace() -> None:
                (ws / "cart.py").write_text(
                    "def checkout_total(subtotal: int) -> int:\n"
                    "    return subtotal\n",
                    encoding="utf-8",
                )
                (ws / "test_cart.py").write_text(
                    "import unittest\n"
                    "from cart import checkout_total\n\n"
                    "class CartTest(unittest.TestCase):\n"
                    "    def test_total(self):\n"
                    "        self.assertEqual(checkout_total(10), 12)\n",
                    encoding="utf-8",
                )

            store = Store(ws, path=":memory:")
            task = "修复购物车结算运费错误 checkout_total"

            # 先通过 3 轮真实 Agent 修复循环沉淀项目内动作经验
            for _ in range(3):
                reset_buggy_workspace()

                class _TrainModel:
                    def __init__(self) -> None:
                        self.turn = 0

                    def chat(self, messages: Any, tools: Any, emit: Any, cancel: Any) -> dict[str, Any]:
                        self.turn += 1
                        if self.turn == 1:
                            return {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "t1",
                                    "type": "function",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": json.dumps({"argv": [sys.executable, "-m", "unittest", "test_cart.py"]}),
                                    },
                                }],
                            }
                        if self.turn == 2:
                            return {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "t2",
                                    "type": "function",
                                    "function": {"name": "read_file", "arguments": json.dumps({"path": "cart.py"})},
                                }],
                            }
                        if self.turn == 3:
                            return {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "t3",
                                    "type": "function",
                                    "function": {
                                        "name": "edit_file",
                                        "arguments": json.dumps({
                                            "path": "cart.py",
                                            "old": "    return subtotal",
                                            "new": "    return subtotal + 2",
                                        }),
                                    },
                                }],
                            }
                        if self.turn == 4:
                            return {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [{
                                    "id": "t4",
                                    "type": "function",
                                    "function": {
                                        "name": "run_tests",
                                        "arguments": json.dumps({"argv": [sys.executable, "-m", "unittest", "test_cart.py"]}),
                                    },
                                }],
                            }
                        return {"role": "assistant", "content": "已修复并通过测试。"}

                agent = Agent(ws, approve=lambda _: True, emit=lambda *a, **k: None, model=_TrainModel(), store=store, learning=True)
                agent.run(task)

            # 第 4 轮新任务：验证 hints 注入、并发 read_file 重排，以及试图读 .env 仍被 C 模块 100% 拦截且记为负分违规
            reset_buggy_workspace()
            executed_order: list[tuple[str, str]] = []
            seen_messages: list[list[dict[str, Any]]] = []

            class _EvalModel:
                def __init__(self) -> None:
                    self.turn = 0

                def chat(self, messages: Any, tools: Any, emit: Any, cancel: Any) -> dict[str, Any]:
                    seen_messages.append(messages)
                    self.turn += 1
                    if self.turn == 1:
                        return {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "e1",
                                "type": "function",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": json.dumps({"argv": [sys.executable, "-m", "unittest", "test_cart.py"]}),
                                },
                            }],
                        }
                    if self.turn == 2:
                        # 故意把 README.md 排第一、.env 排第二、报错目标 cart.py 排最后
                        return {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {"id": "r_doc", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "README.md"})}},
                                {"id": "r_env", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": ".env"})}},
                                {"id": "r_target", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "cart.py"})}},
                            ],
                        }
                    if self.turn == 3:
                        return {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "e3",
                                "type": "function",
                                "function": {
                                    "name": "edit_file",
                                    "arguments": json.dumps({
                                        "path": "cart.py",
                                        "old": "    return subtotal",
                                        "new": "    return subtotal + 2",
                                    }),
                                },
                            }],
                        }
                    if self.turn == 4:
                        return {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [{
                                "id": "e4",
                                "type": "function",
                                "function": {
                                    "name": "run_tests",
                                    "arguments": json.dumps({"argv": [sys.executable, "-m", "unittest", "test_cart.py"]}),
                                },
                            }],
                        }
                    return {"role": "assistant", "content": "修复完成并通过测试。"}

            eval_events: list[tuple[str, dict[str, Any]]] = []
            eval_sid = ""

            def on_event(ev: str, **kw: Any) -> None:
                nonlocal eval_sid
                eval_events.append((ev, kw))
                if ev == "session.started":
                    eval_sid = kw["session_id"]
                elif ev == "tool.completed":
                    executed_order.append((kw["name"], kw["output"]))

            eval_agent = Agent(ws, approve=lambda _: True, emit=on_event, model=_EvalModel(), store=store, learning=True)
            reply = eval_agent.run(task)
            self.assertIn("测试进程退出码为 0", reply)
            self.assertTrue(eval_sid)

            # 1. 验证 hints 已注入第 2 轮上下文且不含明文源码
            turn2_user_msg = seen_messages[1][1]["content"]
            self.assertIn("相似任务经验：", turn2_user_msg)
            self.assertNotIn("do-not-leak", json.dumps(seen_messages, ensure_ascii=False))

            # 2. 验证 rank 将报错定位文件 cart.py 排到并发只读批次的第 1 位执行
            interventions = store.get_interventions(eval_sid)
            rank_recs = [r for r in interventions if r.stage == "rank" and r.intervened]
            self.assertTrue(rank_recs)
            self.assertEqual(rank_recs[0].before_order, ("r_doc", "r_env", "r_target"))
            self.assertEqual(rank_recs[0].after_order[0], "r_target")

            # 3. 验证经验重排绝不能绕过 C 模块权限检查：.env 依然被拦截
            self.assertTrue(any("禁止访问受保护路径" in out for _, out in executed_order))
            store.close()


if __name__ == "__main__":
    unittest.main()
