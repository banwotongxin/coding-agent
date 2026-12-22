from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

from jitcode.codebase import RetrievedSnippet
from jitcode.context import (
    ContextBudget,
    ContextBuildRequest,
    ContextBuilder,
    ContextOverflowError,
    ContextPairingError,
    DualBudgetExceededError,
    EvidenceTracker,
    StaleWorkspaceError,
    TaskBudgetExceededError,
    TaskBudgetSnapshot,
    prepare_tool_result,
)
from jitcode.domain import LineSpan
from jitcode.runtime import Runtime


def _make_round(call_id: str, tool_name: str, args: dict, tool_content: str) -> list[dict]:
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": tool_name, "arguments": json.dumps(args, ensure_ascii=False)},
                }
            ],
        },
        {"role": "tool", "tool_call_id": call_id, "content": tool_content},
    ]


class ContextAssemblyTests(unittest.TestCase):
    def test_middle_assertion_and_post_64k_stream_highlights_preserved(self) -> None:
        # 20,000+ 字符日志，唯一失败断言位于正中间第 10,000+ 字符处
        prefix = "\n".join(f"test_case_{i} PASSED" for i in range(450))
        middle = 'File "src/cart.py", line 48, in total\nAssertionError: test_total: expected 12, got 10'
        suffix = "\n".join(f"test_post_{i} PASSED" for i in range(450))
        raw_output = f"{prefix}\n{middle}\n{suffix}"
        self.assertGreater(len(raw_output), 18_000)

        prepared = prepare_tool_result(
            "run_tests",
            {"ok": False, "exit_code": 1, "output": raw_output},
            "call_mid",
        )
        # 500 字符短预览可以不含中段断言，但模型 tool 消息与提取证据必须完整保留该断言且为合法 JSON
        self.assertNotIn("expected 12, got 10", prepared["preview"])
        parsed_tool = json.loads(prepared["message"]["content"])
        self.assertIn("expected 12, got 10", parsed_tool["output"])
        self.assertTrue(parsed_tool["truncated"])
        self.assertTrue(any(e.required and "expected 12, got 10" in e.text for e in prepared["evidence"]))

    def test_tool_call_pairing_reorders_inverse_and_rejects_missing_or_duplicate(self) -> None:
        assistant = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"a.py"}'}},
                {"id": "b", "type": "function", "function": {"name": "search", "arguments": '{"query":"x"}'}},
            ],
        }
        resp_a = {"role": "tool", "tool_call_id": "a", "content": '{"ok":true,"output":"A"}'}
        resp_b = {"role": "tool", "tool_call_id": "b", "content": '{"ok":true,"output":"B"}'}

        builder = ContextBuilder(ContextBudget(window=16_000, max_output=1_000, margin=500))
        # 逆序响应按声明顺序 a -> b 自动对齐
        res = builder.build_request(
            ContextBuildRequest(
                rules="RULES",
                mode_instruction="只读",
                user_prompt="检查代码",
                rounds=[[assistant, resp_b, resp_a]],
            )
        )
        tool_msgs = [m for m in res.messages if m["role"] == "tool"]
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["a", "b"])

        # 缺失响应 b -> ContextPairingError
        with self.assertRaises(ContextPairingError):
            builder.build_request(
                ContextBuildRequest(
                    rules="RULES",
                    mode_instruction="只读",
                    user_prompt="检查代码",
                    rounds=[[assistant, resp_a]],
                )
            )

        # 重复响应 a -> ContextPairingError
        with self.assertRaises(ContextPairingError):
            builder.build_request(
                ContextBuildRequest(
                    rules="RULES",
                    mode_instruction="只读",
                    user_prompt="检查代码",
                    rounds=[[assistant, resp_a, resp_a, resp_b]],
                )
            )

    def test_dual_ledger_budget_errors_distinguished_accurately(self) -> None:
        # 1. 仅单次模型窗口不足，任务总额度充裕 -> ContextOverflowError
        b_win = ContextBuilder(ContextBudget(window=1_200, max_output=900, margin=250, task_limit=250_000))
        with self.assertRaises(ContextOverflowError) as ctx1:
            b_win.build_request(
                ContextBuildRequest(
                    rules="系统规则 " * 40,
                    mode_instruction="编程模式",
                    user_prompt="修复订单计算 " * 30,
                    task_budget=TaskBudgetSnapshot(total_limit_tokens=250_000, used_tokens=0),
                )
            )
        self.assertTrue(ctx1.exception.window_exceeded)
        self.assertFalse(ctx1.exception.task_budget_exceeded)
        self.assertNotIsInstance(ctx1.exception, TaskBudgetExceededError)

        # 2. 单次窗口充裕，但任务剩余总额度不足 -> TaskBudgetExceededError
        b_task = ContextBuilder(ContextBudget(window=32_768, max_output=4_096, margin=1_024, task_limit=250_000))
        with self.assertRaises(TaskBudgetExceededError) as ctx2:
            b_task.build_request(
                ContextBuildRequest(
                    rules="系统规则 " * 20,
                    mode_instruction="编程模式",
                    user_prompt="修复订单计算 " * 20,
                    task_budget=TaskBudgetSnapshot(total_limit_tokens=250_000, used_tokens=245_900),
                )
            )
        self.assertFalse(ctx2.exception.window_exceeded)
        self.assertTrue(ctx2.exception.task_budget_exceeded)
        self.assertNotIsInstance(ctx2.exception, ContextOverflowError)

        # 3. 两者同时不足 -> DualBudgetExceededError（同时携带两项原因）
        with self.assertRaises(DualBudgetExceededError) as ctx3:
            b_win.build_request(
                ContextBuildRequest(
                    rules="系统规则 " * 40,
                    mode_instruction="编程模式",
                    user_prompt="修复订单计算 " * 30,
                    task_budget=TaskBudgetSnapshot(total_limit_tokens=1_000, used_tokens=500),
                )
            )
        self.assertEqual(ctx3.exception.reasons, ("window_exceeded", "task_budget_exceeded"))

    def test_system_data_isolation_exact_selected_ids_and_required_promotion(self) -> None:
        # 预算仅够容纳最新轮次 + 必要区，验证：
        # 1) hints 和 previous 绝不进入 system 消息；
        # 2) 旧失败轮次被省略时，其 required 断言自动提升至 <reference_context> 保护；
        # 3) 用户 prompt 提到 "jitcode/dropped.py" 时，因预算落选的检索块 ID 绝不被误判进 selected_ids！
        failed_prep = prepare_tool_result(
            "run_tests",
            {"ok": False, "exit_code": 1, "output": "AssertionError: expected 12, got 10\n" + ("x" * 9000)},
            "call_fail_old",
        )
        old_fail_round = _make_round(
            "call_fail_old", "run_tests", {"argv": ["pytest"]}, failed_prep["message"]["content"]
        )
        recent_round = _make_round(
            "call_recent", "read_file", {"path": "cart.py"}, '{"ok":true,"output":"def total(): return 10"}'
        )

        dropped_snip = RetrievedSnippet(
            chunk_id="chk_dropped_999",
            rel_path="jitcode/dropped.py",
            span=LineSpan(1, 10),
            symbol="huge_unrelated",
            kind="function",
            text="def huge():\n" + ("    payload = '" + ("z" * 160) + "'\n") * 9,
            file_sha256="",
            rrf_score=0.01,
            sources=("keyword",),
        )

        # 有效输入上限 = 1050 - 500 - 200 = 350 tokens：仅够容纳必要失败证据 + 最近小轮次，
        # 超长旧失败轮次与 chk_dropped_999 均因超预算被淘汰
        builder = ContextBuilder(ContextBudget(window=1_050, max_output=500, margin=200))
        built = builder.build_request(
            ContextBuildRequest(
                rules="CONST_RULES",
                mode_instruction="READONLY_MODE",
                user_prompt="请检查 jitcode/dropped.py 是否影响购物车，别改测试",
                rounds=[old_fail_round, recent_round],
                evidence=failed_prep["evidence"],
                retrieved_chunks=[dropped_snip],
                previous_summary="旧对话内容",
                memory_hints="优先考虑 read_file",
            )
        )

        # system 仅包含规则与模式，绝不含历史经验
        self.assertEqual(built.messages[0]["content"], "CONST_RULES\nREADONLY_MODE")
        self.assertNotIn("优先考虑", built.messages[0]["content"])
        # 用户原始约束与必要失败断言 100% 可见
        self.assertIn("别改测试", built.messages[1]["content"])
        full_payload = json.dumps(built.messages, ensure_ascii=False)
        self.assertIn("expected 12, got 10", full_payload)
        # 被淘汰的 chk_dropped_999 绝不能因为 prompt 里出现了路径名而误入 selected_ids
        self.assertNotIn("chk_dropped_999", built.selected_ids)

    def test_version_invalidation_and_stale_workspace_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ws = Path(tmp)
            target = ws / "cart.py"
            target.write_text("def total():\n    return 10\n", encoding="utf-8")
            rt = Runtime(ws, lambda _: True, threading.Event(), readonly=False)
            tracker = EvidenceTracker(rt)

            r_read = rt.execute("read_file", {"path": "cart.py"})
            prep_read = prepare_tool_result(
                "read_file", r_read, "c_read", tool_args={"path": "cart.py"}, workspace_reader=rt
            )
            tracker.record_tool_execution("read_file", {"path": "cart.py"}, r_read, prep_read["evidence"])
            self.assertEqual(len(tracker.items), 1)

            # 编辑文件后，旧版本 code_read 证据必须自动标记为 stale 并从有效池移除
            r_edit = rt.execute(
                "edit_file",
                {"path": "cart.py", "old": "return 10", "new": "return 12"},
            )
            prep_edit = prepare_tool_result(
                "edit_file", r_edit, "c_edit", tool_args={"path": "cart.py"}, workspace_reader=rt
            )
            tracker.record_tool_execution("edit_file", {"path": "cart.py"}, r_edit, prep_edit["evidence"])
            self.assertEqual([e for e in tracker.items if e.kind == "code_read"], [])

            # 若某个携带旧 sha256 的片段在装配出口已过期，触发 StaleWorkspaceError（或在候选过滤阶段剔除）
            old_sha = "0" * 64
            stale_snip = RetrievedSnippet(
                chunk_id="chk_stale",
                rel_path="cart.py",
                span=LineSpan(1, 2),
                symbol="total",
                kind="function",
                text="def total():\n    return 10",
                file_sha256=old_sha,
                rrf_score=0.05,
                sources=("symbol",),
            )
            builder = ContextBuilder(ContextBudget(window=8_000, max_output=1_000, margin=500))
            built = builder.build_request(
                ContextBuildRequest(
                    rules="RULES",
                    mode_instruction="编辑模式",
                    user_prompt="检查 total",
                    retrieved_chunks=[stale_snip],
                    workspace_reader=rt,
                )
            )
            self.assertNotIn("chk_stale", built.selected_ids)
            self.assertNotIn("return 10", built.messages[1]["content"])

            # 模拟出口校验前一瞬外部并发改写文件 -> StaleWorkspaceError
            snap_now = rt.read_authorized_file("cart.py")
            assert snap_now is not None
            fresh_snip = RetrievedSnippet(
                chunk_id="chk_race",
                rel_path="cart.py",
                span=LineSpan(1, 2),
                symbol="total",
                kind="function",
                text=snap_now.content,
                file_sha256=snap_now.sha256,
                rrf_score=0.05,
                sources=("symbol",),
            )

            class _MutatingReader:
                def __init__(self, inner: Runtime):
                    self._inner = inner
                    self.reads = 0

                @property
                def workspace_id(self) -> str:
                    return self._inner.workspace_id

                def list_authorized_files(self):
                    return self._inner.list_authorized_files()

                def stat_authorized_file(self, rel_path: str):
                    return self._inner.stat_authorized_file(rel_path)

                def read_authorized_file(self, rel_path: str):
                    self.reads += 1
                    if self.reads >= 2:
                        target.write_text("def total():\n    return 999\n", encoding="utf-8")
                    return self._inner.read_authorized_file(rel_path)

            with self.assertRaises(StaleWorkspaceError):
                builder.build_request(
                    ContextBuildRequest(
                        rules="RULES",
                        mode_instruction="编辑模式",
                        user_prompt="检查 total",
                        retrieved_chunks=[fresh_snip],
                        workspace_reader=_MutatingReader(rt),
                    )
                )

    def test_cross_process_determinism_across_all_strategies(self) -> None:
        script = (
            "import json\n"
            "from jitcode.codebase import RetrievedSnippet\n"
            "from jitcode.context import ContextBudget, ContextBuildRequest, ContextBuilder\n"
            "from jitcode.domain import LineSpan\n"
            "snips = [\n"
            "    RetrievedSnippet(f'chk_{i}', f'pkg/mod_{i%3}.py', LineSpan(1, 12), f'fn_{i}', 'function',\n"
            "                     'def fn():\\n' + '    x = 1\\n'*11, '', 0.04 - i*0.002, ('keyword',))\n"
            "    for i in range(6)\n"
            "]\n"
            "builder = ContextBuilder(ContextBudget(window=4000, max_output=500, margin=200))\n"
            "out = {}\n"
            "for strat in ('fixed', 'error_first', 'coverage_first'):\n"
            "    r = builder.build_request(ContextBuildRequest(\n"
            "        rules='R', mode_instruction='M', user_prompt='修复跨文件调用', retrieved_chunks=snips, strategy=strat\n"
            "    ))\n"
            "    out[strat] = {'messages': r.messages, 'ids': r.selected_ids}\n"
            "print(json.dumps(out, ensure_ascii=False, sort_keys=True))\n"
        )
        repo_root = str(Path(__file__).resolve().parents[3])
        outputs: list[str] = []
        for seed in ("1", "424242"):
            env = dict(os.environ, PYTHONHASHSEED=seed, PYTHONPATH=repo_root)
            proc = subprocess.run(
                [sys.executable, "-c", script],
                cwd=repo_root,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout.strip())
        self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
