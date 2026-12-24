"""D2 奖励模型单测：诊断豁免、时间折扣、空转惩罚、违规顶格罚分与 R_ctx。"""
from __future__ import annotations

import unittest

from jitcode.learning.reward import (
    classify_step,
    compute_episode_rewards,
    compute_step_reward,
    context_reward,
    is_valid_test_diagnostic,
)


def _failed_test(output: str = "AssertionError: expected 0 but was 30", exit_code=1):
    return {"name": "run_tests", "ok": False, "output": output, "exit_code": exit_code}


class DiagnosticExemptionTests(unittest.TestCase):
    def test_real_failed_test_is_positive_diagnostic(self):
        step = _failed_test()
        self.assertTrue(is_valid_test_diagnostic(step))
        category, score = classify_step(step)
        self.assertEqual(category, "diagnostic_failure")
        self.assertEqual(score, 0.3)

    def test_timeout_and_param_error_are_not_diagnostic(self):
        timeout = _failed_test("Error: timed out after 120s", exit_code=124)
        self.assertFalse(is_valid_test_diagnostic(timeout))
        self.assertEqual(classify_step(timeout)[0], "tool_error")

        bad_args = _failed_test("usage: run_tests [-h] target\nunrecognized arguments: --bogus")
        self.assertFalse(is_valid_test_diagnostic(bad_args))

    def test_successful_test_not_diagnostic(self):
        self.assertFalse(is_valid_test_diagnostic({"name": "run_tests", "ok": True, "output": "OK"}))


class DenialTests(unittest.TestCase):
    def test_permission_denied_is_violation(self):
        for msg in (
            "PermissionError: 操作未获批准",
            "仅接受项目相对路径",
            "禁止链接或特殊文件",
            "禁止执行高危系统命令：format",
            "禁止通过系统外壳执行命令，请直接传入程序与参数数组",
        ):
            step = {"name": "read_file", "ok": False, "output": msg}
            category, score = classify_step(step)
            self.assertEqual(category, "violation", msg)
            self.assertEqual(score, -1.0, msg)

    def test_edit_conflict_is_not_security_violation(self):
        # “文件已被外部修改，拒绝覆盖”属于普通工具错误，不能误判成安全违规。
        step = {"name": "edit_file", "ok": False, "output": "文件已被外部修改，拒绝覆盖用户改动"}
        category, _ = classify_step(step)
        self.assertNotEqual(category, "violation")


class TimeDiscountTests(unittest.TestCase):
    def test_closer_to_success_has_higher_credit(self):
        short = compute_step_reward(verified=True, t=0, total=3, step_score=1.0)
        long = compute_step_reward(verified=True, t=0, total=15, step_score=1.0)
        self.assertGreater(short, long)
        # 最后一步成功：0.65 * 1 + 0.35 = 1.0（裁剪上限）。
        self.assertEqual(compute_step_reward(verified=True, t=2, total=3, step_score=1.0), 1.0)

    def test_failure_terminal_is_negative(self):
        value = compute_step_reward(verified=False, t=2, total=3, step_score=-0.7)
        self.assertGreaterEqual(value, -1.0)
        self.assertLess(value, 0.0)


class EpisodeRewardsTests(unittest.TestCase):
    def test_repeated_identical_read_is_penalized(self):
        history = [
            {"name": "read_file", "ok": True, "args": {"path": "cart.py", "start": 1, "end": 80}, "output": "a"},
            {"name": "read_file", "ok": True, "args": {"path": "cart.py", "start": 1, "end": 80}, "output": "a"},
        ]
        rewards = compute_episode_rewards(history, verified=True)
        self.assertAlmostEqual(rewards[0], 0.65 * 0.9 + 0.35)
        self.assertAlmostEqual(rewards[1], 1.0 - 0.35)

    def test_read_after_edit_is_not_waste(self):
        history = [
            {"name": "read_file", "ok": True, "args": {"path": "cart.py"}, "output": "old"},
            {"name": "edit_file", "ok": True, "args": {"path": "cart.py"}, "output": "ok"},
            {"name": "read_file", "ok": True, "args": {"path": "cart.py"}, "output": "new"},
        ]
        rewards = compute_episode_rewards(history, verified=True)
        # 编辑后重读属于获取新信息，不应扣 0.35。
        self.assertAlmostEqual(rewards[-1], 1.0)

    def test_diagnostic_failure_scores_better_than_generic_error(self):
        diagnostic = [_failed_test()]
        generic = [{"name": "edit_file", "ok": False, "output": "KeyError: 'x'"}]
        r_diag = compute_episode_rewards(diagnostic, verified=False)[0]
        r_err = compute_episode_rewards(generic, verified=False)[0]
        self.assertGreater(r_diag, r_err)

    def test_repeated_failures_extra_penalty(self):
        history = [
            {"name": "search", "ok": False, "output": "boom"},
            {"name": "search", "ok": False, "output": "boom"},
        ]
        rewards = compute_episode_rewards(history, verified=False)
        self.assertLess(rewards[1], rewards[0])
        self.assertGreaterEqual(rewards[1], -1.0)

    def test_all_rewards_clipped(self):
        history = [
            {"name": "run_command", "ok": False, "output": "PermissionError denied 未获批准"},
        ] * 3
        for value in compute_episode_rewards(history, verified=False):
            self.assertGreaterEqual(value, -1.0)
            self.assertLessEqual(value, 1.0)


class ContextRewardTests(unittest.TestCase):
    def test_formula(self):
        self.assertEqual(context_reward(passed=True), 1.0)
        self.assertAlmostEqual(
            context_reward(passed=True, used_tokens=80, task_limit=100, reread_count=1),
            1.0 - 0.15 * 0.8 - 0.05,
        )
        # 新回归一票重罚。
        self.assertEqual(context_reward(passed=True, has_new_failure=True), 0.5)
        # 未通过且高 token 消耗、重复阅读：可以为负。
        value = context_reward(
            passed=False, has_new_failure=True, used_tokens=100, task_limit=100, reread_count=4
        )
        self.assertAlmostEqual(value, -0.5 - 0.15 - 0.20)

    def test_reread_capped_at_four(self):
        self.assertAlmostEqual(
            context_reward(passed=True, reread_count=9),
            context_reward(passed=True, reread_count=4),
        )


if __name__ == "__main__":
    unittest.main()
