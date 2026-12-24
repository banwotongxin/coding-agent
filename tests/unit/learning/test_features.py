"""D1 特征工程纯函数单测：脱敏、非空相似度、轨迹加权、细粒度动作签名。"""
from __future__ import annotations

import hashlib
import unittest

from jitcode.learning.features import (
    ACTION_LABELS,
    action_base,
    action_label,
    extract_action_signature,
    extract_error_files,
    extract_tokens,
    nonempty_jaccard,
    project_key,
    weighted_trace_similarity,
)

KEY_A = project_key(hashlib.sha256(b"project-a").hexdigest())
KEY_B = project_key(hashlib.sha256(b"project-b").hexdigest())


class TokenTests(unittest.TestCase):
    def test_tokens_are_keyed_hashes_and_never_plaintext(self):
        tokens = extract_tokens("checkout_total shipping_fee", KEY_A)
        self.assertTrue(tokens)
        self.assertNotIn("checkout_total", tokens)
        self.assertNotIn("shipping_fee", tokens)
        # 同一项目、同一文本结果稳定。
        self.assertEqual(tokens, extract_tokens("checkout_total shipping_fee", KEY_A))

    def test_project_key_isolation(self):
        self.assertNotEqual(
            extract_tokens("checkout", KEY_A),
            extract_tokens("checkout", KEY_B),
        )

    def test_chinese_single_chars_and_long_garbage_filtered(self):
        tokens = extract_tokens("运费", KEY_A)
        self.assertEqual(len(tokens), 2)
        # 超长 Base64 风格乱码整词丢弃。
        self.assertEqual(extract_tokens("a" * 100, KEY_A), set())
        self.assertEqual(extract_tokens("", KEY_A), set())
        self.assertEqual(extract_tokens(None, KEY_A), set())


class NonEmptyJaccardTests(unittest.TestCase):
    def test_empty_sets_return_none_not_fake_one(self):
        self.assertIsNone(nonempty_jaccard(set(), set()))
        self.assertIsNone(nonempty_jaccard({"a"}, set()))
        self.assertIsNone(nonempty_jaccard(set(), {"b"}))

    def test_basic_jaccard(self):
        self.assertAlmostEqual(nonempty_jaccard({"a", "b"}, {"a", "c"}), 1 / 3)
        self.assertEqual(nonempty_jaccard({"a"}, {"a"}), 1.0)


class WeightedTraceTests(unittest.TestCase):
    def test_empty_trace_is_missing_not_perfect_match(self):
        self.assertIsNone(weighted_trace_similarity([], []))
        self.assertEqual(weighted_trace_similarity([["a", True]], []), 0.0)
        self.assertEqual(weighted_trace_similarity([], [["a", True]]), 0.0)

    def test_identical_and_recent_weighting(self):
        trace = [["read_file:error_target", True], ["run_tests", False]]
        self.assertEqual(weighted_trace_similarity(trace, [list(x) for x in trace]), 1.0)
        # 最近一步相同、更早一步缺失：1 / (1 + 0.6) = 0.625。
        score = weighted_trace_similarity([["x", True]], [["x", True], ["y", False]])
        self.assertAlmostEqual(score, 1 / 1.6)
        # 最近一步不同时得分应明显更低。
        mismatch = weighted_trace_similarity([["z", True], ["x", True]], [["x", True], ["y", False]])
        self.assertLess(mismatch, score)


class ActionSignatureTests(unittest.TestCase):
    def test_read_file_roles(self):
        error_files = {"cart.py", "src/cart.py"}
        self.assertEqual(
            extract_action_signature("read_file", {"path": "cart.py"}, error_files),
            "read_file:error_target",
        )
        self.assertEqual(
            extract_action_signature("read_file", {"path": "tests/test_cart.py"}),
            "read_file:test",
        )
        self.assertEqual(
            extract_action_signature("read_file", {"path": "src/cart.py"}),
            "read_file:source",
        )
        self.assertEqual(
            extract_action_signature("read_file", {"path": "README.md"}),
            "read_file:doc_config",
        )
        self.assertEqual(
            extract_action_signature("read_file", {"path": ".env"}),
            "read_file:restricted",
        )
        self.assertEqual(
            extract_action_signature("read_file", {"path": "../secret.py"}),
            "read_file:restricted",
        )
        self.assertEqual(extract_action_signature("read_file", {}), "read_file")

    def test_search_roles(self):
        self.assertEqual(
            extract_action_signature("search", {"query": "shipping_fee"}),
            "search:symbol",
        )
        self.assertEqual(
            extract_action_signature("search", {"text": "运费 结算"}),
            "search:text",
        )

    def test_list_dir_and_other_tools(self):
        self.assertEqual(extract_action_signature("list_dir", {"path": "."}), "list_dir:root")
        self.assertEqual(extract_action_signature("list_dir", {}), "list_dir:root")
        self.assertEqual(
            extract_action_signature("list_dir", {"path": "src/jitcode"}),
            "list_dir:subdir",
        )
        self.assertEqual(extract_action_signature("run_tests", {}), "run_tests")
        self.assertEqual(extract_action_signature("edit_file", {"path": "a.py"}), "edit_file")

    def test_base_and_label_whitelist(self):
        self.assertEqual(action_base("read_file:test"), "read_file")
        self.assertEqual(action_label("read_file:error_target"), ACTION_LABELS["read_file:error_target"])
        # 未知签名也只能得到受控通用措辞，绝不回显原始文本。
        self.assertEqual(action_label("evil_tool:../../etc/passwd"), "相关操作")

    def test_extract_error_files_from_traceback(self):
        output = (
            "Traceback (most recent call last):\n"
            '  File "D:/proj/cart.py", line 12, in total\n'
            "    assert shipping_fee == 0\n"
            "AssertionError: 30\n"
        )
        files = extract_error_files([{"name": "run_tests", "ok": False, "output": output}])
        self.assertIn("cart.py", files)
        self.assertIn("d:/proj/cart.py", files)
        self.assertEqual(extract_error_files(None), set())
        self.assertEqual(extract_error_files([]), set())


if __name__ == "__main__":
    unittest.main()
