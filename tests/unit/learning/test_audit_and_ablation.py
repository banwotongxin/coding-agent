"""D4 消融策略五档开关与干预审计账本单测。"""
from __future__ import annotations

import os
import sqlite3
import unittest
from unittest.mock import patch

from jitcode.learning.audit import (
    POLICY_CONTEXT_ONLY,
    POLICY_FULL,
    POLICY_HINTS_ONLY,
    POLICY_OFF,
    POLICY_RANK_ONLY,
    POLICY_MODES,
    InterventionLog,
    InterventionRecord,
    LearningPolicy,
)


class LearningPolicyTests(unittest.TestCase):
    def test_default_is_full(self):
        policy = LearningPolicy()
        self.assertEqual(policy.mode, POLICY_FULL)
        self.assertTrue(policy.enabled)
        self.assertTrue(policy.hints_enabled)
        self.assertTrue(policy.rank_enabled)
        self.assertTrue(policy.context_enabled)
        self.assertTrue(policy.write_enabled)

    def test_five_modes_flag_matrix(self):
        matrix = {
            POLICY_OFF: (False, False, False, False, False),
            POLICY_HINTS_ONLY: (True, True, False, False, True),
            POLICY_RANK_ONLY: (True, False, True, False, True),
            POLICY_CONTEXT_ONLY: (True, False, False, True, True),
            POLICY_FULL: (True, True, True, True, True),
        }
        self.assertEqual(set(matrix), set(POLICY_MODES))
        for mode, (enabled, hints, rank, context, write) in matrix.items():
            policy = LearningPolicy(mode)
            self.assertEqual(policy.enabled, enabled, mode)
            self.assertEqual(policy.hints_enabled, hints, mode)
            self.assertEqual(policy.rank_enabled, rank, mode)
            self.assertEqual(policy.context_enabled, context, mode)
            self.assertEqual(policy.write_enabled, write, mode)

    def test_from_env(self):
        with patch.dict(os.environ, {"JITCODE_LEARNING_POLICY": "rank_only"}):
            self.assertEqual(LearningPolicy.from_env().mode, POLICY_RANK_ONLY)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("JITCODE_LEARNING_POLICY", None)
            self.assertEqual(LearningPolicy.from_env().mode, POLICY_FULL)
        with patch.dict(os.environ, {"JITCODE_LEARNING_POLICY": "bogus"}):
            # 非法值安全回退 full，不抛异常打挂主流程。
            self.assertEqual(LearningPolicy.from_env().mode, POLICY_FULL)


class InterventionLogTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.log = InterventionLog(self.db)

    def tearDown(self):
        self.db.close()

    def _record(self, sid="s1", stage="rank", intervened=True):
        return InterventionRecord(
            session_id=sid,
            step=2,
            stage=stage,
            intervened=intervened,
            reason="advantage_matched" if intervened else "no_similar_episode",
            matched_episodes=4,
            scores={"read_file:error_target": 0.66},
            before_order=("a", "b"),
            after_order=("b", "a"),
        )

    def test_record_and_query_roundtrip(self):
        self.log.record(self._record())
        records = self.log.list("s1")
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertTrue(record.intervened)
        self.assertEqual(record.stage, "rank")
        self.assertEqual(record.matched_episodes, 4)
        self.assertAlmostEqual(record.scores["read_file:error_target"], 0.66)
        self.assertEqual(record.before_order, ("a", "b"))
        self.assertEqual(record.after_order, ("b", "a"))

    def test_session_filter_and_ordering(self):
        self.log.record(self._record(sid="s1"))
        self.log.record(self._record(sid="s2", stage="hints"))
        self.log.record(self._record(sid="s1", stage="hints", intervened=False))
        self.assertEqual(len(self.log.list("s1")), 2)
        self.assertEqual([r.stage for r in self.log.list("s1")], ["rank", "hints"])
        self.assertEqual(len(self.log.list("s2")), 1)
        # 空 sid 返回全部。
        self.assertEqual(len(self.log.list("")), 3)

    def test_memory_view(self):
        self.log.record(self._record())
        self.assertEqual(len(tuple(self.log.all_memory())), 1)

    def test_to_dict_is_json_ready(self):
        data = self._record().to_dict()
        self.assertEqual(data["before_order"], ["a", "b"])
        self.assertIsInstance(data["scores"], dict)


if __name__ == "__main__":
    unittest.main()
