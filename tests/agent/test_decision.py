import unittest
from types import SimpleNamespace

from jitcode.agent import Budget
from jitcode.agent.decision import REPEAT_NOTE, Guard, finish_nudge
from jitcode.agent.planner import Plan
from jitcode.agent.verifier import Verifier


def act(name, **args):
    return {'name': name, 'args': args, 'id': 'x'}


class GuardTest(unittest.TestCase):
    def test_repeated_identical_calls_warn_then_stop(self):
        guard, read = Guard(), act('read_file', path='a.py')
        guard.before([read], [])
        self.assertEqual(guard.after(read, True), '')
        guard.before([read], [])
        self.assertEqual(guard.after(read, True), REPEAT_NOTE)
        guard.before([read], [])
        guard.after(read, True)
        with self.assertRaisesRegex(RuntimeError, '陷入循环'):
            guard.before([read], [])

    def test_argument_order_does_not_matter(self):
        guard = Guard()
        guard.after(act('read_file', path='a', start=1), True)
        self.assertEqual(guard.after({'name': 'read_file', 'args': {'start': 1, 'path': 'a'}, 'id': 'y'}, True),
                         REPEAT_NOTE)

    def test_successful_mutation_resets_repeat_tracking(self):
        guard, read = Guard(), act('read_file', path='a.py')
        guard.after(read, True)
        guard.after(act('edit_file', path='a.py', old='1', new='2'), True)
        self.assertEqual(guard.after(read, True), '')

    def test_failed_mutation_does_not_reset(self):
        guard, read = Guard(), act('read_file', path='a.py')
        guard.after(read, True)
        guard.after(act('edit_file', path='a.py', old='1', new='2'), False)
        self.assertEqual(guard.after(read, True), REPEAT_NOTE)

    def test_three_consecutive_failures_stop(self):
        history = [{'name': 'run_tests', 'ok': False}] * 3
        with self.assertRaisesRegex(RuntimeError, '连续失败三次'):
            Guard().before([act('run_tests', argv=['x'])], history)
        Guard().before([act('read_file', path='a')], history)  # 其他工具不受影响

    def test_plan_tool_is_ignored(self):
        guard, plan = Guard(), act('update_plan', items=[])
        for _ in range(6):
            guard.before([plan], [])
            self.assertEqual(guard.after(plan, True), '')

    def test_duplicate_calls_in_same_batch_are_stopped(self):
        read = act('read_file', path='a.py')
        with self.assertRaisesRegex(RuntimeError, '陷入循环'):
            Guard().before([read, read, read, read], [])
        Guard().before([read, read, read], [])


class FinishNudgeTest(unittest.TestCase):
    def task(self, tests=None, mutated=False, readonly=False, plan=None, used_steps=0, max_steps=32):
        verifier = Verifier()
        verifier.tests = tests
        return SimpleNamespace(verifier=verifier, mutated=mutated, readonly=readonly,
                               plan=Plan(plan), nudged=set(),
                               history=[{}] * used_steps, budget=Budget(steps=max_steps))

    def test_no_nudge_for_clean_finish(self):
        self.assertIsNone(finish_nudge(self.task()))
        self.assertIsNone(finish_nudge(self.task(tests=True, mutated=True)))

    def test_each_nudge_fires_once_in_priority_order(self):
        task = self.task(tests=False, mutated=True, plan=[{'title': '收尾', 'status': 'pending'}])
        self.assertIn('run_tests 未通过', finish_nudge(task))
        task.verifier.tests = None
        self.assertIn('尚未用 run_tests', finish_nudge(task))
        self.assertIn('收尾', finish_nudge(task))
        self.assertIsNone(finish_nudge(task))

    def test_readonly_skips_verification_nudge(self):
        self.assertIsNone(finish_nudge(self.task(mutated=True, readonly=True)))

    def test_exhausted_steps_skips_tool_nudges_but_keeps_plan_nudge(self):
        self.assertIsNone(finish_nudge(self.task(tests=False, used_steps=2, max_steps=2)))
        self.assertIsNone(finish_nudge(self.task(mutated=True, used_steps=2, max_steps=2)))
        plan_task = self.task(mutated=True, used_steps=2, max_steps=2,
                              plan=[{'title': '收尾', 'status': 'pending'}])
        self.assertIn('收尾', finish_nudge(plan_task))


if __name__ == '__main__':
    unittest.main()
