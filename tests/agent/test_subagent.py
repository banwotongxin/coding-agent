import json
import unittest

from jitcode.agent import Budget
from jitcode.agent.subagent import MAX_RESULT

from .helpers import AgentCase, call, say


def last_tool_result(model_call):
    return json.loads([m for m in model_call['messages'] if m['role'] == 'tool'][-1]['content'])


class SubagentTest(AgentCase):
    def test_delegate_runs_readonly_child_and_returns_summary(self):
        script = [
            call(('delegate', {'task': '找出 B 的定义', 'role': 'explore'})),  # 主智能体
            call(('read_file', {'path': 'b.py'})),                              # 子智能体
            say('B 定义在 b.py:1'),                                              # 子智能体
            say('B 在 b.py 第 1 行'),                                            # 主智能体
        ]
        result = self.agent(script).run('B 在哪里定义？')
        self.assertTrue(result.startswith('B 在 b.py 第 1 行'))

        child_call = self.model.calls[1]
        self.assertEqual(set(child_call['tools']), {'list_dir', 'search', 'read_file'})
        self.assertIn('只读探索子智能体', child_call['messages'][0]['content'])
        self.assertEqual(child_call['messages'][1]['content'], '找出 B 的定义')

        delegated = last_tool_result(self.model.calls[3])
        self.assertEqual(delegated, {'ok': True, 'output': 'B 定义在 b.py:1', 'steps': 1})
        self.assertEqual(self.names('subagent.started'), [{'role': 'explore', 'task': '找出 B 的定义'}])
        self.assertEqual(self.names('subagent.tool'), [{'role': 'explore', 'name': 'read_file', 'ok': True}])
        self.assertEqual(self.names('subagent.completed'), [{'role': 'explore', 'ok': True}])

        data = self.session()
        self.assertEqual(data['tokens'], 40)  # 子智能体 token 计入主任务
        self.assertEqual([h['name'] for h in data['history']], ['delegate'])

    def test_child_failure_is_reported_not_raised(self):
        script = [call(('delegate', {'task': '审查改动', 'role': 'review'})), say(''), say('子任务失败，我自己处理')]
        result = self.agent(script).run('审查')
        self.assertTrue(result.startswith('子任务失败'))
        delegated = last_tool_result(self.model.calls[2])
        self.assertFalse(delegated['ok'])
        self.assertIn('子智能体未完成', delegated['output'])
        self.assertEqual(self.names('subagent.completed'), [{'role': 'review', 'ok': False}])

    def test_child_cannot_write_even_if_it_tries(self):
        edit = ('edit_file', {'path': 'a.py', 'old': 'A = 1', 'new': 'A = 9'})
        script = [call(('delegate', {'task': '随便改改'})), call(edit), say('改不了'), say('好')]
        approvals = []
        self.agent(script, approve=lambda d: approvals.append(d) or True).run('委派')
        self.assertEqual((self.root / 'a.py').read_text(), 'A = 1\n')
        self.assertEqual(approvals, [])
        self.assertEqual(self.names('subagent.tool'), [{'role': 'explore', 'name': 'edit_file', 'ok': False}])

    def test_invalid_role_is_rejected(self):
        self.agent([call(('delegate', {'task': 'x', 'role': 'hacker'})), say('好')]).run('委派')
        result = last_tool_result(self.model.calls[1])
        self.assertFalse(result['ok'])
        self.assertIn('role', result['output'])

    def test_depth_limit(self):
        agent = self.agent([say('ok')], max_depth=0)
        agent.run('任务')
        self.assertNotIn('delegate', self.model.calls[0]['tools'])

    def test_child_propagates_parent_cancel(self):
        agent = None

        def cancel_during_child(_messages, _tools):
            agent.cancel.set()
            return say('被取消前返回')

        script = [call(('delegate', {'task': '长时间探索'})), cancel_during_child]
        agent = self.agent(script)
        with self.assertRaises(InterruptedError):
            agent.run('委派')
        self.assertEqual(self.session()['status'], 'interrupted')

    def test_child_budget_is_capped_by_parent_remaining_tokens(self):
        script = [
            call(('delegate', {'task': '探索'})),
            call(('read_file', {'path': 'a.py'})),
            call(('read_file', {'path': 'b.py'})),
            say('不应到达这里'),
        ]
        # 主任务总预算 25 tokens，每次调用消耗 10；
        # 主任务第 1 次消耗 10（剩余 15），子智能体限额被压到 15，
        # 第 2 次子调用后子智能体立即触发预算耗尽返回，主任务总消耗 30 也随之熔断。
        agent = self.agent(script, budget=Budget(steps=10, tokens=25, seconds=60))
        with self.assertRaisesRegex(RuntimeError, '任务预算耗尽'):
            agent.run('委派')
        self.assertEqual(len(self.model.calls), 3)
        self.assertEqual(self.names('subagent.completed'), [{'role': 'explore', 'ok': False}])

    def test_delegate_refuses_when_parent_budget_exhausted(self):
        from jitcode.agent.loop import Task
        from jitcode.agent.subagent import delegate
        from jitcode.runtime import Runtime

        agent = self.agent([])
        exhausted = Task(prompt='p', readonly=True, previous='',
                         runtime=Runtime(self.root, agent.approve, agent.cancel, True),
                         budget=Budget(steps=5, tokens=10, seconds=60), tokens=10)
        result = delegate(agent, {'task': '探索'}, lambda *_a, **_k: None, parent_task=exhausted)
        self.assertFalse(result['ok'])
        self.assertIn('剩余预算不足', result['output'])
        self.assertEqual(self.model.calls, [])

    def test_child_result_is_truncated(self):
        long_text = 'x' * (MAX_RESULT + 500)
        script = [call(('delegate', {'task': '探索'})), say(long_text), say('收到')]
        self.agent(script).run('委派')
        delegated = last_tool_result(self.model.calls[2])
        self.assertTrue(delegated['ok'])
        self.assertIn('[子智能体结论已截断]', delegated['output'])
        self.assertTrue(delegated['output'].startswith('x' * MAX_RESULT))


if __name__ == '__main__':
    unittest.main()
