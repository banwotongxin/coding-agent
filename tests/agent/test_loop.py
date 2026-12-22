import json
import sys
import threading
import unittest

from jitcode.agent import Agent
from jitcode.agent.decision import REPEAT_NOTE
from jitcode.agent.loop import RESULT_LIMIT
from jitcode.runtime import Runtime

from .helpers import AgentCase, call, say

PLAN = {'items': [{'title': '读代码', 'status': 'done'}, {'title': '改代码', 'status': 'in_progress'}]}
PLAN_DONE = {'items': [{'title': '读代码', 'status': 'done'}, {'title': '改代码', 'status': 'done'}]}


def tool_messages(messages):
    return [m for m in messages if m['role'] == 'tool']


class LoopTest(AgentCase):
    def test_plain_answer(self):
        result = self.agent([say('你好')]).run('打个招呼')
        self.assertEqual(result, '你好\n[未运行有效验证]')
        data = self.session()
        self.assertEqual(data['status'], 'finished')
        self.assertEqual(data['tokens'], 10)
        self.assertIn('update_plan', self.model.calls[0]['tools'])
        self.assertIn('delegate', self.model.calls[0]['tools'])

    def test_readonly_tool_set(self):
        self.agent([say('ok')]).run('看看', readonly=True)
        tools = self.model.calls[0]['tools']
        self.assertEqual(set(tools), {'list_dir', 'search', 'read_file', 'update_plan', 'delegate'})

    def test_plan_tool_updates_state_without_spending_budget(self):
        agent = self.agent([call(('update_plan', PLAN)), call(('update_plan', PLAN_DONE)), say('完成')], steps=1)
        agent.run('多步任务')
        self.assertEqual(len(self.names('plan.updated')), 2)
        system = self.model.calls[1]['messages'][0]['content']
        self.assertIn('当前计划：\n1. [x] 读代码\n2. [>] 改代码', system)
        data = self.session()
        self.assertEqual(data['history'], [])
        self.assertEqual(data['plan'], PLAN_DONE['items'])

    def test_invalid_plan_is_reported_to_model(self):
        bad = {'items': [{'title': 'a', 'status': 'bogus'}]}
        self.agent([call(('update_plan', bad)), say('好')]).run('任务')
        result = json.loads(tool_messages(self.model.calls[1]['messages'])[0]['content'])
        self.assertFalse(result['ok'])

    def test_open_plan_nudges_once_before_finishing(self):
        self.agent([call(('update_plan', PLAN)), say('先这样'), say('确实结束')]).run('任务')
        notices = self.names('agent.notice')
        self.assertEqual(len(notices), 1)
        self.assertIn('改代码', notices[0]['text'])
        last = self.model.calls[2]['messages']
        self.assertEqual(last[-1]['role'], 'user')
        self.assertEqual(last[-2], say('先这样'))

    def test_parallel_reads_run_concurrently_and_keep_order(self):
        barrier = threading.Barrier(3, timeout=5)
        original = Runtime.execute

        def execute(rt, name, args):
            barrier.wait()  # 串行执行时会超时
            return original(rt, name, args)

        Runtime.execute = execute
        try:
            self.agent([call(('read_file', {'path': 'a.py'}), ('read_file', {'path': 'b.py'}),
                             ('read_file', {'path': 'c.py'})), say('读完了')], learning=False).run('读三个文件')
        finally:
            Runtime.execute = original
        results = [json.loads(m['content']) for m in tool_messages(self.model.calls[1]['messages'])]
        self.assertEqual([r['output'] for r in results], ['A = 1\n', 'B = 2\n', 'C = 3\n'])
        assistant = self.model.calls[1]['messages'][-4]
        self.assertEqual([m['tool_call_id'] for m in tool_messages(self.model.calls[1]['messages'])],
                         [c['id'] for c in assistant['tool_calls']])

    def test_batches_preserve_read_write_order(self):
        actions = [{'name': n, 'args': {}, 'id': n + str(i)} for i, n in
                   enumerate(['read_file', 'search', 'edit_file', 'read_file', 'delegate', 'list_dir'])]
        batches = Agent._batches(actions)
        self.assertEqual([[a['name'] for a in b] for b in batches],
                         [['read_file', 'search'], ['edit_file'], ['read_file'], ['delegate'], ['list_dir']])

    def test_edit_without_tests_nudges_then_verified(self):
        edit = ('edit_file', {'path': 'a.py', 'old': 'A = 1', 'new': 'A = 10'})
        tests = ('run_tests', {'argv': [sys.executable, '-c', 'pass']})
        result = self.agent([call(edit), say('改好了'), call(tests), say('改好并验证')]).run('改 A')
        self.assertEqual((self.root / 'a.py').read_text(), 'A = 10\n')
        self.assertIn('尚未用 run_tests', self.names('agent.notice')[0]['text'])
        self.assertTrue(result.endswith('[测试进程退出码为 0，请核对覆盖范围]'))
        self.assertTrue(self.session()['verified'])

    def test_failed_tests_nudge_then_finish_unverified(self):
        tests = ('run_tests', {'argv': [sys.executable, '-c', 'raise SystemExit(1)']})
        result = self.agent([call(tests), say('失败了'), say('无法修复，原因是……')]).run('跑测试')
        self.assertIn('run_tests 未通过', self.names('agent.notice')[0]['text'])
        self.assertTrue(result.endswith('[最近一次测试未通过]'))
        data = self.session()
        self.assertEqual(data['status'], 'finished')
        self.assertFalse(data['verified'])

    def test_repeated_call_gets_note_then_stops(self):
        read = ('read_file', {'path': 'a.py'})
        agent = self.agent([call(read), call(read), call(read), call(read)])
        with self.assertRaisesRegex(RuntimeError, '陷入循环'):
            agent.run('反复读')
        second = tool_messages(self.model.calls[2]['messages'])[-1]['content']
        self.assertTrue(second.endswith(REPEAT_NOTE))
        self.assertEqual(self.session()['status'], 'interrupted')

    def test_step_budget(self):
        script = [call(('read_file', {'path': p})) for p in ('a.py', 'b.py', 'c.py')]
        with self.assertRaisesRegex(RuntimeError, '上限|预算'):
            self.agent(script, steps=2).run('读')

    def test_cancel(self):
        agent = self.agent([say('不会到这里')])
        agent.cancel.set()
        with self.assertRaises(InterruptedError):
            agent.run('任务')
        self.assertEqual(self.model.calls, [])

    def test_denied_edit_is_failed_result(self):
        edit = ('edit_file', {'path': 'a.py', 'old': 'A = 1', 'new': 'A = 2'})
        self.agent([call(edit), say('被拒绝了')], approve=lambda _d: False).run('改')
        self.assertEqual((self.root / 'a.py').read_text(), 'A = 1\n')
        self.assertFalse(self.session()['history'][0]['ok'])
        self.assertEqual(self.names('agent.notice'), [])  # 未成功修改，不要求验证

    def test_open_plan_survives_interruption_and_resumes(self):
        agent = self.agent([call(('update_plan', PLAN)), call(('read_file', {'path': 'missing.py'}))])
        with self.assertRaises(AssertionError):  # 脚本用完模拟中断
            agent.run('多步任务')
        sid = self.names('session.started')[-1]['session_id']
        self.assertEqual(self.store.load(sid)['status'], 'interrupted')
        agent = self.agent([call(('update_plan', PLAN_DONE)), say('继续完成')])
        agent.run('继续', sid)
        first = self.model.calls[0]['messages']
        self.assertIn('[>] 改代码', first[0]['content'])
        self.assertIn('上次计划尚未完成', first[1]['content'])

    def test_finished_plan_is_not_carried_over(self):
        self.agent([call(('update_plan', PLAN_DONE)), say('完成')]).run('任务一')
        sid = self.names('session.started')[-1]['session_id']
        self.agent([say('新任务')]).run('任务二', sid)
        self.assertNotIn('当前计划', self.model.calls[0]['messages'][0]['content'])

    def test_change_diff_and_undo(self):
        edit = ('edit_file', {'path': 'a.py', 'old': 'A = 1', 'new': 'A = 42'})
        self.agent([call(edit), say('改完了'), say('无测试')]).run('改 A')
        sid = self.names('session.started')[-1]['session_id']
        agent = self.agent([])
        diff = agent.change(sid, revert=False)
        self.assertIn('-A = 1', diff)
        self.assertIn('+A = 42', diff)
        msg = agent.change(sid, revert=True)
        self.assertIn('已撤销 1 个文件', msg)
        self.assertEqual((self.root / 'a.py').read_text(), 'A = 1\n')
        self.assertEqual(agent.change(sid, revert=False), '')
        self.assertIn('用户请求撤销', self.store.load(sid)['dialog'][-1])

    def test_large_tool_output_is_truncated(self):
        (self.root / 'big.txt').write_text('z' * (RESULT_LIMIT + 3000), encoding='utf-8')
        self.agent([call(('read_file', {'path': 'big.txt'})), say('读完了')]).run('读大文件')
        content = tool_messages(self.model.calls[1]['messages'])[0]['content']
        self.assertIn('[已截断，请分段读取]', content)
        self.assertLess(len(content), RESULT_LIMIT + 100)

    def test_edit_at_step_limit_does_not_nudge_for_more_tools(self):
        edit = ('edit_file', {'path': 'a.py', 'old': 'A = 1', 'new': 'A = 2'})
        result = self.agent([call(edit), say('改好了，步数已用尽')], steps=1).run('改 A')
        self.assertEqual(self.names('agent.notice'), [])
        self.assertTrue(result.endswith('[未运行有效验证]'))
        self.assertEqual(self.session()['status'], 'finished')


if __name__ == '__main__':
    unittest.main()
