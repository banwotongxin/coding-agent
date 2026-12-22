import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from jitcode.interfaces.rpc import PROTOCOL_VERSION, serve
from jitcode.interfaces.rpc.protocol import (
    ERR_BUSY,
    ERR_INVALID_PARAMS,
    ERR_INVALID_REQUEST,
    ERR_METHOD_NOT_FOUND,
    ERR_NOT_FOUND,
    ERR_PARSE,
)


def run_rpc(root, requests, *, trace_dir=None, db_path=None, agent_factory=None, extra_opts=None):
    lines = [r if isinstance(r, str) else json.dumps(r) for r in requests]
    inp = io.StringIO('\n'.join(lines) + '\n')
    out = io.StringIO()
    opts = SimpleNamespace(
        root=root,
        steps=10,
        readonly=False,
        no_memory=False,
        db_path=str(db_path) if db_path else None,
        trace_dir=str(trace_dir) if trace_dir else None,
        config=None,
    )
    if extra_opts:
        for k, v in extra_opts.items():
            setattr(opts, k, v)
    kwargs = {'stdin': inp, 'stdout': out}
    if agent_factory is not None:
        kwargs['agent_factory'] = agent_factory
    serve(opts, **kwargs)
    return [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]


class RpcServerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / 'repo'
        self.root.mkdir()
        self.db_path = Path(self._tmp.name) / 'memory.sqlite3'
        self.trace_dir = Path(self._tmp.name) / 'traces'

    def tearDown(self):
        self._tmp.cleanup()

    def test_protocol_hello_and_errors(self):
        msgs = run_rpc(self.root, [
            'not json',
            '[]',
            {'jsonrpc': '1.0', 'id': 1, 'method': 'protocol.hello'},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'protocol.hello', 'params': {'protocol_version': '1.2'}},
            {'jsonrpc': '2.0', 'id': 3, 'method': 'protocol.hello', 'params': {'protocol_version': '2.0'}},
            {'jsonrpc': '2.0', 'id': 4, 'method': 'no.such'},
            {'jsonrpc': '2.0', 'id': 5, 'method': 'session.get', 'params': {}},
        ], db_path=self.db_path)
        by_id = {m['id']: m for m in msgs if 'id' in m and m['id'] is not None}
        self.assertEqual(msgs[0]['error']['code'], ERR_PARSE)
        self.assertEqual(msgs[1]['error']['code'], ERR_INVALID_REQUEST)
        self.assertEqual(by_id[1]['error']['code'], ERR_INVALID_REQUEST)
        self.assertEqual(by_id[2]['result']['protocol_version'], PROTOCOL_VERSION)
        self.assertTrue(by_id[2]['result']['compatible'])
        self.assertFalse(by_id[3]['result']['compatible'])
        self.assertEqual(by_id[4]['error']['code'], ERR_METHOD_NOT_FOUND)
        self.assertEqual(by_id[5]['error']['code'], ERR_INVALID_PARAMS)

    def test_session_management_lifecycle(self):
        class FakeAgent:
            def __init__(self, _root, _approve, emit, *, store, **_kwargs):
                self.emit = emit
                self.store = store
                self.cancel = threading.Event()

            def run(self, prompt, sid=None, _readonly=False):
                sid = sid or 'sess-1'
                self.emit('session.started', session_id=sid)
                self.emit('usage', tokens=42)
                self.store.save(sid, {'dialog': [prompt], 'status': 'finished', 'tokens': 42, 'changes': {}})
                return 'ok'

        msgs = run_rpc(self.root, [
            {'jsonrpc': '2.0', 'id': 1, 'method': 'task.start', 'params': {'prompt': '写个函数'}},
            {'jsonrpc': '2.0', 'id': 2, 'method': 'session.get', 'params': {'session_id': 'missing'}},
        ], db_path=self.db_path, trace_dir=self.trace_dir, agent_factory=FakeAgent)
        self.assertTrue(any(m.get('id') == 1 and m.get('result') is True for m in msgs))
        self.assertTrue(any(m.get('method') == 'task.completed' and m['params']['text'] == 'ok' for m in msgs))
        self.assertTrue(any(m.get('id') == 2 and m['error']['code'] == ERR_NOT_FOUND for m in msgs))

        trace_files = list(self.trace_dir.glob('*.jsonl'))
        self.assertEqual(len(trace_files), 1)
        events = [json.loads(line)['event'] for line in trace_files[0].read_text(encoding='utf-8').splitlines()]
        self.assertIn('session.started', events)
        self.assertIn('task.completed', events)

        follow = run_rpc(self.root, [
            {'jsonrpc': '2.0', 'id': 10, 'method': 'session.list'},
            {'jsonrpc': '2.0', 'id': 11, 'method': 'session.get', 'params': {'session_id': 'sess-1'}},
            {'jsonrpc': '2.0', 'id': 12, 'method': 'session.delete', 'params': {'session_id': 'sess-1'}},
            {'jsonrpc': '2.0', 'id': 13, 'method': 'session.list'},
            {'jsonrpc': '2.0', 'id': 14, 'method': 'session.delete', 'params': {'session_id': 'sess-1'}},
        ], db_path=self.db_path)
        by_id = {m['id']: m for m in follow if 'id' in m}
        self.assertEqual(by_id[10]['result'][0]['session_id'], 'sess-1')
        self.assertEqual(by_id[10]['result'][0]['title'], '写个函数')
        self.assertEqual(by_id[11]['result']['tokens'], 42)
        self.assertTrue(by_id[12]['result'])
        self.assertEqual(by_id[13]['result'], [])
        self.assertEqual(by_id[14]['error']['code'], ERR_NOT_FOUND)

    def test_cannot_delete_running_session_and_approval_works(self):
        started = threading.Event()
        release = threading.Event()

        class BlockingAgent:
            def __init__(self, _root, approve, emit, **_kwargs):
                self.approve = approve
                self.emit = emit
                self.cancel = threading.Event()

            def run(self, _prompt, _sid=None, _readonly=False):
                self.emit('session.started', session_id='active-1')
                started.set()
                allowed = self.approve('批准?')
                release.wait(2)
                return f'allowed={allowed}'

        out = io.StringIO()
        read_fd = []

        def feed():
            yield json.dumps({'jsonrpc': '2.0', 'id': 1, 'method': 'task.start', 'params': {'prompt': 'run'}}) + '\n'
            assert started.wait(2)
            yield json.dumps({'jsonrpc': '2.0', 'id': 2, 'method': 'task.status'}) + '\n'
            yield json.dumps({'jsonrpc': '2.0', 'id': 3, 'method': 'session.delete', 'params': {'session_id': 'active-1'}}) + '\n'
            # 等 approval.required 写出后回传批准
            deadline = threading.Event()
            while True:
                lines = [json.loads(l) for l in out.getvalue().splitlines() if l.strip()]
                req = next((m for m in lines if m.get('method') == 'approval.required'), None)
                if req:
                    aid = req['params']['id']
                    read_fd.append(aid)
                    break
                deadline.wait(0.01)
            yield json.dumps({'jsonrpc': '2.0', 'id': 4, 'method': 'task.approve', 'params': {'id': read_fd[0], 'allow': True}}) + '\n'
            release.set()

        opts = SimpleNamespace(
            root=self.root, steps=5, readonly=False, no_memory=True,
            db_path=str(self.db_path), trace_dir=None, config=None,
        )
        serve(opts, stdin=feed(), stdout=out, agent_factory=BlockingAgent)
        msgs = [json.loads(l) for l in out.getvalue().splitlines() if l.strip()]
        by_id = {m['id']: m for m in msgs if 'id' in m}
        self.assertTrue(by_id[2]['result']['busy'])
        self.assertEqual(by_id[2]['result']['session_id'], 'active-1')
        self.assertEqual(by_id[3]['error']['code'], ERR_BUSY)
        self.assertTrue(any(m.get('method') == 'task.completed' and m['params']['text'] == 'allowed=True' for m in msgs))


if __name__ == '__main__':
    unittest.main()
