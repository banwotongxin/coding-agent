"""A 板块测试工具：按脚本返回消息的假模型。"""
from __future__ import annotations

import copy
import itertools
import json
import tempfile
import unittest
from pathlib import Path

from jitcode.agent import Agent
from jitcode.memory import Store

_ids = itertools.count(1)


def say(text):
    return {'role': 'assistant', 'content': text}


def call(*specs):
    """call(('read_file', {'path': 'a.py'}), ...) 生成一条带工具调用的助手消息。"""
    return {
        'role': 'assistant', 'content': None,
        'tool_calls': [{'id': f'call_{next(_ids)}', 'type': 'function',
                        'function': {'name': name, 'arguments': json.dumps(args)}}
                       for name, args in specs],
    }


class FakeModel:
    def __init__(self, script, tokens=10):
        self.script = list(script)
        self.calls = []
        self.tokens = tokens

    def chat(self, messages, tools, emit, cancel):
        self.calls.append({'messages': copy.deepcopy(messages),
                           'tools': [t['function']['name'] for t in tools]})
        if not self.script:
            raise AssertionError('模型脚本已用完')
        step = self.script.pop(0)
        if callable(step):
            step = step(messages, tools)
        emit('usage', tokens=self.tokens)
        return step


class AgentCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        (self.root / 'a.py').write_text('A = 1\n', encoding='utf-8')
        (self.root / 'b.py').write_text('B = 2\n', encoding='utf-8')
        (self.root / 'c.py').write_text('C = 3\n', encoding='utf-8')
        self.store = Store(self.root, ':memory:')
        self.events = []

    def tearDown(self):
        self.store.db.close()
        self._tmp.cleanup()

    def agent(self, script, approve=None, **kwargs):
        self.model = FakeModel(script)
        return Agent(self.root, approve or (lambda _d: True),
                     lambda event, **params: self.events.append((event, params)),
                     model=self.model, store=self.store, **kwargs)

    def names(self, event):
        return [params for name, params in self.events if name == event]

    def session(self):
        sid = self.names('session.started')[-1]['session_id']
        return self.store.load(sid)
