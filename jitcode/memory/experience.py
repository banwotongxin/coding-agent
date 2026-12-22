"""动作经验检索与学习（迁移自原 memory.py，行为保持不变）。

模块划分中归属 D 板块：后续由 D 在此演进奖励机制、参数特征与经验过期。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from collections import defaultdict

from .db import Database


class Experience:
    def __init__(self, database: Database, project: str):
        self.database = database
        self.project = project

    def _features(self, text: str) -> set[str]:
        key = bytes.fromhex(self.project)
        words = re.findall(r'[\u3400-\u9fff]|[a-z0-9_]+', text.casefold())
        return {hashlib.blake2b(w.encode(), key=key, digest_size=10).hexdigest()
                for w in words[:128]}

    def _context(self, history):
        state = self._features(history[-1]['output'][-2048:]) if history else set()
        trace = [[step['name'], step['ok']] for step in reversed(history[-6:])]
        return state, trace

    def learn(self, task: str, history: list[dict], verified: bool) -> None:
        # 每个动作只关联执行前可见的状态，避免把自身结果当作输入。
        tokens = json.dumps(sorted(self._features(task)))
        episode = os.urandom(12)
        rows = []
        for i, step in enumerate(history):
            state, trace = self._context(history[max(0, i - 6):i])
            reward = 0.7 * (1 if verified else -1) + 0.3 * (1 if step['ok'] else -1)
            rows.append((self.project, tokens, json.dumps(sorted(state)), json.dumps(trace),
                         step['name'], reward, episode))
        with self.database.lock, self.database.conn:
            self.database.conn.executemany(
                '''INSERT INTO experience
                   (project,task,state,trace,action,reward,episode) VALUES(?,?,?,?,?,?,?)''',
                rows,
            )

    @staticmethod
    def _similarity(left, right):
        return len(left & right) / len(left | right) if left or right else 1.0

    @staticmethod
    def _trajectory(left, right):
        # 从近到远比较动作及其成败，越近权重越大。
        size = max(len(left), len(right))
        if not size:
            return 1.0
        matched = sum(0.6 ** i for i, (a, b) in enumerate(zip(left, right)) if a == b)
        return matched / sum(0.6 ** i for i in range(size))

    def _advantages(self, task, history):
        tokens = self._features(task)
        if not tokens:
            return {}
        state, trace = self._context(history)
        with self.database.lock:
            rows = self.database.conn.execute(
                '''SELECT task,state,trace,action,reward,episode
                   FROM experience WHERE project=? ORDER BY id DESC LIMIT 2000''',
                (self.project,),
            ).fetchall()
        best = {}
        for t, s, h, action, reward, episode in rows:
            relevance = self._similarity(tokens, set(json.loads(t)))
            if relevance < 0.4:
                continue
            trajectory = self._trajectory(trace, json.loads(h))
            if trajectory < 0.5:
                continue
            context = self._similarity(state, set(json.loads(s)))
            weight = 0.5 * relevance + 0.25 * context + 0.25 * trajectory
            if weight <= 0.75:
                continue
            # 同一轮的重复动作不能单独构成高置信证据。
            key = episode, action
            if key not in best or weight > best[key][0]:
                best[key] = weight, reward

        support, returns = defaultdict(float), defaultdict(float)
        for (_, action), (weight, reward) in best.items():
            support[action] += weight
            returns[action] += weight * reward
        # 用中性先验平滑局部基线；样本少、回报冲突或优势微弱时不干预。
        baseline = 0.7 * sum(returns.values()) / (sum(support.values()) + 2)
        scores = {}
        for action, mass in support.items():
            mean = returns[action] / mass
            advantage = mean - baseline
            if mass >= 1.5 and abs(mean) >= 0.25 and abs(advantage) >= 0.1:
                scores[action] = advantage
        return scores

    def rank(self, task: str, history: list[dict], candidates: list[dict]) -> list[dict]:
        scores = self._advantages(task, history)
        return sorted(candidates, key=lambda c: -scores.get(c['name'], 0.0))

    def hints(self, task: str, history: list[dict]) -> str:
        scores = self._advantages(task, history)
        if not scores:
            return ''
        ordered = sorted(scores, key=lambda name: -abs(scores[name]))
        tips = [('优先考虑' if scores[name] > 0 else '谨慎使用') + name for name in ordered[:3]]
        return '相似任务与操作轨迹的经验：' + '；'.join(tips) + '。'
