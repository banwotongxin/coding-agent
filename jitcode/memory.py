"""项目隔离的会话与动作经验。"""
import hashlib
import json
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path


class Store:
    def __init__(self, root: Path, path=None):
        if path is None:
            path = Path.home() / '.jitcode' / 'memory.sqlite3'
        if str(path) != ':memory:':
            path = Path(path).expanduser()
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        project = os.path.normcase(str(root.resolve()))
        self.project = hashlib.sha256(os.fsencode(project)).hexdigest()
        self.db = sqlite3.connect(path)
        self.db.executescript('''
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY, project TEXT, sid TEXT, data TEXT,
                UNIQUE(project, sid)
            );
            CREATE TABLE IF NOT EXISTS experience (
                id INTEGER PRIMARY KEY, project TEXT, task TEXT, state TEXT,
                trace TEXT, action TEXT, reward REAL, episode BLOB
            );
            CREATE INDEX IF NOT EXISTS experience_project ON experience(project, id);
        ''')

    def save(self, session_id: str, data: dict) -> None:
        with self.db:
            self.db.execute('INSERT OR REPLACE INTO sessions(project,sid,data) VALUES(?,?,?)',
                            (self.project, session_id, json.dumps(data, ensure_ascii=False)))

    def load(self, session_id: str) -> dict:
        row = self.db.execute('SELECT data FROM sessions WHERE project=? AND sid=?',
                              (self.project, session_id)).fetchone()
        if row is None:
            raise ValueError(f'会话不存在: {session_id}')
        return json.loads(row[0])

    def recent(self) -> list[str]:
        rows = self.db.execute('SELECT sid FROM sessions WHERE project=? ORDER BY id DESC LIMIT 10',
                               (self.project,))
        return [row[0] for row in rows]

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
        with self.db:
            self.db.executemany('''INSERT INTO experience
                (project,task,state,trace,action,reward,episode) VALUES(?,?,?,?,?,?,?)''', rows)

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
        rows = self.db.execute('''SELECT task,state,trace,action,reward,episode
            FROM experience WHERE project=? ORDER BY id DESC LIMIT 2000''', (self.project,))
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
