"""动作级经验学习与会话聚合门面（兼容原 jitcode.memory.Store 接口）。"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

from ..storage.session_store import SessionStore, compute_project_hash


class ActionExperienceStore:
    """项目隔离的工具动作级经验检索、提示生成与只读动作重排。"""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS experience (
        id INTEGER PRIMARY KEY,
        project TEXT,
        task TEXT,
        state TEXT,
        trace TEXT,
        action TEXT,
        reward REAL,
        episode BLOB
    );
    CREATE INDEX IF NOT EXISTS experience_project ON experience(project, id);
    """

    def __init__(self, project_hash: str, db: sqlite3.Connection):
        self.project = project_hash
        self.db = db
        self.db.executescript(self.SCHEMA)
        self.db.commit()

    def _features(self, text: str) -> set[str]:
        key = bytes.fromhex(self.project)
        words = re.findall(r"[\u3400-\u9fff]|[a-z0-9_]+", text.casefold())
        return {
            hashlib.blake2b(w.encode(), key=key, digest_size=10).hexdigest()
            for w in words[:128]
        }

    def _context(self, history: list[dict[str, Any]]) -> tuple[set[str], list[list[Any]]]:
        state = self._features(history[-1]["output"][-2048:]) if history else set()
        trace = [[step["name"], step["ok"]] for step in reversed(history[-6:])]
        return state, trace

    def learn(self, task: str, history: list[dict[str, Any]], verified: bool) -> None:
        tokens = json.dumps(sorted(self._features(task)))
        episode = os.urandom(12)
        rows = []
        for i, step in enumerate(history):
            state, trace = self._context(history[max(0, i - 6) : i])
            reward = 0.7 * (1 if verified else -1) + 0.3 * (1 if step["ok"] else -1)
            rows.append((
                self.project,
                tokens,
                json.dumps(sorted(state)),
                json.dumps(trace),
                step["name"],
                reward,
                episode,
            ))
        with self.db:
            self.db.executemany(
                """INSERT INTO experience
                   (project, task, state, trace, action, reward, episode)
                   VALUES(?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )

    @staticmethod
    def _similarity(left: set[str], right: set[str]) -> float:
        return len(left & right) / len(left | right) if left or right else 1.0

    @staticmethod
    def _trajectory(left: list[Any], right: list[Any]) -> float:
        size = max(len(left), len(right))
        if not size:
            return 1.0
        matched = sum(0.6 ** i for i, (a, b) in enumerate(zip(left, right)) if a == b)
        return matched / sum(0.6 ** i for i in range(size))

    def _advantages(self, task: str, history: list[dict[str, Any]]) -> dict[str, float]:
        tokens = self._features(task)
        if not tokens:
            return {}
        state, trace = self._context(history)
        rows = self.db.execute(
            """SELECT task, state, trace, action, reward, episode
               FROM experience WHERE project = ? ORDER BY id DESC LIMIT 2000""",
            (self.project,),
        )
        best: dict[tuple[bytes, str], tuple[float, float]] = {}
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
            key = (episode, action)
            if key not in best or weight > best[key][0]:
                best[key] = (weight, reward)

        support: dict[str, float] = defaultdict(float)
        returns: dict[str, float] = defaultdict(float)
        for (_, action), (weight, reward) in best.items():
            support[action] += weight
            returns[action] += weight * reward
        baseline = 0.7 * sum(returns.values()) / (sum(support.values()) + 2)
        scores: dict[str, float] = {}
        for action, mass in support.items():
            mean = returns[action] / mass
            advantage = mean - baseline
            if mass >= 1.5 and abs(mean) >= 0.25 and abs(advantage) >= 0.1:
                scores[action] = advantage
        return scores

    def rank(
        self,
        task: str,
        history: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        scores = self._advantages(task, history)
        return sorted(candidates, key=lambda c: -scores.get(c["name"], 0.0))

    def hints(self, task: str, history: list[dict[str, Any]]) -> str:
        scores = self._advantages(task, history)
        if not scores:
            return ""
        ordered = sorted(scores, key=lambda name: -abs(scores[name]))
        tips = [("优先考虑" if scores[name] > 0 else "谨慎使用") + name for name in ordered[:3]]
        return "相似任务与操作轨迹的经验：" + "；".join(tips) + "。"


class Store:
    """聚合 SessionStore 与 ActionExperienceStore 的兼容门面。"""

    def __init__(self, root: Path, path: str | Path | None = None):
        if path is None:
            path = Path.home() / ".jitcode" / "memory.sqlite3"
        if str(path) != ":memory:":
            resolved = Path(path).expanduser()
            resolved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(resolved))
        else:
            self.db = sqlite3.connect(":memory:")
        self.project = compute_project_hash(root)
        self.sessions = SessionStore(root, db=self.db)
        self.experience = ActionExperienceStore(self.project, self.db)

    def save(self, session_id: str, data: dict[str, Any]) -> None:
        self.sessions.save(session_id, data)

    def load(self, session_id: str) -> dict[str, Any]:
        return self.sessions.load(session_id)

    def recent(self) -> list[str]:
        return self.sessions.recent()

    def learn(self, task: str, history: list[dict[str, Any]], verified: bool) -> None:
        self.experience.learn(task, history, verified)

    def rank(
        self,
        task: str,
        history: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        return self.experience.rank(task, history, candidates)

    def hints(self, task: str, history: list[dict[str, Any]]) -> str:
        return self.experience.hints(task, history)

    def close(self) -> None:
        self.db.close()
