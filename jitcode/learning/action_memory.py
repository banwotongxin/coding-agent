"""动作级 JitRL：脱敏经验检索、核加权优势估计、安全 rank/hints 与容量治理。

兼容 D0 对外契约：
- ``Store(root, path=None)`` 门面与 ``store.hints/rank/learn/save/load/recent/close`` 签名保持兼容；
- 新增的 ``sid`` / ``step`` / ``model_version`` 均为可选关键字参数；
- 经验表通过幂等 ``ALTER TABLE`` 平滑升级，不破坏既有存档。
"""
from __future__ import annotations

import json
import os
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..storage.session_store import SessionStore, compute_project_hash
from .audit import (
    REASON_ADVANTAGE_MATCHED,
    REASON_INVALID_CANDIDATES,
    REASON_NO_SIGNIFICANT_ADVANTAGE,
    REASON_NO_SIMILAR_EPISODE,
    REASON_NON_READONLY_BATCH,
    REASON_ORDER_ALREADY_OPTIMAL,
    REASON_POLICY_DISABLED,
    REASON_SINGLE_CANDIDATE,
    STAGE_HINTS,
    STAGE_RANK,
    InterventionLog,
    InterventionRecord,
    LearningPolicy,
)
from .features import (
    FEATURE_VERSION,
    READONLY_TOOLS,
    action_base,
    action_label,
    extract_action_signature,
    extract_error_files,
    extract_tokens,
    nonempty_jaccard,
    tokens_to_json,
    weighted_trace_similarity,
)
from .reward import compute_episode_rewards

# 检索阈值（module-d.md 4.1）。
TASK_MIN_RELEVANCE = 0.35          # 任务词元硬门槛
INITIAL_STATE_TASK_MIN = 0.55      # 双方都无状态（开局）时提高任务门槛
SIMILARITY_THRESHOLD = 0.72        # 有效加权总相似度 W 门槛
TRACE_DECAY = 0.6
RECENT_ROW_LIMIT = 2000

# 优势估计三道准入门槛（module-d.md 4.3）。
MIN_SUPPORT_MASS = 1.5
MIN_ABS_MEAN = 0.25
MIN_ABS_ADVANTAGE = 0.10

# 分层回退折扣：候选的细粒度角色样本不足、只能借用基础工具名优势时，
# 视为低置信度估计打折，确保“有直接证据的角色”在同分竞争中一定排在回退项之前。
BASE_FALLBACK_DISCOUNT = 0.5

# 每个项目经验表保留的最新记录上限（滑动窗口 GC）。
DEFAULT_MAX_EXPERIENCE_ROWS = 5000

HINTS_MAX_CHARS = 120


@dataclass
class AdvantageResult:
    """一次检索算出的两级优势分与命中回合数。"""

    scores: dict[str, float] = field(default_factory=dict)
    base_scores: dict[str, float] = field(default_factory=dict)
    matched_episodes: int = 0
    matched_rows: int = 0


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
        episode BLOB,
        action_base TEXT NOT NULL DEFAULT '',
        action_key TEXT NOT NULL DEFAULT '',
        feature_version TEXT NOT NULL DEFAULT '',
        model_version TEXT NOT NULL DEFAULT '',
        session_id TEXT NOT NULL DEFAULT '',
        step_index INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS experience_project ON experience(project, id);
    """

    # 旧库平滑迁移：列名 -> 列定义（CREATE TABLE IF NOT EXISTS 不会给老表补列）。
    _MIGRATION_COLUMNS: dict[str, str] = {
        "action_base": "TEXT NOT NULL DEFAULT ''",
        "action_key": "TEXT NOT NULL DEFAULT ''",
        "feature_version": "TEXT NOT NULL DEFAULT ''",
        "model_version": "TEXT NOT NULL DEFAULT ''",
        "session_id": "TEXT NOT NULL DEFAULT ''",
        "step_index": "INTEGER NOT NULL DEFAULT 0",
        "created_at": "TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP",
    }

    def __init__(
        self,
        project_hash: str,
        db: sqlite3.Connection,
        *,
        audit: InterventionLog | None = None,
        policy: LearningPolicy | None = None,
        max_rows: int = DEFAULT_MAX_EXPERIENCE_ROWS,
    ):
        self.project = project_hash
        self.db = db
        self.audit = audit
        self.policy = policy
        self.max_rows = max(1, int(max_rows))
        self._key = bytes.fromhex(project_hash) if self._is_hex(project_hash) else project_hash.encode("utf-8")
        self.db.executescript(self.SCHEMA)
        self._migrate_columns()
        self.db.commit()

    @staticmethod
    def _is_hex(value: str) -> bool:
        try:
            bytes.fromhex(value)
            return len(value) % 2 == 0
        except (ValueError, TypeError):
            return False

    def _migrate_columns(self) -> None:
        existing = {
            row[1]
            for row in self.db.execute("PRAGMA table_info(experience)").fetchall()
        }
        for name, definition in self._MIGRATION_COLUMNS.items():
            if name not in existing:
                self.db.execute(f"ALTER TABLE experience ADD COLUMN {name} {definition}")

    # ------------------------------------------------------------------ features

    def _features(self, text: str) -> set[str]:
        return extract_tokens(text, self._key)

    def _context(self, history: list[dict[str, Any]]) -> tuple[set[str], list[list[Any]]]:
        """从当前轨迹末尾提取状态指纹与最近 6 步的细粒度动作轨迹（最近在前）。"""
        state = self._features(history[-1]["output"][-2048:]) if history else set()
        error_files = extract_error_files(history)
        trace: list[list[Any]] = []
        for step in reversed(history[-6:]):
            args = step.get("args")
            signature = extract_action_signature(
                str(step.get("name", "")),
                args if isinstance(args, dict) else None,
                error_files,
            )
            trace.append([signature, bool(step.get("ok"))])
        return state, trace

    # -------------------------------------------------------------------- learning

    def learn(
        self,
        task: str,
        history: list[dict[str, Any]],
        verified: bool | None,
        *,
        sid: str = "",
        model_version: str = "",
    ) -> int:
        """计算多维折扣奖励并脱敏写入经验表，返回写入条数。

        ``verified is None``（未运行有效测试）时不进行无根据学习。
        """
        if self.policy is not None and not self.policy.write_enabled:
            return 0
        if verified is None or not history:
            return 0

        rewards = compute_episode_rewards(history, bool(verified))
        task_tokens = tokens_to_json(self._features(task))
        episode = os.urandom(12)
        rows: list[tuple[Any, ...]] = []

        for i, step in enumerate(history):
            window = history[max(0, i - 6):i]
            state, trace = self._context(window)
            args = step.get("args")
            signature = extract_action_signature(
                str(step.get("name", "")),
                args if isinstance(args, dict) else None,
                extract_error_files(window),
            )
            rows.append(
                (
                    self.project,
                    task_tokens,
                    tokens_to_json(state),
                    json.dumps(trace, ensure_ascii=False),
                    signature,
                    float(rewards[i]),
                    episode,
                    action_base(signature),
                    signature,
                    FEATURE_VERSION,
                    model_version,
                    sid,
                    i,
                )
            )

        with self.db:
            self.db.executemany(
                """INSERT INTO experience
                   (project, task, state, trace, action, reward, episode,
                    action_base, action_key, feature_version, model_version,
                    session_id, step_index)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                rows,
            )
            self._garbage_collect()
        return len(rows)

    def _garbage_collect(self) -> None:
        """滑动窗口淘汰：每个项目只保留最新的 ``max_rows`` 条经验。"""
        self.db.execute(
            """
            DELETE FROM experience
            WHERE project = ?
              AND id NOT IN (
                  SELECT id FROM experience WHERE project = ? ORDER BY id DESC LIMIT ?
              )
            """,
            (self.project, self.project, self.max_rows),
        )

    # ------------------------------------------------------------------ retrieval

    @staticmethod
    def _similarity(left: set[str], right: set[str]) -> float:
        """向后兼容的相似度包装：空集合按“无证据”返回 0.0（修复旧版返回 1.0 的假匹配）。"""
        value = nonempty_jaccard(left, right)
        return 0.0 if value is None else value

    @staticmethod
    def _trajectory(left: list[Any], right: list[Any]) -> float:
        """向后兼容的轨迹相似度包装。"""
        value = weighted_trace_similarity(left, right)
        return 0.0 if value is None else value

    def _retrieve_advantages(
        self,
        task: str,
        history: list[dict[str, Any]],
    ) -> AdvantageResult:
        task_tokens = self._features(task)
        if not task_tokens:
            return AdvantageResult()

        state, trace = self._context(history)
        rows = self.db.execute(
            """SELECT task, state, trace, action, reward, episode, action_key, action_base
               FROM experience WHERE project = ? ORDER BY id DESC LIMIT ?""",
            (self.project, RECENT_ROW_LIMIT),
        ).fetchall()

        # 防刷票：同一局 Episode 内同一动作签名只保留相似度最高的一条。
        best: dict[tuple[bytes, str], tuple[float, float, str]] = {}

        for task_json, state_json, trace_json, action, reward, episode, action_key, action_base_col in rows:
            historical_task = set(json.loads(task_json))
            relevance = nonempty_jaccard(task_tokens, historical_task)
            if relevance is None or relevance < TASK_MIN_RELEVANCE:
                continue

            components: list[tuple[float, float]] = [(0.5, relevance)]

            historical_state = set(json.loads(state_json or "[]"))
            if not state and not historical_state:
                # 双方都没有状态（典型：任务第 1 轮）：状态特征缺失，不虚构满分，
                # 不加入状态权重（余下权重归一化），并要求任务相关度达到更高门槛。
                if relevance < INITIAL_STATE_TASK_MIN:
                    continue
            elif not state or not historical_state:
                # 只有一边有状态证据：是真实的“局面不一致”，按 0 分计入并保留权重惩罚。
                components.append((0.25, 0.0))
            else:
                state_similarity = nonempty_jaccard(state, historical_state)
                components.append((0.25, state_similarity if state_similarity is not None else 0.0))

            try:
                historical_trace = json.loads(trace_json or "[]")
            except (TypeError, json.JSONDecodeError):
                historical_trace = []
            trace_similarity = weighted_trace_similarity(trace, historical_trace, TRACE_DECAY)
            if trace_similarity is not None:
                components.append((0.25, trace_similarity))

            total_weight = sum(weight for weight, _ in components)
            weighted_score = (
                sum(weight * score for weight, score in components) / total_weight
                if total_weight > 0
                else 0.0
            )
            if weighted_score <= SIMILARITY_THRESHOLD:
                continue

            signature = action_key or action or ""
            base = action_base_col or action_base(signature) or action_base(action or "")
            dedup_key = (episode, signature)
            previous = best.get(dedup_key)
            if previous is None or weighted_score > previous[0]:
                best[dedup_key] = (weighted_score, float(reward), base)

        support: dict[str, float] = defaultdict(float)
        returns: dict[str, float] = defaultdict(float)
        base_best: dict[tuple[bytes, str], tuple[float, float]] = {}

        for (episode, signature), (weight, reward, base) in best.items():
            support[signature] += weight
            returns[signature] += weight * reward
            base_key = (episode, base)
            previous_base = base_best.get(base_key)
            if previous_base is None or weight > previous_base[0]:
                base_best[base_key] = (weight, reward)

        base_support: dict[str, float] = defaultdict(float)
        base_returns: dict[str, float] = defaultdict(float)
        for (_, base), (weight, reward) in base_best.items():
            base_support[base] += weight
            base_returns[base] += weight * reward

        total_support = sum(support.values())
        baseline = 0.7 * sum(returns.values()) / (total_support + 2.0)

        scores: dict[str, float] = {}
        for signature, mass in support.items():
            if mass <= 0:
                continue
            mean = returns[signature] / mass
            advantage = mean - baseline
            if mass >= MIN_SUPPORT_MASS and abs(mean) >= MIN_ABS_MEAN and abs(advantage) >= MIN_ABS_ADVANTAGE:
                scores[signature] = advantage

        base_scores: dict[str, float] = {}
        for base, mass in base_support.items():
            if mass <= 0:
                continue
            mean = base_returns[base] / mass
            advantage = mean - baseline
            if mass >= MIN_SUPPORT_MASS and abs(mean) >= MIN_ABS_MEAN and abs(advantage) >= MIN_ABS_ADVANTAGE:
                base_scores[base] = advantage

        return AdvantageResult(
            scores=scores,
            base_scores=base_scores,
            matched_episodes=len({episode for episode, _ in best.keys()}),
            matched_rows=len(best),
        )

    # ------------------------------------------------------------------- decisions

    def _record(
        self,
        *,
        sid: str,
        step: int,
        stage: str,
        intervened: bool,
        reason: str,
        matched_episodes: int = 0,
        scores: dict[str, float] | None = None,
        before_order: tuple[str, ...] = (),
        after_order: tuple[str, ...] = (),
    ) -> None:
        if self.audit is None:
            return
        try:
            self.audit.record(
                InterventionRecord(
                    session_id=sid or "",
                    step=int(step),
                    stage=stage,
                    intervened=bool(intervened),
                    reason=reason,
                    matched_episodes=int(matched_episodes),
                    scores=scores or {},
                    before_order=tuple(before_order),
                    after_order=tuple(after_order),
                )
            )
        except sqlite3.Error:
            # 审计账本写入失败不得阻断检索/重排主流程。
            pass

    @staticmethod
    def _candidate_order(candidates: list[dict[str, Any]]) -> tuple[str, ...]:
        order: list[str] = []
        for index, candidate in enumerate(candidates):
            if isinstance(candidate, dict):
                order.append(str(candidate.get("id") or candidate.get("name") or f"#{index}"))
            else:
                order.append(f"#{index}")
        return tuple(order)

    def _candidate_score(
        self,
        candidate: dict[str, Any],
        error_files: set[str],
        result: AdvantageResult,
    ) -> tuple[str, float]:
        name = str(candidate.get("name", ""))
        args = candidate.get("args")
        signature = extract_action_signature(
            name,
            args if isinstance(args, dict) else None,
            error_files,
        )
        if signature.endswith(":restricted"):
            return signature, min(0.0, result.scores.get(signature, 0.0))
        if signature in result.scores:
            # 细粒度角色有直接优势证据，优先使用，不打折扣。
            return signature, result.scores[signature]
        base = action_base(signature)
        if base in result.base_scores:
            # 该角色自身样本不足，回退到基础工具名的分层估计；
            # 打折后仍保留方向性，但不会与有直接证据的同分角色平局。
            return signature, result.base_scores[base] * BASE_FALLBACK_DISCOUNT
        return signature, 0.0

    def rank(
        self,
        task: str,
        history: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        *,
        sid: str = "",
        step: int = 0,
    ) -> list[dict[str, Any]]:
        """对纯只读批量候选做稳定重排；任何不安全/无把握情形都原样返回。"""
        before_order = self._candidate_order(candidates) if isinstance(candidates, list) else ()

        if self.policy is not None and not self.policy.rank_enabled:
            self._record(
                sid=sid, step=step, stage=STAGE_RANK, intervened=False,
                reason=REASON_POLICY_DISABLED, before_order=before_order, after_order=before_order,
            )
            return candidates

        if not isinstance(candidates, list) or any(not isinstance(c, dict) for c in candidates):
            self._record(
                sid=sid, step=step, stage=STAGE_RANK, intervened=False,
                reason=REASON_INVALID_CANDIDATES, before_order=before_order, after_order=before_order,
            )
            return candidates

        if any(str(c.get("name", "")) not in READONLY_TOOLS for c in candidates):
            # 铁律：混入任何写操作/命令/测试都绝不重排，避免打乱因果依赖。
            self._record(
                sid=sid, step=step, stage=STAGE_RANK, intervened=False,
                reason=REASON_NON_READONLY_BATCH, before_order=before_order, after_order=before_order,
            )
            return candidates

        if len(candidates) <= 1:
            self._record(
                sid=sid, step=step, stage=STAGE_RANK, intervened=False,
                reason=REASON_SINGLE_CANDIDATE, before_order=before_order, after_order=before_order,
            )
            return candidates

        result = self._retrieve_advantages(task, history)
        if result.matched_episodes <= 0:
            self._record(
                sid=sid, step=step, stage=STAGE_RANK, intervened=False,
                reason=REASON_NO_SIMILAR_EPISODE, before_order=before_order, after_order=before_order,
            )
            return candidates

        error_files = extract_error_files(history)
        scored: list[tuple[dict[str, Any], str, float]] = []
        audit_scores: dict[str, float] = {}
        for candidate in candidates:
            signature, score = self._candidate_score(candidate, error_files, result)
            scored.append((candidate, signature, score))
            audit_scores[signature] = score

        # Python sorted 为稳定排序：得分相同（含全部 0 分）时 100% 保留模型原始顺序。
        ordered = [item[0] for item in sorted(scored, key=lambda item: -item[2])]
        after_order = self._candidate_order(ordered)
        changed = after_order != before_order

        if changed:
            reason = REASON_ADVANTAGE_MATCHED
            intervened = True
        elif any(abs(score) > 0 for _, _, score in scored):
            reason = REASON_ORDER_ALREADY_OPTIMAL
            intervened = False
        else:
            reason = REASON_NO_SIGNIFICANT_ADVANTAGE
            intervened = False

        self._record(
            sid=sid, step=step, stage=STAGE_RANK, intervened=intervened, reason=reason,
            matched_episodes=result.matched_episodes, scores=audit_scores,
            before_order=before_order, after_order=after_order,
        )
        return ordered

    def hints(
        self,
        task: str,
        history: list[dict[str, Any]],
        *,
        sid: str = "",
        step: int = 0,
    ) -> str:
        """生成受控中文经验提示（≤120 字）；无把握或策略关闭时返回空串。"""
        if self.policy is not None and not self.policy.hints_enabled:
            self._record(
                sid=sid, step=step, stage=STAGE_HINTS, intervened=False,
                reason=REASON_POLICY_DISABLED,
            )
            return ""

        result = self._retrieve_advantages(task, history)
        if result.matched_episodes <= 0:
            self._record(
                sid=sid, step=step, stage=STAGE_HINTS, intervened=False,
                reason=REASON_NO_SIMILAR_EPISODE,
            )
            return ""
        if not result.scores:
            self._record(
                sid=sid, step=step, stage=STAGE_HINTS, intervened=False,
                reason=REASON_NO_SIGNIFICANT_ADVANTAGE,
                matched_episodes=result.matched_episodes,
                scores=dict(result.base_scores),
            )
            return ""

        top = sorted(result.scores.items(), key=lambda item: -abs(item[1]))[:3]
        phrases: list[str] = []
        for signature, advantage in top:
            label = action_label(signature)
            base = action_base(signature)
            verb = "优先考虑" if advantage > 0 else "谨慎使用"
            if ":" in signature:
                phrases.append(f"{verb}{label}({base})")
            else:
                phrases.append(f"{verb}{label}")

        prefix = "相似任务经验："
        suffix = "。"
        text = prefix + "；".join(phrases) + suffix
        while len(text) > HINTS_MAX_CHARS and len(phrases) > 1:
            phrases.pop()
            text = prefix + "；".join(phrases) + suffix
        text = text[:HINTS_MAX_CHARS]

        self._record(
            sid=sid, step=step, stage=STAGE_HINTS, intervened=bool(text),
            reason=REASON_ADVANTAGE_MATCHED, matched_episodes=result.matched_episodes,
            scores=dict(top),
        )
        return text


class Store:
    """聚合 SessionStore 与 ActionExperienceStore 的兼容门面（D4 起挂载审计账本与策略）。"""

    def __init__(
        self,
        root: Path,
        path: str | Path | None = None,
        *,
        policy: LearningPolicy | None = None,
    ):
        if path is None:
            path = Path.home() / ".jitcode" / "memory.sqlite3"
        if str(path) != ":memory:":
            resolved = Path(path).expanduser()
            resolved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.db = sqlite3.connect(str(resolved))
        else:
            self.db = sqlite3.connect(":memory:")
        self.project = compute_project_hash(root)
        self.policy = policy or LearningPolicy.from_env()
        self.audit = InterventionLog(self.db)
        self.sessions = SessionStore(root, db=self.db)
        self.experience = ActionExperienceStore(
            self.project,
            self.db,
            audit=self.audit,
            policy=self.policy,
        )

    def save(self, session_id: str, data: dict[str, Any]) -> None:
        self.sessions.save(session_id, data)

    def load(self, session_id: str) -> dict[str, Any]:
        return self.sessions.load(session_id)

    def recent(self) -> list[str]:
        return self.sessions.recent()

    def learn(
        self,
        task: str,
        history: list[dict[str, Any]],
        verified: bool | None,
        *,
        sid: str = "",
        model_version: str = "",
    ) -> int:
        return self.experience.learn(
            task, history, verified, sid=sid, model_version=model_version
        )

    def rank(
        self,
        task: str,
        history: list[dict[str, Any]],
        candidates: list[dict[str, Any]],
        *,
        sid: str = "",
        step: int = 0,
    ) -> list[dict[str, Any]]:
        return self.experience.rank(task, history, candidates, sid=sid, step=step)

    def hints(
        self,
        task: str,
        history: list[dict[str, Any]],
        *,
        sid: str = "",
        step: int = 0,
    ) -> str:
        return self.experience.hints(task, history, sid=sid, step=step)

    def get_interventions(self, sid: str = "") -> list[InterventionRecord]:
        """导出会话内 D 模块干预/放弃干预的完整审计明细（G 模块评测采集入口）。"""
        return self.audit.list(sid)

    def close(self) -> None:
        self.db.close()
