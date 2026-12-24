"""D4 消融策略开关与结构化干预审计账本。

- :class:`LearningPolicy`：五档对照模式（off / hints_only / rank_only / context_only / full），
  可通过环境变量 ``JITCODE_LEARNING_POLICY`` 或构造参数切换；
- :class:`InterventionRecord`：一次 hints/rank/context_strategy 决策的完整因果记录；
- :class:`InterventionLog`：内存 + SQLite ``learning_interventions`` 表双写账本，
  供 G 模块消融实验与评测报告导出。
"""
from __future__ import annotations

import json
import os
import sqlite3
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

POLICY_OFF = "off"
POLICY_HINTS_ONLY = "hints_only"
POLICY_RANK_ONLY = "rank_only"
POLICY_CONTEXT_ONLY = "context_only"
POLICY_FULL = "full"

POLICY_MODES: tuple[str, ...] = (
    POLICY_OFF,
    POLICY_HINTS_ONLY,
    POLICY_RANK_ONLY,
    POLICY_CONTEXT_ONLY,
    POLICY_FULL,
)

POLICY_ENV_VAR = "JITCODE_LEARNING_POLICY"

# 审计阶段与常见原因常量（避免散落的魔法字符串）。
STAGE_HINTS = "hints"
STAGE_RANK = "rank"
STAGE_CONTEXT = "context_strategy"

REASON_ADVANTAGE_MATCHED = "advantage_matched"
REASON_NO_SIMILAR_EPISODE = "no_similar_episode"
REASON_NO_SIGNIFICANT_ADVANTAGE = "no_significant_advantage"
REASON_ORDER_ALREADY_OPTIMAL = "order_already_optimal"
REASON_NON_READONLY_BATCH = "non_readonly_batch"
REASON_POLICY_DISABLED = "policy_disabled"
REASON_SINGLE_CANDIDATE = "single_candidate"
REASON_INVALID_CANDIDATES = "invalid_candidates"
REASON_ONLINE_SWITCH_DISABLED = "online_switch_disabled"
REASON_STORE_ERROR = "store_error"


@dataclass(frozen=True)
class LearningPolicy:
    """五档消融开关。

    - ``off``：关闭检索提示、动作重排、上下文切换与经验写入（纯净基线）；
    - ``hints_only``：仅注入 hints；
    - ``rank_only``：仅启用只读候选重排；
    - ``context_only``：仅启用上下文策略学习插件；
    - ``full``（默认）：全部启用。
    """

    mode: str = POLICY_FULL

    @classmethod
    def from_env(cls, environ: dict[str, str] | None = None) -> "LearningPolicy":
        env = os.environ if environ is None else environ
        raw = str(env.get(POLICY_ENV_VAR, "")).strip().lower()
        if not raw:
            return cls(POLICY_FULL)
        if raw not in POLICY_MODES:
            # 非法值不允许把主流程打挂，回退到完整模式并保持可预期。
            return cls(POLICY_FULL)
        return cls(raw)

    @property
    def enabled(self) -> bool:
        return self.mode != POLICY_OFF

    @property
    def hints_enabled(self) -> bool:
        return self.mode in (POLICY_HINTS_ONLY, POLICY_FULL)

    @property
    def rank_enabled(self) -> bool:
        return self.mode in (POLICY_RANK_ONLY, POLICY_FULL)

    @property
    def context_enabled(self) -> bool:
        return self.mode in (POLICY_CONTEXT_ONLY, POLICY_FULL)

    @property
    def write_enabled(self) -> bool:
        # 非 off 档位都允许沉淀经验，保证消融实验有稳定经验库可对照。
        return self.mode != POLICY_OFF


@dataclass(frozen=True)
class InterventionRecord:
    """单次 D 模块干预/放弃干预的结构化审计记录。"""

    session_id: str
    step: int
    stage: str  # "hints" | "rank" | "context_strategy"
    intervened: bool
    reason: str
    matched_episodes: int = 0
    scores: dict[str, float] = field(default_factory=dict)
    before_order: tuple[str, ...] = ()
    after_order: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["scores"] = dict(self.scores)
        data["before_order"] = list(self.before_order)
        data["after_order"] = list(self.after_order)
        return data


class InterventionLog:
    """``learning_interventions`` 表的幂等建表、追加与查询。"""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS learning_interventions (
        id INTEGER PRIMARY KEY,
        session_id TEXT NOT NULL DEFAULT '',
        step INTEGER NOT NULL DEFAULT 0,
        stage TEXT NOT NULL,
        intervened INTEGER NOT NULL DEFAULT 0,
        reason TEXT NOT NULL DEFAULT '',
        matched_episodes INTEGER NOT NULL DEFAULT 0,
        scores_json TEXT NOT NULL DEFAULT '{}',
        before_order_json TEXT NOT NULL DEFAULT '[]',
        after_order_json TEXT NOT NULL DEFAULT '[]',
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
    );
    CREATE INDEX IF NOT EXISTS idx_interventions_session
        ON learning_interventions(session_id, id);
    """

    def __init__(self, db: sqlite3.Connection):
        self.db = db
        self._records: list[InterventionRecord] = []
        self.db.executescript(self.SCHEMA)
        self.db.commit()

    def record(self, item: InterventionRecord) -> InterventionRecord:
        self._records.append(item)
        with self.db:
            self.db.execute(
                """
                INSERT INTO learning_interventions
                    (session_id, step, stage, intervened, reason, matched_episodes,
                     scores_json, before_order_json, after_order_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.session_id,
                    int(item.step),
                    item.stage,
                    1 if item.intervened else 0,
                    item.reason,
                    int(item.matched_episodes),
                    json.dumps(dict(item.scores), ensure_ascii=False, sort_keys=True),
                    json.dumps(list(item.before_order), ensure_ascii=False),
                    json.dumps(list(item.after_order), ensure_ascii=False),
                ),
            )
        return item

    def list(self, session_id: str | None = None, *, limit: int = 500) -> list[InterventionRecord]:
        """返回审计记录；``session_id`` 为空串/None 时返回该连接内全部记录（可按 sid 过滤）。"""
        if session_id is None or session_id == "":
            rows = self.db.execute(
                """SELECT session_id, step, stage, intervened, reason, matched_episodes,
                          scores_json, before_order_json, after_order_json
                   FROM learning_interventions ORDER BY id ASC LIMIT ?""",
                (max(1, limit),),
            ).fetchall()
        else:
            rows = self.db.execute(
                """SELECT session_id, step, stage, intervened, reason, matched_episodes,
                          scores_json, before_order_json, after_order_json
                   FROM learning_interventions WHERE session_id = ? ORDER BY id ASC LIMIT ?""",
                (session_id, max(1, limit)),
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def all_memory(self) -> Iterable[InterventionRecord]:
        return tuple(self._records)

    @staticmethod
    def _row_to_record(row: Any) -> InterventionRecord:
        return InterventionRecord(
            session_id=row[0],
            step=int(row[1]),
            stage=row[2],
            intervened=bool(row[3]),
            reason=row[4],
            matched_episodes=int(row[5]),
            scores=json.loads(row[6] or "{}"),
            before_order=tuple(json.loads(row[7] or "[]")),
            after_order=tuple(json.loads(row[8] or "[]")),
        )
