"""F 模块：云端 PostgreSQL 部署参考 DDL 与 RLS 多租户隔离策略（Phase 2 切换用）。"""
from __future__ import annotations

POSTGRES_SCHEMA_SQL = """
-- 1. 会话快照表（按 tenant_id 启用行级安全隔离 RLS）
CREATE TABLE IF NOT EXISTS sessions (
    tenant_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT '',
    active_run_id TEXT NOT NULL DEFAULT '',
    data_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tenant_id, project_id, session_id)
);
ALTER TABLE sessions ENABLE ROW LEVEL SECURITY;
CREATE POLICY sessions_tenant_isolation ON sessions
    USING (tenant_id = current_setting('app.tenant_id', true));

-- 2. 执行账本表
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    project_id TEXT NOT NULL,
    session_id TEXT NOT NULL,
    parent_run_id TEXT NOT NULL DEFAULT '',
    intent_kind TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    verified BOOLEAN,
    agent_version TEXT NOT NULL DEFAULT '',
    prompt_version TEXT NOT NULL DEFAULT '',
    model_name TEXT NOT NULL DEFAULT '',
    policy_version TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL DEFAULT '',
    steps INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    cached_tokens INTEGER NOT NULL DEFAULT 0,
    estimated_cost NUMERIC(12, 6) NOT NULL DEFAULT 0,
    error_type TEXT NOT NULL DEFAULT '',
    error_tool TEXT NOT NULL DEFAULT '',
    error_step INTEGER,
    error_summary TEXT NOT NULL DEFAULT '',
    trace_uri TEXT NOT NULL DEFAULT '',
    idempotency_key TEXT NOT NULL DEFAULT '',
    allow_training BOOLEAN NOT NULL DEFAULT FALSE,
    started_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    lease_owner TEXT NOT NULL DEFAULT '',
    lease_expires_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS runs_tenant_time ON runs(tenant_id, project_id, started_at DESC);
ALTER TABLE runs ENABLE ROW LEVEL SECURITY;
CREATE POLICY runs_tenant_isolation ON runs
    USING (tenant_id = current_setting('app.tenant_id', true));

-- 3. 持久化审批与意图澄清
CREATE TABLE IF NOT EXISTS interaction_requests (
    id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    kind TEXT NOT NULL CHECK (kind IN ('approval', 'clarification')),
    payload_json JSONB NOT NULL,
    status TEXT NOT NULL,
    response_json JSONB,
    responded_by TEXT NOT NULL DEFAULT '',
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    responded_at TIMESTAMPTZ
);
ALTER TABLE interaction_requests ENABLE ROW LEVEL SECURITY;
CREATE POLICY interactions_tenant_isolation ON interaction_requests
    USING (tenant_id = current_setting('app.tenant_id', true));

-- 4. 用户反馈表
CREATE TABLE IF NOT EXISTS feedback (
    id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    score DOUBLE PRECISION,
    comment TEXT NOT NULL DEFAULT '',
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
ALTER TABLE feedback ENABLE ROW LEVEL SECURITY;
CREATE POLICY feedback_tenant_isolation ON feedback
    USING (tenant_id = current_setting('app.tenant_id', true));

-- 5. 策略版本与灰度表
CREATE TABLE IF NOT EXISTS policy_versions (
    version_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT 'global',
    status TEXT NOT NULL DEFAULT 'candidate',
    artifact_uri TEXT NOT NULL DEFAULT '',
    eval_report_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    rollout_pct INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    promoted_at TIMESTAMPTZ,
    created_by TEXT NOT NULL DEFAULT ''
);

-- 6. 云端 PG 队列领取参考 SQL（无额外 Redis 中间件）
-- BEGIN;
-- SELECT run_id, tenant_id, payload_json
--   FROM task_queue
--  WHERE status = 'queued' OR (status = 'claimed' AND lease_expires_at < NOW())
--  ORDER BY priority DESC, created_at ASC
--    FOR UPDATE SKIP LOCKED
--  LIMIT 1;
-- UPDATE task_queue SET status='claimed', worker_id=$1, lease_expires_at=NOW() + interval '30 seconds' WHERE run_id=$2;
-- COMMIT;
"""
