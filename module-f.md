# JitCode F 模块技术方案：云端就绪后端、多租户存储与自迭代数据闭环

> **模块定位**：F 模块（后端服务与数据管理）负责把 A / B / C / D 四个核心域封装为一个**可本地零依赖运行、也可平滑上云多租户部署、并支撑离线自迭代闭环**的统一后端服务。  
> **代码基线**：基于 `main`（`accd17a`）的 `feat/module-f-cloud-ready` 分支（全量 **137/137** 测试通过）  
> **文档风格**：对齐 [module-b.md](module-b.md)、[module-c.md](module-c.md)、[module-d.md](module-d.md)

---

## 1. 设计目标与架构原则

1. **双模式端口-适配器架构（本地 MVP → 云端集群零重写）**
   - 本地开发期保持 **Python 标准库零外部依赖**（SQLite + stdio JSON-RPC + 内置 HTTP/SSE）；
   - 云端部署期只需替换适配器（PostgreSQL + RLS + FastAPI + S3/OSS + 独立 Worker），**无需修改 A / B / C / D 核心逻辑**。
2. **数据与隔离从第一天就按云端设计**
   - 所有核心数据携带 `tenant_id`、`user_id`、`project`、`run_id`、`agent_version`、`prompt_version`、`model_name`、`policy_version`、`allow_training`；
   - `local` 租户保持与历史 `sha256(norm_path)` 完全一致，**老本地数据库零破坏平滑升级**。
3. **自迭代安全红线**
   - 严禁线上请求直接无审核修改全局策略；
   - 必须经过 **授权过滤 → 归因汇总 → 候选登记 → G 基准回归门槛 → 影子/灰度 → 一键回滚** 五关门禁。

### 1.1 目录结构

```text
jitcode/
├── domain/
│   ├── context.py          # RequestContext 与 compute_scoped_project_hash()
│   └── events.py           # 新增 clarification/approval/task.queued/task.summary 事件常量
├── config/
│   ├── defaults.py         # Settings、默认价格表 DEFAULT_COST_MAP、项目白名单
│   └── settings.py         # 分层加载校验、bucket_percent() 灰度分桶、ConfigProvider 热加载
├── events/
│   ├── bus.py              # 线程安全 EventBus（仅限位置事件名、有界错误队列 + stderr 日志）
│   ├── cost.py             # 双口径 CostTracker（current_run/lifetime）与三级配额 QuotaGuard
│   ├── trace.py            # TraceSink 协议与 LocalJsonlTraceSink（默认强脱敏 + 自动轮转）
│   └── stream.py           # RunEventStream（带序号与 Last-Event-ID 断线续传）
├── storage/
│   ├── db.py               # 线程安全 Database（RLock + WAL + busy_timeout + 在线备份 + 分域迁移）
│   ├── ports.py            # Session/Run/Interaction/Feedback/Policy/TaskQueue 抽象协议
│   ├── session_store.py    # 兼容原 SessionStore + 多租户元数据/搜索/重命名/清理
│   ├── runs.py             # runs 执行账本表 + 幂等键 + 租约心跳 + 僵尸回收 + 统计
│   ├── interactions.py     # interaction_requests 持久化审批/澄清 + Event 精确唤醒
│   ├── feedback.py         # feedback 表（显式评分 + 隐式 accept/reject/undo/manual_edit_diff）
│   ├── policies.py         # policy_versions 版本库（灰度分流与一键回滚）
│   ├── queue.py            # SqliteTaskQueue（BEGIN IMMEDIATE 原子租约，对齐 PG SKIP LOCKED）
│   ├── migrations_sql.py   # 云端 PostgreSQL 参考 DDL（含 RLS 多租户策略）
│   └── backend.py          # BackendStorage 门面与 for_tenant() 租户视图
├── backend/
│   ├── auth.py             # LocalAuth / ApiKeyAuth / HS256 JwtAuth（标准库零依赖）
│   ├── protocol.py         # /v1 与 JSON-RPC 1.1 契约、错误码与版本协商
│   ├── service.py          # 统一业务服务 TaskService（同时驱动 stdio RPC 与 HTTP REST+SSE）
│   ├── http_server.py      # 零依赖 /v1 REST + SSE 服务器 + 可选 create_fastapi_app()
│   └── iteration.py        # IterationPipeline 离线五关门禁自迭代管道
└── interfaces/
    ├── rpc_server.py       # 升级版 stdio JSON-RPC（委托 TaskService，兼容旧 5 方法）
    └── cli.py              # 新增 --serve-http / --host / --port / --config / --db-path / --trace-dir
```

### 1.2 总体架构图

```mermaid
flowchart TB
    CLIENTS["客户端 (Web / VS Code / CLI)"] --> GW{"Transport 适配层"}
    GW -- 云端/HTTP --> HTTP["/v1 REST + SSE (http_server.py / FastAPI)"]
    GW -- 本地/IDE --> RPC["stdio JSON-RPC 1.1 (rpc_server.py)"]

    HTTP --> AUTH["AuthProvider → RequestContext"]
    RPC --> AUTH
    AUTH --> SVC["TaskService (backend/service.py)"]
    SVC --> CFG["ConfigProvider (白名单 + 灰度分桶)"]
    SVC --> Q["TaskQueue (SqliteTaskQueue / PG SKIP LOCKED)"]
    SVC --> INT["InteractionStore (审批 + 澄清，按 ID 精确唤醒)"]

    Q --> W["Worker 线程 / 节点: Agent(A) + B + C + D"]
    W <--> INT
    W --> BUS["EventBus"]
    BUS --> COST["CostTracker + QuotaGuard"]
    BUS --> STREAM["RunEventStream (Last-Event-ID)"]
    BUS --> TRACE["LocalJsonlTraceSink (强脱敏 + 轮转)"]

    SVC --> DB[("BackendStorage (SQLite WAL / PostgreSQL+RLS)")]
    STREAM --> HTTP
    STREAM --> RPC
    TRACE --> PIPE["IterationPipeline (五关门禁离线自迭代)"]
    PIPE --> DB
```

---

## 2. 一次网络请求的完整路径

以云端 `POST /v1/tasks`（带 JWT、`Idempotency-Key`）为例：

1. **接入与鉴权**：`JwtAuthProvider` / `ApiKeyAuthProvider` 验签并构造 `RequestContext(tenant_id, user_id, roles, allow_training, idempotency_key)`。
2. **幂等与配额**：检查 `runs.find_by_idempotency_key()` 去重；调用 `QuotaGuard` 校验全局熔断开关及租户日/月花费额度（超限返回 `429`）。
3. **版本绑定与入队**：按 `bucket_percent(tenant_id, project_id)` 从 `policy_versions` 解析生效的 `policy_version`；写入 `runs(status="queued")` 并入队 `task_queue`；立刻返回 **`202 Accepted {run_id, session_id, status}`**。
4. **流式订阅**：客户端连接 `GET /v1/tasks/{run_id}/events` 建立 SSE 流（重连携带 `Last-Event-ID` 即可补发漏掉事件，断线不取消云端任务）。
5. **Worker 执行**：Worker 通过 `claim_by_id()` 原子领取任务，置 `runs.status="running"` 并启动租约心跳线程（定期续期 `lease_expires_at`）；装配 `EventBus`、`CostTracker`、`TraceSink` 与 `Agent(A+B+C+D)` 执行。
6. **审批与澄清交互**：Agent 发起审批或澄清 → 写入 `interaction_requests(pending)` 并推送 `approval.required` / `clarification.required` → 用户调用 `POST /v1/prompts/{id}/respond` → 按 ID 精确唤醒 `threading.Event`（跨进程共享库兜底），彻底消除旧队列丢包问题。
7. **收尾与数据闭环**：更新 `sessions` 快照与 `runs` 最终指标（四态 `completed / unverified / blocked / cancelled`、分项 token、`estimated_cost`、`error_type/tool/step`、`trace_uri`）；关闭 SSE 流并刷盘脱敏 Trace。后续用户提交 `POST /v1/runs/{run_id}/feedback`（如 `accept / undo / rating`），供离线 `IterationPipeline` 消费。

---

## 3. 核心能力与技术细节

### 3.1 线程安全数据库与分域迁移（[db.py](jitcode/storage/db.py)）
- 使用 `RLock` + `check_same_thread=False` + `PRAGMA busy_timeout=5000` + 文件库 `WAL` 模式，并提供 `backup()` 在线一致性备份。
- 引入分域迁移表 `schema_migrations(domain, version, applied_at)`：`sessions`、`runs`、`interactions`、`feedback`、`policies`、`task_queue` 各自独立维护版本号，与 D 模块并行演进互不冲突。
- [action_memory.py](jitcode/learning/action_memory.py) 中的 `Store.__init__` 已改为复用 `Database` 并支持可选 `tenant_id="local"`（D 模块算法零改动）。

### 3.2 多租户隔离与五张核心表
- **隔离键**：`compute_scoped_project_hash(root, tenant_id)`；`local` 保持原 `sha256(norm_path)`，非 `local` 混入 `tenant_id\x00`，防止不同租户同路径容器（如 `/workspace/app`）撞哈希串数据。
- **核心表**：
  - `sessions`：保留 `data` JSON 兼容现有结构，新增 `tenant_id / user_id / title / status / created_at / updated_at` 元数据列与索引，支持分页、状态过滤、关键词搜索、重命名与 `prune` 清理；
  - `runs`：独立执行账本，永久保留每次运行指标、版本标签、幂等键、租约心跳与结构化失败字段；提供 `reap_stale_runs()` 回收僵尸任务并标为 `blocked(error_type="worker_lost")`；
  - `interaction_requests`：统一持久化 `approval` 与 `clarification`，支持 TTL 过期、按 `run_id` 批量取消与零轮询唤醒；
  - `feedback`：记录显式（`rating / comment`）与隐式（`accept / reject / undo / manual_edit_diff`）反馈；
  - `policy_versions`：支持 `candidate / shadow / canary / active / rolled_back` 全生命周期与一键回滚。
- **云端 PostgreSQL**：[migrations_sql.py](jitcode/storage/migrations_sql.py) 已提供完整等价 DDL、RLS 行级租户隔离策略与 `FOR UPDATE SKIP LOCKED` 领单 SQL 模板。

### 3.3 配置、费用配额、事件与脱敏 Trace
- **配置层**：项目级 `.jitcode/config.json` 严格白名单，禁止覆盖密钥、数据库路径、Trace 目录、沙箱模式和 `allow_training`。
- **费用与配额**：`CostTracker` 区分 `current_run` 与 `lifetime`，优先按 `cost_map[model_name]` 的 `input / output / cached` 单价计算；`QuotaGuard` 执行全局熔断 → 日额度 → 月额度三级拦截。
- **Trace 脱敏与轮转**：`LocalJsonlTraceSink` 默认开启正则脱敏（`Bearer`、`sk-...`、`ghp_...`、`AKIA...`、`api_key/secret/password` 与私钥块替换为 `[REDACTED]`），按单文件 `max_bytes` 与 `max_files` 自动轮转，并显式写入 `allow_training` 授权位。

### 3.4 离线五关门禁自迭代管道（[iteration.py](jitcode/backend/iteration.py)）
1. **过滤（`filter_eligible_runs`）**：仅纳入 `allow_training=True`、非 `cancelled` 且具备可信结果或强反馈的运行；
2. **归因（`attribute`）**：汇总状态分布、`top_error_types`、`top_error_tools` 与反馈类型；
3. **候选登记（`propose_candidate`）**：将评估结果写入 `policy_versions(status="candidate")`；
4. **回归门槛（`evaluate_regression_gate`）**：要求成功率不下降、新增回归为 0、平均成本与步数不超基线 `1.25x`；
5. **发布与回滚（`promote / rollback`）**：默认 `require_manual_promote=True`（人工审批后才进 `canary / active`），未过门槛禁止晋升，支持一键回滚到上一历史版本。

---

## 4. API 与 RPC 接口契约

### 4.1 云端 `/v1` HTTP REST + SSE（[http_server.py](jitcode/backend/http_server.py)）

| 方法与路径 | 说明 | 返回 |
| --- | --- | --- |
| `GET /v1/health` | 健康检查（免鉴权） | `200 {ok, worker_id, ts}` |
| `GET /v1/metrics` | Prometheus 文本指标（免鉴权） | `200 text/plain` |
| `GET /v1/config` | 当前租户生效配置与版本 | `200` |
| `GET /v1/status` | 活跃任务、队列积压、累计用量 | `200` |
| `POST /v1/tasks` | 创建异步任务（支持 `Idempotency-Key`） | `202 {run_id, session_id, status, deduplicated}` |
| `GET /v1/tasks/{run_id}` | 查询任务详情与终态 | `200` |
| `POST /v1/tasks/{run_id}/cancel` | 取消指定任务（联动取消待处理审批） | `200 {cancelled}` |
| `GET /v1/tasks/{run_id}/events` | SSE 实时事件流（支持 `Last-Event-ID`） | `200 text/event-stream` |
| `GET /v1/prompts/pending` | 查询待处理审批 / 澄清请求 | `200 [...]` |
| `POST /v1/prompts/{id}/respond` | 提交审批或澄清结果 | `200` |
| `GET /v1/sessions` | 列表（支持 `limit / offset / status / q`） | `200 [...]` |
| `GET /v1/sessions/{id}` / `DELETE` | 读取 / 删除（运行中禁删） | `200` |
| `GET /v1/sessions/{id}/diff` | 查看差异（**免锁，运行中可用**） | `200 {diff}` |
| `POST /v1/sessions/{id}/revert` | 撤销变更 | `200 {result}` |
| `GET /v1/runs` | 查询执行账本 | `200 [...]` |
| `POST /v1/runs/{run_id}/feedback` | 提交显式/隐式反馈 | `201` |

> 可选 `create_fastapi_app(service, auth=...)` 工厂可在云端安装 `fastapi` 后直接挂载并自动输出 OpenAPI 文档。

### 4.2 本地 stdio JSON-RPC `1.1`（[rpc_server.py](jitcode/interfaces/rpc_server.py)）
- **完整兼容旧 5 方法**：`task.start`（先回 `result: true` 再推送事件）、`task.cancel`、`task.approve`、`change.diff`（已改为只读免锁）、`change.revert`。
- **新增方法**：`protocol.hello`、`task.ping`、`task.status`、`task.clarify`、`interaction.list / respond`、`session.list / get / rename / delete`、`runs.list / stats`、`feedback.submit`、`config.get`。
- **终态透传**：`task.completed` 与 `task.finished` 现携带四态 `status` 与 `verified`。

---

## 5. 与 A / B / C / D / E / G 的适配说明

| 模块 | 当前状态 | 建议合作人后续配合 |
| --- | --- | --- |
| **A · 核心** | 已通过 `task.finished` 与 `last_result` 无缝对接；`TaskService` 已预留 `agent.clarify` 回调 | 后续实现意图澄清门禁时直接调用 `agent.clarify(questions)`；按需支持通过 `policy` 开关控制 `store.learn()` 是否即时生效 |
| **B · 模型与上下文** | `usage` 中的 `input_tokens / output_tokens / cached_tokens` 已被 `CostTracker` 消费 | 云端上多 Worker 时为 `codebase/index_store.py` 增加 `tenant_id` 并同步 OSS 或切共享 PG；`Model` 支持按租户动态注入凭据 |
| **C · 工具与沙箱** | 已配合 `local / worktree / docker` 与 `rt.cleanup()` | 建议失败返回值补标准 **`error_code`**，提升 `runs.error_type` 与离线归因准确度 |
| **D · JitRL 学习** | `Store.__init__` 已复用线程安全 `Database` 并支持 `tenant_id`；`audit` / `reward` 零改动兼容 | 上云前将 `action_memory.py` / `audit.py` / `context_bandit.py` 的裸 `sqlite3` SQL 抽离为 Repository 接口，并将 `context_bandit` 实验库迁至共享库 |
| **E · 客户端** | 现有 VS Code 插件无需修改即可继续工作 | 后续可接入 `protocol.hello`、`session.list/rename/delete`、`task.finished` 四态展示、`clarification.required` 弹窗与 `/v1` HTTP+SSE 聊天面板 |
| **G · 评测与归因** | `runs` 表、`feedback` 表、脱敏 Trace JSONL 与 `IterationPipeline` 已就绪 | 可直接对接 `benchmarks/` 结果喂给 `evaluate_regression_gate()` 作为候选策略晋升门槛 |

---

## 6. 快速启动与验证

```bash
# 本地启动云端就绪的 /v1 REST + SSE 服务（零外部依赖）
python3 -m jitcode --serve-http --host 127.0.0.1 --port 8765 --trace-dir ~/.jitcode/traces

# 本地 stdio JSON-RPC 1.1（VS Code 插件模式）
python3 -m jitcode --rpc --root /path/to/repo

# 运行全量测试（A + B + C + D + F + 端到端集成）
python3 -m unittest discover -s tests -t . -q
```

**验证结果**：
- `python3 -m unittest discover -s tests -t . -q`：**137/137 通过**（23.303s），覆盖：
  - [test_config_and_events.py](tests/unit/backend/test_config_and_events.py)：分层配置与白名单、灰度分桶、有界 `EventBus`、双口径费用与配额熔断、Trace 脱敏与轮转、`Last-Event-ID` 续传；
  - [test_storage.py](tests/unit/backend/test_storage.py)：多租户同路径隔离、旧库无损迁移与分域版本、在线备份、`runs` 幂等/租约回收/统计、`InteractionStore` 乱序防丢包与取消、反馈、策略灰度与回滚、原子队列；
  - [test_service_rpc_http.py](tests/unit/backend/test_service_rpc_http.py)：API Key & HS256 JWT 鉴权、`TaskService` 幂等/运行中 `diff`/审批/费用/Trace、五关门禁自迭代管道、JSON-RPC `1.1` 兼容、实时 HTTP REST+SSE 服务。

---

## 7. 已知限制与 Phase 2 上云清单

1. **当前为 Phase 1（本地零依赖契约实现）**：上云时需编写 `storage/postgres.py`（复用 `migrations_sql.py` 中的 DDL/RLS）与 `S3TraceSink` 替换本地适配器，并在 K8s/Docker 部署 `create_fastapi_app()` + 独立 Worker 进程。
2. **挂起释放 Worker**：当前 `InteractionStore.wait()` 仍会占住一个 Worker 线程直到响应/取消/过期；云端长等待场景（数小时级）需配合任务挂起与状态恢复机制释放 Worker。
3. **跨进程事件流**：当前 `RunEventStream` 为进程内缓冲；API 与 Worker 多副本分离部署时需替换为 Redis Streams 或 PostgreSQL `run_events` 表 + `LISTEN/NOTIFY`。
