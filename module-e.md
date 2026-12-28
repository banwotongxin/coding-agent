# JitCode E 模块技术方案：Web 工作台、IDE 插件与前后端联调改进清单

> **模块定位**：E 模块（前端与 IDE 插件）负责把 A / B / C / D / F 提供的智能体执行、上下文、工具沙箱与多租户后端能力，统一呈现为**零构建依赖的 Web 工作台**、**VS Code 插件**与**命令行交互界面**。  
> **代码基线**：基于 `main`（`32dffa4`）本地开发未提交改动（含 `jitcode/web/`、静态路由挂载、打包配置与联调修复；全量单元测试 **137/137** 通过，已完成两轮本地前后端端到端联调）  
> **文档风格**：对齐 [module-b.md](module-b.md)、[module-c.md](module-c.md)、[module-d.md](module-d.md)、[module-f.md](module-f.md)

---

## 1. 设计目标与架构原则

1. **零构建依赖、开箱即用**
   - Web 工作台采用纯原生 `HTML / CSS / JS`（无 Node 构建链、无 npm 运行时依赖），直接由 F 模块的 `/v1` HTTP 服务通过严格白名单挂载，执行 `python3 -m jitcode --serve-http` 即可访问。
2. **安全渲染与鉴权解耦**
   - 所有模型输出、工具日志、差异内容、审批详情均使用 `textContent` / 安全 DOM API 渲染，杜绝 XSS。
   - 静态资源（`/`、`/index.html`、`/styles.css`、`/app.js`）免鉴权加载并防路径穿越；业务接口（`/v1/*`）按需携带 `Authorization: Bearer <token>`（仅保存于浏览器 `localStorage`）。
3. **四态语义与恢复一致性**
   - 严格对齐仓库四态规范：`completed`（已验证）、`unverified`（未验证）、`blocked`（受阻）、`cancelled`（已取消）。
   - 页面刷新或重开运行中会话时，自动恢复 SSE 订阅与挂起的审批/澄清卡片，并保证同一请求 ID 只渲染一次。

### 1.1 目录结构

```text
jitcode/
├── web/
│   ├── index.html          # 三栏工作台骨架、检查器标签页与连接/鉴权设置弹窗
│   ├── styles.css          # 蓝图浅色主题、四态语义色、响应式抽屉与 flex 防挤压布局
│   └── app.js              # /v1 REST + SSE 状态机、交互卡片、断线续传与状态恢复
├── backend/
│   └── http_server.py      # 静态资源白名单 _STATIC_ASSETS 挂载与 SSE 断连容错
└── interfaces/
    └── cli.py              # CLI REPL、--rpc 与 --serve-http 启动入口

extensions/
└── vscode/
    ├── package.json        # 插件清单与命令注册
    └── extension.js        # 现有 stdio JSON-RPC 客户端（仍使用旧 5 方法）

tests/unit/backend/
└── test_service_rpc_http.py # 新增静态资源 200、Content-Type 与路径穿越拦截测试
```

### 1.2 总体架构图

```mermaid
flowchart LR
    USER["用户"] --> WEB["Web 工作台 (jitcode/web/*)"]
    USER --> VSC["VS Code 插件 (extensions/vscode)"]
    USER --> CLI["CLI REPL (interfaces/cli.py)"]

    WEB -- "HTTP REST + SSE (/v1/*)" --> HTTP["http_server.py / FastAPI"]
    WEB -- "GET / /styles.css /app.js" --> STATIC["静态资源白名单 (_STATIC_ASSETS)"]
    VSC -- "stdio JSON-RPC" --> RPC["rpc_server.py"]
    CLI --> AGENT["Agent (A+B+C+D)"]

    HTTP --> SVC["TaskService (F)"]
    RPC --> SVC
    SVC --> STREAM["RunEventStream (Last-Event-ID)"]
    SVC --> INT["InteractionStore (审批 + 澄清)"]
    STREAM -- "SSE 实时事件" --> WEB
    INT <--> WEB
```

---

## 2. Web 工作台核心功能与实现细节

### 2.1 三栏工作台布局（[index.html](jitcode/web/index.html)、[styles.css](jitcode/web/styles.css)）
- **左侧会话栏**：服务健康状态、新建会话、标题/内容搜索、状态筛选芯片（全部 / 已验证 / 受阻 / 未验证）、会话列表（并列打开与删除按钮，无嵌套 `<button>`）、累计 Token 与生效策略版本。
- **中间主工作区**：顶部标题与四态徽章、按状态联动的「查看差异 / 撤销改动 / 取消任务」操作栏；流式消息与轨迹区（含示例任务引导）；底部输入框（`Enter` 发送、`Shift+Enter` 换行、`只读分析` 开关）。
- **右侧检查器**：`计划`（实时渲染 `update_plan` 进度）、`差异`（按 `+` / `-` / `@@` / 文件头着色的 unified diff）、`运行记录`（步数 / Token / 估算成本 / 策略版本 / 失败原因）、`反馈`（采纳 / 拒绝 / 已撤销 + 1–5 评分 + 说明）。
- **响应式与细节约束**：支持 ≤1080px / ≤720px 抽屉折叠；显式声明 `[hidden] { display: none !important; }` 防止 `.ghost-btn` 覆盖隐藏状态；`.stream > *` 设置 `flex-shrink: 0` 防止长对话中工具行被 flex 容器压缩重叠；Toast 置于顶部居中避免遮挡底部输入框。

### 2.2 API 与 SSE 集成契约（[app.js](jitcode/web/app.js)）

| 前端交互 | 调用的后端接口 | 关键处理 |
| --- | --- | --- |
| 启动自检与配置读取 | `GET /v1/health`、`GET /v1/status`、`GET /v1/config` | 展示在线状态、累计 Token、策略版本与限额摘要；未鉴权时不弹窗打扰 |
| 提交任务 | `POST /v1/tasks`（带 `Idempotency-Key`） | 立即清空上轮文本缓冲、重置反馈表单与子智能体映射，随后订阅 SSE |
| 实时事件流 | `GET /v1/tasks/{run_id}/events`（带 `Last-Event-ID`） | 通过 `fetch` 流式读取帧，处理断线重连；与 `task.finished` / `task.completed` 去重避免重复刷新 |
| 审批与意图澄清 | `POST /v1/prompts/{id}/respond` | `approval.required` 渲染批准/拒绝卡片；`clarification.required` 渲染结构化 `question` 文案、可点击 `options` 按钮与自由输入框 |
| 页面刷新/会话恢复 | `GET /v1/status`、`GET /v1/prompts/pending?run_id=...` | 启动时探测 `active_runs` 并恢复标题、首条消息、SSE 订阅及挂起卡片（按 `data-prompt-id` 去重） |
| 取消任务 | `POST /v1/tasks/{run_id}/cancel` | 仅在 `running` / `queued` 状态展示按钮，点击后等待终态事件收敛 |
| 会话检索与管理 | `GET /v1/sessions`、`GET /v1/sessions/{id}`、`DELETE /v1/sessions/{id}` | 运行中会话立即显示；删除需二次确认 |
| 差异查看与撤销 | `GET /v1/sessions/{id}/diff`、`POST /v1/sessions/{id}/revert` | 撤销后立即刷新会话列表更新文件数并在流里追加提示；无差异（`0 文件`）时禁用「撤销改动」 |
| 运行记录与反馈 | `GET /v1/runs`、`POST /v1/runs/{run_id}/feedback` | 重开会话复用一次 `loadRuns()` 返回值；跨任务/跨会话自动清空评分、说明与提交状态 |

### 2.3 后端静态托管与打包（[http_server.py](jitcode/backend/http_server.py)、[pyproject.toml](pyproject.toml)）
- 在 `create_http_server` 与可选 `create_fastapi_app` 中统一使用 `_STATIC_ASSETS` 白名单映射，仅允许读取 `jitcode/web/` 下 3 个文件并附带 `Cache-Control: no-cache`。
- `_handle_sse` 增加 `(BrokenPipeError, ConnectionResetError, OSError)` 异常捕获，防止客户端刷新或取消请求时服务端输出无意义的断连堆栈。
- `pyproject.toml` 新增 `[tool.setuptools.package-data]`，确保打包 wheel 时包含 `web/*.html`、`web/*.css`、`web/*.js`。

### 2.4 VS Code 插件与 CLI 现状
- **CLI（[cli.py](jitcode/interfaces/cli.py)）**：支持 REPL（`/ask`、`/agent`、`/new`、`/sessions`、`/resume`、`/diff`、`/undo`、`/exit`）、`--rpc` 与 `--serve-http`（支持 `--host`、`--port`、`--config`、`--db-path`、`--trace-dir`）。
- **VS Code 插件（[extension.js](extensions/vscode/extension.js)）**：目前仍仅调用旧版 5 个 JSON-RPC 方法（`task.start`、`task.cancel`、`task.approve`、`change.diff`、`change.revert`），只消费 `session.started`、`approval.required`、`task.completed`、`task.failed`，尚未接入 `protocol.hello`、四态徽章、澄清弹窗、会话管理、计划与反馈面板。

---

## 3. 本地测试与两轮联调结果

### 3.1 自动化验证
- `node --check jitcode/web/app.js`：通过。
- `python3 -m py_compile jitcode/backend/http_server.py tests/unit/backend/test_service_rpc_http.py`：通过。
- `python3 -m unittest discover -s tests -t . -q`：**137/137 通过**（含新增静态资源 `200` / `Content-Type` 校验，以及 `/../models.py` 路径穿越拦截：未鉴权 `401`、已鉴权 `404`）。

### 3.2 浏览器端到端联调已发现并修复的问题
通过真实启动 `http_server.py` 与模拟完整 A/F 事件契约的联调服务，先后发现并修复了以下问题：

| 问题 | 根因 | 修复 |
| --- | --- | --- |
| 待命态误显示红色「取消任务」按钮 | `.ghost-btn { display: inline-flex; }` 覆盖浏览器默认 `[hidden]` | [styles.css](jitcode/web/styles.css) 增加 `[hidden] { display: none !important; }` |
| 设置弹窗缺少显式关闭按钮 | 弹窗仅保留「清除凭据」与「保存」 | [index.html](jitcode/web/index.html) / [app.js](jitcode/web/app.js) 补「取消」按钮 |
| 刷新页面丢失进行中任务与挂起审批卡片 | 初始化未探测活跃运行与待处理交互 | 新增 `restoreActiveRunOnBoot()`、`renderPendingPrompts()` 及 `data-prompt-id` 去重 |
| 多轮对话中工具行/子智能体卡片被挤压重叠 | `.stream` 为纵向 `flex`，子项默认 `flex-shrink: 1` | `.stream > *` 增加 `flex-shrink: 0` |
| 撤销改动后侧边栏文件数滞后、流里无提示 | `revert` 后未刷新会话列表和通知条 | 联动 `loadSessions()`、`appendNotice()`，无差异时禁用「撤销改动」 |
| 重开会话时撤销提示错位成用户气泡 | 前端按奇偶下标猜角色 | 新增 `isSystemDialogNotice()` 将系统提示渲染为左侧竖线通知条 |
| 澄清卡片展示原始 JSON | 直接 `JSON.stringify(questions)` | 结构化渲染 `question` 文案、可点击 `options` 按钮与自由输入 |
| 跨任务/跨会话反馈残留与双倍刷新 | 未重置表单；`task.finished` 后紧跟 `task.completed` 均调用 `refreshSideData()` | 新增 `resetFeedbackForm()`；按 `lastFinishedRunId` 去重；清空 `currentAssistantText` |
| 嵌套按钮、Toast 遮挡输入框、SSE 断连报错 | `role="button"` 内嵌删除 `<button>`；Toast 位于底部；未捕获写异常 | 拆分并列按钮并补 `aria-label`；Toast 移至顶部居中；`_handle_sse` 捕获断连异常 |

复验后零 JS 控制台报错、零 `4xx`/`5xx` 请求失败，全流程（流式输出、子智能体、审批与刷新恢复、结构化澄清、撤销即时同步、取消任务、反馈提交）均正常。

---

## 4. 需要其他模块改进与配合的内容

以下条目均来自本轮前后端真实联调暴露出的契约缺口与体验限制，按模块拆分，供合作人排期对接：

| 目标模块 | 优先级 | 现状与问题 | 建议改进方案 |
| --- | --- | --- | --- |
| **A · Agent 核心** | **P0** | [loop.py](jitcode/agent/loop.py) 中 `dialog` 为纯字符串列表，且多轮后执行 `dialog[-7:]` 截断，**超过 4 轮时首条可能是助手消息**，导致前端重开会话时用户/助手气泡奇偶错位 | 将 `sessions.dialog` 演进为结构化数组 `[{"role": "user"\|"assistant"\|"notice", "content": "...", "ts": ...}]`，由模型上下文装配层做窗口截断，**不再破坏前端持久化历史**（保留对旧字符串数组的只读兼容） |
| **A · Agent 核心** | **P0** | F 已向 `Agent` 注入 `agent.clarify(questions)` 回调，但意图澄清门禁尚未真正调用 | 落地澄清门禁时，统一按 `[{"question": "...", "options": ["..."]}]` 格式调用 `agent.clarify(questions)`；并确保返回值被明确格式化为可读中文，避免直接打印 Python 字典字符串（如 `{'answer': '保留'}`） |
| **A · Agent 核心** | **P1** | 每次任务结束先发 `task.finished`（含完整 `TaskResult`），F 又补发 `task.completed`（含 `reply_text`），导致前端需额外去重 | 与 F 约定唯一终态事件语义，区分「结构化结论字段（`answer` / `verdict` / `status` / `verified`）」与「纯展示文本」，避免同一结论在气泡和 verdict 横幅中重复显示 |
| **A · Agent 核心** | **P2** | `openSession` 重开时只能看到 `dialog` 摘要，工具执行与子智能体历史轨迹丢失 | 如需历史完整回放，执行关键节点（工具开始/完成、子智能体、计划变更、预算提醒）时继续通过标准事件抛出，交由 F 落库供 E 查询 |
| **F · 后端与存储** | **P0** | 目前 `RunEventStream` 仅保存在进程内存，服务重启或重开历史会话后**无法回放历史工具轨迹、子智能体与审批/澄清卡片** | 新增 `run_events` 表（或基于 `trace_uri` 封装脱敏回放接口 `GET /v1/runs/{run_id}/events`），按 `seq` 分页或 SSE 回放历史事件 |
| **F · 后端与存储** | **P1** | `GET /v1/status` 的 `active_runs` 只返回 `{run_id, session_id, started_at}`，刷新恢复时前端需再额外请求 `GET /v1/sessions/{id}` 补标题与首条提示 | 在 `active_runs` 中补充 `title`、`prompt_preview`、`status`，并将 `pending_interactions_count` 一并返回，减少刷新首屏请求数 |
| **F · 后端与存储** | **P1** | `GET /v1/sessions/{id}/diff` 仅返回整段 `diff` 字符串，前端无法低成本展示变更文件清单与增删行数 | 在响应中保留 `diff` 字符串兼容同时新增可选字段：`files: [{path, added, deleted}]`、`changed_files: int` |
| **F · 后端与存储** | **P1** | 统一 `task.finished` / `task.completed` / `task.failed` 终态事件 | 尽量由后端归口发一次含完整字段（`run_id`, `session_id`, `status`, `verified`, `answer`, `verdict`, `error_type`）的终态事件，降低前端状态机复杂度 |
| **F · 后端与存储** | **P2** | 前端目前只能看到当前策略版本号（如 `p1`），无法查看灰度状态或历史反馈统计 | 提供只读 `GET /v1/policies` 与 `GET /v1/runs/stats` 接口，便于后续工作台增加策略与归因看板 |
| **B · 模型与上下文** | **P1** | 未配置或错配 `OPENAI_API_KEY` / 模型名时，前端仅收到通用 `blocked` 错误文本 | 对缺密钥、401/403 鉴权失败、模型不存在、限流、上下文溢出返回结构化错误码与可执行排查提示（不回显密钥） |
| **B · 模型与上下文** | **P2** | `context.built` 事件尚未在前端形成可视化视图 | 稳定输出 `context.built` 的脱敏摘要（命中文件、Token 预算分配、压缩比例），供 E 模块后续在检查器展示「上下文来源」 |
| **C · 工具与沙箱** | **P1** | 工具失败信息仍以自然语言为主，前端只能按 `ok: true/false` 区分成功/失败 | 建议在失败返回中补充标准 `error_code`（如 `permission_denied`、`timeout`、`user_denied`、`path_blocked`），前端与 F 的归因表可直接展示清晰错误标签 |
| **D · JitRL 学习** | **P2** | 前端只能展示 `policy_version` 字符串，缺少版本说明与反馈闭环可见性 | 在策略元数据中附带简短 `summary`（变更说明/适用范围），便于 E 在设置与运行记录中展示策略含义 |
| **G · 测试与评测** | **P1** | 当前前端验证以手工浏览器联调 + 后端静态路由单测为主，缺少自动化 UI 回归 | 将本次联调清单沉淀为自动化 Playwright E2E 脚本（覆盖静态加载、刷新恢复审批卡片、结构化澄清、撤销同步、取消任务、无 JS 报错断言），纳入 CI |

---

## 5. E 模块自身后续待办

1. **VS Code 插件升级（[extension.js](extensions/vscode/extension.js)）**：接入 `protocol.hello` 版本协商、四态状态展示、`clarification.required` 弹窗、`session.list / rename / delete`、`plan.updated` 与反馈提交，或在 IDE 内通过 Webview 复用 `jitcode/web/`。
2. **历史事件回放 UI**：待 F 提供 `GET /v1/runs/{run_id}/events` 后，重开会话时完整还原工具调用与子智能体折叠卡片。
3. **上下文来源与策略面板**：待 B 稳定输出 `context.built` 摘要、F 提供 `GET /v1/runs/stats` 与 `GET /v1/policies` 后，在右侧检查器补充只读看板。
4. **Markdown / 代码块高亮渲染**：当前助手消息以纯文本 `textContent` 安全渲染；后续可引入零依赖轻量安全 AST 渲染（严格禁用原始 HTML 注入）提升阅读体验。

---

## 6. 快速启动与本地联调方式

```bash
# 启动 Web 工作台与 /v1 REST + SSE 服务（本地模式免 Token）
python3 -m jitcode --serve-http --host 127.0.0.1 --port 8765

# 如需实际调用模型执行任务，请显式传入可信配置文件
python3 -m jitcode --serve-http --host 127.0.0.1 --port 8765 --env-file /path/to/your.env

# 前端语法检查与后端测试
node --check jitcode/web/app.js
python3 -m unittest discover -s tests -t . -q
```

启动后在浏览器访问 `http://127.0.0.1:8765/` 即可使用。
