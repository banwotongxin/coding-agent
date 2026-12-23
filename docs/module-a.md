# JitCode A 模块技术方案与跨模块适配指南

> **适用对象**：B（模型与上下文）、C（工具与执行环境）、D（JitRL 与经验学习）、E（CLI 与 IDE）、F（通信与数据管理）、G（测试与实验评测）模块开发者  
> **代码基线**：基于 `main`（`54574b1`）的 `feat/module-a-on-main` 分支（全量 30/30 测试通过）  
> **规范依据**：根目录 [README.md](../README.md)（双人分工、四态结果、六项接口约定、共享文件边界）  
> **模块位置**：`jitcode/agent/`（旧入口 `jitcode/core.py` 保持兼容导出）

---

## 1. 模块定位与架构边界

A 模块（智能体核心）处于编排层，负责**任务规划、自主决策、预算控制、并发工具/子智能体调度与四态验收**。遵循以下约束：

1. **只编排决策，不直接产生副作用**：所有文件读写、搜索、Git、命令执行均交由 C 模块（`Runtime`）处理；模型只能提议动作。
2. **复用并严格尊重 B 模块不变量**：完整保留 `CodebaseRetriever`、`ContextBuilder`、`EvidenceTracker`、`prepare_tool_result`、`b0/b1` 模式及 `ContextExperimentStore` / `LearnedContextStrategy`；**绝不**往 `task.rounds` 插入无 `tool_calls` 的消息，**绝不**破坏 `role=tool` 的合法 JSON 格式。
3. **遵守 README 分工边界**：本次不修改数据库表结构（结构化失败信息暂存 `sessions.data["last_failure"]` JSON），不修改 C / E / F 负责的 `runtime/`、`storage/`、`interfaces/`、`extensions/vscode/`。
4. **保持 6 个对外约定签名向后兼容**：`Agent.run(prompt, sid=None, readonly=False)` 仍返回 `str`，结构化结果另存 `agent.last_result`。

### 1.1 目录结构

```text
jitcode/agent/
├── __init__.py     # 导出 Agent, Budget, Plan, Task, TaskResult, 四态常量, RULES, context, pack
├── loop.py         # 主循环：对接 B 上下文/检索、并发调度、预算硬上限与 80% 软提醒、四态收尾
├── status.py       # 四态结果模型：completed / unverified / blocked / cancelled 与 TaskResult
├── planner.py      # 结构化任务计划：Plan 状态机与 update_plan 工具定义
├── decision.py     # Guard（状态指纹去重、错误分级、路径级拒绝拦截）、finish_nudge
└── subagent.py     # delegate 工具、并发只读子智能体（explore/review）、可选 auto_review
```

### 1.2 依赖方向与主执行流程

```mermaid
flowchart TB
    CLI["CLI / RPC (E / F)"] --> RUN["Agent.run(prompt, sid, readonly)"]
    RUN --> LOAD["加载会话 / 未完 Plan / last_failure"]
    LOAD --> INIT["初始化 Runtime(C) / Retriever(B) / EvidenceTracker(B)"]
    INIT --> LOOP["Agent.execute() 主循环"]

    LOOP --> CHK["_check(): 取消 / 步数 / token / 时间硬上限"]
    CHK --> BWARN["_budget_notice(): 任意维度 ≥80% 触发一次提醒"]
    BWARN --> MODE["_mode_instruction(): 角色 / 模式 / 计划 / 预算提醒 / pending_nudges"]
    MODE --> CTX["b1: _build_and_chat_b1() / b0: context()"]
    CTX --> LLM["model.chat(messages, tools, emit_hook, cancel)"]

    LLM --> BRANCH{"是否有 tool_calls?"}
    BRANCH -- 否 --> NUDGE["finish_nudge(): 测试失败 → 改动未验 → 未完计划"]
    NUDGE -- 触发 --> PN["写入 task.pending_nudges（不污染 task.rounds）"] --> LOOP
    NUDGE -- 无 --> REV["review_before_finish(): 可选自动审查（默认关）"]
    REV -- 打回 --> PN
    REV -- 通过/跳过/降级 --> DONE["生成 TaskResult(四态) + 发 task.finished + 持久化"]

    BRANCH -- 是 --> RANK["全只读且多调用时 store.rank() 重排(D)"]
    RANK --> BAT["_batches(): 连续 PARALLEL_TOOLS 合批并发，其余顺序"]
    BAT --> GRD["Guard.before(): 拒绝路径 / 分级熔断 / 指纹去重(含批内)"]
    GRD --> EXEC["ThreadPoolExecutor 执行 Runtime / update_plan / delegate"]
    EXEC --> POST["classify_error + Guard.after + reread 统计 + EvidenceTracker"]
    POST --> FMT["b1: agent_note 入 JSON + prepare_tool_result / b0: 文本截断"]
    FMT --> LOOP
```

---

## 2. 已实现功能与具体技术方案

### 2.1 四态任务结果模型（[status.py](../jitcode/agent/status.py)）

对齐 README 验收标准，区分以下四种终态，写入 `sessions.data["status"]`、`agent.last_result`（`TaskResult`）和 `task.finished` 事件：

| 状态常量 | 触发条件 | `verified` | 返回文本后缀 | 经验学习 `store.learn` |
| --- | --- | --- | --- | --- |
| `STATUS_COMPLETED`（`completed`） | 正常回复且最近一次 `run_tests` 成功退出码为 0 | `True` | `[测试进程退出码为 0，请核对覆盖范围]` | 写入正向反馈（`tests=True`） |
| `STATUS_UNVERIFIED`（`unverified`） | 正常回复但改动后/全程未运行 `run_tests` | `False` | `[未运行有效验证]` | **不写入** |
| `STATUS_BLOCKED`（`blocked`） | ① 测试失败经提醒后仍无法修复并结束；② 预算耗尽、连续失败、拒绝重试、模型异常 | `False` | `[受阻：...]` | 仅在 `tests is False` 时写入负向反馈 |
| `STATUS_CANCELLED`（`cancelled`） | `InterruptedError` 或 `cancel.is_set()` | `False` | 抛出 `InterruptedError`（`last_result` 仍记录 `cancelled`） | **绝不写入**（避免污染经验库） |

- `TaskResult` 字段：`status`、`verified`、`answer`、`verdict`、`session_id`、`steps`、`tokens`、`reason`、`error_type`、`error_tool`、`error_step`。
- 兼容处理：`Agent.run()` 仍返回 `str`（`result.format_reply()`），`completed` 文案与 `tests/integration/test_agent_end_to_end.py` 断言完全一致。
- `context_exp_store.record_outcome()` 的 `passed` 条件已同步更新为 `status == STATUS_COMPLETED and task.tests is True`。

### 2.2 测试失败修复闭环与结束前检查（[decision.py](../jitcode/agent/decision.py)、[loop.py](../jitcode/agent/loop.py)）

- **改造前问题**：`main` 上 `tests is False` 直接 `raise RuntimeError`，模型没有修复并复测的机会。
- **当前方案**：`finish_nudge()` 按优先级检查，每类最多提醒一次：
  1. `tests is False` 且仍有步数 → 提醒根据失败信息修复并重新 `run_tests` 复测；
  2. 非只读、已修改工作区、`tests is None` 且仍有步数 → 提醒运行真实相关测试；
  3. 计划中仍有未完成项（`pending` / `in_progress`）→ 提醒完成或标为 `skipped`（即使步数耗尽也提醒，因为 `update_plan` 不计步数）。
- **与 B 模块配对不变量兼容**：提醒文本写入 `task.pending_nudges` 并拼入下一轮 `mode_instruction`，**不**往 `task.rounds` 追加无 `tool_calls` 的消息，因此 `ContextBuilder.validate_rounds()` 始终通过。
- 若模型经提醒仍无法修复测试，则以 `status="blocked"`、`verified=False` 正常收尾返回，不再抛异常崩溃。

### 2.3 结构化任务计划（[planner.py](../jitcode/agent/planner.py)）

- 内置 `update_plan` 工具（只读模式也开放，**不计入步数预算**）。
- 参数为完整列表 `items: [{title, status}]`，`1 <= len <= 12`，`title` 去冗余空白且 ≤200 字符，状态枚举 `pending / in_progress / done / skipped`，同一时刻至多一项 `in_progress`。
- 校验失败保留旧计划，错误作为工具结果返回模型。
- 随会话保存在 `data["plan"]`（损坏数据通过 `Plan.from_data()` 容错降级为空计划）；已全部完成的计划不带入新任务。

### 2.4 决策守卫：状态指纹去重与错误分级（[decision.py](../jitcode/agent/decision.py)）

1. **参数 + 工作区状态指纹（防死循环）**
   - 维护 `file_versions`（经 `posixpath.normpath` + `os.path.normcase` 规范化，兼容 `./`、反斜杠与大小写不敏感文件系统）、`workspace_version` 与 `global_version`。
   - `read_file` 绑定 `(file_versions[path], workspace_version)`；`list_dir / search` 绑定其目录下已改文件版本集合 + `workspace_version`。
   - `edit_file / write_file` 成功只递增目标文件版本（修改 `a.py` **不重置** `b.py` 的重复计数）；`run_command` 成功递增 `workspace_version`。
   - 同一批内并发的重复调用通过 `pending` 计数同步拦截；第 2 次附加 `REPEAT_NOTE`，第 4 次在执行前熔断。
2. **错误分级与路径级拒绝保护**
   - `classify_error()` 优先采用工具返回的 `result["error_code"]`，否则按异常与输出归类为：`user_denied` / `permission_denied` / `timeout` / `invalid_args` / `io_error` / `command_error` / `unknown`。
   - `user_denied` 记录 `(tool_name, norm_path)`（且 `edit_file / write_file` 同时登记 `denied_paths`）：首次提示勿绕过，再次重试同一路径（含换 `write_file` 绕过）立即拦截，但**不误伤其他文件**。
   - `invalid_args` 连续 2 次提醒、第 4 次熔断；其余类型连续 2 次提醒、第 3 次熔断。
   - **修复两个历史隐患**：
     - 任一工具成功后清空 `last_error_code` / `last_error_tool`，避免后续取消或预算超限时误报早期偶发错误；
     - `failure_hint` 与 `REPEAT_NOTE` 合并写入 `agent_note`（不再被 `REPEAT_NOTE` 遮蔽），在 `b1` 模式下作为合法 JSON 字段传入 `prepare_tool_result`。

### 2.5 并发执行与只读子智能体（[loop.py](../jitcode/agent/loop.py)、[subagent.py](../jitcode/agent/subagent.py)）

- **批调度**：`_batches()` 将连续的 `PARALLEL_TOOLS = {"list_dir", "search", "read_file", "delegate"}` 合并为一批并用 `ThreadPoolExecutor(max_workers=min(max_parallel, len(batch)))` 并发执行；写操作与命令单独成批，保持读写顺序与 `tool_call_id` 对应关系。
- **线程安全**：`task.token_lock` 保护 token / input / output 累加；`emit_lock` 串行化对外部 `emit` 的并发调用。
- **只读子智能体（`delegate`）**：
  - 仅在 `depth < max_depth`（默认 `max_depth=1`）时暴露工具；内部强制 `readonly=True`、审批函数恒返回 `False`、禁用计划与嵌套委派。
  - 支持 `explore`（探索定位）与 `review`（代码审查）两种角色；事件携带 `subagent_id`（8 位随机 hex）区分并发任务。
  - 预算取默认值（`12 步 / 80,000 token / 600s`）与 **父任务剩余预算 / 同批并发数 `share`** 的较小值；剩余预算 ≤0 时直接拒绝启动。
  - 共享 `cancel` 信号；子智能体异常转化为失败结果返回主智能体（取消信号继续上抛）；结论超 8000 字符截断。
- **可选自动审查（`auto_review`）**：
  - 默认 `False`（保持 `main` 基线与 4 轮脚本 E2E 测试行为不变），可通过构造参数 `auto_review=True` 或环境变量 `JITCODE_AUTO_REVIEW=1` 开启。
  - 仅在非只读、有改动、`tests is not False`（跳过已知失败测试）、预算充足且未审查过时触发一次；打回正则兼容 Markdown 包裹（`**NEEDS_WORK**`）及中文前缀（`审查结论：` / `需继续` / `不通过` / `未通过`）；失败或超限时发 `agent.notice` 并降级放行。

### 2.6 三维预算控制与缓存友好布局

- **硬上限**：步数（默认 32）、累计 token（默认 `ContextBudget.task_limit`）、时间（默认 1800s），超限记为 `blocked`。
- **80% 软提醒**：任一维度达到 `SOFT_BUDGET_RATIO = 0.8` 时，每个维度首次触发一次 `agent.notice`，并在 `mode_instruction` 尾部持续提示收敛。
- **前缀稳定**：`RULES` 常量保持完全静态不拼接动态内容；`plan`、`budget_notice`、`pending_nudges` 全部放入 `mode_instruction`，与 B 模块的 `ContextBuildRequest` 数据区隔离设计保持一致。

### 2.7 健壮性与中断恢复

- `_dispatch()` 额外捕获 `AttributeError`，`_run_batch()` 对非 `dict` 工具返回值安全包装为 `{"ok": False, "output": ...}`。
- 中断/取消/受阻时把 `{error_type, error_tool, error_step, error}` 写入 `sessions.data["last_failure"]`（无需改数据库表结构），恢复会话时自动注入 `previous_summary`。

---

## 3. 对外接口与事件契约

### 3.1 `Agent` 构造与属性

```python
Agent(
    root: str | Path,
    approve: Callable[[str], bool],
    emit: Callable[..., None],       # 首个事件名参数仅限位置参数调用
    *,
    model=None,                      # 需实现 chat(messages, tools, emit, cancel) -> dict
    store=None,                      # jitcode.learning.Store
    steps: int = 32,
    learning: bool = True,
    depth: int = 0,
    max_depth: int = 1,
    budget: Budget | None = None,    # 显式传入时优先于 steps 与默认 task_limit
    max_parallel: int = 4,
    auto_review: bool | None = None, # None 时读取 JITCODE_AUTO_REVIEW，默认 False
)
```

- `agent.run(prompt, sid=None, readonly=False) -> str`
- `agent.last_result -> TaskResult | None`
- `agent.change(sid, revert=False) -> str`
- `agent.cancel -> threading.Event`

### 3.2 新增与现有事件（定义于 [domain/events.py](../jitcode/domain/events.py)）

| 事件名 | 参数 | 说明 |
| --- | --- | --- |
| `session.started` | `session_id` | 现有 |
| `message.delta` | `text` | 现有 |
| `usage` | `tokens`, `input_tokens?`, `output_tokens?`, `usage_source?` | 现有（子智能体用量会汇总至父任务） |
| `context.built` | `report` | 现有（B 模块产出） |
| `retrieval.unavailable` | `error` | 现有 |
| `tool.started` | `name` | 现有（含 `update_plan` / `delegate`） |
| `tool.completed` | `name`, `ok`, `output` | 现有 |
| `plan.updated` | `items` | **新增**：`[{title, status}, ...]` |
| `agent.notice` | `text` | **新增**：结束提醒 / 自动审查反馈或降级 / 80% 预算提醒 |
| `task.finished` | `TaskResult.to_dict()` | **新增**：任务终态（含 `completed/unverified/blocked/cancelled`） |
| `subagent.started` | `subagent_id`, `role`, `task` | **新增**：子智能体启动 |
| `subagent.tool` | `subagent_id`, `role`, `name`, `ok` | **新增**：子智能体内部工具完成 |
| `subagent.completed` | `subagent_id`, `role`, `ok` | **新增**：子智能体结束 |

---

## 4. 希望其他模块作出的适配

### 4.1 B 模块（模型与上下文）

| 适配项 | 优先级 | 说明 |
| --- | --- | --- |
| `model.chat()` 线程安全 | **高** | A 会并发调用多个只读 `delegate` 子智能体，同时触发多个 `model.chat()`；请确保客户端状态（连接/熔断器/限流器）并发安全 |
| `emit` 保持位置参数调用 | 中 | A 内部的 `emit_hook(event, /, **params)` 为仅限位置参数，请保持 `emit("usage", ...)` 等位置调用方式 |
| 扩展 `AGENTS.md` 项目规则注入 | 中 | 可在 `ContextBuildRequest` 或 `rules` 稳定前缀区接入项目级规则（做好大小限制与提示注入隔离） |
| 子智能体上下文预算复用 | 低 | 当前 `delegate` 仍受 `ContextBudget.from_env()` 的输出预留约束；后续可考虑给只读子智能体单独提供更紧凑的预算配置 |

### 4.2 C 模块（工具与执行环境）

| 适配项 | 优先级 | 说明 |
| --- | --- | --- |
| 返回结构化 `error_code` | **高** | 建议 `Runtime.execute()` 失败时返回 `error_code`（`user_denied` / `permission_denied` / `timeout` / `invalid_args` / `io_error` / `command_error`），替代 A 的文案兜底分类 |
| 提供工具副作用元数据 | 中 | 例如 `effect: "read" \| "write_file" \| "shell"`，以便 A 移除 `decision.py` 中硬编码的 `READ_TOOLS` / `PARALLEL_TOOLS` / `MUTATING` |
| 只读工具线程安全 | **高** | `list_dir` / `search` / `read_file` 及 `read_authorized_file` 会被 `ThreadPoolExecutor` 并发调用，不得修改共享实例属性 |
| `user_denied` 跨工具关联 | 中 | 目前 A 已在 `(tool_name, norm_path)` 粒度拦截 `edit_file / write_file` 绕过；对于 `run_command` 间接改同一文件的场景，仍需 C 的审批与权限层兜底 |
| 安全只读 `git_diff` | 低 | 如需让 `review` 子智能体查看未暂存差异，请提供免审批、禁外网/禁扩展参数的纯只读版本 |

### 4.3 D 模块（JitRL 与经验学习）

| 适配项 | 优先级 | 说明 |
| --- | --- | --- |
| 可信测试验收（替代退出码） | **高** | 目前 `run_tests` 退出码为 0 即判 `completed` 并写入正向奖励，存在空命令/假测试作弊风险；建议 D 落地“项目固定测试命令 + 测试输出解析”，回退到退出码 |
| 消费 `error_code` 与 `task.finished` | 中 | A 传入 `store.learn()` 的 `history` 失败项已含 `error_code`，`task.finished` 事件提供完整四态 `status` 与 `error_type`，可用于细粒度奖励与干扰归因 |
| `Store.rank()` 支持并行候选 | 低 | 目前仅在全批为 `READ_TOOLS` 时调用 `rank()`；若 D 希望同时重排 `delegate`，需约定 `delegate` 的排序策略 |

### 4.4 E 模块（CLI 与 IDE 插件）

| 适配项 | 优先级 | 说明 |
| --- | --- | --- |
| 展示新增事件 | 中 | 建议 CLI (`jitcode/interfaces/cli.py`) 与 VS Code 插件适配 `plan.updated`（进度清单）、`agent.notice`（验收/预算/审查提醒）、`subagent.*`（按 `subagent_id` 分组折叠）、`task.finished`（区分四态图标/颜色） |
| 暴露 `JITCODE_AUTO_REVIEW` 开关 | 低 | 在设置或命令参数中允许用户开启/关闭自动审查 |
| 正确区分 `blocked` 与异常崩溃 | 中 | 测试失败经提醒仍无法修复时，`Agent.run()` 现改为正常返回并标为 `status="blocked"`（不再抛 `RuntimeError`）；插件需结合 `task.finished.status` 展示“受阻”状态而非“已完成” |

### 4.5 F 模块（通信与数据管理）

| 适配项 | 优先级 | 说明 |
| --- | --- | --- |
| 确认 `sessions.data` 扩展字段 | **高** | A 当前在 `sessions.data` JSON 中写入 `status`（新增 `completed/unverified/blocked/cancelled`）、`plan` 与 `last_failure`；**未改表结构**。如后续 F 计划建独立 `runs` 表，请按 README 约定先协同 schema 再单独提 PR |
| RPC `task.finished` 透传 | 中 | `rpc_server.py` 目前会原样透传所有事件，但 `task.completed` 通知仍只带 `text`；建议后续把 `status / verified / error_type` 一并带给 VS Code 插件 |
| `emit` 与 `Store` 并发安全 | 中 | A 并发子智能体会通过 `emit_lock` 保护回调，但若 F 后续支持多会话并发运行，请将 `rpc_server.py` 的审批 `Queue` 改为按 `approval_id` 精确路由 |

### 4.6 G 模块（测试与实验评测）

| 适配项 | 优先级 | 说明 |
| --- | --- | --- |
| 适配四态指标口径 | **高** | 评测统计应分别报告 `completed`（真正通过）、`unverified`、`blocked`、`cancelled` 比例，不要把 `unverified` 或 `blocked` 混入成功率 |
| 对照实验维度 | 中 | 现有 A 单测位于 `tests/unit/agent/test_agent_core.py`（13 个用例）；建议对照实验覆盖 `--no-memory`、`JITCODE_CONTEXT_MODE=b0/b1` 以及 `JITCODE_AUTO_REVIEW=0/1` |
| 回环 HTTP 测试环境 | 低 | `tests/unit/llm/test_llm_gateway.py` 依赖本地回环端口，无网络/受限沙箱 CI 需放行 `127.0.0.1` |

---

## 5. 验证结果与已知限制

- **验证命令**：`python3 -m unittest discover -s tests -t . -q` → **30/30 通过**（2.630s），覆盖 A 板块 13 个单测、B 板块全部单测、DAG 依赖红线检查、购物车端到端闭环。
- **已知限制**：
  1. `run_tests` 可信校验仍待 D 模块接管（当前以退出码为 0 兜底）；
  2. `classify_error()` 在 C 模块提供 `error_code` 前仍依赖报错文案匹配；
  3. `update_plan` 不支持清空已误建的计划（只能标记为 `skipped`）；
  4. `auto_review` 依赖模型首行关键字（已兼容 Markdown 与中文前缀，但尚未升级为强制 JSON Schema 输出）。
