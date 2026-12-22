# JitCode · 编程智能体与团队协作指南

JitCode 是一个在本地工作区运行的编程助手。用户通过命令行或 VS Code 提交任务，模型提出工具调用，执行器在用户授权后修改文件、运行命令并返回结果。核心循环根据这些结果继续工作，或说明任务为什么无法完成。

项目的研究方向是 **JitRL：利用历史任务的执行反馈辅助下一次决策**。目前已实现轻量级经验检索、提示和批量只读动作重排，不会在线更新模型参数。是否能提高任务成功率，需要通过对照实验验证。

## 双人团队分工

两人按代码职责分工：一人负责 **Agent 如何决策**，另一人负责 **动作如何执行、结果如何展示**。测试由两人共同承担，不设单独测试岗。

| 负责人 | 主责板块 | 首批任务 |
| --- | --- | --- |
| 成员 1 · 智能体与算法 | A 核心、B 模型与上下文、D 经验学习 | 用模拟工具结果验证“测试失败 → 调整方案 → 复测”，区分通过、失败和未验证；负责 G 的算法对照实验 |
| 成员 2 · 工程与交互 | C 工具执行、E 客户端、F 通信与存储 | 用模拟模型请求打通“审批 → 编辑 → 展示差异 → 撤销”，验证拒绝后文件不变；负责 G 的工程回归 |

### 板块与验收标准

下表列出当前代码入口和建议交付目标，不代表所有功能均已实现。

| 板块 | 职责与代码入口 | 首批交付 | 验收条件 |
| --- | --- | --- | --- |
| A · Agent 核心 | [core.py](jitcode/core.py) 的 `Agent`：任务规划、循环、预算与验收 | 区分已完成、未验证、受阻和已取消 | 测试失败后能修复并复测；测试未运行时不报告通过 |
| B · 模型与代码上下文 | [models.py](jitcode/models.py)、[core.py](jitcode/core.py) 的 `context()`：模型协议、检索和压缩 | 独立上下文模块，按预算保留相关代码 | 长对话压缩后仍保留任务目标，工具调用与响应成对出现 |
| C · 工具与执行环境 | [runtime.py](jitcode/runtime.py)：文件、搜索、Git、进程、审批和撤销 | 增强编辑冲突检测与进程取消 | 拒绝审批后不写入；撤销时不覆盖用户后续修改 |
| D · JitRL 与经验学习 | [memory.py](jitcode/memory.py) 的 `hints`、`rank`、`learn`：经验特征、收益与排序 | 记录经验干预原因，支持策略对照 | 无匹配经验时保留原顺序；经验不能绕过权限检查 |
| E · CLI 与 IDE | [__main__.py](jitcode/__main__.py)、[VS Code 扩展](extensions/vscode/)：交互、流式输出与差异展示 | 在 IDE 中展示任务进度、审批预览和结果 | 用户能启动、拒绝、取消任务并查看文件差异 |
| F · 通信与数据管理 | [rpc.py](jitcode/rpc.py)、[memory.py](jitcode/memory.py) 的会话存储：协议、持久化和恢复 | 完善断线处理与会话恢复 | 重启后可按项目恢复会话，不重复执行结果未知的命令 |
| G · 测试与实验评测 | 新增 `tests/` 和 `benchmarks/`：回归测试、基准任务与消融实验 | 建立可复现的失败测试修复任务 | 同一初始仓库可重复运行，报告成功率、回归数、步数和 Token 用量 |

### 两人如何并行开发

1. **先约定接口**：以 `Runtime.execute()` 为交接点。成员 1 提供工具名称和参数示例，成员 2 提供成功、失败、拒绝审批三种返回或异常示例。双方据此独立开发。
2. **划清共享文件边界**：[memory.py](jitcode/memory.py) 中的经验提取与排序归成员 1，会话读写与数据库结构归成员 2。涉及表结构变更时先约定兼容方案，单独提交 PR。
3. **互审与联调**：各自为负责的模块补测试，由另一人审查 PR。合并前用同一个失败测试完成文末的联合验收，分别核对决策结果与工作区实际变化。

## 一次任务如何执行

```mermaid
flowchart TD
    CLI[命令行] --> A[Agent 执行循环]
    IDE[VS Code] --> RPC[JSON-RPC 服务]
    RPC --> A
    A --> B[构建上下文并调用模型]
    B -->|工具请求| C[权限检查与执行]
    C -->|文件内容、差异或测试结果| A
    A -->|查询历史经验| D[JitRL 经验库]
    D -->|提示与只读动作排序| A
    A -->|保存进度| F[SQLite 会话库]
    A -->|结束| R[交付变更和验证状态]
```

### 当前接口约定

| 接口 | 维护方 | 调用方需要知道的约定 |
| --- | --- | --- |
| `Agent.run(prompt, sid=None, readonly=False)` | A | `sid` 用于延续会话；只读任务不得修改文件或执行命令 |
| `Model.chat(messages, tools, emit, cancel)` | B | 返回助手消息，通过 `emit` 推送文本片段与用量 |
| `Runtime.execute(name, args)` | C | 返回 `ok`、`output`，命令结果还包含 `exit_code`；调用方需处理权限和参数异常 |
| `Store.hints`、`Store.rank`、`Store.learn` | D | 提供经验提示、候选排序与结果反馈；不直接执行工具 |
| `Store.save`、`Store.load`、`Store.recent` | F | 按项目保存、恢复和列出会话 |
| `task.start`、`task.cancel`、`task.approve` | E / F | IDE 通过标准输入输出发送逐行 JSON-RPC；审批须带对应请求的 ID |

## 快速开始

需要 Python 3.11 或更高版本，以及支持工具调用的 OpenAI 兼容 Chat Completions 服务。核心程序只依赖 Python 标准库，可直接从仓库根目录启动。

```powershell
git clone https://github.com/banwotongxin/coding-agent.git
cd coding-agent
python -m jitcode --help
```

在可信的本地 `.env` 文件中配置模型。以下是格式示例，请按服务商实际配置替换，不要提交密钥。

```dotenv
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4.1-mini
OPENAI_API_KEY=替换为本地密钥
```

```powershell
# 先只读分析当前仓库
python -m jitcode --env-file .env --readonly "解释任务从输入到工具执行的调用过程"

# 进入交互模式
python -m jitcode --env-file .env

# 对照实验：关闭跨任务经验检索与学习，仍保存会话
python -m jitcode --env-file .env --no-memory
```

交互命令：`/ask` 只读、`/agent` 编程、`/diff` 查看变更、`/undo` 撤销会话编辑、`/sessions` 列出会话、`/resume ID` 恢复会话、`/new` 新建会话、`/exit` 退出。以 `--readonly` 启动时不能在会话内切换到写入模式。

**执行边界**：命令在本机运行，审批不是操作系统沙箱。执行前请检查命令和工作目录。`/undo` 只撤销本会话文件工具记录的编辑，不能撤销终端命令的副作用。使用远程模型时，相关代码和工具输出可能发送给服务商。

## GitHub 协作流程

建议以 `main` 为稳定分支，每个任务从最新 `main` 创建短期分支，用 Pull Request 合并。团队如果需要集中联调，可先建立 `develop`，再统一将它作为功能分支的起点和 PR 目标。

1. 在 Issue 中写明所属板块、负责人、涉及接口和验收用例。共享文件的修改先和另一位负责人确认。
2. 为单个任务创建分支，例如 `feature/context-budget`、`fix/runtime-undo`、`test/agent-retry`。
3. 只暂存本任务涉及的文件。提交前检查差异，不上传密钥、虚拟环境、虚拟磁盘或真实用户会话。
4. PR 写明改动、复现步骤、验证结果和未覆盖情况。接口变更由调用方共同审查。

```powershell
git switch main
git pull --ff-only origin main
git switch -c feature/context-budget
# 完成改动后，选择本次相关文件的变更
git add -p -- jitcode/core.py
git diff --cached
git commit -m "完善上下文预算控制"
git push -u origin feature/context-budget
```

## 首次联合验收

以“修复一个已有的失败测试”为公共任务，让所有板块验证同一条执行链路。

1. G 准备独立工作副本，记录初始失败断言和必须保持通过的回归测试。
2. E 发起任务，F 转发事件，A 调用 B 定位相关代码，C 展示修改并等待授权。
3. 分别验证拒绝与批准两条路径：拒绝后文件不变；批准后检查补丁、目标测试和回归结果。
4. 重新打开会话，检查差异并撤销。若用户已修改同一文件，应报告冲突而非强制覆盖。
5. D 与 G 固定模型、起始代码、任务集与预算，在独立会话中对比默认模式和 `--no-memory`。记录经验库初始状态，隔离评测答案，报告成功率、平均步数和 Token 成本，不预设学习一定有效。
