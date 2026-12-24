# JitCode C 模块技术方案：工具系统与安全执行环境（零基础也能看懂的开发指南）

> **一句话看懂 C 模块**：大模型只有“大脑”，没有“手”，碰不到你电脑里的任何文件。**C 模块就是 JitCode 唯一长着“手”的本地执行管家兼安全保镖**——负责帮模型安全地读写文件、运行终端测试、查询 Git 状态，并把所有危险操作关进可控的“沙箱”里。

---

## 1. 零基础导读：C 模块到底在做什么？

### 1.1 一个生活比喻：远程主厨与本地厨房管家

想象你请了一位远在外地的顶级主厨（**大模型**），通过视频电话教你在家做菜（**修 Bug / 写代码**）：

- 主厨虽然聪明，但他人在屏幕那头，**隔着网线摸不到你家厨房的一根葱**；
- **A 模块（智能体核心）** 是站在旁边的“总领班”，负责安排流程（先尝咸淡 → 改配方 → 再尝一次）；
- **B 模块（模型与上下文）** 是“传话秘书”，负责把菜谱和刚才尝出来的味道整理好发给主厨；
- **C 模块（工具与执行环境）就是守在厨房里的“执行管家 + 安全保镖”**：
  1. 主厨递过来一张纸条：“请帮我看看 `cart.py` 第 1 到 20 行写了什么。” → C 检查这张纸条没问题，打开文件读出来交给领班。
  2. 主厨又递来一张纸条：“请把 `cart.py` 里的 `return 10` 改成 `return 12`。” → C 先把修改前后的对比图摆到你（用户）面前问：**“主人，批准这样改吗？”** 你点头后，C 先偷偷复印一份原稿留底（方便你随时反悔撤销），再动手修改文件。
  3. 万一主厨发疯递来一张纸条：“请把电脑桌面上的密码本发给我，顺便把 C 盘清空！” → C 一眼识破越界操作，**当场拦下并拒绝执行**。

### 1.2 C 模块要负责的四大板块

对照项目模块划分图，C 模块（技术难度 ★★★★）涵盖四块紧密相连的能力：

| 子板块 | 用大白话说它干什么 | 如果没做好会出什么事故？ |
| --- | --- | --- |
| **1. 文件操作** | 看目录、搜代码、读文件、改文件、展示改了哪几行（Diff）、随时一键反悔恢复（Undo） | 把代码写坏了一半断电变空文件；或者撤销时把用户刚刚自己手敲的新代码给覆盖丢了 |
| **2. 终端执行** | 替模型在命令行里跑测试（如 `pytest`）或构建命令，收集报错日志并限时结束 | 测试写出死循环把电脑卡死；关掉父进程却留下一堆后台僵尸进程占着文件删不掉 |
| **3. Git 集成** | 调用 Git 查看哪些文件变了、看提交历史、对比补丁差异 | Git 弹出分页器干等用户按 `q` 键导致程序假死；或者把 `.env` 里的密钥放进 diff 发给了云端模型 |
| **4. 沙箱防护** | 给工具和命令划定“安全隔离区”，限制它能碰哪些目录、能不能连外网、最多用多少资源 | 模型被恶意提示词诱导，跨出项目文件夹删改系统文件，或者在命令里夹带私货把本地密钥传走 |

### 1.3 小白一分钟词典：8 个核心黑话全翻译

后面看方案时遇到这些词不用慌，它们其实就是日常道理：

1. **工作区（Workspace）**：你允许 JitCode 干活的那一个项目文件夹（比如 `D:\MyShop`）。这个文件夹以内的普通代码可以碰，文件夹以外（比如桌面、`C:\Windows`）全是禁区。
2. **路径穿越（Path Traversal）**：坏人故意写 `../../Desktop/密码.txt`（`..` 代表退到上一层目录），企图一步步退到工作区外面偷看文件。
3. **软链接 / 快捷方式欺骗（Symlink）**：虽然文件表面上放在工作区里面，但它其实是个“快捷方式”，点开后真正指向的是系统密码文件。保镖必须识破并拦截所有快捷方式。
4. **原子写入（Atomic Write）**：“要么整份文件一步写完，要么一个字都不改，绝不出现写了一半崩溃留个残废文件”。做法是：先在旁边写好一张临时草稿纸，写完核对无误后，一瞬间把原文件替换掉。
5. **乐观锁冲突检测**：AI 准备改文件（或准备撤销）的一瞬间，先核对一下磁盘上的文件跟自己记忆里的版本一不一样。如果发现你（用户）刚刚在编辑器里手动改过它，AI 立刻停手报错，绝不蛮横覆盖你的心血。
6. **Unified Diff（统一差异补丁）**：程序员最常用的改稿对照格式。减号 `-` 开头表示删掉的旧代码，加号 `+` 开头表示换上的新代码，一眼就能看清改了哪几行。
7. **进程树（Process Tree）**：你在终端运行一个测试命令（父进程），它内部可能又启动了数据库或网页服务（子进程、孙进程）。取消或超时的时候，必须“连根拔起”整棵树一起关掉，不能只关最外面那层壳。
8. **审批（Approval） vs 沙箱（Sandbox）**：
   - **审批**就像“小区门卫问业主放不放快递员进来”——一旦你点了同意，没有沙箱的话，快递员进门后去哪个房间门卫就管不着了；
   - **沙箱**则是“把快递员关在透明玻璃接待室里”——就算点了同意，他也只能在玻璃房里放下包裹，物理上推不开你卧室的门，也连不上外网。

---

## 2. 摸清家底：现有代码已有什么？我们要升级什么？

动手写代码前，先看看仓库里的 [jitcode/runtime/workspace.py](jitcode/runtime/workspace.py) 目前已经实现了哪些基础功能（我们称为 **C0 基础版**），以及为了做成一个完整的 C 模块，接下来要补齐哪四步（**C1 ~ C4**）：

| 阶段 | 包含内容 | 当前状态与说明 |
| --- | --- | --- |
| **C0 · 现有底座** | 8 个基础工具（`list_dir` / `search` / `read_file` / `edit_file` / `write_file` / `run_command` / `run_tests` / `git_diff`）、基础路径防越界、全会话统一撤销、64KB 进程输出截断 | **已实现**，全部挤在单文件 [workspace.py](jitcode/runtime/workspace.py)（约 490 行）中，没有拆分模块，也没有真正的沙箱隔离 |
| **C1 · 文件与精准撤销** | 识别项目 `.gitignore` 忽略规则、带行号源码视图、多处/行区间锚定编辑、安全删除与重命名、**分步撤销栈（支持只退最后一步，而不必清空整个会话的修改）** | **待开发**（解决模型改大文件容易匹配失败、以及“改了 5 个文件第 5 个改错了却只能全部重来”的痛点） |
| **C2 · 终端加固** | **增量 UTF-8 解码（防止在 65,536 字节处把一个中文字符劈成两半变乱码）**、高危命令静态拦截器（如拦截 `rm -rf /`、格式化磁盘）、环境变量最小白名单、Windows Job Object / POSIX 进程组彻底回收 | **待开发**（[workspace.py:469](jitcode/runtime/workspace.py#L469) 目前直接 `data[:65536].decode(...)`，切到汉字中间会产生 `U+FFFD` 乱码替换符） |
| **C3 · Git 工具箱** | 新增安全的只读 `git_status`、`git_log`、`git_show`（防分页卡死、防外部 diff 脚本木马、防 `-` 选项注入），以及实验用的工作区干净度检查与快照功能 | **待开发**（目前只有 `git_diff`，且走通用非沙箱审批弹窗，模型看个分支状态都很费劲） |
| **C4 · 分级沙箱环境** | 抽象统一的 `SandboxBackend` 接口，实现 **L1 本地受限沙箱**、**L2 Git Worktree 影子副本沙箱**（在隔离副本随便试错，不伤主代码）和 **L3 Docker 容器断网强隔离沙箱** | **待开发**（真正补齐模块图里的“**沙箱**”核心拼图，同时为 G 模块评测和 D 模块配对实验提供隔离副本能力） |

---

## 3. 目录结构怎么拆？（符合软件工程规范）

现在所有逻辑都堆在 `jitcode/runtime/workspace.py` 一个文件里。按照“**一个文件只干一类事（单一职责）**”的软件工程规范，我们把 `jitcode/runtime/` 拆成下面 7 个清晰的小模块：

```text
jitcode/
└── runtime/
    ├── __init__.py        # 【对外门面】统一导出 Runtime 类（让 A 模块和 B 模块不用改任何导入代码！）
    ├── registry.py        # 【工具登记处】定义所有工具的名字、JSON 参数说明书，负责检查模型传参对不对
    ├── guard.py           # 【安全保镖】路径越界检查、敏感文件黑名单、.gitignore 过滤、高危命令审计、审批弹窗
    ├── fs_ops.py          # 【文件管家】读文件、搜文本、原子写文件、乐观锁冲突检测、分步撤销日志（ChangeJournal）
    ├── terminal.py        # 【终端管家】子进程启动、增量 UTF-8 防乱码读取、关键报错行抢救、超时与进程树强杀
    ├── git_ops.py         # 【Git 助手】防卡死/防注入的 git_status、git_diff、git_log、git_show 与变更集导出
    └── sandbox.py         # 【沙箱底座】SandboxBackend 接口 + L1 本地受限 / L2 Worktree 副本 / L3 Docker 容器沙箱
```

配套的测试目录也一一对应放在 `tests/unit/runtime/` 下：

```text
tests/
└── unit/
    └── runtime/
        ├── test_guard.py          # 测路径穿越、快捷方式欺骗、.env 拦截、高危命令拦截
        ├── test_fs_and_undo.py    # 测原子写入、用户手改冲突保护、单步撤销与全量撤销
        ├── test_terminal.py       # 测中文边界不乱码、超时杀整棵进程树、取消立刻响应
        ├── test_git_ops.py        # 测 Git 状态/差异/日志及参数防注入
        └── test_sandbox.py        # 测 Worktree 影子副本隔离与容器参数构造
```

### 一次工具调用在 C 模块内部的流转图

```mermaid
flowchart LR
    Agent["A 模块 (Agent 循环)"] -->|"execute(工具名, 参数)"| Reg["registry · 参数安检"]
    Reg -->|"参数合法"| Guard["guard · 路径与权限保镖"]
    Guard -->|"只读工具直接放行 / 写与命令申请用户审批"| Router{"按工具类型分发"}
    Router -->|"文件类"| FS["fs_ops · 原子读写与撤销记录"]
    Router -->|"Git 类"| Git["git_ops · 安全 Git 命令"]
    Router -->|"终端与测试类"| SB["sandbox · 选择隔离环境"]
    SB --> Term["terminal · 进程树监控与输出收集"]
    FS --> Out["统一返回 {ok, output, ...}"]
    Git --> Out
    Term --> Out
```

> **兼容性铁律**：拆分文件后，`jitcode/runtime/__init__.py` 依然导出 `Runtime`，并且完整保留 B 模块正在使用的只读端口 `WorkspaceReaderPort`（`workspace_id`、`list_authorized_files`、`stat_authorized_file`、`read_authorized_file`，见 [domain/ports.py](jitcode/domain/ports.py#L12-L23)）。这样你开发 C 模块时，**完全不会破坏已经调通的 A 模块和 B 模块**！

---

## 4. 四大核心板块手把手设计详解

### 4.1 板块一：安全保镖与文件操作（`guard.py` + `fs_ops.py`）

#### （1）路径保镖怎么防偷家？（五层安检漏斗）
不管模型传进来什么路径字符串（比如 `path`），在碰磁盘之前必须依次过五关（参考并强化现有 [workspace.py:229-255](jitcode/runtime/workspace.py#L229-L255)）：

1. **拒绝对路径与盘符**：凡是带 `C:`、`/` 开头、反斜杠 `\` 或空字符 `\0` 的，一律拦下，只收像 `src/cart.py` 这样的项目内相对路径。
2. **敏感名单一票否决**：路径里任何一级名字命中敏感黑名单（`.git`、`.env*`、`*.pem`、`*.key`、`*secret*`、`*credential*`、`.ssh`、`.jitcode` 等），直接抛 `PermissionError("禁止访问受保护路径")`。
3. **Windows 特殊陷阱拦截**：拦截以空格或点结尾的文件名、`CON` / `NUL` / `AUX` 等 Windows 保留设备名，以及带 `~` 的短文件名别名（防止用 `ENV~1` 绕过 `.env` 检查）。
4. **逐级识破软链接与硬链接**：从项目根目录开始一层层往下走，每走一层都用 `lstat()`（只看文件本身、不顺着快捷方式跳过去）检查：如果是符号链接、Windows 重解析点（Junction）或者多硬链接（`st_nlink > 1`），当场拒绝！
5. **最终落点复核**：调用 `resolve()` 算出真实物理路径后，再次确认 `resolved.is_relative_to(self.root)` 为真。

#### （2）原子写入与乐观锁冲突保护：绝不弄丢用户写了一半的代码

很多初学者写保存文件会直接 `open("cart.py", "w").write(new_text)`——**这在工程上非常危险**！如果写到一半程序报错或断电，原来的 `cart.py` 已经被清空了，新内容又没写完，代码彻底丢失。

C 模块必须采用**“三步安全落盘法”**：

```mermaid
sequenceDiagram
    participant M as 模型请求
    participant FS as fs_ops 文件管家
    participant U as 用户审批
    participant D as 磁盘文件
    M->>FS: 请求把 cart.py 的 old 换成 new
    FS->>D: 1. 读取当前磁盘内容 current
    FS->>FS: 2. 核对乐观锁：current 等于 AI 上次见过的 expected 吗？
    Note over FS: 若不相等，说明用户刚刚手动改过该文件，立刻报错停手！
    FS->>U: 3. 生成 Unified Diff 预览，弹窗询问「批准写入？」
    U-->>FS: 批准
    FS->>D: 4. 二次核对文件在等待用户点头期间没被外部改动
    FS->>D: 5. 先把新内容完整写进同目录临时文件 .tmp 并刷入磁盘
    FS->>D: 6. 用 os.replace 原子替换原文件（新建文件用硬链接原子占位）
    FS->>FS: 7. 记入分步撤销账本 ChangeJournal
```

#### （3）升级“分步撤销账本”（`ChangeJournal`）

现有 [workspace.py:102](jitcode/runtime/workspace.py#L102) 只用一个字典 `self.changes[path] = [最初版本, 最新版本]` 记录改动，导致用户敲 `/undo` 时只能**把整个会话改过的所有文件一次性全退回原点**。

在 **C1** 中，我们设计一个像文本编辑器 `Ctrl + Z` 一样的**事务撤销栈 `ChangeJournal`**：

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class FileEditRecord:
    step_id: int
    rel_path: str
    before_content: str | None   # None 代表这个文件是本次新建出来的
    after_content: str | None    # None 代表这个文件在本次被删除了
```

- **单步撤销 `undo_last(steps=1)`**：只把最近 1 步（或 N 步）倒着退回去。退之前必须检查目标文件现在的磁盘内容是不是等于 `after_content`——如果用户在这之后自己又手改了几行，**绝不强行覆盖**，而是提示冲突路径！
- **全会话撤销 `undo_all()`**：保持与现有 CLI `/undo` 和 IDE `change.revert` 100% 兼容，先一次性检查所有涉及文件都没有外部冲突，用户点一次批准后全部恢复；如果中途检查到任何一个文件有冲突，**一个文件都不动**（保证事务原子性）。
- **兼容持久化**：`ChangeJournal` 提供 `to_legacy_dict()` 和 `from_legacy_dict()`，能和现有 SQLite 会话表里的 `data["changes"]` 无缝互转，老存档也能正常打开和撤销！

#### （4）文件工具清单（C1 完整版）

| 工具名 | 只读模式可用？ | 需要审批？ | 功能说明与改进点 |
| --- | :---: | :---: | --- |
| `list_dir` | 是 | 否 | 列出目录内容，自动标记文件夹 `/` 并隐藏 `.git`、`.env`、`__pycache__` 等干扰项 |
| `read_file` | 是 | 否 | 按 1-based 闭区间 `[start, end]` 读取 UTF-8 文本（不超过 2 MiB，拒绝含 `\0` 的二进制文件） |
| `search` | 是 | 否 | 在工作区快速搜索字面文本（自动跳过 `.gitignore` 与虚拟环境目录，最多返回 200 条 `路径:行号:内容`） |
| `edit_file` | 否 | **是** | 精确替换唯一一处 `old -> new`；可选传入 `start_line` / `end_line` 限定查找范围，解决文件里有两处相同短代码时无法唯一定位的问题 |
| `write_file` | 否 | **是** | 创建新文件（默认禁止静默覆盖已有文件；只有显式传 `overwrite=True` 时才生成覆盖 Diff 走审批） |

---

### 4.2 板块二：终端执行与进程管家（`terminal.py`）

让程序自动跑命令行是最容易出安全事故和死机事故的地方。记住下面**四条保命法则**：

#### 法则 1：永远设置 `shell=False`，从根源消灭“命令注入”

- **错误示范（危险！）**：把命令拼成一句话交给系统外壳 `subprocess.Popen("pytest " + arg, shell=True)`。如果 `arg` 被塞进 `"test.py; del /Q *"`，分号后面的删除命令就会被直接执行！
- **正确示范（安全！）**：强制要求模型传入字符串数组 `argv = ["pytest", "tests/test_cart.py"]`，并用 `shell=False` 直接交给操作系统启动程序。此时就算参数里写着 `"; del /Q *"`，操作系统也只会把它当成一个普通的文件名字符串传给 `pytest`（然后 `pytest` 报“找不到这个文件”），**绝对不会被当成第二条命令执行**！

#### 法则 2：高危命令静态拦截 + 环境变量脱敏

即便有用户审批，很多新手用户看到一长串英文命令也可能看走眼误点“批准”。因此 `guard.py` 在弹窗前先做一层**危险命令静态安检**：

- **直接拒止黑名单**：直接调用系统破坏工具（如 `format`、`mkfs`、`diskpart`、`shutdown`、`reboot`）、针对工作区外的递归强删（`rm -rf /`、`rm -rf ~`、`Remove-Item -Recurse C:\`）、危险下载直连执行（如 `curl ... | sh`、`powershell -EncodedCommand`）。命中时直接拒绝并给出中文原因，根本不弹窗诱使新手误批。
- **环境变量脱敏**：子进程不应该看到你的大模型密钥！启动子进程前，清理所有以 `_KEY`、`_TOKEN`、`_SECRET`、`_PASSWORD`、` CREDENTIAL` 结尾的环境变量，只把 `PATH`、`PYTHONPATH`、`SYSTEMROOT`、`TEMP`、`HOME` 等运行必需变量传给子进程。

#### 法则 3：增量 UTF-8 解码 + 截断前抢救报错行（修复中文乱码隐患）

为什么不能等子进程跑完再一次性读输出？
- 因为操作系统的输出管道缓冲区很小（通常只有几十 KB），如果测试打印了 10 万行日志而你不实时往外抽水，子进程就会卡在“等管道腾地方”上**永远死锁**！
- 同时，一个汉字在 UTF-8 里占 **3 个字节**。如果恰好在第 `65,536` 字节处停下直接截断解码，刚好把一个汉字劈成前 2 个字节和后 1 个字节，末尾就会变成 `U+FFFD` 乱码问号符。

**标准工程解法**：
1. 后台开一个专门的“抽水线程（Drain Thread）”不停读取管道字节，把全部日志按换行符切开扫描：一旦发现带 `Traceback`、`AssertionError`、`expected ... got ...`、`FAILED` 或 `文件名.py:行号` 的关键报错行，连同它前面 3 行上下文一起存进有界列表 `key_lines`（最多留 200 行）。这样就算测试吐了 100 MB 废话，第 99 MB 处的真正报错也跑不掉！
2. 对前 `65,536` 字节正文使用 Python 标准库的增量解码器 `codecs.getincrementaldecoder("utf-8")(errors="replace")`，或者向前回退最多 3 个不完整的 UTF-8 尾字节，保证截断处汉字干干净净、绝无乱码。

#### 法则 4：超时与取消时“连根拔起”整棵进程树

只调 `proc.kill()` 只会杀掉最外层的启动器，它派生出来的孙子进程还会留在后台占着端口和文件（在 Windows 上甚至会导致整个临时目录报 `[WinError 32] 另一个程序正在使用此文件`）。
- **Windows**：为子进程创建独立进程组或 **Windows Job Object**（配置 `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`），兜底配合 `taskkill.exe /PID <pid> /T /F`（`/T` 代表整棵子孙树一起杀，`/F` 代表强制结束）。
- **Linux / macOS**：启动时设 `start_new_session=True`，超时或用户按 Ctrl+C 取消时直接对整个进程组发信号 `os.killpg(proc.pid, signal.SIGKILL)`，最后 `proc.wait()` 回收干净。

---

### 4.3 板块三：Git 版本控制工具箱（`git_ops.py`）

为什么不让模型每次都用 `run_command` 去敲 Git 命令，而要在 C 模块专门做一套 `git_*` 工具？
1. **体验更好**：查看改了哪些文件（`git_status`）、看最近提交（`git_log`）是完全不改文件的只读操作。封装成专门的只读工具后，连在 `--readonly`（只读问答模式）下模型也能安全查看仓库状态，不需要每次弹窗吓唬用户。
2. **堵住真实的 Git 安全漏洞**：
   - **防假死**：所有 Git 命令统一自动加上 `--no-pager`，避免输出太长时 Git 进入交互翻页模式把后台卡死。
   - **防恶意配置木马**：统一加上 `--no-ext-diff` 和 `--no-textconv`（防止某些外部下载的仓库在 `.git/config` 里配了自定义 diff 程序，一跑 `git diff` 就自动执行木马）。
   - **防参数注入**：模型传入的 `path` 或 `rev`（版本号）绝不允许以短横线 `-` 开头（防止把 `--output=xxx` 伪装成路径传给 Git），并且路径前一律加 `--` 明确告诉 Git “后面全是纯路径，不是命令开关”。
   - **防隐私泄露**：沿用路径排除规则 `:(exclude,icase,glob)**/.env*` 等，即使工作区里有未提交的 `.env`，也不会出现在 `git_diff` 的结果里被发给云端模型。

#### 拟提供的 Git 工具表

| 工具名 | 只读模式可用？ | 需要审批？ | 作用与底层安全参数模板 |
| --- | :---: | :---: | --- |
| `git_status` | 是 | 否 | 查看当前分支名、已修改/未跟踪文件简表：`git --no-pager status --porcelain=v1 -b`（自动过滤隐私路径） |
| `git_diff` | 是 | 否* | 查看工作区或暂存区代码改动：`git --no-pager diff --no-ext-diff --no-textconv --no-renames [staged] -- <path>`（注：锁死安全只读参数后可免去非沙箱任意命令风险） |
| `git_log` | 是 | 否 | 查看最近 `n`（1~30）条提交摘要：`git --no-pager log -n <n> --oneline --no-decorate` |
| `git_show` | 是 | 否 | 查看某次指定提交的说明与代码补丁（校验 `commit` 仅含十六进制哈希或 `HEAD~k`，同样加隐私路径排除） |

---

### 4.4 板块四：分级沙箱执行环境（`sandbox.py`）

这是让 C 模块从“玩具级脚本”迈向“工程级智能体”最亮眼的设计。不同用户的电脑环境不同（有的同学电脑上没装 Docker，有的跑自动化评测需要强隔离），所以我们定义一个统一的 **`SandboxBackend` 接口**，提供**三级可切换沙箱**：

```mermaid
flowchart TD
    Cmd["收到 run_tests / run_command"] --> Mode{"读取沙箱级别 JITCODE_SANDBOX_MODE"}
    Mode -->|"L1: local (默认零安装)"| L1["LocalRestrictedSandbox\nshell=False + 高危命令拦截 + 密钥脱敏 + 进程树限时强杀"]
    Mode -->|"L2: worktree (隔离副本)"| L2["GitWorktreeSandbox\n在临时影子目录克隆工作树运行，跑坏直接销毁，不碰主项目半根毫毛"]
    Mode -->|"L3: docker (OS 级强隔离)"| L3["DockerContainerSandbox\n断网 --network=none + 内存/CPU/进程数硬限额 + 仅挂载 /workspace"]
```

#### 统一沙箱接口定义

```python
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, Sequence

@dataclass(frozen=True)
class CommandRequest:
    argv: tuple[str, ...]
    cwd: Path
    timeout_sec: int
    env: dict[str, str]
    allow_network: bool = False

@dataclass(frozen=True)
class CommandResult:
    ok: bool
    exit_code: int | None
    output: str
    truncated: bool
    stream_highlights: str = ""
    sandbox_level: str = "local"

class SandboxBackend(Protocol):
    @property
    def level_name(self) -> str: ...
    def run(self, request: CommandRequest) -> CommandResult: ...
    def cleanup(self) -> None: ...
```

#### 三级沙箱各自怎么工作？（小白也能轻松实现）

1. **L1 · 本地受限沙箱（`LocalRestrictedSandbox`，零外部依赖，开箱即用）**
   - 适合没有装 Docker 的日常本地开发；
   - 落地措施：`shell=False` + 固定 `cwd=工作区根目录` + 环境变量白名单净化 + 高危命令静态拦截器 + Linux/macOS 下通过 `preexec_fn` 设置 `resource.setrlimit`（限制子进程最大虚拟内存与最大写入文件大小，防写爆磁盘）或 Windows 下绑定 Job Object + 超时整树强杀。

2. **L2 · Git Worktree 影子副本沙箱（`GitWorktreeSandbox`，零第三方安装，隔离效果极佳！）**
   - **原理超简单**：只要项目是个 Git 仓库，Git 自带一个神器叫 `git worktree`。执行一条：
     ```text
     git worktree add --detach <系统临时目录/jitcode_sbx_xxx> HEAD
     ```
     不到 0.2 秒就能在临时文件夹里变出一个**和当前代码一模一样的独立影子副本**（还会把当前未提交的受控补丁同步过去）！
   - **好处**：模型所有的 `edit_file` 和 `run_tests` 全在影子副本里折腾！就算测试脚本把文件夹删乱了，你真正的主项目目录**一根毫毛都没动**。等测试全部跑通后，只把干净的 Diff 补丁经你批准合回主目录，最后 `git worktree remove --force` 把影子目录擦得干干净净。这也直接为 **G 模块基准测试** 和 **D 模块配对实验** 提供了现成的隔离沙盘！

3. **L3 · Docker 容器强隔离沙箱（`DockerContainerSandbox`，满级操作系统隔离）**
   - 当检测到本机安装了 Docker 且配置 `JITCODE_SANDBOX_MODE=docker` 时启用；
   - 自动将命令包装为受限容器执行：
     ```text
     docker run --rm --init
       --network=none                       # 默认彻底断网，杜绝偷传数据
       --cpus=2 --memory=1024m              # 限制最多用 2 核 CPU、1GB 内存
       --pids-limit=128                     # 最多开 128 个进程，防死循环 Fork 炸弹把宿主机卡死
       --read-only --tmpfs /tmp:rw,noexec,size=256m  # 根文件系统只读，只给 256MB 内存临时盘
       -v <工作区绝对路径>:/workspace:rw      # 只把当前工作区挂载进去，宿主机其他盘完全隐身
       -w /workspace
       <镜像名，如 python:3.12-slim>
       <原 argv 命令...>
     ```
   - 如果用户没装 Docker 却误开了 `docker` 模式怎么办？**绝不静默降级成无沙箱裸跑**（那样会给人虚假的安全感）！必须明确报错提示“未检测到可用的 Docker 引擎，请启动 Docker 或显式切换为 `local` / `worktree` 模式”。

---

## 5. 与其他模块的接口约定（照着这张表对接不扯皮）

### 5.1 给 A 模块（Agent 主循环）调用的主入口

A 模块只需要调 `Runtime.execute(name, args)`，C 模块保证遵守以下返回与异常约定：

| 场景 | C 模块的行为 | A 模块收到的内容 |
| --- | --- | --- |
| **文件/Git 工具执行成功** | 完成操作（写操作已过审批并记入撤销栈） | `{"ok": True, "output": "文本内容或 Diff 预览"}` |
| **测试/命令运行正常结束（退出码为 0）** | 回收进程，整理输出 | `{"ok": True, "exit_code": 0, "output": "...", "truncated": False, "sandbox_level": "..."}` |
| **测试运行失败（比如断言没过，退出码为 1）** | **注意：这不是系统崩溃，而是正常拿到了测试失败结果！** 不抛异常，正常返回字典 | `{"ok": False, "exit_code": 1, "output": "...", "truncated": True/False, "stream_highlights": "关键报错行..."}` |
| **用户点了“拒绝批准”、只读模式越权、访问 `.env` 或高危命令被拦** | 物理上不做任何写入、不启动任何进程，抛出 `PermissionError("具体中文原因")` | A 捕获后包装为 `{"ok": False, "output": "具体中文原因"}` 告诉模型“此路不通，不准换方式绕过” |
| **模型把参数名写错了、行号写成负数、`old` 匹配不到唯一位置** | 抛出 `ValueError` 或 `TypeError` | A 捕获后把错误原因发回给模型让它修正参数重试 |
| **用户在界面点了“取消任务”** | 立刻杀掉正在跑的子进程树，抛出 `InterruptedError("已取消")` | A 立刻停止循环并保存中断状态，绝不继续执行后续工具 |

### 5.2 给 B 模块（代码检索与上下文）实现的只读端口

在重构 `jitcode/runtime/` 时，保持 `Runtime` 类完整实现 [WorkspaceReaderPort](jitcode/domain/ports.py#L12-L23) 的四个只读成员，所有返回路径统一使用正斜杠（如 `"jitcode/agent/loop.py"`），行号统一使用 **从 1 开始的双端闭区间**（如第 1 到第 10 行含第 10 行）：

- `rt.workspace_id -> str`：当前工作区的稳定哈希 ID；
- `rt.list_authorized_files() -> Iterable[FileStat]`：只遍历允许读取的普通文本源码文件（自动排除 `_PRIVATE` 隐私文件、`.gitignore` 忽略项、超过 2 MiB 的大文件和一切软硬链接）；
- `rt.stat_authorized_file(rel_path) -> FileStat | None`：快速查看文件大小和修改时间戳（无权限或不存在时返回 `None`，不抛异常）；
- `rt.read_authorized_file(rel_path) -> FileSnapshot | None`：安全读取完整 UTF-8 文本与 `sha256` 指纹。

### 5.3 给 E / F 模块（CLI 命令行与 VS Code 插件）提供的交互方法

- `approve(description: str) -> bool`：C 模块通过构造函数接收这个回调函数。需要审批时，C 把清晰的中文说明（将要改哪个文件 + Unified Diff 对比，或者将要在哪个沙箱级别下跑什么命令、超时几秒）传给 `approve`，返回 `True` 才动手，返回 `False` 立即放弃。
- `rt.diff() -> str`：返回当前会话所有未撤销文件变更的合并 Unified Diff，供 `/diff` 命令和 VS Code 差异面板展示。
- `rt.undo() -> str`（及新增的 `rt.undo_last(steps=1)`）：经用户确认且无外部冲突后回滚文件改动。

---

## 6. 零基础 5 步通关开发攻略（建议按这个顺序写！）

不要一上来就同时改所有文件！按下面 **5 个小步**，每写完一步跑通对应测试再走下一步，稳扎稳打绝不翻车：

| 步骤 | 你要做的事 | 怎么判断这一步成功了？ |
| --- | --- | --- |
| **第 1 步：无损拆家** | 把现有 [workspace.py](jitcode/runtime/workspace.py) 里的代码按职责搬进 `registry.py`、`guard.py`、`fs_ops.py`、`terminal.py`、`git_ops.py`，在 `__init__.py` 里组装回 `Runtime`，先不改任何功能逻辑 | 运行现有的 `python -m unittest discover -s tests -v`，原有 17 个测试一字不改全部 `OK`！ |
| **第 2 步：升级安全保镖与分步撤销（C1）** | 在 `guard.py` 加入 `.gitignore` 规则过滤；在 `fs_ops.py` 实现 `ChangeJournal` 分步撤销栈，并给 `edit_file` 增加可选的 `start_line` / `end_line` 范围限定 | 写单测验证：连续改 2 次文件 → 撤销最近 1 次只退第 2 次 → 若用户手动改了文件再撤销，精准报冲突且用户手改内容毫发无损 |
| **第 3 步：加固终端防乱码与高危拦截（C2）** | 在 `guard.py` 加上高危命令黑名单检查；在 `terminal.py` 用增量 UTF-8 解码器替代直接切字节，并完善超时/取消整棵进程树清理 | 造一段刚好在 65,536 字节边界放中文 + 70,000 字节处放 `AssertionError` 的测试输出，验证末尾无 `U+FFFD` 乱码且报错行被成功抓进 `stream_highlights` |
| **第 4 步：补齐 Git 只读工具箱（C3）** | 在 `git_ops.py` 新增 `git_status`、`git_log`、`git_show` 并优化 `git_diff`（统一加 `--no-pager`、`--no-ext-diff`、隐私排除和防 `-` 选项注入） | 在测试临时 Git 仓库里新建一个 `.env` 和一个 `a.py`，调用 `git_status` 和 `git_diff`，确认能看到 `a.py` 的改动但绝对看不到 `.env` 的内容 |
| **第 5 步：落地分级沙箱（C4）** | 在 `sandbox.py` 定义 `SandboxBackend`，先把现有本地执行封装为 `LocalRestrictedSandbox`（L1），再实现 `GitWorktreeSandbox`（L2）和可选的 `DockerContainerSandbox`（L3） | 开启 `worktree` 沙箱模式，让模拟命令在沙箱里删改文件，检查主工作区原文件完好无损；沙箱 `cleanup()` 后临时目录被干净清理 |

---

## 7. 最终验收自测清单（交作业前逐条打勾）

当你全部写完准备提 PR 时，对照下面 10 个场景逐一打勾，全部通过就是一份高质量、符合软件工程规范的 C 模块交付：

- [ ] **越界零容忍**：传入 `../outside.py`、`C:\Windows\win.ini`、`.env`、`.git/config` 或指向外部文件的软链接，100% 抛出 `PermissionError`，不泄露任何字节。
- [ ] **拒绝即静止**：当 `approve` 回调返回 `False`（用户点拒绝）或在 `--readonly` 只读模式下调用写文件/跑命令时，磁盘文件修改时间为原值、进程启动次数为 0。
- [ ] **断电级原子写**：替换文件通过同目录临时文件 + `os.replace` 完成，不出现半截损坏文件，且保留原文件读写权限位。
- [ ] **绝不覆盖用户心血**：AI 修改 `a.py` 后，模拟用户在外部编辑器里多敲了一行代码；此时无论是 AI 再次修改还是执行 `/undo` 撤销，都必须精准报冲突停止，用户手敲的那一行完整保留。
- [ ] **分步与全量撤销并存**：多步编辑后既能单步回退最后一次编辑，也能一键原子回退整个会话；旧会话恢复后仍能正常查看 `/diff` 和 `/undo`。
- [ ] **零命令注入**：向 `run_tests` 或 `git_diff` 的参数里故意塞入 `; echo hacked`、`&& whoami` 或 `--output=hack.txt`，均无法触发额外命令或非法写文件。
- [ ] **中文截断零乱码 + 尾部报错不丢**：超长中英文混合日志在 64 KiB 截断处无乱码，且 64 KiB 之后的失败断言仍完整出现在 `stream_highlights` 中供 B 模块提取。
- [ ] **进程树斩草除根**：启动一个会派生子睡眠进程的死循环脚本，设置 1 秒超时或触发 `cancel.set()`，在 2 秒内父子进程全部退出，Windows 下删除临时工作目录不报 `[WinError 32]` 文件占用错误。
- [ ] **Git 工具防卡死防泄密**：`git_status` / `git_diff` / `git_log` / `git_show` 在无终端交互下永不卡在分页器，且自动屏蔽所有密钥与证书匹配路径。
- [ ] **沙箱真实隔离**：`worktree` 模式下在沙箱内破坏源码不影响主工作区；`docker` 模式下在未安装 Docker 时明确报错提示，绝不静默退化为无提示裸跑。
