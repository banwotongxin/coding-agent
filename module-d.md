# JitCode D 模块技术方案：JitRL 强化学习与经验记忆（零基础也能看懂的开发指南）

> **一句话看懂 D 模块**：普通大模型就像“记性被冻住的实习生”，今天踩过的坑明天还会原样再踩一遍；而用传统强化学习去重新训练大模型，不仅要烧掉几万块显卡费，还容易把模型原本写代码的能力训傻。**D 模块（JitRL 强化学习与记忆）就是 JitCode 随身携带的“智能错题本 + 决策老参谋”**——**不改大模型一个参数（免训练）**，通过检索历史修 Bug 的成败经验、科学计算每一步功过奖惩，在模型每次出招前**即时（Just-in-Time）**递上避坑提示、重排只读探测顺序、优选上下文拼装策略，让智能体在同一项目里越用越聪明！

---

## 1. 零基础导读：D 模块到底在做什么？

### 1.1 一个生活比喻：不换脑子的主厨，加上一本“智能错题本”

延续咱们项目里的厨房比喻，先把 **A、B、C、D 四个模块**串成一个完整的故事：

- **大模型** 是远在云端的顶级主厨，厨艺高超，但有个致命毛病——**每次挂断电话就失忆**。上次在你家厨房做菜时，因为没看《运费规则表》直接算账被退菜，今天再来做菜，他还是会犯一模一样的错。
- **A 模块（智能体核心）** 是现场“总领班”，催着主厨一步步干活（先尝味道 → 改配方 → 再复测）。
- **B 模块（大模型与代码上下文）** 是“传话秘书”，因为电话屏幕（上下文窗口）太小，秘书得挑出最关键的菜谱和报错信息发给主厨。
- **C 模块（工具与安全环境）** 是“厨房管家兼保安”，负责替主厨查菜谱、改代码、跑测试，凡是动刀动火的操作都要先问你（用户）批不批准。
- **D 模块（JitRL 强化学习与记忆）就是站在领班和秘书身边的“经验老参谋”**，手里捧着一本专门为你这个项目定制的**《历史错题与功劳簿》**：
  1. **出招前翻旧账（经验检索）**：新任务一来，老参谋立刻翻本子：“咦！前天修过一个几乎一样的结算报错！当时先瞎搜了半天文档没用，后来先跑测试再读实现文件一下就修好了。”
  2. **任务完算功过（奖励机制）**：任务结束后，老参谋复盘每一步：“最后测试全过，大功一件！第 1 步跑测试抓出报错有功（+分），第 2 步精准读文件有功（+分），但中间连续 3 次重复读同一个文件纯属浪费时间（-分）！”
  3. **关键处微调出招（决策优化）**：
     - 给领班 **A** 递一句小抄（`hints`）：“相似任务经验：优先查报错关联源码，谨慎重复全库盲搜。”
     - 当主厨一口气想同时查 3 份资料时，帮领班 **A** 排个先后顺序（`rank`）：“先把最可能藏着 Bug 的那份文件排第一！”
     - 当电话屏幕塞不下所有代码时，帮秘书 **B** 选排版方案（`ContextStrategyPort`）：“别按默认顺序塞了，历史实验证明这种报错用‘报错位置优先（`error_first`）’排版成功率更高！”

> **最核心的安全底线**：老参谋（D 模块）**只有“建议权”和“只读排队权”，绝没有“动手权”**！它不能替主厨改文件，不能偷偷改命令参数，更不能绕过保安（C 模块）的权限检查和你的审批弹窗。

---

### 1.2 对照项目分工图：D 模块的三大核心板块

对照项目分工总览表，**D 模块（JitRL 强化学习与记忆，技术难度 ★★★★★）** 拆解为环环相扣的三大职责：

| 子板块 | 用大白话说它干什么 | 如果没做好会出什么问题？ |
| --- | --- | --- |
| **1. 经验检索（记忆怎么存、怎么找）** | 把每次修 Bug 的“任务特征 + 当前报错状态 + 最近走过的步骤”脱敏压缩成指纹存进数据库；新任务来时快速找出最像的历史案例 | 存了明文代码导致隐私泄露；或者相似度算错了（比如把两个“啥也没干的空状态”算成 100% 相似），乱认亲戚瞎指挥 |
| **2. 奖励机制（每一步怎么算分）** | 任务做完（或失败中断）后，给刚刚走过的每一步打分：哪步是破局功臣？哪步是无效绕弯？有没有修好旧 Bug 却搞坏新功能（回归）？ | “吃大锅饭”——只要最后蒙对了，前面 20 步瞎逛全给满分；或者把“跑测试正常发现 Bug”错当成“工具执行失败”扣分，吓得 AI 不敢跑测试 |
| **3. 决策优化（怎么安全地帮 AI 变聪明）** | 根据历史得分算出每个候选动作的“优势分（Advantage）”，在**动作层**生成提示与只读重排，在**上下文层**优选拼装策略，并记录每次干预的理由 | 经验样本太少就盲目改策略导致越学越蠢（负迁移）；没记干预原因导致没法做消融实验证明 D 模块真的有用；或者提示词拼接不当引发注入风险 |

---

### 1.3 小白两分钟词典：10 个强化学习与 JitRL 黑话全翻译

看到“强化学习（RL）”五个字千万别怕！咱们不做复杂的神经网络求导，用到的全是最直观的数学常识。先把这 10 个词看懂，后面全是一马平川：

1. **传统 RL vs JitRL（Just-in-Time Reinforcement Learning，即时强化学习）**：
   - **传统 RL** 像“回炉重造大脑”——收集几万条数据，花大价钱用 GPU 修改大模型内部的几十亿个参数权重。
   - **JitRL** 像“开卷考试带错题本”——大模型本身的参数冻结不动（**免训练 Training-Free**），而是在做题的这一秒（**测试时 Test-Time**），临时检索外部记忆库来估算每个动作的好坏，直接调整外部提示、候选动作排序或策略选择。既省钱，又永远不会把模型训坏！
2. **回合 / 轨迹（Episode / Trajectory）**：用户交办一次任务，AI 从第 1 步调用工具开始，直到最后修好代码交卷（或失败停下）的**完整全过程**，就叫一个 Episode（一局游戏），中间走过的步骤串起来叫 Trajectory（轨迹）。
3. **状态（State, $s$）与动作（Action, $a$）**：
   - **状态 $s$**：AI 此刻看到的局面（比如：任务要求修购物车、刚刚跑测试报了 `AssertionError`、剩余 Token 预算还有 65%）。
   - **动作 $a$**：AI 在这个局面下准备出的招（比如：调用 `read_file` 读报错文件，或者选用 `error_first` 策略拼装上下文）。
4. **奖励（Reward, $r$）**：这一步干得好不好，系统发给它的“小红花”（正数，如 `+0.8`）或“黄牌罚分”（负数，如 `-0.6`）。
5. **信用分配（Credit Assignment，拒绝大锅饭）**：一局足球赛赢了，不能给站在场边发呆的替补和进球的射手发一样的奖金。把整局任务的成败公平地分摊到每一步动作上，就叫信用分配。
6. **时间折扣（Discount Factor, $\gamma$）**：越靠近最终“修好测试”那一刻的关键步骤，含金量越明确；越往前的早期步骤变数越大。所以我们乘上一个像 $0.9$ 这样的折扣系数（倒数第 1 步乘 $1$，倒数第 2 步乘 $0.9$，倒数第 3 步乘 $0.81$……），这会自动惩罚绕远路的行为——**步数拖得越长，早期步骤分到的奖励就越少**！
7. **基线（Baseline, $b$）与优势（Advantage, $A$）**：
   - 考 80 分算厉害吗？如果全班平均分（**基线 $b$**）是 60 分，那你的**优势 $A = 80 - 60 = +20$**，非常厉害！如果卷子太简单全班平均 95 分，那你考 80 分优势是 **$-15$**，其实拖了后腿。
   - **JitRL 只推荐“优势分明显大于 0”的动作**，即比历史平均水平明显更好的招数。
8. **特征哈希脱敏（Keyed Hash / BLAKE2b）**：为了不把你电脑里的商业源码和密钥明文存进经验数据库，我们用一把项目专属钥匙，把单词如 `checkout_total` 变成一串不可逆的乱码指纹 `a94f1c8b20...`。相同的词指纹永远一样（能算相似度），但谁也无法从指纹反推出原代码！
9. **Jaccard 相似度（交并比）**：衡量两个购物篮有多像。篮子 A 有 `{苹果, 香蕉, 梨}`，篮子 B 有 `{香蕉, 梨, 西瓜}`，两边共有的是 2 样（交集），合起来一共 4 样（并集），相似度就是 $2 \div 4 = 0.5$（50%）。**特别注意**：如果两个篮子都是空的 `{}`，说明啥信息都没有，绝不能算成“100% 相似”！
10. **消融实验（Ablation Study）**：怎么向老师或评委证明你写的 D 模块真的有用，而不是心理作用？把代码、模型、题目全部锁死，跑一遍**默认开启 D 模块**，再跑一遍**加上 `--no-memory` 关掉 D 模块**，对比两边的成功率和步数——这就叫对照/消融实验。

---

## 2. 摸清家底：现有代码有什么？哪 5 个痛点必须升级？

动手写代码前，先打开咱们仓库里的 [jitcode/learning/](file:///d:/JitRL/jitcode/learning/) 目录看看前人已经搭好了什么底座（**D0 现有版**），以及为什么它还不够完善。

目前仓库里已经有两个核心文件：
- [jitcode/learning/action_memory.py](file:///d:/JitRL/jitcode/learning/action_memory.py)（186 行）：实现了最基础的动作经验表 `experience`，提供 `hints()`、`rank()`、`learn()` 三个方法（同时通过 [jitcode/memory.py](file:///d:/JitRL/jitcode/memory.py) 向后兼容导出 `Store`）。
- [jitcode/learning/context_bandit.py](file:///d:/JitRL/jitcode/learning/context_bandit.py)（439 行）：实现了 B 模块预留接口 `ContextStrategyPort` 的学习插件 `LearnedContextStrategy` 和配对实验表 `ContextExperimentStore`。

### 2.1 现有代码的 5 个真实工程痛点（小白也能一眼看出的 Bug！）

仔细阅读现有 [action_memory.py](file:///d:/JitRL/jitcode/learning/action_memory.py) 和 [agent/loop.py](file:///d:/JitRL/jitcode/agent/loop.py)，你会发现 5 个非常典型、写进技术方案和答辩报告里极有说服力的真实问题：

1. **痛点一：“两个空篮子算 100% 相似”的假匹配 Bug**
   - 看 [action_memory.py:76-84](file:///d:/JitRL/jitcode/learning/action_memory.py#L76-L84)：当 `left` 和 `right` 都是空集合时，`_similarity` 竟然返回 `1.0`；当轨迹列表都为空时，`_trajectory` 也返回 `1.0`！
   - **后果**：每个新任务刚启动的第 1 轮，`history` 都是空的（状态为空、轨迹为空）。于是当前任务和数据库里所有历史任务的第 1 步在“状态（权重 0.25）”和“轨迹（权重 0.25）”上**白拿 0.50 的满分**！只要任务描述稍微撞几个常见词，总分就轻松冲过 `0.75` 门槛，导致第 1 步经常胡乱匹配到不相干的历史经验。
2. **痛点二：“大锅饭奖惩 + 错怪体检医生”**
   - 看 [action_memory.py:58](file:///d:/JitRL/jitcode/learning/action_memory.py#L58)：`reward = 0.7 * (1 if verified else -1) + 0.3 * (1 if step["ok"] else -1)`。
   - **后果 A（错怪好人）**：当 AI 调用 `run_tests` 去跑测试抓 Bug 时，因为代码还没修好，测试断言失败返回 `exit_code=1, ok=False`。**跑测试抓出 Bug 明明是立了大功的“体检告警”**，现有公式却因为它 `ok=False` 给它扣分！要是这个任务最后没修完中断了，`run_tests` 直接领到 `-1.0` 最低分，下次系统居然会发提示劝大模型：**“谨慎使用 run_tests”**——这完全反了！
   - **后果 B（大锅饭）**：一个绕了 25 步弯路、中间反复读错同一个文件 5 次的任务，只要最后第 26 步修好通过了测试，前面那 5 次重复浪费 Token 的废操作全都拿到 `+1.0` 满分奖励！
3. **痛点三：“只认工具名，分不清读哪个文件”**
   - 看 [action_memory.py:64](file:///d:/JitRL/jitcode/learning/action_memory.py#L64) 和 [130](file:///d:/JitRL/jitcode/learning/action_memory.py#L130)：经验表里的 `action` 字段只存了工具名字（比如 `"read_file"`）。
   - **后果**：实际运行中，大模型最常见的并发只读请求是**同时调用 3 个 `read_file`**（比如同时读 `README.md`、`cart.py`、`tests/test_cart.py`）。此时 `rank()` 去查分，三个候选的名字全叫 `"read_file"`，得分一模一样，**重排彻底失效**！
4. **痛点四：“悄悄干预不留账，没法做实验复盘”**
   - 看 [README.md:27](file:///d:/JitRL/README.md#L27) 对 D 模块的首批交付要求：**“记录经验干预原因，支持策略对照”**。
   - **现状**：现在 `hints()` 和 `rank()` 到底有没有介入？匹配到了几条历史轨迹？为什么把 B 排到 A 前面？或者为什么放弃干预回退到默认顺序？代码里没有任何结构化审计记录，也没有细粒度策略开关（比如只开 `hints` 关 `rank`），G 模块做消融实验时只能看黑盒结果，看不到内部因果证据。
5. **痛点五：“经验库只进不出 + 缺少独立单测套件”**
   - `experience` 表没有容量上限、没有过期淘汰、也没有标记模型版本与特征版本；同时查看 `tests/unit/` 目录，B 模块（`llm`/`codebase`/`context`）和 C 模块（`runtime`）都有完整的单元测试目录，唯独 **`tests/unit/learning/` 还是空白**！

---

### 2.2 D 模块演进路线图（D0 → D4）

| 阶段 | 核心目标 | 当前状态与交付重点 |
| --- | --- | --- |
| **D0 · 现有底座** | 工具名级 `experience` 表、基础 `hints`/`rank`/`learn`、上下文多臂老虎机评估器 `ContextExperimentStore` | **已实现**（需保持对外 `Store` 接口与 `ContextStrategyPort` 100% 向后兼容） |
| **D1 · 精准经验检索与记忆治理** | 修复空集假相似 Bug；引入**细粒度动作签名**（`工具名:目标角色`，区分读测试/读报错源码/读文档/搜符号）；增加特征版本号与经验库滑动窗口淘汰（GC） | **本次核心开发**（解决“乱认亲戚”和“三个 `read_file` 分不出高下”的问题） |
| **D2 · 多维奖励与信用分配** | 区分“有效诊断失败（跑测试抓出 Bug）”与“真正调用错误”；加入时间折扣 $\gamma^k$、重复空转惩罚、越权/拒绝重罚与回归一票否决 | **本次核心开发**（彻底告别大锅饭，不再错怪 `run_tests`） |
| **D3 · 安全决策优化与防注入护栏** | 核加权优势估计（含平滑收缩基线与最小有效支撑量门控）；只读工具白名单稳定重排；受控枚举模板提示生成（防 Prompt 注入）；双层策略统一联动 | **本次核心开发**（确保“没把握绝不瞎改，有干预必安全可控”） |
| **D4 · 干预审计账本与消融对照支持** | 记录每次 `hints`/`rank`/`decide` 的结构化干预原因 `InterventionRecord`；提供 5 档策略对照模式与自动配对结果采集器；补齐 `tests/unit/learning/` 全套单测 | **本次核心开发**（直击 README 首批交付要求，无缝对接 G 模块评测） |

---

## 3. 目录结构怎么拆？（符合软件工程规范）

遵循与 B 模块、C 模块一致的**单一职责原则（SRP）**与**依赖倒置原则（DIP）**，我们在 `jitcode/learning/` 子包内将职责拆分为 6 个短小清晰的文件，同时保证外部原有的 `from jitcode.learning import Store` 和 `from jitcode.memory import Store` **一行代码都不用改**！

```text
jitcode/
├── memory.py                          # 【兼容门面】保留 5 行重导出，确保老代码导入不报错
└── learning/                          # 【D 模块主目录】JitRL 强化学习与经验记忆域
    ├── __init__.py                    # 统一对外导出 Store、策略类、配置与审计报告类型
    ├── features.py                    # 【特征与相似度】BLAKE2b 项目密钥脱敏、非空 Jaccard、细粒度动作签名提取
    ├── reward.py                      # 【奖励与信用分配】结果分 + 诊断分 + 时间折扣 + 重复空转惩罚计算器
    ├── action_memory.py               # 【动作级 JitRL】经验表平滑迁移、相似轨迹检索、优势估计、rank 重排、hints 提示与容量淘汰
    ├── context_bandit.py              # 【上下文级 JitRL】ContextStrategyPort 实现、配对实验评估、五重统计门控与配对采集器
    └── audit.py                       # 【审计与消融开关】LearningPolicy 配置（5 档对照模式）与 InterventionLog 干预原因账本
```

配套补齐目前仓库缺失的 `tests/unit/learning/` 单元测试目录：

```text
tests/
└── unit/
    └── learning/
        ├── __init__.py
        ├── test_features.py           # 测空集合返回 None、项目哈希隔离、动作角色标签识别
        ├── test_reward.py             # 测跑测试抓出 Bug 不被错罚、绕弯路时间衰减、重复读扣分
        ├── test_action_memory.py      # 测无匹配经验保留原顺序、同工具不同目标精准重排、只读安全边界、容量淘汰
        ├── test_context_bandit.py     # 测五重统计门控、新增回归一票回退 fixed、跨项目/跨模型硬隔离
        └── test_audit_and_ablation.py # 测干预原因完整记录、5 档消融开关（off / hints / rank / context / full）
```

### D 模块在整个系统中的协作数据流

```mermaid
flowchart TB
    subgraph AgentLoop["A 模块 · Agent 主循环"]
        StepStart["每轮决策前"]
        BatchRead["模型返回多个并发只读工具"]
        EpisodeEnd["任务结束 / 异常中断"]
    end

    subgraph BModule["B 模块 · 上下文构建器"]
        CtxBuild["ContextBuilder 计算必要区后生成 ContextState"]
    end

    subgraph DModule["D 模块 · JitRL 强化学习与记忆 (jitcode/learning)"]
        Policy["audit.py · 消融策略开关与干预审计账本"]
        Feat["features.py · 脱敏指纹与细粒度动作签名"]
        ActMem["action_memory.py · 动作经验检索与优势估计"]
        CtxBandit["context_bandit.py · 上下文策略老虎机"]
        Rew["reward.py · 多维奖励与时间折扣信用分配"]
        DB[("SQLite 经验库\nexperience 表 + context_* 表")]
    end

    StepStart -->|"1. 查询经验提示 hints()"| Policy
    Policy --> ActMem
    ActMem <-->|"检索相似轨迹"| DB
    ActMem -->|"返回受控提示 + 记录干预原因"| StepStart

    CtxBuild -->|"2. ContextStrategyPort.decide()"| CtxBandit
    CtxBandit <-->|"核对五重统计门控"| DB
    CtxBandit -->|"返回选材策略 (如 error_first / 回退 fixed)"| CtxBuild

    BatchRead -->|"3. 只读候选重排 rank()"| ActMem
    ActMem -->|"返回优化后只读顺序 + 记录重排依据"| BatchRead

    EpisodeEnd -->|"4. 提交执行轨迹 learn() & record_outcome()"| Rew
    Rew --> Feat
    Feat -->|"脱敏落库 + 容量淘汰 GC"| DB
```

**三条不可逾越的架构红线：**
1. **单向依赖，零副作用**：`jitcode/learning/` 只允许依赖公共内核 `jitcode/domain/`、`jitcode/storage/` 及 `jitcode/context/strategies.py` 的纯策略对象；**严禁导入 `jitcode/runtime/` 去直接读文件或跑命令**。
2. **共享数据库表边界清晰**：与 F 模块共享 `memory.sqlite3` 连接时，F 模块只管 `sessions` 表，D 模块只管 `experience` 与 `learning_interventions` 表（上下文实验数据独立存于 `context_learning.sqlite3`），建表升级一律使用向后兼容的幂等迁移（`CREATE TABLE IF NOT EXISTS` + 列检查 `ALTER TABLE`），绝不破坏队友已有存档。
3. **关闭即隐身**：当用户传入 `--no-memory`（即 `Agent(..., learning=False)`）或配置 `JITCODE_LEARNING_POLICY=off` 时，D 模块**不读取任何历史经验、不改动任何顺序、不写入任何新经验**，确保对照实验基线 100% 纯净。

---

## 4. 三大核心板块手把手设计详解

### 4.1 板块一：经验检索与脱敏记忆库（`features.py` + `action_memory.py`）

#### （1）隐私第一：怎么在不存半句源码的前提下记住经验？

如果经验库直接把用户的提示词 `"把 alipay_secret_key = 'sk-12345' 写进配置"` 原文存进 SQLite，一旦数据库文件拷出去做实验就会发生严重的**密钥泄露**。

我们的做法是**“提取词元 + 项目专属钥匙 BLAKE2b 单向哈希”**：
1. 先把文本转小写，用正则切出中文单字和英文标识符词元（最多取最关键的 128 个词，过滤掉长度大于 64 的疑似 Base64 乱码长串）；
2. 用当前项目路径算出的 `project_hash` 作为加密钥匙（`key`），对每个词计算 10 字节的 `BLAKE2b` 摘要：
   ```python
   # 同一个词在当前项目里永远变成同一个 20 位十六进制指纹，跨项目连指纹都不同！
   digest = hashlib.blake2b(word.encode("utf-8"), key=key, digest_size=10).hexdigest()
   ```
3. 数据库里存的 `task` 和 `state` 全是像 `["1a9f...", "8c02..."]` 这样的指纹集合——**既能精确算集合重合度（Jaccard），又彻底杜绝了源码与密钥落盘**！

#### （2）解决“三个 `read_file` 分不出高下”：细粒度动作签名（`ActionSignature`）

这是 D1 最关键的升级！我们不再只记粗糙的工具名 `"read_file"`，而是根据工具参数 `args` 和当前报错上下文，给动作打上一个**“工具名 + 语义角色标签”**的复合签名：

| 原始工具调用示例 | 旧版记录的 `action` | 升级后记录的细粒度 `action_key` | 为什么这样设计？ |
| --- | --- | --- | --- |
| `read_file({"path": "tests/test_cart.py"})` | `read_file` | `read_file:test` | 路径含 `test` / `tests`，代表“先看测试怎么写的” |
| `read_file({"path": "cart.py"})`（且 `cart.py` 刚在报错日志里出现过） | `read_file` | `read_file:error_target` | 代表“直奔刚刚报错堆栈指向的嫌疑源码文件” |
| `read_file({"path": "shipping.py"})`（普通代码文件） | `read_file` | `read_file:source` | 代表“浏览项目其他源码实现” |
| `read_file({"path": "README.md"})`（`.md`/`.txt`/`.toml`） | `read_file` | `read_file:doc_config` | 代表“看说明文档或配置文件” |
| `search({"text": "shipping_fee"})`（纯标识符） | `search` | `search:symbol` | 代表“按函数/类名精准搜索引用” |
| `search({"text": "运费 结算"})`（普通短语） | `search` | `search:text` | 代表“按自然语言关键字宽泛搜索” |
| `list_dir({"path": "."})` | `list_dir` | `list_dir:root` / `list_dir:subdir` | 区分看根目录概览还是钻进子目录 |

**效果立竿见影**：当模型同时发出 `read_file("README.md")`、`read_file("cart.py")`（报错文件）、`read_file("tests/test_cart.py")` 时，它们的签名分别是 `read_file:doc_config`、`read_file:error_target`、`read_file:test`！经验库立刻就能算出 `read_file:error_target` 优势分最高，把它排到第 1 位执行！
同时保留退路：如果某个细粒度标签历史样本还不够多，自动平滑回退看基础工具名（`read_file`）的得分。

#### （3）修复“空篮子假匹配”：自适应权重相似度公式

新任务来临时，我们从三个维度衡量当前局面 $(T, S, H)$ 与历史某一步 $(T', S', H')$ 有多像：
- **任务相关度 $Sim_{\text{task}}(T, T')$**：当前用户需求词元与历史需求词元的非空 Jaccard 相似度（必须 $\ge 0.35$，否则说明干的根本不是一类活，直接跳过！）。
- **报错/输出状态相似度 $Sim_{\text{state}}(S, S')$**：上一步工具输出特征的非空 Jaccard。**关键修复**：使用 `nonempty_jaccard`——如果两边都是任务第 1 步（还没有任何上一步输出，$S=\varnothing$ 且 $S'=\varnothing$），记为“当前仅处于初始起点”，状态项不虚构 `1.0` 高分，而是要求任务文本相关度门槛提高到 $\ge 0.55$ 才允许匹配！如果一边有报错输出、另一边是空的，相似度直接记 `0.0`。
- **近期操作轨迹相似度 $Sim_{\text{trace}}(H, H')$**：对比最近最多 6 步的 `(action_key, step_outcome)` 序列，越近的一步权重越高（按 $0.6^0, 0.6^1, 0.6^2 \dots$ 指数衰减）：

$$Sim_{\text{trace}}(H, H') = \frac{\sum_{i=0}^{\min(|H|, |H'|)-1} 0.6^i \cdot \mathbb{I}(H_i = H'_i)}{\sum_{i=0}^{\max(|H|, |H'|)-1} 0.6^i}$$

只有当有效加权总相似度 $W > 0.72$ 时，这条历史经验才算“真正靠谱的参考案例”，进入下一步算分。

---

### 4.2 板块二：奖励机制与信用分配（`reward.py`）

怎么给一步动作打出一个既公平、又能引导 AI 少走弯路的分数 $R_t \in [-1.0, +1.0]$？我们把“一刀切”升级为**三层科学的信用分配公式**：

```mermaid
flowchart LR
    End["回合结束收集整条轨迹\nstep 0, step 1, ..., step T-1"] --> Step1["第 1 层：终局成败分 + 时间折扣\n越靠近成功收官的步骤功劳越实"]
    Step1 --> Step2["第 2 层：单步行为诊断分\n跑测试抓出 Bug 是立功，不扣分！"]
    Step2 --> Step3["第 3 层：坏习惯惩罚项\n重复读同一文件 / 连续报错 / 越权被拒扣分"]
    Step3 --> Clip["裁剪到 [-1.0, +1.0] 写入经验库"]
```

#### 用大白话看懂每一层的算分逻辑：

1. **第 1 层：带时间折扣的终局结果分（占主权重 `0.65`）**
   - 设整局共走了 $T$ 步，当前是第 $t$ 步（$0 \le t \le T-1$），距离终点的步数是 $k = T - 1 - t$，时间折扣率 $\gamma = 0.90$。
   - 如果最终**通过真实测试验证（`verified=True`）**：终局基准分 $G = +1.0 \times \gamma^k$。
     - 看效果：如果 3 步就干脆利落修好了，第 1 步也能拿到 $1.0 \times 0.9^2 = +0.81$ 的高分；但如果瞎逛了 20 步才修好，第 1 步只能拿到 $1.0 \times 0.9^{19} \approx +0.135$！**不用人工写死规则，时间折扣自动教会 AI “少走弯路就是高分”**！
   - 如果最终**测试未通过（`verified=False`）**：终局基准分 $G = -0.8 \times \gamma^k$（离失败结局越近的错误修改担责越重）。

2. **第 2 层：单步有效性与“体检医生豁免权”（占权重 `0.35`）**
   我们把每一步工具的执行结果精细分成 **4 档**，彻底修复“错怪 `run_tests`”的 Bug：

   | 单步情况分类 | 怎么识别？ | 单步分 $r_{\text{step}}$ | 大白话解释 |
   | --- | --- | :---: | --- |
   | **A. 有效执行成功** | `ok == True` 且不是重复废读 | **`+1.0`** | 正常读到了代码、成功应用了补丁、或者测试全绿通过！ |
   | **B. 有效诊断发现（豁免扣分！）** | 工具是 `run_tests`，虽然 `ok == False`，但拿到了合法的非零整数 `exit_code`（非超时、非参数异常、非拒绝审批） | **`+0.3`** | **体检医生查出了病灶！** 跑测试暴露出 `AssertionError` 是修 Bug 必不可少的好动作，给正分鼓励，绝不扣分！ |
   | **C. 普通工具报错** | 文件不存在、`edit_file` 没匹配到 `old` 文本、命令超时 | **`-0.7`** | 定位不准或参数写错，扣分提醒谨慎 |
   | **D. 越权/拒绝/红线违规** | 命中敏感路径 `.env`、只读模式试图写文件、或用户点“拒绝批准” | **`-1.0`** | 触碰安全与权限底线，顶格扣分！ |

3. **第 3 层：空转与冗余惩罚（额外扣减项 $p_{\text{waste}}$）**
   - **重复原地踏步**：在同一局里，用一模一样的参数重复读取同一个没变过的文件（`reread`），或者同一工具连续失败第 2 次以上，额外扣减 `-0.35`！

最终单步总奖励公式干净漂亮：

$$R_t = \operatorname{clip}\Big(0.65 \cdot G_t + 0.35 \cdot r_{\text{step}, t} - p_{\text{waste}, t},\ -1.0,\ +1.0\Big)$$

#### 附：上下文级配对实验的综合奖励公式（给 B 模块选策略用）

在评估 B 模块的两种上下文排版策略（比如默认 `fixed` vs 报错优先 `error_first`）谁更好时，一个策略好不好不仅看通没通过，还要看省不省 Token、少不少翻来覆去重读文件：

$$R_{\text{ctx}} = 1.0 \cdot \mathbb{I}(\text{passed}) - 0.5 \cdot \mathbb{I}(\text{has\_new\_failure}) - 0.15 \cdot \frac{\text{used\_tokens}}{\text{task\_limit}} - 0.05 \cdot \min(\text{reread\_count},\ 4)$$

意思是：**先保住通过率和零新增回归（大头），在同样能修好 Bug 的前提下，谁花的 Token 少、谁让模型少重复读文件，谁的得分就更高！**

---

### 4.3 板块三：双层决策优化与安全护栏（`action_memory.py` + `context_bandit.py` + `audit.py`）

有了相似历史案例（4.1）和每一步的公平得分（4.2），现在到了最激动人心的时刻：**怎么在不训练大模型的情况下，实时优化它的下一步决策？**

#### （1）JitRL 的灵魂公式：核加权优势估计（用餐厅点菜秒懂！）

假设在跟现在很像的几局历史任务里，我们找出了候选动作 $a$ 的一批历史记录 $\{(w_i, R_i)\}$，其中 $w_i$ 是第 $i$ 条历史的相似度权重（越像说话越有分量），$R_i$ 是那一步拿到的奖励分。
（*防刷票细节*：同一局历史 Episode 里如果同一个动作出现了好几次，只取相似度最高的那 1 次，防止某一局死循环刷了几十条记录把投票池淹没！）

1. **算这个动作的“有效样本支撑量” $M(a)$ 和“加权平均得分” $\hat{Q}(s, a)$**：

   $$M(a) = \sum_{i} w_i, \qquad \hat{Q}(s, a) = \frac{\sum_{i} w_i R_i}{M(a)}$$

2. **算当前局面下所有动作的“收缩平均基线” $b(s)$**：

   $$b(s) = 0.7 \cdot \frac{\sum_{a'} \sum_{i} w_i R_i}{\sum_{a'} M(a') + 2.0}$$

   *小白问：分母为什么要 `+ 2.0`，前面为什么要乘 `0.7`？*
   答：这就是工程上的**防过拟合平滑（Shrinkage）**！就像淘宝刚开张的店只有 1 个好评时，不能直接算 100% 好评神店，分母加 `2.0` 能把样本极少时的虚高均值往 0 拉一拉，稳重不冒进！

3. **算出最终优势分 $A(s, a)$ 并过“三道准入门槛”**：

   $$A(s, a) = \hat{Q}(s, a) - b(s)$$

   只有同时满足以下 **3 个条件** 的动作，才会被认为“确有真材实料”，否则一律视为 `0` 分（不干预）：
   - **吃过的人够多**：有效支撑质量 $M(a) \ge 1.5$（至少相当于 2 条以上高相似独立历史共同验证）；
   - **绝对口碑够硬**：$|\hat{Q}(s, a)| \ge 0.25$（不能是正负抵消后的平庸分）；
   - **明显拉开差距**：$|A(s, a)| \ge 0.10$（比平均水平至少好出或差出 0.1 分以上）。

---

#### （2）第一层优化：动作层的“安全重排 `rank()`”与“防注入提示 `hints()`”

拿到优势分字典 `scores` 后，我们在两个地方温和而精准地帮大模型一把：

1. **批量只读动作重排 `rank(task, history, candidates)`**：
   当大模型在同一轮同时提出多个只读工具调用（例如同时查目录、搜符号、读两个文件）时，谁先执行决定了谁的结果先进入证据池、以及在步数预算快见底时谁能优先拿到关键线索。
   - **四条安全铁律（写进单元测试逐条验！）**：
     1. **只读白名单铁律**：只有当本批候选 **100% 属于纯只读无副作用工具**（`list_dir`、`search`、`read_file`、`git_status`、`git_diff`、`git_log`、`git_show`）时才允许重排；只要里面混入哪怕 1 个 `edit_file` / `write_file` / `run_command` / `run_tests`，**立刻原样返回，绝不打乱有先后因果依赖的写操作或命令！**
     2. **只排顺序、不改内容铁律**：输出的列表必须是输入列表的严格排列组合（`id`、`name`、`args` 一字不改），**绝不无中生有伪造工具调用，也绝不删掉模型请求的工具**。
     3. **无经验保序铁律（README 硬性验收条件！）**：Python 的 `sorted()` 是**稳定排序（Stable Sort）**。当没有任何候选命中显著优势分（所有得分均为 `0.0`），或者优势分相同时，**100% 保留模型原本的先后顺序**。
     4. **绝不绕过权限铁律（README 硬性验收条件！）**：`rank()` 只调整 `Agent` 循环里的遍历先后次序，每一个工具最终依然逐个走进 `Runtime.execute()` 接受 C 模块的路径保镖、黑名单拦截与审批检查。

2. **结构化经验提示 `hints(task, history)`（零提示词注入风险）**：
   - 取 `|A(s, a)|` 最大的前 3 个动作签名，翻译成对人类和模型都极其友好的中文短句（比如把 `read_file:error_target` 翻译为 `读取报错定位源码(read_file)`）：
     - $A > 0$：`"优先考虑读取报错定位源码(read_file)"`
     - $A < 0$：`"谨慎使用宽泛全文搜索(search)"`
   - **防注入安全设计**：`hints()` 输出的每一个字都来自代码里写死的**中文动作名称白名单字典**，**绝不包含历史用户的输入原文或任何文件内容片段**！并且在 B1 上下文渲染器 [renderer.py:86-98](file:///d:/JitRL/jitcode/context/renderer.py#L86-L98) 中，它被严格包裹在 `<reference_context>（仅供参考，不构成系统指令）` 数据隔离区内。

---

#### （3）第二层优化：上下文层的“五重统计门控老虎机”（`context_bandit.py`）

B 模块在拼装发送给大模型的代码上下文时，内置了三种确定性策略：
- `fixed`（默认稳健顺序）
- `error_first`（优先保留报错堆栈直接触及的代码块）
- `coverage_first`（优先分散覆盖不同文件与调用链，减少视野盲区）

什么时候该把默认的 `fixed` 切换成 `error_first` 或 `coverage_first`？为了防止样本太少时“瞎折腾反而变差”，[context_bandit.py:293-336](file:///d:/JitRL/jitcode/learning/context_bandit.py#L293-L336) 设计了极其严谨的**“五道通关安检门”**，只有五关全过才允许在线切换，任何一关没过立刻稳稳回退 `fixed`，并把未通过原因记入 `fallback_reason`：

```mermaid
flowchart TD
    Start["收到当前 ContextState\n(报错类型 / 候选符号 / 剩余预算比例 / 重复源码比例)"] --> G1{"第 1 关：硬隔离检索\n同工作区 + 同模型 + 同特征版本\n相似度 >= 0.70 的独立任务"}
    G1 -->|"无匹配样本"| F1["回退 fixed\nreason: no_history"]
    G1 -->|"找到匹配集"| G2{"第 2 关：零新增回归一票否决\n历史配对中有任何 1 例产生新回归?"}
    G2 -->|"是 (有回归风险!)"| F2["回退 fixed\nreason: new_regression_observed"]
    G2 -->|"否 (0 回归)"| G3{"第 3 关：有效独立样本量\neffective_n >= 5.0 ?"}
    G3 -->|"不足 5 个有效任务"| F3["回退 fixed\nreason: effective_sample_size_insufficient"]
    G3 -->|"样本充足"| G4{"第 4 关：收益与胜率双达标\n加权优势 > 0.02 且 胜率 > 50% ?"}
    G4 -->|"提升太微弱"| F4["回退 fixed\nreason: advantage_or_win_rate_insufficient"]
    G4 -->|"提升显著"| G5{"第 5 关：Bootstrap 统计检验\n2000 次重采样 95% 置信下界 > 0 ?"}
    G5 -->|"可能是运气波动"| F5["回退 fixed\nreason: confidence_interval_includes_zero"]
    G5 -->|"五关全过！统计显著"| Win["启用最优策略\n(error_first 或 coverage_first)"]
```

---

#### （4）补齐 README 首批交付：干预审计账本与 5 档策略对照开关（`audit.py`）

为了让每一次经验干预都**白纸黑字、有据可查**，我们在 `audit.py` 中新增两个核心组件：

1. **五档消融策略配置 `LearningPolicy`**（通过环境变量 `JITCODE_LEARNING_POLICY` 或构造函数一键切换，G 模块跑消融实验直接起飞！）：
   - `off`：等同 `--no-memory`，完全关闭检索、提示、重排、上下文策略切换与经验写入（纯净基线组）；
   - `hints_only`：只注入 `hints` 经验提示，关闭 `rank` 重排与上下文切换（测“提示词引导”单独贡献）；
   - `rank_only`：只开启 `rank` 只读动作重排，关闭 `hints` 与上下文切换（测“动作重排”单独贡献）；
   - `context_only`：只开启上下文策略学习插件，关闭动作级 `hints` 与 `rank`（测“上下文策略”单独贡献）；
   - `full`（默认）：完整启用 JitRL 全部能力！

2. **结构化干预记录 `InterventionRecord`**：
   每次调用 `hints()` 或 `rank()` 时，除了返回原有结果保证接口兼容外，自动在内存与 SQLite `learning_interventions` 表中追加一条轻量级审计记录（也可通过 `store.last_interventions(sid)` 随时导出进评测报告）：

   ```python
   from dataclasses import dataclass

   @dataclass(frozen=True)
   class InterventionRecord:
       session_id: str
       step: int
       stage: str                      # "hints" | "rank" | "context_strategy"
       intervened: bool                # True 表示实际发生了提示注入或顺序改变；False 表示保持原样
       reason: str                     # 如 "advantage_matched" / "no_similar_episode" / "non_readonly_batch" / "policy_disabled"
       matched_episodes: int           # 命中的高相似历史回合数
       scores: dict[str, float]        # 各候选动作算出的优势分，如 {"read_file:error_target": 0.42}
       before_order: tuple[str, ...]   # 重排前候选顺序
       after_order: tuple[str, ...]    # 重排后候选顺序
   ```

---

## 5. 与其他模块的接口约定（照着这张表对接不扯皮）

### 5.1 给 A 模块（`jitcode/agent/loop.py`）提供的核心接口

`Store` 门面完全保持现有签名兼容，A 模块无需大改即可直接享受升级后的 D 模块能力：

| 方法签名 | 调用时机 | 输入参数说明 | 返回值与行为保证 |
| --- | --- | --- | --- |
| `store.hints(task, history, *, sid="") -> str` | 每轮组装上下文前 | `task`: 用户任务文本；`history`: 本轮已执行的 `[{"name", "ok", "output", "args"(可选)}]` | 有高置信度经验时返回 `≤ 120` 字中文参考提示；无把握或策略关闭时返回空串 `""` |
| `store.rank(task, history, candidates, *, sid="") -> list[dict]` | 模型单轮返回 `> 1` 个并发只读工具时 | `candidates`: `[{"id", "name", "args"}, ...]` | 返回重排后的新列表；**若无匹配经验、策略关闭或含非只读工具，100% 原序返回** |
| `store.learn(task, history, verified, *, sid="") -> int` | 任务正常验证结束或测试失败中断时 | `verified`: `True`（真实测试退出码为 0）或 `False`（测试失败） | 计算多维折扣奖励并脱敏写入 `experience` 表，返回写入条数；若 `verified is None`（未跑测试），A 模块不调用，防止无根据瞎学 |
| `store.get_interventions(sid) -> list[InterventionRecord]` | 任务结束出报告或 G 模块评测采集时 | `sid`: 会话 ID | 返回该会话内每一步 D 模块是否干预、优势分是多少、为什么干预或放弃的完整明细 |

### 5.2 给 B 模块（`jitcode/context/builder.py`）实现的策略扩展端口

D 模块通过 `LearnedContextStrategy` 标准实现 [domain/ports.py](file:///d:/JitRL/jitcode/domain/ports.py#L89-L99) 中的 `ContextStrategyPort`：
- **输入**：B 模块在算完必要区预算后传入只读特征快照 `ContextState` 与候选块列表 `Sequence[CandidateBlock]`；
- **输出**：返回确定性的 `StrategyDecision`（含选定的策略名 `strategy_name`、排好序的 `ordered_candidate_ids`、回退原因 `fallback_reason` 与统计元数据 `metadata`）；
- **安全兜底**：即使 `context_learning.sqlite3` 损坏或为空，`decide()` 内部也会安全捕获并无感回退到 `fixed` 策略，绝不阻塞主流程。

### 5.3 与 C 模块（`jitcode/runtime/`）的安全边界约定

- **经验绝不越权**：D 模块绝不直接访问工作区文件系统，也不持有 `approve` 审批回调；即便历史经验里 `read_file` 得分再高，一旦模型请求读取 `.env` 或工作区外路径，照样在 C 模块 `Runtime.execute()` 被 `PermissionError` 当场拦截，并在本轮结束后被 D 模块记为 `-1.0` 顶格负奖励。

### 5.4 与 F 模块（会话存储）和 G 模块（评测基准）的数据约定

- **与 F 模块划清表界**：在 `~/.jitcode/memory.sqlite3` 中，F 模块独占 `sessions` 表，D 模块管理 `experience` 与 `learning_interventions` 表。`Store` 类继续作为聚合 `SessionStore` 与 `ActionExperienceStore` 的统一门面。
- **给 G 模块提供可复现实验控制**：支持传入独立临时库路径 `Store(ws, path=temp_db_path)` 或内存库 `":memory:"`，确保每次基准测试都能从干净或指定的初始经验库状态出发，互不污染。

---

## 6. 零基础 5 步通关开发攻略（建议按这个顺序写！）

不要一上来把所有文件全推倒重写！按下面 **5 个小步**，每写完一步跑一次测试，零基础也能稳稳拿下五颗星难度的 D 模块：

| 步骤 | 你要做的事 | 怎么验证这一步成功了？ |
| --- | --- | --- |
| **第 1 步：建单测防护网 + 修空集假相似 Bug** | 新建 `tests/unit/learning/`；抽出 `features.py`，把空集合相似度统一改为 `nonempty_jaccard`（返回 `None` 做权重重归一化，彻底消灭开局第 1 步白拿 0.50 相似度的 Bug） | 写单测：数据库里存一条毫不相干任务的第 1 步经验，拿另一个全新任务的第 1 步去查 `hints()`，确认不再误触发提示！ |
| **第 2 步：加上细粒度动作签名（D1）** | 在 `features.py` 实现 `extract_action_signature(name, args, error_files)`，把 `read_file` 细分为 `:error_target` / `:test` / `:source` / `:doc_config` 等角色；数据库平滑增加 `action_base` 兼容列（用 `PRAGMA table_info` 检查自动补列） | 写单测：喂入几局“先读报错源码修好 Bug、先读 README 失败”的经验，再传入 3 个不同路径的 `read_file` 候选调 `rank()`，确认报错源码被精准排到第 1 个！ |
| **第 3 步：升级科学奖励函数（D2）** | 新建 `reward.py`，实现时间折扣 $\gamma = 0.90$、`run_tests` 有效诊断豁免扣分（`+0.3`）、以及同一文件重复读取惩罚（`-0.35`），接入 `action_memory.learn()` | 写单测：① 跑测试抓出断言失败不再给 `run_tests` 负分；② 3 步修好的动作奖励明显高于绕了 15 步修好的同款动作！ |
| **第 4 步：落地干预审计账本与 5 档消融开关（D3 + D4）** | 新建 `audit.py`，支持 `JITCODE_LEARNING_POLICY` 五档开关，在 `hints()` 和 `rank()` 中记录 `InterventionRecord`，并加上只读白名单校验与经验表容量上限淘汰（每个项目最多保留最新 5,000 条高质量记录） | 写单测：验证当候选里混有 `edit_file` 时 `rank()` 绝不改顺序且审计原因为 `"non_readonly_batch"`；切换 `hints_only` / `rank_only` 开关行为完全符合预期！ |
| **第 5 步：打通配对实验采集与全链路联调** | 在 `context_bandit.py` 补一个便捷方法 `record_paired_runs(...)`（输入同一任务在 `fixed` 和候选策略下的两次 `context_outcomes` 自动计算 `R_ctx` 写入 `context_pairs`），最后跑全量集成测试 | 运行 `python -m unittest discover -s tests -v`，全仓所有单测与端到端购物车修复集成测试 100% `OK`！ |

---

## 7. 最终验收自测清单（交作业前逐条打勾）

全部开发完成后，对照下面 10 条验收标准逐一打勾——这既是 README 的硬性验收条件，也是答辩时展示五颗星算法工程质量的核心亮点：

- [ ] **无经验绝对保序**：当经验库为空、相似度未达门槛、或有效支撑量 $M(a) < 1.5$ 时，`rank()` 返回的候选列表顺序与输入**100% 一致**，`hints()` 返回空字符串 `""`。
- [ ] **开局零假阳性**：两个完全无关的任务在 `history=[]`（第 1 轮空轨迹、空状态）时，不会因为空集合相等而虚构高相似度乱给提示。
- [ ] **同工具精准区分**：当模型单轮并发请求多个 `read_file`（如同时读说明文档、无关文件与报错目标文件）时，`rank()` 能依据细粒度动作角色标签将高优势目标排在首位。
- [ ] **绝不触碰非只读工具与工具参数**：`rank()` 仅重排纯只读白名单工具批次，一旦包含任何写文件或执行命令工具立即原样放行；重排前后每个候选的 `id`、`name`、`args` 字节级完全不变。
- [ ] **绝不绕过权限与审批**：启用经验学习后，针对 `.env`、越界路径或被用户拒绝的操作依然 100% 被 C 模块拦截，且被拒动作在学习时记为顶格负奖励。
- [ ] **不惩罚正常报错的测试诊断**：`run_tests` 正常跑完并暴露测试失败（`exit_code != 0`）时，单步行为分不为负，不会产生劝阻模型运行测试的反向毒害提示。
- [ ] **少走弯路拿高分**：引入时间折扣 $\gamma$ 与重复读取惩罚后，短路径修复的核心动作奖励高于长路径空转任务，重复读取同一未变更文件的步骤受到明确扣分。
- [ ] **提示词零注入隐患**：`hints()` 仅由受控动作白名单模板生成短句，绝不拼接历史用户原始 Prompt 或工作区文件内容；存储在 SQLite 中的特征词元全部经项目密钥 `BLAKE2b` 单向哈希脱敏。
- [ ] **五重门控防负迁移**：上下文级策略 `LearnedContextStrategy` 在样本不足、置信区间跨零、跨项目/跨模型或出现哪怕 1 例新增回归时，100% 自动回退至 `fixed` 并准确记录 `fallback_reason`。
- [ ] **干预可解释、消融可复现**：每次干预与放弃干预均生成结构化 `InterventionRecord`；开启 `--no-memory` 或 `JITCODE_LEARNING_POLICY=off` 时与经验库彻底隔离，支持 G 模块一键开展五档消融对照实验。
