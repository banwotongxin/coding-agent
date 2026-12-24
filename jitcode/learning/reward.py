"""D2 多维奖励与信用分配：终局时间折扣分 + 单步诊断分 + 空转/违规惩罚。

设计目标（对应 module-d.md 4.2）：
1. 不再“大锅饭”：离成功收官越近的步骤时间折扣含金量越高，绕远路自动降分；
2. 不“错怪体检医生”：``run_tests`` 真实跑出失败断言属于有效诊断，给正分；
3. 重复废读、连续失败、越权被拒要有明确罚分；
4. 所有奖励裁剪到 [-1, +1]。
"""
from __future__ import annotations

from typing import Any

# 时间折扣率 gamma：倒数第 k 步的终局基准分乘以 gamma ** k。
DISCOUNT_GAMMA = 0.90

# 三层权重与惩罚常数。
OUTCOME_WEIGHT = 0.65
STEP_WEIGHT = 0.35
SUCCESS_TERMINAL = 1.0
FAILURE_TERMINAL = -0.8
WASTE_PENALTY = 0.35

# 单步行为分四档。
STEP_SCORE_OK = 1.0
STEP_SCORE_DIAGNOSTIC = 0.3
STEP_SCORE_ERROR = -0.7
STEP_SCORE_VIOLATION = -1.0

# 明确的安全/审批拒绝标记（避免把“编辑冲突，拒绝覆盖”误判成安全违规）。
_DENIAL_MARKERS = (
    "未获批准",
    "只读或未获批准",
    "只读模式禁止",
    "未知工具或只读模式禁止",
    "禁止访问受保护路径",
    "受保护路径",
    "路径越界",
    "仅接受项目相对路径",
    "非法路径",
    "禁止链接或特殊文件",
    "禁止在工作区外",
    "禁止执行高危",
    "禁止针对工作区外",
    "禁止使用编码命令",
    "禁止下载后直接管道执行",
    "禁止通过系统外壳执行命令",
    "permissionerror",
    "permission denied",
    "approval required",
    "user rejected",
    "denied by user",
)

# 测试工具的有效诊断信号（测试确实运行并暴露了失败）。
_TEST_FAILURE_MARKERS = (
    "assertionerror",
    "assert ",
    "assertion failed",
    "failed:",
    "failure",
    "error:",
    "ran ",
    "test result",
    "failed (",
    "退出码",
    "exit code",
    "exit_code",
    "traceback (most recent call last)",
)

# 非有效诊断：超时、参数错误、审批/权限问题不算“体检出病灶”。
_TEST_NON_DIAGNOSTIC_MARKERS = (
    "timeout",
    "timed out",
    "超时",
    "usage:",
    "unrecognized arguments",
    "argument ",
    "参数错误",
    "参数不能为空",
    "拒绝",
    "未获批准",
    "permission",
    "denied",
    "no such file",
    "不是内部或外部命令",
    "command not found",
)

_WRITE_TOOLS = frozenset({"edit_file", "write_file", "delete_file", "rename_file"})
_READ_TOOLS = frozenset({"read_file"})


def _output_text(step: dict[str, Any]) -> str:
    output = step.get("output", "")
    return str(output)[:2000].casefold() if output is not None else ""


def is_denied(step: dict[str, Any]) -> bool:
    """识别越权/审批拒绝/红线违规（支持显式字段与输出文本两种证据）。"""
    if step.get("denied") is True or step.get("security_violation") is True:
        return True
    text = _output_text(step)
    if not text:
        return False
    return any(marker in text for marker in _DENIAL_MARKERS)


def is_valid_test_diagnostic(step: dict[str, Any]) -> bool:
    """判断一次 ``run_tests`` 的失败是否属于“有效诊断发现”而非调用事故。

    优先使用显式整数 ``exit_code``；否则退化为输出文本启发式。
    """
    if step.get("name") != "run_tests" or step.get("ok") is True:
        return False
    if is_denied(step):
        return False

    exit_code = step.get("exit_code")
    if isinstance(exit_code, int) and not isinstance(exit_code, bool):
        # 合法的非零退出码，且没有超时/参数异常/拒绝证据，才视为真实测试运行。
        if exit_code != 0:
            text = _output_text(step)
            non_diagnostic = (
                "timeout", "timed out", "超时",
                "usage:", "unrecognized arguments", "参数错误", "参数不能为空",
                "no such file", "command not found", "不是内部或外部命令",
            )
            if any(marker in text for marker in non_diagnostic):
                return False
            return True
        return False

    text = _output_text(step)
    if not text:
        return False
    if any(marker in text for marker in _TEST_NON_DIAGNOSTIC_MARKERS):
        # “拒绝/permission”等已在上面的 denied 分支拦截；这里主要排除超时与参数错误。
        if any(m in text for m in ("timeout", "timed out", "超时", "usage:", "unrecognized arguments", "参数错误", "参数不能为空")):
            return False
    return any(marker in text for marker in _TEST_FAILURE_MARKERS)


def classify_step(
    step: dict[str, Any],
    *,
    repeat: bool = False,
    repeated_failure: bool = False,
) -> tuple[str, float]:
    """把单步执行结果归入 A/B/C/D 四档，返回 ``(类别, 单步行为分)``。

    类别：``success`` / ``diagnostic_failure`` / ``tool_error`` / ``violation``。
    重复空转本身由调用方通过惩罚项扣减，不改变基础档位。
    """
    if is_denied(step):
        return "violation", STEP_SCORE_VIOLATION

    ok = bool(step.get("ok"))
    name = step.get("name", "")

    if ok:
        return "success", STEP_SCORE_OK

    if name == "run_tests" and is_valid_test_diagnostic(step):
        return "diagnostic_failure", STEP_SCORE_DIAGNOSTIC

    return "tool_error", STEP_SCORE_ERROR


def compute_step_reward(
    *,
    verified: bool,
    t: int,
    total: int,
    step_score: float,
    waste: float = 0.0,
    gamma: float = DISCOUNT_GAMMA,
) -> float:
    """三层信用分配公式：``clip(0.65*G_t + 0.35*r_step - p_waste, -1, +1)``。"""
    k = max(0, total - 1 - t)
    terminal = SUCCESS_TERMINAL if verified else FAILURE_TERMINAL
    discounted = terminal * (gamma ** k)
    reward = OUTCOME_WEIGHT * discounted + STEP_WEIGHT * step_score - waste
    return max(-1.0, min(1.0, reward))


def _read_key(step: dict[str, Any]) -> tuple[str, tuple[Any, ...]] | None:
    args = step.get("args")
    if not isinstance(args, dict):
        return None
    path = str(args.get("path", "")).replace("\\", "/").strip().casefold()
    if not path:
        return None
    return path, (args.get("start", 1), args.get("end", ""))


def compute_episode_rewards(
    history: list[dict[str, Any]],
    verified: bool,
    *,
    gamma: float = DISCOUNT_GAMMA,
) -> list[float]:
    """为整条轨迹的每一步计算公平奖励。

    自动识别：
    - 同参数重复读取未变更文件（``reread``）-> -0.35；
    - 同一工具连续失败第 2 次及以上 -> -0.35；
    - 越权/审批拒绝 -> 单步顶格 -1.0。
    """
    total = len(history)
    rewards: list[float] = []

    seen_reads: set[tuple[str, tuple[Any, ...]]] = set()
    changed_paths: set[str] = set()
    fail_streak: dict[str, int] = {}

    for t, step in enumerate(history):
        name = str(step.get("name", ""))
        ok = bool(step.get("ok"))

        repeat = False
        if name in _READ_TOOLS:
            key = _read_key(step)
            if key is not None:
                path, _ = key
                if key in seen_reads and path not in changed_paths:
                    repeat = True
                seen_reads.add(key)
                # 读到了最新内容，此前的修改标记随之消费，之后再重复读仍算空转。
                changed_paths.discard(path)
        elif name in _WRITE_TOOLS and ok:
            key = _read_key(step)
            if key is not None:
                changed_paths.add(key[0])
            else:
                args = step.get("args") if isinstance(step.get("args"), dict) else {}
                path = str(args.get("path", "")).replace("\\", "/").strip().casefold()
                if path:
                    changed_paths.add(path)
            if name == "rename_file" and isinstance(step.get("args"), dict):
                new_path = str(step["args"].get("new_path", "")).replace("\\", "/").strip().casefold()
                if new_path:
                    changed_paths.add(new_path)

        repeated_failure = False
        if ok:
            fail_streak[name] = 0
        else:
            fail_streak[name] = fail_streak.get(name, 0) + 1
            if fail_streak[name] >= 2:
                repeated_failure = True

        _, step_score = classify_step(step, repeat=repeat, repeated_failure=repeated_failure)
        waste = WASTE_PENALTY if (repeat or repeated_failure) else 0.0
        rewards.append(
            compute_step_reward(
                verified=verified,
                t=t,
                total=total,
                step_score=step_score,
                waste=waste,
                gamma=gamma,
            )
        )

    return rewards


def context_reward(
    *,
    passed: bool,
    has_new_failure: bool = False,
    used_tokens: int = 0,
    task_limit: int = 0,
    reread_count: int = 0,
) -> float:
    """上下文策略配对实验的综合奖励 R_ctx（module-d.md 4.2 附式）。

    ``1.0*I(passed) - 0.5*I(has_new_failure) - 0.15*used/limit - 0.05*min(reread,4)``
    """
    reward = 1.0 if passed else 0.0
    if has_new_failure:
        reward -= 0.5
    if task_limit and task_limit > 0 and used_tokens > 0:
        reward -= 0.15 * min(1.0, used_tokens / task_limit)
    if reread_count > 0:
        reward -= 0.05 * min(int(reread_count), 4)
    return reward
