"""A 板块：自主决策守卫。

- 参数 + 工作区状态指纹的重复调用检测（含批内去重、大小写规范化）。
- 按失败原因分级处理（user_denied / permission_denied / timeout / invalid_args / io_error / command_error）。
  - user_denied 按 (工具名, 目标路径) 记录，既防止重试同一被拒操作，也不误伤其他文件。
  - 工具成功时清空 last_error_code / last_error_tool，避免中断记录误报历史偶发错误。
- 结束前一次性提醒（测试失败 -> 改动未验证 -> 计划未完成），尊重剩余步数。
"""
from __future__ import annotations

import json
import os
import posixpath
from collections import Counter
from typing import Any

READ_TOOLS = frozenset({
    "list_dir",
    "search",
    "read_file",
    "git_status",
    "git_diff",
    "git_log",
    "git_show",
    "sandbox_status",
})
PARALLEL_TOOLS = READ_TOOLS | frozenset({"delegate"})
_FILE_WRITE_TOOLS = frozenset({"edit_file", "write_file", "delete_file", "rename_file"})
MUTATING = _FILE_WRITE_TOOLS | frozenset({"run_command"})
AGENT_TOOLS = frozenset({"update_plan"})

REPEAT_WARN = 2
REPEAT_STOP = 4
FAIL_STOP = 3
FAIL_STOP_INVALID_ARGS = 4

REPEAT_NOTE = "[提示] 该调用与之前的调用参数完全相同且期间工作区未变化，结果不会不同；请换一种思路，或直接回复当前结论。"
USER_DENIED_NOTE = "[提示] 用户已拒绝该操作，请停止重试，不要换方式绕过执行。"
PERMISSION_DENIED_NOTE = "[提示] 操作无权限或路径受保护，请勿尝试绕过限制。"


def _norm_path(path: Any) -> str:
    if not isinstance(path, str) or not path.strip():
        return "."
    cleaned = posixpath.normpath(path.replace("\\", "/").strip())
    if cleaned in ("", "."):
        return "."
    cleaned = cleaned.removeprefix("./").rstrip("/") or "."
    return os.path.normcase(cleaned)


def _under(file_path: str, base: str) -> bool:
    if base == ".":
        return True
    return file_path == base or file_path.startswith(base + "/")


def _target_key(action: dict[str, Any]) -> tuple[str, str]:
    name = action["name"]
    args = action.get("args") if isinstance(action.get("args"), dict) else {}
    if name in ("edit_file", "write_file", "delete_file", "rename_file", "read_file", "list_dir", "search", "git_diff"):
        return name, _norm_path(args.get("path"))
    return name, _args_json(args)


def _args_json(args: Any) -> str:
    try:
        return json.dumps(args, sort_keys=True, ensure_ascii=False)
    except (TypeError, ValueError):
        return repr(args)


def classify_error(name: str, result: dict[str, Any], exc: BaseException | None = None) -> str:
    existing = result.get("error_code")
    if isinstance(existing, str) and existing.strip():
        return existing.strip()
    output = str(result.get("output") or "")
    if "未获批准" in output or "用户拒绝" in output:
        return "user_denied"
    if (
        isinstance(exc, PermissionError)
        or any(tok in output for tok in ("禁止", "受保护", "越界", "只读模式", "只读或"))
    ):
        return "permission_denied"
    if isinstance(exc, TimeoutError) or "执行超时" in output or "超时" in output:
        return "timeout"
    if (
        isinstance(exc, (ValueError, TypeError, KeyError))
        or any(tok in output for tok in ("缺少参数", "未知参数", "必须是", "不能为空", "不能超过", "old 必须"))
    ):
        return "invalid_args"
    if (
        isinstance(exc, OSError)
        or any(tok in output for tok in ("冲突", "外部修改", "不存在"))
    ):
        return "io_error"
    if name in ("run_command", "run_tests", "git_diff") and result.get("exit_code") not in (None, 0):
        return "command_error"
    return "unknown"


def _consecutive_failures(name: str, history: list[dict[str, Any]]) -> int:
    count = 0
    for item in reversed(history):
        if item.get("name") == name and not item.get("ok"):
            count += 1
        else:
            break
    return count


class Guard:
    def __init__(self) -> None:
        self.seen: Counter[tuple[Any, ...]] = Counter()
        self.file_versions: dict[str, int] = {}
        self.workspace_version: int = 0
        self.global_version: int = 0
        self.denied_targets: set[tuple[str, str]] = set()
        self.denied_paths: set[str] = set()
        self.last_error_code: str = ""
        self.last_error_tool: str = ""

    def _fingerprint(self, action: dict[str, Any]) -> tuple[Any, ...]:
        name = action["name"]
        args = action.get("args") if isinstance(action.get("args"), dict) else {}
        if name == "read_file":
            path = _norm_path(args.get("path"))
            return ("file", self.file_versions.get(path, 0), self.workspace_version)
        if name in ("list_dir", "search"):
            base = _norm_path(args.get("path", "."))
            affected = tuple(
                sorted((p, v) for p, v in self.file_versions.items() if _under(p, base))
            )
            return ("dir", affected, self.workspace_version)
        return ("global", self.global_version)

    def _key(self, action: dict[str, Any]) -> tuple[Any, ...]:
        return action["name"], _args_json(action.get("args")), self._fingerprint(action)

    def before(self, batch: list[dict[str, Any]], history: list[dict[str, Any]]) -> None:
        pending: Counter[tuple[Any, ...]] = Counter()
        for action in batch:
            name = action["name"]
            if name in AGENT_TOOLS:
                continue
            target = _target_key(action)
            if target in self.denied_targets or (
                name in _FILE_WRITE_TOOLS and target[1] in self.denied_paths
            ):
                raise RuntimeError(f"{name} 目标此前已被用户拒绝，停止重试以避免绕过授权")
            count = _consecutive_failures(name, history)
            last_code = (
                history[-1].get("error_code", "unknown")
                if history and history[-1].get("name") == name
                else "unknown"
            )
            threshold = FAIL_STOP_INVALID_ARGS if last_code == "invalid_args" else FAIL_STOP
            if count >= threshold:
                if threshold == 3:
                    raise RuntimeError(f"{name} 连续失败三次，停止重试")
                raise RuntimeError(f"{name} 连续失败 {count} 次（{last_code}），停止重试")
            key = self._key(action)
            pending[key] += 1
            if self.seen[key] + pending[key] >= REPEAT_STOP:
                raise RuntimeError(f"{name} 以相同参数重复调用 {REPEAT_STOP} 次，判定陷入循环，停止执行")

    def after(self, action: dict[str, Any], ok: bool, error_code: str = "") -> str:
        name = action["name"]
        if name in AGENT_TOOLS:
            return ""
        if ok:
            # 成功后清空最近错误，防止后续取消/预算超限时误报历史偶发错误。
            self.last_error_code = ""
            self.last_error_tool = ""
            if name in _FILE_WRITE_TOOLS:
                args = action.get("args") if isinstance(action.get("args"), dict) else {}
                path = _norm_path(args.get("path"))
                self.file_versions[path] = self.file_versions.get(path, 0) + 1
                if name == "rename_file":
                    new_path = _norm_path(args.get("new_path"))
                    self.file_versions[new_path] = self.file_versions.get(new_path, 0) + 1
                    self.workspace_version += 1
                elif name == "delete_file":
                    self.workspace_version += 1
                self.global_version += 1
                return ""
            if name == "run_command":
                self.workspace_version += 1
                self.global_version += 1
                return ""
            key = self._key(action)
            self.seen[key] += 1
            return REPEAT_NOTE if self.seen[key] >= REPEAT_WARN else ""

        code = error_code or "unknown"
        self.last_error_code = code
        self.last_error_tool = name
        key = self._key(action)
        self.seen[key] += 1
        notes: list[str] = []
        if code == "user_denied":
            target = _target_key(action)
            self.denied_targets.add(target)
            if name in _FILE_WRITE_TOOLS:
                self.denied_paths.add(target[1])
            notes.append(USER_DENIED_NOTE)
        elif code == "permission_denied":
            notes.append(PERMISSION_DENIED_NOTE)
        if self.seen[key] >= REPEAT_WARN:
            notes.append(REPEAT_NOTE)
        return "\n".join(notes)

    def failure_hint(self, name: str, history: list[dict[str, Any]], error_code: str) -> str:
        if error_code in ("user_denied", "permission_denied"):
            return ""
        if _consecutive_failures(name, history) == 2:
            return f'[提示] {name} 已连续失败 2 次（{error_code or "unknown"}），请核查参数或换一种方案再试。'
        return ""


def finish_nudge(task: Any) -> str | None:
    """结束前一次性提醒：测试失败 -> 改动未验证 -> 计划未完成。"""
    tests = task.tests
    has_steps = len(task.history) < task.budget.steps
    if has_steps and tests is False and "tests" not in task.nudged:
        task.nudged.add("tests")
        return (
            "最近一次 run_tests 未通过。请根据失败信息定位修复并重新运行 run_tests 复测；"
            "若确实无法修复，请说明具体阻塞原因后结束（任务将标记为受阻）。"
        )
    if has_steps and not task.readonly and task.mutated and tests is None and "verify" not in task.nudged:
        task.nudged.add("verify")
        return (
            "本次任务修改了工作区，但修改后尚未用 run_tests 运行相关测试。"
            "请运行真实的相关测试；若项目确实没有可运行的测试，请说明原因后结束（任务将标记为未验证）。"
        )
    if task.plan.open and "plan" not in task.nudged:
        task.nudged.add("plan")
        titles = "；".join(item["title"] for item in task.plan.open[:5])
        return (
            f"计划中仍有未完成项：{titles}。请继续完成，"
            "或用 update_plan 将不再需要的项标记为 skipped 后再结束。"
        )
    return None
