"""工具执行与安全执行环境子包：对外门面 Runtime 及兼容导出。"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Iterable

from ..domain.coordinates import FileSnapshot, FileStat
from .fs_ops import ChangeJournal, FileEditRecord, FileOps, _patch, patch_text
from .git_ops import GitOps
from .guard import (
    INDEXABLE_SUFFIXES,
    PRIVATE,
    SKIP_SCAN_DIRS,
    GitIgnore,
    PathGuard,
    PermissionBroker,
    is_dangerous_command,
    sanitized_env,
)
from .registry import READ_TOOLS, _SPECS, available_tools, is_known, is_read, tool_spec, validate_arguments
from .sandbox import (
    CommandRequest,
    CommandResult,
    DockerContainerSandbox,
    GitWorktreeSandbox,
    LocalRestrictedSandbox,
    SandboxBackend,
    create_sandbox,
)
from .terminal import KEY_LINE_RE, RunResult, decode_prefix, evidence_items, run_process

_PRIVATE = PRIVATE
_READ = READ_TOOLS


class Runtime:
    """C 模块对外门面：统一工具执行、WorkspaceReaderPort 只读端口与审批撤销。"""

    def __init__(self, root: Path, approve: Callable[[str], bool], cancel: threading.Event, readonly: bool):
        self.root = Path(root).resolve(strict=True)
        if not self.root.is_dir():
            raise NotADirectoryError(root)
        self.approve, self.cancel, self.readonly = approve, cancel, readonly
        self.broker = PermissionBroker(approve, cancel, readonly)
        self.guard = PathGuard(self.root, self.broker.check)
        self.journal = ChangeJournal()
        self.fs = FileOps(self.guard, self.journal, self.broker)
        self.git = GitOps(self.guard, self.broker)
        self.sandbox: SandboxBackend = create_sandbox(self.root, self.cancel)
        self.tools = available_tools(readonly)
        norm_root = os.path.normcase(str(self.root))
        self._workspace_id = hashlib.sha256(os.fsencode(norm_root)).hexdigest()[:24]

    # --- 会话撤销账本兼容属性 ---

    @property
    def changes(self) -> dict[str, list[str | None]]:
        return self.journal.to_legacy_dict()

    @changes.setter
    def changes(self, data: Any) -> None:
        self.journal = ChangeJournal.from_legacy_dict(data)
        self.fs.journal = self.journal

    # --- WorkspaceReaderPort 公开只读接口 ---

    @property
    def workspace_id(self) -> str:
        return self._workspace_id

    def list_authorized_files(self) -> Iterable[FileStat]:
        return self.fs.list_authorized_files()

    def stat_authorized_file(self, rel_path: str) -> FileStat | None:
        return self.fs.stat_authorized_file(rel_path)

    def read_authorized_file(self, rel_path: str) -> FileSnapshot | None:
        return self.fs.read_authorized_file(rel_path)

    # --- 工具调度 ---

    def _confirm(self, description: str) -> None:
        self.broker.confirm(description)

    def execute(self, name: str, args: dict) -> dict:
        self.broker.check()
        if not is_known(name) or (self.readonly and not is_read(name)):
            raise PermissionError("未知工具或只读模式禁止此操作")
        checked = validate_arguments(name, args)
        if name in ("run_command", "run_tests"):
            return self._run(name, checked["argv"], checked.get("timeout", 120))
        if name == "list_dir":
            output = self.fs.list_dir(checked.get("path", "."))
        elif name == "read_file":
            output = self.fs.read_file(checked["path"], checked.get("start", 1), checked.get("end"))
        elif name == "search":
            output = self.fs.search(checked["query"], checked.get("path", "."))
        elif name == "edit_file":
            output = self.fs.edit_file(
                checked["path"], checked["old"], checked["new"],
                checked.get("start_line"), checked.get("end_line"),
            )
        elif name == "write_file":
            output = self.fs.write_file(checked["path"], checked["content"], checked.get("overwrite", False))
        elif name == "delete_file":
            output = self.fs.delete_file(checked["path"])
        elif name == "rename_file":
            output = self.fs.rename_file(checked["path"], checked["new_path"])
        elif name == "git_status":
            return self.git.status()
        elif name == "git_diff":
            return self.git.diff(checked.get("path", "."), checked.get("staged", False))
        elif name == "git_log":
            return self.git.log(checked.get("n", 10))
        elif name == "git_show":
            return self.git.show(checked["commit"])
        elif name == "sandbox_status":
            return {"ok": True, "output": self._sandbox_status()}
        else:  # pragma: no cover - registry 已穷举
            raise PermissionError("未知工具或只读模式禁止此操作")
        return {"ok": True, "output": output}

    def _sandbox_status(self) -> str:
        level = self.sandbox.level_name
        detail = {
            "local": "本地受限沙箱：shell=False + 高危命令拦截 + 密钥脱敏 + 进程树强杀",
            "worktree": "Git Worktree 影子副本沙箱：命令在临时副本运行，不污染主工作区",
            "docker": "Docker 容器强隔离沙箱：默认断网 + CPU/内存/进程数限额 + 只读根文件系统",
        }.get(level, level)
        shadow = getattr(self.sandbox, "shadow_dir", None)
        info = {"sandbox_level": level, "description": detail, "shadow_dir": str(shadow) if shadow else None}
        return json.dumps(info, ensure_ascii=False)

    def _run(self, name: str, argv: list[str], timeout: int = 120) -> dict:
        if timeout > 3600:
            raise ValueError("超时超过 3600 秒")
        self.broker.check()
        reason = is_dangerous_command(argv)
        if reason:
            raise PermissionError(reason)
        level = self.sandbox.level_name
        if level == "local":
            env_note = "本地受限沙箱（非操作系统级隔离）"
        elif level == "worktree":
            env_note = "Git Worktree 影子副本沙箱（不修改主工作区）"
        else:
            env_note = "Docker 容器强隔离沙箱（默认断网、资源硬限额）"
        description = (
            f"{name} 将在 {env_note} 执行。\n"
            f"目录：{self.root}，超时：{timeout} 秒，沙箱级别：{level}\n"
            f"argv: {json.dumps(argv, ensure_ascii=False)}"
        )
        self.broker.confirm(description)
        request = CommandRequest(
            argv=tuple(argv),
            cwd=self.root,
            timeout_sec=timeout,
            env={},
            allow_network=False,
        )
        result = self.sandbox.run(request)
        payload: dict[str, Any] = {
            "ok": result.ok,
            "exit_code": result.exit_code,
            "output": result.output,
            "truncated": result.truncated,
            "sandbox_level": result.sandbox_level,
        }
        if result.stream_highlights:
            payload["stream_highlights"] = result.stream_highlights
            payload["evidence"] = evidence_items(name, RunResult(
                ok=result.ok,
                exit_code=result.exit_code,
                output=result.output,
                truncated=result.truncated,
                stream_highlights=result.stream_highlights,
            ))
        return payload

    # --- 差异与撤销 ---

    def diff(self) -> str:
        return self.fs.diff()

    def undo(self) -> str:
        return self.fs.undo()

    def undo_all(self) -> str:
        return self.fs.undo_all()

    def undo_last(self, steps: int = 1) -> str:
        return self.fs.undo_last(steps)

    def cleanup(self) -> None:
        try:
            self.sandbox.cleanup()
        except Exception:
            pass

    def __del__(self) -> None:  # pragma: no cover - 析构兜底清理影子副本
        try:
            self.cleanup()
        except Exception:
            pass


__all__ = [
    "Runtime",
    "ChangeJournal",
    "FileEditRecord",
    "FileOps",
    "GitOps",
    "GitIgnore",
    "PathGuard",
    "PermissionBroker",
    "CommandRequest",
    "CommandResult",
    "SandboxBackend",
    "LocalRestrictedSandbox",
    "GitWorktreeSandbox",
    "DockerContainerSandbox",
    "create_sandbox",
    "_PRIVATE",
    "_READ",
    "_SPECS",
    "_patch",
    "patch_text",
]
