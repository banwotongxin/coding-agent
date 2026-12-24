"""Git 助手：防卡死、防注入、防隐私泄露的只读 Git 工具集与变更集导出。"""
from __future__ import annotations

import re
import threading
from pathlib import Path
from typing import Any

from .guard import PRIVATE, PathGuard, PermissionBroker, is_private_name, sanitized_env
from .terminal import run_process

_COMMIT_RE = re.compile(r"^(?:[0-9a-fA-F]{4,64}|HEAD(?:~\d+)?)$")


def _exclude_pathspecs() -> list[str]:
    specs: list[str] = []
    for pattern in PRIVATE:
        specs.append(":(exclude,icase,glob)**/" + pattern)
        specs.append(":(exclude,icase,glob)**/" + pattern + "/**")
    return specs


def _line_is_private(line: str) -> bool:
    if line.startswith("##"):
        return False
    body = line[3:].strip() if len(line) > 3 else line.strip()
    body = body.strip('"')
    candidates = [body]
    if " -> " in body:
        left, right = body.split(" -> ", 1)
        candidates = [left.strip('"'), right.strip('"')]
    for candidate in candidates:
        parts = candidate.replace("\\", "/").split("/")
        if any(is_private_name(part) for part in parts if part):
            return True
    return False


class GitOps:
    """只读 Git 工具箱：统一 --no-pager / --no-ext-diff / --no-textconv。"""

    def __init__(self, guard: PathGuard, broker: PermissionBroker, timeout_sec: int = 30):
        self.guard = guard
        self.broker = broker
        self.root = guard.root
        self.timeout_sec = timeout_sec

    def _git(self, args: list[str], timeout: int | None = None) -> dict[str, Any]:
        self.broker.check()
        env = sanitized_env({
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_PAGER": "cat",
            "PAGER": "cat",
            "GIT_OPTIONAL_LOCKS": "0",
            "LC_ALL": "C.UTF-8",
        })
        result = run_process(
            ["git", "--no-pager", *args],
            cwd=self.root,
            env=env,
            timeout_sec=timeout or self.timeout_sec,
            cancel=self.broker.cancel,
            name="git",
        )
        payload: dict[str, Any] = {
            "ok": result.ok,
            "output": result.output,
            "exit_code": result.exit_code,
            "truncated": result.truncated,
        }
        if result.stream_highlights:
            payload["stream_highlights"] = result.stream_highlights
        return payload

    def status(self) -> dict[str, Any]:
        payload = self._git(["status", "--porcelain=v1", "-b"])
        lines = [line for line in payload["output"].splitlines() if line and not _line_is_private(line)]
        payload["output"] = "\n".join(lines)
        return payload

    def diff(self, path: str = ".", staged: bool = False) -> dict[str, Any]:
        if not isinstance(path, str) or path.startswith("-"):
            raise ValueError("path 不能以短横线开头")
        safe_path = self.guard.resolve(path)
        rel = self.guard.relative(safe_path) if safe_path != self.root else "."
        args = ["diff", "--no-ext-diff", "--no-textconv", "--no-renames"]
        if staged:
            args.append("--cached")
        args.append("--")
        args.append("." if rel == "." else ":(literal)" + rel)
        args.extend(_exclude_pathspecs())
        return self._git(args)

    def log(self, n: int = 10) -> dict[str, Any]:
        if type(n) is not int or not 1 <= n <= 30:
            raise ValueError("n 必须在 1 到 30 之间")
        return self._git(["log", "-n", str(n), "--oneline", "--no-decorate"])

    def show(self, commit: str) -> dict[str, Any]:
        if not isinstance(commit, str) or not _COMMIT_RE.match(commit):
            raise ValueError("commit 仅允许十六进制哈希或 HEAD~k")
        args = [
            "show", "--no-ext-diff", "--no-textconv", "--no-renames",
            "--format=fuller", commit, "--", ".",
        ]
        args.extend(_exclude_pathspecs())
        return self._git(args)

    def change_set(self) -> dict[str, str]:
        """导出工作区只读变更集：状态简表 + 未暂存补丁。"""
        status = self.status()
        diff = self.diff(".")
        return {"status": status["output"], "diff": diff["output"]}
