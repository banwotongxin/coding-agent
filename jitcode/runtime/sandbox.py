"""分级沙箱底座：SandboxBackend 接口 + L1 本地受限 / L2 Worktree 副本 / L3 Docker 容器。"""
from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

from .guard import is_dangerous_command, sanitized_env
from .terminal import run_process

_DEFAULT_DOCKER_IMAGE = "python:3.12-slim"
_MIB = 1024 * 1024


@dataclass(frozen=True)
class CommandRequest:
    argv: tuple[str, ...]
    cwd: Path
    timeout_sec: int = 120
    env: dict[str, str] = field(default_factory=dict)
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


def _posix_limits():  # pragma: no cover - 仅在 POSIX 子进程启动时执行
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (2 * 1024 * _MIB, 2 * 1024 * _MIB))
        resource.setrlimit(resource.RLIMIT_FSIZE, (256 * _MIB, 256 * _MIB))
    except (ImportError, ValueError, OSError):
        pass


class LocalRestrictedSandbox:
    """L1 本地受限沙箱：shell=False + 高危命令拦截 + 密钥脱敏 + 进程树强杀 + POSIX 资源限额。"""

    def __init__(self, root: Path, cancel: threading.Event, level: str = "local"):
        self.root = Path(root)
        self.cancel = cancel
        self._level = level

    @property
    def level_name(self) -> str:
        return self._level

    def run(self, request: CommandRequest) -> CommandResult:
        reason = is_dangerous_command(request.argv)
        if reason:
            raise PermissionError(reason)
        cwd = Path(request.cwd)
        if not cwd.resolve().is_relative_to(self.root.resolve()):
            raise PermissionError("禁止在工作区外执行命令")
        env = sanitized_env(request.env)
        result = run_process(
            request.argv,
            cwd=cwd,
            env=env,
            timeout_sec=request.timeout_sec,
            cancel=self.cancel,
            preexec_fn=_posix_limits if os.name != "nt" else None,
        )
        return CommandResult(
            ok=result.ok,
            exit_code=result.exit_code,
            output=result.output,
            truncated=result.truncated,
            stream_highlights=result.stream_highlights,
            sandbox_level=self._level,
        )

    def cleanup(self) -> None:
        return None


class GitWorktreeSandbox:
    """L2 Git Worktree 影子副本沙箱：在临时隔离目录运行命令，主工作区毫发无损。"""

    def __init__(self, root: Path, cancel: threading.Event, *, include_untracked: bool = True):
        self.root = Path(root).resolve()
        self.cancel = cancel
        self.include_untracked = include_untracked
        self._shadow: Path | None = None
        self._created = False

    @property
    def level_name(self) -> str:
        return "worktree"

    @property
    def shadow_dir(self) -> Path | None:
        return self._shadow

    def _git(self, args: list[str], cwd: Path | None = None, timeout: int = 60) -> subprocess.CompletedProcess:
        env = sanitized_env({"GIT_TERMINAL_PROMPT": "0", "GIT_PAGER": "cat", "PAGER": "cat"})
        return subprocess.run(
            ["git", "--no-pager", *args],
            cwd=str(cwd or self.root),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    def _sync_workspace(self, shadow: Path) -> None:
        skip = {"__pycache__", "node_modules", ".venv", "venv", ".git", "dist", "build",
                ".mypy_cache", ".pytest_cache", ".idea", ".vscode"}
        from .guard import is_private_name

        synced: set[str] = set()
        for current, dirs, files in os.walk(self.root):
            dirs[:] = [d for d in dirs if d not in skip and not is_private_name(d)]
            rel_dir = Path(current).relative_to(self.root)
            target_dir = shadow / rel_dir
            target_dir.mkdir(parents=True, exist_ok=True)
            for filename in files:
                if is_private_name(filename):
                    continue
                src = Path(current) / filename
                if src.is_symlink():
                    continue
                dst = target_dir / filename
                try:
                    shutil.copy2(src, dst)
                    synced.add((rel_dir / filename).as_posix())
                except OSError:
                    continue
        keep = synced
        if not self.include_untracked:
            # 仅保留 Git 已跟踪/修改文件，移除影子中额外带过去的未跟踪文件
            tracked = self._git(["ls-files", "-z"]).stdout.split("\0")
            keep = {p for p in tracked if p} & synced
        # 主工作区已删除的受控文件同步从影子中移除（保留 worktree 的 .git 指针文件）
        for current, dirs, files in os.walk(shadow):
            if ".git" in dirs:
                dirs.remove(".git")
            for filename in files:
                path = Path(current) / filename
                rel = path.relative_to(shadow).as_posix()
                if rel == ".git" or rel in keep:
                    continue
                try:
                    path.unlink()
                except OSError:
                    pass

    def _ensure(self) -> Path:
        if self.cancel.is_set():
            raise InterruptedError("已取消")
        if self._shadow is not None and self._shadow.exists():
            try:
                self._sync_workspace(self._shadow)
            except OSError:
                pass
            return self._shadow
        check = self._git(["rev-parse", "--is-inside-work-tree"])
        if check.returncode != 0 or check.stdout.strip() != "true":
            raise RuntimeError("worktree 沙箱需要 Git 仓库（请先 git init 并提交，或切换为 local 模式）")
        head = self._git(["rev-parse", "--verify", "HEAD"])
        if head.returncode != 0:
            raise RuntimeError("worktree 沙箱需要至少一次提交（HEAD 不存在），请先提交或切换为 local 模式")
        tmp_root = Path(tempfile.mkdtemp(prefix="jitcode_sbx_"))
        shadow = tmp_root / "tree"
        add = self._git(["worktree", "add", "--detach", str(shadow), "HEAD"])
        if add.returncode != 0:
            shutil.rmtree(tmp_root, ignore_errors=True)
            raise RuntimeError("创建 worktree 影子副本失败：" + add.stdout.strip()[:400])
        try:
            self._sync_workspace(shadow)
        except OSError:
            pass
        self._shadow = shadow
        self._created = True
        return shadow

    def _container_cwd(self, shadow: Path, cwd: Path) -> Path:
        try:
            rel = Path(cwd).resolve().relative_to(self.root)
            candidate = shadow / rel
            if candidate.exists() and candidate.resolve().is_relative_to(shadow.resolve()):
                return candidate
        except (ValueError, OSError):
            pass
        return shadow

    def run(self, request: CommandRequest) -> CommandResult:
        reason = is_dangerous_command(request.argv)
        if reason:
            raise PermissionError(reason)
        shadow = self._ensure()
        cwd = self._container_cwd(shadow, request.cwd)
        env = sanitized_env(request.env)
        env["JITCODE_SANDBOX_ROOT"] = str(shadow)
        result = run_process(
            request.argv,
            cwd=cwd,
            env=env,
            timeout_sec=request.timeout_sec,
            cancel=self.cancel,
        )
        return CommandResult(
            ok=result.ok,
            exit_code=result.exit_code,
            output=result.output,
            truncated=result.truncated,
            stream_highlights=result.stream_highlights,
            sandbox_level="worktree",
        )

    def cleanup(self) -> None:
        shadow = self._shadow
        self._shadow = None
        if not self._created or shadow is None:
            return
        self._created = False
        try:
            self._git(["worktree", "remove", "--force", str(shadow)], timeout=30)
        except (OSError, subprocess.SubprocessError):
            pass
        tmp_root = shadow.parent
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        try:
            self._git(["worktree", "prune"], timeout=15)
        except (OSError, subprocess.SubprocessError):
            pass


class DockerContainerSandbox:
    """L3 Docker 容器强隔离沙箱：断网、资源硬限额、只读根文件系统、仅挂载工作区。"""

    def __init__(
        self,
        root: Path,
        cancel: threading.Event,
        *,
        image: str | None = None,
        docker_bin: str = "docker",
    ):
        self.root = Path(root).resolve()
        self.cancel = cancel
        self.image = image or os.getenv("JITCODE_DOCKER_IMAGE") or _DEFAULT_DOCKER_IMAGE
        self.docker_bin = docker_bin
        self._checked = False

    @property
    def level_name(self) -> str:
        return "docker"

    def ensure_engine(self) -> None:
        if self._checked:
            return
        if shutil.which(self.docker_bin) is None:
            raise RuntimeError("未检测到可用的 Docker 引擎，请启动 Docker 或显式切换为 local / worktree 模式")
        try:
            probe = subprocess.run(
                [self.docker_bin, "info", "--format", "{{.ServerVersion}}"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=15,
                env=sanitized_env(),
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        except (OSError, subprocess.SubprocessError):
            raise RuntimeError("未检测到可用的 Docker 引擎，请启动 Docker 或显式切换为 local / worktree 模式") from None
        if probe.returncode != 0:
            raise RuntimeError("未检测到可用的 Docker 引擎，请启动 Docker 或显式切换为 local / worktree 模式")
        self._checked = True

    def container_cwd(self, cwd: Path) -> str:
        try:
            rel = Path(cwd).resolve().relative_to(self.root)
        except (ValueError, OSError):
            return "/workspace"
        parts = [p for p in rel.parts if p not in (".", "..")]
        return "/workspace" + ("/" + "/".join(parts) if parts else "")

    def build_argv(self, request: CommandRequest) -> list[str]:
        network = "bridge" if request.allow_network else "none"
        argv = [
            self.docker_bin, "run", "--rm", "--init",
            f"--network={network}",
            "--cpus=2", "--memory=1024m", "--pids-limit=128",
            "--read-only", "--tmpfs", "/tmp:rw,noexec,size=256m",
            "-v", f"{self.root}:/workspace:rw",
            "-w", self.container_cwd(request.cwd),
        ]
        for key, value in request.env.items():
            argv.extend(["-e", f"{key}={value}"])
        argv.append(self.image)
        argv.extend(request.argv)
        return argv

    def run(self, request: CommandRequest) -> CommandResult:
        reason = is_dangerous_command(request.argv)
        if reason:
            raise PermissionError(reason)
        self.ensure_engine()
        env = sanitized_env({"DOCKER_HOST": os.environ.get("DOCKER_HOST", "")})
        if not env.get("DOCKER_HOST"):
            env.pop("DOCKER_HOST", None)
        result = run_process(
            self.build_argv(request),
            cwd=self.root,
            env=env,
            timeout_sec=min(3600, request.timeout_sec + 30),
            cancel=self.cancel,
        )
        return CommandResult(
            ok=result.ok,
            exit_code=result.exit_code,
            output=result.output,
            truncated=result.truncated,
            stream_highlights=result.stream_highlights,
            sandbox_level="docker",
        )

    def cleanup(self) -> None:
        return None


def create_sandbox(root: Path, cancel: threading.Event, mode: str | None = None) -> SandboxBackend:
    selected = (mode if mode is not None else os.getenv("JITCODE_SANDBOX_MODE", "local")).strip().lower() or "local"
    if selected in ("local", "l1"):
        return LocalRestrictedSandbox(root, cancel, level="local")
    if selected in ("worktree", "l2"):
        return GitWorktreeSandbox(root, cancel)
    if selected in ("docker", "l3"):
        return DockerContainerSandbox(root, cancel)
    raise ValueError(f"未知沙箱模式：{selected}（可选 local / worktree / docker）")
