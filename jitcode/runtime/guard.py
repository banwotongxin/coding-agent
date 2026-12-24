"""安全保镖：路径越界检查、隐私黑名单、.gitignore 过滤、高危命令审计、审批与环境脱敏。"""
from __future__ import annotations

import os
import re
import stat
import threading
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PureWindowsPath
from typing import Callable

PRIVATE = (
    ".git", ".ssh", ".aws", ".gnupg", ".azure", ".kube", ".env*", "*.env",
    ".netrc", ".npmrc", ".pypirc", ".git-credentials", "id_rsa*", "id_ed25519*",
    "id_ecdsa*", "id_dsa*", "*secret*", "*credential*", "*.pem", "*.key",
    "*.p12", "*.pfx", "*.jks", "*.keystore", ".jitcode",
)
_PRIVATE = PRIVATE

SKIP_SCAN_DIRS = frozenset({
    "__pycache__", "node_modules", ".venv", "venv", ".git", "dist", "build",
    ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "wsl-root",
    ".screenshots", ".trae",
})
_SKIP_SCAN_DIRS = SKIP_SCAN_DIRS

_INDEXABLE_SUFFIXES = frozenset({
    ".py", ".md", ".txt", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg",
    ".js", ".jsx", ".ts", ".tsx", ".java", ".go", ".rs", ".rb", ".php", ".cs",
    ".c", ".h", ".cpp", ".hpp", ".swift", ".kt", ".sql", ".html", ".css", ".vue",
})
INDEXABLE_SUFFIXES = _INDEXABLE_SUFFIXES

_DANGEROUS_NAMES = frozenset({
    "format", "format.com", "mkfs", "mkfs.ext4", "mkfs.xfs", "diskpart",
    "shutdown", "reboot", "poweroff",
})
_SHELL_BINARIES = frozenset({
    "sh", "bash", "zsh", "dash", "ksh", "fish", "cmd", "cmd.exe",
    "powershell", "powershell.exe", "pwsh", "pwsh.exe",
})
_DESTRUCTIVE_CMD_RE = re.compile(
    r"(?i)(remove-item[^\n]*-(?:recurse|r)\b[^\n]*(?:[a-z]:\\|/|~)"
    r"|rm\s+-[a-z]*(?:rf|fr)[a-z]*\s+(?:/\*?|~|[a-z]:\\?)(?:\s|$)"
    r"|del\s+/[a-z]\s+/[sq]\s+[a-z]:\\)"
)
_PIPE_EXEC_RE = re.compile(
    r"(?i)(curl|wget|invoke-webrequest|iwr)\b[^\n]*\|\s*(sh|bash|zsh|pwsh|powershell|iex)\b"
)
_SHELL_HIGH_RISK_RE = re.compile(
    r"(?i)(?:^|[;&|]\s*)(rm\s+-[a-z]*(?:rf|fr)|del\s+/|format\b|shutdown\b|mkfs\b|remove-item[^\n]*-recurse)"
)
_LINE_BREAK_RE = re.compile(r"[\r\n]")


def is_private_name(name: str) -> bool:
    folded = name.casefold()
    return any(fnmatchcase(folded, pat.casefold()) for pat in PRIVATE)


def is_dangerous_command(argv: list[str] | tuple[str, ...]) -> str:
    """静态审计命令；命中高危规则时返回中文拒绝原因，安全时返回空串。"""
    if not argv:
        return "命令为空"
    head = Path(str(argv[0]).replace("\\", "/")).name.lower()
    if head in _DANGEROUS_NAMES:
        return f"禁止执行高危系统命令：{argv[0]}"
    joined = " ".join(str(a) for a in argv)
    if _DESTRUCTIVE_CMD_RE.search(joined):
        return "禁止针对工作区外执行递归强制删除"
    lowered = [str(a).lower() for a in argv[1:]]
    if any("encodedcommand" in a for a in lowered):
        return "禁止使用编码命令执行"
    if _PIPE_EXEC_RE.search(joined):
        return "禁止下载后直接管道执行"
    if head in _SHELL_BINARIES:
        return "禁止通过系统外壳执行命令，请直接传入程序与参数数组"
    for arg in lowered:
        if _SHELL_HIGH_RISK_RE.search(arg):
            return "禁止执行高危破坏性命令"
    return ""


def sanitized_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """环境变量最小白名单，剔除所有密钥/令牌/凭证类变量。"""
    allow_exact = {
        "PATH", "PATHEXT", "PYTHONPATH", "PYTHONIOENCODING", "SYSTEMROOT", "WINDIR",
        "TEMP", "TMP", "HOME", "USERPROFILE", "COMSPEC", "SYSTEMDRIVE", "LANG",
        "LC_ALL", "TERM", "SHELL", "PWD", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA",
        "PROGRAMFILES", "PROGRAMFILES(X86)", "COMMONPROGRAMFILES", "OS",
        "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "PREFIX",
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
        "JITCODE_SANDBOX_MODE", "JITCODE_DOCKER_IMAGE",
    }
    secret_suffixes = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_CREDENTIAL")
    result: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if upper.endswith(secret_suffixes):
            continue
        if upper in allow_exact or os.name == "nt" and upper.startswith(("SYSTEM", "WINDIR")):
            result[key] = value
        elif key in {"PATH", "PYTHONPATH", "SYSTEMROOT", "TEMP", "HOME", "USERPROFILE"}:
            result[key] = value
    if extra:
        for key, value in extra.items():
            if not key.upper().endswith(secret_suffixes):
                result[key] = value
    return result


@dataclass(frozen=True)
class _IgnoreRule:
    pattern: str
    negated: bool
    dir_only: bool
    anchored: bool


class GitIgnore:
    """轻量 .gitignore 匹配器：支持注释、否定规则、目录规则、/ 锚定与常见通配。"""

    def __init__(self, rules: tuple[_IgnoreRule, ...] = ()):
        self._rules = rules

    @classmethod
    def load(cls, root: Path) -> "GitIgnore":
        path = root / ".gitignore"
        try:
            if not path.is_file() or path.is_symlink():
                return cls()
            info = path.lstat()
            if info.st_nlink > 1:
                return cls()
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return cls()
        rules: list[_IgnoreRule] = []
        for raw in text.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            negated = line.startswith("!")
            if negated:
                line = line[1:].strip()
            if not line:
                continue
            anchored = line.startswith("/")
            line = line.lstrip("/")
            dir_only = line.endswith("/")
            line = line.rstrip("/")
            if line:
                rules.append(_IgnoreRule(line, negated, dir_only, anchored))
        return cls(tuple(rules))

    @property
    def empty(self) -> bool:
        return not self._rules

    @staticmethod
    def _match_one(rel_path: str, is_dir: bool, rule: _IgnoreRule) -> bool:
        parts = rel_path.split("/")
        pattern = rule.pattern
        if "/" in pattern or rule.anchored:
            candidates = [rel_path]
            if not rule.anchored:
                candidates += ["/".join(parts[i:]) for i in range(1, len(parts))]
            if rule.dir_only:
                candidates += ["/".join(parts[:j]) for j in range(1, len(parts) + (1 if is_dir else 0))]
            return any(fnmatchcase(c, pattern) for c in candidates)
        if rule.dir_only:
            names = parts if is_dir else parts[:-1]
            return any(fnmatchcase(name, pattern) for name in names)
        return any(fnmatchcase(part, pattern) for part in parts)

    def is_ignored(self, rel_path: str, is_dir: bool = False) -> bool:
        if not self._rules:
            return False
        rel = rel_path.replace("\\", "/").strip("/")
        ignored = False
        for rule in self._rules:
            if self._match_one(rel, is_dir, rule):
                ignored = not rule.negated
        return ignored


class PathGuard:
    """五层路径安检漏斗：相对路径、敏感名单、Windows 陷阱、逐级 lstat 防链接、落点复核。"""

    def __init__(self, root: Path, check: Callable[[], None]):
        self.root = root
        self._check = check
        self.gitignore = GitIgnore.load(root)

    def refresh_gitignore(self) -> None:
        self.gitignore = GitIgnore.load(self.root)

    def relative(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def resolve(self, path: str) -> Path:
        self._check()
        if (
            not isinstance(path, str)
            or not path
            or PureWindowsPath(path).anchor
            or ":" in path
            or "\x00" in path
            or path.startswith(("/", "\\"))
        ):
            raise PermissionError("仅接受项目相对路径")
        if len(path) > 4096 or _LINE_BREAK_RE.search(path):
            raise PermissionError("非法路径")
        p = self.root
        is_root_request = path.strip() in (".", "./")
        for part in Path(path).parts:
            if part in ("", "."):
                continue
            if part == "..":
                raise PermissionError("路径越界或包含链接")
            if (
                part.endswith((" ", "."))
                or "\\" in part
                or any(ord(c) < 32 for c in part)
                or is_private_name(part)
                or (os.name == "nt" and ("~" in part or PureWindowsPath(part).is_reserved()))
            ):
                raise PermissionError("禁止访问受保护路径")
            p = p / part
            try:
                info = p.lstat()
            except FileNotFoundError:
                continue
            if (
                getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or not (stat.S_ISDIR(info.st_mode) or (stat.S_ISREG(info.st_mode) and info.st_nlink == 1))
            ):
                raise PermissionError("禁止链接或特殊文件")
        resolved = p.resolve()
        if resolved != p or (resolved == self.root and not is_root_request) or not resolved.is_relative_to(self.root):
            raise PermissionError("路径越界或包含链接")
        return resolved

    def children(self, base: Path, *, skip_ignored: bool = True) -> list[Path]:
        out: list[Path] = []
        for child in sorted(base.iterdir()):
            self._check()
            if child.name in SKIP_SCAN_DIRS or is_private_name(child.name):
                continue
            try:
                safe = self.resolve(self.relative(child))
            except (OSError, ValueError, PermissionError):
                continue
            if skip_ignored:
                is_dir = safe.is_dir()
                if self.gitignore.is_ignored(self.relative(safe), is_dir):
                    continue
            out.append(safe)
        return out

    def check_auth_meta(self, path: str) -> None:
        """审批回调前的纯字符串安全审计，不泄露受保护文件内容。"""
        if not path or PureWindowsPath(path).anchor or ":" in path or "\x00" in path:
            raise PermissionError("仅接受项目相对路径")
        for part in Path(path).parts:
            if part == "..":
                raise PermissionError("路径越界或包含链接")
            if is_private_name(part) or (
                os.name == "nt" and (part.endswith((" ", ".")) or "~" in part or PureWindowsPath(part).is_reserved())
            ):
                raise PermissionError("禁止访问受保护路径")


class PermissionBroker:
    """统一审批入口：只读或拒绝时抛 PermissionError，取消时抛 InterruptedError。"""

    def __init__(self, approve: Callable[[str], bool], cancel: threading.Event, readonly: bool):
        self.approve, self.cancel, self.readonly = approve, cancel, readonly

    def check(self) -> None:
        if self.cancel.is_set():
            raise InterruptedError("已取消")

    def confirm(self, description: str) -> None:
        self.check()
        if self.readonly or not self.approve(description):
            raise PermissionError("只读或未获批准")
        self.check()
