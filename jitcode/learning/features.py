"""D1 特征工程：项目密钥脱敏词元、非空集合相似度与细粒度动作签名。

本模块只包含纯函数与常量，不访问文件系统、不执行命令，是 D 模块可独立单测的内核。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from fnmatch import fnmatchcase
from typing import Any, Iterable

# 特征版本：当词元化/签名规则发生不兼容演进时递增，便于跨版本硬隔离与迁移。
FEATURE_VERSION = "d1-v1"

# 单条任务/状态最多保留的关键词元数量；超长疑似 Base64 乱码串直接丢弃。
MAX_TOKENS = 128
MAX_TOKEN_LENGTH = 64

# 只读工具白名单：rank() 只允许重排这批无副作用工具，其余一律原样放行。
READONLY_TOOLS = frozenset(
    {
        "list_dir",
        "search",
        "read_file",
        "git_status",
        "git_diff",
        "git_log",
        "git_show",
        "sandbox_status",
    }
)

_DOC_SUFFIXES = frozenset(
    {".md", ".txt", ".rst", ".toml", ".cfg", ".ini", ".yaml", ".yml", ".json", ".csv"}
)
_RESTRICTED_PATTERNS = (
    ".git", ".ssh", ".aws", ".gnupg", ".azure", ".kube", ".env*", "*.env",
    ".netrc", ".npmrc", ".pypirc", ".git-credentials", "id_rsa*", "id_ed25519*",
    "id_ecdsa*", "id_dsa*", "*secret*", "*credential*", "*.pem", "*.key",
    "*.p12", "*.pfx", "*.jks", "*.keystore", ".jitcode",
)
_SOURCE_SUFFIXES = frozenset(
    {
        ".py", ".js", ".ts", ".jsx", ".tsx", ".mjs", ".cjs",
        ".java", ".go", ".rs", ".rb", ".cs", ".c", ".h", ".cpp", ".cc", ".hpp",
        ".swift", ".kt", ".kts", ".php", ".sh", ".ps1",
    }
)

# 纯标识符（函数/类/变量名，允许点号或 :: 分隔的限定名），用于区分精准符号搜索。
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:[.:]{1,2}[A-Za-z_][A-Za-z0-9_]*)*$")

# 报错堆栈中的源码路径：File "cart.py", line 12 / File "D:/proj/cart.py"
_TRACEBACK_FILE_RE = re.compile(
    r'File\s+"([^"]+\.(?:py|js|ts|jsx|tsx|java|go|rs|rb|cs|cpp|c|h|hpp|swift|kt|php))"',
    re.IGNORECASE,
)
# 普通文本里出现的源码相对路径（如 AssertionError at cart.py:42）。
_ANY_SOURCE_PATH_RE = re.compile(
    r"(?<![\w./\\-])([A-Za-z0-9_./\\\- ]+?\.(?:py|js|ts|jsx|tsx|java|go|rs|rb|cs|cpp|c|h|hpp|swift|kt|php))(?:[:\d]|$)",
    re.IGNORECASE,
)

# 受控中文动作名称白名单：hints() 的所有措辞只能来自这张表，杜绝提示词注入。
ACTION_LABELS: dict[str, str] = {
    "read_file:error_target": "读取报错定位源码",
    "read_file:test": "读取测试代码",
    "read_file:source": "读取源码实现",
    "read_file:doc_config": "读取文档或配置",
    "read_file:restricted": "读取受限路径",
    "read_file": "读取文件",
    "search:symbol": "按符号精准搜索",
    "search:text": "全文关键字搜索",
    "search": "搜索代码",
    "list_dir:root": "查看项目根目录",
    "list_dir:subdir": "浏览子目录",
    "list_dir:restricted": "查看受限目录",
    "list_dir": "查看目录",
    "git_status": "查看 Git 状态",
    "git_diff": "查看 Git 差异",
    "git_log": "查看提交历史",
    "git_show": "查看指定提交",
    "sandbox_status": "查看沙箱状态",
    "run_tests": "运行测试",
    "edit_file": "编辑文件",
    "write_file": "写入文件",
    "delete_file": "删除文件",
    "rename_file": "重命名文件",
    "run_command": "执行命令",
}


def project_key(project_hash: str) -> bytes:
    """把项目哈希转成 BLAKE2b 所需的 key 字节（同一项目稳定，跨项目指纹隔离）。"""
    try:
        key = bytes.fromhex(project_hash)
    except (ValueError, TypeError):
        key = hashlib.sha256(str(project_hash).encode("utf-8")).digest()
    if len(key) < 16:
        key = hashlib.sha256(key).digest()
    return key[:32]


def extract_tokens(text: Any, key: bytes) -> set[str]:
    """提取文本词元并用项目专属 key 做 BLAKE2b 脱敏，返回不可逆指纹集合。

    - 中文按单字切分，英文/数字按下划线标识符切分并统一小写；
    - 过滤长度 > 64 的疑似 Base64/密钥长串；
    - 最多保留前 ``MAX_TOKENS`` 个词元。
    """
    if not isinstance(text, str) or not text:
        return set()
    words = re.findall(r"[\u3400-\u9fff]|[a-z0-9_]+", text.casefold())
    tokens: set[str] = set()
    for word in words:
        if len(word) > MAX_TOKEN_LENGTH:
            continue
        tokens.add(hashlib.blake2b(word.encode("utf-8"), key=key, digest_size=10).hexdigest())
        if len(tokens) >= MAX_TOKENS:
            break
    return tokens


def tokens_to_json(tokens: Iterable[str]) -> str:
    """统一的经验库 token 集合序列化格式（排序后稳定可复现）。"""
    return json.dumps(sorted(tokens), ensure_ascii=False)


def nonempty_jaccard(left: set[str], right: set[str]) -> float | None:
    """非空 Jaccard：任一集合为空时返回 ``None`` 表示“特征缺失”，由调用方做权重重归一化。

    关键修复：两个空集合（例如任务第 1 轮都还没有工具输出）绝不能算成 1.0 的假相似。
    """
    if not left or not right:
        return None
    union = left | right
    if not union:
        return None
    return len(left & right) / len(union)


def weighted_trace_similarity(
    left: list[Any] | tuple[Any, ...],
    right: list[Any] | tuple[Any, ...],
    decay: float = 0.6,
) -> float | None:
    """近期操作轨迹的指数衰减加权相似度。

    序列按“最近一步在前”排列，第 i 步权重为 ``decay ** i``。
    - 两边都为空：返回 ``None``（无轨迹证据，按缺失特征处理，不虚构满分）；
    - 仅一边为空：返回 0.0（有轨迹对无轨迹，完全不匹配）。
    """
    if not left and not right:
        return None
    if not left or not right:
        return 0.0
    size = max(len(left), len(right))
    matched = 0.0
    for i in range(min(len(left), len(right))):
        if left[i] == right[i]:
            matched += decay ** i
    denominator = sum(decay ** i for i in range(size))
    return matched / denominator if denominator > 0 else 0.0


def normalize_path(path: Any) -> str:
    """把工具参数中的路径归一化为小写、正斜杠形式，便于跨平台比较。"""
    if not isinstance(path, str) or not path:
        return ""
    return path.replace("\\", "/").strip().casefold()


def _is_restricted_path(raw_path: Any, norm_path: str) -> bool:
    if not isinstance(raw_path, str) or not norm_path:
        return False
    if raw_path.startswith(("/", "\\")) or ":" in raw_path or "\x00" in raw_path:
        return True
    parts = [p for p in norm_path.split("/") if p and p != "."]
    for part in parts:
        if part == ".." or any(fnmatchcase(part, pat) for pat in _RESTRICTED_PATTERNS):
            return True
    return False


def extract_error_files(history: list[dict[str, Any]] | None) -> set[str]:
    """从最近工具输出（通常是测试报错堆栈）中提取嫌疑源码文件集合。

    返回的每个元素同时包含完整相对路径与 basename 两种形态，方便后缀/文件名匹配。
    只读取内存中的历史摘要，不访问文件系统。
    """
    files: set[str] = set()
    if not history:
        return files
    for step in history[-6:]:
        output = step.get("output") if isinstance(step, dict) else None
        if not isinstance(output, str) or not output:
            continue
        cleaned = output.replace('\\"', '"').replace("\\\\", "/")
        candidates = list(_TRACEBACK_FILE_RE.findall(cleaned))
        candidates.extend(m.group(1) for m in _ANY_SOURCE_PATH_RE.finditer(cleaned))
        for raw in candidates:
            norm = normalize_path(raw.strip())
            if not norm:
                continue
            files.add(norm)
            files.add(os.path.basename(norm))
    return files


def _is_test_path(norm_path: str, name: str) -> bool:
    parts = [p for p in norm_path.split("/") if p]
    if any("test" in part for part in parts[:-1]):
        return True
    return "test" in name


def _matches_error_file(norm_path: str, base_name: str, error_files: set[str]) -> bool:
    if not error_files:
        return False
    if norm_path in error_files or base_name in error_files:
        return True
    for candidate in error_files:
        if "/" in candidate and (norm_path.endswith("/" + candidate) or candidate.endswith("/" + norm_path)):
            return True
    return False


def extract_action_role(
    name: str,
    args: dict[str, Any] | None = None,
    error_files: set[str] | None = None,
) -> str:
    """提取细粒度动作角色标签（不含工具名前缀）；无需细分时返回空串。"""
    tool = (name or "").strip()
    args = args if isinstance(args, dict) else {}
    error_files = error_files or set()

    if tool == "read_file":
        raw_path = args.get("path")
        norm_path = normalize_path(raw_path)
        if not norm_path:
            return ""
        if _is_restricted_path(raw_path, norm_path):
            return "restricted"
        base_name = os.path.basename(norm_path)
        if _is_test_path(norm_path, base_name):
            return "test"
        if _matches_error_file(norm_path, base_name, error_files):
            return "error_target"
        suffix = os.path.splitext(base_name)[1]
        if suffix in _DOC_SUFFIXES:
            return "doc_config"
        if suffix in _SOURCE_SUFFIXES:
            return "source"
        # 未知后缀的可读文件按普通源码/资料浏览处理。
        return "source"

    if tool == "search":
        query = args.get("query", args.get("text", ""))
        if isinstance(query, str) and query.strip():
            token = query.strip()
            if _IDENTIFIER_RE.match(token):
                return "symbol"
            return "text"
        return ""

    if tool == "list_dir":
        raw_path = args.get("path", ".")
        norm_path = normalize_path(raw_path)
        if _is_restricted_path(raw_path, norm_path):
            return "restricted"
        if norm_path in ("", ".", "./"):
            return "root"
        return "subdir"

    return ""


def extract_action_signature(
    name: str,
    args: dict[str, Any] | None = None,
    error_files: set[str] | None = None,
) -> str:
    """返回 ``工具名:角色`` 复合签名（如 ``read_file:error_target``），无角色时退化为工具名。"""
    tool = (name or "").strip()
    role = extract_action_role(tool, args, error_files)
    return f"{tool}:{role}" if role else tool


def action_base(signature: str) -> str:
    """取复合签名的基础工具名（``read_file:test`` -> ``read_file``）。"""
    if not isinstance(signature, str):
        return ""
    return signature.split(":", 1)[0]


def action_label(signature: str) -> str:
    """把动作签名翻译成受控中文短名；未知签名回退到基础工具名白名单或通用措辞。"""
    if signature in ACTION_LABELS:
        return ACTION_LABELS[signature]
    base = action_base(signature)
    if base in ACTION_LABELS:
        return ACTION_LABELS[base]
    return "相关操作"
