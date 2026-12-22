"""三路结构化查询构造器：从用户任务、失败断言与栈帧中分离词法项、符号目标与精简语义查询。"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

_IDENT_PART_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+")
_SUBWORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")
_PATH_TOKEN_RE = re.compile(
    r"(?:[\w.-]+[/\\])+[\w.-]+\.(?:py|js|jsx|ts|tsx|java|go|rs|rb|php|cs|cpp|c|h|hpp|swift|kt)"
    r"|\b[\w.-]+\.(?:py|js|jsx|ts|tsx|java|go|rs|rb|php|cs|cpp|c|h|hpp|swift|kt)\b"
)
_QUALIFIED_SYM_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
_CJK_RUN_RE = re.compile(r"[\u3400-\u9fff]+")

_EN_STOPWORDS = frozenset({
    "the", "and", "for", "with", "from", "that", "this", "into", "when", "then", "else",
    "true", "false", "none", "null", "self", "def", "class", "return", "import", "please",
    "file", "line", "code", "test", "tests", "error", "failed", "fix",
})
_CJK_STOP_CHARS = frozenset("的了是在有和与或把被让给请别不要修改文件代码函数问题结果当前旧新")


def split_identifier_subwords(identifier: str) -> list[str]:
    words: list[str] = []
    for chunk in identifier.replace(".", "_").split("_"):
        if not chunk:
            continue
        for sub in _SUBWORD_RE.findall(chunk):
            low = sub.lower()
            if (len(low) > 1 or low.isdigit()) and low not in _EN_STOPWORDS:
                words.append(low)
    return words


def extract_lexical_terms(text: str) -> list[str]:
    seen: dict[str, None] = {}
    for ident in _IDENT_PART_RE.findall(text):
        low = ident.lower()
        if len(low) > 2 and low not in _EN_STOPWORDS:
            seen.setdefault(low, None)
        for sub in split_identifier_subwords(ident):
            seen.setdefault(sub, None)

    for run in _CJK_RUN_RE.findall(text):
        cleaned = "".join(ch for ch in run if ch not in _CJK_STOP_CHARS)
        for i in range(max(0, len(cleaned) - 1)):
            seen.setdefault(cleaned[i : i + 2], None)
        if 2 <= len(cleaned) <= 4:
            seen.setdefault(cleaned, None)
    return list(seen.keys())


@dataclass(frozen=True)
class StructuredQuery:
    """供给关键词、符号图与向量三通道的结构化查询对象。"""

    lexical_terms: tuple[str, ...]
    symbol_targets: tuple[str, ...]
    mentioned_paths: tuple[str, ...]
    semantic_text: str

    @property
    def is_empty(self) -> bool:
        return not (self.lexical_terms or self.symbol_targets or self.mentioned_paths or self.semantic_text.strip())


class QueryBuilder:
    """拒绝将整段历史对话或长日志直接送入检索器，仅提取高信噪比的用户目标与最新错误信号。"""

    MAX_SEMANTIC_CHARS = 1_500

    def build(self, user_prompt: str, evidence_items: Sequence[Any] | None = None) -> StructuredQuery:
        prompt = (user_prompt or "").strip()
        # 若调用方传入拼接了旧对话的字符串，优先截取「当前任务：」之后的真实目标
        if "当前任务：\n" in prompt:
            prompt = prompt.split("当前任务：\n", 1)[1].strip()

        paths: dict[str, None] = {}
        symbols: dict[str, None] = {}
        error_snippets: list[str] = []

        for m in _PATH_TOKEN_RE.findall(prompt):
            paths.setdefault(m.replace("\\", "/").lstrip("./"), None)
        for sym in _QUALIFIED_SYM_RE.findall(prompt):
            if not sym.lower().endswith((".py", ".js", ".ts", ".json", ".md")):
                symbols.setdefault(sym, None)
                symbols.setdefault(sym.split(".")[-1], None)

        for ident in _IDENT_PART_RE.findall(prompt):
            if "_" in ident or (any(c.isupper() for c in ident[1:]) and len(ident) >= 3):
                symbols.setdefault(ident, None)
            if ident.startswith("test_") and len(ident) > 5:
                symbols.setdefault(ident[5:], None)

        for item in reversed(list(evidence_items or ())):
            ev_path = (item.get("path", "") if isinstance(item, dict) else getattr(item, "path", "")) or ""
            ev_text = (item.get("text", "") if isinstance(item, dict) else getattr(item, "text", "")) or ""
            ev_req = bool(item.get("required", False) if isinstance(item, dict) else getattr(item, "required", False))
            if ev_path:
                paths.setdefault(str(ev_path).replace("\\", "/").lstrip("./"), None)
            if ev_text and (ev_req or len(error_snippets) < 2):
                error_snippets.append(str(ev_text)[:400])
                for m in _PATH_TOKEN_RE.findall(ev_text):
                    paths.setdefault(m.replace("\\", "/").lstrip("./"), None)
                for ident in _IDENT_PART_RE.findall(ev_text):
                    if ident.startswith("test_") and len(ident) > 5:
                        symbols.setdefault(ident, None)
                        symbols.setdefault(ident[5:], None)
                    elif ("_" in ident or any(c.isupper() for c in ident[1:])) and ident.lower() not in _EN_STOPWORDS:
                        symbols.setdefault(ident, None)

        combined_signal = prompt + "\n" + "\n".join(error_snippets[:3])
        lexical = extract_lexical_terms(combined_signal)[:48]
        semantic_parts = [prompt[:900]]
        if error_snippets:
            semantic_parts.append(error_snippets[0][:500])
        semantic_text = "\n".join(p for p in semantic_parts if p).strip()[: self.MAX_SEMANTIC_CHARS]

        return StructuredQuery(
            lexical_terms=tuple(lexical),
            symbol_targets=tuple(list(symbols.keys())[:32]),
            mentioned_paths=tuple(list(paths.keys())[:16]),
            semantic_text=semantic_text,
        )
