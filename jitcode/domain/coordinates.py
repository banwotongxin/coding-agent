"""统一坐标契约、文件快照与确定性标识工具。

全链路行号区间统一采用 1-based 双端闭区间 LineSpan(start_line, end_line)。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence


def stable_id(prefix: str, *parts: object, digest_size: int = 10) -> str:
    """生成跨进程、跨平台完全一致的确定性短 ID（不受 PYTHONHASHSEED 影响）。"""
    hasher = hashlib.blake2b(digest_size=digest_size)
    for index, part in enumerate(parts):
        if index:
            hasher.update(b"\x00")
        hasher.update(str(part).encode("utf-8", errors="replace"))
    return f"{prefix}_{hasher.hexdigest()}"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def normalize_rel_path(path: str) -> str:
    cleaned = str(path or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


@dataclass(frozen=True, order=True)
class LineSpan:
    """1-based 双端闭区间 [start_line, end_line]。单行第 10 行表示为 LineSpan(10, 10)。"""

    start_line: int
    end_line: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.start_line, bool)
            or isinstance(self.end_line, bool)
            or not isinstance(self.start_line, int)
            or not isinstance(self.end_line, int)
        ):
            raise TypeError("LineSpan 起止行号必须是整数")
        if self.start_line < 1 or self.end_line < self.start_line:
            raise ValueError(f"非法行号区间: [{self.start_line}, {self.end_line}]")

    @property
    def line_count(self) -> int:
        return self.end_line - self.start_line + 1

    def contains(self, other: "LineSpan") -> bool:
        return self.start_line <= other.start_line and other.end_line <= self.end_line

    def overlaps_or_adjacent(self, other: "LineSpan", gap: int = 0) -> bool:
        if gap < 0:
            raise ValueError("gap 不能为负数")
        return max(self.start_line, other.start_line) <= min(self.end_line, other.end_line) + gap

    def intersection(self, other: "LineSpan") -> "LineSpan | None":
        start = max(self.start_line, other.start_line)
        end = min(self.end_line, other.end_line)
        if start > end:
            return None
        return LineSpan(start, end)

    def merge(self, other: "LineSpan") -> "LineSpan":
        return LineSpan(min(self.start_line, other.start_line), max(self.end_line, other.end_line))

    def slice_lines(self, all_lines: Sequence[str]) -> str:
        return "\n".join(all_lines[self.start_line - 1 : self.end_line])

    def format_compact(self) -> str:
        if self.start_line == self.end_line:
            return str(self.start_line)
        return f"{self.start_line}-{self.end_line}"

    def to_tuple(self) -> tuple[int, int]:
        return (self.start_line, self.end_line)


@dataclass(frozen=True)
class FileStat:
    rel_path: str
    size_bytes: int
    mtime_ns: int


@dataclass(frozen=True)
class FileSnapshot:
    rel_path: str
    content: str
    sha256: str
    mtime_ns: int
    size_bytes: int


@dataclass(frozen=True)
class ChunkRef:
    workspace_id: str
    rel_path: str
    span: LineSpan
    file_sha256: str
    symbol: str = ""
