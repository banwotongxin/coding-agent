"""文件管家：读文件、搜文本、原子写文件、乐观锁冲突检测与分步撤销账本。"""
from __future__ import annotations

import difflib
import os
import stat
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable

from ..domain.coordinates import FileSnapshot, FileStat, sha256_bytes
from .guard import INDEXABLE_SUFFIXES, SKIP_SCAN_DIRS, PathGuard, PermissionBroker

LIMIT = 2 * 1024 * 1024
_MAX_INDEXED_FILES = 5_000


def patch_text(path: str, before: str | None, after: str | None) -> str:
    """生成 Unified Diff 预览文本。"""
    src = "/dev/null" if before is None else "a/" + path
    dst = "/dev/null" if after is None else "b/" + path
    lines = difflib.unified_diff((before or "").splitlines(True), (after or "").splitlines(True), src, dst)
    return "".join(s if s.endswith("\n") else s + "\n\\ No newline at end of file\n" for s in lines) or (
        f"--- {src}\n+++ {dst}\n" if before != after else ""
    )


_patch = patch_text


@dataclass(frozen=True)
class FileEditRecord:
    step_id: int
    rel_path: str
    before_content: str | None
    after_content: str | None


class ChangeJournal:
    """像编辑器 Ctrl+Z 一样的事务撤销栈，兼容旧版 {path: [original, latest]} 格式。"""

    def __init__(self) -> None:
        self._steps: list[FileEditRecord] = []
        self._next_id = 1

    @property
    def steps(self) -> tuple[FileEditRecord, ...]:
        return tuple(self._steps)

    def __len__(self) -> int:
        return len(self._steps)

    def latest_for(self, rel_path: str) -> tuple[bool, str | None]:
        for record in reversed(self._steps):
            if record.rel_path == rel_path:
                return True, record.after_content
        return False, None

    def original_of(self, rel_path: str) -> str | None:
        for record in self._steps:
            if record.rel_path == rel_path:
                return record.before_content
        return None

    def record(self, rel_path: str, before: str | None, after: str | None) -> FileEditRecord:
        item = FileEditRecord(self._next_id, rel_path, before, after)
        self._steps.append(item)
        self._next_id += 1
        return item

    def extend(self, records: list[FileEditRecord]) -> None:
        for record in records:
            self._steps.append(replace(record, step_id=self._next_id))
            self._next_id += 1

    def clear(self) -> None:
        self._steps.clear()

    def pop(self, count: int) -> list[FileEditRecord]:
        if count <= 0 or not self._steps:
            return []
        selected = self._steps[-count:]
        del self._steps[-count:]
        return list(reversed(selected))

    def legacy_items(self) -> list[tuple[str, str | None, str | None]]:
        """返回 [(path, original, latest)]，仅保留有实际变化的路径。"""
        order: list[str] = []
        originals: dict[str, str | None] = {}
        latest: dict[str, str | None] = {}
        for record in self._steps:
            if record.rel_path not in originals:
                order.append(record.rel_path)
                originals[record.rel_path] = record.before_content
            latest[record.rel_path] = record.after_content
        items: list[tuple[str, str | None, str | None]] = []
        for path in order:
            if originals[path] != latest[path]:
                items.append((path, originals[path], latest[path]))
        return items

    def to_legacy_dict(self) -> dict[str, list[str | None]]:
        return {path: [original, final] for path, original, final in self.legacy_items()}

    @classmethod
    def from_legacy_dict(cls, data: Any) -> "ChangeJournal":
        journal = cls()
        if not isinstance(data, dict):
            raise ValueError("changes 必须是字典")
        for path, pair in data.items():
            if not isinstance(path, str) or not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("changes 格式无效")
            original, final = pair
            if original is not None and not isinstance(original, str):
                raise ValueError("changes 内容无效")
            if final is not None and not isinstance(final, str):
                raise ValueError("changes 内容无效")
            if original != final:
                journal.record(path, original, final)
        return journal


class FileOps:
    """文件类工具实现与 WorkspaceReaderPort 只读端口。"""

    def __init__(self, guard: PathGuard, journal: ChangeJournal, broker: PermissionBroker):
        self.guard = guard
        self.journal = journal
        self.broker = broker
        self.root = guard.root

    # --- 只读端口 ---

    def list_authorized_files(self) -> Iterable[FileStat]:
        pending = [self.root]
        count = 0
        while pending and count < _MAX_INDEXED_FILES:
            self.broker.check()
            directory = pending.pop()
            try:
                children = self.guard.children(directory)
            except (OSError, PermissionError, ValueError):
                continue
            for child in reversed(children):
                try:
                    if child.is_dir():
                        pending.append(child)
                        continue
                    if child.suffix.lower() not in INDEXABLE_SUFFIXES:
                        continue
                    info = child.stat()
                    if info.st_size > LIMIT:
                        continue
                    count += 1
                    yield FileStat(
                        rel_path=self.guard.relative(child),
                        size_bytes=info.st_size,
                        mtime_ns=info.st_mtime_ns,
                    )
                    if count >= _MAX_INDEXED_FILES:
                        return
                except (OSError, PermissionError, ValueError):
                    continue

    def stat_authorized_file(self, rel_path: str) -> FileStat | None:
        try:
            target = self.guard.resolve(rel_path)
            if not target.is_file():
                return None
            info = target.stat()
            if info.st_size > LIMIT:
                return None
            return FileStat(self.guard.relative(target), info.st_size, info.st_mtime_ns)
        except (OSError, PermissionError, ValueError):
            return None

    def read_authorized_file(self, rel_path: str) -> FileSnapshot | None:
        try:
            target = self.guard.resolve(rel_path)
            if not target.is_file():
                return None
            info = target.stat()
            with target.open("rb") as handle:
                raw = handle.read(LIMIT + 1)
            if len(raw) > LIMIT or b"\0" in raw:
                return None
            content = raw.decode("utf-8")
            return FileSnapshot(
                rel_path=self.guard.relative(target),
                content=content,
                sha256=sha256_bytes(raw),
                mtime_ns=info.st_mtime_ns,
                size_bytes=len(raw),
            )
        except (OSError, PermissionError, UnicodeDecodeError, ValueError):
            return None

    # --- 文件工具 ---

    @staticmethod
    def _text(p: Path) -> str:
        with p.open("rb") as handle:
            data = handle.read(LIMIT + 1)
        if len(data) > LIMIT or b"\0" in data:
            raise ValueError("仅支持不超过 2 MiB 的文本文件")
        return data.decode("utf-8")

    def list_dir(self, path: str = ".") -> str:
        base = self.guard.resolve(path)
        if not base.is_dir():
            raise ValueError("目标不是目录")
        return "\n".join(child.name + ("/" if child.is_dir() else "") for child in self.guard.children(base))

    def read_file(self, path: str, start: int = 1, end: int | None = None) -> str:
        if end is not None and end < start:
            raise ValueError("end 小于 start")
        return "".join(self._text(self.guard.resolve(path)).splitlines(True)[start - 1 : end])

    def search(self, query: str, path: str = ".") -> str:
        if not query:
            raise ValueError("搜索文本不能为空")
        pending, hits = [self.guard.resolve(path)], []
        while pending:
            self.broker.check()
            p = pending.pop()
            if p.is_dir():
                if p.name not in SKIP_SCAN_DIRS:
                    pending.extend(reversed(self.guard.children(p)))
                continue
            try:
                text = self._text(p)
            except (OSError, ValueError, UnicodeDecodeError):
                continue
            rel = self.guard.relative(p)
            for i, line in enumerate(text.splitlines(), 1):
                if query in line:
                    hits.append(f"{rel}:{i}:{line[:500]}")
                    if len(hits) == 200:
                        return "\n".join(hits)
        return "\n".join(hits)

    def _verify(self, path: str, expected: str | None) -> Path:
        p = self.guard.resolve(path)
        if expected is None:
            if p.exists():
                raise RuntimeError(f"冲突，拒绝覆盖用户改动：{path}")
        elif not p.is_file() or self._text(p) != expected:
            raise RuntimeError(f"冲突，拒绝覆盖用户改动：{path}")
        return p

    def _apply(self, path: str, expected: str | None, target: str | None) -> None:
        p = self._verify(path, expected)
        if target is None:
            p.unlink()
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        p = self.guard.resolve(path)
        handle = tempfile.NamedTemporaryFile(dir=p.parent, delete=False)
        tmp = Path(handle.name)
        try:
            with handle:
                handle.write(target.encode("utf-8"))
                handle.flush()
                os.fsync(handle.fileno())
            if expected is not None:
                tmp.chmod(stat.S_IMODE(p.stat().st_mode) & 0o777)
            self._verify(path, expected)
            if expected is None:
                try:
                    os.link(tmp, p)
                except OSError:
                    os.replace(tmp, p)
            else:
                os.replace(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)

    def _save(self, path: str, before: str | None, after: str | None) -> str:
        if after is not None:
            if "\0" in after or len(after.encode("utf-8")) > LIMIT:
                raise ValueError("内容含 NUL 或超过 2 MiB")
        if before == after:
            raise ValueError("内容无变化")
        found, expected = self.journal.latest_for(path)
        if found and expected != before:
            raise RuntimeError(f"文件已被外部修改：{path}")
        self._verify(path, before)
        preview = patch_text(path, before, after)
        self.broker.confirm("批准写入？\n" + preview)
        self._apply(path, before, after)
        self.journal.record(path, before, after)
        return preview

    def write_file(self, path: str, content: str, overwrite: bool = False) -> str:
        self.guard.check_auth_meta(path)
        p = self.guard.resolve(path)
        rel = self.guard.relative(p)
        if p.exists():
            if not overwrite:
                raise ValueError("文件已存在；如需覆盖请显式传 overwrite=True")
            if not p.is_file():
                raise ValueError("目标不是普通文件")
            before = self._text(p)
        else:
            before = None
        return self._save(rel, before, content)

    def edit_file(
        self,
        path: str,
        old: str,
        new: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        if not old:
            raise ValueError("old 必须非空")
        p = self.guard.resolve(path)
        text = self._text(p)
        rel = self.guard.relative(p)
        if start_line is not None or end_line is not None:
            lines = text.splitlines(keepends=True)
            start = start_line if start_line is not None else 1
            end = end_line if end_line is not None else len(lines)
            if start < 1 or end < start or end > len(lines):
                raise ValueError("行号范围无效")
            offset = sum(len(line) for line in lines[: start - 1])
            segment = "".join(lines[start - 1 : end])
            if segment.find(old) < 0 or segment.find(old) != segment.rfind(old):
                raise ValueError("old 在指定行号范围内必须非空且精确匹配唯一一处")
            pos = offset + segment.find(old)
            updated = text[:pos] + new + text[pos + len(old) :]
        else:
            first = text.find(old)
            if first < 0 or first != text.rfind(old):
                raise ValueError("old 必须非空且精确匹配唯一一处")
            updated = text[:first] + new + text[first + len(old) :]
        return self._save(rel, text, updated)

    def delete_file(self, path: str) -> str:
        self.guard.check_auth_meta(path)
        p = self.guard.resolve(path)
        if not p.is_file():
            raise ValueError("只能删除普通文件，目录请谨慎手动处理")
        rel = self.guard.relative(p)
        before = self._text(p)
        preview = patch_text(rel, before, None)
        self.broker.confirm("批准删除？\n" + preview)
        self._verify(rel, before)
        p.unlink()
        self.journal.record(rel, before, None)
        return preview

    def rename_file(self, path: str, new_path: str) -> str:
        self.guard.check_auth_meta(path)
        self.guard.check_auth_meta(new_path)
        src = self.guard.resolve(path)
        if not src.is_file():
            raise ValueError("只能重命名普通文件")
        dst = self.guard.resolve(new_path)
        if dst.exists():
            raise RuntimeError("目标路径已存在")
        rel_src, rel_dst = self.guard.relative(src), self.guard.relative(dst)
        before = self._text(src)
        preview = patch_text(rel_src, before, None) + patch_text(rel_dst, None, before)
        self.broker.confirm("批准重命名？\n" + preview)
        self._verify(rel_src, before)
        self._apply(rel_dst, None, before)
        self._verify(rel_src, before)
        src.unlink()
        self.journal.record(rel_src, before, None)
        self.journal.record(rel_dst, None, before)
        return preview

    # --- 差异与撤销 ---

    def diff(self) -> str:
        return "".join(patch_text(path, original, final) for path, original, final in self.journal.legacy_items())

    def _confirm_undo(self, entries: list[tuple[str, str | None, str | None]]) -> None:
        for path, latest, _ in entries:
            self._verify(path, latest)
        preview = "".join(patch_text(path, latest, original) for path, original, latest in entries)
        self.broker.confirm("批准撤销？\n" + preview)
        for path, latest, _ in entries:
            self._verify(path, latest)

    def undo(self) -> str:
        if self.broker.readonly:
            raise PermissionError("只读模式禁止撤销")
        items = self.journal.legacy_items()
        if not items:
            return "没有可撤销的改动"
        entries = [(path, final, original) for path, original, final in items]
        self._confirm_undo(entries)
        for path, final, original in entries:
            self._apply(path, final, original)
        self.journal.clear()
        return f"已撤销 {len(entries)} 个文件的改动"

    def undo_all(self) -> str:
        return self.undo()

    def undo_last(self, steps: int = 1) -> str:
        if self.broker.readonly:
            raise PermissionError("只读模式禁止撤销")
        if steps < 1:
            raise ValueError("steps 必须是正整数")
        if not self.journal.steps:
            return "没有可撤销的改动"
        count = min(steps, len(self.journal.steps))
        selected = list(reversed(self.journal.steps[-count:]))
        order: list[str] = []
        merged: dict[str, list[str | None]] = {}
        for record in selected:
            if record.rel_path not in merged:
                order.append(record.rel_path)
                merged[record.rel_path] = [record.after_content, record.before_content]
            else:
                merged[record.rel_path][1] = record.before_content
        entries = [(path, merged[path][0], merged[path][1]) for path in order]
        self._confirm_undo(entries)
        for path, latest, target in entries:
            self._apply(path, latest, target)
        self.journal.pop(count)
        return f"已撤销 {count} 步的改动"
