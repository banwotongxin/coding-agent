"""F 模块：线程安全 SQLite 包装器与分域幂等 Schema 迁移（I5 / I7）。"""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Callable, Sequence

MigrationFn = Callable[[sqlite3.Connection], None]


def table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


class Database:
    """支持跨线程 RLock、WAL 与分域 schema_migrations 的 SQLite 包装器。

    不同模块（如 F 的 sessions / runs / interactions 与 D 的 learning）
    使用各自的 domain 命名空间独立演进版本号，避免并行开发冲突。
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        conn: sqlite3.Connection | None = None,
        lock: threading.RLock | None = None,
    ):
        self.lock = lock or threading.RLock()
        if conn is not None:
            self.conn = conn
            self._owns = False
            self.is_memory = False
            self.path: Path | str = ":external:"
        else:
            if path is None:
                path = Path.home() / ".jitcode" / "memory.sqlite3"
            self.is_memory = str(path) == ":memory:"
            if self.is_memory:
                self.path = ":memory:"
                self.conn = sqlite3.connect(":memory:", check_same_thread=False)
            else:
                resolved = Path(path).expanduser()
                resolved.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                self.path = resolved
                self.conn = sqlite3.connect(str(resolved), check_same_thread=False)
            self._owns = True
        self.conn.execute("PRAGMA busy_timeout = 5000")
        if not self.is_memory and self._owns:
            try:
                self.conn.execute("PRAGMA journal_mode = WAL")
            except sqlite3.OperationalError:
                pass
        self._ensure_migration_table()

    def _ensure_migration_table(self) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    domain TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    applied_at REAL NOT NULL,
                    PRIMARY KEY (domain, version)
                )
                """
            )

    def apply_migrations(self, domain: str, migrations: Sequence[tuple[int, MigrationFn]]) -> int:
        """幂等应用指定 domain 下的未执行迁移，返回该 domain 最新版本号。"""
        with self.lock, self.conn:
            applied = {
                row[0]
                for row in self.conn.execute(
                    "SELECT version FROM schema_migrations WHERE domain = ?",
                    (domain,),
                ).fetchall()
            }
            for version, fn in migrations:
                if version not in applied:
                    fn(self.conn)
                    self.conn.execute(
                        "INSERT INTO schema_migrations(domain, version, applied_at) VALUES(?, ?, ?)",
                        (domain, int(version), time.time()),
                    )
            return self.version(domain)

    def version(self, domain: str) -> int:
        with self.lock:
            row = self.conn.execute(
                "SELECT MAX(version) FROM schema_migrations WHERE domain = ?",
                (domain,),
            ).fetchone()
            return int(row[0] or 0)

    def backup(self, dest_path: str | Path) -> Path:
        """使用 SQLite 在线备份 API 安全导出一致性快照。"""
        dest = Path(dest_path).expanduser()
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with self.lock:
            target = sqlite3.connect(str(dest))
            try:
                self.conn.backup(target)
            finally:
                target.close()
        return dest

    def close(self) -> None:
        if self._owns:
            with self.lock:
                self.conn.close()
