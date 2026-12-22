"""F 板块：SQLite 数据库连接与幂等 Schema 迁移。"""
from __future__ import annotations

import hashlib
import os
import sqlite3
import threading
import time
from pathlib import Path

from ..config import DEFAULT_DB_PATH


def project_id(root: Path) -> str:
    normalized = os.path.normcase(str(Path(root).resolve()))
    return hashlib.sha256(os.fsencode(normalized)).hexdigest()


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f'PRAGMA table_info({table})')}


def _migrate_v1(conn: sqlite3.Connection) -> None:
    conn.executescript('''
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY, project TEXT, sid TEXT, data TEXT,
            UNIQUE(project, sid)
        );
        CREATE TABLE IF NOT EXISTS experience (
            id INTEGER PRIMARY KEY, project TEXT, task TEXT, state TEXT,
            trace TEXT, action TEXT, reward REAL, episode BLOB
        );
        CREATE INDEX IF NOT EXISTS experience_project ON experience(project, id);
    ''')


def _migrate_v2(conn: sqlite3.Connection) -> None:
    """为 sessions 增加元数据列与索引，兼容已有旧表升级。"""
    existing = _columns(conn, 'sessions')
    additions = {
        'title': "TEXT NOT NULL DEFAULT ''",
        'status': "TEXT NOT NULL DEFAULT ''",
        'created_at': 'REAL NOT NULL DEFAULT 0',
        'updated_at': 'REAL NOT NULL DEFAULT 0',
    }
    for col, ddl in additions.items():
        if col not in existing:
            conn.execute(f'ALTER TABLE sessions ADD COLUMN {col} {ddl}')
    conn.execute('CREATE INDEX IF NOT EXISTS sessions_project_updated ON sessions(project, updated_at, id)')


MIGRATIONS: list[tuple[int, object]] = [
    (1, _migrate_v1),
    (2, _migrate_v2),
]

SCHEMA_VERSION = MIGRATIONS[-1][0]


class Database:
    """线程安全的 SQLite 连接包装器。"""

    def __init__(self, path=None):
        if path is None:
            path = DEFAULT_DB_PATH
        self.is_memory = str(path) == ':memory:'
        if not self.is_memory:
            path = Path(path).expanduser()
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.path: Path | str = path
        else:
            self.path = ':memory:'
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.execute('PRAGMA busy_timeout = 5000')
        if not self.is_memory:
            self.conn.execute('PRAGMA journal_mode = WAL')
        self.migrate()

    def migrate(self) -> int:
        with self.lock, self.conn:
            self.conn.execute('''
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at REAL NOT NULL
                )
            ''')
            applied = {
                row[0] for row in self.conn.execute('SELECT version FROM schema_migrations')
            }
            for version, fn in MIGRATIONS:
                if version not in applied:
                    fn(self.conn)
                    self.conn.execute(
                        'INSERT INTO schema_migrations(version, applied_at) VALUES(?, ?)',
                        (version, time.time()),
                    )
            return self.version()

    def version(self) -> int:
        with self.lock:
            row = self.conn.execute('SELECT MAX(version) FROM schema_migrations').fetchone()
            return int(row[0] or 0)

    def close(self) -> None:
        with self.lock:
            self.conn.close()
