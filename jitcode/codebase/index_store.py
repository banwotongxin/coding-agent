"""多代次 SQLite 代码索引元数据仓储、二进制紧凑向量序列化与孤儿代次垃圾回收（GC）。"""
from __future__ import annotations

import array
import sqlite3
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..domain.coordinates import LineSpan, stable_id
from .chunker import CodeChunk
from .parser import SymbolEdge


def pack_vector_f32(vector: Sequence[float]) -> bytes:
    """将浮点向量紧凑序列化为小端序 IEEE-754 float32 二进制字节流。"""
    arr = array.array("f", vector)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tobytes()


def unpack_vector_f32(blob: bytes | None) -> list[float] | None:
    if not blob or len(blob) % 4 != 0:
        return None
    arr = array.array("f")
    arr.frombytes(blob)
    if sys.byteorder != "little":
        arr.byteswap()
    return arr.tolist()


@dataclass(frozen=True)
class IndexSpec:
    """决定索引代次兼容性的完整配置签名。切换模型或分块参数即产生新 spec_hash。"""

    chunker_version: str
    max_chunk_tokens: int
    embedding_model: str
    input_format_version: str = "v2"

    @property
    def spec_hash(self) -> str:
        return stable_id(
            "idxspec",
            self.chunker_version,
            self.max_chunk_tokens,
            self.embedding_model,
            self.input_format_version,
        )


class CodebaseIndexStore:
    """管理单个工作区的索引代次、文件指纹、分块坐标、静态符号边与紧凑向量备份。"""

    SCHEMA = """
    CREATE TABLE IF NOT EXISTS index_generations (
        workspace_id TEXT NOT NULL,
        generation INTEGER NOT NULL,
        spec_hash TEXT NOT NULL,
        chunker_version TEXT NOT NULL,
        max_chunk_tokens INTEGER NOT NULL,
        embedding_model TEXT NOT NULL,
        embedding_dim INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'building',
        is_active INTEGER NOT NULL DEFAULT 0,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (workspace_id, generation)
    );

    CREATE TABLE IF NOT EXISTS indexed_files (
        workspace_id TEXT NOT NULL,
        generation INTEGER NOT NULL,
        rel_path TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        mtime_ns INTEGER NOT NULL DEFAULT 0,
        size_bytes INTEGER NOT NULL DEFAULT 0,
        language TEXT NOT NULL DEFAULT '',
        parse_status TEXT NOT NULL DEFAULT 'ok',
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (workspace_id, generation, rel_path),
        FOREIGN KEY (workspace_id, generation)
            REFERENCES index_generations(workspace_id, generation) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS code_chunks (
        workspace_id TEXT NOT NULL,
        generation INTEGER NOT NULL,
        chunk_id TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        start_line INTEGER NOT NULL,
        end_line INTEGER NOT NULL,
        symbol TEXT NOT NULL DEFAULT '',
        kind TEXT NOT NULL DEFAULT 'function',
        signature TEXT NOT NULL DEFAULT '',
        sha256 TEXT NOT NULL,
        vector_id INTEGER NOT NULL DEFAULT 0,
        vector_f32 BLOB,
        updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (workspace_id, generation, chunk_id),
        FOREIGN KEY (workspace_id, generation, rel_path)
            REFERENCES indexed_files(workspace_id, generation, rel_path) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS symbol_edges (
        workspace_id TEXT NOT NULL,
        generation INTEGER NOT NULL,
        chunk_id TEXT NOT NULL,
        rel_path TEXT NOT NULL,
        source_symbol TEXT NOT NULL,
        edge_type TEXT NOT NULL,
        target_symbol TEXT NOT NULL,
        FOREIGN KEY (workspace_id, generation, chunk_id)
            REFERENCES code_chunks(workspace_id, generation, chunk_id) ON DELETE CASCADE
    );

    CREATE INDEX IF NOT EXISTS idx_chunks_file
        ON code_chunks(workspace_id, generation, rel_path);
    CREATE INDEX IF NOT EXISTS idx_chunks_symbol
        ON code_chunks(workspace_id, generation, symbol);
    CREATE INDEX IF NOT EXISTS idx_chunks_vector_id
        ON code_chunks(workspace_id, generation, vector_id);
    CREATE INDEX IF NOT EXISTS idx_edges_target
        ON symbol_edges(workspace_id, generation, target_symbol);
    """

    def __init__(self, workspace_id: str, db_path: str | Path | None = None):
        import os

        self.workspace_id = workspace_id
        if db_path is None:
            env_db = os.getenv("JITCODE_INDEX_DB", "").strip()
            db_path = Path(env_db) if env_db else (Path.home() / ".jitcode" / "indices" / "codebase.sqlite3")
        self.db_path = Path(db_path)
        self._in_memory = str(db_path) == ":memory:"
        if not self._in_memory:
            try:
                self.db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
                self.db = sqlite3.connect(str(self.db_path))
            except (OSError, sqlite3.Error):
                # 受限沙箱或只读 HOME 环境下自动平滑退化为内存索引，不阻断主流程
                self._in_memory = True
                self.db = sqlite3.connect(":memory:")
        else:
            self.db = sqlite3.connect(":memory:")
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(self.SCHEMA)
        self.db.commit()

    @property
    def faiss_dir(self) -> Path | None:
        if self._in_memory:
            return None
        base = self.db_path.parent / "faiss"
        try:
            base.mkdir(mode=0o700, parents=True, exist_ok=True)
            return base
        except OSError:
            return None

    @property
    def workspace_prefix(self) -> str:
        return stable_id("ws", self.workspace_id, digest_size=8)

    def faiss_path(self, generation: int) -> Path | None:
        fdir = self.faiss_dir
        if fdir is None:
            return None
        return fdir / f"{self.workspace_prefix}_g{generation}.faiss"

    def ensure_active_generation(self, spec: IndexSpec) -> tuple[int, bool]:
        """查找与当前 IndexSpec 匹配的生效代次；若不存在则开启新代次。返回 (generation, reused)。"""
        row = self.db.execute(
            """
            SELECT generation FROM index_generations
            WHERE workspace_id = ? AND spec_hash = ? AND is_active = 1 AND status = 'active'
            ORDER BY generation DESC LIMIT 1
            """,
            (self.workspace_id, spec.spec_hash),
        ).fetchone()
        if row is not None:
            return int(row["generation"]), True

        with self.db:
            max_row = self.db.execute(
                "SELECT COALESCE(MAX(generation), 0) + 1 AS next_gen FROM index_generations WHERE workspace_id = ?",
                (self.workspace_id,),
            ).fetchone()
            next_gen = int(max_row["next_gen"])
            self.db.execute(
                """
                INSERT INTO index_generations
                    (workspace_id, generation, spec_hash, chunker_version, max_chunk_tokens,
                     embedding_model, embedding_dim, status, is_active)
                VALUES (?, ?, ?, ?, ?, ?, 0, 'building', 0)
                """,
                (
                    self.workspace_id,
                    next_gen,
                    spec.spec_hash,
                    spec.chunker_version,
                    spec.max_chunk_tokens,
                    spec.embedding_model,
                ),
            )
        return next_gen, False

    def activate_generation(self, generation: int, embedding_dim: int = 0) -> None:
        """在单个 SQLite 事务中原子切换生效代次。"""
        with self.db:
            self.db.execute(
                """
                UPDATE index_generations
                SET is_active = CASE WHEN generation = ? THEN 1 ELSE 0 END,
                    status = CASE WHEN generation = ? THEN 'active' ELSE 'superseded' END,
                    embedding_dim = CASE WHEN generation = ? AND ? > 0 THEN ? ELSE embedding_dim END,
                    updated_at = CURRENT_TIMESTAMP
                WHERE workspace_id = ?
                """,
                (generation, generation, generation, embedding_dim, embedding_dim, self.workspace_id),
            )

    def gc_stale_generations(self, keep_generation: int | None = None) -> int:
        """清理非活跃历史代次数据库记录及磁盘上遗留的旧代次/崩溃临时 .faiss 文件。"""
        active_gens: set[int] = set()
        if keep_generation is not None:
            active_gens.add(keep_generation)
        rows = self.db.execute(
            "SELECT generation FROM index_generations WHERE workspace_id = ? AND is_active = 1",
            (self.workspace_id,),
        ).fetchall()
        for r in rows:
            active_gens.add(int(r["generation"]))

        removed = 0
        stale_rows = self.db.execute(
            "SELECT generation FROM index_generations WHERE workspace_id = ? AND is_active = 0",
            (self.workspace_id,),
        ).fetchall()
        stale_gens = [int(r["generation"]) for r in stale_rows if int(r["generation"]) not in active_gens]
        if stale_gens:
            with self.db:
                for gen in stale_gens:
                    self.db.execute(
                        "DELETE FROM index_generations WHERE workspace_id = ? AND generation = ?",
                        (self.workspace_id, gen),
                    )
                    removed += 1

        fdir = self.faiss_dir
        if not self._in_memory and fdir is not None and fdir.is_dir():
            prefix = f"{self.workspace_prefix}_g"
            valid_names = {f"{self.workspace_prefix}_g{g}.faiss" for g in active_gens}
            for item in fdir.iterdir():
                if not item.name.startswith(prefix):
                    continue
                if item.name.endswith(".tmp") or item.name not in valid_names:
                    try:
                        item.unlink(missing_ok=True)
                        removed += 1
                    except OSError:
                        continue
        return removed

    def get_indexed_file(self, generation: int, rel_path: str) -> sqlite3.Row | None:
        return self.db.execute(
            """
            SELECT * FROM indexed_files
            WHERE workspace_id = ? AND generation = ? AND rel_path = ?
            """,
            (self.workspace_id, generation, rel_path),
        ).fetchone()

    def touch_file_mtime(self, generation: int, rel_path: str, mtime_ns: int, size_bytes: int) -> None:
        with self.db:
            self.db.execute(
                """
                UPDATE indexed_files
                SET mtime_ns = ?, size_bytes = ?, updated_at = CURRENT_TIMESTAMP
                WHERE workspace_id = ? AND generation = ? AND rel_path = ?
                """,
                (mtime_ns, size_bytes, self.workspace_id, generation, rel_path),
            )

    def replace_file_chunks(
        self,
        generation: int,
        *,
        rel_path: str,
        sha256: str,
        mtime_ns: int,
        size_bytes: int,
        language: str,
        chunks: Sequence[CodeChunk],
    ) -> None:
        with self.db:
            self.db.execute(
                "DELETE FROM code_chunks WHERE workspace_id = ? AND generation = ? AND rel_path = ?",
                (self.workspace_id, generation, rel_path),
            )
            self.db.execute(
                """
                INSERT INTO indexed_files
                    (workspace_id, generation, rel_path, sha256, mtime_ns, size_bytes, language, parse_status, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 'ok', CURRENT_TIMESTAMP)
                ON CONFLICT(workspace_id, generation, rel_path) DO UPDATE SET
                    sha256 = excluded.sha256,
                    mtime_ns = excluded.mtime_ns,
                    size_bytes = excluded.size_bytes,
                    language = excluded.language,
                    parse_status = 'ok',
                    updated_at = CURRENT_TIMESTAMP
                """,
                (self.workspace_id, generation, rel_path, sha256, mtime_ns, size_bytes, language),
            )
            for chunk in chunks:
                blob = pack_vector_f32(chunk.vector) if chunk.vector else None
                cursor = self.db.execute(
                    """
                    INSERT INTO code_chunks
                        (workspace_id, generation, chunk_id, rel_path, start_line, end_line,
                         symbol, kind, signature, sha256, vector_id, vector_f32)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        self.workspace_id,
                        generation,
                        chunk.id,
                        rel_path,
                        chunk.span.start_line,
                        chunk.span.end_line,
                        chunk.symbol,
                        chunk.kind,
                        chunk.signature,
                        chunk.file_sha256,
                        blob,
                    ),
                )
                vid = int(cursor.lastrowid or 0)
                chunk.vector_id = vid
                self.db.execute("UPDATE code_chunks SET vector_id = ? WHERE rowid = ?", (vid, vid))
                if chunk.edges:
                    self.db.executemany(
                        """
                        INSERT INTO symbol_edges
                            (workspace_id, generation, chunk_id, rel_path, source_symbol, edge_type, target_symbol)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            (
                                self.workspace_id,
                                generation,
                                chunk.id,
                                rel_path,
                                e.source_symbol,
                                e.edge_type,
                                e.target_symbol,
                            )
                            for e in chunk.edges
                        ],
                    )

    def load_file_chunks(self, generation: int, rel_path: str, file_content: str) -> list[CodeChunk]:
        rows = self.db.execute(
            """
            SELECT * FROM code_chunks
            WHERE workspace_id = ? AND generation = ? AND rel_path = ?
            ORDER BY start_line, end_line, vector_id
            """,
            (self.workspace_id, generation, rel_path),
        ).fetchall()
        edge_rows = self.db.execute(
            """
            SELECT chunk_id, source_symbol, edge_type, target_symbol
            FROM symbol_edges
            WHERE workspace_id = ? AND generation = ? AND rel_path = ?
            """,
            (self.workspace_id, generation, rel_path),
        ).fetchall()
        edges_by_chunk: dict[str, list[SymbolEdge]] = {}
        for er in edge_rows:
            edges_by_chunk.setdefault(er["chunk_id"], []).append(
                SymbolEdge(er["source_symbol"], er["edge_type"], er["target_symbol"])
            )

        all_lines = file_content.splitlines()
        loaded: list[CodeChunk] = []
        for row in rows:
            start = int(row["start_line"])
            end = int(row["end_line"])
            if start < 1 or end < start or start > max(1, len(all_lines)):
                continue
            span = LineSpan(start, min(end, len(all_lines)))
            text = span.slice_lines(all_lines)
            if not text.strip():
                continue
            loaded.append(
                CodeChunk(
                    id=row["chunk_id"],
                    rel_path=rel_path,
                    span=span,
                    symbol=row["symbol"] or "",
                    kind=row["kind"] or "function",
                    signature=row["signature"] or "",
                    text=text,
                    file_sha256=row["sha256"],
                    edges=tuple(edges_by_chunk.get(row["chunk_id"], ())),
                    vector=unpack_vector_f32(row["vector_f32"]),
                    vector_id=int(row["vector_id"] or 0),
                )
            )
        return loaded

    def save_chunk_vectors(self, generation: int, chunks: Sequence[CodeChunk]) -> None:
        rows = [
            (pack_vector_f32(c.vector), self.workspace_id, generation, c.id)
            for c in chunks
            if c.vector
        ]
        if not rows:
            return
        with self.db:
            self.db.executemany(
                """
                UPDATE code_chunks
                SET vector_f32 = ?, updated_at = CURRENT_TIMESTAMP
                WHERE workspace_id = ? AND generation = ? AND chunk_id = ?
                """,
                rows,
            )

    def delete_removed_files(self, generation: int, active_rel_paths: set[str]) -> int:
        rows = self.db.execute(
            "SELECT rel_path FROM indexed_files WHERE workspace_id = ? AND generation = ?",
            (self.workspace_id, generation),
        ).fetchall()
        missing = [r["rel_path"] for r in rows if r["rel_path"] not in active_rel_paths]
        if not missing:
            return 0
        with self.db:
            for rel in missing:
                self.db.execute(
                    "DELETE FROM indexed_files WHERE workspace_id = ? AND generation = ? AND rel_path = ?",
                    (self.workspace_id, generation, rel),
                )
        return len(missing)

    def close(self) -> None:
        self.db.close()
