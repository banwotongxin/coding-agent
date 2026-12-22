"""代码理解与混合检索门面（CodebaseRetriever）。

完全通过 WorkspaceReaderPort 只读端口访问工作区，杜绝直接调用 Runtime 私有属性，
并在交付前逐条核验文件实时 SHA-256 指纹与权限，确保绝不向模型返回过期缓存源码。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Sequence

from ..domain.errors import LLMError
from ..domain.ports import WorkspaceReaderPort
from ..llm.embedding_client import EmbeddingClient
from ..llm.tokenizer import TokenCounter
from .chunker import CodeChunk, SemanticChunker
from .index_store import CodebaseIndexStore, IndexSpec
from .query_builder import QueryBuilder
from .ranker import HybridRanker, RetrievedSnippet
from .vector_index import VectorSearchIndex, normalize_l2


class CodebaseRetriever:
    """支持两阶段增量索引、FAISS 磁盘代次复用、孤儿代次 GC 与三路 RRF 混合召回。"""

    def __init__(
        self,
        workspace_reader: WorkspaceReaderPort,
        *,
        embedder: EmbeddingClient | None | str = "auto",
        counter: TokenCounter | None = None,
        max_results: int = 8,
        max_chunk_tokens: int = 512,
        index_db_path: str | Path | None = None,
        persist_index: bool = True,
        calibrated_min_score: float | None = None,
    ):
        self.reader = workspace_reader
        self.max_results = max(1, max_results)
        self.chunker = SemanticChunker(counter=counter, max_chunk_tokens=max_chunk_tokens)
        self.query_builder = QueryBuilder()
        self.ranker = HybridRanker()
        self.vector_index = VectorSearchIndex()

        if embedder == "auto":
            self.embedder: EmbeddingClient | None = EmbeddingClient.from_env()
        else:
            self.embedder = embedder  # type: ignore[assignment]

        if calibrated_min_score is not None:
            self.calibrated_min_score: float | None = calibrated_min_score
        elif self.embedder is not None:
            self.calibrated_min_score = self.embedder.profile.calibrated_min_score
        else:
            self.calibrated_min_score = None

        self.store = (
            CodebaseIndexStore(self.reader.workspace_id, index_db_path)
            if persist_index
            else None
        )
        self.generation: int = 0
        self.chunks: list[CodeChunk] = []
        self._mem_cache: dict[str, tuple[int, int, str, list[CodeChunk]]] = {}
        self._initialized: bool = False

    def refresh(self, *, force_vectors: bool = False) -> None:
        """执行两阶段增量索引同步（O(1) mtime/size 初筛 + SHA-256 校验 + FAISS 复用或原子落盘 + GC）。"""
        embedding_name = self.embedder.model_name if self.embedder is not None else "lexical-symbol-only"
        spec = IndexSpec(
            chunker_version=self.chunker.VERSION,
            max_chunk_tokens=self.chunker.max_chunk_tokens,
            embedding_model=embedding_name,
        )
        reused_generation = False
        if self.store is not None:
            self.generation, reused_generation = self.store.ensure_active_generation(spec)

        any_file_mutated = force_vectors or not reused_generation
        active_chunks: list[CodeChunk] = []
        seen_paths: set[str] = set()

        for fstat in self.reader.list_authorized_files():
            rel = fstat.rel_path
            seen_paths.add(rel)
            cached = self._mem_cache.get(rel)

            # 阶段 1：进程内 (mtime_ns, size_bytes) 命中直接复用
            if cached is not None and cached[0] == fstat.mtime_ns and cached[1] == fstat.size_bytes:
                file_chunks = cached[3]
                if force_vectors:
                    for c in file_chunks:
                        c.vector = None
                active_chunks.extend(file_chunks)
                continue

            snapshot = self.reader.read_authorized_file(rel)
            if snapshot is None:
                seen_paths.discard(rel)
                continue

            # 阶段 2：SQLite 持久化代次命中校验
            file_chunks_loaded: list[CodeChunk] | None = None
            if self.store is not None:
                try:
                    row = self.store.get_indexed_file(self.generation, rel)
                    if row is not None and row["sha256"] == snapshot.sha256:
                        if int(row["mtime_ns"] or 0) != snapshot.mtime_ns or int(row["size_bytes"] or 0) != snapshot.size_bytes:
                            self.store.touch_file_mtime(
                                self.generation, rel, snapshot.mtime_ns, snapshot.size_bytes
                            )
                        loaded = self.store.load_file_chunks(self.generation, rel, snapshot.content)
                        if loaded:
                            file_chunks_loaded = loaded
                            if force_vectors:
                                for c in file_chunks_loaded:
                                    c.vector = None
                except sqlite3.Error:
                    file_chunks_loaded = None

            if file_chunks_loaded is None:
                any_file_mutated = True
                file_chunks_loaded = self.chunker.chunk_file(rel, snapshot.content, snapshot.sha256)
                if self.store is not None:
                    lang = Path(rel).suffix.lower().lstrip(".")
                    try:
                        self.store.replace_file_chunks(
                            self.generation,
                            rel_path=rel,
                            sha256=snapshot.sha256,
                            mtime_ns=snapshot.mtime_ns,
                            size_bytes=snapshot.size_bytes,
                            language=lang,
                            chunks=file_chunks_loaded,
                        )
                    except sqlite3.Error:
                        pass

            self._mem_cache[rel] = (snapshot.mtime_ns, snapshot.size_bytes, snapshot.sha256, file_chunks_loaded)
            active_chunks.extend(file_chunks_loaded)

        # 清理已删除或被撤销授权的文件缓存
        for cached_rel in list(self._mem_cache):
            if cached_rel not in seen_paths:
                self._mem_cache.pop(cached_rel, None)
                any_file_mutated = True
        if self.store is not None:
            try:
                removed = self.store.delete_removed_files(self.generation, seen_paths)
                if removed > 0:
                    any_file_mutated = True
            except sqlite3.Error:
                pass

        self.chunks = active_chunks
        embedded_new = self._embed_missing_chunks(force_vectors=force_vectors)
        if embedded_new > 0:
            any_file_mutated = True

        faiss_file = self.store.faiss_path(self.generation) if (self.store and self.generation) else None
        self.vector_index.sync(
            self.chunks,
            faiss_path=faiss_file,
            allow_disk_reuse=not any_file_mutated,
        )

        if self.store is not None and self.generation:
            try:
                self.store.activate_generation(self.generation, embedding_dim=self.vector_index.dimension)
                self.store.gc_stale_generations(keep_generation=self.generation)
            except sqlite3.Error:
                pass
        self._initialized = True

    def _embed_missing_chunks(self, *, force_vectors: bool = False) -> int:
        if self.embedder is None or not self.embedder.is_available:
            return 0
        if force_vectors:
            for c in self.chunks:
                c.vector = None
        missing = [c for c in self.chunks if not c.vector]
        if not missing:
            return 0

        encoded_count = 0
        step = 32
        for start in range(0, len(missing), step):
            if not self.embedder.is_available:
                break
            batch = missing[start : start + step]
            texts = [c.embedding_text()[:3500] for c in batch]
            try:
                raw_vectors = self.embedder.embed(texts)
            except (LLMError, OSError, ValueError, RuntimeError):
                # 由 CircuitBreaker 自动记录失败并在冷却期熔断，不将 self.embedder 置为 None
                break
            for chunk, vec in zip(batch, raw_vectors):
                chunk.vector = normalize_l2(vec)
                encoded_count += 1
            if self.store is not None and self.generation:
                try:
                    self.store.save_chunk_vectors(self.generation, batch)
                except sqlite3.Error:
                    pass
        return encoded_count

    def retrieve(
        self,
        user_prompt: str,
        evidence_items: Sequence[Any] | None = None,
        *,
        limit: int | None = None,
    ) -> list[RetrievedSnippet]:
        """执行增量校验、三路混合召回、区间合并，并实时校验文件 SHA-256 指纹后切片返回。"""
        self.refresh()
        if not self.chunks:
            return []

        structured = self.query_builder.build(user_prompt, evidence_items)
        if structured.is_empty:
            return []

        raw_semantic: dict[str, float] = {}
        if (
            self.embedder is not None
            and self.embedder.is_available
            and self.vector_index.count > 0
            and structured.semantic_text
        ):
            try:
                q_vec = self.embedder.embed([structured.semantic_text])[0]
                raw_semantic = self.vector_index.search(q_vec, top_k=20)
            except (LLMError, OSError, ValueError, RuntimeError):
                raw_semantic = {}

        merged_candidates = self.ranker.rank_and_merge(
            structured,
            self.chunks,
            raw_semantic_scores=raw_semantic,
            calibrated_min_score=self.calibrated_min_score,
        )
        if not merged_candidates:
            return []

        wanted = max(1, limit or self.max_results)
        chunks_by_id = {c.id: c for c in self.chunks}
        verified: list[RetrievedSnippet] = []
        snapshot_cache: dict[str, Any] = {}

        for cand in merged_candidates:
            if cand.rel_path not in snapshot_cache:
                snapshot_cache[cand.rel_path] = self.reader.read_authorized_file(cand.rel_path)
            snapshot = snapshot_cache[cand.rel_path]
            if snapshot is None or snapshot.sha256 != cand.file_sha256:
                # 文件已被外部编辑或撤销授权：绝不使用过期索引缓存，跳到下一候选补位
                self._mem_cache.pop(cand.rel_path, None)
                continue

            if cand.kind == "class_skeleton" and cand.chunk_id in chunks_by_id:
                snippet_text = chunks_by_id[cand.chunk_id].text
            else:
                lines = snapshot.content.splitlines()
                if cand.span.start_line > len(lines):
                    continue
                clamped = cand.span if cand.span.end_line <= len(lines) else (
                    type(cand.span)(cand.span.start_line, len(lines))
                )
                snippet_text = clamped.slice_lines(lines)

            if not snippet_text.strip():
                continue

            verified.append(
                RetrievedSnippet(
                    chunk_id=cand.chunk_id,
                    rel_path=cand.rel_path,
                    span=cand.span,
                    symbol=cand.symbol,
                    kind=cand.kind,
                    text=snippet_text[:8000],
                    file_sha256=snapshot.sha256,
                    rrf_score=cand.rrf_score,
                    sources=cand.sources,
                    called_symbols=cand.called_symbols,
                )
            )
            if len(verified) >= wanted:
                break

        return verified

    def search(
        self,
        query: str,
        evidence: Sequence[Any] | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """向后兼容字典列表接口。"""
        return [item.to_dict() for item in self.retrieve(query, evidence, limit=limit)]

    def close(self) -> None:
        if self.store is not None:
            self.store.close()

    def __enter__(self) -> "CodebaseRetriever":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


# 向后兼容别名
RepositoryRetriever = CodebaseRetriever
