"""FAISS 精确内积向量索引封装：支持启动磁盘加载复用、原子写盘及纯标准库余弦降级。"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Sequence

from .chunker import CodeChunk


def normalize_l2(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 1e-12:
        return [0.0 for _ in vector]
    return [v / norm for v in vector]


def dot_product(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right) or not left:
        return 0.0
    return sum(a * b for a, b in zip(left, right))


class VectorSearchIndex:
    """维护归一化向量索引（优先 FAISS IndexIDMap2(IndexFlatIP)，缺失时平滑降级为内存精确内积）。"""

    def __init__(self) -> None:
        self._faiss_index: object | None = None
        self._id_to_chunk: dict[int, str] = {}
        self._fallback_vectors: list[tuple[str, list[float]]] = []
        self.dimension: int = 0
        self.loaded_from_disk: bool = False

    @property
    def count(self) -> int:
        return len(self._id_to_chunk) if self._faiss_index is not None else len(self._fallback_vectors)

    def sync(
        self,
        chunks: Sequence[CodeChunk],
        *,
        faiss_path: Path | None = None,
        allow_disk_reuse: bool = True,
    ) -> None:
        """同步内存/磁盘向量索引。若磁盘 .faiss 条目数与向量块完全匹配则直接复用加载。"""
        self._faiss_index = None
        self._id_to_chunk = {}
        self._fallback_vectors = []
        self.dimension = 0
        self.loaded_from_disk = False

        vector_chunks = [c for c in chunks if c.vector]
        if not vector_chunks:
            return

        dims = {len(c.vector or ()) for c in vector_chunks}
        if len(dims) != 1 or 0 in dims:
            return
        dim = next(iter(dims))
        self.dimension = dim

        id_map = {
            int(c.vector_id if c.vector_id > 0 else idx + 1): c.id
            for idx, c in enumerate(vector_chunks)
        }

        try:
            import faiss  # type: ignore
            import numpy as np  # type: ignore
        except ImportError:
            self._fallback_vectors = [(c.id, normalize_l2(c.vector or ())) for c in vector_chunks]
            return

        if allow_disk_reuse and faiss_path is not None and faiss_path.is_file():
            try:
                disk_idx = faiss.read_index(str(faiss_path))
                if int(getattr(disk_idx, "ntotal", -1)) == len(id_map) and int(getattr(disk_idx, "d", -1)) == dim:
                    self._faiss_index = disk_idx
                    self._id_to_chunk = id_map
                    self.loaded_from_disk = True
                    return
            except (RuntimeError, ValueError, OSError):
                pass

        try:
            matrix = np.asarray([normalize_l2(c.vector or ()) for c in vector_chunks], dtype="float32")
            ids = np.asarray(
                [int(c.vector_id if c.vector_id > 0 else idx + 1) for idx, c in enumerate(vector_chunks)],
                dtype="int64",
            )
            index = faiss.IndexIDMap2(faiss.IndexFlatIP(dim))
            index.add_with_ids(matrix, ids)
            self._faiss_index = index
            self._id_to_chunk = id_map
            if faiss_path is not None:
                self._write_atomic(faiss, index, faiss_path)
        except (RuntimeError, ValueError, OSError):
            self._faiss_index = None
            self._id_to_chunk = {}
            self._fallback_vectors = [(c.id, normalize_l2(c.vector or ())) for c in vector_chunks]

    @staticmethod
    def _write_atomic(faiss_mod: object, index: object, target_path: Path) -> None:
        target_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        tmp_path = target_path.with_name(target_path.name + ".tmp")
        try:
            faiss_mod.write_index(index, str(tmp_path))  # type: ignore[attr-defined]
            os.replace(tmp_path, target_path)
        finally:
            tmp_path.unlink(missing_ok=True)

    def search(self, query_vector: Sequence[float], *, top_k: int = 20) -> dict[str, float]:
        if not query_vector or (self.dimension and len(query_vector) != self.dimension):
            return {}
        q_norm = normalize_l2(query_vector)
        if all(v == 0.0 for v in q_norm):
            return {}

        if self._faiss_index is not None:
            try:
                import numpy as np  # type: ignore

                ntotal = int(getattr(self._faiss_index, "ntotal", 0))
                k = min(max(1, top_k), ntotal)
                if k <= 0:
                    return {}
                query_arr = np.asarray([q_norm], dtype="float32")
                scores, ids = self._faiss_index.search(query_arr, k)  # type: ignore[attr-defined]
                hits: dict[str, float] = {}
                for score, vid in zip(scores[0], ids[0]):
                    cid = self._id_to_chunk.get(int(vid))
                    if cid is not None:
                        hits[cid] = float(score)
                return hits
            except (RuntimeError, ValueError, OSError, ImportError):
                pass

        scored = [(cid, dot_product(q_norm, vec)) for cid, vec in self._fallback_vectors]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return dict(scored[: max(1, top_k)])
