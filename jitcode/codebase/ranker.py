"""三路混合打分、语义校准门槛控制、RRF 倒数排名融合与同文件重叠行区间合并。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from ..domain.coordinates import LineSpan
from .chunker import CodeChunk
from .query_builder import StructuredQuery, extract_lexical_terms

RRF_K = 60
CHANNEL_TOP_K = 20
UNCALIBRATED_RERANK_FLOOR = 0.25


@dataclass(frozen=True)
class MergedCandidate:
    """RRF 融合并合并同文件相邻/重叠行区间后的候选对象（回读最新源码前）。"""

    chunk_id: str
    rel_path: str
    span: LineSpan
    symbol: str
    kind: str
    file_sha256: str
    rrf_score: float
    sources: tuple[str, ...]
    called_symbols: tuple[str, ...]


@dataclass(frozen=True)
class RetrievedSnippet:
    """经 WorkspaceReaderPort 实时指纹校验并切片回读后的最终代码候选。"""

    chunk_id: str
    rel_path: str
    span: LineSpan
    symbol: str
    kind: str
    text: str
    file_sha256: str
    rrf_score: float
    sources: tuple[str, ...]
    called_symbols: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.chunk_id,
            "path": self.rel_path,
            "start": self.span.start_line,
            "end": self.span.end_line,
            "symbol": self.symbol,
            "kind": self.kind,
            "text": self.text,
            "score": round(self.rrf_score, 6),
            "sources": list(self.sources),
            "called_symbols": list(self.called_symbols),
            "sha256": self.file_sha256,
            "version": self.file_sha256[:16],
        }


class HybridRanker:
    """执行关键词 BM25-lite、符号与调用边匹配、校准语义过滤以及 RRF 区间融合。"""

    def __init__(self, *, max_merged_lines: int = 120, merge_gap_lines: int = 2):
        self.max_merged_lines = max(30, max_merged_lines)
        self.merge_gap_lines = max(0, merge_gap_lines)

    def rank_and_merge(
        self,
        query: StructuredQuery,
        chunks: Sequence[CodeChunk],
        *,
        raw_semantic_scores: dict[str, float] | None = None,
        calibrated_min_score: float | None = None,
    ) -> list[MergedCandidate]:
        if not chunks or query.is_empty:
            return []

        chunks_by_id = {c.id: c for c in chunks}
        lexical_scores = self._score_lexical(query, chunks)
        symbol_scores = self._score_symbols(query, chunks)

        lexical_top = self._top_ids(lexical_scores, chunks_by_id, CHANNEL_TOP_K)
        symbol_top = self._top_ids(symbol_scores, chunks_by_id, CHANNEL_TOP_K)

        # 语义校准门槛保护：
        # 1. 配置了 calibrated_min_score 时，过滤低于门槛的块后允许独立纯语义召回；
        # 2. 未配置校准门槛时，关闭独立纯语义盲召回，仅允许语义分对已被关键词或符号命中的候选提供融合增益。
        semantic_filtered: dict[str, float] = {}
        if raw_semantic_scores:
            if calibrated_min_score is not None:
                semantic_filtered = {
                    cid: sc
                    for cid, sc in raw_semantic_scores.items()
                    if cid in chunks_by_id and sc >= calibrated_min_score
                }
            else:
                admitted_lex_or_sym = set(lexical_scores) | set(symbol_scores)
                semantic_filtered = {
                    cid: sc
                    for cid, sc in raw_semantic_scores.items()
                    if cid in admitted_lex_or_sym and sc >= UNCALIBRATED_RERANK_FLOOR
                }
        semantic_top = self._top_ids(semantic_filtered, chunks_by_id, CHANNEL_TOP_K)

        fused: dict[str, float] = {}
        sources_map: dict[str, list[str]] = {}
        for channel_name, ranking in (
            ("keyword", lexical_top),
            ("symbol", symbol_top),
            ("semantic", semantic_top),
        ):
            for rank_idx, cid in enumerate(ranking, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (RRF_K + rank_idx)
                sources_map.setdefault(cid, []).append(channel_name)

        if not fused:
            return []

        ordered_ids = sorted(
            fused,
            key=lambda cid: (
                -round(fused[cid], 10),
                chunks_by_id[cid].rel_path,
                chunks_by_id[cid].span.start_line,
                cid,
            ),
        )
        return self._merge_overlapping(ordered_ids, chunks_by_id, fused, sources_map)

    @staticmethod
    def _top_ids(
        scores: dict[str, float],
        chunks_by_id: dict[str, CodeChunk],
        limit: int,
    ) -> list[str]:
        return sorted(
            scores,
            key=lambda cid: (
                -round(scores[cid], 8),
                chunks_by_id[cid].rel_path,
                chunks_by_id[cid].span.start_line,
                cid,
            ),
        )[:limit]

    @staticmethod
    def _score_lexical(query: StructuredQuery, chunks: Sequence[CodeChunk]) -> dict[str, float]:
        if not query.lexical_terms and not query.mentioned_paths:
            return {}
        n_docs = len(chunks)
        chunk_body_terms: list[set[str]] = []
        chunk_path_terms: list[set[str]] = []
        chunk_sym_terms: list[set[str]] = []
        doc_freq: dict[str, int] = {}

        for c in chunks:
            p_terms = set(extract_lexical_terms(c.rel_path.replace("/", " ")))
            s_terms = set(extract_lexical_terms(c.symbol))
            b_terms = set(extract_lexical_terms(c.text[:4000]))
            chunk_path_terms.append(p_terms)
            chunk_sym_terms.append(s_terms)
            chunk_body_terms.append(b_terms)
            for term in (p_terms | s_terms | b_terms):
                doc_freq[term] = doc_freq.get(term, 0) + 1

        avg_lines = sum(c.span.line_count for c in chunks) / max(1, n_docs)
        scores: dict[str, float] = {}
        mentioned_set = {p.lower() for p in query.mentioned_paths}

        for idx, c in enumerate(chunks):
            score = 0.0
            rel_low = c.rel_path.lower()
            for mp in mentioned_set:
                if rel_low == mp or rel_low.endswith("/" + mp):
                    score += 6.0

            length_norm = 0.65 + 0.35 * (c.span.line_count / max(1.0, avg_lines))
            text_low = c.text.lower()
            for term in query.lexical_terms:
                df = doc_freq.get(term, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                if term in chunk_path_terms[idx] or term in rel_low:
                    score += 3.0 * max(0.3, idf)
                if term in chunk_sym_terms[idx]:
                    score += 2.5 * max(0.3, idf)
                if term in chunk_body_terms[idx] or (len(term) >= 2 and term in text_low):
                    score += (1.2 * max(0.25, idf)) / length_norm
            if score > 0:
                scores[c.id] = score
        return scores

    @staticmethod
    def _score_symbols(query: StructuredQuery, chunks: Sequence[CodeChunk]) -> dict[str, float]:
        if not query.symbol_targets:
            return {}
        exact_targets = {s for s in query.symbol_targets if s}
        lower_targets = {s.lower() for s in exact_targets}

        # 第一遍：找到目标符号定义所调用或模块导入的一跳关联符号（从失败函数顺藤摸瓜定位被测实现与跨文件依赖）
        callee_targets: set[str] = set()
        for c in chunks:
            sym_short = c.symbol.split(".")[-1]
            if c.symbol in exact_targets or sym_short in exact_targets or c.symbol.lower() in lower_targets:
                for edge in c.edges:
                    if edge.edge_type in ("calls", "imports"):
                        callee_targets.add(edge.target_symbol)

        scores: dict[str, float] = {}
        for c in chunks:
            score = 0.0
            sym_short = c.symbol.split(".")[-1]
            if c.symbol in exact_targets:
                score += 10.0
            elif sym_short in exact_targets or c.symbol.lower() in lower_targets or sym_short.lower() in lower_targets:
                score += 7.0

            if c.symbol in callee_targets or sym_short in callee_targets:
                score += 5.5

            for edge in c.edges:
                if edge.edge_type in ("calls", "imports"):
                    if edge.target_symbol in exact_targets or edge.target_symbol.lower() in lower_targets:
                        score += 4.0
                        break
                elif edge.edge_type == "defines":
                    if edge.target_symbol in exact_targets:
                        score = max(score, 8.0)

            if score > 0:
                # 正式实现优先于纯类骨架概览，但两者均可召回
                if c.kind == "class_skeleton":
                    score *= 0.92
                scores[c.id] = score
        return scores

    def _merge_overlapping(
        self,
        ordered_ids: Sequence[str],
        chunks_by_id: dict[str, CodeChunk],
        fused_scores: dict[str, float],
        sources_map: dict[str, list[str]],
    ) -> list[MergedCandidate]:
        merged: list[MergedCandidate] = []
        for cid in ordered_ids:
            chunk = chunks_by_id[cid]
            c_sources = sources_map.get(cid, [])
            c_calls = tuple(
                sorted({e.target_symbol for e in chunk.edges if e.edge_type == "calls"})
            )
            # class_skeleton 文本是组装概览而非原始连续区间，不与方法体强行合并行号
            if chunk.kind == "class_skeleton":
                merged.append(
                    MergedCandidate(
                        chunk_id=chunk.id,
                        rel_path=chunk.rel_path,
                        span=chunk.span,
                        symbol=chunk.symbol,
                        kind=chunk.kind,
                        file_sha256=chunk.file_sha256,
                        rrf_score=fused_scores[cid],
                        sources=tuple(dict.fromkeys(c_sources)),
                        called_symbols=c_calls,
                    )
                )
                continue

            combined = False
            for idx, existing in enumerate(merged):
                if (
                    existing.kind != "class_skeleton"
                    and existing.rel_path == chunk.rel_path
                    and existing.file_sha256 == chunk.file_sha256
                    and existing.span.overlaps_or_adjacent(chunk.span, gap=self.merge_gap_lines)
                ):
                    union_span = existing.span.merge(chunk.span)
                    if union_span.line_count <= self.max_merged_lines:
                        union_sources = tuple(dict.fromkeys([*existing.sources, *c_sources]))
                        union_calls = tuple(sorted({*existing.called_symbols, *c_calls}))
                        symbol = existing.symbol if existing.symbol == chunk.symbol else (
                            existing.symbol or chunk.symbol
                        )
                        merged[idx] = MergedCandidate(
                            chunk_id=existing.chunk_id,
                            rel_path=existing.rel_path,
                            span=union_span,
                            symbol=symbol,
                            kind=existing.kind,
                            file_sha256=existing.file_sha256,
                            rrf_score=max(existing.rrf_score, fused_scores[cid]),
                            sources=union_sources,
                            called_symbols=union_calls,
                        )
                        combined = True
                        break
            if not combined:
                merged.append(
                    MergedCandidate(
                        chunk_id=chunk.id,
                        rel_path=chunk.rel_path,
                        span=chunk.span,
                        symbol=chunk.symbol,
                        kind=chunk.kind,
                        file_sha256=chunk.file_sha256,
                        rrf_score=fused_scores[cid],
                        sources=tuple(dict.fromkeys(c_sources)),
                        called_symbols=c_calls,
                    )
                )
        return merged
