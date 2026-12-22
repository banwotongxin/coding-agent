"""Token 感知的代码语义切分器：优先沿 AST 顶层语句边界无损切分，超长语句回退带重叠行滑窗。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from ..domain.coordinates import LineSpan, stable_id
from ..llm.tokenizer import ConservativeBoundCounter, TokenCounter
from .parser import SymbolEdge, SyntaxBlock, select_parser_for_path


@dataclass
class CodeChunk:
    """工作区代码的最小索引与召回单元，行区间为 1-based 闭区间 LineSpan。"""

    id: str
    rel_path: str
    span: LineSpan
    symbol: str
    kind: str
    signature: str
    text: str
    file_sha256: str
    edges: tuple[SymbolEdge, ...] = ()
    vector: list[float] | None = None
    vector_id: int = 0

    @property
    def start_line(self) -> int:
        return self.span.start_line

    @property
    def end_line(self) -> int:
        return self.span.end_line

    def embedding_text(self) -> str:
        header = f"file: {self.rel_path}\nsymbol: {self.symbol}\nsignature: {self.signature}\n"
        return header + self.text


class SemanticChunker:
    """将语法块切分为满足嵌入模型窗口的确定性 CodeChunk 序列。"""

    VERSION = "ast-token-v2"

    def __init__(
        self,
        *,
        counter: TokenCounter | None = None,
        max_chunk_tokens: int = 512,
        overlap_tokens: int = 64,
    ):
        self.counter = counter or ConservativeBoundCounter()
        self.max_chunk_tokens = max(96, max_chunk_tokens)
        self.overlap_tokens = max(0, min(overlap_tokens, self.max_chunk_tokens // 3))

    def chunk_file(self, rel_path: str, content: str, file_sha256: str) -> list[CodeChunk]:
        all_lines = content.splitlines()
        if not all_lines:
            return []
        parser = select_parser_for_path(rel_path)
        blocks = parser.parse(rel_path, content)
        chunks: list[CodeChunk] = []
        for block in blocks:
            chunks.extend(self._chunk_syntax_block(rel_path, all_lines, file_sha256, block))
        return chunks

    def _chunk_syntax_block(
        self,
        rel_path: str,
        all_lines: Sequence[str],
        file_sha256: str,
        block: SyntaxBlock,
    ) -> list[CodeChunk]:
        header = f"file: {rel_path}\nsymbol: {block.symbol}\nsignature: {block.signature}\n"
        header_cost = self.counter.count_text(header)
        body_budget = max(64, self.max_chunk_tokens - header_cost)

        if self.counter.count_text(block.text) <= body_budget:
            return [self._build_chunk(rel_path, file_sha256, block.span, block, block.text)]

        # 优先沿 AST 顶层语句边界贪心合并切分
        if block.statement_spans and block.kind in ("function", "method"):
            stmt_chunks = self._split_by_statements(rel_path, all_lines, file_sha256, block, body_budget)
            if stmt_chunks:
                return stmt_chunks

        return self._split_by_sliding_lines(rel_path, all_lines, file_sha256, block, body_budget)

    def _split_by_statements(
        self,
        rel_path: str,
        all_lines: Sequence[str],
        file_sha256: str,
        block: SyntaxBlock,
        body_budget: int,
    ) -> list[CodeChunk]:
        first_stmt_start = block.statement_spans[0].start_line
        preamble_end = max(block.span.start_line, first_stmt_start - 1)
        segments: list[LineSpan] = []

        # 将函数签名与装饰器并入第一条语句起点
        for idx, stmt_span in enumerate(block.statement_spans):
            seg_start = block.span.start_line if idx == 0 else stmt_span.start_line
            seg_end = max(seg_start, stmt_span.end_line)
            if idx == 0 and seg_end < preamble_end:
                seg_end = preamble_end
            segments.append(LineSpan(seg_start, seg_end))

        result: list[CodeChunk] = []
        cur_start: int | None = None
        cur_end: int | None = None

        for seg in segments:
            seg_text = seg.slice_lines(all_lines)
            if self.counter.count_text(seg_text) > body_budget:
                if cur_start is not None and cur_end is not None:
                    merged_span = LineSpan(cur_start, cur_end)
                    result.append(
                        self._build_chunk(rel_path, file_sha256, merged_span, block, merged_span.slice_lines(all_lines))
                    )
                    cur_start = cur_end = None
                sub_block = SyntaxBlock(
                    symbol=block.symbol,
                    kind=block.kind,
                    span=seg,
                    signature=block.signature,
                    text=seg_text,
                    edges=block.edges,
                )
                result.extend(self._split_by_sliding_lines(rel_path, all_lines, file_sha256, sub_block, body_budget))
                continue

            if cur_start is None:
                cur_start, cur_end = seg.start_line, seg.end_line
            else:
                trial_span = LineSpan(cur_start, seg.end_line)
                if self.counter.count_text(trial_span.slice_lines(all_lines)) <= body_budget:
                    cur_end = seg.end_line
                else:
                    committed = LineSpan(cur_start, cur_end)  # type: ignore[arg-type]
                    result.append(
                        self._build_chunk(rel_path, file_sha256, committed, block, committed.slice_lines(all_lines))
                    )
                    cur_start, cur_end = seg.start_line, seg.end_line

        if cur_start is not None and cur_end is not None:
            final_span = LineSpan(cur_start, cur_end)
            result.append(
                self._build_chunk(rel_path, file_sha256, final_span, block, final_span.slice_lines(all_lines))
            )
        return result

    def _split_by_sliding_lines(
        self,
        rel_path: str,
        all_lines: Sequence[str],
        file_sha256: str,
        block: SyntaxBlock,
        body_budget: int,
    ) -> list[CodeChunk]:
        # 对 class_skeleton，其 text 可能由骨架行拼装而非原始连续全文；若非原始切片则按自身行切
        if block.kind == "class_skeleton":
            lines = block.text.splitlines()
            base_line = block.span.start_line
            max_line = block.span.end_line
            use_own_lines = True
        else:
            lines = list(all_lines[block.span.start_line - 1 : block.span.end_line])
            base_line = block.span.start_line
            max_line = block.span.end_line
            use_own_lines = False

        if not lines:
            return []

        line_costs = [max(1, self.counter.count_text(line) + 1) for line in lines]
        chunks: list[CodeChunk] = []
        idx = 0
        n = len(lines)

        while idx < n:
            running = 0
            end_idx = idx
            while end_idx < n and (running + line_costs[end_idx] <= body_budget or end_idx == idx):
                running += line_costs[end_idx]
                end_idx += 1

            raw_start = min(max_line, base_line + idx)
            raw_end = min(max_line, max(raw_start, base_line + end_idx - 1))
            span = LineSpan(raw_start, raw_end)
            seg_text = "\n".join(lines[idx:end_idx]) if use_own_lines else span.slice_lines(all_lines)
            if seg_text.strip():
                chunks.append(self._build_chunk(rel_path, file_sha256, span, block, seg_text[:6000]))

            if end_idx >= n:
                break

            # 回退最多 overlap_tokens 的重叠行，同时保证窗口起点严格递增防止死循环
            overlap_used = 0
            next_idx = end_idx
            while next_idx - 1 > idx and overlap_used + line_costs[next_idx - 1] <= self.overlap_tokens:
                overlap_used += line_costs[next_idx - 1]
                next_idx -= 1
            idx = max(idx + 1, next_idx)

        return chunks

    @staticmethod
    def _build_chunk(
        rel_path: str,
        file_sha256: str,
        span: LineSpan,
        block: SyntaxBlock,
        text: str,
    ) -> CodeChunk:
        cid = stable_id(
            "chk",
            rel_path,
            span.start_line,
            span.end_line,
            block.symbol,
            block.kind,
            file_sha256,
        )
        return CodeChunk(
            id=cid,
            rel_path=rel_path,
            span=span,
            symbol=block.symbol,
            kind=block.kind,
            signature=block.signature,
            text=text,
            file_sha256=file_sha256,
            edges=block.edges,
        )
