"""证据版本生命周期追踪、文件编辑失效传播与跨来源源码区间去重。"""
from __future__ import annotations

import json
from typing import Any, Sequence

from ..codebase.ranker import RetrievedSnippet
from ..domain.coordinates import LineSpan, normalize_rel_path
from ..domain.ports import CandidateBlock, WorkspaceReaderPort
from .models import Evidence, ToolRound


class EvidenceTracker:
    """维护单任务内的证据池：在文件被编辑或复测后自动传播版本失效与必要状态变更。"""

    def __init__(self, workspace_reader: WorkspaceReaderPort | None = None):
        self.workspace_reader = workspace_reader
        self._items: list[Evidence] = []
        self._active_constraints: list[str] = []

    @property
    def items(self) -> list[Evidence]:
        return [e for e in self._items if not e.stale]

    @property
    def all_items(self) -> list[Evidence]:
        return list(self._items)

    @property
    def active_constraints(self) -> tuple[str, ...]:
        return tuple(self._active_constraints)

    def record_tool_execution(
        self,
        tool_name: str,
        tool_args: dict[str, Any] | None,
        result: dict[str, Any],
        new_evidence: Sequence[Evidence],
    ) -> None:
        ok = bool(result.get("ok", False))
        args = tool_args if isinstance(tool_args, dict) else {}

        if tool_name in ("edit_file", "write_file", "delete_file", "rename_file") and ok:
            edited_path = normalize_rel_path(str(args.get("path", "")))
            self._invalidate_path(edited_path)
            if tool_name == "rename_file":
                self._invalidate_path(normalize_rel_path(str(args.get("new_path", ""))))
            # 代码已修改，修改前的失败断言降级为历史动因，等待复测结果决定当前状态
            self._demote_previous_test_failures()
        elif tool_name == "run_command" and ok:
            self._revalidate_all_paths()
            self._demote_previous_test_failures()
        elif tool_name == "run_tests":
            # 新一轮测试已运行：旧测试失败不再作为最新 required 断言
            self._demote_previous_test_failures()

        for ev in new_evidence:
            if ev.kind == "approval_rejection" and ev.text not in self._active_constraints:
                self._active_constraints.append(ev.text)
            self._items.append(ev)

    def _invalidate_path(self, rel_path: str) -> None:
        if not rel_path:
            return
        updated: list[Evidence] = []
        for ev in self._items:
            if ev.rel_path == rel_path and ev.kind == "code_read":
                updated.append(ev.with_status(stale=True, required=False))
            else:
                updated.append(ev)
        self._items = updated

    def _revalidate_all_paths(self) -> None:
        if self.workspace_reader is None:
            return
        updated: list[Evidence] = []
        for ev in self._items:
            if ev.rel_path and ev.file_sha256 and ev.kind == "code_read":
                snap = self.workspace_reader.read_authorized_file(ev.rel_path)
                if snap is None or snap.sha256 != ev.file_sha256:
                    updated.append(ev.with_status(stale=True, required=False))
                    continue
            updated.append(ev)
        self._items = updated

    def _demote_previous_test_failures(self) -> None:
        self._items = [
            ev.with_status(required=False) if ev.kind == "test_failure" and ev.required else ev
            for ev in self._items
        ]


def filter_fresh_evidence(
    evidence: Sequence[Evidence],
    workspace_reader: WorkspaceReaderPort | None,
) -> list[Evidence]:
    """过滤已显式过期或与当前工作区文件指纹不符的旧代码证据。"""
    fresh: list[Evidence] = []
    snap_cache: dict[str, str | None] = {}
    for ev in evidence:
        if ev.stale:
            continue
        if ev.rel_path and ev.file_sha256 and ev.kind == "code_read" and workspace_reader is not None:
            if ev.rel_path not in snap_cache:
                snap = workspace_reader.read_authorized_file(ev.rel_path)
                snap_cache[ev.rel_path] = snap.sha256 if snap is not None else None
            if snap_cache[ev.rel_path] != ev.file_sha256:
                continue
        fresh.append(ev)
    return fresh


def compact_tool_round(tool_round: ToolRound, max_chars_per_tool: int = 2_400) -> list[dict[str, Any]]:
    """仅压缩工具响应正文，完整保留角色、调用 ID、函数名、原始参数、成功状态与退出码。"""
    compacted_tools: list[dict[str, Any]] = []
    for msg in tool_round.ordered_tool_messages:
        item = dict(msg)
        raw_content = str(item.get("content", ""))
        if len(raw_content) > max_chars_per_tool:
            try:
                parsed = json.loads(raw_content)
            except json.JSONDecodeError:
                parsed = None
            if isinstance(parsed, dict):
                out_str = str(parsed.get("output", ""))
                head = out_str[: int(max_chars_per_tool * 0.55)]
                tail = out_str[-int(max_chars_per_tool * 0.25) :] if len(out_str) > max_chars_per_tool else ""
                short_payload = {k: v for k, v in parsed.items() if k != "output"}
                short_payload["output"] = (
                    head + ("\n[轮次预算压缩]\n" + tail if tail else "\n[轮次预算压缩]")
                )[:max_chars_per_tool]
                short_payload["truncated"] = True
                item["content"] = json.dumps(short_payload, ensure_ascii=False, default=str)
            else:
                head_len = int(max_chars_per_tool * 0.6)
                tail_len = int(max_chars_per_tool * 0.25)
                item["content"] = raw_content[:head_len] + "\n[轮次预算压缩]\n" + raw_content[-tail_len:]
        compacted_tools.append(item)
    return [tool_round.assistant_message, *compacted_tools]


def _normalize_retrieved_item(
    raw: RetrievedSnippet | dict[str, Any],
    rank_idx: int,
) -> RetrievedSnippet | None:
    if isinstance(raw, RetrievedSnippet):
        return raw
    if not isinstance(raw, dict):
        return None
    rel_path = normalize_rel_path(str(raw.get("path", "")))
    text = str(raw.get("text", ""))
    if not rel_path or not text.strip():
        return None
    start = raw.get("start", 1)
    end = raw.get("end", start)
    s_line = start if isinstance(start, int) and start >= 1 else 1
    e_line = end if isinstance(end, int) and end >= s_line else s_line
    cid = str(raw.get("id") or f"ret_{rank_idx}_{rel_path}_{s_line}_{e_line}")
    return RetrievedSnippet(
        chunk_id=cid,
        rel_path=rel_path,
        span=LineSpan(s_line, e_line),
        symbol=str(raw.get("symbol", "")),
        kind=str(raw.get("kind", "function")),
        text=text,
        file_sha256=str(raw.get("sha256", raw.get("version", ""))),
        rrf_score=float(raw.get("score", 0.0) or 0.0),
        sources=tuple(raw.get("sources") or ()),
        called_symbols=tuple(raw.get("called_symbols") or ()),
    )


def merge_and_build_candidates(
    *,
    rounds: Sequence[ToolRound],
    active_evidence: Sequence[Evidence],
    retrieved_chunks: Sequence[RetrievedSnippet | dict[str, Any]],
    previous_summary: str,
    memory_hints: str,
    workspace_reader: WorkspaceReaderPort | None,
) -> tuple[list[CandidateBlock], float]:
    """跨来源源码区间去重并构建统一候选池，同时按真实有效源码范围计算 duplicate_source_ratio。"""
    error_paths = {e.rel_path for e in active_evidence if e.rel_path and (e.required or e.priority == 1)}
    error_symbols: set[str] = set()
    required_call_ids = {e.call_id for e in active_evidence if e.required and e.call_id}

    # 统计主动读取与检索候选的源码字符重叠率（1 - 去重后源码字符数 / 去重前源码字符数）
    read_ranges: dict[tuple[str, str], list[LineSpan]] = {}
    total_source_chars = 0
    covered_lines_by_file: dict[tuple[str, str], dict[int, int]] = {}

    def register_source_span(rel_path: str, sha: str, span: LineSpan, text: str) -> None:
        nonlocal total_source_chars
        if not rel_path or not text:
            return
        lines = text.splitlines()
        total_source_chars += sum(len(ln) for ln in lines)
        key = (rel_path, sha)
        line_map = covered_lines_by_file.setdefault(key, {})
        for offset, ln in enumerate(lines):
            line_no = span.start_line + offset
            if line_no <= span.end_line:
                line_map[line_no] = max(line_map.get(line_no, 0), len(ln))

    for ev in active_evidence:
        if ev.kind == "code_read" and ev.rel_path and ev.span is not None:
            read_ranges.setdefault((ev.rel_path, ev.file_sha256), []).append(ev.span)
            register_source_span(ev.rel_path, ev.file_sha256, ev.span, ev.text)

    # 先构建工具轮次候选
    candidates: list[CandidateBlock] = []
    total_rounds = len(rounds)
    round_call_ids_with_reads: set[str] = {
        ev.call_id for ev in active_evidence if ev.kind == "code_read" and ev.call_id
    }

    for r in rounds:
        touches_err = bool(set(r.call_ids) & required_call_ids) or any(
            ep and ep in str(m.get("content", ""))
            for ep in error_paths
            for m in r.ordered_tool_messages
        )
        is_recent = r.sequence >= max(0, total_rounds - 2)
        if set(r.call_ids) & required_call_ids or (r.has_failure and touches_err):
            tier = 1
        elif is_recent:
            tier = 1
        else:
            tier = 3

        full_msgs = r.to_messages()
        compact_msgs = compact_tool_round(r)
        supports_compact = compact_msgs != full_msgs
        candidates.append(
            CandidateBlock(
                id=f"round_{r.sequence}",
                kind="tool_round",
                priority_tier=tier,
                freshness_seq=1_000 + r.sequence,
                full_content=full_msgs,
                compact_content=compact_msgs if supports_compact else None,
                supports_compact=supports_compact,
                has_failure=r.has_failure,
                touches_error_location=touches_err,
                call_ids=r.call_ids,
            )
        )

    # 处理检索候选：校验当前文件指纹，剔除与同版本已读范围完全包含的冗余正文
    normalized_snips: list[RetrievedSnippet] = []
    for idx, raw_item in enumerate(retrieved_chunks):
        snip = _normalize_retrieved_item(raw_item, idx)
        if snip is None:
            continue
        if workspace_reader is not None and len(snip.file_sha256) == 64:
            snap = workspace_reader.read_authorized_file(snip.rel_path)
            if snap is None or snap.sha256 != snip.file_sha256:
                continue
        register_source_span(snip.rel_path, snip.file_sha256, snip.span, snip.text)
        normalized_snips.append(snip)
        if snip.rel_path in error_paths and snip.symbol:
            error_symbols.add(snip.symbol)
            error_symbols.add(snip.symbol.split(".")[-1])

    # 同批次检索块按 (rel_path, file_sha256) 合并重叠区间，并跳过已被未淘汰主动读取完全覆盖的范围
    deduped_snips: list[RetrievedSnippet] = []
    for snip in normalized_snips:
        # 检查是否已被同版本 read_file 完全覆盖（若对应 read 轮次保留，则避免完全相同的代码块重复占额度）
        prior_spans = read_ranges.get((snip.rel_path, snip.file_sha256), [])
        if prior_spans and round_call_ids_with_reads and any(ps.contains(snip.span) for ps in prior_spans):
            # 降为较低优先级兜底：仅当预算充裕或原读取轮次被省略时补充
            already_read = True
        else:
            already_read = False

        merged_into_existing = False
        for e_idx, existing in enumerate(deduped_snips):
            if (
                existing.rel_path == snip.rel_path
                and existing.file_sha256 == snip.file_sha256
                and existing.kind != "class_skeleton"
                and snip.kind != "class_skeleton"
                and existing.span.overlaps_or_adjacent(snip.span, gap=1)
            ):
                union_span = existing.span.merge(snip.span)
                if workspace_reader is not None:
                    snap = workspace_reader.read_authorized_file(snip.rel_path)
                    merged_text = (
                        union_span.slice_lines(snap.content.splitlines())
                        if snap is not None
                        else existing.text + "\n" + snip.text
                    )
                else:
                    merged_text = existing.text if existing.span.contains(snip.span) else (existing.text + "\n" + snip.text)
                deduped_snips[e_idx] = RetrievedSnippet(
                    chunk_id=existing.chunk_id,
                    rel_path=existing.rel_path,
                    span=union_span,
                    symbol=existing.symbol or snip.symbol,
                    kind=existing.kind,
                    text=merged_text[:8000],
                    file_sha256=existing.file_sha256,
                    rrf_score=max(existing.rrf_score, snip.rrf_score),
                    sources=tuple(dict.fromkeys([*existing.sources, *snip.sources])),
                    called_symbols=tuple(sorted({*existing.called_symbols, *snip.called_symbols})),
                )
                merged_into_existing = True
                break
        if not merged_into_existing:
            if already_read:
                # 标记较低优先级，避免挤占未读跨文件代码
                snip = RetrievedSnippet(
                    chunk_id=snip.chunk_id,
                    rel_path=snip.rel_path,
                    span=snip.span,
                    symbol=snip.symbol,
                    kind=snip.kind,
                    text=snip.text,
                    file_sha256=snip.file_sha256,
                    rrf_score=snip.rrf_score * 0.5,
                    sources=snip.sources,
                    called_symbols=snip.called_symbols,
                )
            deduped_snips.append(snip)

    for rank_idx, snip in enumerate(deduped_snips):
        touches_err = snip.rel_path in error_paths
        is_caller = bool(set(snip.called_symbols) & error_symbols)
        tier = 1 if (touches_err or is_caller) else 2

        header = f"[{snip.rel_path}:{snip.span.format_compact()}]" + (f" {snip.symbol}" if snip.symbol else "")
        full_block = f"{header}\n{snip.text}"
        snip_lines = snip.text.splitlines()
        if len(snip_lines) > 10:
            sig_preview = "\n".join(snip_lines[:8]) + f"\n# ... (共 {len(snip_lines)} 行，摘要省略其余实现)"
            compact_block: str | None = f"{header} (摘要)\n{sig_preview}"
        else:
            compact_block = None

        candidates.append(
            CandidateBlock(
                id=snip.chunk_id,
                kind="retrieved_code",
                priority_tier=tier,
                freshness_seq=500 - rank_idx,
                full_content=full_block,
                compact_content=compact_block,
                supports_compact=compact_block is not None,
                rel_path=snip.rel_path,
                span=snip.span,
                file_sha256=snip.file_sha256,
                symbol=snip.symbol,
                rrf_score=snip.rrf_score,
                touches_error_location=touches_err,
                is_caller_related=is_caller,
                source_tags=snip.sources,
            )
        )

    # 旧会话参考与历史经验提示作为独立的数据候选块参与预算竞争，绝不污染 system 消息
    if previous_summary and previous_summary.strip():
        prev_clean = previous_summary.strip()
        compact_prev = prev_clean[-1_200:] if len(prev_clean) > 1_500 else None
        candidates.append(
            CandidateBlock(
                id="ref_previous_dialog",
                kind="session_previous",
                priority_tier=3,
                freshness_seq=100,
                full_content=prev_clean[:6_000],
                compact_content=compact_prev,
                supports_compact=compact_prev is not None,
            )
        )

    if memory_hints and memory_hints.strip():
        candidates.append(
            CandidateBlock(
                id="ref_memory_hints",
                kind="memory_hints",
                priority_tier=4,
                freshness_seq=50,
                full_content=memory_hints.strip()[:1_500],
                supports_compact=False,
            )
        )

    unique_source_chars = sum(
        sum(line_map.values()) for line_map in covered_lines_by_file.values()
    )
    if total_source_chars > 0 and total_source_chars >= unique_source_chars:
        dup_ratio = round(1.0 - (unique_source_chars / total_source_chars), 4)
    else:
        dup_ratio = 0.0

    return candidates, max(0.0, min(1.0, dup_ratio))
