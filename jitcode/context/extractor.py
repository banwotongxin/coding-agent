"""截断前结构化证据提取器与工具响应归一化。"""
from __future__ import annotations

import json
import re
from typing import Any

from ..domain.coordinates import LineSpan, normalize_rel_path, stable_id
from ..domain.ports import WorkspaceReaderPort
from .models import Evidence

MAX_TOOL_JSON_CHARS = 12_000
EVIDENCE_LINE_SCAN = 5_000
MAX_EVIDENCE_PER_CALL = 12

_ERROR_RE = re.compile(
    r"(?i)(traceback|assertionerror|\bassert\b|expected\s*[:=]?[^\n]{0,100}(?:got|actual)"
    r"|\bfailed\b|\berror\b|exception|exit(?:\s+code)?[=: ]+[1-9])"
)
_ASSERT_KEY_RE = re.compile(
    r"(?i)(assertionerror|\bassert\b|expected\s*[:=]?[^\n]{0,100}(?:got|actual)|\bfailed\b|error:)"
)
_LOCATION_RE = re.compile(
    r"(?:File\s+\"(?P<qpath>[^\"]+\.(?:py|js|jsx|ts|tsx|java|go|rs|rb|php|cs|cpp|c|h|hpp|swift|kt))\",\s*line\s*(?P<qline>\d{1,6}))"
    r"|(?P<cpath>(?:[A-Za-z0-9_.-]+[/\\])*[A-Za-z0-9_.-]+\.(?:py|js|jsx|ts|tsx|java|go|rs|rb|php|cs|cpp|c|h|hpp|swift|kt)):(?P<cline>\d{1,6})"
)


def pack_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str)


def make_evidence(
    *,
    text: str,
    source: str,
    call_id: str,
    kind: str,
    priority: int,
    required: bool,
    rel_path: str = "",
    span: LineSpan | None = None,
    file_sha256: str = "",
) -> Evidence:
    norm_path = normalize_rel_path(rel_path) if rel_path else ""
    clean_text = text.strip()[:2_400]
    span_key = f"{span.start_line}-{span.end_line}" if span is not None else ""
    ev_id = stable_id("ev", call_id, kind, norm_path, span_key, clean_text)
    return Evidence(
        id=ev_id,
        source=source,
        call_id=call_id,
        kind=kind,
        text=clean_text,
        priority=priority,
        required=required,
        rel_path=norm_path,
        span=span,
        file_sha256=file_sha256,
    )


def _match_workspace_location(
    line: str,
    workspace_reader: WorkspaceReaderPort | None,
) -> tuple[str, LineSpan | None, str]:
    for match in _LOCATION_RE.finditer(line):
        raw_path = match.group("qpath") or match.group("cpath") or ""
        raw_line = match.group("qline") or match.group("cline") or "0"
        line_no = max(1, int(raw_line))
        norm = normalize_rel_path(raw_path)
        if not norm:
            continue
        if workspace_reader is not None:
            snap = workspace_reader.read_authorized_file(norm)
            if snap is None:
                # 尝试剥离绝对工作区前缀，排除站点包外部路径
                parts = norm.split("/")
                matched_snap = None
                for i in range(1, min(6, len(parts))):
                    candidate = "/".join(parts[-i:])
                    matched_snap = workspace_reader.read_authorized_file(candidate)
                    if matched_snap is not None:
                        norm = matched_snap.rel_path
                        break
                if matched_snap is None:
                    continue
                snap = matched_snap
            clamped = min(line_no, max(1, len(snap.content.splitlines())))
            return norm, LineSpan(clamped, clamped), snap.sha256
        return norm, LineSpan(line_no, line_no), ""
    return "", None, ""


def extract_evidence(
    tool_name: str = "",
    result: dict[str, Any] | None = None,
    call_id: str = "",
    *,
    tool_args: dict[str, Any] | None = None,
    workspace_reader: WorkspaceReaderPort | None = None,
) -> list[Evidence]:
    """在任何正文截断发生前，从工具执行结果中提取错误断言、工作区栈帧、读取范围及拒绝约束。"""
    payload = result if isinstance(result, dict) else {"ok": False, "output": str(result)}
    args = tool_args if isinstance(tool_args, dict) else {}
    found: list[Evidence] = []
    ok = bool(payload.get("ok", False))
    output = str(payload.get("output", ""))

    # 1. 处理审批拒绝与权限限制
    if not ok and any(token in output for token in ("只读或未获批准", "只读模式禁止", "禁止访问")):
        target = normalize_rel_path(str(args.get("path", "")))
        found.append(
            make_evidence(
                text=f"工具 {tool_name} 被拒绝（{target or '无路径'}）：{output[:300]}",
                source="permission",
                call_id=call_id,
                kind="approval_rejection",
                priority=1,
                required=True,
                rel_path=target,
            )
        )

    # 2. 处理 read_file 精确范围与版本绑定
    if tool_name == "read_file" and ok and output:
        rel = normalize_rel_path(str(args.get("path", payload.get("path", ""))))
        start_arg = args.get("start", 1)
        start_line = start_arg if isinstance(start_arg, int) and start_arg >= 1 else 1
        line_count = max(1, len(output.splitlines()))
        end_arg = args.get("end")
        end_line = (
            end_arg
            if isinstance(end_arg, int) and end_arg >= start_line
            else (start_line + line_count - 1)
        )
        sha = str(payload.get("revision", payload.get("sha256", "")))
        if not sha and rel and workspace_reader is not None:
            snap = workspace_reader.read_authorized_file(rel)
            if snap is not None:
                sha = snap.sha256
                total_l = max(1, len(snap.content.splitlines()))
                start_line = min(start_line, total_l)
                end_line = min(max(start_line, end_line), total_l)
        found.append(
            make_evidence(
                text=output[:2_000],
                source="read_file",
                call_id=call_id,
                kind="code_read",
                priority=2,
                required=False,
                rel_path=rel,
                span=LineSpan(start_line, end_line) if rel else None,
                file_sha256=sha,
            )
        )
        return found

    # 3. 合并执行器流式采样的高亮证据（处理超过 64KiB 被截断的尾部断言）
    explicit_items: list[Any] = []
    if isinstance(payload.get("evidence"), list):
        explicit_items.extend(payload["evidence"])
    elif isinstance(payload.get("stream_highlights"), str) and payload["stream_highlights"].strip():
        explicit_items.append({
            "kind": "stream_key_lines",
            "priority": 1,
            "required": tool_name == "run_tests" and not ok,
            "text": payload["stream_highlights"],
        })

    is_failed_test = tool_name == "run_tests" and (not ok or payload.get("exit_code", 0) not in (0, None))

    for item in explicit_items[:MAX_EVIDENCE_PER_CALL]:
        if isinstance(item, str) and item.strip():
            rel, span, sha = _match_workspace_location(item, workspace_reader)
            found.append(
                make_evidence(
                    text=item.strip(),
                    source="runtime_stream",
                    call_id=call_id,
                    kind="test_failure" if is_failed_test else "runtime_summary",
                    priority=1 if is_failed_test else 2,
                    required=bool(is_failed_test and _ASSERT_KEY_RE.search(item)),
                    rel_path=rel,
                    span=span,
                    file_sha256=sha,
                )
            )
        elif isinstance(item, dict) and str(item.get("text", "")).strip():
            raw_text = str(item["text"]).strip()
            rel = normalize_rel_path(str(item.get("path", "")))
            start = item.get("start_line") or item.get("line")
            end = item.get("end_line") or start
            span = (
                LineSpan(min(start, end), max(start, end))
                if isinstance(start, int) and isinstance(end, int) and min(start, end) >= 1
                else None
            )
            sha = str(item.get("revision", ""))
            if not rel:
                rel, span, sha = _match_workspace_location(raw_text, workspace_reader)
            found.append(
                make_evidence(
                    text=raw_text,
                    source="runtime_stream",
                    call_id=call_id,
                    kind="test_failure" if is_failed_test else str(item.get("kind", "runtime_summary")),
                    priority=int(item.get("priority", 1 if is_failed_test else 2)),
                    required=bool(item.get("required", False) or (is_failed_test and _ASSERT_KEY_RE.search(raw_text))),
                    rel_path=rel,
                    span=span,
                    file_sha256=sha,
                )
            )

    # 4. 扫描原始输出中的关键错误行、断言差异与工作区栈帧（支持中段断言提取与重复堆栈计数）
    if output:
        lines = output.splitlines()
        # 同时覆盖头部、中部与尾部：若行数超限则扫描头 1000 行 + 尾 4000 行 + 所有匹配行
        if len(lines) > EVIDENCE_LINE_SCAN:
            indexed_lines = list(enumerate(lines))
        else:
            indexed_lines = list(enumerate(lines))

        hit_positions: list[int] = []
        for idx, line in indexed_lines:
            if _ERROR_RE.search(line) or _LOCATION_RE.search(line):
                hit_positions.append(idx)

        def clip_long_line(line_str: str) -> str:
            if len(line_str) <= 1_000:
                return line_str
            m = _ERROR_RE.search(line_str) or _LOCATION_RE.search(line_str)
            if m is not None:
                left = max(0, m.start() - 200)
                right = min(len(line_str), m.end() + 600)
                return ("..." if left else "") + line_str[left:right] + ("..." if right < len(line_str) else "")
            return line_str[:1_000] + "..."

        snippet_counts: dict[str, int] = {}
        snippet_meta: dict[str, tuple[str, LineSpan | None, str, bool]] = {}
        for pos in hit_positions:
            window: list[str] = []
            best_rel, best_span, best_sha = "", None, ""
            for near in range(max(0, pos - 1), min(len(lines), pos + 3)):
                raw_ln = lines[near]
                if not best_rel:
                    best_rel, best_span, best_sha = _match_workspace_location(raw_ln, workspace_reader)
                if near == pos:
                    window.append(clip_long_line(raw_ln))
                elif len(raw_ln) <= 350:
                    window.append(raw_ln)
            snippet = "\n".join(window).strip()
            if not snippet:
                continue
            snippet_counts[snippet] = snippet_counts.get(snippet, 0) + 1
            if snippet not in snippet_meta:
                is_req = bool(is_failed_test and _ASSERT_KEY_RE.search(snippet))
                snippet_meta[snippet] = (best_rel, best_span, best_sha, is_req)

        for snippet, count in list(snippet_counts.items())[:MAX_EVIDENCE_PER_CALL]:
            rel, span, sha, is_req = snippet_meta[snippet]
            rendered = f"{snippet}\n[相同堆栈共出现 {count} 次]" if count > 1 else snippet
            found.append(
                make_evidence(
                    text=rendered,
                    source="tool_output",
                    call_id=call_id,
                    kind="test_failure" if is_failed_test else "diagnostic",
                    priority=1 if (is_failed_test or is_req) else 2,
                    required=is_req,
                    rel_path=rel,
                    span=span,
                    file_sha256=sha,
                )
            )

    # 若测试失败但仅收到截断提示、无任何断言文本，保留明确失败状态，绝不伪造断言
    if is_failed_test and not any(e.required for e in found):
        exit_code = payload.get("exit_code", "unknown")
        truncated_flag = bool(payload.get("truncated", False))
        note = (
            f"run_tests 失败 (exit_code={exit_code}, truncated={truncated_flag})；"
            + ("原始输出已截断且未捕获到具体断言行" if truncated_flag else output[:400] or "无详细输出")
        )
        found.append(
            make_evidence(
                text=note,
                source="tool_status",
                call_id=call_id,
                kind="test_failure",
                priority=1,
                required=True,
            )
        )

    # 去重：若流式摘要与原始输出捕获了包含相同核心文本的断言，合并保留带路径信息且优先级最高的一条
    deduped: dict[str, Evidence] = {}
    for ev in sorted(found, key=lambda x: (x.priority, 0 if x.required else 1, 0 if x.rel_path else 1)):
        deduped.setdefault(ev.id, ev)

    ordered = sorted(
        deduped.values(),
        key=lambda e: (e.priority, 0 if e.required else 1, e.rel_path, e.span or LineSpan(1, 1), e.id),
    )
    return ordered[:MAX_EVIDENCE_PER_CALL]


def prepare_tool_result(
    tool_name: str,
    result: dict[str, Any],
    call_id: str,
    *,
    tool_args: dict[str, Any] | None = None,
    workspace_reader: WorkspaceReaderPort | None = None,
) -> dict[str, Any]:
    """在截断前提取结构化证据，并构造良构 JSON 的 role=tool 消息与 500 字符界面预览。"""
    payload = result if isinstance(result, dict) else {"ok": False, "output": str(result)}
    evidence = extract_evidence(
        tool_name,
        payload,
        call_id,
        tool_args=tool_args,
        workspace_reader=workspace_reader,
    )
    preview_obj = {k: v for k, v in payload.items() if k not in ("evidence", "stream_highlights")}
    preview = pack_json(preview_obj)[:500]

    clean_base = {k: v for k, v in payload.items() if k not in ("evidence", "stream_highlights")}
    serialized_full = pack_json(clean_base)
    upstream_truncated = bool(payload.get("truncated", False))

    if len(serialized_full) <= MAX_TOOL_JSON_CHARS and not (upstream_truncated and evidence):
        content = serialized_full
    else:
        output = str(payload.get("output", ""))
        head = output[:2_200]
        tail = output[-2_200:] if len(output) > 2_200 else ""
        key_lines = "\n---\n".join(e.text for e in evidence[:6])[:5_400]
        parts = [
            head,
            "[关键证据摘要]\n" + key_lines if key_lines else "",
            "[输出尾部]\n" + tail if tail else "",
        ]
        compact_output = "\n\n".join(p for p in parts if p).strip()[:MAX_TOOL_JSON_CHARS]
        compact_payload = {
            k: v for k, v in payload.items() if k not in ("output", "evidence", "stream_highlights")
        }
        compact_payload["output"] = compact_output
        compact_payload["compacted"] = True
        # 任一环节省略了正文，均保留 truncated=True，绝不因二次压缩清除上游截断标记
        compact_payload["truncated"] = True
        first_loc = next((e for e in evidence if e.rel_path), None)
        if first_loc is not None:
            loc_str = (
                f"{first_loc.rel_path}:{first_loc.span.format_compact()}"
                if first_loc.span is not None
                else first_loc.rel_path
            )
            compact_payload.setdefault("location", loc_str)
        content = pack_json(compact_payload)

    message = {"role": "tool", "tool_call_id": call_id, "content": content}
    return {"message": message, "evidence": evidence, "preview": preview}
