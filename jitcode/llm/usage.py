"""模型调用三态用量账本：严格区分服务端实测（measured）、推算（derived）与本地估算（estimated）。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

UsageSource = Literal["measured", "derived", "estimated"]


@dataclass(frozen=True)
class UsageRecord:
    """单次模型请求尝试的不可变用量结算记录。"""

    attempt_id: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    source: UsageSource

    def as_event_params(self) -> dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "tokens": self.total_tokens,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "usage_source": self.source,
        }


def resolve_usage_record(
    attempt_id: str,
    raw_usage: dict[str, Any] | None,
    *,
    estimated_input: int,
    estimated_output: int,
) -> UsageRecord:
    """根据服务端返回（或缺失）的 usage 字典与本地估算值生成唯一结算记录。"""
    usage = raw_usage if isinstance(raw_usage, dict) else {}
    raw_in = usage.get("prompt_tokens", usage.get("input_tokens"))
    raw_out = usage.get("completion_tokens", usage.get("output_tokens"))
    raw_total = usage.get("total_tokens")

    has_in = isinstance(raw_in, int) and not isinstance(raw_in, bool) and raw_in >= 0
    has_out = isinstance(raw_out, int) and not isinstance(raw_out, bool) and raw_out >= 0
    has_total = isinstance(raw_total, int) and not isinstance(raw_total, bool) and raw_total >= 0

    if has_in and has_out:
        in_tok = int(raw_in)
        out_tok = int(raw_out)
        if has_total and int(raw_total) > 0:
            return UsageRecord(attempt_id, in_tok, out_tok, int(raw_total), "measured")
        return UsageRecord(attempt_id, in_tok, out_tok, in_tok + out_tok, "derived")

    if has_total and int(raw_total) > 0:
        tot_tok = int(raw_total)
        in_tok = int(raw_in) if has_in else min(tot_tok, max(0, estimated_input))
        out_tok = int(raw_out) if has_out else max(0, tot_tok - in_tok)
        return UsageRecord(attempt_id, in_tok, out_tok, tot_tok, "derived")

    safe_in = max(0, int(estimated_input))
    safe_out = max(0, int(estimated_output))
    return UsageRecord(attempt_id, safe_in, safe_out, safe_in + safe_out, "estimated")
