"""A 板块：结构化任务计划（update_plan）。"""
from __future__ import annotations

from typing import Any

STATUSES = ("pending", "in_progress", "done", "skipped")
MARKS = {"pending": "[ ]", "in_progress": "[>]", "done": "[x]", "skipped": "[-]"}
MAX_ITEMS = 12
MAX_TITLE = 200

PLAN_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "update_plan",
        "description": (
            "创建或整体替换任务计划，适用于 3 步以上的任务。传入完整列表（最多 12 项），"
            "同一时刻至多一项 in_progress。该工具不计入工具调用预算。"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_ITEMS,
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "status": {"type": "string", "enum": list(STATUSES)},
                        },
                        "required": ["title", "status"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
}


def _validate(items: Any) -> list[dict[str, str]]:
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_ITEMS:
        raise ValueError(f"计划必须是 1 至 {MAX_ITEMS} 项的数组")
    result: list[dict[str, str]] = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"title", "status"}:
            raise ValueError("计划项必须且只能包含 title 和 status")
        title, status = item["title"], item["status"]
        if not isinstance(title, str) or not title.strip():
            raise ValueError("计划项 title 必须是非空字符串")
        if status not in STATUSES:
            raise ValueError("计划项 status 必须是 " + "/".join(STATUSES))
        normalized = " ".join(title.split())
        if len(normalized) > MAX_TITLE:
            raise ValueError(f"计划项 title 不能超过 {MAX_TITLE} 字符")
        result.append({"title": normalized, "status": status})
    if sum(item["status"] == "in_progress" for item in result) > 1:
        raise ValueError("同一时刻至多一项 in_progress")
    return result


class Plan:
    def __init__(self, items: Any = None):
        self.items: list[dict[str, str]] = _validate(items) if items else []

    @classmethod
    def from_data(cls, data: Any) -> "Plan":
        try:
            return cls(data)
        except (ValueError, TypeError, KeyError):
            return cls()

    def update(self, args: dict[str, Any]) -> str:
        if not isinstance(args, dict) or set(args) != {"items"}:
            raise ValueError("update_plan 只接受 items 参数")
        self.items = _validate(args["items"])
        return "计划已更新：\n" + self.render()

    @property
    def open(self) -> list[dict[str, str]]:
        return [item for item in self.items if item["status"] in ("pending", "in_progress")]

    def render(self) -> str:
        return "\n".join(
            f"{i}. {MARKS[item['status']]} {item['title']}"
            for i, item in enumerate(self.items, 1)
        )

    def to_data(self) -> list[dict[str, str]]:
        return [dict(item) for item in self.items]
