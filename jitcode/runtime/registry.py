"""工具登记处：统一维护工具名、JSON 参数说明书与入参校验规则。"""
from __future__ import annotations

from typing import Any

READ_TOOLS = frozenset({
    "list_dir", "search", "read_file",
    "git_status", "git_diff", "git_log", "git_show", "sandbox_status",
})

_SPECS: dict[str, tuple[str, str, str]] = {
    "list_dir": ("列出目录的直接子项，默认项目根目录，隐藏敏感与缓存项", "", "path"),
    "search": ("在文件或目录中逐行搜索字面文本，最多 200 条", "query", "path"),
    "read_file": ("读取 UTF-8 原文，start/end 为从 1 起的闭区间行号", "path", "start end"),
    "edit_file": (
        "审批后精确替换唯一一处非空 old，可用 start_line/end_line 限定查找范围",
        "path old new",
        "start_line end_line",
    ),
    "write_file": (
        "审批后新建 UTF-8 文件，不覆盖已有文件；显式 overwrite=True 才允许覆盖",
        "path content",
        "overwrite",
    ),
    "delete_file": ("审批后删除文件或空目录", "path", ""),
    "rename_file": ("审批后重命名或移动文件", "path new_path", ""),
    "run_command": ("审批后在沙箱中执行 argv，timeout 单位秒，默认 120", "argv", "timeout"),
    "run_tests": ("审批后在沙箱中运行真实测试，timeout 单位秒，默认 120", "argv", "timeout"),
    "git_status": ("只读查看当前分支与已修改/未跟踪文件简表", "", ""),
    "git_diff": ("只读查看工作区或暂存区代码改动", "", "path staged"),
    "git_log": ("只读查看最近 n 条提交摘要", "", "n"),
    "git_show": ("只读查看指定提交的说明与代码补丁", "commit", ""),
    "sandbox_status": ("只读查看当前沙箱级别及可用性", "", ""),
}
_KEY_SPECS = {k: v for k, v in _SPECS.items()}


def _field(key: str) -> dict[str, Any]:
    if key == "argv":
        return dict(type="array", items=dict(type="string"), minItems=1)
    if key in ("start", "end", "start_line", "end_line", "timeout"):
        return dict(type="integer", minimum=1)
    if key == "n":
        return dict(type="integer", minimum=1, maximum=30)
    if key == "overwrite":
        return dict(type="boolean")
    if key == "staged":
        return dict(type="boolean")
    return dict(type="string")


def tool_spec(name: str) -> dict[str, Any]:
    description, required, optional = _SPECS[name]
    fields = {key: _field(key) for key in (required + " " + optional).split()}
    params = dict(
        type="object",
        properties=fields,
        required=required.split(),
        additionalProperties=False,
    )
    return dict(type="function", function=dict(name=name, description=description, parameters=params))


def available_tools(readonly: bool) -> list[dict[str, Any]]:
    return [tool_spec(name) for name in _SPECS if not readonly or name in READ_TOOLS]


def is_known(name: str) -> bool:
    return name in _SPECS


def is_read(name: str) -> bool:
    return name in READ_TOOLS


def validate_arguments(name: str, args: Any) -> dict[str, Any]:
    if not isinstance(args, dict):
        raise TypeError("工具参数必须是对象")
    schema = tool_spec(name)["function"]["parameters"]
    required = schema["required"]
    props = schema["properties"]
    if not set(required) <= args.keys() <= props.keys():
        raise ValueError("缺少参数或存在未知参数")
    for key, value in args.items():
        rule = props[key]
        kind = rule["type"]
        if kind == "array":
            if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
                raise ValueError(f"{key} 必须是非空字符串数组")
        elif kind == "integer":
            if type(value) is not int or value < rule.get("minimum", 1):
                raise ValueError(f"{key} 必须是正整数")
        elif kind == "boolean":
            if not isinstance(value, bool):
                raise TypeError(f"{key} 必须是布尔值")
        elif not isinstance(value, str):
            raise TypeError(f"{key} 必须是字符串")
    if name == "git_log" and "n" in args and args["n"] > 30:
        raise ValueError("n 必须在 1 到 30 之间")
    if name == "write_file":
        limit = 2 * 1024 * 1024
        if "\0" in args["content"] or len(args["content"].encode("utf-8")) > limit:
            raise ValueError("内容含 NUL 或超过 2 MiB")
    return dict(args)
