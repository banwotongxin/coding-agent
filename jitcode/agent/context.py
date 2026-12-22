"""上下文组装（迁移自原 core.py，行为不变）。

模块划分中归属 B 板块：后续由 B 在此实现 token 计数与模型摘要压缩，A 只依赖 context() 签名。
"""
from __future__ import annotations

import json

BUDGET_CHARS = 60000


def pack(value) -> str:
    return json.dumps(value, ensure_ascii=False)


def context(system: str, prompt: str, rounds: list[list[dict]], history: list[dict]) -> list[dict]:
    # 工具调用及响应必须成组保留，避免截断后产生孤立的 tool 消息。
    messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': prompt}]
    budget = BUDGET_CHARS - len(pack(messages))
    keep = []
    for group in reversed(rounds):
        budget -= len(pack(group))
        if budget < 0:
            break
        keep.append(group)
    if len(keep) < len(rounds):
        summary = [(h['name'], h['ok'], h['output'][:100]) for h in history[-24:]]
        messages[1]['content'] += '\n部分旧结果已压缩，最近执行摘要：' + pack(summary)
    return messages + [msg for group in reversed(keep) for msg in group]
