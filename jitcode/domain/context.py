"""多租户请求上下文与隔离作用域工具（零外部依赖，可供所有层安全导入）。"""
from __future__ import annotations

import hashlib
import os
import uuid
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_TENANT_ID = "local"
DEFAULT_USER_ID = "local"


def compute_scoped_project_hash(root: str | Path, tenant_id: str = DEFAULT_TENANT_ID) -> str:
    """生成带租户隔离的项目哈希。

    当 tenant_id == "local" 时保持与历史 sha256(norm_path) 完全一致，确保老本地库零破坏；
    云端多租户下将 tenant_id 混入哈希，彻底杜绝同路径容器（如 /workspace/app）撞库串数据。
    """
    norm = os.path.normcase(str(Path(root).resolve()))
    tid = (tenant_id or DEFAULT_TENANT_ID).strip()
    if tid == DEFAULT_TENANT_ID:
        payload = os.fsencode(norm)
    else:
        payload = os.fsencode(f"{tid}\x00{norm}")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class RequestContext:
    """贯通接入层、控制面、存储层与执行面的统一身份与追踪上下文。"""

    tenant_id: str = DEFAULT_TENANT_ID
    user_id: str = DEFAULT_USER_ID
    project_id: str = ""
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    roles: tuple[str, ...] = ()
    allow_training: bool = False
    idempotency_key: str = ""

    def with_project(self, project_id: str) -> "RequestContext":
        return RequestContext(
            tenant_id=self.tenant_id,
            user_id=self.user_id,
            project_id=project_id,
            trace_id=self.trace_id,
            roles=self.roles,
            allow_training=self.allow_training,
            idempotency_key=self.idempotency_key,
        )

    def has_role(self, role: str) -> bool:
        return role in self.roles or "admin" in self.roles
