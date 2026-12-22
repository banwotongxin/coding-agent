"""分层异常体系。

明确区分模型鉴权、限流、传输、协议、上下文窗口超限、任务总额度超限、工具配对错误与工作区快照失效。
"""
from __future__ import annotations


class JitCodeError(RuntimeError):
    """JitCode 领域异常基类。"""


class BModuleError(JitCodeError):
    """B 模块（大模型与代码上下文）异常基类。"""


class LLMError(BModuleError):
    """大模型调用与响应处理异常基类。"""


class LLMAuthError(LLMError):
    """模型凭据缺失、格式非法、非本地未走 HTTPS 或 HTTP 401/403。"""


class LLMRateLimitError(LLMError):
    """HTTP 429 或服务商配额限流。"""

    def __init__(self, message: str, *, retry_after: float | None = None):
        super().__init__(message)
        self.retry_after = retry_after


class LLMTransportError(LLMError):
    """网络连接失败、超时、5xx、拒绝重定向或 SSE 流未正常收到 [DONE]。"""


class LLMContextLengthError(LLMError):
    """服务端明确报告请求超出模型最大上下文长度。"""


class LLMProtocolError(LLMError):
    """响应 JSON 结构损坏、工具调用缺少 ID/函数名或参数不是合法 JSON 对象。"""


class BudgetConstraintError(BModuleError):
    """请求必要内容超出预算约束。"""

    def __init__(
        self,
        message: str,
        *,
        measured: int = 0,
        window_limit: int | None = None,
        task_limit: int | None = None,
        window_exceeded: bool = False,
        task_budget_exceeded: bool = False,
        unit: str = "tokens",
    ):
        super().__init__(message)
        self.measured = measured
        self.window_limit = window_limit
        self.task_limit = task_limit
        self.window_exceeded = window_exceeded
        self.task_budget_exceeded = task_budget_exceeded
        self.unit = unit

    @property
    def reasons(self) -> tuple[str, ...]:
        found: list[str] = []
        if self.window_exceeded:
            found.append("window_exceeded")
        if self.task_budget_exceeded:
            found.append("task_budget_exceeded")
        return tuple(found)


class ContextOverflowError(BudgetConstraintError):
    """单次请求超出模型上下文窗口或本地兼容字符上限。"""

    def __init__(
        self,
        message: str,
        *,
        measured: int = 0,
        window_limit: int | None = None,
        task_limit: int | None = None,
        window_exceeded: bool = True,
        task_budget_exceeded: bool = False,
        unit: str = "tokens",
    ):
        super().__init__(
            message,
            measured=measured,
            window_limit=window_limit,
            task_limit=task_limit,
            window_exceeded=window_exceeded,
            task_budget_exceeded=task_budget_exceeded,
            unit=unit,
        )


class TaskBudgetExceededError(BudgetConstraintError):
    """请求超出整个任务的剩余累计 Token 额度。"""

    def __init__(
        self,
        message: str,
        *,
        measured: int = 0,
        window_limit: int | None = None,
        task_limit: int | None = None,
        window_exceeded: bool = False,
        task_budget_exceeded: bool = True,
        unit: str = "tokens",
    ):
        super().__init__(
            message,
            measured=measured,
            window_limit=window_limit,
            task_limit=task_limit,
            window_exceeded=window_exceeded,
            task_budget_exceeded=task_budget_exceeded,
            unit=unit,
        )


class DualBudgetExceededError(ContextOverflowError, TaskBudgetExceededError):
    """必要内容同时超出单次模型窗口与任务剩余总额度。"""

    def __init__(
        self,
        message: str,
        *,
        measured: int = 0,
        window_limit: int | None = None,
        task_limit: int | None = None,
        unit: str = "tokens",
    ):
        BudgetConstraintError.__init__(
            self,
            message,
            measured=measured,
            window_limit=window_limit,
            task_limit=task_limit,
            window_exceeded=True,
            task_budget_exceeded=True,
            unit=unit,
        )


class ContextPairingError(BModuleError, ValueError):
    """助手消息 tool_calls 与 role=tool 响应无法一一配对或存在重复 ID。"""


class StaleWorkspaceError(BModuleError):
    """上下文装配完成时，已选源码文件版本发生变更或访问权限已被撤销。"""


# 向后兼容别名
ContextOverflow = ContextOverflowError
TaskBudgetExceeded = TaskBudgetExceededError
ContextProtocolError = ContextPairingError
RebuildRequired = StaleWorkspaceError
