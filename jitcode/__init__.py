"""JitCode：本地编程智能体。"""
from .agent import Agent, RULES
from .codebase import CodebaseRetriever
from .context import ContextBuildRequest, ContextBuildResult, ContextBuilder, build_context
from .llm import ChatClient, EmbeddingClient, Model, ModelProfile
from .runtime import Runtime

__version__ = "0.2.0"

__all__ = [
    "Agent",
    "ChatClient",
    "CodebaseRetriever",
    "ContextBuildRequest",
    "ContextBuildResult",
    "ContextBuilder",
    "EmbeddingClient",
    "Model",
    "ModelProfile",
    "RULES",
    "Runtime",
    "__version__",
    "build_context",
]
