"""B 模块子包 1：大模型调用网关、流式工具重组、Token 计量与向量客户端。"""
from .chat_client import ChatClient, Model
from .config import EmbeddingProfile, ModelProfile, OutputParamStyle, validate_service_endpoint
from .embedding_client import CircuitBreaker, EmbeddingClient
from .stream import assemble_assistant_response, iter_response_chunks
from .tokenizer import (
    ConservativeBoundCounter,
    TiktokenCounter,
    TokenCounter,
    count_serialized_chars,
    create_token_counter,
    serialize_compact,
)
from .usage import UsageRecord, UsageSource, resolve_usage_record

__all__ = [
    "ChatClient",
    "CircuitBreaker",
    "ConservativeBoundCounter",
    "EmbeddingClient",
    "EmbeddingProfile",
    "Model",
    "ModelProfile",
    "OutputParamStyle",
    "TiktokenCounter",
    "TokenCounter",
    "UsageRecord",
    "UsageSource",
    "assemble_assistant_response",
    "count_serialized_chars",
    "create_token_counter",
    "iter_response_chunks",
    "resolve_usage_record",
    "serialize_compact",
    "validate_service_endpoint",
]
