"""F 模块：统一云端就绪后端层（鉴权 / 协议 / TaskService / HTTP+SSE / 自迭代管道）。"""
from .auth import (
    ApiKeyAuthProvider,
    AuthError,
    AuthProvider,
    JwtAuthProvider,
    LocalAuthProvider,
    decode_hs256_jwt,
    encode_hs256_jwt,
)
from .http_server import create_fastapi_app, create_http_server
from .iteration import GateDecision, GateThresholds, IterationPipeline, evaluate_regression_gate
from .protocol import (
    API_VERSION,
    CAPABILITIES,
    PROTOCOL_VERSION,
    ProtocolError,
    RPC_METHODS,
    negotiate_version,
)
from .service import TaskService

__all__ = [
    "API_VERSION",
    "ApiKeyAuthProvider",
    "AuthError",
    "AuthProvider",
    "CAPABILITIES",
    "GateDecision",
    "GateThresholds",
    "IterationPipeline",
    "JwtAuthProvider",
    "LocalAuthProvider",
    "PROTOCOL_VERSION",
    "ProtocolError",
    "RPC_METHODS",
    "TaskService",
    "create_fastapi_app",
    "create_http_server",
    "decode_hs256_jwt",
    "encode_hs256_jwt",
    "evaluate_regression_gate",
    "negotiate_version",
]
