"""F 模块：鉴权与多租户上下文解析（零第三方依赖：local / API Key / HS256 JWT，N4）。"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time
from typing import Any, Protocol

from ..domain.context import DEFAULT_TENANT_ID, DEFAULT_USER_ID, RequestContext


class AuthError(PermissionError):
    """鉴权失败异常。"""


class AuthProvider(Protocol):
    def authenticate(self, headers: dict[str, str]) -> RequestContext: ...


def _b64url_decode(segment: str) -> bytes:
    pad = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + pad)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def encode_hs256_jwt(payload: dict[str, Any], secret: str) -> str:
    header = {"alg": "HS256", "typ": "JWT"}
    h = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h}.{p}".encode("ascii")
    sig = hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest()
    return f"{h}.{p}.{_b64url_encode(sig)}"


def decode_hs256_jwt(token: str, secret: str) -> dict[str, Any]:
    parts = token.split(".")
    if len(parts) != 3:
        raise AuthError("JWT 格式无效")
    h_seg, p_seg, sig_seg = parts
    try:
        header = json.loads(_b64url_decode(h_seg))
        if header.get("alg") != "HS256":
            raise AuthError("仅支持 HS256 JWT")
        signing_input = f"{h_seg}.{p_seg}".encode("ascii")
        expected = _b64url_encode(hmac.new(secret.encode("utf-8"), signing_input, hashlib.sha256).digest())
        if not hmac.compare_digest(expected, sig_seg):
            raise AuthError("JWT 签名无效")
        payload = json.loads(_b64url_decode(p_seg))
    except AuthError:
        raise
    except (ValueError, UnicodeError) as exc:
        raise AuthError(f"JWT 解析失败：{exc}") from None
    if not isinstance(payload, dict):
        raise AuthError("JWT 载荷必须是 JSON 对象")
    exp = payload.get("exp")
    if exp is not None and float(exp) < time.time():
        raise AuthError("JWT 已过期")
    return payload


class LocalAuthProvider:
    """本地单机模式：返回默认 local 租户上下文。"""

    def __init__(self, *, allow_training: bool = False):
        self.allow_training = bool(allow_training)

    def authenticate(self, headers: dict[str, str]) -> RequestContext:
        idem = _header(headers, "idempotency-key")
        return RequestContext(
            tenant_id=DEFAULT_TENANT_ID,
            user_id=DEFAULT_USER_ID,
            roles=("admin",),
            allow_training=self.allow_training,
            idempotency_key=idem,
        )


class ApiKeyAuthProvider:
    """云端 API Key 鉴权（常量时间比较，key_map: {api_key: {tenant_id, user_id, roles, allow_training}}）。"""

    def __init__(self, key_map: dict[str, dict[str, Any]]):
        self._keys = dict(key_map)

    def authenticate(self, headers: dict[str, str]) -> RequestContext:
        raw = _header(headers, "x-api-key")
        if not raw:
            auth = _header(headers, "authorization")
            if auth.lower().startswith("bearer "):
                raw = auth[7:].strip()
        if not raw:
            raise AuthError("缺少 API Key")
        matched: dict[str, Any] | None = None
        for key, info in self._keys.items():
            if hmac.compare_digest(key, raw):
                matched = info
                break
        if matched is None:
            raise AuthError("无效的 API Key")
        return RequestContext(
            tenant_id=str(matched.get("tenant_id") or DEFAULT_TENANT_ID),
            user_id=str(matched.get("user_id") or DEFAULT_USER_ID),
            roles=tuple(matched.get("roles") or ("user",)),
            allow_training=bool(matched.get("allow_training", False)),
            idempotency_key=_header(headers, "idempotency-key"),
        )


class JwtAuthProvider:
    """云端 HS256 JWT 鉴权。"""

    def __init__(self, secret: str):
        if not secret or len(secret) < 16:
            raise ValueError("JWT secret 长度至少 16 字符")
        self._secret = secret

    def authenticate(self, headers: dict[str, str]) -> RequestContext:
        auth = _header(headers, "authorization")
        if not auth.lower().startswith("bearer "):
            raise AuthError("缺少 Bearer JWT")
        token = auth[7:].strip()
        payload = decode_hs256_jwt(token, self._secret)
        tenant_id = str(payload.get("tenant_id") or payload.get("tid") or "").strip()
        user_id = str(payload.get("sub") or payload.get("user_id") or "").strip()
        if not tenant_id or not user_id:
            raise AuthError("JWT 缺少 tenant_id 或 sub")
        roles_raw = payload.get("roles")
        roles = tuple(str(r) for r in roles_raw) if isinstance(roles_raw, (list, tuple)) else ("user",)
        return RequestContext(
            tenant_id=tenant_id,
            user_id=user_id,
            roles=roles,
            allow_training=bool(payload.get("allow_training", False)),
            idempotency_key=_header(headers, "idempotency-key"),
        )


def _header(headers: dict[str, str], target: str) -> str:
    lower = target.lower()
    for k, v in headers.items():
        if k.lower() == lower:
            return str(v or "").strip()
    return ""
