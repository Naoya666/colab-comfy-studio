"""OpenAI-compatible LLM/VLM outbound transport, SSRF fence, and per-owner provider config.

All outbound calls (model discovery, model test, prompt assistant generation,
and vision image reverse) MUST go through this module so DNS+IP pinning,
credential target binding, and secret redaction are enforced uniformly.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import os
import re
import socket
import threading
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from ..common import APIError
from ..config import settings
from ..db import utc_isoformat, utcnow
from ..security import decrypt_secret, encrypt_secret

MAX_OUTPUT_BYTES = 128 * 1024  # 128 KiB UTF-8 combined cap for raw_output + thinking
MAX_ERROR_CHARS = 400
MAX_EXTRA_HEADERS = 16
MAX_HEADER_VALUE_LEN = 1024
MAX_JSON_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_ERROR_BODY_BYTES = 64 * 1024
ALLOWED_IMAGE_MAX_EDGES = frozenset({0, 1024, 1536, 2048})

_FORBIDDEN_HEADER_NAMES = frozenset({"host", "content-length", "transfer-encoding", "connection", "content-type"})
_SENSITIVE_HEADER_MARKERS = ("authorization", "key", "token", "secret", "cookie")
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]+$")
_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9._~+/=-]{4,}", re.IGNORECASE)
_SK_KEY_RE = re.compile(r"\b(?:sk|rk|pk|gsk|xai|AIza)[A-Za-z0-9._-]{8,}\b")

# Priority 1: Cloud metadata & non-unicast ranges that can NEVER be bypassed.
_ALWAYS_BLOCKED_NETS = tuple(
    map(
        ipaddress.ip_network,
        (
            "169.254.0.0/16",  # IPv4 link-local & cloud IMDS (169.254.169.254)
            "fe80::/10",  # IPv6 link-local
            "fd00:ec2::254/128",  # AWS IMDSv2 IPv6
            "0.0.0.0/8",  # Unspecified / current network
            "::/128",  # IPv6 unspecified
            "224.0.0.0/4",  # IPv4 multicast
            "ff00::/8",  # IPv6 multicast
            "240.0.0.0/4",  # IPv4 reserved
            "255.255.255.255/32",  # Broadcast
        ),
    )
)
_ALWAYS_BLOCKED_HOSTS = frozenset(
    {
        "metadata.google.internal",
        "metadata.goog",
        "metadata",
        "instance-data",
        "instance-data.ec2.internal",
    }
)

# Priority 3 additional non-public networks (mirrors reverse_url_fetch.py)
_NON_PUBLIC_EXTRA_NETS = tuple(
    map(
        ipaddress.ip_network,
        (
            "100.64.0.0/10",
            "192.0.0.0/24",
            "192.0.2.0/24",
            "198.18.0.0/15",
            "198.51.100.0/24",
            "203.0.113.0/24",
            "fc00::/7",
            "::1/128",
            "100::/64",
            "2001:db8::/32",
            "64:ff9b::/96",
            "64:ff9b:1::/48",
            "2002::/16",
        ),
    )
)

DEFAULT_LLM_SETTINGS: dict[str, Any] = {
    "default_text_provider_id": None,
    "default_vision_provider_id": None,
    "default_creation_preset_id": "builtin:creation_smart_expand",
    "default_reverse_preset_id": "builtin:reverse_default",
    "image_max_edge": 1536,
    "image_jpeg_quality": 85,
    "max_attached_images": 4,
    "retention_max_generations": 500,
}

# Tests may override these hooks to inject a custom DNS resolver or httpx transport.
_TEST_RESOLVER: Callable[..., Any] | None = None
_TEST_TRANSPORT: httpx.AsyncBaseTransport | None = None


class LlmApiError(RuntimeError):
    """Structured error raised by OpenAI-compatible outbound operations."""

    def __init__(self, code: str, message: str, status_code: int = 502):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class LlmCancelledError(LlmApiError):
    def __init__(self) -> None:
        super().__init__("LLM_CANCELLED", "生成已取消", 499)


@dataclass(frozen=True)
class NormalizedEndpoint:
    base_url: str
    url_mode: str
    canonical_target: str
    chat_url: str
    models_url: str


def _env_bool(env_name: str, fallback: bool) -> bool:
    raw = os.getenv(env_name)
    if raw is None:
        return bool(fallback)
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_str(env_name: str, fallback: str) -> str:
    raw = os.getenv(env_name)
    if raw is None:
        return str(fallback or "").strip()
    return raw.strip()


def outbound_network_status() -> dict[str, Any]:
    http_proxy = _env_str("LLM_HTTP_PROXY", settings.llm_http_proxy)
    trust_env_proxy = _env_bool("LLM_TRUST_ENV_PROXY", settings.llm_trust_env_proxy)
    allow_private = _env_bool("LLM_ALLOW_PRIVATE_ENDPOINTS", settings.llm_allow_private_endpoints)
    raw_hosts = _env_str("LLM_ALLOWED_PRIVATE_HOSTS", settings.llm_allowed_private_hosts)
    allowed_hosts = [item.strip() for item in raw_hosts.split(",") if item.strip()]
    proxy_mode = bool(http_proxy or trust_env_proxy)
    proxy_source = "explicit" if http_proxy else ("env" if trust_env_proxy else None)
    return {
        "mode": "proxy" if proxy_mode else "direct",
        "proxy_configured": proxy_mode,
        "proxy_source": proxy_source,
        "allow_private_endpoints": allow_private,
        "allowed_private_hosts": allowed_hosts,
    }


def redact_llm_text(
    text: Any,
    *,
    secrets: list[str] | tuple[str, ...] | None = None,
    max_len: int = MAX_ERROR_CHARS,
) -> str:
    value = str(text or "").strip()
    if not value:
        return ""
    if secrets:
        for secret in secrets:
            s = str(secret or "").strip()
            if len(s) >= 4:
                value = value.replace(s, "[REDACTED]")
    value = _BEARER_RE.sub(r"\1[REDACTED]", value)
    value = _SK_KEY_RE.sub("[REDACTED]", value)
    if len(value) > max_len:
        value = value[: max_len - 1] + "…"
    return value


def mask_api_key(key: str | None) -> str:
    raw = str(key or "").strip()
    if not raw:
        return ""
    if len(raw) <= 8:
        return "****"
    prefix = raw[:3] if raw.startswith("sk-") else raw[:4]
    return f"{prefix}****{raw[-4:]}"


def _checked_url(raw: str) -> httpx.URL:
    if not isinstance(raw, str):
        raise LlmApiError("LLM_ENDPOINT_INVALID", "接口地址必须是字符串", 422)
    cleaned = raw.strip()
    if not cleaned or len(cleaned) > 2048 or _CONTROL_RE.search(cleaned):
        raise LlmApiError("LLM_ENDPOINT_INVALID", "接口地址格式无效或包含非法字符", 422)
    if "\\" in cleaned:
        raise LlmApiError("LLM_ENDPOINT_INVALID", "接口地址不能包含反斜杠", 422)
    try:
        url = httpx.URL(cleaned)
        authority = urlsplit(cleaned).netloc
    except (httpx.InvalidURL, ValueError) as exc:
        raise LlmApiError("LLM_ENDPOINT_INVALID", "接口地址格式无效", 422) from exc
    if (
        url.scheme not in {"http", "https"}
        or not url.host
        or url.userinfo
        or "%" in url.host
        or "@" in authority
    ):
        raise LlmApiError("LLM_ENDPOINT_INVALID", "仅支持不含鉴权信息的 http/https 地址", 422)
    return url


def _canonicalize_url_str(url: httpx.URL) -> str:
    scheme = url.scheme.lower()
    host = url.host.lower()
    port = url.port
    default_port = 443 if scheme == "https" else 80
    if ":" in host and not host.startswith("["):
        host_fmt = f"[{host}]"
    else:
        host_fmt = host
    netloc = host_fmt if (port is None or port == default_port) else f"{host_fmt}:{port}"
    path = (url.path or "").rstrip("/")
    return f"{scheme}://{netloc}{path}"


def normalize_endpoint(base_url: str, url_mode: str = "auto_v1") -> NormalizedEndpoint:
    if url_mode not in {"auto_v1", "exact_prefix"}:
        raise LlmApiError("LLM_ENDPOINT_INVALID", "url_mode 仅支持 auto_v1 或 exact_prefix", 422)
    raw = str(base_url or "").strip().rstrip("/")
    url = _checked_url(raw)
    if url.query or url.fragment:
        raise LlmApiError("LLM_ENDPOINT_INVALID", "Base URL 不能包含查询参数或锚点", 422)
    canonical_base = _canonicalize_url_str(url)
    path_lower = (url.path or "").rstrip("/").lower()
    if path_lower.endswith("/chat/completions"):
        prefix = canonical_base[: -len("/chat/completions")]
        return NormalizedEndpoint(
            base_url=canonical_base,
            url_mode=url_mode,
            canonical_target=prefix,
            chat_url=canonical_base,
            models_url=f"{prefix}/models",
        )
    if url_mode == "auto_v1":
        if path_lower.endswith("/v1"):
            prefix = canonical_base
        else:
            prefix = f"{canonical_base}/v1"
    else:
        prefix = canonical_base
    return NormalizedEndpoint(
        base_url=canonical_base,
        url_mode=url_mode,
        canonical_target=prefix,
        chat_url=f"{prefix}/chat/completions",
        models_url=f"{prefix}/models",
    )


def _normalize_ip(value: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    addr = ipaddress.ip_address(value)
    mapped = getattr(addr, "ipv4_mapped", None)
    return mapped or addr


def _is_always_blocked_ip(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if addr.is_link_local or addr.is_multicast or addr.is_reserved or addr.is_unspecified:
        return True
    return any(addr in net for net in _ALWAYS_BLOCKED_NETS)


def _parse_private_allowlist() -> tuple[set[str], list[ipaddress.IPv4Network | ipaddress.IPv6Network]]:
    raw = _env_str("LLM_ALLOWED_PRIVATE_HOSTS", settings.llm_allowed_private_hosts)
    hosts: set[str] = set()
    nets: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue
        try:
            if "/" in item:
                nets.append(ipaddress.ip_network(item, strict=False))
            else:
                addr = _normalize_ip(item)
                nets.append(ipaddress.ip_network(f"{addr}/{addr.max_prefixlen}", strict=False))
        except ValueError:
            hosts.add(item.lower())
    return hosts, nets


def _is_public_unicast(addr: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if (
        not addr.is_global
        or addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        return False
    return not any(addr in net for net in _NON_PUBLIC_EXTRA_NETS)


def _parse_ip_literal(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cleaned = host.strip().lower().strip("[]").rstrip(".")
    if not cleaned:
        return None
    try:
        return _normalize_ip(cleaned)
    except ValueError:
        pass
    # Catch non-standard IPv4 forms accepted by inet_aton / proxies (decimal, hex, octal, short dotted).
    if re.fullmatch(r"[0-9a-fA-FxX.]+", cleaned):
        try:
            packed = socket.inet_aton(cleaned)
            return ipaddress.IPv4Address(packed)
        except OSError:
            pass
    return None


def _url_uses_env_proxy(url: httpx.URL) -> bool:
    """Return True iff environment proxy variables (HTTP_PROXY/HTTPS_PROXY/ALL_PROXY/NO_PROXY) route this URL via a proxy."""
    try:
        from httpx._utils import URLPattern, get_environment_proxies

        env_proxies = get_environment_proxies()
    except Exception:
        env_proxies = {}
        for scheme in ("http", "https", "all"):
            val = os.environ.get(f"{scheme}_proxy") or os.environ.get(f"{scheme.upper()}_PROXY") or ""
            if val.strip():
                env_proxies[f"{scheme}://"] = val.strip()
        if not env_proxies:
            return False
        from urllib.request import proxy_bypass

        host = (url.raw_host.decode("ascii") if url.raw_host else "").strip("[]")
        if not host or proxy_bypass(host):
            return False
        return bool(env_proxies.get(f"{url.scheme}://") or env_proxies.get("all://"))

    if not env_proxies:
        return False
    mounts = sorted(
        ((URLPattern(pattern), proxy_url) for pattern, proxy_url in env_proxies.items()),
        key=lambda item: item[0],
    )
    for pattern, proxy_url in mounts:
        if pattern.matches(url):
            return bool(proxy_url)
    return False


def check_host_policy_pre_dns(host: str, *, enforce_private_policy: bool = False) -> None:
    lowered = host.strip().lower().strip("[]").rstrip(".")
    if not lowered or lowered in _ALWAYS_BLOCKED_HOSTS:
        raise LlmApiError("LLM_ENDPOINT_BLOCKED", "目标地址被安全策略禁止（云元数据/保留地址）", 400)
    addr = _parse_ip_literal(lowered)
    if addr is not None:
        if _is_always_blocked_ip(addr):
            raise LlmApiError("LLM_ENDPOINT_BLOCKED", "目标 IP 被安全策略禁止（云元数据/非单播地址）", 400)
        if enforce_private_policy:
            check_resolved_ip(lowered, str(addr))
        return
    if enforce_private_policy and (lowered == "localhost" or lowered.endswith(".localhost")):
        if not _env_bool("LLM_ALLOW_PRIVATE_ENDPOINTS", settings.llm_allow_private_endpoints):
            allowed_hosts, _ = _parse_private_allowlist()
            if lowered not in allowed_hosts:
                raise LlmApiError(
                    "LLM_ENDPOINT_BLOCKED",
                    "默认仅允许访问公网 LLM 接口；如需访问本机 Ollama/vLLM 或内网服务，请显式配置 LLM_ALLOW_PRIVATE_ENDPOINTS 或 LLM_ALLOWED_PRIVATE_HOSTS",
                    400,
                )


def check_resolved_ip(host: str, ip_str: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    addr = _normalize_ip(ip_str)
    # Priority 1: Always deny metadata / link-local / multicast / unspecified / reserved
    if _is_always_blocked_ip(addr):
        raise LlmApiError("LLM_ENDPOINT_BLOCKED", "目标 IP 被安全策略禁止（云元数据/非单播地址）", 400)
    # Priority 2: Explicit private whitelist
    if _env_bool("LLM_ALLOW_PRIVATE_ENDPOINTS", settings.llm_allow_private_endpoints):
        return addr
    allowed_hosts, allowed_nets = _parse_private_allowlist()
    if allowed_hosts or allowed_nets:
        host_low = host.strip().lower().strip("[]").rstrip(".")
        if host_low in allowed_hosts or any(addr in net for net in allowed_nets):
            return addr
    # Priority 3: Default public unicast only
    if not _is_public_unicast(addr):
        raise LlmApiError(
            "LLM_ENDPOINT_BLOCKED",
            "默认仅允许访问公网 LLM 接口；如需访问本机 Ollama/vLLM 或内网服务，请显式配置 LLM_ALLOW_PRIVATE_ENDPOINTS 或 LLM_ALLOWED_PRIVATE_HOSTS",
            400,
        )
    return addr


def _validate_extra_headers(raw_headers: Any) -> dict[str, str]:
    if raw_headers is None:
        return {}
    if not isinstance(raw_headers, dict):
        raise APIError("LLM_HEADERS_INVALID", "自定义请求头必须是键值对对象", 422)
    if len(raw_headers) > MAX_EXTRA_HEADERS:
        raise APIError("LLM_HEADERS_INVALID", f"自定义请求头最多 {MAX_EXTRA_HEADERS} 项", 422)
    cleaned: dict[str, str] = {}
    seen_lower: set[str] = set()
    for k, v in raw_headers.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise APIError("LLM_HEADERS_INVALID", "自定义请求头的键和值必须为字符串", 422)
        name = k.strip()
        val = v.strip()
        if not name or len(name) > 64 or not _HEADER_NAME_RE.fullmatch(name):
            raise APIError("LLM_HEADERS_INVALID", f"非法的请求头名称：{name}", 422)
        low = name.lower()
        if low in _FORBIDDEN_HEADER_NAMES:
            raise APIError("LLM_HEADERS_INVALID", f"禁止覆盖保留请求头：{name}", 422)
        if low in seen_lower:
            raise APIError("LLM_HEADERS_INVALID", f"存在重复的自定义请求头：{name}", 422)
        if _CONTROL_RE.search(val) or len(val) > MAX_HEADER_VALUE_LEN:
            raise APIError("LLM_HEADERS_INVALID", f"请求头 {name} 的值无效或过长", 422)
        seen_lower.add(low)
        cleaned[name] = val
    return cleaned


def _decrypt_extra_headers(encrypted: str | None) -> dict[str, str]:
    if not encrypted:
        return {}
    try:
        parsed = json.loads(decrypt_secret(encrypted))
        if isinstance(parsed, dict):
            return {str(k): str(v) for k, v in parsed.items() if isinstance(k, str) and isinstance(v, str)}
    except Exception:
        return {}
    return {}


def _set_header_ci(headers: dict[str, str], name: str, value: str) -> None:
    low = name.lower()
    for existing in [k for k in headers if k.lower() == low]:
        del headers[existing]
    headers[name] = value


def _build_request_headers(
    url: httpx.URL,
    *,
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    is_direct_pinned: bool = False,
) -> tuple[dict[str, str], list[str]]:
    headers: dict[str, str] = {
        "Accept": "application/json",
        "User-Agent": "ColabGPUStudio/llm-compat",
    }
    secret_values: list[str] = []
    if extra_headers:
        for name, val in extra_headers.items():
            low = name.lower()
            if low in _FORBIDDEN_HEADER_NAMES:
                continue
            _set_header_ci(headers, name, val)
            if any(marker in low for marker in _SENSITIVE_HEADER_MARKERS):
                secret_values.append(val)
    if api_key:
        _set_header_ci(headers, "Authorization", f"Bearer {api_key}")
        secret_values.append(api_key)
    if is_direct_pinned:
        _set_header_ci(headers, "Host", url.netloc.decode("ascii"))
    return headers, secret_values


async def _prepare_connection(
    target_url: str,
    *,
    resolver: Callable[..., Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> tuple[httpx.URL, dict[str, Any], bool, dict[str, Any]]:
    """Validate URL, enforce SSRF policy, resolve+pin IP in direct mode, or configure explicit proxy."""
    url = _checked_url(target_url)
    host = url.raw_host.decode("ascii")

    http_proxy = _env_str("LLM_HTTP_PROXY", settings.llm_http_proxy)
    trust_env_proxy = _env_bool("LLM_TRUST_ENV_PROXY", settings.llm_trust_env_proxy)
    effective_transport = transport if transport is not None else _TEST_TRANSPORT
    uses_env_proxy = bool(not http_proxy and trust_env_proxy and _url_uses_env_proxy(url))
    uses_proxy = bool(http_proxy or uses_env_proxy)

    check_host_policy_pre_dns(host, enforce_private_policy=uses_proxy)

    if uses_proxy:
        client_kwargs: dict[str, Any] = {
            "trust_env": uses_env_proxy,
            "follow_redirects": False,
            "limits": httpx.Limits(max_keepalive_connections=0),
        }
        if http_proxy:
            client_kwargs["proxy"] = http_proxy
        if effective_transport is not None:
            client_kwargs["transport"] = effective_transport
        return url, {}, False, client_kwargs

    # Direct mode: resolve DNS and pin verified IP + SNI
    loop = asyncio.get_running_loop()
    resolve = resolver or _TEST_RESOLVER or loop.getaddrinfo
    port = url.port or (443 if url.scheme == "https" else 80)
    try:
        records = await resolve(host, port, type=socket.SOCK_STREAM)
    except OSError as exc:
        raise LlmApiError("LLM_DNS_FAILED", f"无法解析接口域名 {host}", 502) from exc
    if not records:
        raise LlmApiError("LLM_DNS_FAILED", f"接口域名 {host} 未返回可用地址", 502)

    verified_ips = [check_resolved_ip(host, record[4][0]) for record in records]
    first_ip = verified_ips[0]
    ip_host = f"[{first_ip}]" if first_ip.version == 6 else str(first_ip)
    pinned_url = url.copy_with(host=ip_host)
    extensions: dict[str, Any] = {"sni_hostname": host} if url.scheme == "https" else {}
    client_kwargs = {
        "trust_env": False,
        "follow_redirects": False,
        "limits": httpx.Limits(max_keepalive_connections=0),
    }
    if effective_transport is not None:
        client_kwargs["transport"] = effective_transport
    return pinned_url, extensions, True, client_kwargs


async def _read_capped_bytes(resp: httpx.Response, max_bytes: int, *, raise_on_overflow: bool = False) -> bytes:
    buf = bytearray()
    async for chunk in resp.aiter_bytes():
        if not chunk:
            continue
        remaining = max_bytes - len(buf)
        if len(chunk) > remaining:
            if raise_on_overflow:
                raise LlmApiError("LLM_INVALID_RESPONSE", "上游响应体积超过安全限制", 502)
            buf.extend(chunk[:remaining])
            break
        buf.extend(chunk)
    return bytes(buf)


def _extract_error_detail(resp: httpx.Response, secrets: list[str], raw_body: bytes | None = None) -> str:
    raw = ""
    try:
        if raw_body is not None:
            body = json.loads(raw_body.decode("utf-8", errors="replace"))
        else:
            body = resp.json()
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                raw = str(err.get("message") or err.get("code") or err)
            elif isinstance(err, str):
                raw = err
            elif body.get("message"):
                raw = str(body.get("message"))
            else:
                raw = json.dumps(body, ensure_ascii=False)
        else:
            raw = str(body)
    except Exception:
        raw = raw_body.decode("utf-8", errors="replace") if raw_body is not None else (resp.text or "")
    return redact_llm_text(raw, secrets=secrets)


def _http_error(resp: httpx.Response, secrets: list[str], fallback: str, raw_body: bytes | None = None) -> LlmApiError:
    detail = _extract_error_detail(resp, secrets, raw_body=raw_body)
    status = resp.status_code
    if status in {301, 302, 303, 307, 308}:
        return LlmApiError("LLM_REDIRECT_BLOCKED", "为防 SSRF 禁止自动跟随重定向，请填写最终接口地址", 400)
    if status in {401, 403}:
        return LlmApiError("LLM_AUTH_FAILED", f"上游鉴权失败（HTTP {status}）：{detail or '请检查 API Key 与权限'}", 502)
    if status == 404:
        return LlmApiError("LLM_ENDPOINT_NOT_FOUND", f"接口路径不存在（HTTP 404）：{detail or fallback}", 404)
    if status == 429:
        return LlmApiError("LLM_RATE_LIMITED", f"上游触发限流或配额不足（HTTP 429）：{detail or '请稍后重试'}", 429)
    return LlmApiError(
        "LLM_UPSTREAM_ERROR",
        f"{fallback}（HTTP {status}）：{detail}" if detail else f"{fallback}（HTTP {status}）",
        502 if (status < 400 or status >= 500) else status,
    )


async def fetch_models_async(
    endpoint: NormalizedEndpoint,
    *,
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_seconds: float = 30.0,
    resolver: Callable[..., Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    pinned_url, extensions, is_direct, client_kwargs = await _prepare_connection(
        endpoint.models_url, resolver=resolver, transport=transport
    )
    orig_url = httpx.URL(endpoint.models_url)
    headers, secrets = _build_request_headers(
        orig_url, api_key=api_key, extra_headers=extra_headers, is_direct_pinned=is_direct
    )
    started = time.monotonic()
    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            async with client.stream(
                "GET",
                pinned_url,
                headers=headers,
                extensions=extensions,
                timeout=httpx.Timeout(timeout_seconds, connect=min(15.0, timeout_seconds)),
            ) as resp:
                if resp.status_code != 200:
                    err_body = await _read_capped_bytes(resp, MAX_ERROR_BODY_BYTES)
                    raise _http_error(resp, secrets, "拉取模型列表失败", raw_body=err_body)
                raw_body = await _read_capped_bytes(resp, MAX_JSON_RESPONSE_BYTES, raise_on_overflow=True)
    except LlmApiError:
        raise
    except httpx.TimeoutException as exc:
        raise LlmApiError("LLM_TIMEOUT", "拉取模型列表超时，请检查网络或代理设置", 504) from exc
    except httpx.HTTPError as exc:
        raise LlmApiError(
            "LLM_UNREACHABLE",
            redact_llm_text(f"无法连接到模型列表接口：{exc}", secrets=secrets),
            502,
        ) from exc

    latency_ms = int((time.monotonic() - started) * 1000)
    try:
        payload = json.loads(raw_body.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise LlmApiError("LLM_INVALID_RESPONSE", "模型列表返回不是合法 JSON", 502) from exc

    raw_items = payload.get("data") if isinstance(payload, dict) else (payload if isinstance(payload, list) else None)
    if not isinstance(raw_items, list):
        raise LlmApiError("LLM_INVALID_RESPONSE", "模型列表响应缺少 data 数组", 502)

    seen: set[str] = set()
    models: list[str] = []
    for item in raw_items:
        mid = item.get("id") if isinstance(item, dict) else (item if isinstance(item, str) else None)
        if isinstance(mid, str):
            clean_id = mid.strip()
            if clean_id and clean_id not in seen:
                seen.add(clean_id)
                models.append(clean_id)
    return {
        "models": models,
        "count": len(models),
        "latency_ms": latency_ms,
        "models_url": endpoint.models_url,
    }


async def test_model_async(
    endpoint: NormalizedEndpoint,
    *,
    model: str,
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    timeout_seconds: float = 45.0,
    resolver: Callable[..., Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    clean_model = str(model or "").strip()
    if not clean_model:
        raise LlmApiError("LLM_MODEL_REQUIRED", "请先填写要测试的模型名称", 422)
    pinned_url, extensions, is_direct, client_kwargs = await _prepare_connection(
        endpoint.chat_url, resolver=resolver, transport=transport
    )
    orig_url = httpx.URL(endpoint.chat_url)
    headers, secrets = _build_request_headers(
        orig_url, api_key=api_key, extra_headers=extra_headers, is_direct_pinned=is_direct
    )
    headers["Content-Type"] = "application/json"
    body = {
        "model": clean_model,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
        "stream": False,
    }
    started = time.monotonic()
    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            async with client.stream(
                "POST",
                pinned_url,
                headers=headers,
                json=body,
                extensions=extensions,
                timeout=httpx.Timeout(timeout_seconds, connect=min(15.0, timeout_seconds)),
            ) as resp:
                if resp.status_code != 200:
                    err_body = await _read_capped_bytes(resp, MAX_ERROR_BODY_BYTES)
                    raise _http_error(resp, secrets, "模型连通性测试失败", raw_body=err_body)
                raw_body = await _read_capped_bytes(resp, MAX_JSON_RESPONSE_BYTES, raise_on_overflow=True)
    except LlmApiError:
        raise
    except httpx.TimeoutException as exc:
        raise LlmApiError("LLM_TIMEOUT", "模型连通性测试超时", 504) from exc
    except httpx.HTTPError as exc:
        raise LlmApiError(
            "LLM_UNREACHABLE",
            redact_llm_text(f"无法连接到对话补全接口：{exc}", secrets=secrets),
            502,
        ) from exc

    latency_ms = int((time.monotonic() - started) * 1000)
    try:
        payload = json.loads(raw_body.decode("utf-8", errors="replace"))
    except ValueError as exc:
        raise LlmApiError("LLM_INVALID_RESPONSE", "测试响应不是合法 JSON", 502) from exc

    if not isinstance(payload, dict) or not (isinstance(payload.get("choices"), list) or payload.get("id")):
        raise LlmApiError("LLM_INVALID_RESPONSE", "上游响应不符合 OpenAI Chat Completions 协议", 502)

    reply_preview = ""
    choices = payload.get("choices")
    if isinstance(choices, list) and choices:
        first = choices[0]
        if isinstance(first, dict):
            msg = first.get("message")
            if isinstance(msg, dict) and isinstance(msg.get("content"), str):
                reply_preview = msg["content"][:80]
    return {
        "ok": True,
        "model": str(payload.get("model") or clean_model),
        "latency_ms": latency_ms,
        "reply_preview": reply_preview,
        "chat_url": endpoint.chat_url,
        "checked_at": utc_isoformat(utcnow()),
    }


def _truncate_utf8_to_fit(text: str, remaining_bytes: int) -> tuple[str, bool]:
    if remaining_bytes <= 0:
        return "", True
    encoded = text.encode("utf-8")
    if len(encoded) <= remaining_bytes:
        return text, False
    sliced = encoded[:remaining_bytes].decode("utf-8", errors="ignore")
    return sliced, True


def _extract_usage(obj: Any) -> dict[str, int] | None:
    if not isinstance(obj, dict):
        return None
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        val = obj.get(key)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            out[key] = val
    if not out:
        return None
    if "total_tokens" not in out and "prompt_tokens" in out and "completion_tokens" in out:
        out["total_tokens"] = out["prompt_tokens"] + out["completion_tokens"]
    return out


async def stream_chat_completion_async(
    endpoint: NormalizedEndpoint,
    *,
    model: str,
    messages: list[dict[str, Any]],
    api_key: str | None = None,
    extra_headers: dict[str, str] | None = None,
    sampling: dict[str, Any] | None = None,
    supports_stream_usage: bool = True,
    timeout_seconds: float = 120.0,
    on_thinking_delta: Callable[[str], None] | None = None,
    on_content_delta: Callable[[str], None] | None = None,
    cancel_event: threading.Event | None = None,
    resolver: Callable[..., Any] | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    """Stream an OpenAI-compatible chat completion with 128 KiB cap and stream_options fallback."""
    pinned_url, extensions, is_direct, client_kwargs = await _prepare_connection(
        endpoint.chat_url, resolver=resolver, transport=transport
    )
    orig_url = httpx.URL(endpoint.chat_url)
    headers, secrets = _build_request_headers(
        orig_url, api_key=api_key, extra_headers=extra_headers, is_direct_pinned=is_direct
    )
    headers["Content-Type"] = "application/json"
    headers["Accept"] = "text/event-stream, application/json"

    base_payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
    }
    if sampling:
        for key in ("temperature", "top_p", "max_tokens", "frequency_penalty", "presence_penalty"):
            val = sampling.get(key)
            if val is not None:
                base_payload[key] = val

    warnings: list[str] = []
    use_stream_options = bool(supports_stream_usage)

    for attempt in range(2):
        if cancel_event is not None and cancel_event.is_set():
            raise LlmCancelledError()

        req_payload = dict(base_payload)
        if use_stream_options:
            req_payload["stream_options"] = {"include_usage": True}

        raw_parts: list[str] = []
        thinking_parts: list[str] = []
        total_bytes = 0
        truncated = False
        usage: dict[str, int] | None = None

        try:
            async with httpx.AsyncClient(**client_kwargs) as client:
                async with client.stream(
                    "POST",
                    pinned_url,
                    headers=headers,
                    json=req_payload,
                    extensions=extensions,
                    timeout=httpx.Timeout(timeout_seconds, connect=min(15.0, timeout_seconds)),
                ) as resp:
                    if resp.status_code != 200:
                        err_body = await _read_capped_bytes(resp, MAX_ERROR_BODY_BYTES)
                        detail = _extract_error_detail(resp, secrets, raw_body=err_body)
                        if (
                            attempt == 0
                            and use_stream_options
                            and resp.status_code in {400, 422}
                            and "stream_options" in detail.lower()
                        ):
                            use_stream_options = False
                            warnings.append(
                                "上游接口不支持 stream_options，已自动降级重试；建议在渠道设置中关闭「流式返回 Token 用量」。"
                            )
                            continue
                        raise _http_error(resp, secrets, "上游大模型调用失败", raw_body=err_body)

                    ctype = (resp.headers.get("content-type") or "").lower()
                    if "application/json" in ctype and "text/event-stream" not in ctype:
                        raw_body = await _read_capped_bytes(resp, MAX_JSON_RESPONSE_BYTES, raise_on_overflow=True)
                        try:
                            data = json.loads(raw_body.decode("utf-8", errors="replace"))
                        except ValueError as exc:
                            raise LlmApiError("LLM_INVALID_RESPONSE", "上游返回了无法解析的 JSON 响应", 502) from exc
                        usage = _extract_usage(data.get("usage")) if isinstance(data, dict) else None
                        choices = data.get("choices") if isinstance(data, dict) else None
                        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                            msg = choices[0].get("message") or {}
                            if isinstance(msg, dict):
                                reason = msg.get("reasoning_content") or msg.get("reasoning") or ""
                                if isinstance(reason, str) and reason:
                                    fitted, hit = _truncate_utf8_to_fit(reason, MAX_OUTPUT_BYTES - total_bytes)
                                    if fitted:
                                        total_bytes += len(fitted.encode("utf-8"))
                                        thinking_parts.append(fitted)
                                        if on_thinking_delta:
                                            on_thinking_delta(fitted)
                                    if hit:
                                        truncated = True
                                content = msg.get("content") or ""
                                if isinstance(content, str) and content and not truncated:
                                    fitted, hit = _truncate_utf8_to_fit(content, MAX_OUTPUT_BYTES - total_bytes)
                                    if fitted:
                                        total_bytes += len(fitted.encode("utf-8"))
                                        raw_parts.append(fitted)
                                        if on_content_delta:
                                            on_content_delta(fitted)
                                    if hit:
                                        truncated = True
                        return {
                            "raw_output": "".join(raw_parts),
                            "thinking": "".join(thinking_parts),
                            "usage": usage,
                            "truncated": truncated,
                            "warnings": warnings,
                        }

                    async for line in resp.aiter_lines():
                        if cancel_event is not None and cancel_event.is_set():
                            raise LlmCancelledError()
                        stripped = line.strip()
                        if not stripped or stripped.startswith(":"):
                            continue
                        if not stripped.startswith("data:"):
                            continue
                        data_str = stripped[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            if data_str == "[DONE]":
                                break
                            continue
                        try:
                            event_obj = json.loads(data_str)
                        except ValueError:
                            continue
                        if not isinstance(event_obj, dict):
                            continue
                        if event_obj.get("usage"):
                            parsed_usage = _extract_usage(event_obj.get("usage"))
                            if parsed_usage:
                                usage = parsed_usage
                        choices = event_obj.get("choices")
                        if not isinstance(choices, list) or not choices:
                            continue
                        first = choices[0]
                        if not isinstance(first, dict):
                            continue
                        delta = first.get("delta")
                        if not isinstance(delta, dict):
                            continue

                        reason_delta = delta.get("reasoning_content")
                        if not isinstance(reason_delta, str) or not reason_delta:
                            reason_delta = delta.get("reasoning")
                        if isinstance(reason_delta, str) and reason_delta:
                            fitted, hit = _truncate_utf8_to_fit(reason_delta, MAX_OUTPUT_BYTES - total_bytes)
                            if fitted:
                                total_bytes += len(fitted.encode("utf-8"))
                                thinking_parts.append(fitted)
                                if on_thinking_delta:
                                    on_thinking_delta(fitted)
                            if hit:
                                truncated = True
                                break

                        content_delta = delta.get("content")
                        if isinstance(content_delta, str) and content_delta:
                            fitted, hit = _truncate_utf8_to_fit(content_delta, MAX_OUTPUT_BYTES - total_bytes)
                            if fitted:
                                total_bytes += len(fitted.encode("utf-8"))
                                raw_parts.append(fitted)
                                if on_content_delta:
                                    on_content_delta(fitted)
                            if hit:
                                truncated = True
                                break

                    return {
                        "raw_output": "".join(raw_parts),
                        "thinking": "".join(thinking_parts),
                        "usage": usage,
                        "truncated": truncated,
                        "warnings": warnings,
                    }
        except LlmCancelledError:
            raise
        except LlmApiError:
            raise
        except httpx.TimeoutException as exc:
            raise LlmApiError("LLM_TIMEOUT", "等待上游大模型响应超时", 504) from exc
        except httpx.HTTPError as exc:
            raise LlmApiError(
                "LLM_UNREACHABLE",
                redact_llm_text(f"上游大模型连接中断：{exc}", secrets=secrets),
                502,
            ) from exc

    raise LlmApiError("LLM_UPSTREAM_ERROR", "上游大模型调用失败", 502)


def stream_chat_completion_sync(
    endpoint: NormalizedEndpoint,
    **kwargs: Any,
) -> dict[str, Any]:
    """Synchronous wrapper for worker threads (supports cooperative cancel_event)."""
    cancel_event: threading.Event | None = kwargs.get("cancel_event")

    async def _run() -> dict[str, Any]:
        task = asyncio.create_task(stream_chat_completion_async(endpoint, **kwargs))
        if cancel_event is None:
            return await task

        async def _watch_cancel() -> None:
            while not cancel_event.is_set():
                await asyncio.sleep(0.1)

        watcher = asyncio.create_task(_watch_cancel())
        try:
            done, _ = await asyncio.wait({task, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                task.cancel()
                with suppress(asyncio.CancelledError):
                    await task
                raise LlmCancelledError()
            return task.result()
        finally:
            watcher.cancel()
            with suppress(asyncio.CancelledError):
                await watcher

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# Per-owner provider & default settings persistence
# ---------------------------------------------------------------------------


def settings_record_id(owner_id: str) -> str:
    return f"llm_assistant_settings:{owner_id}"


def public_provider(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "name": str(row.get("name") or ""),
        "state": str(row.get("state") or "enabled"),
        "version": int(row.get("version") or 0),
        "base_url": str(row.get("base_url") or ""),
        "url_mode": str(row.get("url_mode") or "auto_v1"),
        "canonical_target": str(row.get("canonical_target") or ""),
        "api_key_configured": bool(row.get("api_key_encrypted")),
        "api_key_hint": str(row.get("api_key_hint") or ""),
        "model": str(row.get("model") or ""),
        "supports_vision": bool(row.get("supports_vision", False)),
        "supports_prefill": bool(row.get("supports_prefill", True)),
        "supports_stream_usage": bool(row.get("supports_stream_usage", True)),
        "timeout_seconds": int(row.get("timeout_seconds") or 120),
        "extra_headers_keys": list(row.get("extra_headers_keys") or []),
        "last_test_status": str(row.get("last_test_status") or ""),
        "last_test_at": row.get("last_test_at"),
        "last_test_error": str(row.get("last_test_error") or ""),
        "created_at": row.get("created_at"),
        "updated_at": row.get("updated_at"),
    }


def resolve_provider_runtime(row: dict[str, Any]) -> tuple[NormalizedEndpoint, str, dict[str, str]]:
    """Decrypt and verify target-bound credentials for an enabled provider."""
    endpoint = normalize_endpoint(str(row.get("base_url") or ""), str(row.get("url_mode") or "auto_v1"))
    stored_canonical = str(row.get("canonical_target") or "")
    cred_target = str(row.get("credential_target") or "")
    has_creds = bool(row.get("api_key_encrypted") or row.get("extra_headers_encrypted"))
    if has_creds and (cred_target != endpoint.canonical_target or (stored_canonical and stored_canonical != endpoint.canonical_target)):
        raise APIError(
            "LLM_CREDENTIAL_TARGET_MISMATCH",
            "渠道凭据绑定目标与当前地址不一致，请重新编辑并保存该渠道凭据",
            409,
        )
    api_key = ""
    if row.get("api_key_encrypted"):
        try:
            api_key = decrypt_secret(str(row["api_key_encrypted"]))
        except ValueError as exc:
            raise APIError("LLM_CREDENTIAL_DECRYPT_FAILED", "无法解密渠道 API Key，请重新保存", 500) from exc
    extra_headers = _decrypt_extra_headers(row.get("extra_headers_encrypted"))
    return endpoint, api_key, extra_headers


def _preset_exists_for_scope(store, owner_id: str, preset_id: str, scope: str) -> bool:
    from ..llm_presets import get_preset

    try:
        preset = get_preset(store, owner_id, preset_id)
    except APIError:
        return False
    return str(preset.get("scope") or "") == scope


def get_llm_defaults(store, owner_id: str) -> dict[str, Any]:
    saved = store.get("settings", settings_record_id(owner_id), owner_id) or {}
    merged = dict(DEFAULT_LLM_SETTINGS)
    for key in DEFAULT_LLM_SETTINGS:
        if key in saved and saved[key] is not None:
            merged[key] = saved[key]
    for key, scope in (
        ("default_creation_preset_id", "creation"),
        ("default_reverse_preset_id", "reverse"),
    ):
        pid = str(merged.get(key) or "").strip()
        if not pid or not _preset_exists_for_scope(store, owner_id, pid, scope):
            merged[key] = DEFAULT_LLM_SETTINGS[key]
    return merged


def get_llm_config(store, owner_id: str) -> dict[str, Any]:
    providers = [public_provider(row) for row in store.list("llm_providers", owner_id)]
    defaults = get_llm_defaults(store, owner_id)
    valid_ids = {p["id"] for p in providers if p["state"] == "enabled"}
    if defaults["default_text_provider_id"] and defaults["default_text_provider_id"] not in valid_ids:
        defaults["default_text_provider_id"] = None
    vision_ids = {p["id"] for p in providers if p["state"] == "enabled" and p["supports_vision"]}
    if defaults["default_vision_provider_id"] and defaults["default_vision_provider_id"] not in vision_ids:
        defaults["default_vision_provider_id"] = None
    return {
        "defaults": defaults,
        "providers": providers,
        "outbound": outbound_network_status(),
    }


def list_enabled_vision_providers(store, owner_id: str) -> list[dict[str, Any]]:
    return [
        public_provider(row)
        for row in store.list("llm_providers", owner_id)
        if str(row.get("state") or "enabled") == "enabled" and bool(row.get("supports_vision"))
    ]


def update_llm_defaults(store, owner_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(patch, dict):
        raise APIError("LLM_DEFAULTS_INVALID", "默认配置格式无效", 422)
    allowed = set(DEFAULT_LLM_SETTINGS.keys())
    unknown = set(patch.keys()) - allowed
    if unknown:
        raise APIError("LLM_DEFAULTS_INVALID", f"不支持的配置项: {sorted(unknown)}", 422)

    current = get_llm_defaults(store, owner_id)
    next_cfg = dict(current)

    if "default_text_provider_id" in patch:
        pid = patch["default_text_provider_id"]
        if pid is None or pid == "":
            next_cfg["default_text_provider_id"] = None
        else:
            prov = store.get("llm_providers", str(pid), owner_id)
            if not prov or prov.get("state") != "enabled":
                raise APIError("LLM_PROVIDER_UNAVAILABLE", "默认文本渠道不存在或已停用", 422)
            next_cfg["default_text_provider_id"] = prov["id"]

    if "default_vision_provider_id" in patch:
        pid = patch["default_vision_provider_id"]
        if pid is None or pid == "":
            next_cfg["default_vision_provider_id"] = None
        else:
            prov = store.get("llm_providers", str(pid), owner_id)
            if not prov or prov.get("state") != "enabled" or not prov.get("supports_vision"):
                raise APIError("LLM_PROVIDER_UNAVAILABLE", "默认视觉渠道不存在、已停用或未启用视觉能力", 422)
            next_cfg["default_vision_provider_id"] = prov["id"]

    for key, scope in (
        ("default_creation_preset_id", "creation"),
        ("default_reverse_preset_id", "reverse"),
    ):
        if key in patch:
            val = str(patch[key] or "").strip()
            if not val or len(val) > 128:
                raise APIError("LLM_DEFAULTS_INVALID", f"{key} 无效", 422)
            if not _preset_exists_for_scope(store, owner_id, val, scope):
                raise APIError("LLM_DEFAULTS_INVALID", f"指定的默认预设不存在或适用场景不匹配：{val}", 422)
            next_cfg[key] = val

    if "image_max_edge" in patch:
        edge = patch["image_max_edge"]
        if isinstance(edge, bool) or not isinstance(edge, int) or edge not in ALLOWED_IMAGE_MAX_EDGES:
            raise APIError("LLM_DEFAULTS_INVALID", "图片长边上限仅支持 1024、1536、2048 或 0（原图）", 422)
        next_cfg["image_max_edge"] = edge

    if "image_jpeg_quality" in patch:
        q = patch["image_jpeg_quality"]
        if isinstance(q, bool) or not isinstance(q, int) or not (60 <= q <= 95):
            raise APIError("LLM_DEFAULTS_INVALID", "JPEG 质量须在 60~95 之间", 422)
        next_cfg["image_jpeg_quality"] = q

    if "max_attached_images" in patch:
        cnt = patch["max_attached_images"]
        if isinstance(cnt, bool) or not isinstance(cnt, int) or not (1 <= cnt <= 6):
            raise APIError("LLM_DEFAULTS_INVALID", "单次最多附图张数须在 1~6 之间", 422)
        next_cfg["max_attached_images"] = cnt

    if "retention_max_generations" in patch:
        ret = patch["retention_max_generations"]
        if isinstance(ret, bool) or not isinstance(ret, int) or not (20 <= ret <= 5000):
            raise APIError("LLM_DEFAULTS_INVALID", "历史保留上限须在 20~5000 之间", 422)
        next_cfg["retention_max_generations"] = ret

    rec_id = settings_record_id(owner_id)
    payload = {"kind": "llm_assistant_settings", **next_cfg}
    if store.get("settings", rec_id, owner_id):
        store.update("settings", rec_id, payload, owner_id)
    else:
        store.create("settings", owner_id, payload, record_id=rec_id)
    return next_cfg


def create_provider(store, owner_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise APIError("LLM_PROVIDER_INVALID", "渠道参数格式无效", 422)
    name = _CONTROL_RE.sub("", str(payload.get("name") or "")).strip()
    if not name or len(name) > 80:
        raise APIError("LLM_PROVIDER_INVALID", "渠道名称不能为空且不能超过 80 字符", 422)
    url_mode = str(payload.get("url_mode") or "auto_v1")
    try:
        endpoint = normalize_endpoint(str(payload.get("base_url") or ""), url_mode)
    except LlmApiError as exc:
        raise APIError(exc.code, exc.message, exc.status_code) from exc

    model = _CONTROL_RE.sub("", str(payload.get("model") or "")).strip()
    if len(model) > 160:
        raise APIError("LLM_PROVIDER_INVALID", "模型名称过长", 422)

    state = str(payload.get("state") or "enabled")
    if state not in {"enabled", "disabled"}:
        raise APIError("LLM_PROVIDER_INVALID", "状态仅支持 enabled 或 disabled", 422)

    timeout_seconds = payload.get("timeout_seconds", 120)
    if isinstance(timeout_seconds, bool) or not isinstance(timeout_seconds, int) or not (10 <= timeout_seconds <= 600):
        raise APIError("LLM_PROVIDER_INVALID", "超时时间须在 10~600 秒之间", 422)

    raw_key = str(payload.get("api_key") or "").strip()
    if raw_key and (_CONTROL_RE.search(raw_key) or len(raw_key) > 512):
        raise APIError("LLM_PROVIDER_INVALID", "API Key 格式无效", 422)
    api_key_encrypted = encrypt_secret(raw_key) if raw_key else ""
    api_key_hint = mask_api_key(raw_key) if raw_key else ""

    extra_headers = _validate_extra_headers(payload.get("extra_headers"))
    extra_headers_encrypted = (
        encrypt_secret(json.dumps(extra_headers, ensure_ascii=False)) if extra_headers else ""
    )

    provider_id = f"llmp_{uuid.uuid4().hex[:24]}"
    record = {
        "name": name,
        "state": state,
        "base_url": endpoint.base_url,
        "url_mode": endpoint.url_mode,
        "canonical_target": endpoint.canonical_target,
        "credential_target": endpoint.canonical_target,
        "api_key_encrypted": api_key_encrypted,
        "api_key_hint": api_key_hint,
        "model": model,
        "supports_vision": bool(payload.get("supports_vision", False)),
        "supports_prefill": bool(payload.get("supports_prefill", True)),
        "supports_stream_usage": bool(payload.get("supports_stream_usage", True)),
        "timeout_seconds": timeout_seconds,
        "extra_headers_encrypted": extra_headers_encrypted,
        "extra_headers_keys": list(extra_headers.keys()),
        "last_test_status": "",
        "last_test_at": None,
        "last_test_error": "",
    }
    created = store.create("llm_providers", owner_id, record, record_id=provider_id)
    # Bump version to 1 so created providers always have a positive integer version.
    created = store.update("llm_providers", provider_id, {"name": name}, owner_id)
    return public_provider(created)


def update_provider(store, owner_id: str, provider_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    existing = store.get("llm_providers", provider_id, owner_id)
    if not existing:
        raise APIError("NOT_FOUND", "LLM 渠道不存在", 404)
    if not isinstance(payload, dict):
        raise APIError("LLM_PROVIDER_INVALID", "渠道参数格式无效", 422)

    patch: dict[str, Any] = {}
    if "name" in payload:
        name = _CONTROL_RE.sub("", str(payload.get("name") or "")).strip()
        if not name or len(name) > 80:
            raise APIError("LLM_PROVIDER_INVALID", "渠道名称不能为空且不能超过 80 字符", 422)
        patch["name"] = name

    if "state" in payload:
        st = str(payload.get("state") or "")
        if st not in {"enabled", "disabled"}:
            raise APIError("LLM_PROVIDER_INVALID", "状态仅支持 enabled 或 disabled", 422)
        patch["state"] = st

    if "model" in payload:
        model = _CONTROL_RE.sub("", str(payload.get("model") or "")).strip()
        if len(model) > 160:
            raise APIError("LLM_PROVIDER_INVALID", "模型名称过长", 422)
        patch["model"] = model

    for bfield in ("supports_vision", "supports_prefill", "supports_stream_usage"):
        if bfield in payload:
            patch[bfield] = bool(payload[bfield])

    if "timeout_seconds" in payload:
        t = payload["timeout_seconds"]
        if isinstance(t, bool) or not isinstance(t, int) or not (10 <= t <= 600):
            raise APIError("LLM_PROVIDER_INVALID", "超时时间须在 10~600 秒之间", 422)
        patch["timeout_seconds"] = t

    next_base = str(payload["base_url"]) if "base_url" in payload else str(existing.get("base_url") or "")
    next_mode = str(payload["url_mode"]) if "url_mode" in payload else str(existing.get("url_mode") or "auto_v1")
    try:
        endpoint = normalize_endpoint(next_base, next_mode)
    except LlmApiError as exc:
        raise APIError(exc.code, exc.message, exc.status_code) from exc

    old_canonical = str(existing.get("canonical_target") or "")
    target_changed = endpoint.canonical_target != old_canonical

    has_old_key = bool(existing.get("api_key_encrypted"))
    has_old_headers = bool(existing.get("extra_headers_encrypted"))

    clear_api_key = bool(payload.get("clear_api_key"))
    raw_new_key = str(payload.get("api_key") or "").strip() if "api_key" in payload and payload.get("api_key") is not None else ""
    if raw_new_key and (_CONTROL_RE.search(raw_new_key) or len(raw_new_key) > 512):
        raise APIError("LLM_PROVIDER_INVALID", "API Key 格式无效", 422)

    clear_extra_headers = bool(payload.get("clear_extra_headers"))
    has_new_headers_field = "extra_headers" in payload and payload.get("extra_headers") is not None

    if target_changed:
        if has_old_key and not clear_api_key and not raw_new_key:
            raise APIError(
                "LLM_CREDENTIAL_RECONFIRM_REQUIRED",
                "变更接口目标地址时不能沿用旧 API Key，请重新填写或显式清空旧凭据",
                409,
            )
        if has_old_headers and not clear_extra_headers and not has_new_headers_field:
            raise APIError(
                "LLM_CREDENTIAL_RECONFIRM_REQUIRED",
                "变更接口目标地址时不能沿用旧自定义 Header，请重新填写或显式清空",
                409,
            )

    patch["base_url"] = endpoint.base_url
    patch["url_mode"] = endpoint.url_mode
    patch["canonical_target"] = endpoint.canonical_target
    patch["credential_target"] = endpoint.canonical_target

    if clear_api_key:
        patch["api_key_encrypted"] = ""
        patch["api_key_hint"] = ""
    elif raw_new_key:
        patch["api_key_encrypted"] = encrypt_secret(raw_new_key)
        patch["api_key_hint"] = mask_api_key(raw_new_key)

    if clear_extra_headers:
        patch["extra_headers_encrypted"] = ""
        patch["extra_headers_keys"] = []
    elif has_new_headers_field:
        validated_headers = _validate_extra_headers(payload.get("extra_headers"))
        patch["extra_headers_encrypted"] = (
            encrypt_secret(json.dumps(validated_headers, ensure_ascii=False)) if validated_headers else ""
        )
        patch["extra_headers_keys"] = list(validated_headers.keys())

    if target_changed or "model" in patch or raw_new_key or clear_api_key:
        patch["last_test_status"] = ""
        patch["last_test_at"] = None
        patch["last_test_error"] = ""

    updated = store.update("llm_providers", provider_id, patch, owner_id)

    # Clean up stale default pointers if provider was disabled or vision was turned off
    if updated.get("state") != "enabled" or not updated.get("supports_vision"):
        defaults = get_llm_defaults(store, owner_id)
        dpatch: dict[str, Any] = {}
        if updated.get("state") != "enabled" and defaults.get("default_text_provider_id") == provider_id:
            dpatch["default_text_provider_id"] = None
        if (updated.get("state") != "enabled" or not updated.get("supports_vision")) and defaults.get(
            "default_vision_provider_id"
        ) == provider_id:
            dpatch["default_vision_provider_id"] = None
        if dpatch:
            update_llm_defaults(store, owner_id, dpatch)

    return public_provider(updated)


def delete_provider(store, owner_id: str, provider_id: str) -> None:
    existing = store.get("llm_providers", provider_id, owner_id)
    if not existing:
        raise APIError("NOT_FOUND", "LLM 渠道不存在", 404)
    store.delete("llm_providers", provider_id, owner_id)
    defaults = get_llm_defaults(store, owner_id)
    dpatch: dict[str, Any] = {}
    if defaults.get("default_text_provider_id") == provider_id:
        dpatch["default_text_provider_id"] = None
    if defaults.get("default_vision_provider_id") == provider_id:
        dpatch["default_vision_provider_id"] = None
    if dpatch:
        update_llm_defaults(store, owner_id, dpatch)


def resolve_draft_or_saved_target(
    store,
    owner_id: str,
    payload: dict[str, Any],
) -> tuple[NormalizedEndpoint, str, dict[str, str], str, float, dict[str, Any] | None]:
    """Resolve endpoint/creds from either a saved provider_id or an unsaved draft payload."""
    provider_id = str(payload.get("provider_id") or "").strip() or None
    saved = store.get("llm_providers", provider_id, owner_id) if provider_id else None
    if provider_id and not saved:
        raise APIError("NOT_FOUND", "LLM 渠道不存在", 404)

    base_url = str(payload.get("base_url") or (saved or {}).get("base_url") or "")
    url_mode = str(payload.get("url_mode") or (saved or {}).get("url_mode") or "auto_v1")
    try:
        endpoint = normalize_endpoint(base_url, url_mode)
    except LlmApiError as exc:
        raise APIError(exc.code, exc.message, exc.status_code) from exc

    saved_canonical = str((saved or {}).get("canonical_target") or "")
    same_target = bool(saved and saved_canonical == endpoint.canonical_target)

    # Credential resolution with target-binding enforcement
    saved_api_key = ""
    saved_headers: dict[str, str] = {}
    if same_target and saved:
        _, saved_api_key, saved_headers = resolve_provider_runtime(saved)

    if payload.get("clear_api_key"):
        api_key = ""
    elif payload.get("api_key"):
        api_key = str(payload["api_key"]).strip()
        if _CONTROL_RE.search(api_key) or len(api_key) > 512:
            raise APIError("LLM_PROVIDER_INVALID", "API Key 格式无效", 422)
    elif same_target and saved:
        api_key = saved_api_key
    else:
        api_key = ""

    if payload.get("clear_extra_headers"):
        extra_headers: dict[str, str] = {}
    elif "extra_headers" in payload and payload.get("extra_headers") is not None:
        extra_headers = _validate_extra_headers(payload.get("extra_headers"))
    elif same_target and saved:
        extra_headers = saved_headers
    else:
        extra_headers = {}

    model = str(payload.get("model") or (saved or {}).get("model") or "").strip()
    timeout_seconds = float(payload.get("timeout_seconds") or (saved or {}).get("timeout_seconds") or 45)
    timeout_seconds = max(5.0, min(120.0, timeout_seconds))
    matches_saved = bool(
        same_target
        and saved
        and model == str(saved.get("model") or "").strip()
        and api_key == saved_api_key
        and extra_headers == saved_headers
    )
    return endpoint, api_key, extra_headers, model, timeout_seconds, saved if matches_saved else None


def record_provider_test_result(
    store,
    owner_id: str,
    provider_id: str,
    expected_version: int,
    *,
    status: str,
    checked_at: str,
    error: str = "",
) -> bool:
    """Persist provider test metadata without bumping row.version and only if version still matches."""
    from sqlalchemy import select

    model_cls = store._model("llm_providers")
    with store.db_lock():
        with store.Session.begin() as session:
            store.begin_immediate(session)
            row = session.scalar(
                select(model_cls).where(model_cls.id == provider_id, model_cls.owner_id == owner_id)
            )
            if row is None or int(row.version) != int(expected_version):
                return False
            row.data = {
                **(row.data or {}),
                "last_test_status": status,
                "last_test_at": checked_at,
                "last_test_error": error[:400],
            }
            row.updated_at = utcnow()
            session.flush()
            return True
