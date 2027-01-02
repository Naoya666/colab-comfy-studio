"""Unified application-level outbound proxy resolution for Studio host network calls.

Studio intentionally keeps internal loopback traffic (SSH tunnel port forwards,
internal worker-to-API relay, Docker health checks) direct while allowing
local deployments behind restricted networks (e.g. Mainland China) to route
external Google/Colab/Drive and third-party API calls through an explicit
application-level proxy without relying on process-wide HTTP_PROXY.
"""

from __future__ import annotations

import ipaddress
import os
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from .config import settings

_SUPPORTED_PROXY_SCHEMES = frozenset({"http", "https", "socks5", "socks5h"})
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def normalize_proxy_url(raw: str | None) -> str | None:
    """Validate and normalize an outbound proxy URL, returning None if empty."""
    val = (raw or "").strip()
    if not val:
        return None
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in val):
        raise ValueError("Outbound proxy URL must not contain whitespace or control characters")
    parsed = urlsplit(val)
    scheme = (parsed.scheme or "").lower()
    if scheme not in _SUPPORTED_PROXY_SCHEMES:
        raise ValueError(
            f"Unsupported outbound proxy scheme {scheme!r}; expected one of: http, https, socks5, socks5h"
        )
    if not parsed.hostname:
        raise ValueError("Outbound proxy URL must include a host")
    # Validate port if present.
    _ = parsed.port
    return val


def mask_proxy_url(raw: str | None) -> str:
    """Return a log-safe proxy URL with any embedded username/password redacted."""
    val = (raw or "").strip()
    if not val:
        return ""
    try:
        parsed = urlsplit(val)
        if parsed.username is None and parsed.password is None:
            return val
        host = parsed.hostname or ""
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        netloc = f"***@{host}"
        if parsed.port is not None:
            netloc = f"{netloc}:{parsed.port}"
        return urlunsplit((parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment))
    except ValueError:
        return "***"


def _extract_host(target: str | None) -> str:
    raw = (target or "").strip()
    if not raw:
        return ""
    if "://" in raw:
        try:
            host = urlsplit(raw).hostname or ""
        except ValueError:
            host = ""
    else:
        try:
            host = urlsplit(f"//{raw}").hostname or raw
        except ValueError:
            host = raw
    return host.strip().lower().strip("[]").rstrip(".")


def is_loopback_host(host: str) -> bool:
    """Return True if *host* refers to a local loopback address."""
    cleaned = (host or "").strip().lower().strip("[]").rstrip(".")
    if not cleaned:
        return False
    if cleaned in _LOOPBACK_HOSTS or cleaned.endswith(".localhost"):
        return True
    try:
        addr = ipaddress.ip_address(cleaned.split("%", 1)[0])
        mapped = getattr(addr, "ipv4_mapped", None)
        if mapped is not None:
            addr = mapped
        return bool(addr.is_loopback)
    except ValueError:
        return False


def get_outbound_no_proxy() -> str:
    """Return the effective OUTBOUND_NO_PROXY rule string (env overrides settings)."""
    env_val = os.getenv("OUTBOUND_NO_PROXY")
    if env_val is not None:
        return env_val.strip()
    return (settings.outbound_no_proxy or "").strip()


def _parse_no_proxy_entries(raw: str | None = None) -> list[str]:
    text = get_outbound_no_proxy() if raw is None else (raw or "")
    entries: list[str] = []
    for part in text.split(","):
        item = part.strip().lower()
        if item:
            entries.append(item)
    return entries


def _host_matches_no_proxy_entry(host: str, entry: str) -> bool:
    if entry == "*":
        return True
    # Strip optional :port on non-IPv6/non-CIDR entries.
    rule = entry
    if "/" not in rule and not rule.startswith("["):
        if rule.count(":") == 1:
            rule = rule.rsplit(":", 1)[0]
    rule = rule.strip("[]").rstrip(".")
    if not rule:
        return False

    # CIDR or IP literal rule.
    if "/" in rule:
        try:
            net = ipaddress.ip_network(rule, strict=False)
            addr = ipaddress.ip_address(host.split("%", 1)[0])
            mapped = getattr(addr, "ipv4_mapped", None)
            if mapped is not None:
                addr = mapped
            return addr.version == net.version and addr in net
        except ValueError:
            return False

    try:
        rule_ip = ipaddress.ip_address(rule.split("%", 1)[0])
        host_ip = ipaddress.ip_address(host.split("%", 1)[0])
        return rule_ip == host_ip
    except ValueError:
        pass

    domain = rule.lstrip(".")
    if not domain:
        return False
    return host == domain or host.endswith(f".{domain}")


def should_bypass_proxy(target: str | None, *, no_proxy: str | None = None) -> bool:
    """Return True if *target* (URL or hostname) must bypass the outbound proxy."""
    host = _extract_host(target)
    if not host:
        return False
    if is_loopback_host(host):
        return True
    for entry in _parse_no_proxy_entries(no_proxy):
        if _host_matches_no_proxy_entry(host, entry):
            return True
    return False


def _raw_proxy_for_scope(scope: str) -> str | None:
    candidates: list[str] = []
    if scope == "google":
        env_google = os.getenv("GOOGLE_PROXY_URL")
        candidates.append(env_google if env_google is not None else settings.google_proxy_url)
    env_outbound = os.getenv("OUTBOUND_PROXY_URL")
    candidates.append(env_outbound if env_outbound is not None else settings.outbound_proxy_url)
    for raw in candidates:
        normalized = normalize_proxy_url(raw)
        if normalized:
            return normalized
    return None


def resolve_outbound_proxy(
    scope: str = "default",
    *,
    target_url: str | None = None,
) -> str | None:
    """Resolve the explicit application-level outbound proxy URL for *scope*.

    Scopes:
      - ``"google"``: ``GOOGLE_PROXY_URL`` -> ``OUTBOUND_PROXY_URL``
      - ``"default"``: ``OUTBOUND_PROXY_URL``

    Returns ``None`` when no application proxy is configured or when *target_url*
    matches loopback or ``OUTBOUND_NO_PROXY``.
    """
    proxy_url = _raw_proxy_for_scope(scope)
    if not proxy_url:
        return None
    if "*" in _parse_no_proxy_entries():
        return None
    if target_url is not None and should_bypass_proxy(target_url):
        return None
    return proxy_url


def has_outbound_proxy(scope: str = "default", *, target_url: str | None = None) -> bool:
    """Return True if an explicit application-level proxy applies to *scope* / *target_url*."""
    return resolve_outbound_proxy(scope, target_url=target_url) is not None


def proxy_cache_key(scope: str = "default") -> tuple[str | None, str]:
    """Return a hashable key representing the current effective proxy config for cached clients."""
    return (resolve_outbound_proxy(scope), get_outbound_no_proxy())


def _build_httpx_mounts(
    proxy_url: str,
    *,
    is_async: bool = False,
    limits: httpx.Limits | None = None,
) -> dict[str, Any]:
    transport_cls = httpx.AsyncHTTPTransport if is_async else httpx.HTTPTransport
    base_kwargs: dict[str, Any] = {}
    if limits is not None:
        base_kwargs["limits"] = limits

    proxy_transport = transport_cls(proxy=proxy_url, **base_kwargs)
    direct_transport = transport_cls(**base_kwargs)

    mounts: dict[str, Any] = {
        "all://": proxy_transport,
        "all://localhost": direct_transport,
        "all://*.localhost": direct_transport,
        "all://127.0.0.1": direct_transport,
        "all://[::1]": direct_transport,
    }

    for entry in _parse_no_proxy_entries():
        if entry == "*" or "/" in entry:
            # Wildcard '*' is handled before building mounts; CIDR bypass is
            # enforced on per-target_url calls (httpx URLPattern does not accept CIDRs).
            continue
        rule = entry
        if not rule.startswith("[") and rule.count(":") == 1:
            rule = rule.rsplit(":", 1)[0]
        rule = rule.strip("[]").rstrip(".")
        if not rule:
            continue
        if rule.startswith("."):
            domain = rule.lstrip(".")
            if domain:
                mounts[f"all://*.{domain}"] = direct_transport
                mounts[f"all://{domain}"] = direct_transport
            continue
        try:
            addr = ipaddress.ip_address(rule.split("%", 1)[0])
            host_pat = f"[{addr}]" if addr.version == 6 else str(addr)
            mounts[f"all://{host_pat}"] = direct_transport
        except ValueError:
            mounts[f"all://{rule}"] = direct_transport
            mounts[f"all://*.{rule}"] = direct_transport

    return mounts


def httpx_proxy_kwargs(
    scope: str = "default",
    *,
    target_url: str | None = None,
    trust_env: bool = False,
    limits: httpx.Limits | None = None,
    is_async: bool = False,
) -> dict[str, Any]:
    """Build proxy-related kwargs for ``httpx.Client`` / ``httpx.AsyncClient``.

    - When an explicit application proxy applies and *target_url* is specified,
      returns ``{"proxy": proxy_url, "trust_env": False}``.
    - When an explicit application proxy applies for a multi-target client
      (``target_url=None``), returns ``{"mounts": ..., "trust_env": False}`` so
      loopback and ``OUTBOUND_NO_PROXY`` hosts stay direct while external traffic
      uses the proxy.
    - When no application proxy applies, returns ``{"trust_env": trust_env}`` to
      preserve each caller's existing behavior untouched.
    """
    proxy_url = resolve_outbound_proxy(scope, target_url=target_url)
    if not proxy_url:
        return {"trust_env": trust_env}
    if target_url is not None:
        return {"proxy": proxy_url, "trust_env": False}
    return {
        "mounts": _build_httpx_mounts(proxy_url, is_async=is_async, limits=limits),
        "trust_env": False,
    }


def ws_proxy_kwargs(
    scope: str = "google",
    *,
    target_url: str | None = None,
    default_proxy: bool | None = True,
) -> dict[str, Any]:
    """Build proxy kwargs for ``websockets`` ``connect()`` calls.

    Returns an empty dict when no application proxy is configured and
    *default_proxy* is ``True`` so custom test doubles that do not declare a
    ``proxy`` parameter continue to work unchanged.
    """
    proxy_url = resolve_outbound_proxy(scope, target_url=target_url)
    if proxy_url:
        return {"proxy": proxy_url}
    if default_proxy is None:
        return {"proxy": None}
    return {}
