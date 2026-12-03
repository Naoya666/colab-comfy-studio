"""Fetch a public image URL with a pinned IP and a single request deadline."""
from __future__ import annotations

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpx

from .common import APIError

MAX_IMAGE_BYTES = 20 * 1024 * 1024
_REDIRECTS = {301, 302, 303, 307, 308}
_EXCLUDED = tuple(map(ipaddress.ip_network, (
    "0.0.0.0/8", "100.64.0.0/10", "169.254.0.0/16", "192.0.0.0/24", "192.0.2.0/24",
    "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24", "240.0.0.0/4", "255.255.255.255/32",
    "fc00::/7", "fe80::/10", "::/128", "::1/128", "100::/64", "2001:db8::/32",
    "64:ff9b::/96", "64:ff9b:1::/48", "2002::/16",
)))


def _blocked():
    return APIError("REVERSE_URL_BLOCKED", "仅允许访问公开的 HTTP 或 HTTPS 图片地址", 400)


def too_large():
    return APIError("REVERSE_IMAGE_TOO_LARGE", "图片不能超过 20 MiB", 413)


def _checked_url(raw):
    if len(raw) > 2048 or any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in raw):
        raise _blocked()
    try:
        url = httpx.URL(raw)
        authority = urlsplit(raw).netloc
    except (httpx.InvalidURL, ValueError) as exc:
        raise _blocked() from exc
    if (url.scheme not in {"http", "https"} or not url.host or url.userinfo or "%" in url.host
            or "@" in authority or "\\" in raw):
        raise _blocked()
    return url


def _public_ip(value):
    address = ipaddress.ip_address(value)
    address = getattr(address, "ipv4_mapped", None) or address
    if (not address.is_global or address.is_private or address.is_loopback or address.is_link_local
            or address.is_multicast or address.is_reserved or address.is_unspecified
            or any(address in net for net in _EXCLUDED)):
        raise _blocked()
    return address


async def fetch_reverse_image(raw, *, resolver=None, transport=None, total_timeout=30.0):
    loop = asyncio.get_running_loop()
    resolve = resolver or loop.getaddrinfo
    deadline = loop.time() + total_timeout
    try:
        async with asyncio.timeout_at(deadline), httpx.AsyncClient(
            trust_env=False, follow_redirects=False, transport=transport,
            limits=httpx.Limits(max_keepalive_connections=0),
        ) as client:
            for hop in range(6):
                url = _checked_url(raw)
                host = url.raw_host.decode("ascii")
                records = await resolve(host, url.port or (443 if url.scheme == "https" else 80),
                                        type=socket.SOCK_STREAM)
                ips = [_public_ip(record[4][0]) for record in records]
                if not ips:
                    raise _blocked()
                ip = str(ips[0])
                pinned = url.copy_with(host=f"[{ip}]" if ips[0].version == 6 else ip)
                left = deadline - loop.time()
                if left <= 0:
                    raise TimeoutError
                async with client.stream(
                    "GET", pinned,
                    headers={"Host": url.netloc.decode("ascii"), "Accept-Encoding": "identity", "Cookie": ""},
                    extensions={"sni_hostname": host},
                    timeout=httpx.Timeout(min(15, left), connect=min(10, left)),
                ) as response:
                    if response.status_code in _REDIRECTS:
                        location = response.headers.get("location")
                        if not location or hop == 5:
                            raise APIError("REVERSE_URL_REDIRECT", "图片地址重定向无效或次数过多", 400)
                        if len(location) > 2048 or any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in location):
                            raise _blocked()
                        raw = urljoin(str(url), location)
                        continue
                    response.raise_for_status()
                    if response.headers.get("content-encoding", "identity").lower() != "identity":
                        raise APIError("REVERSE_URL_ENCODING", "图片服务器返回了不支持的编码", 400)
                    size = response.headers.get("content-length", "")
                    if size.isdecimal() and int(size) > MAX_IMAGE_BYTES:
                        raise too_large()
                    data = bytearray()
                    async for chunk in response.aiter_raw():
                        if len(data) + len(chunk) > MAX_IMAGE_BYTES:
                            raise too_large()
                        data.extend(chunk)
                    return bytes(data), url.host
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise APIError("REVERSE_URL_TIMEOUT", "加载图片地址超时", 504) from exc
    except (httpx.HTTPError, OSError, httpx.InvalidURL) as exc:
        raise APIError("REVERSE_URL_FAILED", "无法从该地址加载图片", 400) from exc
