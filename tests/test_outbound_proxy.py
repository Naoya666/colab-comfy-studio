"""Unit and integration tests for unified application-level outbound proxy support."""

from __future__ import annotations

import types

import httpx
import pytest
from app import native_outputs_routes, native_proxy, oidc, prompt_library
from app.config import Settings
from app.db import Store
from app.gpu import drive, google, mcp, model_sources, native_relay
from app.gpu.repository import Repository
from app.integrations import hf_wd_tagger, imgbed
from app.net_proxy import (
    httpx_proxy_kwargs,
    is_loopback_host,
    mask_proxy_url,
    normalize_proxy_url,
    resolve_outbound_proxy,
    should_bypass_proxy,
    ws_proxy_kwargs,
)


def _clear_proxy_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "OUTBOUND_PROXY_URL",
        "GOOGLE_PROXY_URL",
        "OUTBOUND_NO_PROXY",
        "PROMPT_LIBRARY_PROXY_URL",
        "DANBOORU_PROXY_URL",
        "POSEWEAR_PROXY_URL",
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(var, raising=False)


def test_normalize_and_mask_proxy_url():
    assert normalize_proxy_url("") is None
    assert normalize_proxy_url("   ") is None
    assert normalize_proxy_url("http://127.0.0.1:7890") == "http://127.0.0.1:7890"
    assert normalize_proxy_url("https://proxy.example.com:8443") == "https://proxy.example.com:8443"
    assert normalize_proxy_url("socks5://127.0.0.1:1080") == "socks5://127.0.0.1:1080"
    assert normalize_proxy_url("socks5h://user:secret@host.docker.internal:7890") == (
        "socks5h://user:secret@host.docker.internal:7890"
    )

    assert mask_proxy_url("http://127.0.0.1:7890") == "http://127.0.0.1:7890"
    assert mask_proxy_url("http://alice:topsecret@proxy.local:7890") == "http://***@proxy.local:7890"

    for bad in (
        "127.0.0.1:7890",
        "ftp://127.0.0.1:7890",
        "socks4://127.0.0.1:1080",
        "http://",
        "http://127.0.0.1:7890\nX-Injected: 1",
    ):
        with pytest.raises(ValueError):
            normalize_proxy_url(bad)


def test_settings_validates_proxy_urls():
    s = Settings(_env_file=None, outbound_proxy_url="socks5h://127.0.0.1:7890", google_proxy_url="")
    assert s.outbound_proxy_url == "socks5h://127.0.0.1:7890"
    assert s.google_proxy_url == ""

    with pytest.raises(ValueError):
        Settings(_env_file=None, outbound_proxy_url="127.0.0.1:7890")

    with pytest.raises(ValueError):
        Settings(_env_file=None, google_proxy_url="socks4://127.0.0.1:1080")


def test_loopback_and_no_proxy_bypass(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    for host in ("localhost", "sub.localhost", "127.0.0.1", "127.0.1.5", "::1", "[::1]"):
        assert is_loopback_host(host)
        url_host = f"[{host}]" if ":" in host and not host.startswith("[") else host
        assert should_bypass_proxy(f"http://{url_host}:8188/system_stats")

    assert not is_loopback_host("www.googleapis.com")

    monkeypatch.setenv("OUTBOUND_PROXY_URL", "http://127.0.0.1:7890")
    monkeypatch.setenv("OUTBOUND_NO_PROXY", ".cn,imgbed.lan,192.168.10.0/24")

    assert resolve_outbound_proxy("default", target_url="https://www.googleapis.com/drive/v3") == (
        "http://127.0.0.1:7890"
    )
    assert resolve_outbound_proxy("default", target_url="http://127.0.0.1:8188/prompt") is None
    assert resolve_outbound_proxy("default", target_url="http://localhost:8788/api/health") is None
    assert resolve_outbound_proxy("default", target_url="https://mirror.example.cn/file") is None
    assert resolve_outbound_proxy("default", target_url="https://imgbed.lan/upload") is None
    assert resolve_outbound_proxy("default", target_url="https://sub.imgbed.lan/upload") is None
    assert resolve_outbound_proxy("default", target_url="http://192.168.10.42:8080/a") is None
    assert resolve_outbound_proxy("default", target_url="http://192.168.11.42:8080/a") == (
        "http://127.0.0.1:7890"
    )

    monkeypatch.setenv("OUTBOUND_NO_PROXY", "*")
    assert resolve_outbound_proxy("default", target_url="https://www.googleapis.com/drive/v3") is None


def test_scope_priority_google_vs_default(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    assert resolve_outbound_proxy("default") is None
    assert resolve_outbound_proxy("google") is None

    monkeypatch.setenv("OUTBOUND_PROXY_URL", "http://127.0.0.1:7890")
    assert resolve_outbound_proxy("default") == "http://127.0.0.1:7890"
    assert resolve_outbound_proxy("google") == "http://127.0.0.1:7890"

    monkeypatch.setenv("GOOGLE_PROXY_URL", "socks5h://127.0.0.1:1080")
    assert resolve_outbound_proxy("google") == "socks5h://127.0.0.1:1080"
    assert resolve_outbound_proxy("default") == "http://127.0.0.1:7890"


def test_httpx_proxy_kwargs_mounts_and_socks5h(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    assert httpx_proxy_kwargs("google", trust_env=False) == {"trust_env": False}
    assert httpx_proxy_kwargs("google", trust_env=True) == {"trust_env": True}

    monkeypatch.setenv("OUTBOUND_PROXY_URL", "socks5h://127.0.0.1:7890")
    monkeypatch.setenv("OUTBOUND_NO_PROXY", ".cn,internal.lan")

    kw = httpx_proxy_kwargs("default", trust_env=False)
    assert kw["trust_env"] is False
    assert "mounts" in kw
    with httpx.Client(**kw) as client:
        direct_tr = kw["mounts"]["all://localhost"]
        proxy_tr = kw["mounts"]["all://"]
        assert client._transport_for_url(httpx.URL("http://127.0.0.1:8188/x")) is direct_tr
        assert client._transport_for_url(httpx.URL("http://localhost:8788/x")) is direct_tr
        assert client._transport_for_url(httpx.URL("https://foo.cn/x")) is direct_tr
        assert client._transport_for_url(httpx.URL("https://internal.lan/x")) is direct_tr
        assert client._transport_for_url(httpx.URL("https://www.googleapis.com/x")) is proxy_tr

    # Per-target mode uses direct proxy kwarg (and omits proxy for bypassed targets)
    assert httpx_proxy_kwargs("default", target_url="https://huggingface.co/api", trust_env=False) == {
        "proxy": "socks5h://127.0.0.1:7890",
        "trust_env": False,
    }
    assert httpx_proxy_kwargs("default", target_url="http://127.0.0.1:8188", trust_env=False) == {
        "trust_env": False,
    }


def test_ws_proxy_kwargs(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    assert ws_proxy_kwargs("google", target_url="wss://x.prod.r.colab.dev/colab/ssh") == {}
    assert ws_proxy_kwargs("default", target_url="ws://127.0.0.1:8188/ws", default_proxy=None) == {
        "proxy": None
    }

    monkeypatch.setenv("GOOGLE_PROXY_URL", "http://127.0.0.1:7890")
    assert ws_proxy_kwargs("google", target_url="wss://x.prod.r.colab.dev/colab/ssh") == {
        "proxy": "http://127.0.0.1:7890"
    }
    assert ws_proxy_kwargs("google", target_url="ws://127.0.0.1:8188/ws", default_proxy=None) == {
        "proxy": None
    }


def test_mcp_and_google_shared_client_honor_proxy(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    assert mcp._prefer_ipv4_direct() is True

    monkeypatch.setenv("GOOGLE_PROXY_URL", "http://127.0.0.1:7890")
    assert mcp._prefer_ipv4_direct() is False

    colab_client = mcp._make_colab_http_client(8.0)
    try:
        tr = colab_client._transport_for_url(httpx.URL("https://colaboratory.googleapis.com/v1"))
        assert tr is not colab_client._transport_for_url(httpx.URL("http://127.0.0.1:8188"))
    finally:
        colab_client.close()

    g1 = google._shared_httpx_client()
    assert g1._transport_for_url(httpx.URL("https://oauth2.googleapis.com/token")) is not (
        g1._transport_for_url(httpx.URL("http://127.0.0.1:8788"))
    )

    # Clearing proxy invalidates and recreates the shared client cleanly.
    _clear_proxy_env(monkeypatch)
    g2 = google._shared_httpx_client()
    assert g2 is not g1


def test_drive_and_native_outputs_stream_client_wire_proxy(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("OUTBOUND_PROXY_URL", "http://127.0.0.1:7890")

    captured: list[dict] = []
    orig_client = httpx.Client

    class _SpyClient(orig_client):
        def __init__(self, *args, **kwargs):
            captured.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(drive.httpx, "Client", _SpyClient)
    store = Store("sqlite:///:memory:")
    repo = Repository(store)
    storage = drive.DriveStorage({"id": "job-1", "owner_id": "owner"}, repo, "owner")
    try:
        assert captured
        assert captured[-1].get("trust_env") is False
        assert captured[-1].get("proxy") == "http://127.0.0.1:7890"
    finally:
        storage.close()

    fake_app = types.SimpleNamespace(state=types.SimpleNamespace())
    stream_client, owns = native_outputs_routes._get_stream_client(fake_app)
    assert owns is False
    assert stream_client._transport_for_url(httpx.URL("https://www.googleapis.com/drive/v3/files/1")) is not (
        stream_client._transport_for_url(httpx.URL("http://127.0.0.1:8788"))
    )


def test_native_proxy_and_relay_keep_ssh_loopback_direct_and_proxy_cf_tunnel(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("OUTBOUND_PROXY_URL", "http://127.0.0.1:7890")

    # NativeGateway.http_client routes loopback directly and CF tunnel via proxy.
    gateway = native_proxy.NativeGateway(types.SimpleNamespace())
    hc = gateway.http_client()
    direct_tr = hc._transport_for_url(httpx.URL("http://127.0.0.1:41234/system_stats"))
    cf_tr = hc._transport_for_url(httpx.URL("https://cf-backend.example.com/system_stats"))
    assert direct_tr is not cf_tr

    # NativeBackendTarget: SSH mode (even Docker http://api:18789) stays direct; CF mode uses proxy.
    captured: list[dict] = []
    orig_client = httpx.Client

    class _SpyClient(orig_client):
        def __init__(self, *args, **kwargs):
            captured.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(native_relay.httpx, "Client", _SpyClient)

    ssh_target = native_relay.NativeBackendTarget(
        base_url="http://api:18789/_internal/ssh/l1/1/j1/proxy",
        headers={},
        mode="native_ssh",
    )
    with ssh_target.client(timeout=5):
        pass
    assert captured[-1].get("trust_env") is False
    assert "proxy" not in captured[-1]
    assert "mounts" not in captured[-1]

    cf_target = native_relay.NativeBackendTarget(
        base_url="https://cf-backend.example.com",
        headers={},
        mode="cloudflare_tunnel",
    )
    with cf_target.client(timeout=5):
        pass
    assert captured[-1].get("trust_env") is False
    assert captured[-1].get("proxy") == "http://127.0.0.1:7890"


def test_model_sources_proxy_skips_local_dns_and_blocks_ssrf(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("OUTBOUND_PROXY_URL", "http://127.0.0.1:7890")

    resolver_called = False

    def _forbid_local_dns(host: str):
        nonlocal resolver_called
        resolver_called = True
        raise AssertionError(f"local DNS should not be called in proxy mode for {host}")

    seen_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        assert "sni_hostname" not in request.extensions
        return httpx.Response(200, json={"ok": True})

    src = model_sources.SourceHTTP(resolver=_forbid_local_dns)
    try:
        assert src._proxy_url == "http://127.0.0.1:7890"
        assert src._proxy_client is not None
        # Swap only the transport on the internal proxy client to avoid real network calls.
        src._proxy_client.close()
        src._proxy_client = httpx.Client(transport=httpx.MockTransport(_handler), trust_env=False)

        data = src.json("https://huggingface.co/api/models/org/repo")
        assert data == {"ok": True}
        assert seen_urls == ["https://huggingface.co/api/models/org/repo"]
        assert resolver_called is False

        # Pre-DNS SSRF checks still reject loopback/private/internal targets in proxy mode.
        for bad_url in (
            "https://localhost/secret",
            "https://127.0.0.1/secret",
            "https://10.0.0.1/secret",
            "https://0x7f000001/secret",
            "https://metadata.internal/secret",
            "https://intranet/secret",
        ):
            with pytest.raises(model_sources.ModelError):
                src.json(bad_url)
    finally:
        src.close()

    # OUTBOUND_NO_PROXY bypasses proxy and uses direct client + local DNS pinning.
    monkeypatch.setenv("OUTBOUND_NO_PROXY", "mirror.example.cn")
    direct_seen: list[tuple[str, str | None]] = []

    def _direct_handler(request: httpx.Request) -> httpx.Response:
        direct_seen.append((str(request.url), request.headers.get("host")))
        return httpx.Response(200, json={"direct": True})

    src2 = model_sources.SourceHTTP(resolver=lambda host: ["93.184.216.34"])
    try:
        src2.client.close()
        src2.client = httpx.Client(transport=httpx.MockTransport(_direct_handler), trust_env=False)
        res = src2.json("https://mirror.example.cn/model.json")
        assert res == {"direct": True}
        assert direct_seen == [("https://93.184.216.34/model.json", "mirror.example.cn")]
    finally:
        src2.close()


def test_prompt_library_and_integrations_wire_outbound_proxy(monkeypatch: pytest.MonkeyPatch):
    _clear_proxy_env(monkeypatch)
    monkeypatch.setenv("OUTBOUND_PROXY_URL", "http://127.0.0.1:7890")

    assert prompt_library.resolve_proxy_url("danbooru") == "http://127.0.0.1:7890"
    monkeypatch.setenv("PROMPT_LIBRARY_PROXY_URL", "http://127.0.0.1:8888")
    assert prompt_library.resolve_proxy_url("danbooru") == "http://127.0.0.1:8888"

    # OIDC / HF WD-Tagger / ImgBed build clients cleanly with proxy without breaking custom transport.
    oidc_client = oidc._make_http_client()
    assert oidc_client._transport_for_url(httpx.URL("https://auth.example.com/.well-known/openid-configuration")) is not (
        oidc_client._transport_for_url(httpx.URL("http://127.0.0.1:8788"))
    )

    mock_async = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    with hf_wd_tagger.HfSpaceWdTaggerClient(transport=mock_async) as tagger:
        assert tagger._client._transport is mock_async

    mock_sync = httpx.MockTransport(lambda req: httpx.Response(200, json={}))
    with imgbed.CloudFlareImgBedClient("https://img.example.com", "tok", transport=mock_sync) as ib:
        assert ib._client._transport is mock_sync
