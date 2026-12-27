"""Phase 2 regression tests for the official Colab REST API runtime path.

Covers NATIVE_COMFYUI_COLAB_REST_CHANNEL.md §4.1–§4.5 & §7:
- P0-1: Legacy REST lease channel classification & zero false-delete confirmation
- P1-1 / P1-3: Explicit allocation_channel routing, conflict fail-closed, provider factory passthrough
- §4.2: RFC3339 nanosecond expireTime parsing, proxy token caching/refresh & proxy_host_hash
- §4.3: MCPGPUExecutor decoupling from tunnel_endpoint & confidential stdin secret delivery on REST leases
- §4.4 / P1-5: Native SSH _credentials & L0/L1 keep-alive for active/idle REST leases without tunnel_endpoint
- §4.5 / P1-6: Dual-channel runtime inventory, cross-channel proxy_host_hash deduplication in ccu & external adoption
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.db import Store
from app.gpu import ccu, native_external_adoption, native_keepalive, native_ssh
from app.gpu.accounts import AccountService
from app.gpu.colab import (
    _CLI_PUBLIC_CLIENT_ID,
    ALLOCATION_CHANNEL_CLI,
    ALLOCATION_CHANNEL_REST,
    ALLOCATION_CHANNEL_REST_LEGACY,
    ALLOCATION_CHANNEL_UNKNOWN,
    ColabError,
    GoogleColabProvider,
    StdinSecretDelivery,
    _parse_rfc3339_epoch,
    build_stdin_secret_challenge,
    proxy_host_hash,
    resolve_lease_allocation_channel,
)
from app.gpu.compute import GpuConfig, default_provider_factory
from app.gpu.mcp import MCPGPUExecutor
from app.gpu.repository import Repository
from app.security import decrypt_secret, encrypt_secret

OWNER = "owner-p2"
PROXY_URL = "https://8080-gpu-t4-s-abc123.prod.r.colab.dev"
PROXY_HASH = proxy_host_hash(PROXY_URL)


class _MemRepo:
    def __init__(self, *, cli_cred: bool = True, rest_cred: bool = True, account_id: str = "acc-1"):
        self.rows: dict[str, list[dict[str, Any]]] = {"credentials": [], "leases": [], "accounts": []}
        self.account_id = account_id
        if cli_cred:
            self.create(
                "credentials",
                OWNER,
                {
                    "provider": "google",
                    "purpose": "colab",
                    "account_id": account_id,
                    "auth_channel": "colab_cli",
                    "client_id": _CLI_PUBLIC_CLIENT_ID,
                    "encrypted_access_token": encrypt_secret("cli-access"),
                    "encrypted_refresh_token": encrypt_secret("cli-refresh"),
                    "expires_at": 9999999999,
                    "revoked": False,
                },
            )
        if rest_cred:
            self.create(
                "credentials",
                OWNER,
                {
                    "provider": "google",
                    "purpose": "colab_rest",
                    "account_id": account_id,
                    "auth_channel": "web_oauth",
                    "client_id": "123456789012-rest.apps.googleusercontent.com",
                    "encrypted_access_token": encrypt_secret("rest-access"),
                    "encrypted_refresh_token": encrypt_secret("rest-refresh"),
                    "expires_at": 9999999999,
                    "revoked": False,
                },
            )

    def create(self, kind: str, owner_id: str, data: dict[str, Any], **kwargs) -> dict[str, Any]:
        row = {"id": kwargs.get("record_id") or f"{kind}-{len(self.rows.setdefault(kind, [])) + 1}", "owner_id": owner_id, **data}
        self.rows[kind].append(row)
        return dict(row)

    def get(self, kind: str, record_id: str, owner_id: str | None = None) -> dict[str, Any] | None:
        return next(
            (dict(r) for r in self.rows.get(kind, []) if r["id"] == record_id and (owner_id is None or r["owner_id"] == owner_id)),
            None,
        )

    def list(self, kind: str, owner_id: str | None = None, **kwargs) -> list[dict[str, Any]]:
        return [dict(r) for r in self.rows.get(kind, []) if owner_id is None or r["owner_id"] == owner_id]

    def update(self, kind: str, record_id: str, patch: dict[str, Any], owner_id: str | None = None) -> dict[str, Any]:
        for row in self.rows.get(kind, []):
            if row["id"] == record_id and (owner_id is None or row["owner_id"] == owner_id):
                row.update(patch)
                return dict(row)
        raise KeyError(record_id)


class _SpyGoogle:
    def __init__(self, *, cli_cred: bool = True):
        self.calls: list[str] = []
        self._cli_cred = cli_cred

    def _credential(self, purpose: str, account_id: str | None = None):
        if purpose == "colab":
            if self._cli_cred:
                return {"purpose": "colab", "client_id": _CLI_PUBLIC_CLIENT_ID, "auth_channel": "colab_cli"}
            return {"purpose": "colab", "client_id": "999999-web.apps.googleusercontent.com", "auth_channel": "web_oauth"}
        if purpose == "colab_rest":
            return {"purpose": "colab_rest", "client_id": "999999-web.apps.googleusercontent.com", "auth_channel": "web_oauth"}
        return None

    def access_token(self, purpose: str, **_kwargs) -> str:
        self.calls.append(purpose)
        return f"tok-{purpose}"


# ---------------------------------------------------------------------------
# 1. Legacy Lease Channel Resolution & Zero False-Delete (P0-1)
# ---------------------------------------------------------------------------


def test_resolve_lease_allocation_channel_matrix():
    cli_cred = {"purpose": "colab", "client_id": _CLI_PUBLIC_CLIENT_ID}
    web_cred = {"purpose": "colab", "client_id": "12345-web.apps.googleusercontent.com"}

    # Row 1: explicit allocation_channel is always highest authority
    assert resolve_lease_allocation_channel({"allocation_channel": "colab_rest", "tunnel_endpoint": "ep"}, colab_credential=cli_cred) == ALLOCATION_CHANNEL_REST
    assert resolve_lease_allocation_channel({"allocation_channel": "colab_cli", "operation_name": "operations/op-1"}, colab_credential=web_cred) == ALLOCATION_CHANNEL_CLI

    # Row 2: deterministic CLI tunnel markers
    assert resolve_lease_allocation_channel({"tunnel_endpoint": "gpu-t4-s-1"}, colab_credential=web_cred) == ALLOCATION_CHANNEL_CLI
    assert resolve_lease_allocation_channel({"tunnel_nbh": "nbh-1"}, colab_credential=web_cred) == ALLOCATION_CHANNEL_CLI
    assert resolve_lease_allocation_channel({"tunnel_assign_params": {"nbh": "nbh-1"}}, colab_credential=web_cred) == ALLOCATION_CHANNEL_CLI
    assert resolve_lease_allocation_channel({"runtime_origin": "external_adopted"}, colab_credential=web_cred) == ALLOCATION_CHANNEL_CLI
    assert resolve_lease_allocation_channel({"operation_name": "operations/tunnel-rt1"}, colab_credential=web_cred) == ALLOCATION_CHANNEL_CLI

    # Row 3: legacy REST evidence even when account already switched to CLI base
    assert resolve_lease_allocation_channel({"operation_name": "operations/op-legacy-1"}, colab_credential=cli_cred) == ALLOCATION_CHANNEL_REST_LEGACY
    assert resolve_lease_allocation_channel({"allocation_confirmed": True}, colab_credential=cli_cred) == ALLOCATION_CHANNEL_REST_LEGACY
    assert resolve_lease_allocation_channel({"create_attempts": 1}, colab_credential=web_cred) == ALLOCATION_CHANNEL_REST_LEGACY

    # Row 4: ambiguous non-terminal lease without evidence -> unknown (never default to CLI!)
    assert resolve_lease_allocation_channel({"create_attempts": 1}, colab_credential=cli_cred) == ALLOCATION_CHANNEL_UNKNOWN
    assert resolve_lease_allocation_channel({"handle": {"runtime_name": "runtimes/rt-old"}}, colab_credential=cli_cred) == ALLOCATION_CHANNEL_UNKNOWN
    assert resolve_lease_allocation_channel({"create_attempts": 2}, colab_credential=None) == ALLOCATION_CHANNEL_UNKNOWN

    # Row 5: confirmed untouched empty shell -> colab_cli
    assert resolve_lease_allocation_channel({"create_attempts": 0}, colab_credential=cli_cred) == ALLOCATION_CHANNEL_CLI
    assert resolve_lease_allocation_channel({}, colab_credential=cli_cred) == ALLOCATION_CHANNEL_CLI


def test_legacy_rest_lease_and_unknown_lease_never_falsely_deleted_with_zero_requests():
    repo = _MemRepo(cli_cred=True, rest_cred=True)
    req_id = str(uuid.uuid4())
    # Legacy REST lease (matches pre-upgrade shape: no tunnel_endpoint, no allocation_channel, has operation_name)
    repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "runtime_id": "legacy-rest-1",
            "request_id": req_id,
            "owner_job_id": "job-legacy",
            "state": "active",
            "operation_name": "operations/op-legacy-1",
            "operation_done": True,
            "allocation_confirmed": True,
            "handle": {"runtime_name": "runtimes/legacy-rest-1", "runtime_id": "legacy-rest-1", "owner_id": OWNER},
        },
    )
    # Unknown historical lease (no tunnel fields, no operation_name, no allocation_confirmed, create_attempts=1)
    unk_req = str(uuid.uuid4())
    repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "runtime_id": "unknown-hist-1",
            "request_id": unk_req,
            "owner_job_id": "job-unk",
            "state": "creating",
            "create_attempts": 1,
            "handle": {"runtime_name": "runtimes/unknown-hist-1", "runtime_id": "unknown-hist-1", "owner_id": OWNER},
        },
    )

    calls: list[tuple[str, str, str]] = []
    deleted_remote = {"done": False}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path, request.headers.get("Authorization", "")))
        if request.url.path == "/v1/operations/op-legacy-1":
            return httpx.Response(200, json={"name": "operations/op-legacy-1", "done": True})
        if request.url.path == "/v1beta/runtimes/legacy-rest-1":
            if request.method == "DELETE":
                deleted_remote["done"] = True
                return httpx.Response(204)
            if deleted_remote["done"]:
                return httpx.Response(404)
            return httpx.Response(
                200,
                json={"name": "runtimes/legacy-rest-1", "connectionInfo": {"url": PROXY_URL, "token": "legacy-tok"}},
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    google = _SpyGoogle(cli_cred=True)
    provider = GoogleColabProvider(
        repo, OWNER, account_id="acc-1", google=google, client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    try:
        legacy_handle = {
            "runtime_name": "runtimes/legacy-rest-1",
            "runtime_id": "legacy-rest-1",
            "request_id": req_id,
            "owner_job_id": "job-legacy",
            "owner_id": OWNER,
        }
        assert provider.delete(legacy_handle) is True
        assert deleted_remote["done"] is True
        # Legacy REST lease uses original purpose="colab" slot and actually issues REST DELETE
        assert any(method == "DELETE" and path == "/v1beta/runtimes/legacy-rest-1" for method, path, _ in calls)
        assert all(purpose == "colab" for purpose in google.calls)

        # Unknown historical lease MUST NOT confirm deletion (0 silent delete!)
        unknown_handle = {
            "runtime_name": "runtimes/unknown-hist-1",
            "runtime_id": "unknown-hist-1",
            "request_id": unk_req,
            "owner_job_id": "job-unk",
            "owner_id": OWNER,
        }
        before_calls = len(calls)
        insp = provider.inspect(unknown_handle)
        assert insp == {"ready": False, "deleted": False, "allocation_unknown": True}
        assert provider.delete(unknown_handle) is False
        assert len(calls) == before_calls
    finally:
        provider.close()


# ---------------------------------------------------------------------------
# 2. Explicit Channel Routing, Conflict Rejection & Provider Factory (P1-1 / P1-3)
# ---------------------------------------------------------------------------


def test_explicit_channel_routing_and_conflict_rejection():
    repo = _MemRepo(cli_cred=True, rest_cred=True)
    cli_req = str(uuid.uuid4())
    rest_req = str(uuid.uuid4())
    repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "allocation_channel": "colab_cli",
            "tunnel_endpoint": "gpu-t4-s-cli",
            "runtime_id": "rt-cli-1",
            "request_id": cli_req,
            "owner_job_id": "job-cli",
            "state": "active",
        },
    )
    repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "allocation_channel": "colab_rest",
            "runtime_id": "rt-rest-1",
            "request_id": rest_req,
            "owner_job_id": "job-rest",
            "state": "active",
            "operation_done": True,
            "allocation_confirmed": True,
        },
    )

    seen_auth: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_auth.append((request.url.path, request.headers.get("Authorization", "")))
        if request.url.path == "/v1beta/runtimespecs":
            return httpx.Response(200, json={"runtimeSpecs": [{"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}, "eligible": True}]})
        if request.url.path == "/v1beta/runtimes/rt-rest-1":
            return httpx.Response(
                200,
                json={
                    "name": "runtimes/rt-rest-1",
                    "connectionInfo": {
                        "url": PROXY_URL,
                        "token": "rest-proxy-tok",
                        "expireTime": "2026-12-28T00:00:00.684755935Z",
                    },
                },
            )
        raise AssertionError(f"Unexpected path {request.url.path}")

    google = _SpyGoogle(cli_cred=True)
    rest_provider = GoogleColabProvider(
        repo,
        OWNER,
        account_id="acc-1",
        allocation_channel="colab_rest",
        google=google,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cli_provider = GoogleColabProvider(
        repo,
        OWNER,
        account_id="acc-1",
        allocation_channel="colab_cli",
        google=google,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        # REST provider uses purpose="colab_rest" for discovery & REST lease inspect
        specs = rest_provider.list_specs()
        assert specs[0]["key"]["accelerator"] == "L4"
        assert seen_auth[-1] == ("/v1beta/runtimespecs", "Bearer tok-colab_rest")

        rest_handle = {"runtime_name": "runtimes/rt-rest-1", "runtime_id": "rt-rest-1", "request_id": rest_req, "owner_job_id": "job-rest", "owner_id": OWNER}
        cli_handle = {"runtime_name": "runtimes/rt-cli-1", "runtime_id": "rt-cli-1", "request_id": cli_req, "owner_job_id": "job-cli", "owner_id": OWNER}

        # Conflict: REST provider given CLI lease -> fail closed
        with pytest.raises(ColabError) as exc_rest_on_cli:
            rest_provider.inspect(cli_handle)
        assert exc_rest_on_cli.value.error_code == "colab_channel_mismatch"

        # Conflict: CLI provider given REST lease -> fail closed
        with pytest.raises(ColabError) as exc_cli_on_rest:
            cli_provider.inspect(rest_handle)
        assert exc_cli_on_rest.value.error_code == "colab_channel_mismatch"
    finally:
        rest_provider.close()
        cli_provider.close()


def test_default_provider_factory_forwards_allocation_channel(monkeypatch):
    monkeypatch.delenv("STUDIO_OFFLINE_TEST", raising=False)
    cfg = GpuConfig(real_enabled=True, create_timeout_seconds=45.0)
    repo = _MemRepo()

    p1 = default_provider_factory(
        {"provider": "colab", "owner_id": OWNER, "account_id": "acc-1", "allocation_channel": "colab_rest"},
        cfg,
        store=repo,
    )
    p2 = default_provider_factory(
        {"provider": "colab", "owner_id": OWNER, "execution_policy": {"account_id": "acc-1", "allocation_channel": "colab_cli"}},
        cfg,
        store=repo,
    )
    try:
        assert isinstance(p1, GoogleColabProvider)
        assert p1.allocation_channel == "colab_rest"
        assert isinstance(p2, GoogleColabProvider)
        assert p2.allocation_channel == "colab_cli"
    finally:
        p1.close()
        p2.close()


# ---------------------------------------------------------------------------
# 3. RFC3339 expireTime Caching, Refresh & proxy_host_hash (§4.2)
# ---------------------------------------------------------------------------


def test_rest_expire_time_nanosecond_parsing_inspect_persist_and_refresh():
    ts = _parse_rfc3339_epoch("2026-12-27T16:10:00.684755935Z")
    assert ts is not None
    assert abs(ts - 1798387800.684755) < 0.001

    repo = _MemRepo(cli_cred=True, rest_cred=True)
    req_id = str(uuid.uuid4())
    lease = repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "allocation_channel": "colab_rest",
            "runtime_id": "rt-exp-1",
            "request_id": req_id,
            "owner_job_id": "job-exp",
            "state": "creating",
            "operation_name": "operations/op-exp-1",
            "handle": {"runtime_name": "runtimes/rt-exp-1", "runtime_id": "rt-exp-1", "owner_id": OWNER},
        },
    )

    future_ts = int(time.time()) + 3600
    future_iso = time.strftime("%Y-%m-%dT%H:%M:%S.684755935Z", time.gmtime(future_ts))
    calls = {"get_rt": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer tok-colab_rest"
        if request.url.path == "/v1/operations/op-exp-1":
            return httpx.Response(200, json={"name": "operations/op-exp-1", "done": True})
        if request.url.path == "/v1beta/runtimes/rt-exp-1":
            calls["get_rt"] += 1
            return httpx.Response(
                200,
                json={
                    "name": "runtimes/rt-exp-1",
                    "connectionInfo": {
                        "url": PROXY_URL + "/",
                        "token": f"rest-tok-v{calls['get_rt']}",
                        "expireTime": future_iso,
                    },
                },
            )
        raise AssertionError(f"Unexpected {request.url}")

    provider = GoogleColabProvider(
        repo,
        OWNER,
        account_id="acc-1",
        allocation_channel="colab_rest",
        google=_SpyGoogle(cli_cred=True),
        client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    try:
        handle = {
            "runtime_name": "runtimes/rt-exp-1",
            "runtime_id": "rt-exp-1",
            "request_id": req_id,
            "owner_job_id": "job-exp",
            "owner_id": OWNER,
        }
        status = provider.inspect(handle)
        assert status["ready"] is True
        saved = repo.get("leases", lease["id"], OWNER)
        assert saved["allocation_confirmed"] is True
        assert saved["proxy_url"] == PROXY_URL
        assert saved["proxy_host_hash"] == PROXY_HASH
        assert decrypt_secret(saved["encrypted_proxy_token"]) == "rest-tok-v1"
        assert abs(saved["proxy_token_expires_at"] - (future_ts - 60)) < 2.0

        # Cached resolve does not hit upstream
        url_cached, tok_cached, patch_cached = provider._resolve_proxy_credentials(saved)
        assert url_cached == PROXY_URL
        assert tok_cached == "rest-tok-v1"
        assert patch_cached == {}
        assert calls["get_rt"] == 1

        # Near expiry triggers refresh and returns updated patch
        near_exp = {**saved, "proxy_token_expires_at": time.time() + 30}
        url_new, tok_new, patch_new = provider._resolve_proxy_credentials(near_exp)
        assert url_new == PROXY_URL
        assert tok_new == "rest-tok-v2"
        assert calls["get_rt"] == 2
        assert patch_new["proxy_host_hash"] == PROXY_HASH
        assert decrypt_secret(patch_new["encrypted_proxy_token"]) == "rest-tok-v2"
        assert patch_new["proxy_token_expires_at"] > time.time() + 3000
    finally:
        provider.close()


# ---------------------------------------------------------------------------
# 4. MCPGPUExecutor Direct Proxy + Confidential stdin Delivery on REST Lease (§4.3)
# ---------------------------------------------------------------------------


def test_mcp_executor_direct_proxy_refresh_and_confidential_stdin_for_rest_lease(monkeypatch):
    repo = _MemRepo(cli_cred=True, rest_cred=True)
    req_id = str(uuid.uuid4())
    lease = repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "allocation_channel": "colab_rest",
            "allocation_confirmed": True,
            "runtime_id": "rt-mcp-rest",
            "request_id": req_id,
            "owner_job_id": "job-mcp-rest",
            "state": "active",
            "handle": {"runtime_name": "runtimes/rt-mcp-rest", "runtime_id": "rt-mcp-rest", "owner_id": OWNER},
            # Intentionally no tunnel_endpoint and expired proxy token to force REST refresh
            "proxy_url": PROXY_URL,
            "encrypted_proxy_token": encrypt_secret("expired-tok"),
            "proxy_token_expires_at": time.time() - 10,
        },
    )
    handle = {
        "owner_id": OWNER,
        "runtime_id": "rt-mcp-rest",
        "runtime_name": "runtimes/rt-mcp-rest",
        "request_id": req_id,
        "owner_job_id": "job-mcp-rest",
    }

    future_iso = time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime(time.time() + 3600))

    def http_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1beta/runtimes/rt-mcp-rest":
            assert request.headers["Authorization"] == "Bearer tok-colab_rest"
            return httpx.Response(
                200,
                json={"name": "runtimes/rt-mcp-rest", "connectionInfo": {"url": PROXY_URL, "token": "fresh-rest-tok", "expireTime": future_iso}},
            )
        if request.url.path == "/api/kernels" and request.method == "POST":
            assert request.headers["X-Colab-Runtime-Proxy-Token"] == "fresh-rest-tok"
            return httpx.Response(201, json={"id": "k-rest-1"})
        if request.url.path == "/api/kernels" and request.method == "GET":
            return httpx.Response(200, json=[])
        raise AssertionError(f"Unexpected HTTP {request.method} {request.url}")

    exec_id = str(uuid.uuid4())
    prompt = build_stdin_secret_challenge(lease_id=lease["id"], execution_id=exec_id)
    secret_payload = "super-secret-drive-key-material-0123456789"
    delivery = StdinSecretDelivery(
        lease_id=lease["id"],
        execution_id=exec_id,
        expected_prompt=prompt,
        secret_payload=secret_payload,
    )

    received_replies: list[dict[str, Any]] = []

    class _FakeWS:
        def __init__(self):
            self._q: list[str | bytes] = []

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def send(self, frame):
            msg = MCPGPUExecutor._ws_unpack_default(frame)
            mtype = msg["header"]["msg_type"]
            if mtype == "execute_request":
                assert msg["content"]["allow_stdin"] is True
                mid = msg["header"]["msg_id"]
                self._req_id = mid
                self._q.append(
                    json.dumps(
                        {
                            "channel": "stdin",
                            "header": {"msg_id": "in-1", "msg_type": "input_request"},
                            "parent_header": {"msg_id": mid},
                            "content": {"prompt": prompt, "password": True},
                        }
                    )
                )
            elif mtype == "input_reply":
                received_replies.append(msg)
                self._q.extend(
                    [
                        MCPGPUExecutor._ws_pack_default(
                            {
                                "channel": "iopub",
                                "header": {"msg_id": "s-1", "msg_type": "stream"},
                                "parent_header": {"msg_id": self._req_id},
                                "content": {"name": "stdout", "text": json.dumps({"started": True, "execution_id": exec_id})},
                            }
                        ),
                        MCPGPUExecutor._ws_pack_default(
                            {
                                "channel": "shell",
                                "header": {"msg_id": "r-1", "msg_type": "execute_reply"},
                                "parent_header": {"msg_id": self._req_id},
                                "content": {"status": "ok"},
                            }
                        ),
                        MCPGPUExecutor._ws_pack_default(
                            {
                                "channel": "iopub",
                                "header": {"msg_id": "i-1", "msg_type": "status"},
                                "parent_header": {"msg_id": self._req_id},
                                "content": {"execution_state": "idle"},
                            }
                        ),
                    ]
                )

        def recv(self, timeout: float = 1.0):
            assert self._q
            return self._q.pop(0)

    import websockets.sync.client as ws_sync_mod

    monkeypatch.setattr(ws_sync_mod, "connect", lambda *_a, **_kw: _FakeWS())
    monkeypatch.setattr("app.gpu.mcp._connect_ipv4_socket", lambda *_a, **_kw: None)

    executor = MCPGPUExecutor(
        repo,
        OWNER,
        account_id="acc-1",
        google=_SpyGoogle(cli_cred=True),
        client=httpx.Client(transport=httpx.MockTransport(http_handler)),
    )
    assert executor._direct_proxy_lease(handle)["id"] == lease["id"]
    assert executor.supports_confidential_stdin(handle) is True

    res = executor._exec_code_on_handle(
        handle,
        "runtimes/rt-mcp-rest/sessions/s1",
        exec_id,
        "print('boot')",
        stdin_delivery=delivery,
    )
    assert res["started"] is True
    delivery.verify_completed(res)
    assert len(received_replies) == 1
    assert received_replies[0]["content"]["value"] == secret_payload

    refreshed_lease = repo.get("leases", lease["id"], OWNER)
    assert decrypt_secret(refreshed_lease["encrypted_proxy_token"]) == "fresh-rest-tok"
    assert refreshed_lease["proxy_host_hash"] == PROXY_HASH


# ---------------------------------------------------------------------------
# 5. Native SSH _credentials & L0/L1 Keep-Alive on REST Leases (§4.4 / P1-5)
# ---------------------------------------------------------------------------


def test_native_ssh_credentials_uses_rest_channel_and_persists_patch(monkeypatch):
    repo = _MemRepo(cli_cred=True, rest_cred=True)
    lease = repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "allocation_channel": "colab_rest",
            "allocation_confirmed": True,
            "runtime_id": "rt-ssh-1",
            "request_id": str(uuid.uuid4()),
            "owner_job_id": "job-ssh",
            "state": "active",
            "handle": {"runtime_name": "runtimes/rt-ssh-1", "runtime_id": "rt-ssh-1", "owner_id": OWNER},
            "proxy_token_expires_at": time.time() + 100,
        },
    )

    future_iso = time.strftime("%Y-%m-%dT%H:%M:%S.123456789Z", time.gmtime(time.time() + 3600))
    seen: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1beta/runtimes/rt-ssh-1"
        return httpx.Response(
            200,
            json={"name": "runtimes/rt-ssh-1", "connectionInfo": {"url": PROXY_URL, "token": "ssh-rest-tok", "expireTime": future_iso}},
        )

    orig_init = GoogleColabProvider.__init__

    def spy_init(self, *args, **kwargs):
        seen.append(kwargs.get("allocation_channel"))
        kwargs["google"] = _SpyGoogle(cli_cred=True)
        orig_init(self, *args, **kwargs)

    monkeypatch.setattr(GoogleColabProvider, "__init__", spy_init)
    monkeypatch.setattr("app.gpu.mcp._make_colab_http_client", lambda *_a, **_kw: httpx.Client(transport=httpx.MockTransport(handler)))

    url, token, exp = native_ssh._credentials(repo, lease, force_refresh=False)
    assert seen == ["colab_rest"]
    assert url == PROXY_URL
    assert token == "ssh-rest-tok"
    assert exp > time.time() + 3000
    saved = repo.get("leases", lease["id"], OWNER)
    assert saved["proxy_host_hash"] == PROXY_HASH
    assert decrypt_secret(saved["encrypted_proxy_token"]) == "ssh-rest-tok"


def test_keepalive_active_lease_l0_and_idle_l1_cover_rest_leases(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GPU_ACTIVE_KEEPALIVE", "1")
    store = Store(f"sqlite:///{tmp_path / 'ka.db'}")
    store.create_all()
    repo = Repository(store)

    rest_lease = repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": "acc-1",
            "allocation_channel": "colab_rest",
            "allocation_confirmed": True,
            "runtime_id": "rt-ka-1",
            "request_id": str(uuid.uuid4()),
            "owner_job_id": "job-ka",
            "state": "active",
            "handle": {"runtime_name": "runtimes/rt-ka-1", "runtime_id": "rt-ka-1", "owner_id": OWNER},
            # No tunnel_endpoint, expiring proxy token
            "proxy_url": PROXY_URL,
            "encrypted_proxy_token": encrypt_secret("old-ka-tok"),
            "proxy_token_expires_at": time.time() + 30,
            "deadline_epoch": time.time() + 3600,
        },
    )

    future_iso = time.strftime("%Y-%m-%dT%H:%M:%S.000000Z", time.gmtime(time.time() + 3600))
    http_paths: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        http_paths.append((request.method, request.url.path))
        if request.url.path == "/v1beta/runtimes/rt-ka-1":
            assert request.headers["Authorization"] == "Bearer tok-colab_rest"
            return httpx.Response(
                200,
                json={"name": "runtimes/rt-ka-1", "connectionInfo": {"url": PROXY_URL, "token": "renewed-ka-tok", "expireTime": future_iso}},
            )
        if request.url.path == "/api/kernels":
            assert request.method == "GET"
            assert request.headers["X-Colab-Runtime-Proxy-Token"] == "renewed-ka-tok"
            return httpx.Response(200, json=[])
        raise AssertionError(f"Unexpected {request.method} {request.url}")

    seen_stub_channels: list[str | None] = []

    def factory(job_stub: dict):
        seen_stub_channels.append(job_stub.get("allocation_channel"))
        return GoogleColabProvider(
            repo,
            OWNER,
            account_id="acc-1",
            allocation_channel=job_stub.get("allocation_channel"),
            google=_SpyGoogle(cli_cred=True),
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

    now = time.time()
    res = native_keepalive.keepalive_active_lease(repo, rest_lease, clock=lambda: now, provider_factory=factory)
    assert res is not None
    assert res["ok"] is True
    assert res["tfe"] == "skipped"
    assert res["proxy"] == "ok"
    assert res["kernel_exec"] == "skipped"
    assert seen_stub_channels == ["colab_rest"]
    # Confirmed: refreshed proxy token via REST & probed GET /api/kernels without POSTing a kernel
    assert ("GET", "/v1beta/runtimes/rt-ka-1") in http_paths
    assert ("GET", "/api/kernels") in http_paths
    assert not any(m == "POST" for m, _ in http_paths)

    saved = repo.get("leases", rest_lease["id"], OWNER)
    assert saved["active_keepalive_status"]["ok"] is True
    assert saved["active_keepalive_status"]["proxy"] == "ok"
    assert decrypt_secret(saved["encrypted_proxy_token"]) == "renewed-ka-tok"
    assert saved["proxy_host_hash"] == PROXY_HASH

    # Unconfirmed REST lease without tunnel_endpoint is still skipped by L0
    unconfirmed = {**rest_lease, "allocation_confirmed": False}
    assert native_keepalive.keepalive_active_lease(repo, unconfirmed, clock=lambda: now + 120, provider_factory=factory) is None

    # L1 keepalive_lease also passes allocation_channel="colab_rest"
    idle_lease = repo.update("leases", rest_lease["id"], {"state": "idle", "current_job_id": None}, OWNER)
    l1_channels: list[str | None] = []

    class _L1StubProvider:
        def keep_alive(self, lease_obj, *, run_kernel_exec=False):
            return {"ok": True, "tfe": "skipped", "proxy": "ok", "kernel_exec": "ok" if run_kernel_exec else "skipped", "lease_patch": {}}

    def l1_factory(job_stub):
        l1_channels.append(job_stub.get("allocation_channel"))
        return _L1StubProvider()

    res_l1 = native_keepalive.keepalive_lease(repo, idle_lease, clock=lambda: now + 120, provider_factory=l1_factory)
    assert res_l1 is not None and res_l1["ok"] is True
    assert l1_channels == ["colab_rest"]


# ---------------------------------------------------------------------------
# 6. Dual-Channel Inventory & Cross-Channel proxy_host_hash Deduplication (§4.5)
# ---------------------------------------------------------------------------


def test_list_runtime_inventory_emits_proxy_host_hash_and_redacts_secrets():
    repo = _MemRepo(cli_cred=True, rest_cred=True)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/tun/m/assignments":
            return httpx.Response(
                200,
                text=")]}'\n"
                + json.dumps(
                    {
                        "assignments": [
                            {
                                "endpoint": "gpu-t4-s-usw123",
                                "variant": 1,
                                "accelerator": "T4",
                                "machineShape": 0,
                                "runtimeProxyInfo": {"url": PROXY_URL, "token": "secret-cli-tok"},
                            }
                        ]
                    }
                ),
            )
        if request.url.path == "/v1beta/runtimes":
            return httpx.Response(
                200,
                json={
                    "runtimes": [
                        {
                            "name": "runtimes/poc-3a9156a5a1fb",
                            "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                            "connectionInfo": {"url": PROXY_URL, "token": "secret-rest-tok"},
                        }
                    ]
                },
            )
        raise AssertionError(f"Unexpected {request.url}")

    cli_p = GoogleColabProvider(
        repo, OWNER, account_id="acc-1", allocation_channel="colab_cli", google=_SpyGoogle(cli_cred=True), client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    rest_p = GoogleColabProvider(
        repo, OWNER, account_id="acc-1", allocation_channel="colab_rest", google=_SpyGoogle(cli_cred=True), client=httpx.Client(transport=httpx.MockTransport(handler))
    )
    try:
        cli_inv = cli_p.list_runtime_inventory()
        rest_inv = rest_p.list_runtime_inventory()
        assert len(cli_inv) == 1 and len(rest_inv) == 1
        assert cli_inv[0]["proxy_host_hash"] == PROXY_HASH
        assert rest_inv[0]["proxy_host_hash"] == PROXY_HASH
        # Zero leakage: raw URL and proxy token never appear in inventory dicts
        serialized = json.dumps([cli_inv, rest_inv])
        assert PROXY_URL not in serialized
        assert "secret-cli-tok" not in serialized
        assert "secret-rest-tok" not in serialized
    finally:
        cli_p.close()
        rest_p.close()


def test_ccu_reconcile_deduplicates_rest_runtime_visible_in_cli_assignments():
    active_rest_lease = {
        "id": "lease-rest-active",
        "account_id": "acc-1",
        "provider": "colab",
        "state": "active",
        "allocation_channel": "colab_rest",
        "allocation_confirmed": True,
        "runtime_id": "poc-3a9156a5a1fb",
        "owner_job_id": "job-1",
        "instance_id": "inst-1",
        "handle": {"runtime_name": "runtimes/poc-3a9156a5a1fb", "runtime_id": "poc-3a9156a5a1fb"},
        "proxy_host_hash": PROXY_HASH,
    }
    local_inv = ccu._build_local_inventory([active_rest_lease], [], "acc-1")
    assert PROXY_HASH in local_inv["active_proxy_host_hashes"]
    assert "runtimes/poc-3a9156a5a1fb" in local_inv["active_rest_names"]

    # Case A: Both REST and CLI tunnel inventories report the same live VM (as observed on bero)
    remote_both = [
        {
            "endpoint": "gpu-t4-s-usw123",
            "runtime_name": "runtimes/gpu-t4-s-usw123",
            "nbh": None,
            "runtime_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "proxy_host_hash": PROXY_HASH,
            "source": "colab_tunnel",
        },
        {
            "endpoint": "poc-3a9156a5a1fb",
            "runtime_name": "runtimes/poc-3a9156a5a1fb",
            "nbh": None,
            "runtime_spec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
            "proxy_host_hash": PROXY_HASH,
            "source": "colab_rest",
        },
    ]
    rec_both = ccu._reconcile_account_runtimes({"assignments": 1}, local_inv, remote_both)
    assert rec_both["untracked_count"] == 0
    assert rec_both["untracked_runtimes"] == []
    assert rec_both["historical_orphan_count"] == 0
    assert rec_both["external_count"] == 0

    # Case B: Only CLI tunnel inventory was returned -> still recognized as active Studio REST instance via proxy_host_hash
    rec_cli_only = ccu._reconcile_account_runtimes({"assignments": 1}, local_inv, [remote_both[0]])
    assert rec_cli_only["untracked_count"] == 0
    assert rec_cli_only["untracked_runtimes"] == []

    # Case C: Historical deleted REST lease left an orphan VM visible on both endpoints -> counted ONCE as historical_orphan
    hist_rest_lease = {**active_rest_lease, "state": "deleted"}
    hist_inv = ccu._build_local_inventory([hist_rest_lease], [], "acc-1")
    rec_hist = ccu._reconcile_account_runtimes({"assignments": 1}, hist_inv, remote_both)
    assert rec_hist["untracked_count"] == 1
    assert rec_hist["historical_orphan_count"] == 1
    assert rec_hist["external_count"] == 0
    assert rec_hist["untracked_runtimes"][0]["origin"] == "historical_orphan"
    assert rec_hist["untracked_runtimes"][0]["endpoint"] == "poc-3a9156a5a1fb"


def test_ccu_inspect_account_runtimes_merges_cli_and_healthy_rest(monkeypatch):
    repo = _MemRepo(cli_cred=True, rest_cred=True)
    probed_channels: list[str | None] = []

    class _FakeProvider:
        def __init__(self, _repo, _owner, *, account_id=None, allocation_channel=None, timeout=8.0):
            self.allocation_channel = allocation_channel
            probed_channels.append(allocation_channel)

        def list_runtime_inventory(self):
            if self.allocation_channel == "colab_rest":
                return [{"endpoint": "poc-1", "runtime_name": "runtimes/poc-1", "proxy_host_hash": PROXY_HASH, "source": "colab_rest"}]
            return [{"endpoint": "gpu-t4-s-1", "runtime_name": "runtimes/gpu-t4-s-1", "proxy_host_hash": PROXY_HASH, "source": "colab_tunnel"}]

        def close(self):
            pass

    monkeypatch.setattr("app.gpu.colab.GoogleColabProvider", _FakeProvider)
    rows = ccu.inspect_account_runtimes(repo, OWNER, "acc-1")
    assert probed_channels == [None, "colab_rest"]
    assert rows is not None and len(rows) == 2
    assert {r["source"] for r in rows} == {"colab_rest", "colab_tunnel"}


def test_external_adoption_hides_and_rejects_active_studio_rest_runtime(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("NATIVE_EXTERNAL_ADOPTION_ENABLED", "1")
    store = Store(f"sqlite:///{tmp_path / 'adopt.db'}")
    store.create_all()
    repo = Repository(store)

    acct = AccountService(repo, OWNER).create({"alias": "Pro Dual", "enabled": True, "allow_allocation": True})
    acc_id = acct["account_id"]
    repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "colab",
            "account_id": acc_id,
            "auth_channel": "colab_cli",
            "client_id": _CLI_PUBLIC_CLIENT_ID,
            "encrypted_access_token": encrypt_secret("cli-tok"),
            "encrypted_refresh_token": encrypt_secret("cli-rt"),
            "expires_at": 9999999999,
            "google_sub": "sub-dual-1",
            "revoked": False,
        },
    )
    repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "drive",
            "account_id": acc_id,
            "auth_channel": "web_oauth",
            "encrypted_access_token": encrypt_secret("drv-tok"),
            "encrypted_refresh_token": encrypt_secret("drv-rt"),
            "expires_at": 9999999999,
            "revoked": False,
        },
    )

    class _FakeAssignProvider:
        def _tunnel_assignments(self):
            return [
                {
                    "endpoint": "gpu-t4-s-usw999999",
                    "variant": 1,
                    "accelerator": "T4",
                    "machineShape": 0,
                    "runtimeProxyInfo": {"url": PROXY_URL, "token": "t", "tokenExpiresInSeconds": 3600},
                }
            ]

        @staticmethod
        def _assignment_spec(row):
            return {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}

    # Before REST lease exists, external assignment is visible & eligible
    before = native_external_adoption.discover_external_runtimes(
        repo,
        OWNER,
        acc_id,
        provider_factory=lambda _repo, _owner, _acc, **_kw: _FakeAssignProvider(),
    )
    assert len(before["items"]) == 1
    assert before["items"][0]["eligible"] is True

    # Seed an active Studio REST lease (no tunnel_endpoint, different runtime_id, same proxy_host_hash)
    repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": acc_id,
            "allocation_channel": "colab_rest",
            "allocation_confirmed": True,
            "state": "active",
            "runtime_id": "poc-3a9156a5a1fb",
            "request_id": str(uuid.uuid4()),
            "owner_job_id": "job-rest-active",
            "handle": {"runtime_name": "runtimes/poc-3a9156a5a1fb", "runtime_id": "poc-3a9156a5a1fb"},
            "proxy_url": PROXY_URL,
            "proxy_host_hash": PROXY_HASH,
        },
    )

    discovered = native_external_adoption.discover_external_runtimes(
        repo,
        OWNER,
        acc_id,
        provider_factory=lambda _repo, _owner, _acc, **_kw: _FakeAssignProvider(),
    )
    # Must be hidden because proxy_host_hash matches the active Studio REST lease!
    assert discovered["items"] == []


def test_rest_reclaim_inspect_is_readonly_and_does_not_stale_scheduler_inspection(tmp_path):
    """Regression: _inspect_runtime passes inspection_lease_id and checks lease.version in
    apply_runtime_inspection(); REST inspect() MUST NOT bump lease.version during reclaim_check,
    otherwise normal stop cleanup stalls forever on observation='stale'.
    """
    from app.gpu.scheduler import Scheduler

    store = Store(f"sqlite:///{tmp_path / 'rest_reclaim.db'}")
    store.create_all()
    repo = Repository(store)
    acc = AccountService(repo, OWNER).create({"alias": "rest-stop-acct"})
    acc_id = acc["account_id"]
    repo.create(
        "credentials",
        OWNER,
        {
            "provider": "google",
            "purpose": "colab_rest",
            "account_id": acc_id,
            "auth_channel": "web_oauth",
            "client_id": "123456-web.apps.googleusercontent.com",
            "encrypted_access_token": encrypt_secret("tok-rest"),
            "encrypted_refresh_token": encrypt_secret("rt-rest"),
            "expires_at": 9999999999,
            "revoked": False,
        },
    )
    req_id = str(uuid.uuid4())
    future_ts = time.time() + 3600
    expire_iso = time.strftime("%Y-%m-%dT%H:%M:%S.123456789Z", time.gmtime(future_ts))

    inst = repo.create(
        "instances",
        OWNER,
        {
            "provider": "colab",
            "account_id": acc_id,
            "instance_pool": "native",
            "allocation_channel": "colab_rest",
            "state": "releasing",
            "manual_stop_requested": True,
            "runtime_id": "rt-stop-1",
        },
    )
    job = repo.create(
        "jobs",
        OWNER,
        {
            "provider": "colab",
            "account_id": acc_id,
            "allocation_channel": "colab_rest",
            "instance_id": inst["id"],
            "state": "cleaning_up",
        },
    )
    lease = repo.create(
        "leases",
        OWNER,
        {
            "provider": "colab",
            "account_id": acc_id,
            "instance_id": inst["id"],
            "allocation_channel": "colab_rest",
            "allocation_confirmed": True,
            "operation_done": True,
            "operation_name": "operations/op-stop-1",
            "state": "active",
            "runtime_id": "rt-stop-1",
            "request_id": req_id,
            "owner_job_id": job["id"],
            "proxy_url": PROXY_URL,
            "proxy_host_hash": PROXY_HASH,
            "encrypted_proxy_token": encrypt_secret("rest-tok-cached"),
            "proxy_token_expires_at": future_ts - 60,
            "handle": {
                "runtime_name": "runtimes/rt-stop-1",
                "runtime_id": "rt-stop-1",
                "operation_name": "operations/op-stop-1",
                "request_id": req_id,
                "owner_id": OWNER,
                "owner_job_id": job["id"],
            },
        },
    )
    repo.update("instances", inst["id"], {"lease_id": lease["id"], "current_job_id": job["id"]}, OWNER)
    repo.update("jobs", job["id"], {"lease_id": lease["id"]}, OWNER)

    seen_paths: list[str] = []
    seen_channels: list[str | None] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(request.url.path)
        if request.url.path == "/v1beta/runtimes/rt-stop-1":
            return httpx.Response(
                200,
                json={
                    "name": "runtimes/rt-stop-1",
                    "runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"},
                    "connectionInfo": {
                        "url": PROXY_URL,
                        "token": "rest-tok-fresh-from-get",
                        "expireTime": expire_iso,
                    },
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    transport = httpx.MockTransport(handler)
    before_lease = repo.get("leases", lease["id"], OWNER)
    before_version = int(before_lease.get("version") or 0)

    google = _SpyGoogle(cli_cred=True)

    def fake_provider_factory(job_dict):
        seen_channels.append(job_dict.get("allocation_channel"))
        return GoogleColabProvider(
            repo,
            OWNER,
            account_id=acc_id,
            allocation_channel=job_dict.get("allocation_channel"),
            google=google,
            client=httpx.Client(transport=transport),
        )

    sched = Scheduler(repo.store, config=GpuConfig(enabled=True, real_enabled=True), provider_factory=fake_provider_factory)
    obs = sched._inspect_runtime(before_lease, None)
    assert obs == "present"
    assert seen_channels == ["colab_rest"]
    assert seen_paths == ["/v1beta/runtimes/rt-stop-1"]

    after_lease = repo.get("leases", lease["id"], OWNER)
    # Only apply_runtime_inspection() should have incremented lease.version (+1), recording provider_runtime_check
    assert int(after_lease.get("version") or 0) == before_version + 1
    assert (after_lease.get("provider_runtime_check") or {}).get("status") == "present"
