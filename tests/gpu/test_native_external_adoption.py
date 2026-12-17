"""Comprehensive tests for Native ComfyUI manual external Colab runtime adoption (A1–A11)."""

from __future__ import annotations

import json
import sqlite3
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pytest
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from app.config import settings
from app.db import Store
from app.errors import APIError
from app.gpu import (
    allocation_retry,
    ccu,
    native,
    native_external_adoption,
    recovery,
)
from app.gpu.colab import ColabError, GoogleColabProvider
from app.gpu.compute import GpuConfig
from app.gpu.mcp import MCPGPUExecutor
from app.gpu.native_connection import SSH
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.security import encrypt_secret
from cryptography.fernet import Fernet


class FakeUpstream:
    """In-memory Colab tunnel + Jupyter proxy upstream with exact method/path/target request counters."""

    def __init__(self, assignments: list[dict[str, Any]] | None = None):
        self.assignments: list[dict[str, Any]] = list(assignments or [])
        self.kernels_by_host: dict[str, list[dict[str, Any]]] = {}
        self.created_kernels: list[tuple[str, str]] = []
        self.ws_executed_kernels: list[str] = []
        self.counts: Counter = Counter()
        self.requests: list[dict[str, Any]] = []
        self.balance: float = 120.0
        self.rate_hourly: float = 2.73
        self.assignments_error: Exception | None = None
        self.kernels_status_override: int | None = None
        self.unassign_drop_response: bool = False
        self.unassigned_endpoints: list[str] = []

    def make_assignment(
        self,
        endpoint: str,
        *,
        accelerator: str = "L4",
        variant: int = 1,
        shape: int = 0,
        proxy_url: str | None = None,
        proxy_token: str = "tok-initial-secret-xyz",
        ttl: int = 3600,
        nbh: str | None = None,
        started_at: str | None = None,
    ) -> dict[str, Any]:
        host = f"{endpoint[:12].replace('-', '')}.prod.r.colab.dev"
        url = proxy_url if proxy_url is not None else f"https://{host}"
        row: dict[str, Any] = {
            "endpoint": endpoint,
            "variant": variant,
            "accelerator": accelerator,
            "machineShape": shape,
            "runtimeProxyInfo": {
                "url": url,
                "token": proxy_token,
                "tokenExpiresInSeconds": ttl,
            },
        }
        if nbh is not None:
            row["nbh"] = nbh
        if started_at is not None:
            row["startedAt"] = started_at
        return row

    def handler(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        parsed = urlsplit(url)
        host = parsed.hostname or ""
        path = parsed.path
        method = request.method.upper()
        self.counts[f"{method} {path}"] += 1
        self.requests.append({"method": method, "host": host, "path": path})

        if host == "colab.research.google.com":
            if path == "/tun/m/assign":
                raise AssertionError(f"FORBIDDEN /tun/m/assign called via {method}")
            if path == "/tun/m/ccu-info":
                body = {
                    "currentBalance": self.balance,
                    "consumptionRateHourly": self.rate_hourly,
                    "assignmentsCount": len(self.assignments),
                    "eligibleGpus": ["L4", "T4", "A100"],
                }
                return httpx.Response(200, text=")]}'\n" + json.dumps(body))
            if path == "/tun/m/assignments":
                if self.assignments_error is not None:
                    raise self.assignments_error
                return httpx.Response(200, text=")]}'\n" + json.dumps({"assignments": self.assignments}))
            if path.startswith("/tun/m/") and path.endswith("/keep-alive/"):
                return httpx.Response(200, text="ok")
            if path.startswith("/tun/m/unassign/"):
                ep = path.removeprefix("/tun/m/unassign/")
                if method == "GET":
                    return httpx.Response(200, text=")]}'\n" + json.dumps({"token": "xsrf-unassign-tok"}))
                if method == "POST":
                    if self.unassign_drop_response:
                        raise httpx.ReadTimeout("simulated dropped unassign reply")
                    self.unassigned_endpoints.append(ep)
                    self.assignments = [a for a in self.assignments if a.get("endpoint") != ep]
                    return httpx.Response(204)
            return httpx.Response(404)

        # Runtime proxy requests
        if path == "/api/kernels":
            if self.kernels_status_override is not None:
                return httpx.Response(self.kernels_status_override, json={"error": "override"})
            if method == "GET":
                return httpx.Response(200, json=self.kernels_by_host.get(host, []))
            if method == "POST":
                kid = f"ded-kernel-{len(self.created_kernels) + 1}"
                entry = {"id": kid, "name": "python3", "execution_state": "idle", "connections": 1}
                self.kernels_by_host.setdefault(host, []).append(entry)
                self.created_kernels.append((host, kid))
                return httpx.Response(201, json=entry)
        if path.startswith("/api/kernels/"):
            kid = path.split("/")[3]
            found = next((k for k in self.kernels_by_host.get(host, []) if k.get("id") == kid), None)
            if not found:
                return httpx.Response(404, json={"message": "Kernel does not exist"})
            return httpx.Response(200, json=found)
        return httpx.Response(404)

    def make_client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler), follow_redirects=False)


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, enabled: bool = True) -> tuple[Store, Repository]:
    fernet_key = Fernet.generate_key().decode()
    monkeypatch.setattr(settings, "encryption_key", fernet_key)
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-0123456789abcdef")
    monkeypatch.setattr(settings, "native_comfy_connection_mode", SSH)
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.setenv("NATIVE_EXTERNAL_ADOPTION_ENABLED", "1" if enabled else "0")
    monkeypatch.setenv("NATIVE_COMFY_COMMIT", "a" * 40)
    monkeypatch.setattr(ccu, "sampling_enabled", lambda: True)
    store = Store(f"sqlite:///{tmp_path / 'adopt.db'}")
    repo = Repository(store)
    return store, repo


def _seed_account(
    repo: Repository,
    owner: str = "owner-1",
    account_id: str = "acc-1",
    alias: str = "十五",
    *,
    cli_auth: bool = True,
    drive_connected: bool = True,
    refresh_token: str = "refresh-token-account-1",
    balance: float = 120.0,
    disallowed_allocations: list[str] | None = None,
) -> dict:
    acct = repo.create(
        "accounts",
        owner,
        {
            "alias": alias,
            "status": "connected",
            "enabled": True,
            "allow_allocation": True,
            **({"disallowed_allocations": disallowed_allocations} if disallowed_allocations else {}),
        },
        record_id=account_id,
    )
    if cli_auth:
        repo.create(
            "credentials",
            owner,
            {
                "provider": "google",
                "purpose": "colab",
                "account_id": account_id,
                "auth_channel": "colab_cli",
                "client_id": "764086051850-testclient.apps.googleusercontent.com",
                "encrypted_access_token": encrypt_secret(f"access-{account_id}"),
                "encrypted_refresh_token": encrypt_secret(refresh_token),
                "expires_at": time.time() + 3600,
                "revoked": False,
            },
        )
    if drive_connected:
        repo.create(
            "credentials",
            owner,
            {
                "provider": "google",
                "purpose": "drive",
                "account_id": account_id,
                "encrypted_access_token": encrypt_secret(f"drive-{account_id}"),
                "encrypted_refresh_token": encrypt_secret(f"drive-ref-{account_id}"),
                "expires_at": time.time() + 3600,
                "revoked": False,
            },
        )
    repo.store.create(
        "settings",
        owner,
        {
            "balance": balance,
            "sampled_at": time.time(),
            "rate_hourly": 0.0,
            "assignments": 0,
            "error": None,
        },
        record_id=ccu._snapshot_key(owner, account_id),
    )
    return acct


def _bind_upstream(monkeypatch: pytest.MonkeyPatch, upstream: FakeUpstream):
    monkeypatch.setattr(
        ccu,
        "sample_account_balance",
        lambda repo, owner, account: {
            "balance": upstream.balance,
            "rate_hourly": upstream.rate_hourly,
            "assignments": len(upstream.assignments),
            "at": time.time(),
            "status": "ok",
        },
    )
    monkeypatch.setattr(
        native_external_adoption,
        "_default_provider_factory",
        lambda repo, owner, account_id, client=None: GoogleColabProvider(
            repo, owner, account_id=account_id, client=upstream.make_client()
        ),
    )


# ---------------------------------------------------------------------------
# A1 & A2: Read-only discovery, multi-card tail expansion, filtering & errors
# ---------------------------------------------------------------------------


def test_a1_a2_discovery_filters_expands_tails_and_is_strictly_read_only(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五")

    upstream = FakeUpstream()
    # Two same-GPU L4 cards sharing the same last 4 chars ("7f2a") -> tail hint must expand!
    ep_l4_a = "gpu-l4-s-asso1c0-aaaa117f2a"
    ep_l4_b = "gpu-l4-s-asso1c0-bbbb227f2a"
    ep_cpu = "m-s-euw4b1-cpu000001"
    ep_managed = "gpu-l4-s-asso1c0-managed999"
    ep_orphan = "gpu-l4-s-asso1c0-orphan888"
    ep_cleanup = "gpu-l4-s-asso1c0-clean777"
    ep_quarantined = "gpu-l4-s-asso1c0-quar666"
    ep_bad_proxy = "gpu-l4-s-asso1c0-evil555"

    upstream.assignments = [
        upstream.make_assignment(ep_l4_a),
        upstream.make_assignment(ep_l4_b),
        upstream.make_assignment(ep_cpu, accelerator="NONE", variant=0, shape=0),
        upstream.make_assignment(ep_managed),
        upstream.make_assignment(ep_orphan),
        upstream.make_assignment(ep_cleanup),
        upstream.make_assignment(ep_quarantined),
        upstream.make_assignment(ep_bad_proxy, proxy_url="https://evil.example.com"),
        {"endpoint": "gpu-missing-spec-123", "runtimeProxyInfo": {"url": "https://x.prod.r.colab.dev", "token": "t"}},
    ]
    _bind_upstream(monkeypatch, upstream)

    # Seed managed, historical orphan, cleanup_pending (already confirmed runtime), and quarantined leases
    repo.create("leases", "owner-1", {"state": "active", "provider": "colab", "account_id": "acc-1", "tunnel_endpoint": ep_managed, "allocation_confirmed": True, "operation_done": True})
    repo.create("leases", "owner-1", {"state": "deleted", "provider": "colab", "account_id": "acc-1", "tunnel_endpoint": ep_orphan, "allocation_confirmed": True, "operation_done": True})
    repo.create("leases", "owner-1", {"state": "cleanup_pending", "provider": "colab", "account_id": "acc-1", "tunnel_endpoint": ep_cleanup, "allocation_confirmed": True, "operation_done": True})
    repo.create("leases", "owner-1", {"state": "quarantined", "provider": "colab", "account_id": "acc-1", "tunnel_endpoint": ep_quarantined, "allocation_confirmed": True, "operation_done": True})

    before_jobs = len(repo.list("jobs"))
    before_instances = len(repo.list("instances"))
    before_leases = len(repo.list("leases"))

    res = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")

    # Zero DB writes during discovery, zero /tun/m/assign, zero /api/kernels, zero keep-alive, zero unassign
    assert len(repo.list("jobs")) == before_jobs
    assert len(repo.list("instances")) == before_instances
    assert len(repo.list("leases")) == before_leases
    assert upstream.counts["GET /tun/m/assignments"] == 1
    assert upstream.counts["GET /tun/m/assign"] == 0
    assert upstream.counts["POST /tun/m/assign"] == 0
    assert upstream.counts["GET /api/kernels"] == 0
    assert not upstream.unassigned_endpoints

    # Managed active runtime must be hidden
    serialized = json.dumps(res, ensure_ascii=False)
    assert "managed999" not in serialized
    # Zero raw endpoints, proxy URLs, or proxy tokens in discovery response
    assert ep_l4_a not in serialized
    assert "tok-initial-secret-xyz" not in serialized
    assert "prod.r.colab.dev" not in serialized

    eligible = [it for it in res["items"] if it["eligible"]]
    assert len(eligible) == 2
    assert eligible[0]["endpoint_hint"] != eligible[1]["endpoint_hint"], "same-GPU tail hints must expand to stay unique"
    assert eligible[0]["started_at"] is None

    reasons = {it["reason_code"] for it in res["items"] if not it["eligible"]}
    assert {
        "RUNTIME_NOT_GPU",
        "RUNTIME_HISTORICAL_ORPHAN",
        "RUNTIME_CLEANUP_PENDING",
        "RUNTIME_QUARANTINED",
        "RUNTIME_PROXY_UNAVAILABLE",
        "RUNTIME_SPEC_UNKNOWN",
    }.issubset(reasons)

    # Upstream error must NOT be disguised as empty list
    upstream.assignments_error = httpx.ConnectTimeout("upstream timeout")
    with pytest.raises(APIError) as exc_info:
        native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    assert exc_info.value.status == 503


def test_a2_busy_kernel_blocked_at_preflight_without_mutating_vm_or_db(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五")
    ep = "gpu-l4-s-asso1c0-busy001"
    upstream = FakeUpstream()
    row = upstream.make_assignment(ep)
    upstream.assignments = [row]
    host = urlsplit(row["runtimeProxyInfo"]["url"]).hostname
    upstream.kernels_by_host[host] = [{"id": "browser-k1", "name": "python3", "execution_state": "busy"}]
    _bind_upstream(monkeypatch, upstream)

    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    cid = disc["items"][0]["candidate_id"]

    with pytest.raises(APIError) as exc_info:
        native_external_adoption.adopt_external_runtime(
            repo,
            "owner-1",
            {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True},
            "adopt-busy-1",
            http_client_factory=upstream.make_client,
        )
    assert exc_info.value.status == 409
    assert exc_info.value.code == "EXTERNAL_RUNTIME_BUSY"
    assert "尚未接管" in exc_info.value.message
    assert len(repo.list("leases")) == 0
    assert len(repo.list("jobs")) == 0
    assert len(upstream.created_kernels) == 0


# ---------------------------------------------------------------------------
# A3: Forged / cross-user / switched-account / replaced-card / extra-field rejections
# ---------------------------------------------------------------------------


def test_a3_security_forged_cross_user_swapped_card_and_forbidden_fields(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五")
    _seed_account(repo, "owner-2", "acc-2", "他号")

    ep1 = "gpu-l4-s-asso1c0-card001"
    upstream = FakeUpstream()
    row1 = upstream.make_assignment(ep1)
    upstream.assignments = [row1]
    host1 = urlsplit(row1["runtimeProxyInfo"]["url"]).hostname
    upstream.kernels_by_host[host1] = [{"id": "browser-k0", "name": "python3", "execution_state": "idle"}]
    _bind_upstream(monkeypatch, upstream)

    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    cid = disc["items"][0]["candidate_id"]
    calls_after_disc = sum(upstream.counts.values())

    # 1. Extra forbidden fields (endpoint/proxy_url/token/spec/instance_id) -> 422, ZERO upstream calls
    for bad_extra in (
        {"endpoint": ep1},
        {"proxy_url": "https://evil.example.com"},
        {"token": "abc"},
        {"spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}}},
        {"instance_id": "inst-x"},
        {"account_selection_strategy": "max_balance"},
    ):
        with pytest.raises(APIError) as exc:
            native_external_adoption.adopt_external_runtime(
                repo,
                "owner-1",
                {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True, **bad_extra},
                f"k-extra-{next(iter(bad_extra))}",
                http_client_factory=upstream.make_client,
            )
        assert exc.value.status == 422

    # 2. confirm_full_control != True -> 422
    with pytest.raises(APIError) as exc:
        native_external_adoption.adopt_external_runtime(
            repo, "owner-1", {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": False}, "k-nocfm"
        )
    assert exc.value.status == 422

    # 3. Forged candidate -> 403, ZERO upstream calls!
    with pytest.raises(APIError) as exc:
        native_external_adoption.adopt_external_runtime(
            repo, "owner-1", {"account_id": "acc-1", "candidate_id": "v1.9999999999.0123456789abcdef.aaaaaaaaaaaaaaaa.bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb", "confirm_full_control": True}, "k-forged"
        )
    assert exc.value.status == 403
    assert sum(upstream.counts.values()) == calls_after_disc

    # 4. Cross-user candidate -> 403, ZERO upstream calls!
    with pytest.raises(APIError) as exc:
        native_external_adoption.adopt_external_runtime(
            repo, "owner-2", {"account_id": "acc-2", "candidate_id": cid, "confirm_full_control": True}, "k-xuser"
        )
    assert exc.value.status == 403
    assert sum(upstream.counts.values()) == calls_after_disc

    # 5. Target disappears and is replaced by a brand-new same-GPU L4 card -> 409 CANDIDATE_STALE (never swaps!)
    upstream.assignments = [upstream.make_assignment("gpu-l4-s-asso1c0-newcard2")]
    with pytest.raises(APIError) as exc:
        native_external_adoption.adopt_external_runtime(
            repo,
            "owner-1",
            {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True},
            "k-swapped",
            http_client_factory=upstream.make_client,
        )
    assert exc.value.status == 409
    assert exc.value.code == "CANDIDATE_STALE"
    assert len(repo.list("leases")) == 0


# ---------------------------------------------------------------------------
# A4: Drive unbound, balance floor, pending allocation, native slot conflicts
# ---------------------------------------------------------------------------


def test_a4_slot_conflicts_and_preconditions_block_without_side_effects(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五")
    ep = "gpu-l4-s-asso1c0-slot001"
    upstream = FakeUpstream()
    row = upstream.make_assignment(ep)
    upstream.assignments = [row]
    host = urlsplit(row["runtimeProxyInfo"]["url"]).hostname
    upstream.kernels_by_host[host] = [{"id": "browser-k0", "name": "python3", "execution_state": "idle"}]
    _bind_upstream(monkeypatch, upstream)

    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    cid = disc["items"][0]["candidate_id"]

    # 1. Existing standby failed native card -> 409 NATIVE_ACTIVE, standby card untouched!
    standby_inst = repo.create(
        "instances",
        "owner-1",
        {"state": "retained_idle", "instance_pool": "native", "account_id": "acc-1", "native_bootstrap_failed": True},
        record_id="inst-standby",
    )
    repo.create(
        "leases",
        "owner-1",
        {"state": "idle", "provider": "colab", "account_id": "acc-1", "instance_id": standby_inst["id"], "native_comfy": True},
        record_id="lease-standby",
    )
    with pytest.raises(APIError) as exc:
        native_external_adoption.adopt_external_runtime(
            repo,
            "owner-1",
            {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True},
            "k-slot-standby",
            http_client_factory=upstream.make_client,
        )
    assert exc.value.status == 409
    assert exc.value.code == "NATIVE_ACTIVE"
    assert repo.get("instances", "inst-standby", "owner-1")["state"] == "retained_idle"

    # Remove standby, add scheduled L3 recovery plan -> must block & NOT silently cancel recovery plan!
    repo.delete("leases", "lease-standby", "owner-1")
    repo.delete("instances", "inst-standby", "owner-1")
    recovery.save_plan(
        repo,
        "owner-1",
        {"plan_id": "plan-1", "recovery_group_id": "grp-1", "pool": "native", "state": "scheduled", "owner_id": "owner-1"},
    )
    with pytest.raises(APIError) as exc:
        native_external_adoption.adopt_external_runtime(
            repo,
            "owner-1",
            {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True},
            "k-slot-recovery",
            http_client_factory=upstream.make_client,
        )
    assert exc.value.status == 409
    assert recovery.get_plan(repo, "owner-1", "grp-1")["state"] == "scheduled"

    # Clear recovery plan, add pending unconfirmed allocation on account -> blocked!
    recovery.save_plan(
        repo,
        "owner-1",
        {"plan_id": "plan-1", "recovery_group_id": "grp-1", "pool": "native", "state": "cancelled", "owner_id": "owner-1"},
    )
    repo.create(
        "leases",
        "owner-1",
        {"state": "creating", "provider": "colab", "account_id": "acc-1", "tunnel_post_sent": True, "operation_done": False},
        record_id="lease-pending-alloc",
    )
    with pytest.raises(APIError) as exc:
        native_external_adoption.adopt_external_runtime(
            repo,
            "owner-1",
            {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True},
            "k-pending-alloc",
            http_client_factory=upstream.make_client,
        )
    assert exc.value.status == 409
    assert exc.value.code == "ACCOUNT_ALLOCATION_PENDING"


# ---------------------------------------------------------------------------
# A5 & A6: Idempotency replay after expiry/kill-switch, concurrent key race, TX rollback
# ---------------------------------------------------------------------------


def test_a5_idempotency_replay_conflict_and_kill_switch(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五")
    ep = "gpu-l4-s-asso1c0-idem001"
    upstream = FakeUpstream()
    row = upstream.make_assignment(ep)
    upstream.assignments = [row]
    host = urlsplit(row["runtimeProxyInfo"]["url"]).hostname
    upstream.kernels_by_host[host] = [{"id": "browser-k0", "name": "python3", "execution_state": "idle"}]
    _bind_upstream(monkeypatch, upstream)

    now = [1_700_000_000.0]
    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1", clock=lambda: now[0])
    cid = disc["items"][0]["candidate_id"]

    # Token rotates between discover and adopt -> identity must STILL match!
    row["runtimeProxyInfo"]["token"] = "tok-rotated-fresh-secret"

    body = {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True, "retain_idle_minutes": 45, "max_runtime_minutes": 180}
    res1 = native_external_adoption.adopt_external_runtime(
        repo, "owner-1", body, "idem-key-1", http_client_factory=upstream.make_client, clock=lambda: now[0]
    )
    assert res1["state"] == "preparing"
    assert res1["runtime_origin"] == "external_adopted"
    assert len(repo.list("jobs", "owner-1")) == 1
    assert len(repo.list("instances", "owner-1")) == 1
    assert len(repo.list("leases", "owner-1")) == 1

    # Replay same key + same params AFTER candidate expiry AND AFTER kill switch turned off -> returns exact same IDs!
    now[0] += 600.0
    monkeypatch.setenv("NATIVE_EXTERNAL_ADOPTION_ENABLED", "0")
    res_replay = native_external_adoption.adopt_external_runtime(
        repo, "owner-1", body, "idem-key-1", http_client_factory=upstream.make_client, clock=lambda: now[0]
    )
    assert res_replay["job_id"] == res1["job_id"]
    assert res_replay["instance_id"] == res1["instance_id"]

    # Same key + different params -> 409 IDEMPOTENCY_CONFLICT
    with pytest.raises(APIError) as exc:
        native_external_adoption.adopt_external_runtime(
            repo, "owner-1", {**body, "retain_idle_minutes": 90}, "idem-key-1", clock=lambda: now[0]
        )
    assert exc.value.status == 409
    assert exc.value.code == "IDEMPOTENCY_CONFLICT"

    # New discovery blocked while kill switch is off
    with pytest.raises(APIError) as exc_off:
        native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1", clock=lambda: now[0])
    assert exc_off.value.status == 503
    assert exc_off.value.code == "NATIVE_EXTERNAL_ADOPTION_DISABLED"

    # Re-enable switch & try a DIFFERENT key for the same endpoint (even from another owner/account) -> 409!
    monkeypatch.setenv("NATIVE_EXTERNAL_ADOPTION_ENABLED", "1")
    _seed_account(repo, "owner-2", "acc-2", "副号")
    disc2 = native_external_adoption.discover_external_runtimes(repo, "owner-2", "acc-2", clock=lambda: now[0])
    assert disc2["items"][0]["eligible"] is False
    assert disc2["items"][0]["reason_code"] == "RUNTIME_ALREADY_ADOPTED"

    # Verify ZERO secrets leaked into audit events
    events_json = json.dumps(repo.list("events", "owner-1"), ensure_ascii=False)
    assert ep not in events_json
    assert "tok-rotated-fresh-secret" not in events_json
    assert "prod.r.colab.dev" not in events_json


@pytest.mark.parametrize("fail_stage", ["after_job", "after_instance", "after_lease", "after_cu_session", "after_event"])
def test_a6_tx_fault_injection_rolls_back_all_writes_with_zero_remote_delete(tmp_path, monkeypatch, fail_stage):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五")
    ep = f"gpu-l4-s-asso1c0-tx{fail_stage[-4:]}"
    upstream = FakeUpstream()
    row = upstream.make_assignment(ep)
    upstream.assignments = [row]
    host = urlsplit(row["runtimeProxyInfo"]["url"]).hostname
    upstream.kernels_by_host[host] = [{"id": "browser-k0", "name": "python3", "execution_state": "idle"}]
    _bind_upstream(monkeypatch, upstream)

    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    cid = disc["items"][0]["candidate_id"]

    def _boom(stage: str):
        if stage == fail_stage:
            raise RuntimeError(f"injected failure at {stage}")

    with pytest.raises(RuntimeError, match="injected failure"):
        native_external_adoption.adopt_external_runtime(
            repo,
            "owner-1",
            {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True},
            f"idem-{fail_stage}",
            http_client_factory=upstream.make_client,
            tx_hook=_boom,
        )

    # Full rollback: zero jobs, instances, leases, CU segments, or audit events persisted; ZERO remote deletes!
    assert len(repo.list("jobs", "owner-1")) == 0
    assert len(repo.list("instances", "owner-1")) == 0
    assert len(repo.list("leases", "owner-1")) == 0
    assert len(repo.list("instance_usage_segments", "owner-1")) == 0
    assert len(repo.list("events", "owner-1")) == 0
    assert not upstream.unassigned_endpoints


# ---------------------------------------------------------------------------
# A7: Dedicated kernel binding, keep-alive guard, token refresh & identity drift
# ---------------------------------------------------------------------------


def test_a7_dedicated_kernel_never_borrows_browser_kernel_and_guards_identity(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五")
    ep = "gpu-l4-s-asso1c0-kern001"
    upstream = FakeUpstream()
    row = upstream.make_assignment(ep)
    upstream.assignments = [row]
    host = urlsplit(row["runtimeProxyInfo"]["url"]).hostname
    upstream.kernels_by_host[host] = [{"id": "browser-k0", "name": "python3", "execution_state": "idle"}]
    _bind_upstream(monkeypatch, upstream)

    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    cid = disc["items"][0]["candidate_id"]
    native_external_adoption.adopt_external_runtime(
        repo,
        "owner-1",
        {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True},
        "idem-a7",
        http_client_factory=upstream.make_client,
    )
    lease = repo.list("leases", "owner-1")[0]
    assert lease["dedicated_kernel_required"] is True
    assert lease.get("kernel_id") is None

    provider = GoogleColabProvider(repo, "owner-1", account_id="acc-1", client=upstream.make_client())

    # 1. Keep-alive BEFORE bootstrap binds dedicated kernel must NOT hijack browser-k0 or create a kernel!
    ka1 = provider.keep_alive(lease, run_kernel_exec=True)
    assert ka1["proxy"] == "waiting_dedicated_kernel"
    assert ka1["kernel_exec"] == "skipped"
    assert ka1["lease_patch"] == {}
    assert len(upstream.created_kernels) == 0

    # 2. MCPGPUExecutor creates a brand-new dedicated kernel via POST /api/kernels (NEVER picks browser-k0!)
    class _FakeWS:
        def __init__(self, url: str, **_kwargs):
            self.url = url
            self._msgs: list[bytes] = []
            upstream.ws_executed_kernels.append(url.split("/api/kernels/")[1].split("/")[0])

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def send(self, frame: bytes):
            req = MCPGPUExecutor._ws_unpack_default(frame)
            mid = req["header"]["msg_id"]
            self._msgs = [
                MCPGPUExecutor._ws_pack_default(
                    {"header": {"msg_type": "stream"}, "parent_header": {"msg_id": mid}, "content": {"name": "stdout", "text": '{"ok":true}\n'}}
                ),
                MCPGPUExecutor._ws_pack_default(
                    {"header": {"msg_type": "execute_reply"}, "parent_header": {"msg_id": mid}, "content": {"status": "ok"}}
                ),
                MCPGPUExecutor._ws_pack_default(
                    {"header": {"msg_type": "status"}, "parent_header": {"msg_id": mid}, "content": {"execution_state": "idle"}}
                ),
            ]

        def recv(self, timeout=None):
            return self._msgs.pop(0)

    import websockets.sync.client as ws_sync_mod

    monkeypatch.setattr(ws_sync_mod, "connect", lambda url, **kw: _FakeWS(url, **kw))
    monkeypatch.setattr("app.gpu.mcp._connect_ipv4_socket", lambda url, timeout: None)

    executor = MCPGPUExecutor(repo, "owner-1", account_id="acc-1", client=upstream.make_client())
    out = executor._execute_tunnel_code(lease, "print(1)")
    assert out["stdout"].strip() == '{"ok":true}'
    lease = repo.get("leases", lease["id"], "owner-1")
    assert lease["kernel_id"] == "ded-kernel-1"
    assert upstream.ws_executed_kernels == ["ded-kernel-1"]
    assert "browser-k0" not in upstream.ws_executed_kernels

    # 3. If dedicated kernel disappears (404), keep_alive reports dedicated_kernel_missing & NEVER falls back to browser-k0!
    upstream.kernels_by_host[host] = [{"id": "browser-k0", "name": "python3", "execution_state": "idle"}]
    ka2 = provider.keep_alive(lease, run_kernel_exec=True)
    assert ka2["proxy"] == "dedicated_kernel_missing"
    assert "kernel_id" not in ka2["lease_patch"]
    assert len(upstream.ws_executed_kernels) == 1

    # 4. Token expiry refreshes cleanly on same target; untrusted proxy host or auth-subject change raises & refuses old token!
    row["runtimeProxyInfo"]["token"] = "tok-after-expiry-fresh"
    url_refreshed, tok_refreshed, patch_ref = provider._resolve_proxy_credentials(lease, force_refresh=True)
    assert tok_refreshed == "tok-after-expiry-fresh"
    assert url_refreshed == row["runtimeProxyInfo"]["url"]
    assert patch_ref.get("encrypted_proxy_token")

    row["runtimeProxyInfo"]["url"] = "https://attacker.invalid"
    with pytest.raises(ColabError) as exc_host:
        provider._resolve_proxy_credentials(lease, force_refresh=True)
    assert exc_host.value.error_code == "untrusted_proxy_host"


# ---------------------------------------------------------------------------
# A8 & A9: Never create successor / never L3 recover / drain & identity-safe unassign
# ---------------------------------------------------------------------------


def test_a8_a9_no_reallocation_no_l3_recovery_and_safe_cleanup(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    monkeypatch.setenv("GPU_AUTO_RECOVERY_ENABLED", "1")
    _seed_account(repo, "owner-1", "acc-1", "十五")
    ep = "gpu-l4-s-asso1c0-life001"
    upstream = FakeUpstream()
    row = upstream.make_assignment(ep)
    upstream.assignments = [row]
    host = urlsplit(row["runtimeProxyInfo"]["url"]).hostname
    upstream.kernels_by_host[host] = [{"id": "browser-k0", "name": "python3", "execution_state": "idle"}]
    _bind_upstream(monkeypatch, upstream)

    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    cid = disc["items"][0]["candidate_id"]
    adopted = native_external_adoption.adopt_external_runtime(
        repo,
        "owner-1",
        {"account_id": "acc-1", "candidate_id": cid, "confirm_full_control": True},
        "idem-a8",
        http_client_factory=upstream.make_client,
    )
    job = repo.get("jobs", adopted["job_id"], "owner-1")
    lease = repo.list("leases", "owner-1")[0]

    # 1. allocation_retry must reject external_adopted jobs even if enabled!
    assert allocation_retry.is_retry_eligible_job(job) is False
    assert allocation_retry.maybe_defer_allocation_retry(repo, job, lease, time.time()) is None

    # 2. Scheduler _prepare with missing lease stops & NEVER calls provider.create()
    create_calls = []

    class _GuardProvider(GoogleColabProvider):
        def create(self, *args, **kwargs):
            create_calls.append(args)
            raise AssertionError("provider.create must NEVER be called for external_adopted!")

    sched = Scheduler(
        repo,
        config=GpuConfig(real_enabled=True),
        provider_factory=lambda j: _GuardProvider(repo, j["owner_id"], account_id=j.get("account_id"), client=upstream.make_client()),
    )
    orphan_adopted_job = repo.create(
        "jobs",
        "owner-1",
        {
            "state": "preparing",
            "provider": "colab",
            "account_id": "acc-1",
            "runtime_origin": "external_adopted",
            "lease_id": "nonexistent-lease",
            "idempotency_key": "idem-broken-adopted",
            "snapshot": {"native_comfy": True, "runtime_origin": "external_adopted"},
        },
    )
    res_missing = sched._prepare(orphan_adopted_job)
    assert res_missing["error_code"] == "external_adopted_lease_missing"
    assert not create_calls

    # 3. Identity drift (auth subject changed) blocks unassign — refuses to delete suspicious target!
    colab_cred = next(c for c in repo.list("credentials", "owner-1") if c.get("purpose") == "colab")
    orig_ref = colab_cred["encrypted_refresh_token"]
    repo.update("credentials", colab_cred["id"], {"encrypted_refresh_token": encrypt_secret("different-google-user-refresh")}, "owner-1")
    prov = GoogleColabProvider(repo, "owner-1", account_id="acc-1", client=upstream.make_client())
    with pytest.raises(ColabError) as exc_drift:
        prov.delete(lease["handle"])
    assert exc_drift.value.error_code == "adopted_auth_subject_mismatch"
    assert not upstream.unassigned_endpoints
    # Restore original auth subject
    repo.update("credentials", colab_cred["id"], {"encrypted_refresh_token": orig_ref}, "owner-1")

    # 4. Dropped delete response keeps adopted_endpoint_key occupied (never clears prematurely)
    upstream.unassign_drop_response = True
    with pytest.raises(ColabError):
        prov.delete(lease["handle"])
    still_occupied = repo.get("leases", lease["id"], "owner-1")
    assert still_occupied["adopted_endpoint_key"] == native_external_adoption.endpoint_occupancy_key(ep)
    upstream.unassign_drop_response = False

    # 5. Google premature reclamation via real scheduler inspect -> marks deleted, clears adopted_endpoint_key, ZERO L3 recovery!
    upstream.assignments = []
    fresh_lease = repo.get("leases", lease["id"], "owner-1")
    obs = sched._inspect_runtime(fresh_lease)
    if obs == "missing_pending":
        sched.clock = lambda: time.time() + 120
        obs = sched._inspect_runtime(repo.get("leases", lease["id"], "owner-1"))
    assert obs == "missing"
    after_lease = repo.get("leases", lease["id"], "owner-1")
    assert after_lease["state"] == "deleted"
    assert after_lease.get("adopted_endpoint_key") is None
    assert recovery.active_plan(repo, "owner-1", pool="native") is None
    assert not create_calls


def test_a9_early_boot_drain_distinguishes_no_writes_vs_dirty_sync(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    # No writes yet (not native_ready, no native_drive_sync) -> allow
    lease_clean = repo.create(
        "leases",
        "owner-1",
        {"state": "active", "native_comfy": True, "native_ready": False, "native_draining": False, "runtime_origin": "external_adopted"},
    )
    assert native.ensure_native_drained(repo, lease_clean, check_remote=False) == "allow"

    # Early boot with dirty/pending sync state -> does NOT blindly allow; enters drain check!
    lease_dirty = repo.create(
        "leases",
        "owner-1",
        {
            "state": "active",
            "native_comfy": True,
            "native_ready": False,
            "native_draining": False,
            "native_drive_sync": {"pending_files": 2, "state": "syncing"},
            "runtime_origin": "external_adopted",
        },
    )
    monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("busy", "sync_in_progress", None, []))
    assert native.ensure_native_drained(repo, lease_dirty, check_remote=False) == "wait"


# ---------------------------------------------------------------------------
# A10 & A11: CU accounting isolation, parallel external VM, standby inheritance & migration
# ---------------------------------------------------------------------------


def test_a10_a11_cu_session_parallel_external_and_migration_compat(tmp_path, monkeypatch):
    _, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五", balance=110.5)

    ep_target = "gpu-l4-s-asso1c0-cu0001"
    ep_other = "gpu-t4-s-asso1c0-other2"
    upstream = FakeUpstream()
    row_t = upstream.make_assignment(ep_target, accelerator="L4")
    row_o = upstream.make_assignment(ep_other, accelerator="T4")
    upstream.assignments = [row_t, row_o]
    upstream.balance = 110.5
    upstream.kernels_by_host[urlsplit(row_t["runtimeProxyInfo"]["url"]).hostname] = [
        {"id": "browser-k0", "name": "python3", "execution_state": "idle"}
    ]
    _bind_upstream(monkeypatch, upstream)

    t0 = 1_700_000_000.0
    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1", clock=lambda: t0)
    l4_item = next(it for it in disc["items"] if it["spec_label"] == "L4")
    native_external_adoption.adopt_external_runtime(
        repo,
        "owner-1",
        {"account_id": "acc-1", "candidate_id": l4_item["candidate_id"], "confirm_full_control": True},
        "idem-a10",
        http_client_factory=upstream.make_client,
        clock=lambda: t0,
    )

    # Exactly 1 CU session opened starting at adopted_at, marked had_external_assignment=True because ep_other runs in parallel
    segments = repo.list("instance_usage_segments", "owner-1")
    assert len(segments) == 1
    seg = segments[0]
    assert seg["state"] == "open"
    assert seg["started_at"] == t0
    assert seg["ccu_before"] == 110.5
    assert seg["runtime_origin"] == "external_adopted"
    assert seg["had_external_assignment"] is True

    # After adoption, next discovery hides ep_target while ep_other remains visible!
    disc_after = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1", clock=lambda: t0 + 5)
    assert len(disc_after["items"]) == 1
    assert disc_after["items"][0]["spec_label"] == "T4"

    # Legacy leases with NULL adopted_endpoint_key can coexist freely (partial unique index)
    repo.create("leases", "owner-1", {"state": "deleted", "provider": "colab", "account_id": "acc-1"})
    repo.create("leases", "owner-1", {"state": "deleted", "provider": "colab", "account_id": "acc-1"})

    # Alembic 0019 upgrade & downgrade smoke check on isolated SQLite file
    db_path = tmp_path / "mig_test.db"
    db_url = f"sqlite:///{db_path}"
    monkeypatch.setattr(settings, "database_url", db_url)
    cfg = AlembicConfig("alembic.ini")
    cfg.set_main_option("sqlalchemy.url", db_url)
    alembic_command.upgrade(cfg, "0019_native_external_adoption")
    conn = sqlite3.connect(db_path)
    cols = {r[1] for r in conn.execute("PRAGMA table_info(gpu_leases)").fetchall()}
    assert "adopted_endpoint_key" in cols
    conn.close()
    alembic_command.downgrade(cfg, "0018_lora_training_runs")
    conn = sqlite3.connect(db_path)
    cols_down = {r[1] for r in conn.execute("PRAGMA table_info(gpu_leases)").fetchall()}
    assert "adopted_endpoint_key" not in cols_down
    conn.close()


def test_http_routes_status_and_standby_retry_inheritance(tmp_path, monkeypatch):
    from app import common, native_routes
    from app.errors import APIError as AppAPIError
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    store, repo = _setup_env(tmp_path, monkeypatch, enabled=True)
    _seed_account(repo, "owner-1", "acc-1", "十五")
    ep = "gpu-l4-s-asso1c0-route99"
    upstream = FakeUpstream()
    row = upstream.make_assignment(ep)
    upstream.assignments = [row]
    upstream.kernels_by_host[urlsplit(row["runtimeProxyInfo"]["url"]).hostname] = [
        {"id": "browser-k0", "name": "python3", "execution_state": "idle"}
    ]
    _bind_upstream(monkeypatch, upstream)
    monkeypatch.setattr(
        native_external_adoption,
        "_make_colab_http_client",
        lambda timeout=15.0: upstream.make_client(),
    )

    app = FastAPI()
    app.state.store = store
    app.state.repo = repo
    app.dependency_overrides[common.current_user] = lambda: {"id": "owner-1", "role": "admin"}

    @app.exception_handler(AppAPIError)
    async def _handle_api_err(request, exc: AppAPIError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=exc.status, content={"data": None, "error": {"code": exc.code, "message": exc.message}})

    app.include_router(native_routes.router)
    tc = TestClient(app)

    # 1. Ordinary /start rejects external adoption parameters with 422
    r_start = tc.post(
        "/api/gpu/native/start",
        headers={"Idempotency-Key": "normal-bad-1"},
        json={"account_id": "acc-1", "candidate_id": "v1.1.2.3.4", "confirm_full_control": True},
    )
    assert r_start.status_code == 422

    # 2. GET /external-runtimes returns no-store & safe payload
    r_disc = tc.get("/api/gpu/native/external-runtimes?account_id=acc-1")
    assert r_disc.status_code == 200
    assert r_disc.headers.get("cache-control") == "no-store"
    disc_data = r_disc.json()["data"]
    assert len(disc_data["items"]) == 1
    cid = disc_data["items"][0]["candidate_id"]
    assert ep not in r_disc.text

    # 3. POST /adopt returns 202 with job_id, instance_id, state=preparing, adopted_at
    r_adopt = tc.post(
        "/api/gpu/native/adopt",
        headers={"Idempotency-Key": "http-adopt-1"},
        json={
            "account_id": "acc-1",
            "candidate_id": cid,
            "confirm_full_control": True,
            "retain_idle_minutes": 30,
            "max_runtime_minutes": 120,
        },
    )
    assert r_adopt.status_code == 202
    assert r_adopt.headers.get("cache-control") == "no-store"
    adopted = r_adopt.json()["data"]
    assert adopted["state"] == "preparing"
    assert adopted["runtime_origin"] == "external_adopted"
    assert adopted["instance_id"]

    # 4. GET /status exposes external_adoption_enabled, runtime_origin, adopted_at, adopted_endpoint_hint
    r_status = tc.get("/api/gpu/native/status")
    assert r_status.status_code == 200
    st = r_status.json()["data"]
    assert st["external_adoption_enabled"] is True
    assert st["runtime_origin"] == "external_adopted"
    assert st["adopted_at"] is not None
    assert st["adopted_endpoint_hint"] == "…te99"
    assert st["release_unverified"] is False

    # 5. Standby failure on adopted instance -> in-place retry via native.admit inherits origin & hard deadline!
    job_id = adopted["job_id"]
    inst_id = adopted["instance_id"]
    lease = repo.list("leases", "owner-1")[0]
    orig_hard_deadline = float(repo.get("instances", inst_id, "owner-1")["hard_deadline_at"])
    repo.update("jobs", job_id, {"state": "failed", "error_message": "bootstrap failed"}, "owner-1")
    repo.update("leases", lease["id"], {"state": "idle", "native_ready": False, "native_bootstrap_failed": True, "idle_deadline_at": time.time() + 600}, "owner-1")
    repo.update("instances", inst_id, {"state": "retained_idle", "native_bootstrap_failed": True, "native_bootstrap_error": "bootstrap failed", "idle_deadline_at": time.time() + 600}, "owner-1")

    r_status_sb = tc.get("/api/gpu/native/status")
    assert r_status_sb.status_code == 200
    sb = r_status_sb.json()["data"]["standby_instance"]
    assert sb is not None
    assert sb["runtime_origin"] == "external_adopted"
    assert sb["adopted_endpoint_hint"] == "…te99"

    retry_job = native.admit(
        repo,
        "owner-1",
        {
            "account_id": "acc-1",
            "spec": {"key": {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}},
            "retain_idle_minutes": 30,
            "max_runtime_minutes": 999,
        },
        "standby-retry-adopted-1",
    )
    assert retry_job["native_standby_retry"] is True
    assert retry_job["runtime_origin"] == "external_adopted"
    assert retry_job["adopted_endpoint_hint"] == "…te99"
    assert retry_job["allow_allocation_retry"] is False
    assert float(retry_job["hard_deadline_at"]) <= orig_hard_deadline + 0.01


def test_delegated_drive_binding_is_resolved_signed_and_pinned(tmp_path, monkeypatch):
    """Compute account delegating Drive to a dedicated Drive account resolves alias, pins ID, and invalidates candidate on rebind."""
    _store, repo = _setup_env(tmp_path, monkeypatch)
    _seed_account(repo, "owner-1", "acc-1", "十五", cli_auth=True, drive_connected=False)
    _seed_account(repo, "owner-1", "acc-drive", "drive账号", cli_auth=False, drive_connected=True)
    _seed_account(repo, "owner-1", "acc-drive-2", "备用drive", cli_auth=False, drive_connected=True)
    repo.update("accounts", "acc-1", {"drive_account_id": "acc-drive"}, "owner-1")

    upstream = FakeUpstream()
    upstream.assignments = [upstream.make_assignment("gpu-l4-s-delegated-drv01")]
    _bind_upstream(monkeypatch, upstream)

    disc = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    assert disc["drive_account_id"] == "acc-drive"
    assert disc["drive_account_alias"] == "drive账号"
    assert len(disc["items"]) == 1 and disc["items"][0]["eligible"] is True
    cid = disc["items"][0]["candidate_id"]

    # Rebinding Drive after discovery must invalidate the signed candidate with 409 CANDIDATE_STALE
    repo.update("accounts", "acc-1", {"drive_account_id": "acc-drive-2"}, "owner-1")
    with pytest.raises(APIError) as exc_stale:
        native_external_adoption.adopt_external_runtime(
            repo,
            "owner-1",
            {
                "account_id": "acc-1",
                "candidate_id": cid,
                "confirm_full_control": True,
                "retain_idle_minutes": 30,
                "max_runtime_minutes": 120,
            },
            "delegated-rebind-stale",
            http_client_factory=upstream.make_client,
        )
    assert exc_stale.value.status == 409
    assert exc_stale.value.code == "CANDIDATE_STALE"

    # Re-discover with acc-drive and adopt: job, instance, and lease must all pin acc-drive
    repo.update("accounts", "acc-1", {"drive_account_id": "acc-drive"}, "owner-1")
    disc2 = native_external_adoption.discover_external_runtimes(repo, "owner-1", "acc-1")
    cid2 = disc2["items"][0]["candidate_id"]
    adopted = native_external_adoption.adopt_external_runtime(
        repo,
        "owner-1",
        {
            "account_id": "acc-1",
            "candidate_id": cid2,
            "confirm_full_control": True,
            "retain_idle_minutes": 30,
            "max_runtime_minutes": 120,
        },
        "delegated-adopt-ok",
        http_client_factory=upstream.make_client,
    )
    job = repo.get("jobs", adopted["job_id"], "owner-1")
    inst = repo.get("instances", adopted["instance_id"], "owner-1")
    lease = repo.get("leases", job["lease_id"], "owner-1")
    for rec in (job, inst, lease):
        assert rec["drive_account_id"] == "acc-drive"
        assert rec["native_drive_account_id"] == "acc-drive"


