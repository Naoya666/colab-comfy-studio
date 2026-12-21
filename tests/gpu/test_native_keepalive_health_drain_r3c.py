"""R3c baseline contract tests for native keepalive, health evaluation,
stop drain, lease protection, and owner-scoped final release gating.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from app import telegram_notify
from app.db import Store
from app.gpu import native, native_drain, native_health, native_keepalive, native_lease_rules
from app.gpu.compute import GpuConfig
from app.gpu.instances import POOL_NATIVE, POOL_REVERSE, POOL_TRAINING
from app.gpu.native_connection import CLOUDFLARE, SSH
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.scheduler_watchdog import WatchdogScheduler


def _make_repo(tmp_path: Path, name: str) -> tuple[Store, Repository]:
    store = Store(f"sqlite:///{tmp_path / name}")
    return store, Repository(store)


def _seed_native(
    repo: Repository,
    *,
    owner: str = "owner",
    lease_id: str = "lease-r3c",
    instance_id: str = "inst-r3c",
    job_id: str = "job-r3c",
    lease_state: str = "idle",
    instance_state: str = "retained_idle",
    job_state: str = "completed",
    now: float = 1000.0,
    extra_lease: dict | None = None,
    extra_instance: dict | None = None,
    extra_job: dict | None = None,
) -> tuple[dict, dict, dict]:
    job = repo.create(
        "jobs",
        owner,
        {
            "state": job_state,
            "provider": "colab",
            "account_id": "acc-1",
            "instance_id": instance_id,
            "lease_id": lease_id,
            "snapshot": {"native_comfy": True, "native_connection_mode": SSH},
            "execution_policy": {"provider": "colab", "lifecycle": "retain", "retain_idle_minutes": 60},
            **(extra_job or {}),
        },
        record_id=job_id,
    )
    inst = repo.create(
        "instances",
        owner,
        {
            "state": instance_state,
            "instance_pool": POOL_NATIVE,
            "provider": "colab",
            "account_id": "acc-1",
            "lease_id": lease_id,
            "native_comfy": True,
            "native_ready": True,
            "manual_stop_requested": False,
            "retain_idle_minutes": 60,
            "idle_deadline_at": now + 3600.0,
            "hard_deadline_at": now + 7200.0,
            **(extra_instance or {}),
        },
        record_id=instance_id,
    )
    lease = repo.create(
        "leases",
        owner,
        {
            "state": lease_state,
            "provider": "colab",
            "account_id": "acc-1",
            "owner_job_id": job_id,
            "native_bootstrap_job_id": job_id,
            "instance_id": instance_id,
            "runtime_id": "rt-r3c",
            "request_id": "req-r3c",
            "tunnel_endpoint": "m-s-r3c",
            "handle": {"runtime_id": "rt-r3c", "request_id": "req-r3c", "runtime_name": "runtimes/rt-r3c"},
            "native_comfy": True,
            "native_connection_mode": SSH,
            "native_ready": True,
            "native_boot_id": "boot-r3c",
            "native_last_busy": now,
            "native_idle_minutes": 60,
            "idle_deadline_at": now + 3600.0,
            "deadline_epoch": now + 7200.0,
            **(extra_lease or {}),
        },
        record_id=lease_id,
    )
    return job, inst, lease


# ---------------------------------------------------------------------------
# 1. Keepalive contracts (keepalive_lease, keepalive_active_lease, smart, hint)
# ---------------------------------------------------------------------------


def test_lease_identity_digest_and_stale_inspection_after_handoff(tmp_path):
    from app.gpu.hashing import digest
    from app.gpu.instances import InstanceService

    store, repo = _make_repo(tmp_path, "handoff.db")
    try:
        job, inst, lease = _seed_native(
            repo,
            extra_lease={
                "tunnel_nbh": "nbh", "domain_generation": 2,
                "current_job_id": "running", "native_bootstrap_job_id": "bootstrap",
            },
        )
        expected = (
            lease["id"], "colab", "owner", job["id"], "running", inst["id"], "acc-1",
            "rt-r3c", "req-r3c", lease["handle"], "m-s-r3c", "nbh", SSH, 2, "bootstrap",
        )
        assert native_lease_rules.lease_identity(lease) == expected
        assert native_lease_rules.lease_identity({}) == (None,) * 15
        old_digest = digest(expected)
        version = inst.get("version", 0)
        cached = {"identity": old_digest, "instance_version": version, "status": "alive", "next_check_at": 1200}
        scheduler = Scheduler(repo, clock=lambda: 1100.0, config=GpuConfig())
        assert scheduler._inspect_runtime({**lease, "provider_runtime_check": cached}) == "alive"
        repo.update("leases", lease["id"], {"instance_id": "replacement"}, "owner")
        assert not InstanceService(repo).apply_runtime_inspection(
            lease, version, job, old_digest, "missing", 1100.0, None,
        )
        assert repo.get("leases", lease["id"], "owner")["instance_id"] == "replacement"
        assert repo.get("instances", inst["id"], "owner")["state"] == "retained_idle"
    finally:
        store.engine.dispose()


@pytest.mark.parametrize(
    "changes, instance_changes, deadline, retained",
    [
        ({"native_last_busy": None}, {}, None, False),
        ({}, {"hard_deadline_at": 1010.0}, 1010.0, True),
        ({"native_ready": False}, {}, None, True),
    ],
    ids=["missing-activity", "instance-hard-limit", "not-ready"],
)
def test_drain_and_display_deadline_have_distinct_guards(tmp_path, changes, instance_changes, deadline, retained):
    store, repo = _make_repo(tmp_path, "drain-deadline.db")
    try:
        _, instance, lease = _seed_native(repo, extra_lease=changes, extra_instance=instance_changes)
        assert native.effective_idle_deadline(lease, repo=repo, instance=instance) == deadline
        drain = Mock(return_value="allow")
        keepalive = Mock()
        assert native_drain.protect_lease(
            repo, lease, clock=lambda: 4000.0, check_remote=False,
            busy_state_for_fn=lambda *_: ("idle", None),
            ensure_native_drained_fn=drain, keepalive_lease_fn=keepalive,
        ) is retained
        assert drain.call_count == int(not retained)
        assert keepalive.call_count == int(retained)
    finally:
        store.engine.dispose()


def test_activity_boundaries_and_restart_phases():
    lease = {"native_writes": {"old": 40.0, "live": 40.1}}
    assert native_lease_rules.active_writes(lease, 100.0) == {"live": 40.1}
    for phase in ("checking", "syncing", "rebooting", "recovering"):
        assert native_lease_rules.restart_active({"native_restart": {"phase": phase}})
    assert not native_lease_rules.restart_active({"native_restart": {"phase": "failed"}})


def test_keepalive_lease_gates_retry_backoff_exception_and_identity_fence(tmp_path):
    store, repo = _make_repo(tmp_path, "ka-idle.db")
    try:
        _, _, lease = _seed_native(repo, now=1000.0)
        calls: list[tuple[float, bool]] = []
        mode = {"behavior": "raise"}

        class FakeProvider:
            def keep_alive(self, lease_obj, *, run_kernel_exec=False):
                calls.append((now[0], run_kernel_exec))
                if mode["behavior"] == "raise":
                    raise RuntimeError("tfe_down")
                if mode["behavior"] == "mutate_identity":
                    repo.update("leases", lease_obj["id"], {"owner_job_id": "handoff-job"}, "owner")
                return {
                    "ok": True,
                    "tfe": "ok:200",
                    "proxy": "ok",
                    "kernel_exec": "ok" if run_kernel_exec else "skipped",
                    "lease_patch": {"kernel_id": "k-new"},
                }

        now = [1000.0]
        # Rejected gates: non-colab, non-idle, current_job_id, native_draining, expired deadline
        assert native.keepalive_lease(repo, {**lease, "provider": "mock"}, clock=lambda: now[0], provider_factory=lambda _j: FakeProvider()) is None
        assert native.keepalive_lease(repo, {**lease, "state": "active"}, clock=lambda: now[0], provider_factory=lambda _j: FakeProvider()) is None
        assert native.keepalive_lease(repo, {**lease, "current_job_id": "j-run"}, clock=lambda: now[0], provider_factory=lambda _j: FakeProvider()) is None
        assert native.keepalive_lease(repo, {**lease, "native_draining": True}, clock=lambda: now[0], provider_factory=lambda _j: FakeProvider()) is None
        assert native.keepalive_lease(repo, lease, clock=lambda: lease["deadline_epoch"], provider_factory=lambda _j: FakeProvider()) is None
        assert calls == []

        # Failure persists ok=False with err:RuntimeError and uses 30s retry interval (not 60s)
        res_err = native.keepalive_lease(repo, lease, clock=lambda: now[0], provider_factory=lambda _j: FakeProvider())
        assert res_err is not None and res_err["ok"] is False and res_err["tfe"] == "err:RuntimeError"
        saved_err = repo.get("leases", lease["id"], "owner")
        assert saved_err["native_last_keepalive_at"] == 1000.0
        assert saved_err.get("native_last_kernel_exec_at") is None
        assert saved_err["native_keepalive_status"]["ok"] is False

        # At t=1025 (<30s retry interval): throttled
        now[0] = 1025.0
        assert native.keepalive_lease(repo, saved_err, clock=lambda: now[0], provider_factory=lambda _j: FakeProvider()) is None
        assert len(calls) == 1

        # At t=1031 (>=30s retry interval): succeeds and commits kernel_id + kernel_exec timestamp
        mode["behavior"] = "ok"
        now[0] = 1031.0
        res_ok = native.keepalive_lease(repo, saved_err, clock=lambda: now[0], provider_factory=lambda _j: FakeProvider())
        assert res_ok is not None and res_ok["ok"] is True
        saved_ok = repo.get("leases", lease["id"], "owner")
        assert saved_ok["kernel_id"] == "k-new"
        assert saved_ok["native_last_keepalive_at"] == 1031.0
        assert saved_ok["native_last_kernel_exec_at"] == 1031.0

        # Concurrent identity mutation during provider call prevents stale commit
        mode["behavior"] = "mutate_identity"
        now[0] = 1200.0
        res_stale = native.keepalive_lease(repo, saved_ok, clock=lambda: now[0], provider_factory=lambda _j: FakeProvider())
        assert res_stale is None
        final_lease = repo.get("leases", lease["id"], "owner")
        assert final_lease["owner_job_id"] == "handoff-job"
        assert final_lease["native_last_keepalive_at"] == 1031.0
    finally:
        store.engine.dispose()


def test_smart_keepalive_pool_policies_and_concurrent_stop_fence(tmp_path):
    store, repo = _make_repo(tmp_path, "ka-smart.db")
    try:
        now = [2000.0]
        calls: list[str] = []

        # 1. POOL_REVERSE with retention_mode='smart' is allowed (non-native)
        _, rev_inst, rev_lease = _seed_native(
            repo,
            lease_id="lease-rev",
            instance_id="inst-rev",
            job_id="job-rev",
            now=now[0],
            extra_lease={"native_comfy": False, "native_ready": False},
            extra_instance={"instance_pool": POOL_REVERSE, "native_comfy": False, "native_ready": False, "retention_mode": "smart"},
        )
        assert native._smart_keepalive_allowed(repo, rev_lease, now[0]) is True

        # 2. POOL_NATIVE only allowed when native_bootstrap_failed=True, not native_ready, retention_mode='retain'
        _, nat_inst, nat_lease = _seed_native(
            repo,
            lease_id="lease-nat-fail",
            instance_id="inst-nat-fail",
            job_id="job-nat-fail",
            now=now[0],
            extra_lease={"native_ready": False, "native_bootstrap_failed": True},
            extra_instance={"instance_pool": POOL_NATIVE, "native_ready": False, "native_bootstrap_failed": True, "retention_mode": "retain"},
        )
        assert native._smart_keepalive_allowed(repo, nat_lease, now[0]) is True
        # Flipping retention_mode away from retain rejects smart keepalive
        repo.update("instances", nat_inst["id"], {"retention_mode": "smart"}, "owner")
        assert native._smart_keepalive_allowed(repo, nat_lease, now[0]) is False

        # 3. POOL_TRAINING with retention_mode='smart' allowed until hard_deadline
        _, trn_inst, trn_lease = _seed_native(
            repo,
            lease_id="lease-trn",
            instance_id="inst-trn",
            job_id="job-trn",
            now=now[0],
            extra_lease={"native_comfy": False, "native_ready": False},
            extra_instance={"instance_pool": POOL_TRAINING, "native_comfy": False, "native_ready": False, "retention_mode": "smart"},
        )
        assert native._smart_keepalive_allowed(repo, trn_lease, now[0]) is True
        assert native._smart_keepalive_allowed(repo, trn_lease, trn_inst["hard_deadline_at"]) is False

        # 4. Concurrent manual_stop_requested during smart keepalive aborts post-call commit
        class StoppingProvider:
            def keep_alive(self, lease_obj, *, run_kernel_exec=False):
                calls.append(lease_obj["id"])
                repo.update("instances", rev_inst["id"], {"manual_stop_requested": True}, "owner")
                return {"ok": True, "tfe": "ok:200", "proxy": "ok", "kernel_exec": "skipped", "lease_patch": {}}

        res = native.keepalive_lease(
            repo,
            rev_lease,
            clock=lambda: now[0],
            provider_factory=lambda _j: StoppingProvider(),
            smart=True,
        )
        assert calls == ["lease-rev"]
        assert res is None
        assert repo.get("leases", "lease-rev", "owner").get("native_last_keepalive_at") is None
    finally:
        store.engine.dispose()


def test_keepalive_active_lease_tfe_only_legacy_fallback_flag_and_identity_fence(tmp_path, monkeypatch):
    store, repo = _make_repo(tmp_path, "ka-active.db")
    try:
        _, _, lease = _seed_native(repo, lease_state="active", instance_state="active", job_state="running", now=3000.0)
        now = [3000.0]
        calls: list[dict] = []

        class ModernProvider:
            def keep_alive(self, lease_obj, *, run_kernel_exec=False, tfe_only=False):
                calls.append({"mode": "modern", "run_kernel_exec": run_kernel_exec, "tfe_only": tfe_only})
                return {"ok": True, "tfe": "ok:200"}

        class LegacyProvider:
            def keep_alive(self, lease_obj, *, run_kernel_exec=False):
                calls.append({"mode": "legacy", "run_kernel_exec": run_kernel_exec})
                return {"ok": False, "tfe": "err:502"}

        # Feature flag off skips completely
        monkeypatch.setenv("GPU_ACTIVE_KEEPALIVE", "0")
        assert native.keepalive_active_lease(repo, lease, clock=lambda: now[0], provider_factory=lambda _j: ModernProvider()) is None
        assert calls == []

        # Feature flag on: modern provider gets tfe_only=True, run_kernel_exec=False
        monkeypatch.setenv("GPU_ACTIVE_KEEPALIVE", "1")
        assert native.keepalive_active_lease(repo, {**lease, "force_stop": True}, clock=lambda: now[0], provider_factory=lambda _j: ModernProvider()) is None
        assert native.keepalive_active_lease(repo, {**lease, "cleanup_claim_token": "tok"}, clock=lambda: now[0], provider_factory=lambda _j: ModernProvider()) is None

        res1 = native.keepalive_active_lease(repo, lease, clock=lambda: now[0], provider_factory=lambda _j: ModernProvider())
        assert res1 and res1["ok"] is True
        assert calls == [{"mode": "modern", "run_kernel_exec": False, "tfe_only": True}]
        saved1 = repo.get("leases", lease["id"], "owner")
        assert saved1["active_last_keepalive_at"] == 3000.0
        assert saved1["active_keepalive_status"]["ok"] is True

        # Throttled within 60s
        now[0] = 3059.0
        assert native.keepalive_active_lease(repo, saved1, clock=lambda: now[0], provider_factory=lambda _j: LegacyProvider()) is None
        assert len(calls) == 1

        # Legacy provider signature without tfe_only still works and records failure -> 30s retry interval
        now[0] = 3061.0
        res2 = native.keepalive_active_lease(repo, saved1, clock=lambda: now[0], provider_factory=lambda _j: LegacyProvider())
        assert res2 and res2["ok"] is False
        assert calls[-1] == {"mode": "legacy", "run_kernel_exec": False}
        saved2 = repo.get("leases", lease["id"], "owner")
        assert saved2["active_keepalive_status"]["ok"] is False

        # Concurrent force_stop during keepalive aborts commit
        class MutatingProvider:
            def keep_alive(self, lease_obj, *, run_kernel_exec=False, tfe_only=False):
                repo.update("leases", lease_obj["id"], {"force_stop": True}, "owner")
                return {"ok": True, "tfe": "ok:200"}

        now[0] = 3095.0
        assert native.keepalive_active_lease(repo, saved2, clock=lambda: now[0], provider_factory=lambda _j: MutatingProvider()) is None
        assert repo.get("leases", lease["id"], "owner")["active_last_keepalive_at"] == 3061.0
    finally:
        store.engine.dispose()


def test_record_runtime_check_hint_throttles_and_isolates_owner(tmp_path):
    store, repo = _make_repo(tmp_path, "ka-hint.db")
    try:
        _, _, lease = _seed_native(repo, owner="owner-a", now=5000.0)
        assert native.record_runtime_check_hint(repo, lease["id"], "owner-b", now=5000.0) is False
        assert native.record_runtime_check_hint(repo, lease["id"], "owner-a", now=5000.0) is True
        assert repo.get("leases", lease["id"], "owner-a")["provider_runtime_check_hint_at"] == 5000.0
        # Throttled within 10s
        assert native.record_runtime_check_hint(repo, lease["id"], "owner-a", now=5009.9) is False
        assert native.record_runtime_check_hint(repo, lease["id"], "owner-a", now=5010.0) is True
        assert repo.get("leases", lease["id"], "owner-a")["provider_runtime_check_hint_at"] == 5010.0
        # Deleted lease ignored
        repo.update("leases", lease["id"], {"state": "deleted"}, "owner-a")
        assert native.record_runtime_check_hint(repo, lease["id"], "owner-a", now=5050.0) is False
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. Health judgment contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("borrowed", [True, False], ids=["borrowed", "owned"])
@pytest.mark.parametrize("cancelled", [False, True], ids=["return", "cancel"])
@pytest.mark.parametrize(
    "operation,timeout,path",
    [
        ("ready", 8, "/system_stats"),
        ("sync_plugins", 15, "/studio_native/state"),
        ("sync_output_completions", 10, "/studio_native/sync/completions"),
        ("drain_remote", 35, "/studio_native/sync/drain"),
        ("native_proxy_healthy", 3, "/system_stats"),
        ("probe_busy_state", 8, "/queue"),
    ],
)
def test_native_http_client_lifecycle(tmp_path, monkeypatch, operation, timeout, path, borrowed, cancelled):
    store, repo = _make_repo(tmp_path, "client.db")
    lease = {
        "id": "lease", "owner_id": "owner", "native_comfy": True,
        "native_boot_id": "boot", "drive_account_id": "drive",
    }
    target = native.NativeBackendTarget("https://native.example", {"X-Test": "1"}, CLOUDFLARE)
    resolver = Mock(return_value=target)
    monkeypatch.setattr(native, "backend_target", resolver)
    monkeypatch.setattr(native, "backend_for", lambda *_: (target.base_url, target.headers))
    monkeypatch.setenv("NATIVE_FAST_CONTROL_PLANE", "0")
    requests = []
    # Probe functions handle ordinary network errors. Cancellation must escape the context unchanged.
    cancellation = asyncio.CancelledError()

    def respond(request):
        requests.append(request.url.path)
        if cancelled:
            raise cancellation
        if "X-Test" not in request.headers:
            return httpx.Response(403)
        return httpx.Response(200, json={
            "system": {}, "busy": False, "plugins": {"durable": True},
            "drained": True, "completions": [], "queue_running": [1], "queue_pending": [],
        })

    client = httpx.Client(transport=httpx.MockTransport(respond))
    factory = Mock(return_value=client)
    monkeypatch.setattr(native.httpx, "Client", factory)
    supplied = client if borrowed else None

    def invoke():
        if operation == "ready":
            assert native.ready(client=supplied, repo=repo) is True
        elif operation == "sync_plugins":
            assert native.sync_plugins(repo, lease, client=supplied) == {"durable": True}
        elif operation == "sync_output_completions":
            assert native_drain.sync_output_completions(
                repo, lease, client=supplied, backend_target_fn=resolver, is_default_backend_target=False,
            ) == 0
        elif operation == "drain_remote":
            outcome, *_ = native_drain.drain_remote(
                repo, lease, timeout=20, wait_open_writes_sec=5, client=supplied, backend_target_fn=resolver,
            )
            assert outcome == "drained"
        elif operation == "native_proxy_healthy":
            assert native_health.native_proxy_healthy(repo, client=supplied, target_resolver=resolver) is True
        elif operation == "probe_busy_state":
            assert native_health.probe_busy_state(client=supplied, target_resolver=resolver) == ("busy", "queue")

    try:
        if cancelled:
            with pytest.raises(asyncio.CancelledError) as exc:
                invoke()
            assert exc.value is cancellation
        else:
            invoke()
        if operation == "ready" and not cancelled:
            assert requests == [*native.UNAUTHENTICATED_TUNNEL_PROBES, "/system_stats", "/studio_native/state"]
        else:
            assert requests == [path]
        if borrowed:
            factory.assert_not_called()
            assert not client.is_closed
        else:
            factory.assert_called_once()
            assert factory.call_args.kwargs["timeout"] == timeout
            assert client.is_closed
    finally:
        client.close()
        store.engine.dispose()


def test_health_thresholds_alerts_proxy_probe_and_state_identity(tmp_path, monkeypatch):
    store, repo = _make_repo(tmp_path, "health.db")
    try:
        _, _, lease = _seed_native(repo, now=1000.0)
        alerts: list[dict] = []
        monkeypatch.setattr(
            telegram_notify,
            "notify_native_health_alert",
            lambda _repo, owner_id, **kw: alerts.append({"owner_id": owner_id, **kw}),
        )

        # Tunnel unknown timer starts at 1000, no alert at 1599, alert at 1600, cleared on recovery
        native._update_native_health(repo, lease, 1000.0, True, {"durable": True}, None)
        l1 = repo.get("leases", lease["id"], "owner")
        assert l1["native_unknown_since"] == 1000.0
        assert alerts == []

        native._update_native_health(repo, l1, 1599.0, True, {"durable": True}, None)
        assert alerts == []

        native._update_native_health(repo, l1, 1600.0, True, {"durable": True}, None)
        assert [a["kind"] for a in alerts] == ["tunnel_unknown"]

        native._update_native_health(repo, l1, 1605.0, False, {"durable": True}, None)
        l2 = repo.get("leases", lease["id"], "owner")
        assert l2["native_unknown_since"] is None

        # Plugin unsaved timer: no alert at +299s, alert at +300s, backup_failed alerts immediately
        alerts.clear()
        native._update_native_health(repo, l2, 2000.0, False, {"durable": False}, None)
        l3 = repo.get("leases", lease["id"], "owner")
        assert l3["native_plugin_unsaved_since"] == 2000.0
        assert alerts == []

        native._update_native_health(repo, l3, 2300.0, False, {"durable": False}, None)
        l4 = repo.get("leases", lease["id"], "owner")
        assert [a["kind"] for a in alerts] == ["plugin_sync"]
        assert "5 分钟" in (l4.get("native_plugin_sync_error") or "")

        # _plugin_sync_health differentiates PluginSyncError vs transient httpx error
        monkeypatch.setattr(native, "sync_plugins", lambda *a, **kw: (_ for _ in ()).throw(native.PluginSyncError("bad manifest")))
        st_err, msg_err = native._plugin_sync_health(repo, l4, state_payload={"plugins": {"durable": True}})
        assert st_err == {"durable": True} and msg_err == "bad manifest"

        monkeypatch.setattr(native, "sync_plugins", lambda *a, **kw: (_ for _ in ()).throw(httpx.ReadTimeout("timeout")))
        st_net, msg_net = native._plugin_sync_health(repo, l4, state_payload={"plugins": {"durable": False}})
        assert st_net == {"durable": False} and msg_net is None

        # native_proxy_healthy checks 200 + dict system
        monkeypatch.setattr(native, "backend_for", lambda *_: ("https://native.example", {"X-Test": "1"}))
        responses = iter([
            httpx.Response(200, json={"system": {"os": "posix"}}),
            httpx.Response(200, json={"system": "not-a-dict"}),
            httpx.Response(502, json={}),
        ])
        mock_client = httpx.Client(transport=httpx.MockTransport(lambda _req: next(responses)))
        try:
            assert native.native_proxy_healthy(repo, "owner", client=mock_client) is True
            assert native.native_proxy_healthy(repo, "owner", client=mock_client) is False
            assert native.native_proxy_healthy(repo, "owner", client=mock_client) is False
        finally:
            mock_client.close()

        # _read_runtime_state verifies lease_id (and SSH requires lease_id)
        def _state_client(payload: dict) -> httpx.Client:
            return httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(200, json=payload)))

        with _state_client({"busy": False, "lease_id": lease["id"]}) as c:
            assert native._read_runtime_state(c, "https://native.example", {}, lease)["busy"] is False
        with _state_client({"busy": False, "lease_id": "other-lease"}) as c:
            with pytest.raises(ValueError, match="lease_id mismatch"):
                native._read_runtime_state(c, "https://native.example", {}, lease)
        with _state_client({"busy": False}) as c:
            with pytest.raises(ValueError, match="lease_id mismatch"):
                native._read_runtime_state(c, "https://native.example", {}, lease)
        with _state_client({"busy": False}) as c:
            cf_lease = {**lease, "native_connection_mode": CLOUDFLARE}
            assert native._read_runtime_state(c, "https://native.example", {}, cf_lease)["busy"] is False
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. Drain remote HTTP mapping, protect_lease & final release gating contracts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status_code", "payload", "expected_outcome", "expected_reason"),
    [
        (200, {"drained": True, "status": {"ok": True}, "completions": [{"seq": 1}]}, "drained", None),
        (409, {"reason": "lease_mismatch"}, "unreachable", "lease_mismatch"),
        (409, {"reason": "boot_mismatch"}, "unreachable", "boot_mismatch"),
        (409, {"reason": "queue_busy"}, "busy", "queue_busy"),
        (503, {"reason": "errored_files", "status": {"errored_files": 1}}, "errored", "errored_files"),
        (503, {"reason": "open_writes_timeout"}, "busy", "open_writes_timeout"),
        (503, {"reason": "drain_timeout"}, "busy", "drain_timeout"),
        (503, {"reason": "sync_down"}, "unreachable", "sync_down"),
        (500, {}, "unreachable", "http_500"),
    ],
)
def test_drain_remote_http_status_mapping(tmp_path, monkeypatch, status_code, payload, expected_outcome, expected_reason):
    store, repo = _make_repo(tmp_path, f"drain-http-{status_code}-{expected_reason}.db")
    try:
        _, _, lease = _seed_native(repo, now=1000.0)
        monkeypatch.setattr(native, "backend_for", lambda *_: ("https://native.example", {}))
        client = httpx.Client(transport=httpx.MockTransport(lambda _req: httpx.Response(status_code, json=payload)))
        try:
            outcome, reason, _status_obj, completions = native._drain_remote(
                repo, lease, timeout=15.0, wait_open_writes_sec=5.0, client=client
            )
        finally:
            client.close()
        assert outcome == expected_outcome
        assert reason == expected_reason
        if expected_outcome == "drained":
            assert completions == [{"seq": 1}]
    finally:
        store.engine.dispose()


def test_protect_lease_admission_renewal_soft_fuse_and_reverse_borrow(tmp_path, monkeypatch):
    store, repo = _make_repo(tmp_path, "protect-r3c.db")
    try:
        # Case 1: soft_daily_limit retains while busy/heartbeat active, drains once idle
        _, _, lease_soft = _seed_native(
            repo,
            lease_id="lease-soft",
            instance_id="inst-soft",
            job_id="job-soft",
            now=1000.0,
            extra_lease={"cu_fuse": "soft_daily_limit", "native_http_heartbeat": 1000.0},
        )
        monkeypatch.setattr(native, "keepalive_lease", lambda *a, **kw: None)
        monkeypatch.setattr(native, "busy", lambda: False)
        # Recent HTTP heartbeat (<30s) still retains under soft_daily_limit
        assert native.protect_lease(repo, lease_soft, clock=lambda: 1020.0, check_remote=False) is True
        # After heartbeat expires (>30s) and idle -> drains and allows release
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("drained", None, {"ok": True}, []))
        assert native.protect_lease(repo, repo.get("leases", "lease-soft", "owner"), clock=lambda: 1040.0, check_remote=False) is False
        assert repo.get("leases", "lease-soft", "owner")["native_sync_drained_at"] == 1040.0

        # Case 2: reverse_borrow_job_id always retains even past idle deadline
        _, _, lease_borrow = _seed_native(
            repo,
            lease_id="lease-borrow",
            instance_id="inst-borrow",
            job_id="job-borrow",
            now=1000.0,
            extra_lease={"reverse_borrow_job_id": "rev-job-1", "native_last_busy": 1000.0, "native_idle_minutes": 1},
        )
        assert native.protect_lease(repo, lease_borrow, clock=lambda: 5000.0, check_remote=False) is True
        assert not repo.get("leases", "lease-borrow", "owner").get("native_draining")

        # Case 3: concurrent renewal extending native_idle_extended_until under admission_lock prevents draining
        _, _, lease_renew = _seed_native(
            repo,
            lease_id="lease-renew",
            instance_id="inst-renew",
            job_id="job-renew",
            now=1000.0,
            extra_lease={"native_last_busy": 1000.0, "native_idle_minutes": 1},
        )
        orig_adm_lock = repo.store.admission_lock

        def renewing_adm_lock(*args, **kwargs):
            repo.update("leases", "lease-renew", {"native_idle_extended_until": 5000.0}, "owner")
            return orig_adm_lock(*args, **kwargs)

        monkeypatch.setattr(repo.store, "admission_lock", renewing_adm_lock)
        assert native.protect_lease(repo, lease_renew, clock=lambda: 2000.0, check_remote=False) is True
        assert not repo.get("leases", "lease-renew", "owner").get("native_draining")
    finally:
        store.engine.dispose()


def test_scheduler_cleanup_and_watchdog_final_release_reread_owner_and_gate_on_allow(tmp_path, monkeypatch):
    """Both Scheduler._cleanup and WatchdogScheduler._cleanup_orphan_lease must re-read
    the lease by owner before final release: wait defers, quarantined stays isolated,
    only allow closes SSH and deletes VM."""
    store, repo = _make_repo(tmp_path, "final-release.db")
    try:
        # Part A: Scheduler._cleanup path
        job_a, inst_a, lease_a = _seed_native(
            repo,
            owner="owner-a",
            lease_id="lease-clean-a",
            instance_id="inst-clean-a",
            job_id="job-clean-a",
            lease_state="cleaning_up",
            instance_state="releasing",
            job_state="cleaning_up",
            now=1000.0,
            extra_lease={"native_draining": True},
            extra_instance={"native_draining": True, "manual_stop_requested": True},
            extra_job={"requested_outcome": "completed", "claim_token": "tok-a", "claim_until": 2000.0},
        )
        # Seed a same-id-looking decoy for another owner to confirm strict owner isolation
        _seed_native(
            repo,
            owner="owner-b",
            lease_id="lease-other-b",
            instance_id="inst-other-b",
            job_id="job-other-b",
            now=1000.0,
            extra_lease={"force_stop": True},
        )

        deleted_handles: list[dict] = []
        closed_ssh: list[str] = []

        class FakeProvider:
            def inspect(self, handle):
                return {"deleted": False, "status": "present"}

            def delete(self, handle):
                deleted_handles.append(dict(handle))
                return {"deleted": True}

        monkeypatch.setattr(native, "protect_lease", lambda *a, **kw: False)
        monkeypatch.setattr(native, "close_ssh_session", lambda lease_obj: closed_ssh.append(lease_obj["id"]))

        sched = Scheduler(
            repo,
            provider_factory=lambda _j: FakeProvider(),
            clock=lambda: 1000.0,
            config=GpuConfig(enabled=True, real_enabled=True),
        )

        # 1. wait -> defers without closing SSH or deleting VM
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("busy", "uploads_pending", None, []))
        res_wait = sched._cleanup(repo.get("jobs", job_a["id"], "owner-a"))
        assert res_wait["state"] == "cleaning_up"
        assert closed_ssh == []
        assert deleted_handles == []

        # 2. errored -> quarantined -> job fails with native_drain_quarantined, 0 deletes
        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("errored", "errored_files", {"errored_files": 1}, []))
        res_q = sched._cleanup(repo.get("jobs", job_a["id"], "owner-a"))
        assert res_q["state"] == "failed"
        assert res_q.get("error_code") == "native_drain_quarantined"
        assert repo.get("leases", lease_a["id"], "owner-a")["state"] == "quarantined"
        assert repo.get("instances", inst_a["id"], "owner-a")["state"] == "quarantined"
        assert closed_ssh == []
        assert deleted_handles == []

        # 3. DB mutated to quarantined during provider.inspect -> final release re-reads by owner and stays isolated
        job_b, inst_b, lease_b = _seed_native(
            repo,
            owner="owner-a",
            lease_id="lease-clean-b",
            instance_id="inst-clean-b",
            job_id="job-clean-b",
            lease_state="idle",
            instance_state="releasing",
            job_state="completed",
            now=1000.0,
            extra_lease={"native_draining": True},
            extra_instance={"native_draining": True, "manual_stop_requested": True},
        )

        class QuarantiningInspectProvider:
            def inspect(self, handle):
                repo.update("leases", lease_b["id"], {"state": "quarantined"}, "owner-a")
                repo.update("instances", inst_b["id"], {"state": "quarantined"}, "owner-a")
                return {"deleted": False, "status": "present"}

            def delete(self, handle):
                deleted_handles.append(dict(handle))
                return {"deleted": True}

        monkeypatch.setattr(native, "_drain_remote", lambda *a, **kw: ("drained", None, {"ok": True}, []))
        wd = WatchdogScheduler(
            repo,
            provider_factory=lambda _j: QuarantiningInspectProvider(),
            clock=lambda: 1000.0,
            config=GpuConfig(enabled=True, real_enabled=True),
        )
        monkeypatch.setattr(wd, "_inspect_runtime", lambda *a, **kw: "present")
        assert wd._cleanup_orphan_lease(repo.get("leases", lease_b["id"], "owner-a")) is False
        assert closed_ssh == []
        assert deleted_handles == []
        assert repo.get("leases", lease_b["id"], "owner-a")["state"] == "quarantined"

        # 4. allow -> closes SSH and calls provider.delete exactly once
        _, inst_c, lease_c = _seed_native(
            repo,
            owner="owner-a",
            lease_id="lease-clean-c",
            instance_id="inst-clean-c",
            job_id="job-clean-c",
            lease_state="idle",
            instance_state="releasing",
            job_state="completed",
            now=1000.0,
            extra_lease={"native_draining": True},
            extra_instance={"native_draining": True, "manual_stop_requested": True},
        )
        wd_ok = WatchdogScheduler(
            repo,
            provider_factory=lambda _j: FakeProvider(),
            clock=lambda: 1000.0,
            config=GpuConfig(enabled=True, real_enabled=True),
        )
        monkeypatch.setattr(wd_ok, "_inspect_runtime", lambda *a, **kw: "present")
        assert wd_ok._cleanup_orphan_lease(repo.get("leases", lease_c["id"], "owner-a")) is True
        assert closed_ssh == [lease_c["id"]]
        assert len(deleted_handles) == 1
        assert repo.get("leases", lease_c["id"], "owner-a")["state"] == "deleted"
        assert repo.get("instances", inst_c["id"], "owner-a")["state"] == "deleted"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. Standalone module unit tests, fail-closed release guards & import isolation
# ---------------------------------------------------------------------------


def test_r3c_standalone_evaluate_native_health_pure_decisions():
    base = {"id": "l-1", "owner_id": "owner"}
    # Tunnel unknown starts timer without alerting
    patch, alerts = native_health.evaluate_native_health(base, 1000.0, True, {"durable": True}, None)
    assert patch == {"native_unknown_since": 1000.0}
    assert alerts == []

    # At +599s: still no alert and no redundant patch
    lease_u = {**base, **patch}
    patch2, alerts2 = native_health.evaluate_native_health(lease_u, 1599.0, True, {"durable": True}, None)
    assert patch2 == {}
    assert alerts2 == []

    # At +600s: tunnel_unknown alert fires
    patch3, alerts3 = native_health.evaluate_native_health(lease_u, 1600.0, True, {"durable": True}, None)
    assert patch3 == {}
    assert len(alerts3) == 1 and alerts3[0][0] == "tunnel_unknown"

    # Recovery clears unknown_since
    patch4, alerts4 = native_health.evaluate_native_health(lease_u, 1605.0, False, {"durable": True}, None)
    assert patch4 == {"native_unknown_since": None}
    assert alerts4 == []

    # Boolean timestamp is treated as invalid and reset cleanly
    patch_bool, _ = native_health.evaluate_native_health(
        {**base, "native_unknown_since": True}, 2000.0, True, {"durable": True}, None
    )
    assert patch_bool == {"native_unknown_since": 2000.0}

    # Plugin backup_failed alerts immediately; unsaved >=300s alerts; recovery clears error
    patch_bf, alerts_bf = native_health.evaluate_native_health(
        base, 3000.0, False, {"durable": False, "backup_failed": True}, None
    )
    assert patch_bf["native_plugin_unsaved_since"] == 3000.0
    assert "归档失败" in patch_bf["native_plugin_sync_error"]
    assert [k for k, _ in alerts_bf] == ["plugin_sync"]

    patch_un, alerts_un = native_health.evaluate_native_health(
        {**base, "native_plugin_unsaved_since": 3000.0}, 3300.0, False, {"durable": False}, None
    )
    assert "5 分钟" in patch_un["native_plugin_sync_error"]
    assert [k for k, _ in alerts_un] == ["plugin_sync"]

    patch_rec, alerts_rec = native_health.evaluate_native_health(
        {**base, "native_plugin_unsaved_since": 3000.0, "native_plugin_sync_error": "old"},
        3305.0,
        False,
        {"durable": True},
        None,
    )
    assert patch_rec == {"native_plugin_unsaved_since": None, "native_plugin_sync_error": None}
    assert alerts_rec == []


def test_r3c_standalone_module_parity_and_direct_calls(tmp_path):
    # Single-source-of-truth symbol identity
    assert native._lease_identity is native_lease_rules.lease_identity
    assert native._smart_keepalive_allowed is native_keepalive.smart_keepalive_allowed
    assert native.keepalive_lease is native_keepalive.keepalive_lease
    assert native.keepalive_active_lease is native_keepalive.keepalive_active_lease
    assert native.record_runtime_check_hint is native_keepalive.record_runtime_check_hint

    assert native.NATIVE_TUNNEL_ALERT_SECONDS == native_health.NATIVE_TUNNEL_ALERT_SECONDS
    assert native.NATIVE_PLUGIN_UNSAVED_ALERT_SECONDS == native_health.NATIVE_PLUGIN_UNSAVED_ALERT_SECONDS
    assert native.PluginSyncError is native_health.PluginSyncError
    assert native._log_native_health_failure is native_health.log_native_health_failure
    assert native._update_native_health is native_health.update_native_health
    assert native._runtime_deleted is native_health.runtime_deleted
    assert native._read_runtime_state is native_health.read_runtime_state

    assert native.NATIVE_DRAIN_TIMEOUT_SECONDS == native_drain.NATIVE_DRAIN_TIMEOUT_SECONDS
    assert native.NATIVE_DRAIN_SLICE_TIMEOUT_SECONDS == native_drain.NATIVE_DRAIN_SLICE_TIMEOUT_SECONDS
    assert native.NATIVE_DRAIN_UNREACHABLE_GRACE_SECONDS == native_drain.NATIVE_DRAIN_UNREACHABLE_GRACE_SECONDS
    assert native.NATIVE_HARD_FUSE_DRAIN_TIMEOUT_SECONDS == native_drain.NATIVE_HARD_FUSE_DRAIN_TIMEOUT_SECONDS
    assert native._quarantine_native_lease is native_drain.quarantine_native_lease
    assert native.recover_or_quarantine_lost_keys is native_drain.recover_or_quarantine_lost_keys
    assert native.native_sync_potentially_dirty is native_drain.native_sync_potentially_dirty

    # Pure dirty-state classifier
    assert native_drain.native_sync_potentially_dirty(None) is False
    assert native_drain.native_sync_potentially_dirty({"pending_files": 0, "state": "idle"}) is False
    assert native_drain.native_sync_potentially_dirty({"pending_files": 1}) is True
    assert native_drain.native_sync_potentially_dirty({"state": "degraded"}) is True

    # Direct standalone call to native_drain.ensure_native_drained without native.py
    store, repo = _make_repo(tmp_path, "standalone-drain.db")
    try:
        _, _, lease = _seed_native(repo, now=1000.0)
        outcome = native_drain.ensure_native_drained(
            repo,
            lease,
            clock=lambda: 1005.0,
            check_remote=False,
            drain_remote_fn=lambda *a, **kw: ("drained", None, {"ok": True}, []),
            is_default_drain_remote=False,
        )
        assert outcome == "allow"
        assert repo.get("leases", lease["id"], "owner")["native_sync_drained_at"] == 1005.0
    finally:
        store.engine.dispose()


def test_r3c_final_release_fail_closed_on_unexpected_drain_status_and_quarantine(tmp_path, monkeypatch):
    """Only explicit 'allow' may close SSH and call provider.delete; unexpected statuses defer."""
    store, repo = _make_repo(tmp_path, "final-fail-closed.db")
    try:
        job_a, _, lease_a = _seed_native(
            repo,
            owner="owner-a",
            lease_id="lease-fc-a",
            instance_id="inst-fc-a",
            job_id="job-fc-a",
            lease_state="cleaning_up",
            instance_state="releasing",
            job_state="cleaning_up",
            now=1000.0,
            extra_lease={"native_draining": True},
            extra_instance={"native_draining": True, "manual_stop_requested": True},
            extra_job={"requested_outcome": "completed", "claim_token": "tok-fc", "claim_until": 2000.0},
        )
        _, _, lease_b = _seed_native(
            repo,
            owner="owner-a",
            lease_id="lease-fc-b",
            instance_id="inst-fc-b",
            job_id="job-fc-b",
            lease_state="idle",
            instance_state="releasing",
            job_state="completed",
            now=1000.0,
            extra_lease={"native_draining": True},
            extra_instance={"native_draining": True, "manual_stop_requested": True},
        )
        deleted_handles: list[dict] = []
        closed_ssh: list[str] = []

        class FakeProvider:
            def inspect(self, handle):
                return {"deleted": False, "status": "present"}

            def delete(self, handle):
                deleted_handles.append(dict(handle))
                return {"deleted": True}

        monkeypatch.setattr(native, "protect_lease", lambda *a, **kw: False)
        monkeypatch.setattr(native, "close_ssh_session", lambda lease_obj: closed_ssh.append(lease_obj["id"]))
        monkeypatch.setattr(native, "ensure_native_drained", lambda *a, **kw: "unexpected_status")

        sched = Scheduler(
            repo,
            provider_factory=lambda _j: FakeProvider(),
            clock=lambda: 1000.0,
            config=GpuConfig(enabled=True, real_enabled=True),
        )
        res = sched._cleanup(repo.get("jobs", job_a["id"], "owner-a"))
        assert res["state"] == "cleaning_up"
        assert closed_ssh == []
        assert deleted_handles == []

        wd = WatchdogScheduler(
            repo,
            provider_factory=lambda _j: FakeProvider(),
            clock=lambda: 1000.0,
            config=GpuConfig(enabled=True, real_enabled=True),
        )
        monkeypatch.setattr(wd, "_inspect_runtime", lambda *a, **kw: "present")
        assert wd._cleanup_orphan_lease(repo.get("leases", lease_b["id"], "owner-a")) is False
        assert closed_ssh == []
        assert deleted_handles == []
    finally:
        store.engine.dispose()


def test_r3c_subprocess_acyclic_and_lazy_import_isolation(tmp_path):
    """Subprocess sys.modules guard: R3c leaf modules are acyclic and avoid heavy stacks;
    watchdog active keepalive tick avoids importing app.gpu.native or app.gpu.scheduler."""
    api_dir = Path(__file__).resolve().parents[2] / "api"
    env = {**os.environ, "PYTHONPATH": str(api_dir)}

    checks = [
        (
            "app.gpu.native_lease_rules",
            (
                "app.gpu.native", "app.gpu.native_keepalive", "app.gpu.native_drain",
                "app.gpu.native_health", "app.gpu.scheduler_core", "app.config", "sqlalchemy", "fastapi",
            ),
        ),
        (
            "app.gpu.native_keepalive",
            (
                "app.gpu.native",
                "app.gpu.native_health",
                "app.gpu.native_drain",
                "app.native_routes",
                "app.gpu.scheduler",
                "app.gpu.model_library",
                "fastapi",
                "starlette",
                "asyncssh",
                "PIL",
            ),
        ),
        (
            "app.gpu.native_health",
            (
                "app.gpu.native",
                "app.gpu.native_keepalive",
                "app.gpu.native_drain",
                "app.native_routes",
                "app.gpu.scheduler",
                "app.gpu.model_library",
                "fastapi",
                "starlette",
                "asyncssh",
                "PIL",
            ),
        ),
        (
            "app.gpu.native_drain",
            (
                "app.gpu.native",
                "app.native_routes",
                "app.gpu.scheduler",
                "app.gpu.model_library",
                "fastapi",
                "starlette",
                "asyncssh",
                "PIL",
            ),
        ),
    ]
    for mod_name, forbidden in checks:
        code = (
            f"import importlib, json, sys\n"
            f"importlib.import_module({mod_name!r})\n"
            f"bad = [m for m in {list(forbidden)!r} if m in sys.modules]\n"
            f"print(json.dumps(bad))\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
            timeout=20,
        )
        leaked = json.loads(proc.stdout.strip().splitlines()[-1])
        assert leaked == [], f"{mod_name} unexpectedly imported {leaked}"

    # Watchdog active keepalive tick does not import app.gpu.native or app.gpu.scheduler
    db_path = tmp_path / "wd-ka-isolation.db"
    wd_code = (
        "import json, sys\n"
        "from app.db import Store\n"
        "from app.gpu.compute import GpuConfig\n"
        "from app.gpu.repository import Repository\n"
        "from app.gpu.scheduler_watchdog import WatchdogScheduler\n"
        f"store = Store({f'sqlite:///{db_path}'!r})\n"
        "repo = Repository(store)\n"
        "repo.create('jobs', 'owner', {'state': 'running', 'provider': 'colab', 'account_id': 'a1', 'deadline_epoch': 5000.0}, record_id='j1')\n"
        "repo.create('leases', 'owner', {'state': 'active', 'provider': 'colab', 'account_id': 'a1', 'owner_job_id': 'j1', 'tunnel_endpoint': 'ep1', 'deadline_epoch': 5000.0}, record_id='l1')\n"
        "class FakeP:\n"
        "    def keep_alive(self, lease, *, run_kernel_exec=False, tfe_only=False):\n"
        "        return {'ok': True, 'tfe': 'ok:200'}\n"
        "wd = WatchdogScheduler(repo, provider_factory=lambda _j: FakeP(), clock=lambda: 1000.0, config=GpuConfig())\n"
        "wd._inspect_active_leases = lambda: {}\n"
        "wd.watchdog()\n"
        "ka = repo.get('leases', 'l1', 'owner').get('active_last_keepalive_at')\n"
        "bad = [m for m in ('app.gpu.native', 'app.gpu.scheduler', 'fastapi', 'asyncssh', 'PIL') if m in sys.modules]\n"
        "store.engine.dispose()\n"
        "print(json.dumps({'ka': ka, 'bad': bad}))\n"
    )
    proc_wd = subprocess.run(
        [sys.executable, "-c", wd_code],
        env={**env, "GPU_ACTIVE_KEEPALIVE": "1"},
        capture_output=True,
        text=True,
        check=True,
        timeout=20,
    )
    wd_out = json.loads(proc_wd.stdout.strip().splitlines()[-1])
    assert wd_out["ka"] == 1000.0
    assert wd_out["bad"] == [], f"watchdog active keepalive imported {wd_out['bad']}"
