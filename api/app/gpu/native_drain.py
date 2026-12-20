"""Isolated native ComfyUI shutdown drain gate, quarantine, key-loss recovery, and lease protection.

This module depends strictly downward on ``native_health``, ``native_keepalive``, and
``native_idle`` and never imports ``native``, ``native_routes``, ``scheduler``, or web/SSH stacks.
"""
from __future__ import annotations

import logging
import math
import time
from contextlib import nullcontext
from typing import Callable

import httpx

from app.config import settings
from app.errors import APIError

from . import native_health, native_idle, native_keepalive
from .compute import GpuConfig

log = logging.getLogger("studio.native")

NATIVE_DRAIN_TIMEOUT_SECONDS = 180.0
NATIVE_DRAIN_SLICE_TIMEOUT_SECONDS = 30.0
NATIVE_DRAIN_UNREACHABLE_GRACE_SECONDS = 30.0
NATIVE_HARD_FUSE_DRAIN_TIMEOUT_SECONDS = 10.0


class _borrow:
    def __init__(self, value):
        self.value = value

    def __enter__(self):
        return self.value

    def __exit__(self, *args):
        pass


def _default_active_writes(lease: dict, now: float) -> dict:
    return {key: stamp for key, stamp in (lease.get("native_writes") or {}).items() if now - stamp < 60}


def _default_restart_active(lease: dict) -> bool:
    return (lease.get("native_restart") or {}).get("phase") in {"checking", "syncing", "rebooting", "recovering"}


def _default_idle_minutes(lease: dict, *, repo=None, instance: dict | None = None) -> float:
    direct = native_idle.first_positive_number(
        lease.get("native_idle_minutes"),
        (instance or {}).get("retain_idle_minutes"),
    )
    if direct is not None:
        return direct
    if repo is not None and hasattr(repo, "get"):
        owner_id = lease.get("owner_id")
        for job_field in ("native_bootstrap_job_id", "owner_job_id"):
            job_id = lease.get(job_field)
            if not job_id or not owner_id:
                continue
            try:
                job = repo.get("jobs", job_id, owner_id)
            except Exception:
                job = None
            val = ((job or {}).get("execution_policy") or {}).get("retain_idle_minutes")
            parsed = native_idle.valid_positive_number(val)
            if parsed is not None:
                return parsed
    return float(settings.native_comfy_idle_minutes)


def native_sync_potentially_dirty(sync_state) -> bool:
    return isinstance(sync_state, dict) and (
        any(int(sync_state.get(field) or 0) > 0 for field in ("pending_files", "in_flight_files", "errored_files"))
        or sync_state.get("state") in {"syncing", "degraded", "error", "unknown"}
    )


def quarantine_native_lease(repo, lease: dict, reason: str, *, clock=time.time) -> None:
    """Fail-Closed: isolate native lease & instance in ``quarantined`` state and alert admin."""
    from app import telegram_notify

    owner = lease["owner_id"]
    lease_id = lease["id"]
    instance_id = lease.get("instance_id")
    now = float(clock())
    adm_lock = getattr(repo.store, "admission_lock", None)
    with repo.store.dispatch_lock() as acquired:
        if not acquired:
            return
        with (adm_lock(timeout=1.0) if adm_lock is not None else nullcontext(True)) as adm_ok:
            if not adm_ok:
                return
            fresh_lease = repo.get("leases", lease_id, owner)
            if not fresh_lease or fresh_lease.get("state") == "deleted":
                return
            if fresh_lease.get("force_stop") and fresh_lease.get("cu_fuse") != "hard_balance_floor":
                return
            already_quarantined = fresh_lease.get("state") == "quarantined"
            repo.update(
                "leases",
                lease_id,
                {
                    "state": "quarantined",
                    "quarantine_reason": reason,
                    "last_error": reason,
                    "native_draining": True,
                    "native_drain_error": reason,
                    "cleanup_claim_token": None,
                    "last_seen": now,
                },
                owner,
            )
            if instance_id:
                fresh_inst = repo.get("instances", instance_id, owner)
                if fresh_inst and fresh_inst.get("state") != "deleted":
                    repo.update(
                        "instances",
                        instance_id,
                        {
                            "state": "quarantined",
                            "quarantine_reason": reason,
                            "native_draining": True,
                            "last_error": reason,
                            "cleanup_claim_token": None,
                            "last_seen_at": now,
                        },
                        owner,
                    )
            if not already_quarantined:
                job_id = fresh_lease.get("native_bootstrap_job_id") or fresh_lease.get("owner_job_id")
                if job_id and repo.get("jobs", job_id, owner):
                    repo.event(job_id, owner, "quarantined", f"停机排空失败，实例已转入保护隔离：{reason}")
                telegram_notify.enqueue(
                    repo.store,
                    owner,
                    "instance_quarantined",
                    "原生 ComfyUI 停机排空失败，实例已进入保护隔离",
                    [
                        ("实例 / 租约", f"{str(instance_id or '—')[:12]} / {lease_id[:12]}"),
                        ("原因", reason),
                        ("建议", "请核查本地未上传文件状态；确认无须保留后可在实例中心二次强停释放 GPU"),
                    ],
                    dedupe_key=f"quarantined:native_drain:{lease_id}",
                    cooldown_seconds=1800,
                    now=now,
                )


def recover_or_quarantine_lost_keys(
    repo,
    lease: dict,
    *,
    executor_factory=None,
    clock=time.time,
) -> str:
    """Handle all-key-holders-lost on an encrypted native lease (§4.2).

    Attempts control-plane re-authentication & confidential stdin key re-delivery via
    ``MCPGPUExecutor.rekey_native_sync``. On ANY failure, preserves pending unsynced local data
    and transitions the lease/instance into fail-closed ``quarantined`` state (never falls back
    to plaintext and never deletes the VM).
    """
    if not isinstance(lease, dict) or not lease.get("id") or not lease.get("native_comfy"):
        return "ignored"
    owner = lease["owner_id"]
    lease_id = lease["id"]
    fresh_lease = repo.get("leases", lease_id, owner) or lease
    if fresh_lease.get("state") in {"deleted", "quarantined"}:
        return str(fresh_lease.get("state"))

    job_id = fresh_lease.get("native_bootstrap_job_id") or fresh_lease.get("owner_job_id")
    job = repo.get("jobs", job_id, owner) if job_id else None
    handle = fresh_lease.get("handle")
    if not isinstance(job, dict) or not isinstance(handle, dict):
        quarantine_native_lease(repo, fresh_lease, "drive_encryption_keys_lost:missing_job_or_handle", clock=clock)
        return "quarantined"

    rekey_handle = {
        **handle,
        "owner_id": owner,
        "job_id": job["id"],
        "owner_job_id": fresh_lease.get("owner_job_id") or job["id"],
    }
    executor = None
    owns_executor = False
    try:
        if executor_factory is not None:
            executor = executor_factory(job)
        else:
            from .mcp import MCPGPUExecutor

            executor = MCPGPUExecutor(repo, owner, account_id=fresh_lease.get("account_id"))
            owns_executor = True
        executor.rekey_native_sync(rekey_handle, job, fresh_lease)
        repo.event(job["id"], owner, "drive_encryption_rekeyed", "加密同步持钥进程丢失，已通过控制面重新鉴权并恢复密钥")
        return "recovered"
    except Exception as exc:
        err_tag = type(exc).__name__
        log.warning("native_drive_encryption_rekey_failed lease=%s err=%s", lease_id, err_tag)
        quarantine_native_lease(repo, fresh_lease, f"drive_encryption_keys_lost:{err_tag}", clock=clock)
        return "quarantined"
    finally:
        if owns_executor and executor is not None and getattr(executor, "_owns_client", False):
            executor.client.close()


def sync_output_completions(
    repo,
    lease,
    *,
    client=None,
    completions: list[dict] | None = None,
    backend_target_fn: Callable | None = None,
    is_default_backend_target: bool = True,
    resolve_drive_account_fn: Callable | None = None,
) -> int:
    """Pull confirmed output upload completions from VM sync daemon and bind ``by_file_id`` attribution."""
    if not lease or not lease.get("native_comfy"):
        return 0
    owner = lease["owner_id"]
    lease_id = lease["id"]
    since_seq = int(lease.get("native_sync_completions_seq") or 0)
    records = completions
    if records is None:
        if (
            client is None
            and not GpuConfig.from_env().real_enabled
            and is_default_backend_target
        ):
            return 0
        if backend_target_fn is None:
            return 0
        try:
            target = backend_target_fn(repo, owner, lease)
            url, headers = target.base_url, target.headers
            with target.client(timeout=10) if client is None else _borrow(client) as c:
                resp = c.get(
                    f"{url}/studio_native/sync/completions",
                    params={"lease_id": lease_id, "since_seq": str(since_seq), "limit": "200"},
                    headers=headers,
                    timeout=10,
                )
                if resp.status_code != 200:
                    return 0
                payload = resp.json()
                if not isinstance(payload, dict) or not isinstance(payload.get("completions"), list):
                    return 0
                records = payload["completions"]
        except Exception:
            return 0
    if not records:
        return 0
    drive_account_id = (
        resolve_drive_account_fn(repo, owner, lease=lease)
        if resolve_drive_account_fn is not None
        else lease.get("drive_account_id")
    )
    from . import native_output_attribution

    bound = native_output_attribution.bind_sync_completions(
        repo,
        owner,
        records,
        lease_id=lease_id,
        drive_account_id=drive_account_id,
    )
    max_seq = since_seq
    for item in records:
        if isinstance(item, dict):
            try:
                max_seq = max(max_seq, int(item.get("seq") or 0))
            except (TypeError, ValueError):
                continue
    if max_seq > since_seq:
        fresh = repo.get("leases", lease_id, owner)
        if fresh and int(fresh.get("native_sync_completions_seq") or 0) < max_seq:
            repo.update("leases", lease_id, {"native_sync_completions_seq": max_seq}, owner)
    return bound


def drain_remote(
    repo,
    lease: dict,
    *,
    timeout: float,
    wait_open_writes_sec: float,
    fast_mode: bool = False,
    client=None,
    backend_target_fn: Callable,
    read_runtime_state_fn: Callable = native_health.read_runtime_state,
) -> tuple[str, str | None, dict | None, list[dict]]:
    """Invoke VM ``POST /studio_native/sync/drain``.

    Returns ``(outcome, reason, sync_status, completions)`` where outcome is one of
    ``"drained"``, ``"busy"``, ``"errored"``, or ``"unreachable"``.
    """
    owner = lease["owner_id"]
    lease_id = lease["id"]
    try:
        target = backend_target_fn(repo, owner, lease)
    except APIError as exc:
        return "unreachable", f"no_backend_target:{exc.code}", None, []
    url, headers = target.base_url, target.headers
    boot_id = lease.get("native_boot_id")
    since_seq = int(lease.get("native_sync_completions_seq") or 0)
    http_timeout = max(10.0, float(timeout) + 15.0)
    try:
        with target.client(timeout=http_timeout) if client is None else _borrow(client) as c:
            if not boot_id:
                try:
                    state_doc = read_runtime_state_fn(c, url, headers, lease)
                    if isinstance(state_doc.get("boot_id"), str) and state_doc["boot_id"].strip():
                        boot_id = state_doc["boot_id"].strip()
                except Exception:
                    boot_id = None
            req_body = {
                "lease_id": lease_id,
                "timeout": float(timeout),
                "wait_open_writes_sec": float(wait_open_writes_sec),
                "fast_mode": bool(fast_mode),
                "since_seq": since_seq,
            }
            if boot_id:
                req_body["boot_id"] = boot_id
            resp = c.post(url + "/studio_native/sync/drain", headers=headers, json=req_body, timeout=http_timeout)
            try:
                data = resp.json()
            except ValueError:
                data = {}
            if not isinstance(data, dict):
                data = {}
            status_obj = data.get("status") if isinstance(data.get("status"), dict) else None
            completions = data.get("completions") if isinstance(data.get("completions"), list) else []
            reason = str(data.get("reason") or "") or None
            if resp.status_code == 200 and data.get("drained") is True:
                return "drained", None, status_obj, completions
            if resp.status_code == 409:
                if reason in {"lease_mismatch", "boot_mismatch"}:
                    return "unreachable", reason, status_obj, []
                return "busy", reason or "runtime_busy", status_obj, []
            if resp.status_code == 503:
                if reason == "errored_files" or (status_obj and int(status_obj.get("errored_files") or 0) > 0):
                    return "errored", reason or "errored_files", status_obj, []
                if reason in {"open_writes_timeout", "drain_timeout", "drain_incomplete"}:
                    return "busy", reason, status_obj, []
                return "unreachable", reason or "sync_daemon_unreachable", status_obj, []
            return "unreachable", reason or f"http_{resp.status_code}", status_obj, []
    except Exception as exc:
        return "unreachable", f"drain_request_failed:{type(exc).__name__}", None, []


def ensure_native_drained(
    repo,
    lease,
    *,
    clock=time.time,
    check_remote: bool = True,
    remote_deleted: bool = False,
    provider_factory=None,
    drain_timeout_seconds: float | None = None,
    unreachable_grace_seconds: float | None = None,
    drain_remote_fn: Callable | None = None,
    is_default_drain_remote: bool = True,
    is_default_backend_target: bool = True,
    busy_state_for_fn: Callable | None = None,
    runtime_deleted_fn: Callable = native_health.runtime_deleted,
    sync_output_completions_fn: Callable = sync_output_completions,
) -> str:
    """Unified shutdown drain gate for ALL native lease release paths.

    Returns:
      - ``"allow"``: safe to close SSH and call ``provider.delete(handle)``.
      - ``"wait"``: drain still in progress; caller must defer deletion and retry.
      - ``"quarantined"``: fail-closed quarantine triggered; caller must NOT delete VM.
    """
    if not lease or not lease.get("native_comfy"):
        return "allow"
    owner = lease["owner_id"]
    lease_id = lease["id"]
    fresh_lease = repo.get("leases", lease_id, owner) or lease
    if fresh_lease.get("state") == "deleted":
        return "allow"
    instance_id = fresh_lease.get("instance_id")
    instance = (repo.get("instances", instance_id, owner) or {}) if instance_id else {}

    if remote_deleted or fresh_lease.get("native_remote_deleted_verified_at"):
        return "allow"
    if not fresh_lease.get("native_ready"):
        sync_state = fresh_lease.get("native_drive_sync")
        if not native_sync_potentially_dirty(sync_state):
            if (
                not fresh_lease.get("native_draining")
                or fresh_lease.get("native_bootstrap_failed")
                or instance.get("native_bootstrap_failed")
            ):
                return "allow"
            if fresh_lease.get("runtime_origin") == "external_adopted" and not fresh_lease.get("kernel_id"):
                # stop() sets native_draining even before the first execution is registered.
                # Only skip the drain if we can prove bootstrap never ran on this lease.
                boot_id = fresh_lease.get("native_bootstrap_job_id")
                boot = repo.get("jobs", boot_id, owner) if boot_id else None
                if (
                    boot
                    and boot.get("lease_id") == lease_id
                    and not boot.get("execution_id")
                    and not boot.get("native_standby_retry")
                    and not sync_state
                ):
                    return "allow"

    # Already confirmed drained.
    if fresh_lease.get("native_sync_drained_at"):
        return "allow"

    now = float(clock())

    # Termination type 3: hard_balance_floor -> bounded fast drain (10s best-effort), then prioritize stop-loss.
    is_hard_fuse = (
        fresh_lease.get("cu_fuse") == "hard_balance_floor"
        or instance.get("cu_fuse") == "hard_balance_floor"
    )
    if is_hard_fuse and not fresh_lease.get("native_hard_fuse_drain_done"):
        repo.update("leases", lease_id, {"native_draining": True}, owner)
        if instance_id and instance:
            repo.update("instances", instance_id, {"native_draining": True}, owner)
        is_mock_unpatched = (
            not GpuConfig.from_env().real_enabled
            and is_default_drain_remote
            and is_default_backend_target
        )
        if is_mock_unpatched or drain_remote_fn is None:
            repo.update(
                "leases",
                lease_id,
                {"native_hard_fuse_drain_done": now, "native_sync_drained_at": now},
                owner,
            )
            return "allow"
        outcome, reason, sync_status, completions = drain_remote_fn(
            repo,
            fresh_lease,
            timeout=NATIVE_HARD_FUSE_DRAIN_TIMEOUT_SECONDS,
            wait_open_writes_sec=2.0,
            fast_mode=True,
        )
        patch = {"native_hard_fuse_drain_done": now, "native_draining": True}
        if sync_status is not None:
            patch["native_drive_sync"] = sync_status
        if outcome == "drained":
            patch["native_sync_drained_at"] = now
            patch["native_drain_error"] = None
            repo.update("leases", lease_id, patch, owner)
            if completions:
                sync_output_completions_fn(repo, fresh_lease, completions=completions)
            return "allow"
        patch["native_drain_error"] = f"hard_balance_floor_fast_drain_incomplete:{reason or outcome}"
        repo.update("leases", lease_id, patch, owner)
        job_id = fresh_lease.get("native_bootstrap_job_id") or fresh_lease.get("owner_job_id")
        if job_id and repo.get("jobs", job_id, owner):
            repo.event(
                job_id,
                owner,
                "warning",
                f"余额硬熔断快速排空未完全同步（{reason or outcome}），优先按底线止损释放实例",
            )
        from app import telegram_notify

        telegram_notify.notify_native_health_alert(
            repo,
            owner,
            lease_id=lease_id,
            instance_id=instance_id,
            kind="hard_fuse_unsynced",
            detail=f"余额硬熔断 10s 快速排空未完成（{reason or outcome}），实例已按止损底线释放，可能存在未上传文件",
            now=now,
        )
        return "allow"

    # Termination type 2: explicit force stop skips drain.
    if fresh_lease.get("force_stop") or instance.get("force_stop"):
        return "allow"

    # Already quarantined: fail-closed unless force_stop is requested.
    if fresh_lease.get("state") == "quarantined" or instance.get("state") == "quarantined":
        return "quarantined"

    # Termination type 1: normal stop -> Step A: stop new writes & record drain start timestamp.
    drain_started_at = fresh_lease.get("native_drain_started_at")
    if not isinstance(drain_started_at, (int, float)) or isinstance(drain_started_at, bool):
        drain_started_at = now
    lease_mark = {}
    if not fresh_lease.get("native_draining"):
        lease_mark["native_draining"] = True
    if fresh_lease.get("native_drain_started_at") is None:
        lease_mark["native_drain_started_at"] = drain_started_at
    if lease_mark:
        fresh_lease = repo.update("leases", lease_id, lease_mark, owner) or fresh_lease
    if instance_id and instance and not instance.get("native_draining"):
        repo.update("instances", instance_id, {"native_draining": True}, owner)

    drain_budget = float(NATIVE_DRAIN_TIMEOUT_SECONDS if drain_timeout_seconds is None else drain_timeout_seconds)
    unreachable_grace = float(
        NATIVE_DRAIN_UNREACHABLE_GRACE_SECONDS if unreachable_grace_seconds is None else unreachable_grace_seconds
    )
    elapsed = max(0.0, now - float(drain_started_at))

    # Offline / mock unit test fast path when real Colab & custom _drain_remote/backend_target hooks are not active.
    if (
        not GpuConfig.from_env().real_enabled
        and is_default_drain_remote
        and is_default_backend_target
    ):
        upstream_status, reason = (
            busy_state_for_fn(repo, owner) if busy_state_for_fn is not None else ("unknown", "unreachable")
        )
        if upstream_status == "idle":
            repo.update("leases", lease_id, {"native_sync_drained_at": now, "native_draining": True}, owner)
            return "allow"
        if upstream_status == "busy":
            if elapsed >= drain_budget:
                quarantine_native_lease(
                    repo, fresh_lease, f"native_sync_drain_timeout:{reason or 'busy'}", clock=clock
                )
                return "quarantined"
            return "wait"
        # upstream_status == "unknown"
        if check_remote and runtime_deleted_fn(repo, fresh_lease):
            repo.update(
                "leases",
                lease_id,
                {"native_ready": False, "native_draining": True, "native_remote_deleted_verified_at": now},
                owner,
            )
            return "allow"
        if elapsed >= unreachable_grace:
            quarantine_native_lease(
                repo, fresh_lease, f"native_sync_drain_unreachable:{reason or 'unknown'}", clock=clock
            )
            return "quarantined"
        return "wait"

    if elapsed >= drain_budget:
        if check_remote and runtime_deleted_fn(repo, fresh_lease):
            repo.update(
                "leases",
                lease_id,
                {"native_ready": False, "native_draining": True, "native_remote_deleted_verified_at": now},
                owner,
            )
            return "allow"
        quarantine_native_lease(repo, fresh_lease, "native_sync_drain_timeout", clock=clock)
        return "quarantined"

    # Step B: call VM /studio_native/sync/drain while keeping SSH tunnel alive.
    remaining = max(1.0, drain_budget - elapsed)
    slice_timeout = min(NATIVE_DRAIN_SLICE_TIMEOUT_SECONDS, remaining)
    open_writes_wait = min(10.0, slice_timeout)
    if drain_remote_fn is None:
        outcome, reason, sync_status, completions = "unreachable", "no_drain_hook", None, []
    else:
        outcome, reason, sync_status, completions = drain_remote_fn(
            repo,
            fresh_lease,
            timeout=slice_timeout,
            wait_open_writes_sec=open_writes_wait,
            fast_mode=False,
        )

    now_after = float(clock())
    # Step C: confirm persistence, keep waiting, or Fail-Closed quarantine.
    if outcome == "drained":
        patch = {
            "native_sync_drained_at": now_after,
            "native_draining": True,
            "native_drain_error": None,
            "native_drain_last_reason": None,
        }
        if sync_status is not None:
            patch["native_drive_sync"] = sync_status
        repo.update("leases", lease_id, patch, owner)
        if completions:
            sync_output_completions_fn(repo, fresh_lease, completions=completions)
        return "allow"

    if outcome == "errored":
        err_reason = f"native_sync_drain_errored:{reason or 'errored_files'}"
        if sync_status is not None:
            repo.update("leases", lease_id, {"native_drive_sync": sync_status}, owner)
        quarantine_native_lease(repo, fresh_lease, err_reason, clock=clock)
        return "quarantined"

    if outcome == "busy":
        patch = {"native_drain_last_reason": reason or "busy"}
        if sync_status is not None:
            patch["native_drive_sync"] = sync_status
        repo.update("leases", lease_id, patch, owner)
        if max(0.0, now_after - float(drain_started_at)) >= drain_budget:
            quarantine_native_lease(
                repo, fresh_lease, f"native_sync_drain_timeout:{reason or 'busy'}", clock=clock
            )
            return "quarantined"
        return "wait"

    # outcome == "unreachable"
    if check_remote and runtime_deleted_fn(repo, fresh_lease):
        repo.update(
            "leases",
            lease_id,
            {"native_ready": False, "native_draining": True, "native_remote_deleted_verified_at": now_after},
            owner,
        )
        return "allow"
    if max(0.0, now_after - float(drain_started_at)) >= unreachable_grace:
        quarantine_native_lease(
            repo, fresh_lease, f"native_sync_drain_unreachable:{reason or 'unreachable'}", clock=clock
        )
        return "quarantined"
    repo.update("leases", lease_id, {"native_drain_last_reason": reason or "unreachable"}, owner)
    return "wait"


def protect_lease(
    repo,
    lease: dict,
    clock=time.time,
    *,
    check_remote: bool = True,
    provider_factory=None,
    backend_target_fn: Callable | None = None,
    busy_state_for_fn: Callable | None = None,
    is_default_busy: bool = True,
    sync_plugins_fn: Callable | None = None,
    is_default_sync_plugins: bool = True,
    read_runtime_state_fn: Callable = native_health.read_runtime_state,
    sync_output_completions_fn: Callable = sync_output_completions,
    runtime_deleted_fn: Callable = native_health.runtime_deleted,
    update_health_fn: Callable = native_health.update_native_health,
    ensure_native_drained_fn: Callable | None = None,
    keepalive_lease_fn: Callable = native_keepalive.keepalive_lease,
    idle_minutes_fn: Callable = _default_idle_minutes,
    sync_idle_deadline_fn: Callable | None = None,
    active_writes_fn: Callable = _default_active_writes,
    restart_active_fn: Callable = _default_restart_active,
) -> bool:
    """Fence idle shutdown against new uploads/prompts under the existing dispatch lock."""
    if not lease.get("native_comfy"):
        return False
    if lease.get("force_stop") and lease.get("cu_fuse") != "hard_balance_floor":
        return False
    drain_gate = ensure_native_drained_fn or ensure_native_drained
    if lease.get("cu_fuse") == "hard_balance_floor" or (
        lease.get("runtime_origin") == "external_adopted"
        and lease.get("native_draining")
        and not lease.get("native_ready")
    ):
        return (
            drain_gate(
                repo,
                lease,
                clock=clock,
                check_remote=check_remote,
                provider_factory=provider_factory,
            )
            != "allow"
        )
    if lease.get("native_sync_drained_at"):
        return False
    identity = native_keepalive.lease_identity(lease)
    # Reuse the same state response for health, plugin mirroring and the busy probe.
    plugin_status = plugin_error = None
    state_payload = None
    real_enabled = GpuConfig.from_env().real_enabled
    if real_enabled and is_default_sync_plugins and is_default_busy and backend_target_fn is not None:
        try:
            target = backend_target_fn(repo, lease["owner_id"], lease)
        except APIError:
            target = None
        with (target.client(timeout=15) if target else httpx.Client(trust_env=False, timeout=15)) as shared_client:
            started = time.monotonic()
            try:
                if target is None:
                    raise ValueError("No native target")
                url, headers = target.base_url, target.headers
                state_payload = read_runtime_state_fn(shared_client, url, headers, lease)
                if not isinstance(state_payload.get("busy"), bool):
                    raise ValueError("Invalid runtime activity state")
            except (httpx.HTTPError, ValueError, APIError) as exc:
                state_payload = None
                native_health.log_native_health_failure(lease, "/studio_native/state", started, exc)
            if state_payload is not None:
                if sync_plugins_fn is not None:
                    plugin_status, plugin_error = native_health.plugin_sync_health(
                        repo, lease, shared_client, state_payload, sync_plugins_fn=sync_plugins_fn
                    )
                remote_boot_id = state_payload.get("boot_id")
                remote_drive_sync = (
                    state_payload.get("drive_sync") if isinstance(state_payload.get("drive_sync"), dict) else None
                )
                meta_patch = {}
                if (
                    isinstance(remote_boot_id, str)
                    and remote_boot_id.strip()
                    and lease.get("native_boot_id") != remote_boot_id.strip()
                ):
                    meta_patch["native_boot_id"] = remote_boot_id.strip()
                if remote_drive_sync is not None and lease.get("native_drive_sync") != remote_drive_sync:
                    meta_patch["native_drive_sync"] = remote_drive_sync
                if meta_patch:
                    lease = repo.update("leases", lease["id"], meta_patch, lease["owner_id"]) or lease
                if remote_drive_sync is not None and int(remote_drive_sync.get("completed_count") or 0) > int(
                    lease.get("native_sync_completions_seq") or 0
                ):
                    sync_output_completions_fn(repo, lease, client=shared_client)
            # The queue can still show work while the state endpoint is unavailable.
            queue_started = time.monotonic()
            if busy_state_for_fn is not None:
                upstream_status, busy_reason = busy_state_for_fn(
                    repo,
                    lease["owner_id"],
                    client=shared_client,
                    state_payload=state_payload if state_payload is not None else {},
                )
            else:
                upstream_status, busy_reason = "unknown", "unreachable"
            if state_payload is not None and upstream_status == "unknown":
                log.info(
                    "native_health lease=%s operation=/queue elapsed_s=%.3f reason=%s",
                    lease["id"],
                    time.monotonic() - queue_started,
                    busy_reason,
                )
            tunnel_unknown = state_payload is None or upstream_status == "unknown"
    else:
        if real_enabled and sync_plugins_fn is not None:
            plugin_status, plugin_error = native_health.plugin_sync_health(
                repo, lease, sync_plugins_fn=sync_plugins_fn
            )
        if busy_state_for_fn is not None:
            upstream_status, busy_reason = busy_state_for_fn(repo, lease["owner_id"])
        else:
            upstream_status, busy_reason = "unknown", "unreachable"
        tunnel_unknown = upstream_status == "unknown"
    upstream_busy = upstream_status != "idle"
    # An offline tunnel also reports "unknown" (conservative busy). It cannot veto reconciliation of
    # a VM already confirmed absent by Colab's independent control plane.
    remote_deleted = check_remote and upstream_busy and runtime_deleted_fn(repo, lease)
    retained = False
    should_drain = False
    drain_lease = lease
    with repo.store.dispatch_lock() as acquired:
        if not acquired:
            return True
        lease = repo.get("leases", lease["id"], lease["owner_id"])
        if not lease or lease.get("state") == "deleted" or native_keepalive.lease_identity(lease) != identity:
            return True
        if remote_deleted:
            repo.update(
                "leases",
                lease["id"],
                {
                    "native_ready": False,
                    "native_draining": True,
                    "native_remote_deleted_verified_at": clock(),
                },
                lease["owner_id"],
            )
            return False  # Existing scheduler cleanup still confirms deletion.
        instance = repo.get("instances", lease.get("instance_id"), lease["owner_id"]) or {}
        if lease.get("force_stop") or instance.get("force_stop"):
            return False
        if lease.get("state") == "quarantined" or instance.get("state") == "quarantined":
            return True
        manual = bool(
            instance.get("manual_stop_requested")
            or lease.get("native_draining")
            or instance.get("native_draining")
            or lease.get("state") in {"releasing", "deleting"}
            or instance.get("state") in {"releasing", "deleting", "deleted"}
        )
        expired = clock() >= float(lease.get("deadline_epoch") or float("inf"))
        update_health_fn(repo, lease, clock(), tunnel_unknown, plugin_status, plugin_error)
        if lease.get("reverse_borrow_job_id") or instance.get("reverse_borrow_job_id"):
            retained = True
        elif lease.get("cu_fuse") == "soft_daily_limit" and not manual:
            retained = (
                upstream_busy
                or bool(active_writes_fn(lease, clock()))
                or clock() - float(lease.get("native_http_heartbeat") or 0) < 30
            )
        elif not manual:
            if restart_active_fn(lease) and not expired:
                retained = True
            elif upstream_status == "busy":
                now_ts = clock()
                inherited_idle = lease.get("idle_deadline_at")
                skip_clock_bump = (
                    lease.get("native_last_busy") is not None
                    and float(lease.get("native_last_busy") or 0) < now_ts
                    and (
                        busy_reason == "plugins"
                        or (
                            busy_reason == "model_preparation"
                            and inherited_idle is not None
                            and lease.get("native_last_write") is None
                        )
                    )
                )
                patch = {"native_last_upstream_busy": True}
                if not skip_clock_bump:
                    patch["native_last_busy"] = now_ts
                    if sync_idle_deadline_fn is not None:
                        sync_idle_deadline_fn(repo, lease, instance=instance, lease_patch=patch)
                lease = repo.update("leases", lease["id"], patch, lease["owner_id"])
                retained = True
            elif upstream_status == "unknown":
                # Unreachable/errored tunnel: retain conservatively without fabricating
                # busy evidence or extending idle clocks.
                if lease.get("native_last_upstream_busy") is True:
                    lease = repo.update("leases", lease["id"], {"native_last_upstream_busy": False}, lease["owner_id"])
                retained = True
            elif clock() - float(lease.get("native_http_heartbeat") or 0) < 30:
                if lease.get("native_last_upstream_busy") is not False:
                    lease = repo.update(
                        "leases",
                        lease["id"],
                        {"native_last_upstream_busy": False},
                        lease["owner_id"],
                    )
                retained = True
            else:
                if lease.get("native_last_upstream_busy") is not False:
                    lease = repo.update(
                        "leases",
                        lease["id"],
                        {"native_last_upstream_busy": False},
                        lease["owner_id"],
                    )
                last = max(float(lease.get("native_last_busy") or 0), float(lease.get("native_last_write") or 0))
                idle_minutes = idle_minutes_fn(lease, repo=repo, instance=instance)
                idle_deadline = last + idle_minutes * 60.0
                extended_until = lease.get("native_idle_extended_until")
                if (
                    isinstance(extended_until, (int, float))
                    and not isinstance(extended_until, bool)
                    and math.isfinite(float(extended_until))
                ):
                    idle_deadline = max(idle_deadline, float(extended_until))
                deadline = lease.get("deadline_epoch")
                expired = deadline is not None and clock() >= float(deadline)
                if not expired and clock() < idle_deadline:
                    retained = True
        if not retained:
            # Re-verify under admission_lock so a concurrent InstanceService.retention() renewal is never clobbered.
            adm_lock = getattr(repo.store, "admission_lock", None)
            with (adm_lock(timeout=1.0) if adm_lock is not None else nullcontext(True)) as adm_ok:
                if not adm_ok:
                    return True
                fresh_lease = repo.get("leases", lease["id"], lease["owner_id"])
                if (
                    not fresh_lease
                    or fresh_lease.get("state") == "deleted"
                    or native_keepalive.lease_identity(fresh_lease) != identity
                ):
                    return True
                fresh_instance = (
                    repo.get("instances", fresh_lease.get("instance_id"), fresh_lease["owner_id"]) or {}
                    if fresh_lease.get("instance_id")
                    else {}
                )
                if fresh_lease.get("force_stop") or fresh_instance.get("force_stop"):
                    return False
                fresh_manual = bool(
                    fresh_instance.get("manual_stop_requested")
                    or fresh_lease.get("native_draining")
                    or fresh_instance.get("native_draining")
                    or fresh_lease.get("state") in {"releasing", "deleting"}
                    or fresh_instance.get("state") in {"releasing", "deleting", "deleted"}
                )
                fresh_cu_soft = fresh_lease.get("cu_fuse") == "soft_daily_limit"
                if not fresh_manual and not fresh_cu_soft:
                    fresh_last = max(
                        float(fresh_lease.get("native_last_busy") or 0),
                        float(fresh_lease.get("native_last_write") or 0),
                    )
                    fresh_idle_min = idle_minutes_fn(fresh_lease, repo=repo, instance=fresh_instance)
                    fresh_idle_deadline = fresh_last + fresh_idle_min * 60.0
                    fresh_ext = fresh_lease.get("native_idle_extended_until")
                    if (
                        isinstance(fresh_ext, (int, float))
                        and not isinstance(fresh_ext, bool)
                        and math.isfinite(float(fresh_ext))
                    ):
                        fresh_idle_deadline = max(fresh_idle_deadline, float(fresh_ext))
                    fresh_hard = fresh_lease.get("deadline_epoch")
                    fresh_expired = fresh_hard is not None and clock() >= float(fresh_hard)
                    if (
                        fresh_lease.get("reverse_borrow_job_id")
                        or fresh_instance.get("reverse_borrow_job_id")
                        or (restart_active_fn(fresh_lease) and not fresh_expired)
                        or (not fresh_expired and clock() < fresh_idle_deadline)
                    ):
                        lease = fresh_lease
                        retained = True
                if not retained:
                    now_drain = float(clock())
                    lease_drain_patch = {"native_draining": True}
                    if fresh_lease.get("native_drain_started_at") is None:
                        lease_drain_patch["native_drain_started_at"] = now_drain
                    drain_lease = (
                        repo.update("leases", fresh_lease["id"], lease_drain_patch, fresh_lease["owner_id"])
                        or fresh_lease
                    )
                    if fresh_lease.get("instance_id") and fresh_instance and not fresh_instance.get("native_draining"):
                        repo.update(
                            "instances",
                            fresh_lease["instance_id"],
                            {"native_draining": True},
                            fresh_lease["owner_id"],
                        )
                    should_drain = True
    if should_drain:
        drain_outcome = drain_gate(
            repo,
            drain_lease,
            clock=clock,
            check_remote=check_remote,
            remote_deleted=remote_deleted,
            provider_factory=provider_factory,
        )
        return drain_outcome != "allow"
    keepalive_lease_fn(repo, lease, clock=clock, provider_factory=provider_factory)
    return True
