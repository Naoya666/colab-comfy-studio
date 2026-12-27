"""Isolated Colab keep-alive, standby retention gating, and runtime probe hint helpers.

This module intentionally avoids importing ``native``, ``scheduler``, or web/SSH stacks so
watchdog ticks performing keep-alive stay lightweight and acyclic.
"""
from __future__ import annotations

import inspect
import time

from app.config import settings

from .compute import GpuConfig
from .native_lease_rules import lease_identity
from .node_persistence import env_flag


def smart_keepalive_allowed(repo, lease: dict, now: float) -> bool:
    """Return True only when a retained standby Colab lease is eligible for smart keep-alive."""
    from .instances import POOL_NATIVE, POOL_REVERSE, POOL_TRAINING, instance_pool_of

    instance_id = lease.get("instance_id")
    instance = repo.get("instances", instance_id, lease["owner_id"]) if instance_id else None
    if (
        not instance
        or lease.get("native_ready")
        or lease.get("native_draining")
        or lease.get("cleanup_claim_token")
        or instance.get("runtime_deleted")
        or instance.get("state") != "retained_idle"
        or instance.get("lease_id") != lease["id"]
        or instance.get("account_id") != lease.get("account_id")
        or instance.get("current_job_id")
        or instance.get("manual_stop_requested")
        or instance.get("cleanup_claim_token")
    ):
        return False
    pool = instance_pool_of(instance)
    mode = instance.get("retention_mode")
    if pool == POOL_REVERSE:
        if lease.get("native_comfy") or instance.get("native_comfy") or mode not in {"smart", "retain"}:
            return False
    elif pool == POOL_NATIVE:
        if not (
            instance.get("native_bootstrap_failed") is True
            and not instance.get("native_ready")
            and mode == "retain"
        ):
            return False
    elif pool == POOL_TRAINING:
        if mode not in {"smart", "retain"}:
            return False
    else:
        return False
    hard_deadline = instance.get("hard_deadline_at")
    if hard_deadline is None and lease.get("generation_timeouts"):
        hard_deadline = lease.get("deadline_epoch")
    deadlines = [
        float(lease.get("idle_deadline_at") or 0),
        float(lease.get("deadline_epoch") or 0),
        float(instance.get("idle_deadline_at") or 0),
    ]
    if hard_deadline is not None:
        deadlines.append(float(hard_deadline))
    return now < min(deadlines)


def keepalive_lease(repo, lease, clock=time.time, *, provider_factory=None, smart: bool = False):
    """Send bounded Colab TFE + proxy/kernel keep-alive only while retention gates hold."""
    if (
        not isinstance(lease, dict)
        or lease.get("provider") != "colab"
        or lease.get("state") != "idle"
        or lease.get("current_job_id")
        or lease.get("native_draining")
        or not lease.get("account_id")
    ):
        return None
    if provider_factory is None and not GpuConfig.from_env().real_enabled:
        return None
    if provider_factory is None and not (
        lease.get("tunnel_endpoint") or lease.get("proxy_url") or isinstance(lease.get("handle"), dict)
    ):
        return None
    identity = lease_identity(lease)
    if smart:
        # Refresh before sending so a pending watchdog tick observes policy
        # changes, stop requests, or a handoff that followed its snapshot.
        with repo.store.admission_lock() as acquired:
            if not acquired:
                return None
            fresh = repo.get("leases", lease["id"], lease["owner_id"])
            if (
                not fresh
                or fresh.get("state") != "idle"
                or lease_identity(fresh) != identity
                or not smart_keepalive_allowed(repo, fresh, clock())
            ):
                return None
            lease = fresh
    now = float(clock())
    deadline = lease.get("deadline_epoch")
    if deadline is not None and now >= float(deadline):
        return None
    from .colab import (
        ALLOCATION_CHANNEL_CLI,
        ALLOCATION_CHANNEL_REST,
        KEEPALIVE_INTERVAL_SECONDS,
        KEEPALIVE_RETRY_SECONDS,
        KERNEL_EXEC_INTERVAL_SECONDS,
        GoogleColabProvider,
        resolve_lease_allocation_channel,
    )

    prev_status = lease.get("native_keepalive_status")
    interval = (
        KEEPALIVE_RETRY_SECONDS
        if isinstance(prev_status, dict) and prev_status.get("ok") is False
        else KEEPALIVE_INTERVAL_SECONDS
    )
    last_keepalive = float(lease.get("native_last_keepalive_at") or 0)
    if last_keepalive > 0 and now - last_keepalive < interval:
        return None
    last_kernel_exec = float(lease.get("native_last_kernel_exec_at") or 0)
    run_kernel_exec = last_kernel_exec <= 0 or (now - last_kernel_exec) >= KERNEL_EXEC_INTERVAL_SECONDS
    lease_channel = resolve_lease_allocation_channel(lease)
    explicit_channel = lease_channel if lease_channel in {ALLOCATION_CHANNEL_CLI, ALLOCATION_CHANNEL_REST} else None
    job_stub = {
        "id": lease.get("owner_job_id"),
        "owner_id": lease["owner_id"],
        "provider": "colab",
        "account_id": lease["account_id"],
        **({"allocation_channel": explicit_channel} if explicit_channel else {}),
    }
    provider = None
    owns_provider = False
    try:
        if provider_factory is not None:
            provider = provider_factory(job_stub)
            if not hasattr(provider, "keep_alive"):
                return None
        else:
            provider = GoogleColabProvider(
                repo,
                lease["owner_id"],
                account_id=lease["account_id"],
                allocation_channel=explicit_channel,
            )
            owns_provider = True
        result = provider.keep_alive(lease, run_kernel_exec=run_kernel_exec)
    except Exception as exc:
        result = {
            "ok": False,
            "tfe": f"err:{type(exc).__name__}",
            "proxy": "skipped",
            "kernel_exec": "skipped",
            "lease_patch": {},
        }
    finally:
        if (owns_provider or isinstance(provider, GoogleColabProvider)) and hasattr(provider, "close"):
            provider.close()

    if not hasattr(repo, "store") or not hasattr(repo.store, "dispatch_lock"):
        return result
    commit_now = float(clock())
    lock = repo.store.admission_lock if smart else repo.store.dispatch_lock
    with lock() as acquired:
        if not acquired:
            return result
        fresh = repo.get("leases", lease["id"], lease["owner_id"])
        if (
            not fresh
            or fresh.get("state") != "idle"
            or fresh.get("current_job_id")
            or fresh.get("native_draining")
            or lease_identity(fresh) != identity
        ):
            return None
        fresh_deadline = fresh.get("deadline_epoch")
        if fresh_deadline is not None and commit_now >= float(fresh_deadline):
            return None
        if smart and not smart_keepalive_allowed(repo, fresh, commit_now):
            return None
        patch = dict(result.get("lease_patch") or {})
        patch["native_last_keepalive_at"] = commit_now
        if result.get("kernel_exec") == "ok":
            patch["native_last_kernel_exec_at"] = commit_now
        patch["native_keepalive_status"] = {
            "at": commit_now,
            "ok": bool(result.get("ok")),
            "tfe": result.get("tfe"),
            "proxy": result.get("proxy"),
            "kernel_exec": result.get("kernel_exec"),
        }
        repo.update("leases", fresh["id"], patch, fresh["owner_id"])
    return result


def keepalive_active_lease(repo, lease, clock=time.time, *, provider_factory=None):
    """L0: send lightweight keep-alive on active running Colab leases (CLI TFE or REST proxy)."""
    if not env_flag("GPU_ACTIVE_KEEPALIVE", settings.gpu_active_keepalive):
        return None
    if (
        not isinstance(lease, dict)
        or lease.get("provider") != "colab"
        or lease.get("state") != "active"
        or lease.get("force_stop")
        or lease.get("cleanup_claim_token")
        or not lease.get("account_id")
    ):
        return None
    from .colab import (
        ALLOCATION_CHANNEL_CLI,
        ALLOCATION_CHANNEL_REST,
        ALLOCATION_CHANNEL_REST_LEGACY,
        KEEPALIVE_INTERVAL_SECONDS,
        KEEPALIVE_RETRY_SECONDS,
        GoogleColabProvider,
        resolve_lease_allocation_channel,
    )

    lease_channel = resolve_lease_allocation_channel(lease)
    is_rest_active = (
        lease_channel in {ALLOCATION_CHANNEL_REST, ALLOCATION_CHANNEL_REST_LEGACY}
        and lease.get("allocation_confirmed") is True
    )
    if not lease.get("tunnel_endpoint") and not is_rest_active:
        return None
    if provider_factory is None and not GpuConfig.from_env().real_enabled:
        return None
    now = float(clock())
    deadline = lease.get("deadline_epoch")
    if deadline is not None and now >= float(deadline):
        return None

    prev_status = lease.get("active_keepalive_status")
    interval = (
        KEEPALIVE_RETRY_SECONDS
        if isinstance(prev_status, dict) and prev_status.get("ok") is False
        else KEEPALIVE_INTERVAL_SECONDS
    )
    last_keepalive = float(lease.get("active_last_keepalive_at") or 0)
    if last_keepalive > 0 and now - last_keepalive < interval:
        return None

    identity = lease_identity(lease)
    explicit_channel = lease_channel if lease_channel in {ALLOCATION_CHANNEL_CLI, ALLOCATION_CHANNEL_REST} else None
    job_stub = {
        "id": lease.get("owner_job_id"),
        "owner_id": lease["owner_id"],
        "provider": "colab",
        "account_id": lease["account_id"],
        **({"allocation_channel": explicit_channel} if explicit_channel else {}),
    }
    provider = None
    owns_provider = False
    try:
        if provider_factory is not None:
            provider = provider_factory(job_stub)
            if not hasattr(provider, "keep_alive"):
                return None
        else:
            provider = GoogleColabProvider(
                repo,
                lease["owner_id"],
                account_id=lease["account_id"],
                allocation_channel=explicit_channel,
            )
            owns_provider = True
        params = inspect.signature(provider.keep_alive).parameters
        if "tfe_only" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            result = provider.keep_alive(lease, run_kernel_exec=False, tfe_only=not is_rest_active)
        else:
            result = provider.keep_alive(lease, run_kernel_exec=False)
    except Exception as exc:
        result = {"ok": False, "tfe": f"err:{type(exc).__name__}", "proxy": "skipped", "kernel_exec": "skipped"}
    finally:
        if (owns_provider or isinstance(provider, GoogleColabProvider)) and hasattr(provider, "close"):
            provider.close()

    if not hasattr(repo, "store") or not hasattr(repo.store, "dispatch_lock"):
        return result
    commit_now = float(clock())
    with repo.store.dispatch_lock() as acquired:
        if not acquired:
            return result
        fresh = repo.get("leases", lease["id"], lease["owner_id"])
        if (
            not fresh
            or fresh.get("state") != "active"
            or fresh.get("force_stop")
            or fresh.get("cleanup_claim_token")
            or lease_identity(fresh) != identity
        ):
            return None
        fresh_deadline = fresh.get("deadline_epoch")
        if fresh_deadline is not None and commit_now >= float(fresh_deadline):
            return None
        status_payload = {
            "at": commit_now,
            "ok": bool(result.get("ok")),
            "tfe": result.get("tfe"),
        }
        if is_rest_active:
            status_payload["proxy"] = result.get("proxy")
        lease_patch = {
            k: v
            for k, v in (result.get("lease_patch") or {}).items()
            if k in {"proxy_url", "encrypted_proxy_token", "proxy_token_expires_at", "proxy_host_hash"}
        }
        repo.update(
            "leases",
            fresh["id"],
            {
                **lease_patch,
                "active_last_keepalive_at": commit_now,
                "active_keepalive_status": status_payload,
            },
            fresh["owner_id"],
        )
    return result


def record_runtime_check_hint(repo, lease_id: str, owner_id: str, *, now: float | None = None) -> bool:
    """Record a throttled (>=10s) hint asking _inspect_runtime to probe Colab early."""
    if not lease_id or not owner_id:
        return False
    current = time.time() if now is None else float(now)
    lease = repo.get("leases", lease_id, owner_id)
    if not lease or lease.get("state") == "deleted":
        return False
    prev = float(lease.get("provider_runtime_check_hint_at") or 0)
    if current - prev < 10.0:
        return False
    repo.update("leases", lease_id, {"provider_runtime_check_hint_at": current}, owner_id)
    return True
