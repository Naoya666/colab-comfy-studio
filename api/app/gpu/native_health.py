"""Isolated native ComfyUI health evaluation, tunnel/queue probes, and alert policy.

This module intentionally avoids importing ``native``, ``native_keepalive``, ``native_drain``,
``scheduler``, or web/SSH stacks so health decisions are independently unit-testable and acyclic.
"""
from __future__ import annotations

import logging
import time
from contextlib import nullcontext
from typing import Callable

import httpx

from .native_connection import SSH, resolve_lease_connection_mode

log = logging.getLogger("studio.native")

NATIVE_TUNNEL_ALERT_SECONDS = 600
NATIVE_PLUGIN_UNSAVED_ALERT_SECONDS = 300


class PluginSyncError(ValueError):
    """The runtime plugin manifest was invalid or its mirror could not be written."""


def runtime_deleted(repo, lease: dict) -> bool:
    """Only provider confirmation can distinguish a gone VM from a broken tunnel."""
    handle = lease.get("handle")
    if lease.get("provider") != "colab" or not lease.get("account_id") or not isinstance(handle, dict):
        return False
    from .colab import (
        ALLOCATION_CHANNEL_CLI,
        ALLOCATION_CHANNEL_REST,
        GoogleColabProvider,
        resolve_lease_allocation_channel,
        runtime_status,
    )

    try:
        handle = {
            **handle,
            "job_id": lease.get("owner_job_id"),
            "owner_job_id": lease.get("owner_job_id"),
            "inspection_lease_id": lease.get("id"),
        }
        lease_channel = resolve_lease_allocation_channel(lease)
        explicit_channel = (
            lease_channel if lease_channel in {ALLOCATION_CHANNEL_CLI, ALLOCATION_CHANNEL_REST} else None
        )
        from ..net_proxy import httpx_proxy_kwargs

        with httpx.Client(timeout=10, **httpx_proxy_kwargs("google", trust_env=True)) as client:
            provider = GoogleColabProvider(
                repo,
                lease["owner_id"],
                account_id=lease["account_id"],
                allocation_channel=explicit_channel,
                client=client,
            )
            return runtime_status(provider.inspect(handle)) == "missing"
    except Exception:
        return False  # Provider outages are not deletion evidence.


def native_proxy_healthy(repo, owner: str = "owner", client=None, *, target_resolver: Callable) -> bool:
    """Lightweight check whether the native ComfyUI tunnel responds healthy right now."""
    try:
        target = target_resolver(repo, owner)
        url, headers = target.base_url, target.headers
        with target.client(timeout=3.0) if client is None else nullcontext(client) as c:
            resp = c.get(url + "/system_stats", headers=headers)
            return resp.status_code == 200 and isinstance(resp.json().get("system"), dict)
    except Exception:
        return False


def read_runtime_state(client, url: str, headers: dict, lease: dict) -> dict:
    """Fetch ``/studio_native/state`` and enforce lease_id binding when reported or over SSH."""
    response = client.get(url + "/studio_native/state", headers=headers)
    response.raise_for_status()
    state_payload = response.json()
    if not isinstance(state_payload, dict):
        raise ValueError("Invalid runtime state payload")
    expected_lease_id = lease.get("id")
    if isinstance(expected_lease_id, str) and expected_lease_id and (
        "lease_id" in state_payload or resolve_lease_connection_mode(lease) == SSH
    ):
        remote_lease_id = state_payload.get("lease_id")
        if not isinstance(remote_lease_id, str) or remote_lease_id.strip() != expected_lease_id:
            raise ValueError(
                f"Runtime state lease_id mismatch: expected {expected_lease_id}, got {remote_lease_id!r}"
            )
    return state_payload


def probe_busy_state(
    client=None,
    *,
    repo=None,
    owner: str = "owner",
    state_payload=None,
    fresh: bool = False,
    target_resolver: Callable,
) -> tuple[str, str | None]:
    """Distinguish confirmed busy, confirmed idle, and unreachable/unknown upstream state.

    Returns ``(status, reason)`` where ``status`` is ``"busy"``, ``"idle"``, or ``"unknown"``.
    """
    try:
        target = target_resolver(repo, owner)
        url, headers = target.base_url, target.headers
        with target.client(timeout=8) if client is None else nullcontext(client) as c:
            q = c.get(url + "/queue", headers=headers)
            q.raise_for_status()
            data = q.json()
            if not isinstance(data.get("queue_running"), list) or not isinstance(data.get("queue_pending"), list):
                return "unknown", "queue_malformed"
            if data["queue_running"] or data["queue_pending"]:
                return "busy", "queue"
            if state_payload is None:
                state_path = "/studio_native/state?fresh=1" if fresh else "/studio_native/state"
                state = c.get(url + state_path, headers=headers)
                state.raise_for_status()
                state_payload = state.json()
            if target.session_ref and (
                not isinstance(state_payload, dict)
                or state_payload.get("lease_id") != target.session_ref.lease_id
            ):
                return "unknown", "lease_identity"
            if not isinstance(state_payload, dict):
                return "unknown", "state_malformed"
            plugins = state_payload.get("plugins")
            if fresh:
                if isinstance(plugins, dict):
                    if plugins.get("durable") is False or plugins.get("backup_failed") is True:
                        return "busy", "plugins_unsynced"
                drive_sync = state_payload.get("drive_sync")
                if isinstance(drive_sync, dict):
                    if drive_sync.get("ok") is False or any(
                        int(drive_sync.get(k) or 0) > 0
                        for k in ("uploads_queued", "uploads_in_progress", "errored_files", "open_writes")
                    ):
                        return "busy", "drive_sync"
            flag = state_payload.get("busy")
            if flag is False:
                return "idle", None
            reason = state_payload.get("busy_reason")
            # Sticky startup/dependency plugin errors leave plugins.durable=True and
            # backup_failed=False; older runtimes still report busy_reason="plugins".
            # Do not treat an already-durable plugin error as active work.
            if (
                flag is True
                and reason == "plugins"
                and isinstance(plugins, dict)
                and plugins.get("durable") is True
                and plugins.get("backup_failed") is not True
            ):
                return "idle", None
            if flag is True and reason != "unknown":
                return "busy", str(reason) if reason is not None else None
            return "unknown", str(reason or "unknown")
    except Exception:
        return "unknown", "unreachable"


def log_native_health_failure(lease: dict, operation: str, started: float, exc: BaseException) -> None:
    status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
    log.info(
        "native_health lease=%s operation=%s elapsed_s=%.3f error=%s http_status=%s",
        lease["id"],
        operation,
        time.monotonic() - started,
        type(exc).__name__,
        status,
    )


def plugin_sync_health(
    repo,
    lease: dict,
    client=None,
    state_payload=None,
    *,
    sync_plugins_fn: Callable,
) -> tuple[dict | None, str | None]:
    started = time.monotonic()
    try:
        return sync_plugins_fn(repo, lease, client=client, state_payload=state_payload), None
    except Exception as exc:
        log_native_health_failure(lease, "plugin_metadata_sync", started, exc)
        status = state_payload.get("plugins") if state_payload is not None else None
        return status, str(exc) if isinstance(exc, PluginSyncError) else None


def evaluate_native_health(
    lease: dict,
    now: float,
    tunnel_unknown: bool,
    plugin_status,
    plugin_error: str | None,
) -> tuple[dict, list[tuple[str, str]]]:
    """Pure health threshold decision: return ``(lease_patch, [(alert_kind, detail), ...])``."""
    patch: dict = {}
    unknown_since = lease.get("native_unknown_since")
    if tunnel_unknown:
        if not isinstance(unknown_since, (int, float)) or isinstance(unknown_since, bool):
            unknown_since = now
            patch["native_unknown_since"] = now
    elif unknown_since is not None:
        patch["native_unknown_since"] = None

    status = plugin_status if isinstance(plugin_status, dict) else {}
    unsaved_since = None
    if status.get("durable") is False:
        unsaved_since = lease.get("native_plugin_unsaved_since")
        if not isinstance(unsaved_since, (int, float)) or isinstance(unsaved_since, bool):
            unsaved_since = now
            patch["native_plugin_unsaved_since"] = now
    elif lease.get("native_plugin_unsaved_since") is not None:
        patch["native_plugin_unsaved_since"] = None

    effective_plugin_error = plugin_error
    if status.get("backup_failed") is True:
        effective_plugin_error = "Colab 报告自定义节点归档失败，请查看插件持久化状态"
    elif (
        not effective_plugin_error
        and unsaved_since is not None
        and now - unsaved_since >= NATIVE_PLUGIN_UNSAVED_ALERT_SECONDS
    ):
        effective_plugin_error = "Colab 连续至少 5 分钟报告自定义节点改动尚未持久化"
    if lease.get("native_plugin_sync_error") != effective_plugin_error:
        patch["native_plugin_sync_error"] = effective_plugin_error

    alerts: list[tuple[str, str]] = []
    if tunnel_unknown and unknown_since is not None and now - unknown_since >= NATIVE_TUNNEL_ALERT_SECONDS:
        mins = int(round((now - unknown_since) / 60))
        alerts.append(("tunnel_unknown", f"已连续约 {mins} 分钟无法读取原生 ComfyUI 状态"))
    if effective_plugin_error:
        alerts.append(("plugin_sync", effective_plugin_error))
    return patch, alerts


def update_native_health(repo, lease: dict, now: float, tunnel_unknown: bool, plugin_status, plugin_error) -> None:
    """Persist health timer/error transitions on the lease and emit deduplicated health alerts."""
    from app import telegram_notify

    patch, alerts = evaluate_native_health(lease, now, tunnel_unknown, plugin_status, plugin_error)
    if patch:
        repo.update("leases", lease["id"], patch, lease["owner_id"])

    for kind, detail in alerts:
        telegram_notify.notify_native_health_alert(
            repo,
            lease["owner_id"],
            lease_id=lease["id"],
            instance_id=lease.get("instance_id"),
            kind=kind,
            detail=detail,
            now=now,
        )
