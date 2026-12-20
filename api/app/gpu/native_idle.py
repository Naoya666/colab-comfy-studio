"""Pure calculation helpers for native ComfyUI idle deadlines and instance sync guards.

This module intentionally has zero repository, configuration, or FastAPI dependencies so
callers can resolve idle-minute fallbacks under their own locking/session boundaries and
share one deterministic calculation rule across listing, renewal, restart, and reclamation.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

INACTIVE_LEASE_STATES = ("deleted", "quarantined", "releasing", "deleting")
INACTIVE_INSTANCE_STATES = frozenset({"deleted", "releasing", "cleanup_pending", "quarantined"})
NON_SYNCABLE_INSTANCE_STATES = frozenset({"deleted", "releasing", "cleanup_pending", "quarantined", "transferring"})
INSTANCE_SYNC_MIN_DELTA_SECONDS = 1.0


def valid_finite_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        num = float(value)
        if math.isfinite(num):
            return num
    return None


def valid_positive_number(value: Any) -> float | None:
    num = valid_finite_number(value)
    if num is not None and num > 0:
        return num
    return None


def first_positive_number(*candidates: Any) -> float | None:
    for candidate in candidates:
        num = valid_positive_number(candidate)
        if num is not None:
            return num
    return None


def is_idle_deadline_eligible(
    lease: Mapping[str, Any] | None,
    *,
    instance: Mapping[str, Any] | None = None,
) -> bool:
    if not isinstance(lease, Mapping):
        return False
    if (
        not lease.get("native_comfy")
        or not lease.get("native_ready")
        or lease.get("native_bootstrap_failed")
        or lease.get("state") in INACTIVE_LEASE_STATES
    ):
        return False
    if isinstance(instance, Mapping) and (
        instance.get("native_bootstrap_failed")
        or instance.get("runtime_deleted")
        or instance.get("state") in INACTIVE_INSTANCE_STATES
    ):
        return False
    return True


def compute_idle_deadline(
    lease: Mapping[str, Any] | None,
    *,
    instance: Mapping[str, Any] | None = None,
    idle_minutes: float | None = None,
    resolve_idle_minutes: Callable[[], float] | None = None,
) -> float | None:
    """Compute the live idle reclamation deadline for an active native ComfyUI lease."""
    if not is_idle_deadline_eligible(lease, instance=instance):
        return None
    assert isinstance(lease, Mapping)

    activity_candidates = [
        num
        for raw in (lease.get("native_last_busy"), lease.get("native_last_write"))
        if (num := valid_finite_number(raw)) is not None
    ]
    base_candidates: list[float] = []
    if activity_candidates:
        last = max(activity_candidates)
        if idle_minutes is not None:
            resolved_minutes = float(idle_minutes)
        elif resolve_idle_minutes is not None:
            resolved_minutes = float(resolve_idle_minutes())
        else:
            raise ValueError("idle_minutes or resolve_idle_minutes is required when activity timestamps exist")
        base_candidates.append(last + resolved_minutes * 60.0)

    extended_until = valid_finite_number(lease.get("native_idle_extended_until"))
    if extended_until is not None:
        base_candidates.append(extended_until)

    if not base_candidates:
        return None

    deadline = max(base_candidates)
    inst_map = instance if isinstance(instance, Mapping) else {}
    hard_candidates = [
        num
        for raw in (
            lease.get("deadline_epoch"),
            lease.get("hard_deadline_at"),
            inst_map.get("hard_deadline_at"),
        )
        if (num := valid_positive_number(raw)) is not None
    ]
    if hard_candidates:
        deadline = min(deadline, min(hard_candidates))
    return deadline


def should_sync_instance_idle_deadline(
    lease: Mapping[str, Any],
    instance: Mapping[str, Any] | None,
    *,
    new_deadline: float,
    min_delta_seconds: float = INSTANCE_SYNC_MIN_DELTA_SECONDS,
) -> bool:
    """Return True iff syncing ``new_deadline`` onto ``instance`` is safe and meaningful."""
    instance_id = lease.get("instance_id")
    if (
        not isinstance(instance_id, str)
        or not instance_id
        or not isinstance(instance, Mapping)
        or instance.get("id") != instance_id
        or instance.get("lease_id") not in (None, lease.get("id"))
        or instance.get("state") in NON_SYNCABLE_INSTANCE_STATES
        or instance.get("manual_stop_requested")
        or instance.get("native_draining")
        or instance.get("native_bootstrap_failed")
    ):
        return False
    old_idle = valid_finite_number(instance.get("idle_deadline_at"))
    return old_idle is None or abs(new_deadline - old_idle) >= min_delta_seconds
