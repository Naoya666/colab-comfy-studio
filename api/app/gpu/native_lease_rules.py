"""Lease identity, activity and idle duration rules shared by Native and scheduler processes."""

from . import native_idle


def lease_identity(lease: dict) -> tuple:
    """Stable identity tuple for a bound runtime lease."""
    return tuple(
        lease.get(k)
        for k in (
            "id",
            "provider",
            "owner_id",
            "owner_job_id",
            "current_job_id",
            "instance_id",
            "account_id",
            "runtime_id",
            "request_id",
            "handle",
            "tunnel_endpoint",
            "tunnel_nbh",
            "native_connection_mode",
            "domain_generation",
            "native_bootstrap_job_id",
        )
    )


def active_writes(lease: dict, now: float) -> dict:
    return {key: stamp for key, stamp in (lease.get("native_writes") or {}).items() if now - stamp < 60}


def restart_active(lease: dict) -> bool:
    return (lease.get("native_restart") or {}).get("phase") in {"checking", "syncing", "rebooting", "recovering"}


def idle_minutes(lease: dict, *, repo=None, instance: dict | None = None) -> float:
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
    from app.config import settings

    return float(settings.native_comfy_idle_minutes)
