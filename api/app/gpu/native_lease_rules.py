"""Shared rules for identifying a bound runtime lease."""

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
