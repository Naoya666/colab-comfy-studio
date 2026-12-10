"""Connection modes persisted independently of the owner's current setup."""

from collections.abc import Mapping
from dataclasses import dataclass

SSH = "native_ssh"
CLOUDFLARE = "cloudflare_tunnel"
MODES = (SSH, CLOUDFLARE)
START_TIMEOUT = 60


def resolve_lease_connection_mode(record: Mapping | None) -> str:
    record = record or {}
    snapshot = record.get("snapshot") if isinstance(record.get("snapshot"), Mapping) else {}
    if (
        record.get("job_kind") == "fizgig_native"
        or record.get("workflow_key") == "tool/fizgig-native"
        or record.get("fizgig_native") is True
        or snapshot.get("fizgig_native") is True
    ):
        return SSH
    mode = (record.get("native_connection_mode")
            or (record.get("execution_policy") or {}).get("native_connection_mode")
            or snapshot.get("native_connection_mode"))
    return mode if mode in MODES else CLOUDFLARE


@dataclass(frozen=True)
class NativeSshSessionRef:
    lease_id: str
    domain_generation: int
    native_bootstrap_job_id: str

    @classmethod
    def from_lease(cls, lease):
        if resolve_lease_connection_mode(lease) == SSH and lease.get("native_bootstrap_job_id"):
            return cls(lease["id"], int(lease.get("domain_generation") or 0), lease["native_bootstrap_job_id"])
        return None

    @property
    def path(self):
        return f"/_internal/native-ssh/{self.lease_id}/{self.domain_generation}/{self.native_bootstrap_job_id}"


@dataclass(frozen=True)
class NativeProbe:
    status: str
    error_code: str | None = None
    error_message: str | None = None
    http_status: int | None = None
    last_error_code: str | None = None


def startup_deadline(job, lease):
    started = (job or {}).get("native_proxy_wait_started")
    if started is None:
        return None
    return min(
        float(started) + START_TIMEOUT,
        *(float(value) for value in (
            job.get("deadline_epoch"), lease.get("deadline_epoch"), job.get("native_session_deadline_epoch"),
        ) if value is not None),
        float("inf"),
    )
