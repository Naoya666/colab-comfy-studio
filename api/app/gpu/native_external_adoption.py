"""Manual discovery and atomic full-control adoption of external Colab runtimes for Native ComfyUI.

Design & security invariants (see docs/specs/NATIVE_COMFYUI_EXTERNAL_RUNTIME_ADOPTION.md):
- Discovery is strictly read-only: only GET /tun/m/assignments, zero DB/VM mutations.
- Never calls /tun/m/assign.
- Candidate tokens are server-signed (120s TTL) with a two-layer HMAC:
  * outer tag verifies (owner, account_id, expiry, digest_prefix) BEFORE any upstream call
  * full tag verifies (auth_subject, drive_account_id, target_digest) against fresh assignments
- Raw endpoint, proxy URL, proxy token, and full candidate credentials are never logged or
  stored in events/errors/frontend storage.
- DB transaction commit is the exact adoption control handoff point: all records (job,
  instance, lease with unique adopted_endpoint_key, CU session, audit event) commit atomically
  in one transaction; any failure rolls back completely without calling remote unassign.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import json
import logging
import os
import time
import uuid
from collections.abc import Callable, Mapping
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.config import settings
from app.db import SettingRow, utc_isoformat, utcnow
from app.errors import APIError
from app.security import decrypt_secret, encrypt_secret

from . import ccu, native, native_admission, recovery
from .account_admission import _require_colab_account
from .account_health import (
    account_allows_allocation_spec,
    account_credential,
    account_error,
    require_drive_account,
)
from .accounts import AccountService
from .colab import ColabError, GoogleColabProvider
from .cu_guard import CuGuardService
from .hashing import digest
from .instances import (
    POOL_NATIVE,
    instance_pool_of,
)
from .mcp import _make_colab_http_client
from .native_ssh import proxy_host
from .rates import dynamic_rate_map, minute_rate
from .repository import (
    GpuEventRow,
    GpuInstanceRow,
    GpuJobRow,
    GpuLeaseRow,
)
from .specs import spec_id, spec_key

log = logging.getLogger("studio.native.adopt")

RUNTIME_ORIGIN_EXTERNAL_ADOPTED = "external_adopted"
CANDIDATE_VERSION = "v1"
CANDIDATE_TTL_SECONDS = 120
_SUPPORTED_NATIVE_GPUS = frozenset({"T4", "L4", "A100", "V100", "H100", "G4", "P100", "P4", "K80"})
_NOT_ADOPTED_REMINDER = "尚未接管，实例仍由你管理，可能继续计费"

ADOPT_ALLOWED_FIELDS = frozenset(
    {
        "account_id",
        "candidate_id",
        "confirm_full_control",
        "retain_idle_minutes",
        "max_runtime_minutes",
        "plugin_generation",
        "model_storage_mode",
        "cache_gb",
        "cache_max_age_minutes",
    }
)

_REASON_MESSAGES: dict[str, str] = {
    "RUNTIME_SPEC_UNKNOWN": "实例硬件规格信息缺失或未知，无法接管",
    "RUNTIME_NOT_GPU": "非 GPU 实例（CPU/TPU），原生 ComfyUI 仅支持接管 GPU 运行时",
    "RUNTIME_SPEC_UNSUPPORTED": "当前 GPU 规格不受原生 ComfyUI 支持",
    "ACCOUNT_SPEC_ALLOCATION_DISABLED": "该账号未开启此 GPU 规格的使用策略，请在账号设置中调整",
    "RUNTIME_PROXY_UNAVAILABLE": "代理连接信息缺失或地址不受信任，无法接管",
    "DUPLICATE_RUNTIME_IDENTITY": "上游清单返回重复实例标识，请先在 Colab 核对",
    "RUNTIME_HISTORICAL_ORPHAN": "匹配到历史遗留记录，请先在监控与实例页核对清理",
    "RUNTIME_CLEANUP_PENDING": "该实例正在释放或等待远端核对，不可重复接管",
    "RUNTIME_QUARANTINED": "该实例处于保护隔离状态，请先在实例中心处理",
    "RUNTIME_ALREADY_ADOPTED": "该远端实例已被 Studio 接管或占用",
    "ACCOUNT_ALLOCATION_PENDING": "该账号存在结果未决的分配请求，请先等待核对完成",
    "DRIVE_ACCOUNT_NOT_CONNECTED": "该算力账号未绑定可用的 Google Drive，请先在账号设置中绑定",
    "DRIVE_ACCOUNT_REAUTH_REQUIRED": "关联的 Google Drive 授权已失效，请先重新授权",
    "DRIVE_ENCRYPTION_EXTERNAL_ADOPTION_FORBIDDEN": "客户端加密模式已启用或作用域存在受保护密文，外部接管实例无法证明独占清理边界，禁止接管并禁止下发密钥",
    "DRIVE_ENCRYPTION_VAULT_ERROR": "当前 Drive 作用域的客户端加密密钥环异常，已阻止外部接管",
    "ACTIVE_MIGRATION_CONFLICT": "当前 Drive 作用域存在进行中或暂停中的加密迁移任务，禁止接管外部实例",
}


def external_adoption_enabled() -> bool:
    raw = os.getenv("NATIVE_EXTERNAL_ADOPTION_ENABLED")
    if raw is not None and raw.strip() != "":
        val = raw.strip().lower()
        if val in {"1", "true", "yes", "on"}:
            return True
        if val in {"0", "false", "no", "off"}:
            return False
    return bool(getattr(settings, "native_external_adoption_enabled", False))


def is_external_adopted(record: Mapping[str, Any] | None) -> bool:
    if not isinstance(record, Mapping):
        return False
    if record.get("runtime_origin") == RUNTIME_ORIGIN_EXTERNAL_ADOPTED:
        return True
    snap = record.get("snapshot")
    if isinstance(snap, Mapping) and snap.get("runtime_origin") == RUNTIME_ORIGIN_EXTERNAL_ADOPTED:
        return True
    policy = record.get("execution_policy")
    if isinstance(policy, Mapping) and policy.get("runtime_origin") == RUNTIME_ORIGIN_EXTERNAL_ADOPTED:
        return True
    return False


def endpoint_occupancy_key(endpoint: str) -> str:
    return "colab:" + hashlib.sha256(endpoint.encode("utf-8")).hexdigest()[:48]


def format_endpoint_hint(endpoint: str, tail_len: int = 4) -> str:
    if not isinstance(endpoint, str) or not endpoint:
        return "未知"
    clamped = max(4, min(12, tail_len))
    return f"…{endpoint[-clamped:]}" if len(endpoint) > clamped else f"…{endpoint}"


def _signing_secret() -> bytes:
    secret = settings.session_secret or settings.encryption_key
    if not secret:
        raise APIError("NATIVE_CONFIG", "服务端缺少签名密钥（SESSION_SECRET 或 ENCRYPTION_KEY）", 503)
    return secret.encode("utf-8")


def _extract_started_at(row: Mapping[str, Any]) -> str | None:
    for key in ("startedAt", "started_at", "createdAt", "created_at", "assignedAt", "assigned_at", "createTime"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val > 0:
            try:
                from datetime import datetime, timezone

                return datetime.fromtimestamp(float(val), tz=timezone.utc).isoformat().replace("+00:00", "Z")
            except (OverflowError, OSError, ValueError):
                return None
    return None


def _extract_created_id(row: Mapping[str, Any]) -> str | None:
    for key in ("createdAt", "created_at", "startedAt", "started_at", "assignedAt", "assigned_at", "createTime", "assignmentId", "id"):
        val = row.get(key)
        if isinstance(val, (str, int, float)) and not isinstance(val, bool) and str(val).strip():
            return f"{key}:{str(val).strip()}"
    return None


def _memory_tier_label(spec: Mapping[str, Any] | None) -> str:
    if not isinstance(spec, Mapping):
        return "未知"
    shape = str(spec.get("shape") or "").upper()
    if shape == "SHAPE_HIGHMEM":
        return "高内存"
    if shape == "SHAPE_STANDARD":
        return "标准内存"
    return "未知"


def _spec_display_label(spec: Mapping[str, Any] | None) -> str:
    if not isinstance(spec, Mapping):
        return "未知"
    variant = str(spec.get("variant") or "").upper()
    accel = str(spec.get("accelerator") or "").upper()
    shape = str(spec.get("shape") or "").upper()
    if variant == "VARIANT_CPU" or accel in {"", "NONE", "CPU"}:
        return "CPU HighMem" if shape == "SHAPE_HIGHMEM" else "CPU"
    if variant == "VARIANT_TPU":
        return f"TPU {accel}" if accel else "TPU"
    if shape == "SHAPE_HIGHMEM":
        return f"{accel} HighMem"
    return accel or "未知"


def _compute_target_digest(
    endpoint: str,
    canonical_spec: Mapping[str, Any] | None,
    nbh: str | None,
    created_id: str | None,
) -> str:
    payload = {
        "endpoint": endpoint,
        "spec": dict(canonical_spec) if isinstance(canonical_spec, Mapping) else None,
        "nbh": nbh or None,
        "created_id": created_id or None,
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _account_auth_subject(
    repo,
    owner: str,
    account_id: str,
    *,
    credentials: list[dict] | None = None,
    account_row: dict | None = None,
) -> str:
    creds = credentials if credentials is not None else repo.list("credentials", owner)
    colab_cred = account_credential({"id": account_id, "owner_id": owner}, "colab", creds)
    acct = account_row if account_row is not None else repo.get("accounts", account_id, owner)
    refresh_fp = ""
    if colab_cred and isinstance(colab_cred.get("encrypted_refresh_token"), str) and colab_cred["encrypted_refresh_token"]:
        try:
            raw_refresh = decrypt_secret(colab_cred["encrypted_refresh_token"])
            refresh_fp = hashlib.sha256(raw_refresh.encode("utf-8")).hexdigest()[:24]
        except Exception:
            refresh_fp = hashlib.sha256(colab_cred["encrypted_refresh_token"].encode("utf-8")).hexdigest()[:24]
    parts = {
        "cred_id": (colab_cred or {}).get("id") or "",
        "auth_channel": (colab_cred or {}).get("auth_channel") or "",
        "client_id": (colab_cred or {}).get("client_id") or "",
        "cred_email": (colab_cred or {}).get("email") or (colab_cred or {}).get("sub") or "",
        "acct_email": (acct or {}).get("email") or (acct or {}).get("google_email") or "",
        "refresh_fp": refresh_fp,
    }
    raw = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:32]


def _sign_candidate(
    *,
    expires_at: int,
    owner: str,
    account_id: str,
    auth_subject: str,
    drive_account_id: str,
    target_digest: str,
) -> str:
    secret = _signing_secret()
    digest16 = target_digest[:16]
    outer_msg = f"outer|{CANDIDATE_VERSION}|{expires_at}|{owner}|{account_id}|{digest16}".encode("utf-8")
    outer_sig = hmac.new(secret, outer_msg, hashlib.sha256).hexdigest()[:16]
    full_msg = (
        f"full|{CANDIDATE_VERSION}|{expires_at}|{owner}|{account_id}|{auth_subject}|{drive_account_id}|{target_digest}"
    ).encode("utf-8")
    full_sig = hmac.new(secret, full_msg, hashlib.sha256).hexdigest()[:32]
    return f"{CANDIDATE_VERSION}.{expires_at}.{digest16}.{outer_sig}.{full_sig}"


def _parse_and_verify_outer(candidate_id: str, *, owner: str, account_id: str) -> tuple[int, str, str]:
    if not isinstance(candidate_id, str):
        raise APIError("CANDIDATE_INVALID", "候选实例凭据无效，请刷新列表后重试", 403)
    parts = candidate_id.strip().split(".")
    if len(parts) != 5 or parts[0] != CANDIDATE_VERSION:
        raise APIError("CANDIDATE_INVALID", "候选实例凭据无效，请刷新列表后重试", 403)
    _, exp_str, digest16, outer_sig, full_sig = parts
    if not exp_str.isdigit() or len(digest16) != 16 or len(outer_sig) != 16 or len(full_sig) != 32:
        raise APIError("CANDIDATE_INVALID", "候选实例凭据无效，请刷新列表后重试", 403)
    expires_at = int(exp_str)
    secret = _signing_secret()
    outer_msg = f"outer|{CANDIDATE_VERSION}|{expires_at}|{owner}|{account_id}|{digest16}".encode("utf-8")
    expected_outer = hmac.new(secret, outer_msg, hashlib.sha256).hexdigest()[:16]
    if not hmac.compare_digest(outer_sig, expected_outer):
        raise APIError("CANDIDATE_INVALID", "候选实例凭据校验失败，请刷新列表后重新确认", 403)
    return expires_at, digest16, full_sig


def _verify_full_signature(
    *,
    expires_at: int,
    owner: str,
    account_id: str,
    auth_subject: str,
    drive_account_id: str,
    target_digest: str,
    expected_digest16: str,
    expected_full_sig: str,
) -> bool:
    if not hmac.compare_digest(target_digest[:16], expected_digest16):
        return False
    secret = _signing_secret()
    full_msg = (
        f"full|{CANDIDATE_VERSION}|{expires_at}|{owner}|{account_id}|{auth_subject}|{drive_account_id}|{target_digest}"
    ).encode("utf-8")
    computed = hmac.new(secret, full_msg, hashlib.sha256).hexdigest()[:32]
    return hmac.compare_digest(computed, expected_full_sig)


def _has_pending_account_allocation(all_leases: list[dict], all_jobs: list[dict], account_id: str) -> bool:
    """Return True if this account has an in-flight or unconfirmed allocation whose remote endpoint is unresolved."""
    for lease in all_leases:
        if lease.get("account_id") != account_id or lease.get("provider") == "mock":
            continue
        state = lease.get("state")
        if state in {"deleted", "quarantined"}:
            continue
        has_known_endpoint = bool(lease.get("tunnel_endpoint"))
        if state == "creating":
            return True
        if not has_known_endpoint and (
            lease.get("tunnel_post_sent")
            or (int(lease.get("create_attempts") or 0) > 0 and not lease.get("operation_done"))
            or (state in {"cleanup_pending", "releasing", "deleting"} and lease.get("allocation_confirmed") is not True)
        ):
            return True
    for job in all_jobs:
        if job.get("account_id") != account_id or job.get("provider") == "mock":
            continue
        if job.get("state") in {"allocating"}:
            return True
    return False


def _workspace_write_lock_active(repo, owner: str, *, session=None, now: float | None = None) -> bool:
    if session is None:
        return bool(native.active_workspace_write_lock(repo, owner, now=now))
    row = session.scalar(
        select(SettingRow).where(
            SettingRow.id == native._workspace_lock_key(owner),
            SettingRow.owner_id == owner,
        )
    )
    if row is None or not isinstance(row.data, dict) or not row.data.get("lock_id"):
        return False
    check_now = time.time() if now is None else float(now)
    try:
        expires_at = float(row.data.get("expires_at") or 0)
    except (TypeError, ValueError):
        return False
    return expires_at > check_now


def _detect_native_slot_conflict(repo, owner: str, *, session=None) -> dict[str, Any] | None:
    """Detect any blocking native slot occupancy without cancelling or mutating anything."""
    if session is not None:
        jobs = [repo._row(r) for r in session.scalars(select(GpuJobRow).where(GpuJobRow.owner_id == owner)).all()]
        leases = [repo._row(r) for r in session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner)).all()]
        instances = [
            repo._row(r) for r in session.scalars(select(GpuInstanceRow).where(GpuInstanceRow.owner_id == owner)).all()
        ]
    else:
        jobs = repo.list("jobs", owner)
        leases = repo.list("leases", owner)
        instances = repo.list("instances", owner)

    if _workspace_write_lock_active(repo, owner, session=session):
        return {
            "code": "NATIVE_WORKSPACE_LOCKED",
            "message": "离线工作流或插件管理正在写入 Drive，请数秒后重试接管",
            "action": "wait",
        }

    for inst in instances:
        if inst.get("state") == "deleted":
            continue
        if inst.get("state") == "transferring" and (inst.get("transfer_state") or {}).get("to_pool") == POOL_NATIVE:
            return {
                "code": "NATIVE_ACTIVE",
                "message": "已有 GPU 实例正在转移至原生域，请等待转移完成后再接管",
                "action": "instances",
                "instance_id": inst["id"],
            }
        if inst.get("state") == "quarantined" and instance_pool_of(inst) == POOL_NATIVE:
            return {
                "code": "NATIVE_ACTIVE",
                "message": "原生域存在保护隔离中的实例，请先在实例中心处理后再接管",
                "action": "instances",
                "instance_id": inst["id"],
            }

    for job in jobs:
        if (job.get("snapshot") or {}).get("native_comfy") and job.get("state") not in native.TERMINAL:
            return {
                "code": "NATIVE_ACTIVE",
                "message": "已有正在运行或启动中的原生 ComfyUI 任务，请先停止或取消后再接管",
                "action": "stop_current",
                "job_id": job["id"],
                "instance_id": job.get("instance_id"),
            }

    for lease in leases:
        if not lease.get("native_comfy"):
            continue
        state = lease.get("state")
        if state in {"deleted", "quarantined"}:
            continue
        if state in {"releasing", "deleting", "cleanup_pending"}:
            return {
                "code": "NATIVE_ACTIVE",
                "message": "旧原生实例正在释放或核对远端状态中，请等待释放完成后再接管",
                "action": "instances",
                "instance_id": lease.get("instance_id"),
            }
        inst = next((i for i in instances if i["id"] == lease.get("instance_id")), None)
        if inst and inst.get("native_bootstrap_failed") is True and state == "idle":
            return {
                "code": "NATIVE_ACTIVE",
                "message": "原生域存在启动失败待命实例，请先原地重试或停止释放该待命卡后再接管外部实例",
                "action": "stop_standby",
                "instance_id": inst["id"],
            }
        return {
            "code": "NATIVE_ACTIVE",
            "message": "已有活动中的原生 ComfyUI 实例，请先停止当前实例后再接管外部实例",
            "action": "stop_current",
            "instance_id": lease.get("instance_id"),
        }

    plans = recovery.list_plans_in_tx(session, owner) if session is not None else recovery.list_plans(repo, owner)
    plan = next(
        (
            p
            for p in plans
            if p.get("pool") == "native" and p.get("state") in {"scheduled", "dispatching", "cancelling"}
        ),
        None,
    )
    if plan:
        return {
            "code": "NATIVE_ACTIVE",
            "message": "原生 ComfyUI 自动恢复计划正在等待或推进中，请先取消自动恢复后再接管",
            "action": "cancel_recovery",
            "plan_id": plan.get("plan_id"),
        }
    return None


def _resolve_drive_binding_info(repo, owner: str, account_id: str) -> tuple[str | None, str | None, APIError | None]:
    svc = AccountService(repo, owner)
    drive_id = svc.resolve_drive_account_id(account_id) or svc.default_account_id(owner)
    drive_row = repo.get("accounts", drive_id, owner) if drive_id else None
    drive_alias = (drive_row or {}).get("alias")
    try:
        resolved_id = require_drive_account(repo, owner, account_id)
        if resolved_id and resolved_id != drive_id:
            drive_id = resolved_id
            drive_row = repo.get("accounts", drive_id, owner)
            drive_alias = (drive_row or {}).get("alias")
        return drive_id, drive_alias, None
    except APIError as exc:
        return drive_id, drive_alias, exc


def _default_provider_factory(repo, owner: str, account_id: str, client: httpx.Client | None = None):
    return GoogleColabProvider(repo, owner, account_id=account_id, client=client)


def _expand_endpoint_hints(items: list[dict[str, Any]], raw_endpoints: list[str]) -> None:
    """Expand endpoint tail hints when multiple entries share the same label or tail."""
    if len(items) <= 1:
        return
    tail_lens = [4] * len(items)
    for _ in range(9):
        seen: dict[tuple[str, str], list[int]] = {}
        for idx, item in enumerate(items):
            key = (str(item.get("spec_label") or ""), str(item.get("endpoint_hint") or ""))
            seen.setdefault(key, []).append(idx)
        collisions = [idxs for idxs in seen.values() if len(idxs) > 1]
        if not collisions:
            break
        changed = False
        for idxs in collisions:
            for idx in idxs:
                if tail_lens[idx] < 12:
                    tail_lens[idx] += 2
                    items[idx]["endpoint_hint"] = format_endpoint_hint(raw_endpoints[idx], tail_lens[idx])
                    changed = True
        if not changed:
            break


def usable_proxy_ttl(proxy: Mapping[str, Any]) -> int | None:
    """An explicit expired or malformed TTL must never become a fresh default token."""
    if not all(isinstance(proxy.get(key), str) and proxy[key].strip() for key in ("url", "token")):
        return None
    ttl = proxy.get("tokenExpiresInSeconds", 3600)
    if isinstance(ttl, bool):
        return None
    try:
        seconds = int(ttl)
    except (TypeError, ValueError, OverflowError):
        return None
    return seconds if seconds > 0 else None


def duplicate_assignment_ids(assignments: list[dict]) -> tuple[set[str], set[str]]:
    from collections import Counter

    def duplicates(field: str) -> set[str]:
        counts = Counter(
            row[field] for row in assignments
            if isinstance(row, Mapping) and isinstance(row.get(field), str) and row[field]
        )
        return {value for value, count in counts.items() if count > 1}

    return duplicates("endpoint"), duplicates("nbh")


def _lease_proxy_host_hash(lease: Mapping[str, Any]) -> str | None:
    from .colab import proxy_host_hash

    raw_ph = lease.get("proxy_host_hash")
    if isinstance(raw_ph, str) and raw_ph.strip():
        return raw_ph.strip().lower()
    return proxy_host_hash(lease.get("proxy_url"))


def _assignment_proxy_host_hash(row: Mapping[str, Any]) -> str | None:
    from .colab import proxy_host_hash

    raw_ph = row.get("proxy_host_hash")
    if isinstance(raw_ph, str) and raw_ph.strip():
        return raw_ph.strip().lower()
    proxy_info = row.get("runtimeProxyInfo") if isinstance(row.get("runtimeProxyInfo"), Mapping) else {}
    return proxy_host_hash(proxy_info.get("url"))


def _classify_assignment_row(
    row: Mapping[str, Any],
    *,
    provider: Any,
    acct_row: Mapping[str, Any],
    local_inv: Mapping[str, Any],
    all_leases_global: list[dict],
    duplicate_endpoints: set[str],
    duplicate_nbhs: set[str],
    account_pending_alloc: bool,
    drive_error: APIError | None,
) -> tuple[str, dict[str, Any] | None, str | None]:
    """Return (visibility, normalized_spec, reason_code). visibility is 'hide' or 'show'."""
    endpoint = row.get("endpoint")
    nbh = row.get("nbh") if isinstance(row.get("nbh"), str) and row.get("nbh") else None
    occ_key = endpoint_occupancy_key(endpoint)
    row_ph = _assignment_proxy_host_hash(row)

    # Check local account inventory & global leases first
    matching_local_leases = [
        lease
        for lease in all_leases_global
        if lease.get("provider") != "mock"
        and (
            lease.get("adopted_endpoint_key") == occ_key
            or (row_ph is not None and _lease_proxy_host_hash(lease) == row_ph)
            or (
                lease.get("account_id") == acct_row.get("id")
                and (
                    lease.get("tunnel_endpoint") == endpoint
                    or (nbh is not None and lease.get("tunnel_nbh") == nbh)
                )
            )
        )
    ]

    for lease in matching_local_leases:
        state = lease.get("state")
        if lease.get("account_id") == acct_row.get("id") and lease.get("owner_id") == acct_row.get("owner_id"):
            if state in {"active", "idle"}:
                return "hide", None, None
            if state in {"releasing", "deleting", "cleanup_pending"}:
                return "show", provider._assignment_spec(row), "RUNTIME_CLEANUP_PENDING"
            if state == "quarantined":
                return "show", provider._assignment_spec(row), "RUNTIME_QUARANTINED"
        elif state != "deleted":
            return "show", provider._assignment_spec(row), "RUNTIME_ALREADY_ADOPTED"

    # Also check ccu local inventory active & historical sets (including REST proxy_host_hash)
    active_phs = local_inv.get("active_proxy_host_hashes") or ()
    hist_phs = local_inv.get("hist_proxy_host_hashes") or {}
    if (
        endpoint in local_inv["active_tunnel_endpoints"]
        or (nbh is not None and nbh in local_inv["active_tunnel_nbhs"])
        or (row_ph is not None and row_ph in active_phs)
    ):
        return "hide", None, None

    raw_spec = provider._assignment_spec(row)
    if (
        endpoint in local_inv["hist_tunnel_endpoints"]
        or (nbh is not None and nbh in local_inv["hist_tunnel_nbhs"])
        or (row_ph is not None and row_ph in hist_phs)
    ):
        return "show", raw_spec, "RUNTIME_HISTORICAL_ORPHAN"

    if endpoint in duplicate_endpoints or (nbh is not None and nbh in duplicate_nbhs):
        return "show", raw_spec, "DUPLICATE_RUNTIME_IDENTITY"

    if account_pending_alloc:
        return "show", raw_spec, "ACCOUNT_ALLOCATION_PENDING"

    if not isinstance(raw_spec, dict):
        return "show", None, "RUNTIME_SPEC_UNKNOWN"

    try:
        canonical_spec = spec_key(raw_spec)
    except ValueError:
        return "show", raw_spec, "RUNTIME_SPEC_UNKNOWN"

    if canonical_spec.get("variant") != "VARIANT_GPU" or canonical_spec.get("accelerator") in {"", "NONE", "CPU"}:
        return "show", canonical_spec, "RUNTIME_NOT_GPU"

    if canonical_spec.get("accelerator") not in _SUPPORTED_NATIVE_GPUS:
        return "show", canonical_spec, "RUNTIME_SPEC_UNSUPPORTED"

    if not account_allows_allocation_spec(acct_row, canonical_spec):
        return "show", canonical_spec, "ACCOUNT_SPEC_ALLOCATION_DISABLED"

    proxy_info = row.get("runtimeProxyInfo") if isinstance(row.get("runtimeProxyInfo"), Mapping) else {}
    p_url = proxy_info.get("url")
    if usable_proxy_ttl(proxy_info) is None:
        return "show", canonical_spec, "RUNTIME_PROXY_UNAVAILABLE"
    try:
        proxy_host(p_url.rstrip("/"))
    except (ValueError, TypeError):
        return "show", canonical_spec, "RUNTIME_PROXY_UNAVAILABLE"

    if drive_error is not None:
        return "show", canonical_spec, drive_error.code

    return "show", canonical_spec, None


def discover_external_runtimes(
    repo,
    owner: str,
    account_id: str,
    *,
    provider_factory: Callable | None = None,
    clock: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Read-only discovery of external Colab runtimes for a specific owned compute account."""
    if not external_adoption_enabled():
        raise APIError("NATIVE_EXTERNAL_ADOPTION_DISABLED", "外部实例接管功能未启用", 503)
    if not isinstance(account_id, str) or not account_id.strip():
        raise APIError("NATIVE_INPUT", "请选择要查找外部实例的具体 Google 算力账号", 422)
    account_id = account_id.strip()

    acct_row = _require_colab_account(repo, owner, account_id, allow_test_stub=True)
    if not native_admission.cli_authorized(repo, owner, account_id):
        raise native_admission.error(native_admission.CLI_REQUIRED)

    drive_account_id, drive_alias, drive_error = _resolve_drive_binding_info(repo, owner, account_id)
    if drive_error is None:
        from .drive_encryption_session import check_external_adoption_encryption_block

        drive_error = check_external_adoption_encryption_block(repo, owner, drive_account_id)
    auth_subject = _account_auth_subject(repo, owner, account_id, account_row=acct_row)

    # Strictly read-only upstream call: GET /tun/m/assignments
    client = None
    factory = provider_factory or _default_provider_factory
    try:
        if provider_factory is None:
            client = _make_colab_http_client(15.0)
            provider = factory(repo, owner, account_id, client=client)
        else:
            provider = factory(repo, owner, account_id)
        try:
            assignments = provider._tunnel_assignments()
        except ColabError as exc:
            status_code = 502 if getattr(exc, "category", None) == "upstream" else 503
            raise APIError(
                getattr(exc, "error_code", None) or "EXTERNAL_RUNTIME_DISCOVERY_FAILED",
                str(exc) or "查询 Colab 外部实例失败",
                status_code,
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise APIError(
                "EXTERNAL_RUNTIME_DISCOVERY_FAILED",
                f"查询 Colab 外部实例网络异常（{type(exc).__name__}）",
                503,
                retryable=True,
            ) from exc
        if not isinstance(assignments, list):
            raise APIError("EXTERNAL_RUNTIME_DISCOVERY_FAILED", "Colab 分配清单格式无效", 502, retryable=True)

        now = float(clock())
        expires_epoch = int(now) + CANDIDATE_TTL_SECONDS
        owner_leases = repo.list("leases", owner)
        owner_jobs = repo.list("jobs", owner)
        all_leases_global = repo.list("leases")
        local_inv = ccu._build_local_inventory(owner_leases, owner_jobs, account_id)
        pending_alloc = _has_pending_account_allocation(owner_leases, owner_jobs, account_id)

        dup_eps, dup_nbhs = duplicate_assignment_ids(assignments)

        items: list[dict[str, Any]] = []
        raw_endpoints: list[str] = []
        for row in assignments:
            if not isinstance(row, Mapping):
                continue
            ep = row.get("endpoint")
            if not isinstance(ep, str) or not ep:
                continue
            visibility, normalized_spec, reason_code = _classify_assignment_row(
                row,
                provider=provider,
                acct_row=acct_row,
                local_inv=local_inv,
                all_leases_global=all_leases_global,
                duplicate_endpoints=dup_eps,
                duplicate_nbhs=dup_nbhs,
                account_pending_alloc=pending_alloc,
                drive_error=drive_error,
            )
            if visibility == "hide":
                continue

            nbh = row.get("nbh") if isinstance(row.get("nbh"), str) and row.get("nbh") else None
            created_id = _extract_created_id(row)
            eligible = reason_code is None
            cand_id: str | None = None
            if eligible and normalized_spec is not None:
                target_digest = _compute_target_digest(ep, normalized_spec, nbh, created_id)
                cand_id = _sign_candidate(
                    expires_at=expires_epoch,
                    owner=owner,
                    account_id=account_id,
                    auth_subject=auth_subject,
                    drive_account_id=drive_account_id or "",
                    target_digest=target_digest,
                )

            spec_label = _spec_display_label(normalized_spec)
            reason_msg = (
                drive_error.message
                if drive_error is not None and reason_code == drive_error.code
                else _REASON_MESSAGES.get(reason_code or "", None)
            )
            items.append(
                {
                    "candidate_id": cand_id,
                    "endpoint_hint": format_endpoint_hint(ep, 4),
                    "spec": normalized_spec,
                    "spec_label": spec_label,
                    "memory_tier": _memory_tier_label(normalized_spec),
                    "started_at": _extract_started_at(row),
                    "eligible": eligible,
                    "reason_code": reason_code,
                    "reason_message": reason_msg,
                }
            )
            raw_endpoints.append(ep)

        _expand_endpoint_hints(items, raw_endpoints)
        slot_conflict = _detect_native_slot_conflict(repo, owner)

        from datetime import datetime, timezone

        checked_iso = datetime.fromtimestamp(now, tz=timezone.utc).isoformat().replace("+00:00", "Z")
        expires_iso = datetime.fromtimestamp(expires_epoch, tz=timezone.utc).isoformat().replace("+00:00", "Z")

        return {
            "account_id": account_id,
            "account_alias": acct_row.get("alias"),
            "drive_account_id": drive_account_id,
            "drive_account_alias": drive_alias,
            "checked_at": checked_iso,
            "expires_at": expires_iso,
            "ttl_seconds": CANDIDATE_TTL_SECONDS,
            "native_slot_conflict": slot_conflict,
            "items": items,
        }
    finally:
        if client is not None:
            client.close()


def _preflight_kernels_idle(
    proxy_url: str,
    proxy_token: str,
    *,
    http_client: httpx.Client | None = None,
) -> None:
    """Read-only GET /api/kernels preflight; reject busy or unverifiable kernels."""
    own_client = http_client is None
    client = http_client or _make_colab_http_client(10.0)
    try:
        try:
            resp = client.get(
                f"{proxy_url.rstrip('/')}/api/kernels",
                params={"colab-runtime-proxy-token": proxy_token, "authuser": "0"},
                headers={
                    "Accept": "application/json",
                    "X-Colab-Client-Agent": "colab-cli",
                    "X-Colab-Runtime-Proxy-Token": proxy_token,
                },
                timeout=10.0,
                follow_redirects=False,
            )
        except httpx.HTTPError as exc:
            raise APIError(
                "EXTERNAL_RUNTIME_UNREACHABLE",
                f"无法连接目标实例确认内核状态（{type(exc).__name__}），{_NOT_ADOPTED_REMINDER}",
                503,
                retryable=True,
            ) from exc

        if 300 <= resp.status_code < 400:
            raise APIError(
                "EXTERNAL_RUNTIME_PROXY_REDIRECT",
                f"目标代理返回重定向响应（HTTP {resp.status_code}），{_NOT_ADOPTED_REMINDER}",
                502,
            )
        if resp.status_code != 200:
            raise APIError(
                "EXTERNAL_RUNTIME_UNREACHABLE",
                f"无法确认目标实例内核状态（HTTP {resp.status_code}），{_NOT_ADOPTED_REMINDER}",
                503 if resp.status_code >= 500 or resp.status_code in {401, 403, 429} else 409,
                retryable=resp.status_code >= 500,
            )
        try:
            kernels = resp.json()
        except ValueError as exc:
            raise APIError(
                "EXTERNAL_RUNTIME_UNREACHABLE",
                f"目标实例内核状态响应格式无效，{_NOT_ADOPTED_REMINDER}",
                502,
                retryable=True,
            ) from exc
        if not isinstance(kernels, list):
            raise APIError(
                "EXTERNAL_RUNTIME_UNREACHABLE",
                f"目标实例内核状态列表无效，{_NOT_ADOPTED_REMINDER}",
                502,
                retryable=True,
            )
        for item in kernels:
            if not isinstance(item, Mapping):
                raise APIError(
                    "EXTERNAL_RUNTIME_BUSY",
                    f"无法确认目标实例内核是否空闲，{_NOT_ADOPTED_REMINDER}",
                    409,
                )
            state = str(item.get("execution_state") or "").strip().lower()
            if state != "idle":
                raise APIError(
                    "EXTERNAL_RUNTIME_BUSY",
                    f"目标实例内核当前处于「{state or '未知'}」状态，请等待 Notebook 执行完成并空闲后再接管；{_NOT_ADOPTED_REMINDER}",
                    409,
                )
    finally:
        if own_client:
            client.close()


def _adoption_response_from_job(job: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "job_id": job["id"],
        "instance_id": job.get("instance_id"),
        "state": job.get("state"),
        "adopted_at": job.get("adopted_at"),
        "runtime_origin": job.get("runtime_origin") or RUNTIME_ORIGIN_EXTERNAL_ADOPTED,
        "endpoint_hint": job.get("adopted_endpoint_hint"),
    }


def _canonical_adopt_body(body: Mapping[str, Any], timeouts: Mapping[str, int], storage: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": "native-comfy-adopt",
        "account_id": str(body["account_id"]).strip(),
        "candidate_id": str(body["candidate_id"]).strip(),
        "confirm_full_control": True,
        "retain_idle_minutes": timeouts["retain_idle_minutes"],
        "max_runtime_minutes": timeouts["max_runtime_minutes"],
        "plugin_generation": body.get("plugin_generation"),
        **storage,
    }


def adopt_external_runtime(
    repo,
    owner: str,
    body: Mapping[str, Any],
    idempotency_key: str | None,
    *,
    provider_factory: Callable | None = None,
    http_client_factory: Callable[[], httpx.Client] | None = None,
    clock: Callable[[], float] = time.time,
    tx_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Adopt a user-selected external Colab runtime atomically with full Studio lifecycle ownership."""
    if not isinstance(body, Mapping):
        raise APIError("NATIVE_INPUT", "请求体必须为 JSON 对象", 422)

    unknown = set(body) - ADOPT_ALLOWED_FIELDS
    if unknown:
        raise APIError("NATIVE_INPUT", "接管请求包含不支持的参数", 422)

    if body.get("confirm_full_control") is not True:
        raise APIError("NATIVE_INPUT", "必须明确确认完全接管（confirm_full_control: true）", 422)

    raw_account = body.get("account_id")
    if not isinstance(raw_account, str) or not raw_account.strip():
        raise APIError("NATIVE_INPUT", "必须指定具体的算力账号 account_id", 422)
    account_id = raw_account.strip()

    raw_candidate = body.get("candidate_id")
    if not isinstance(raw_candidate, str) or not raw_candidate.strip():
        raise APIError("NATIVE_INPUT", "必须提供有效的候选实例标识 candidate_id", 422)
    candidate_id = raw_candidate.strip()

    timeouts, storage, generation = native.validate_native_inputs(body, idempotency_key)
    # An identical request must replay even if server defaults changed after the handoff.
    input_hash = digest({**body, "account_id": account_id, "candidate_id": candidate_id})
    canonical_req = _canonical_adopt_body(body, timeouts, storage)
    req_hash = digest(canonical_req)

    def replay(existing):
        if not is_external_adopted(existing) or (
            existing.get("native_request_hash") != req_hash and existing.get("adoption_input_hash") != input_hash
        ):
            raise APIError("IDEMPOTENCY_CONFLICT", "幂等键参数冲突", 409)
        return _adoption_response_from_job(existing)

    # 1. Early idempotency replay check (BEFORE feature flag & candidate expiry per §3 & §7)
    previous = (
        repo.get_by_idempotency_key("jobs", owner, idempotency_key)
        if hasattr(repo, "get_by_idempotency_key")
        else next((j for j in repo.list("jobs", owner) if j.get("idempotency_key") == idempotency_key), None)
    )
    if previous is not None:
        return replay(previous)

    # 2. Server-side rollout / emergency kill switch (blocks NEW adoptions only)
    if not external_adoption_enabled():
        raise APIError("NATIVE_EXTERNAL_ADOPTION_DISABLED", "外部实例接管功能未启用", 503)

    cfg, commit, mode = native.validate_native_configuration(repo, owner)

    # 3. Validate account ownership + outer candidate signature BEFORE any upstream call (passes A3)
    acct_row = _require_colab_account(repo, owner, account_id, allow_test_stub=True)
    expires_at, digest16, full_sig = _parse_and_verify_outer(
        candidate_id, owner=owner, account_id=account_id
    )
    now_preflight = float(clock())
    if now_preflight > float(expires_at):
        raise APIError("CANDIDATE_EXPIRED", f"候选实例已过期，请刷新列表后重新确认；{_NOT_ADOPTED_REMINDER}", 409)

    # 4. Lock-free preflight: CLI OAuth, Drive binding, CU guard & live CU balance baseline
    if not native_admission.cli_authorized(repo, owner, account_id):
        raise native_admission.error(native_admission.CLI_REQUIRED)

    drive_account_id, _drive_alias, drive_error = _resolve_drive_binding_info(repo, owner, account_id)
    if drive_error is not None:
        raise drive_error
    if hasattr(repo, "store"):
        from .drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(
            repo.store,
            owner,
            account_id=drive_account_id or account_id,
            operation="business_write",
        )
    from .drive_encryption_session import check_external_adoption_encryption_block

    enc_block = check_external_adoption_encryption_block(repo, owner, drive_account_id)
    if enc_block is not None:
        raise enc_block

    # Both connection modes manage a billable Colab VM and need a live baseline.
    verified_sample_at = native_admission.verify_live(repo, owner, account_id)
    CuGuardService(repo).check(owner, "colab", account_id)

    # 5. Lock-free upstream re-query of GET /tun/m/assignments & full HMAC matching
    auth_subject = _account_auth_subject(repo, owner, account_id, account_row=acct_row)
    client = None
    factory = provider_factory or _default_provider_factory
    try:
        if provider_factory is None:
            client = http_client_factory() if http_client_factory else _make_colab_http_client(15.0)
            provider = factory(repo, owner, account_id, client=client)
        else:
            provider = factory(repo, owner, account_id)
        try:
            fresh_assignments = provider._tunnel_assignments()
        except ColabError as exc:
            raise APIError(
                getattr(exc, "error_code", None) or "EXTERNAL_RUNTIME_DISCOVERY_FAILED",
                f"{exc}；{_NOT_ADOPTED_REMINDER}",
                503,
                retryable=True,
            ) from exc
        except httpx.HTTPError as exc:
            raise APIError(
                "EXTERNAL_RUNTIME_DISCOVERY_FAILED",
                f"复核 Colab 实例清单失败（{type(exc).__name__}），{_NOT_ADOPTED_REMINDER}",
                503,
                retryable=True,
            ) from exc
        if not isinstance(fresh_assignments, list):
            raise APIError(
                "EXTERNAL_RUNTIME_DISCOVERY_FAILED",
                f"复核 Colab 实例清单格式无效，{_NOT_ADOPTED_REMINDER}",
                502,
                retryable=True,
            )

        matches: list[tuple[Mapping[str, Any], dict[str, Any], str | None]] = []
        for row in fresh_assignments:
            if not isinstance(row, Mapping):
                continue
            ep = row.get("endpoint")
            if not isinstance(ep, str) or not ep:
                continue
            raw_spec = provider._assignment_spec(row)
            if not isinstance(raw_spec, dict):
                continue
            try:
                cand_spec = spec_key(raw_spec)
            except ValueError:
                continue
            nbh = row.get("nbh") if isinstance(row.get("nbh"), str) and row.get("nbh") else None
            created_id = _extract_created_id(row)
            td = _compute_target_digest(ep, cand_spec, nbh, created_id)
            if _verify_full_signature(
                expires_at=expires_at,
                owner=owner,
                account_id=account_id,
                auth_subject=auth_subject,
                drive_account_id=drive_account_id or "",
                target_digest=td,
                expected_digest16=digest16,
                expected_full_sig=full_sig,
            ):
                matches.append((row, cand_spec, nbh))

        if len(matches) != 1:
            raise APIError(
                "CANDIDATE_STALE",
                f"目标外部实例已消失、规格或账号绑定发生变化，请刷新列表后重新确认；{_NOT_ADOPTED_REMINDER}",
                409,
            )

        matched_row, canonical_spec, matched_nbh = matches[0]
        endpoint = str(matched_row["endpoint"])

        dup_eps, dup_nbhs = duplicate_assignment_ids(fresh_assignments)
        if endpoint in dup_eps or matched_nbh in dup_nbhs:
            raise APIError("CANDIDATE_STALE", f"上游实例标识重复，请刷新后重新确认；{_NOT_ADOPTED_REMINDER}", 409)
        target_digest = _compute_target_digest(
            endpoint, canonical_spec, matched_nbh, _extract_created_id(matched_row)
        )

        if canonical_spec.get("variant") != "VARIANT_GPU" or canonical_spec.get("accelerator") not in _SUPPORTED_NATIVE_GPUS:
            raise APIError("RUNTIME_NOT_GPU", f"目标实例非原生支持的 GPU 规格；{_NOT_ADOPTED_REMINDER}", 409)
        if not account_allows_allocation_spec(acct_row, canonical_spec):
            raise account_error(
                "ACCOUNT_SPEC_ALLOCATION_DISABLED",
                account_alias=acct_row.get("alias"),
                spec=canonical_spec,
            )

        proxy_info = matched_row.get("runtimeProxyInfo") if isinstance(matched_row.get("runtimeProxyInfo"), Mapping) else {}
        raw_proxy_url = proxy_info.get("url")
        raw_proxy_token = proxy_info.get("token")
        proxy_ttl = usable_proxy_ttl(proxy_info)
        if proxy_ttl is None:
            raise APIError("RUNTIME_PROXY_UNAVAILABLE", f"目标实例缺少可用代理凭据；{_NOT_ADOPTED_REMINDER}", 409)
        proxy_url = raw_proxy_url.rstrip("/")
        try:
            proxy_host(proxy_url)
        except (ValueError, TypeError) as exc:
            raise APIError(
                "RUNTIME_PROXY_UNTRUSTED",
                f"目标代理主机不在受信任的 Colab 域名白名单内；{_NOT_ADOPTED_REMINDER}",
                403,
            ) from exc

        proxy_expires_at = float(clock()) + max(0, proxy_ttl - 60)

        # 6. Lock-free read-only kernel idle preflight (GET /api/kernels, no redirects)
        preflight_client = http_client_factory() if http_client_factory else client
        try:
            _preflight_kernels_idle(proxy_url, raw_proxy_token, http_client=preflight_client)
        finally:
            if preflight_client is not None and preflight_client is not client:
                preflight_client.close()
    finally:
        if client is not None:
            client.close()

    # 7. Short dispatch_lock + single atomic DB transaction (adoption control handoff point)
    occ_key = endpoint_occupancy_key(endpoint)
    ep_hint = format_endpoint_hint(endpoint, 4)
    if len(fresh_assignments) > 1:
        # Expand hint if multiple instances exist on the same account
        other_eps = [str(r.get("endpoint") or "") for r in fresh_assignments if isinstance(r, Mapping) and r.get("endpoint")]
        for tail_len in (4, 6, 8, 10, 12):
            candidate_hint = format_endpoint_hint(endpoint, tail_len)
            if sum(1 for other in other_eps if format_endpoint_hint(other, tail_len) == candidate_hint) <= 1:
                ep_hint = candidate_hint
                break

    with repo.store.dispatch_lock() as acquired:
        if not acquired:
            raise APIError("SCHEDULER_BUSY", f"调度正在同步，请使用相同幂等键重试；{_NOT_ADOPTED_REMINDER}", 503, retryable=True)

        # Re-check idempotency inside lock before mutating anything
        existing_in_lock = (
            repo.get_by_idempotency_key("jobs", owner, idempotency_key)
            if hasattr(repo, "get_by_idempotency_key")
            else next((j for j in repo.list("jobs", owner) if j.get("idempotency_key") == idempotency_key), None)
        )
        if existing_in_lock is not None:
            return replay(existing_in_lock)

        # Re-check account, CLI auth, Drive binding & CU balance sample under dispatch_lock
        acct_locked = _require_colab_account(repo, owner, account_id, allow_test_stub=True)
        if not account_allows_allocation_spec(acct_locked, canonical_spec):
            raise account_error(
                "ACCOUNT_SPEC_ALLOCATION_DISABLED",
                account_alias=acct_locked.get("alias"),
                spec=canonical_spec,
            )
        if not native_admission.cli_authorized(repo, owner, account_id):
            raise native_admission.error(native_admission.CLI_REQUIRED)

        drive_id_locked, _drive_alias_locked, drive_err_locked = _resolve_drive_binding_info(repo, owner, account_id)
        if drive_err_locked is not None:
            raise drive_err_locked
        enc_block_locked = check_external_adoption_encryption_block(repo, owner, drive_id_locked)
        if enc_block_locked is not None:
            raise enc_block_locked
        if (drive_id_locked or "") != (drive_account_id or ""):
            raise APIError(
                "CANDIDATE_STALE",
                f"关联的 Google Drive 绑定已变更，请刷新列表后重新确认；{_NOT_ADOPTED_REMINDER}",
                409,
            )

        auth_subject_locked = _account_auth_subject(repo, owner, account_id, account_row=acct_locked)
        if auth_subject_locked != auth_subject:
            raise APIError(
                "CANDIDATE_STALE",
                f"算力账号授权已变更，请刷新列表后重新确认；{_NOT_ADOPTED_REMINDER}",
                409,
            )

        snap_locked = native_admission.recheck_live(repo, owner, account_id, verified_sample_at)
        CuGuardService(repo).check(owner, "colab", account_id)

        # Single atomic DB transaction writing job, instance, lease, CU session & audit event
        now_commit = float(clock())
        if now_commit > float(expires_at):
            raise APIError("CANDIDATE_EXPIRED", f"候选实例已过期，请刷新列表后重新确认；{_NOT_ADOPTED_REMINDER}", 409)

        adopted_iso = utc_isoformat(utcnow())
        normalized_spec = {"key": canonical_spec}
        hard_deadline = now_commit + timeouts["max_runtime_minutes"] * 60
        job_id = str(uuid.uuid4())
        instance_id = str(uuid.uuid4())
        lease_id = str(uuid.uuid4())
        runtime_id = f"ext-{uuid.uuid4().hex[:20]}"
        request_id = str(uuid.uuid4())

        try:
            with repo.store.db_lock(), repo.store.Session.begin() as session:
                repo.store.begin_immediate(session)

                # Re-check idempotency inside transaction
                tx_dup = session.scalar(
                    select(GpuJobRow).where(
                        GpuJobRow.owner_id == owner,
                        GpuJobRow.idempotency_key == idempotency_key,
                    )
                )
                if tx_dup is not None:
                    dup_dict = repo._row(tx_dup)
                    return replay(dup_dict)

                # Re-check native slot conflicts (strictly no silent cancel / replace / standby reuse)
                slot_conflict = _detect_native_slot_conflict(repo, owner, session=session)
                if slot_conflict is not None:
                    raise APIError(slot_conflict["code"], slot_conflict["message"], 409)

                # Re-check global adopted_endpoint_key uniqueness + local inventory + pending allocations
                existing_occ = session.scalar(
                    select(GpuLeaseRow).where(GpuLeaseRow.adopted_endpoint_key == occ_key)
                )
                if existing_occ is not None:
                    raise APIError(
                        "EXTERNAL_RUNTIME_ALREADY_ADOPTED",
                        f"该外部实例已被 Studio 接管或正在清理核对中；{_NOT_ADOPTED_REMINDER}",
                        409,
                    )

                owner_leases_tx = [
                    repo._row(r) for r in session.scalars(select(GpuLeaseRow).where(GpuLeaseRow.owner_id == owner)).all()
                ]
                owner_jobs_tx = [
                    repo._row(r) for r in session.scalars(select(GpuJobRow).where(GpuJobRow.owner_id == owner)).all()
                ]
                if _has_pending_account_allocation(owner_leases_tx, owner_jobs_tx, account_id):
                    raise APIError(
                        "ACCOUNT_ALLOCATION_PENDING",
                        f"当前账号存在结果未决的分配请求，请先等待核对完成；{_NOT_ADOPTED_REMINDER}",
                        409,
                    )
                inv_tx = ccu._build_local_inventory(owner_leases_tx, owner_jobs_tx, account_id)
                matched_ph = _assignment_proxy_host_hash(matched_row)
                if (
                    endpoint in inv_tx["active_tunnel_endpoints"]
                    or endpoint in inv_tx["hist_tunnel_endpoints"]
                    or (matched_nbh is not None and (matched_nbh in inv_tx["active_tunnel_nbhs"] or matched_nbh in inv_tx["hist_tunnel_nbhs"]))
                    or (
                        matched_ph is not None
                        and (
                            matched_ph in (inv_tx.get("active_proxy_host_hashes") or ())
                            or matched_ph in (inv_tx.get("hist_proxy_host_hashes") or {})
                        )
                    )
                ):
                    raise APIError(
                        "EXTERNAL_RUNTIME_ALREADY_MANAGED",
                        f"该实例已存在本地管理或历史未决记录，无法作为外部实例接管；{_NOT_ADOPTED_REMINDER}",
                        409,
                    )

                # Also guard against non-deleted leases across all owners holding same tunnel_endpoint or proxy_host_hash
                all_active_leases = session.scalars(
                    select(GpuLeaseRow).where(GpuLeaseRow.state != "deleted")
                ).all()
                for other_lease in all_active_leases:
                    odata = other_lease.data or {}
                    if (
                        odata.get("tunnel_endpoint") == endpoint
                        or (matched_nbh and odata.get("tunnel_nbh") == matched_nbh)
                        or (matched_ph and _lease_proxy_host_hash(odata) == matched_ph)
                    ):
                        raise APIError(
                            "EXTERNAL_RUNTIME_ALREADY_ADOPTED",
                            f"该远端实例已被占用，无法重复接管；{_NOT_ADOPTED_REMINDER}",
                            409,
                        )

                dyn_rates = dynamic_rate_map(None, owner, session=session, now=now_commit)
                rate = minute_rate(normalized_spec, fallback_rate=cfg.unit_rate, dynamic_rates=dyn_rates)
                snapshot = native.build_native_snapshot(
                    mode=mode,
                    commit=commit,
                    canonical_spec_key=canonical_spec,
                    plugin_generation=generation,
                    runtime_origin=RUNTIME_ORIGIN_EXTERNAL_ADOPTED,
                )
                policy = {
                    "provider": "colab",
                    "lifecycle": "retain",
                    "account_id": account_id,
                    "native_connection_mode": mode,
                    "runtime_origin": RUNTIME_ORIGIN_EXTERNAL_ADOPTED,
                    **timeouts,
                    **storage,
                }
                handle = {
                    "provider": "colab",
                    "runtime_name": f"runtimes/{runtime_id}",
                    "runtime_id": runtime_id,
                    "request_id": request_id,
                    "job_id": job_id,
                    "owner_job_id": job_id,
                    "owner_id": owner,
                    "account_id": account_id,
                    "tunnel_endpoint": endpoint,
                    "runtime_origin": RUNTIME_ORIGIN_EXTERNAL_ADOPTED,
                }

                # A. Job row (enters preparing directly)
                job_payload = {
                    "id": job_id,
                    "owner_id": owner,
                    "project_id": None,
                    "state": "preparing",
                    "stage": "preparing",
                    "provider": "colab",
                    "instance_pool": POOL_NATIVE,
                    "account_id": account_id,
                    "requested_account_id": account_id,
                    "account_alias_snapshot": acct_locked.get("alias"),
                    "auto_select_account": False,
                    "drive_account_id": drive_account_id,
                    "native_drive_account_id": drive_account_id,
                    "requires_drive": True,
                    "instance_id": instance_id,
                    "lease_id": lease_id,
                    "runtime_origin": RUNTIME_ORIGIN_EXTERNAL_ADOPTED,
                    "adopted_at": adopted_iso,
                    "adopted_at_epoch": now_commit,
                    "adopted_endpoint_hint": ep_hint,
                    "native_request_hash": req_hash,
                    "adoption_input_hash": input_hash,
                    "requested_spec": normalized_spec,
                    "initial_requested_spec": normalized_spec,
                    "runtime_spec_reported": canonical_spec,
                    "lifecycle": "retain",
                    "execution_policy": policy,
                    "model_id": "native-comfy",
                    "workflow_key": "system/native-comfy",
                    "workflow_version": 1,
                    "max_runtime_minutes": timeouts["max_runtime_minutes"],
                    "unit_rate": rate,
                    "hard_deadline_at": hard_deadline,
                    "deadline_epoch": hard_deadline,
                    "native_session_deadline_epoch": hard_deadline,
                    "started_epoch": now_commit,
                    "ccu_before": snap_locked["balance"],
                    "ccu_before_at": snap_locked["sampled_at"],
                    "ccu_before_source": "google_balance",
                    "estimated_units": None,
                    "allow_allocation_retry": False,
                    "idempotency_key": idempotency_key,
                    "body_hash": req_hash,
                    "request_body": canonical_req,
                    "snapshot": snapshot,
                }
                job_row = repo.row_for_create("jobs", owner, job_payload, project_id=None, record_id=job_id)
                session.add(job_row)
                session.flush()
                if tx_hook is not None:
                    tx_hook("after_job")

                # B. Instance row
                instance_payload = {
                    "id": instance_id,
                    "owner_id": owner,
                    "project_id": None,
                    "state": "creating",
                    "provider": "colab",
                    "instance_pool": POOL_NATIVE,
                    "account_id": account_id,
                    "account_alias_snapshot": acct_locked.get("alias"),
                    "drive_account_id": drive_account_id,
                    "native_drive_account_id": drive_account_id,
                    "current_job_id": job_id,
                    "owner_job_id": job_id,
                    "lease_id": lease_id,
                    "runtime_id": runtime_id,
                    "runtime_name": f"runtimes/{runtime_id}",
                    "runtime_origin": RUNTIME_ORIGIN_EXTERNAL_ADOPTED,
                    "adopted_at": adopted_iso,
                    "adopted_at_epoch": now_commit,
                    "adopted_endpoint_hint": ep_hint,
                    "native_comfy": True,
                    "native_connection_mode": mode,
                    "native_model_storage": storage,
                    "runtime_spec_requested": normalized_spec,
                    "runtime_spec_reported": canonical_spec,
                    "allocation_confirmed": True,
                    "allocation_requested_at": now_commit,
                    "vm_allocated_at": now_commit,
                    "hard_deadline_at": hard_deadline,
                    "retain_idle_minutes": timeouts["retain_idle_minutes"],
                    "max_runtime_minutes": timeouts["max_runtime_minutes"],
                    "unit_rate": rate,
                    "generation": 1,
                    "last_seen_at": now_commit,
                }
                inst_row = repo.row_for_create("instances", owner, instance_payload, project_id=None, record_id=instance_id)
                session.add(inst_row)
                session.flush()
                if tx_hook is not None:
                    tx_hook("after_instance")

                # C. Lease row (active, operation_done=true, allocation_confirmed=true, create_attempts=0,
                #    adopted_endpoint_key unique column, dedicated_kernel_required=true, kernel_id=None)
                lease_payload = {
                    "id": lease_id,
                    "owner_id": owner,
                    "project_id": None,
                    "state": "active",
                    "provider": "colab",
                    "account_id": account_id,
                    "instance_id": instance_id,
                    "drive_account_id": drive_account_id,
                    "native_drive_account_id": drive_account_id,
                    "adopted_endpoint_key": occ_key,
                    "adopted_target_digest": target_digest,
                    "runtime_origin": RUNTIME_ORIGIN_EXTERNAL_ADOPTED,
                    "adopted_at": adopted_iso,
                    "adopted_at_epoch": now_commit,
                    "adopted_endpoint_hint": ep_hint,
                    "native_comfy": True,
                    "native_connection_mode": mode,
                    "native_model_storage": storage,
                    "owner_job_id": job_id,
                    "current_job_id": job_id,
                    "native_bootstrap_job_id": job_id,
                    "runtime_id": runtime_id,
                    "request_id": request_id,
                    "handle": handle,
                    "tunnel_endpoint": endpoint,
                    "tunnel_nbh": matched_nbh,
                    "tunnel_auth_subject": auth_subject,
                    "proxy_url": proxy_url,
                    **({"proxy_host_hash": matched_ph} if matched_ph else {}),
                    "allocation_channel": "colab_cli",
                    "encrypted_proxy_token": encrypt_secret(raw_proxy_token),
                    "proxy_token_expires_at": proxy_expires_at,
                    "dedicated_kernel_required": True,
                    "kernel_id": None,
                    "operation_done": True,
                    "allocation_confirmed": True,
                    "create_attempts": 0,
                    "create_started": now_commit,
                    "vm_allocated_at": now_commit,
                    "selected_spec": normalized_spec,
                    "deadline_epoch": hard_deadline,
                    "hard_deadline_at": hard_deadline,
                    "last_seen": now_commit,
                    "domain_generation": 1,
                }
                lease_row = repo.row_for_create("leases", owner, lease_payload, project_id=None, record_id=lease_id)
                session.add(lease_row)
                session.flush()
                if tx_hook is not None:
                    tx_hook("after_lease")

                # D. CU usage session opened in the exact same transaction (baseline = adopted_at)
                cu_row = ccu._open_session(session, inst_row, job_payload, lease_payload, now_commit)
                if cu_row is not None:
                    cu_data = copy.deepcopy(cu_row.data or {})
                    cu_data["runtime_origin"] = RUNTIME_ORIGIN_EXTERNAL_ADOPTED
                    cu_data["adopted_at"] = adopted_iso
                    cu_data["adopted_at_epoch"] = now_commit
                    if len(fresh_assignments) > 1:
                        cu_data["had_external_assignment"] = True
                    cu_row.data = cu_data
                    if cu_row in session.new:
                        ccu._seal(
                            session,
                            ccu._segments(session, owner, account_id, ("reconciling",)),
                            now_commit,
                            all_pending=True,
                        )
                session.flush()
                if tx_hook is not None:
                    tx_hook("after_cu_session")

                # E. Sanitized audit event (ZERO secrets, raw endpoints, proxy URLs, tokens, or candidate IDs)
                spec_lbl = _spec_display_label(canonical_spec)
                event_row = GpuEventRow(
                    id=str(uuid.uuid4()),
                    owner_id=owner,
                    project_id=None,
                    state="preparing",
                    data={
                        "job_id": job_id,
                        "instance_id": instance_id,
                        "lease_id": lease_id,
                        "state": "preparing",
                        "runtime_origin": RUNTIME_ORIGIN_EXTERNAL_ADOPTED,
                        "adopted_endpoint_hint": ep_hint,
                        "message": f"已完全接管外部 Colab 实例（{spec_lbl} {ep_hint}），进入原生 ComfyUI 启动准备",
                    },
                    created_at=utcnow(),
                    updated_at=utcnow(),
                )
                session.add(event_row)
                session.flush()
                if tx_hook is not None:
                    tx_hook("after_event")

                committed = repo._row(job_row)
        except IntegrityError as exc:
            # Handle race on idempotency_key or adopted_endpoint_key cleanly without remote mutations
            existing_after = (
                repo.get_by_idempotency_key("jobs", owner, idempotency_key)
                if hasattr(repo, "get_by_idempotency_key")
                else None
            )
            if existing_after is not None:
                return replay(existing_after)
            raise APIError(
                "EXTERNAL_RUNTIME_ALREADY_ADOPTED",
                f"该外部实例已被其他请求接管，请勿重复提交；{_NOT_ADOPTED_REMINDER}",
                409,
            ) from exc

        log.info(
            "native_external_runtime_adopted job=%s instance=%s lease=%s account=%s hint=%s spec=%s",
            job_id,
            instance_id,
            lease_id,
            account_id,
            ep_hint,
            spec_id(canonical_spec),
        )
        return _adoption_response_from_job(committed)
