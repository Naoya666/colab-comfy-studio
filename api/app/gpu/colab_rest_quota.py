"""Idempotent quota ledger, REST retry policy settings, and rate-limit cooldown management
for the official Colab REST API (``colaboratory.googleapis.com/v1beta/runtimes``).

Design baseline: docs/specs/NATIVE_COMFYUI_COLAB_REST_CHANNEL.md §5.1–§5.3 & §6.1.
"""

from __future__ import annotations

import copy
import hashlib
import logging
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Literal

from sqlalchemy import delete as sql_delete
from sqlalchemy import func, or_, select

from .account_health import account_credential, credential_state
from .colab import is_cli_tunnel_credential
from .google import extract_gcp_project_key
from .repository import ColabRestQuotaEventRow, GpuJobRow

log = logging.getLogger("studio.colab_rest_quota")

REST_SETTINGS_PREFIX = "allocation-retry-rest:"

MIN_POST_INTERVAL_MIN = 15
MIN_POST_INTERVAL_MAX = 300
MIN_POST_INTERVAL_DEFAULT = 32

RETRY_COOLDOWN_MIN = 2
RETRY_COOLDOWN_MAX = 60
RETRY_COOLDOWN_DEFAULT = 5

MAX_TOTAL_ATTEMPTS_MIN = 1
MAX_TOTAL_ATTEMPTS_MAX = 40
MAX_TOTAL_ATTEMPTS_DEFAULT = 10

MAX_ATTEMPTS_PER_ACCOUNT_MIN = 1
MAX_ATTEMPTS_PER_ACCOUNT_MAX = 20
MAX_ATTEMPTS_PER_ACCOUNT_DEFAULT = 6

QUOTA_USER_1M_MIN = 1
QUOTA_USER_1M_MAX = 10
QUOTA_USER_1M_DEFAULT = 2

QUOTA_USER_4H_MIN = 1
QUOTA_USER_4H_MAX = 32
QUOTA_USER_4H_DEFAULT = 8

QUOTA_USER_DAY_MIN = 1
QUOTA_USER_DAY_MAX = 100
QUOTA_USER_DAY_DEFAULT = 20

QUOTA_PROJECT_1M_MIN = 1
QUOTA_PROJECT_1M_MAX = 100
QUOTA_PROJECT_1M_DEFAULT = 20

VALID_LOCAL_WINDOW_COUNT_MODES = frozenset({"succeeded_only", "all_attempts"})

# Sliding window durations include +2s clock-skew margin per §5.2.
CLOCK_SKEW_MARGIN_SECONDS = 2.0
WINDOW_1M_SECONDS = 60.0 + CLOCK_SKEW_MARGIN_SECONDS
WINDOW_4H_SECONDS = 4.0 * 3600.0 + CLOCK_SKEW_MARGIN_SECONDS
WINDOW_24H_SECONDS = 24.0 * 3600.0 + CLOCK_SKEW_MARGIN_SECONDS
RETENTION_SECONDS = 48.0 * 3600.0

RATE_LIMIT_COOLDOWN_SCHEDULE = (65.0, 300.0, 900.0)
RATE_LIMIT_STREAK_WINDOW_SECONDS = 3600.0
SHORT_COOLDOWN_MAX_SECONDS = 300.0

STATE_RESERVED = "reserved"
STATE_SENT = "sent"
STATE_SUCCEEDED = "succeeded"
STATE_NO_RUNTIMES = "no_runtimes"
STATE_RATE_LIMITED_USER = "rate_limited_user"
STATE_RATE_LIMITED_PROJECT = "rate_limited_project"
STATE_FAILED_BEFORE_SEND = "failed_before_send"
STATE_FAILED_UNKNOWN = "failed_unknown"

INFLIGHT_STATES = frozenset({STATE_RESERVED, STATE_SENT})
COUNTED_ATTEMPT_STATES = frozenset({
    STATE_RESERVED,
    STATE_SENT,
    STATE_SUCCEEDED,
    STATE_NO_RUNTIMES,
    STATE_RATE_LIMITED_USER,
    STATE_RATE_LIMITED_PROJECT,
    STATE_FAILED_UNKNOWN,
})
TERMINAL_COUNTED_STATES = frozenset({
    STATE_SUCCEEDED,
    STATE_NO_RUNTIMES,
    STATE_RATE_LIMITED_USER,
    STATE_RATE_LIMITED_PROJECT,
    STATE_FAILED_UNKNOWN,
})

ERR_ATTEMPT_BUDGET_EXHAUSTED = "COLAB_REST_ATTEMPT_BUDGET_EXHAUSTED"
ERR_QUOTA_EXHAUSTED = "COLAB_REST_QUOTA_EXHAUSTED"
ERR_RATE_LIMITED = "COLAB_REST_RATE_LIMITED"
ERR_API_DISABLED = "COLAB_REST_API_DISABLED"
ERR_THROTTLED = "colab_rest_throttled"

_ALLOWED_SETTINGS_KEYS = frozenset({
    "enabled",
    "min_post_interval_seconds",
    "retry_cooldown_seconds",
    "max_total_attempts",
    "max_attempts_per_account",
    "enforce_local_window_limits",
    "local_window_count_mode",
    "quota_per_user_per_minute",
    "quota_per_user_per_4hours",
    "quota_per_user_per_day",
    "quota_per_project_per_minute",
})


def _base_store(store):
    return store.store if hasattr(store, "store") else store


def _has_sql_store(store) -> bool:
    base = _base_store(store)
    return base is not None and hasattr(base, "db_lock") and hasattr(base, "Session")


def _settings_record_id(owner_id: str) -> str:
    return f"{REST_SETTINGS_PREFIX}{owner_id}"


def _bounded_int(raw: Any, default: int, minimum: int, maximum: int) -> int:
    if isinstance(raw, int) and not isinstance(raw, bool) and minimum <= raw <= maximum:
        return int(raw)
    return default


def rest_allocation_retry_settings(store, owner_id: str) -> dict[str, Any]:
    """Read REST-channel auto-queue retry & quota observation settings."""
    base = _base_store(store)
    saved = (
        base.get("settings", _settings_record_id(owner_id), owner_id)
        if base is not None and hasattr(base, "get")
        else None
    )
    saved = saved if isinstance(saved, Mapping) else {}
    raw_mode = saved.get("local_window_count_mode")
    count_mode = raw_mode if raw_mode in VALID_LOCAL_WINDOW_COUNT_MODES else "succeeded_only"
    return {
        "enabled": bool(saved.get("enabled", False)),
        "min_post_interval_seconds": _bounded_int(
            saved.get("min_post_interval_seconds"),
            MIN_POST_INTERVAL_DEFAULT,
            MIN_POST_INTERVAL_MIN,
            MIN_POST_INTERVAL_MAX,
        ),
        "retry_cooldown_seconds": _bounded_int(
            saved.get("retry_cooldown_seconds"),
            RETRY_COOLDOWN_DEFAULT,
            RETRY_COOLDOWN_MIN,
            RETRY_COOLDOWN_MAX,
        ),
        "max_total_attempts": _bounded_int(
            saved.get("max_total_attempts"),
            MAX_TOTAL_ATTEMPTS_DEFAULT,
            MAX_TOTAL_ATTEMPTS_MIN,
            MAX_TOTAL_ATTEMPTS_MAX,
        ),
        "max_attempts_per_account": _bounded_int(
            saved.get("max_attempts_per_account"),
            MAX_ATTEMPTS_PER_ACCOUNT_DEFAULT,
            MAX_ATTEMPTS_PER_ACCOUNT_MIN,
            MAX_ATTEMPTS_PER_ACCOUNT_MAX,
        ),
        "enforce_local_window_limits": bool(saved.get("enforce_local_window_limits", False)),
        "local_window_count_mode": count_mode,
        "quota_per_user_per_minute": _bounded_int(
            saved.get("quota_per_user_per_minute"),
            QUOTA_USER_1M_DEFAULT,
            QUOTA_USER_1M_MIN,
            QUOTA_USER_1M_MAX,
        ),
        "quota_per_user_per_4hours": _bounded_int(
            saved.get("quota_per_user_per_4hours"),
            QUOTA_USER_4H_DEFAULT,
            QUOTA_USER_4H_MIN,
            QUOTA_USER_4H_MAX,
        ),
        "quota_per_user_per_day": _bounded_int(
            saved.get("quota_per_user_per_day"),
            QUOTA_USER_DAY_DEFAULT,
            QUOTA_USER_DAY_MIN,
            QUOTA_USER_DAY_MAX,
        ),
        "quota_per_project_per_minute": _bounded_int(
            saved.get("quota_per_project_per_minute"),
            QUOTA_PROJECT_1M_DEFAULT,
            QUOTA_PROJECT_1M_MIN,
            QUOTA_PROJECT_1M_MAX,
        ),
        "updated_at": saved.get("updated_at"),
    }


def save_rest_allocation_retry_settings(
    store,
    owner_id: str,
    body: Mapping[str, Any],
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Validate and persist REST-channel auto-queue retry & quota settings."""
    if not isinstance(body, Mapping):
        raise ValueError("配置参数必须是对象")
    unknown = set(body.keys()) - _ALLOWED_SETTINGS_KEYS
    if unknown:
        raise ValueError("包含不支持的配置字段")

    current = rest_allocation_retry_settings(store, owner_id)

    def _req_bool(field: str) -> bool:
        val = body.get(field, current[field])
        if type(val) is not bool:
            raise ValueError(f"{field} 必须为布尔值")
        return val

    def _req_int(field: str, minimum: int, maximum: int, label: str) -> int:
        val = body.get(field, current[field])
        if type(val) is not int or not (minimum <= val <= maximum):
            raise ValueError(f"{label}必须为 {minimum} ~ {maximum} 之间的整数")
        return val

    enabled = _req_bool("enabled")
    min_post_interval = _req_int(
        "min_post_interval_seconds", MIN_POST_INTERVAL_MIN, MIN_POST_INTERVAL_MAX, "最小发包间隔"
    )
    retry_cooldown = _req_int(
        "retry_cooldown_seconds", RETRY_COOLDOWN_MIN, RETRY_COOLDOWN_MAX, "重试喘息间隔"
    )
    max_total_attempts = _req_int(
        "max_total_attempts", MAX_TOTAL_ATTEMPTS_MIN, MAX_TOTAL_ATTEMPTS_MAX, "单次任务最大尝试次数"
    )
    max_attempts_per_account = _req_int(
        "max_attempts_per_account", MAX_ATTEMPTS_PER_ACCOUNT_MIN, MAX_ATTEMPTS_PER_ACCOUNT_MAX, "单账号最大尝试次数"
    )
    enforce_local = _req_bool("enforce_local_window_limits")
    count_mode = body.get("local_window_count_mode", current["local_window_count_mode"])
    if not isinstance(count_mode, str) or count_mode not in VALID_LOCAL_WINDOW_COUNT_MODES:
        raise ValueError("local_window_count_mode 只能为 succeeded_only 或 all_attempts")
    quota_1m = _req_int(
        "quota_per_user_per_minute", QUOTA_USER_1M_MIN, QUOTA_USER_1M_MAX, "单用户每分钟速率阈值"
    )
    quota_4h = _req_int(
        "quota_per_user_per_4hours", QUOTA_USER_4H_MIN, QUOTA_USER_4H_MAX, "单用户 4 小时参考配额"
    )
    quota_day = _req_int(
        "quota_per_user_per_day", QUOTA_USER_DAY_MIN, QUOTA_USER_DAY_MAX, "单用户 24 小时参考配额"
    )
    quota_proj_1m = _req_int(
        "quota_per_project_per_minute", QUOTA_PROJECT_1M_MIN, QUOTA_PROJECT_1M_MAX, "项目级每分钟速率阈值"
    )

    base = _base_store(store)
    ident = _settings_record_id(owner_id)
    ts = int(time.time() if now is None else now)
    payload = {
        "enabled": enabled,
        "min_post_interval_seconds": min_post_interval,
        "retry_cooldown_seconds": retry_cooldown,
        "max_total_attempts": max_total_attempts,
        "max_attempts_per_account": max_attempts_per_account,
        "enforce_local_window_limits": enforce_local,
        "local_window_count_mode": count_mode,
        "quota_per_user_per_minute": quota_1m,
        "quota_per_user_per_4hours": quota_4h,
        "quota_per_user_per_day": quota_day,
        "quota_per_project_per_minute": quota_proj_1m,
        "updated_at": ts,
    }
    with base.admission_lock() as acquired:
        if not acquired:
            raise RuntimeError("REST 抢卡策略正在保存，请稍后重试")
        existing = base.get("settings", ident, owner_id)
        if existing:
            base.update("settings", ident, payload, owner_id)
        else:
            base.create("settings", owner_id, payload, record_id=ident)
    return copy.deepcopy(payload)


def effective_rest_max_attempts(job: Mapping[str, Any] | None, rest_cfg: Mapping[str, Any]) -> int:
    """Resolve effective total REST allocation attempts per §5.1 budget precedence."""
    if not rest_cfg.get("enabled"):
        return 1
    global_cap = _bounded_int(
        rest_cfg.get("max_total_attempts"),
        MAX_TOTAL_ATTEMPTS_DEFAULT,
        MAX_TOTAL_ATTEMPTS_MIN,
        MAX_TOTAL_ATTEMPTS_MAX,
    )
    raw = None
    if isinstance(job, Mapping):
        raw = job.get("max_allocation_attempts")
        if raw is None and isinstance(job.get("execution_policy"), Mapping):
            raw = job["execution_policy"].get("max_allocation_attempts")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 1:
        return min(int(raw), global_cap)
    return global_cap


def google_sub_group_key(google_sub: str | None) -> str | None:
    """Return a non-reversible 12-hex-char grouping tag for a google_sub (for UI/API aggregation)."""
    if not isinstance(google_sub, str) or not google_sub.strip():
        return None
    return hashlib.sha256(google_sub.strip().encode("utf-8")).hexdigest()[:12]


def classify_rest_429_scope(response: Any) -> Literal["project", "user"]:
    """Inspect a 429 RESOURCE_EXHAUSTED response body to separate project-wide vs per-user limits.

    Never returns raw response text; defaults safely to ``"user"`` when ambiguous or per-user-per-project.
    """
    if response is None:
        return "user"
    try:
        payload = response if isinstance(response, Mapping) else response.json()
    except Exception:
        return "user"
    if not isinstance(payload, Mapping):
        return "user"
    error = payload.get("error")
    if not isinstance(error, Mapping):
        return "user"

    tokens: list[str] = []
    msg = error.get("message")
    if isinstance(msg, str) and msg:
        tokens.append(msg)
    for detail in error.get("details") or []:
        if not isinstance(detail, Mapping):
            continue
        meta = detail.get("metadata")
        if isinstance(meta, Mapping):
            for key in ("quota_limit", "quota_metric", "quota_limit_value", "consumer", "reason"):
                val = meta.get(key)
                if isinstance(val, str) and val:
                    tokens.append(val)
        for violation in detail.get("violations") or []:
            if not isinstance(violation, Mapping):
                continue
            for key in ("subject", "description", "quota_id"):
                val = violation.get(key)
                if isinstance(val, str) and val:
                    tokens.append(val)

    combined = " ".join(tokens).lower()
    if not combined:
        return "user"
    has_user_marker = any(
        marker in combined
        for marker in ("per_user", "peruser", "per-user", "per user", "user_quota", "user:")
    )
    if has_user_marker:
        return "user"
    has_project_marker = any(
        marker in combined
        for marker in ("per_project", "perproject", "per-project", "per project", "project_quota", "project:")
    )
    return "project" if has_project_marker else "user"


def operation_rate_limit_scope(operation: Mapping, reason: str | None) -> Literal["project", "user"] | None:
    """A gRPC code 8 alone can also indicate a capacity failure."""
    error = operation["error"]
    if reason == "NO_RUNTIMES":
        return None
    if (
        reason in ("RATE_LIMIT_EXCEEDED", "QUOTA_EXCEEDED", "RESOURCE_EXHAUSTED")
        or error.get("code") in (429, "429")
        or error.get("status") == "RESOURCE_EXHAUSTED"
    ):
        return classify_rest_429_scope(operation)
    if error.get("code") in (8, "8"):
        for detail in error.get("details") or []:
            if not isinstance(detail, Mapping):
                continue
            metadata = detail.get("metadata")
            if detail.get("@type") == "type.googleapis.com/google.rpc.QuotaFailure" or (
                isinstance(metadata, Mapping) and ("quota_limit" in metadata or "quota_metric" in metadata)
            ):
                return classify_rest_429_scope(operation)
    return None


def rest_credential_identity(
    account_row: Mapping[str, Any],
    credentials: Sequence[Mapping[str, Any]],
) -> tuple[bool, str | None, str | None, str | None]:
    """Validate an account's CLI + colab_rest credentials for REST scheduling.

    Returns ``(ok, error_code, google_sub, gcp_project_key)``.
    """
    cli_cred = account_credential(account_row, "colab", credentials)
    cli_state, _ = credential_state("colab", cli_cred)
    if cli_state != "healthy" or not is_cli_tunnel_credential(cli_cred):
        return False, "NATIVE_SSH_CLI_REQUIRED", None, None

    rest_cred = account_credential(account_row, "colab_rest", credentials)
    rest_state, _ = credential_state("colab_rest", rest_cred)
    if rest_state == "not_connected":
        return False, "ACCOUNT_COLAB_REST_NOT_CONNECTED", None, None
    if rest_state != "healthy":
        code = "OAUTH_CLIENT_MISCONFIGURED" if rest_state == "client_misconfigured" else "ACCOUNT_COLAB_REST_REAUTH_REQUIRED"
        return False, code, None, None

    cli_sub = str((cli_cred or {}).get("google_sub") or "").strip()
    rest_sub = str((rest_cred or {}).get("google_sub") or "").strip()
    if not cli_sub or not rest_sub or cli_sub != rest_sub:
        return False, "ACCOUNT_COLAB_REST_REAUTH_REQUIRED", None, None

    proj_key = (
        str((rest_cred or {}).get("gcp_project_number") or "").strip()
        or extract_gcp_project_key((rest_cred or {}).get("client_id"))
        or "default"
    )
    return True, None, rest_sub, proj_key


def prune_expired_events_in_tx(session, *, now: float) -> int:
    cutoff = float(now) - RETENTION_SECONDS
    stmt = sql_delete(ColabRestQuotaEventRow).where(ColabRestQuotaEventRow.reserved_at_epoch < cutoff)
    result = session.execute(stmt)
    return int(result.rowcount or 0)


def _kth_unlock_epoch(timestamps: Sequence[float], limit: int, window_seconds: float) -> float | None:
    if limit <= 0 or len(timestamps) < limit:
        return None
    ordered = sorted((float(ts) for ts in timestamps), reverse=True)
    return ordered[limit - 1] + float(window_seconds)


def evaluate_subject_quota_from_rows(
    rows: Sequence[ColabRestQuotaEventRow],
    *,
    google_sub: str,
    gcp_project_key: str,
    cfg: Mapping[str, Any],
    now: float,
    exclude_request_id: str | None = None,
) -> dict[str, Any]:
    """Pure quota & throttle evaluation for a single (google_sub, gcp_project_key) against loaded ledger rows."""
    now_f = float(now)
    user_1m_limit = int(cfg["quota_per_user_per_minute"])
    user_4h_limit = int(cfg["quota_per_user_per_4hours"])
    user_24h_limit = int(cfg["quota_per_user_per_day"])
    project_1m_limit = int(cfg["quota_per_project_per_minute"])
    min_post_interval = float(cfg["min_post_interval_seconds"])
    retry_cooldown = float(cfg["retry_cooldown_seconds"])
    enforce_local = bool(cfg.get("enforce_local_window_limits", False))
    count_mode = str(cfg.get("local_window_count_mode") or "succeeded_only")

    cutoff_1m = now_f - WINDOW_1M_SECONDS
    cutoff_4h = now_f - WINDOW_4H_SECONDS
    cutoff_24h = now_f - WINDOW_24H_SECONDS

    user_1m_ts: list[float] = []
    project_1m_ts: list[float] = []
    user_4h_attempt_ts: list[float] = []
    user_4h_succ_ts: list[float] = []
    user_24h_attempt_ts: list[float] = []
    user_24h_succ_ts: list[float] = []

    user_cooldown_until: float | None = None
    project_cooldown_until: float | None = None
    last_post_at: float | None = None
    last_finished_at: float | None = None

    for row in rows:
        if exclude_request_id and row.request_id == exclude_request_id:
            continue
        state = str(row.state or "")
        res_ts = float(row.reserved_at_epoch)
        same_user = row.google_sub == google_sub
        same_project = row.gcp_project_key == gcp_project_key

        if same_user and state == STATE_RATE_LIMITED_USER and row.cooldown_until_epoch is not None:
            cd = float(row.cooldown_until_epoch)
            if cd > now_f and (user_cooldown_until is None or cd > user_cooldown_until):
                user_cooldown_until = cd
        if same_project and state == STATE_RATE_LIMITED_PROJECT and row.cooldown_until_epoch is not None:
            cd = float(row.cooldown_until_epoch)
            if cd > now_f and (project_cooldown_until is None or cd > project_cooldown_until):
                project_cooldown_until = cd

        if state not in COUNTED_ATTEMPT_STATES:
            continue

        if same_project and res_ts >= cutoff_1m:
            project_1m_ts.append(res_ts)

        if same_user:
            post_ts = float(row.sent_at_epoch) if row.sent_at_epoch is not None else res_ts
            if last_post_at is None or post_ts > last_post_at:
                last_post_at = post_ts
            if state in TERMINAL_COUNTED_STATES and row.finished_at_epoch is not None:
                fin_ts = float(row.finished_at_epoch)
                if last_finished_at is None or fin_ts > last_finished_at:
                    last_finished_at = fin_ts

            if res_ts >= cutoff_1m:
                user_1m_ts.append(res_ts)
            if res_ts >= cutoff_4h:
                user_4h_attempt_ts.append(res_ts)
                if state == STATE_SUCCEEDED:
                    user_4h_succ_ts.append(res_ts)
            if res_ts >= cutoff_24h:
                user_24h_attempt_ts.append(res_ts)
                if state == STATE_SUCCEEDED:
                    user_24h_succ_ts.append(res_ts)

    active_cooldown_until: float | None = None
    active_cooldown_scope: str | None = None
    if project_cooldown_until is not None and (
        user_cooldown_until is None or project_cooldown_until >= user_cooldown_until
    ):
        active_cooldown_until = project_cooldown_until
        active_cooldown_scope = "project"
    elif user_cooldown_until is not None:
        active_cooldown_until = user_cooldown_until
        active_cooldown_scope = "user"

    # Evaluate every blocking condition and its unlock timestamp.
    blocks: list[tuple[int, str, float, bool, str | None]] = []
    # Tuple: (priority, reason, ready_at, is_long_block, error_code)

    if active_cooldown_until is not None and active_cooldown_until > now_f:
        rem = active_cooldown_until - now_f
        is_long = rem > SHORT_COOLDOWN_MAX_SECONDS
        reason = "rate_limited_project" if active_cooldown_scope == "project" else "rate_limited_user"
        blocks.append((0 if is_long else 2, reason, active_cooldown_until, is_long, ERR_RATE_LIMITED))

    if enforce_local:
        ts_4h = user_4h_succ_ts if count_mode == "succeeded_only" else user_4h_attempt_ts
        ts_24h = user_24h_succ_ts if count_mode == "succeeded_only" else user_24h_attempt_ts
        unlock_4h = _kth_unlock_epoch(ts_4h, user_4h_limit, WINDOW_4H_SECONDS)
        if unlock_4h is not None and unlock_4h > now_f:
            blocks.append((1, "quota_4h_exhausted", unlock_4h, True, ERR_QUOTA_EXHAUSTED))
        unlock_24h = _kth_unlock_epoch(ts_24h, user_24h_limit, WINDOW_24H_SECONDS)
        if unlock_24h is not None and unlock_24h > now_f:
            blocks.append((1, "quota_24h_exhausted", unlock_24h, True, ERR_QUOTA_EXHAUSTED))

    unlock_proj_1m = _kth_unlock_epoch(project_1m_ts, project_1m_limit, WINDOW_1M_SECONDS)
    if unlock_proj_1m is not None and unlock_proj_1m > now_f:
        blocks.append((3, "rate_1m_project", unlock_proj_1m, False, ERR_THROTTLED))

    unlock_user_1m = _kth_unlock_epoch(user_1m_ts, user_1m_limit, WINDOW_1M_SECONDS)
    if unlock_user_1m is not None and unlock_user_1m > now_f:
        blocks.append((4, "rate_1m_user", unlock_user_1m, False, ERR_THROTTLED))

    if last_post_at is not None and now_f < last_post_at + min_post_interval:
        blocks.append((5, "min_post_interval", last_post_at + min_post_interval, False, ERR_THROTTLED))

    if last_finished_at is not None and now_f < last_finished_at + retry_cooldown:
        blocks.append((6, "retry_cooldown", last_finished_at + retry_cooldown, False, ERR_THROTTLED))

    if blocks:
        blocks.sort(key=lambda item: (item[0], -item[2]))
        top_reason = blocks[0][1]
        is_long_block = any(item[3] for item in blocks)
        next_ready_at = max(item[2] for item in blocks)
        err_code = blocks[0][4]
        can_send_now = False
    else:
        top_reason = None
        is_long_block = False
        next_ready_at = None
        err_code = None
        can_send_now = True

    return {
        "google_sub_group": google_sub_group_key(google_sub),
        "gcp_project_key": gcp_project_key,
        "window_1m_attempts": len(user_1m_ts),
        "window_1m_limit": user_1m_limit,
        "project_1m_attempts": len(project_1m_ts),
        "project_1m_limit": project_1m_limit,
        "window_4h_succeeded": len(user_4h_succ_ts),
        "window_4h_attempts": len(user_4h_attempt_ts),
        "window_4h_limit": user_4h_limit,
        "window_24h_succeeded": len(user_24h_succ_ts),
        "window_24h_attempts": len(user_24h_attempt_ts),
        "window_24h_limit": user_24h_limit,
        "enforce_local_window_limits": enforce_local,
        "local_window_count_mode": count_mode,
        "user_cooldown_until": round(user_cooldown_until, 1) if user_cooldown_until is not None else None,
        "project_cooldown_until": round(project_cooldown_until, 1) if project_cooldown_until is not None else None,
        "active_cooldown_until": round(active_cooldown_until, 1) if active_cooldown_until is not None else None,
        "active_cooldown_scope": active_cooldown_scope,
        "last_post_at": round(last_post_at, 1) if last_post_at is not None else None,
        "last_finished_at": round(last_finished_at, 1) if last_finished_at is not None else None,
        "can_send_now": can_send_now,
        "next_ready_at": round(next_ready_at, 1) if next_ready_at is not None else None,
        "block_reason": top_reason,
        "is_long_block": is_long_block,
        "error_code": err_code,
    }


def rank_rest_candidates(candidates, ledger_rows, balances, *, cfg, now):
    """Choose one usable project per subject before ranking subjects by recent usage."""
    by_subject = {}
    for candidate in candidates:
        sub = candidate["google_sub"]
        aid = candidate["account_id"]
        quota = evaluate_subject_quota_from_rows(
            ledger_rows, google_sub=sub, gcp_project_key=candidate["gcp_project_key"], cfg=cfg, now=now,
        )
        balance = float(balances.get(aid) or 0.0)
        bucket = 0 if quota["can_send_now"] else (2 if quota["is_long_block"] else 1)
        ready_at = 0.0 if bucket == 0 else float(quota["next_ready_at"] or float("inf"))
        priority = (bucket, ready_at, candidate["job_attempts"], -balance, aid)
        if sub not in by_subject or priority < by_subject[sub][0]:
            by_subject[sub] = (priority, {**candidate, "cu_balance": balance, "quota": quota})

    ready, waiting, blocked = [], [], []
    for (bucket, *_), entry in by_subject.values():
        (ready, waiting, blocked)[bucket].append(entry)

    def usage(entry):
        q = entry["quota"]
        return (q["window_4h_succeeded"], q["window_4h_attempts"], q["last_post_at"] or 0.0,
                -entry["cu_balance"], entry["account_id"])

    ready.sort(key=usage)
    waiting.sort(key=lambda e: (e["quota"]["next_ready_at"] or now, *usage(e)))
    blocked.sort(key=lambda e: (e["quota"]["next_ready_at"] or float("inf"), e["account_id"]))
    return ready, waiting, blocked


def load_owner_window_rows_in_tx(
    session,
    owner_id: str,
    *,
    now: float,
    google_subs: Sequence[str] | None = None,
    gcp_project_keys: Sequence[str] | None = None,
) -> list[ColabRestQuotaEventRow]:
    cutoff = float(now) - WINDOW_24H_SECONDS
    stmt = select(ColabRestQuotaEventRow).where(
        ColabRestQuotaEventRow.owner_id == owner_id,
        or_(
            ColabRestQuotaEventRow.reserved_at_epoch >= cutoff,
            ColabRestQuotaEventRow.cooldown_until_epoch > float(now),
        ),
    )
    if google_subs is not None or gcp_project_keys is not None:
        clauses = []
        if google_subs:
            clauses.append(ColabRestQuotaEventRow.google_sub.in_(tuple(google_subs)))
        if gcp_project_keys:
            clauses.append(ColabRestQuotaEventRow.gcp_project_key.in_(tuple(gcp_project_keys)))
        if clauses:
            stmt = stmt.where(or_(*clauses))
    return list(session.scalars(stmt).all())


def evaluate_subject_quota_in_tx(
    session,
    owner_id: str,
    *,
    google_sub: str,
    gcp_project_key: str,
    cfg: Mapping[str, Any],
    now: float,
    exclude_request_id: str | None = None,
) -> dict[str, Any]:
    rows = load_owner_window_rows_in_tx(
        session,
        owner_id,
        now=now,
        google_subs=(google_sub,),
        gcp_project_keys=(gcp_project_key,),
    )
    return evaluate_subject_quota_from_rows(
        rows,
        google_sub=google_sub,
        gcp_project_key=gcp_project_key,
        cfg=cfg,
        now=now,
        exclude_request_id=exclude_request_id,
    )


def _dialect_insert(session):
    bind = session.get_bind()
    if bind is not None and bind.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert

        return insert
    from sqlalchemy.dialects.sqlite import insert

    return insert


def job_attempts_in_tx(session, owner_id: str, job_id: str) -> dict[str, int]:
    """Count unique create requests, including uncertain in-flight sends, across all accounts."""
    event = ColabRestQuotaEventRow
    return dict(session.execute(
        select(event.account_id, func.count()).where(
            event.owner_id == owner_id, event.job_id == job_id, event.state.in_(COUNTED_ATTEMPT_STATES),
        ).group_by(event.account_id)
    ).all())


def reserve_rest_create_slot(
    store,
    owner_id: str,
    *,
    request_id: str,
    lease_id: str,
    job_id: str,
    account_id: str,
    google_sub: str,
    gcp_project_key: str,
    spec_id: str,
    require_job: bool = False,
    now: float | None = None,
    cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically check quota/throttle limits and reserve an idempotent ledger row before POST /v1beta/runtimes.

    Returns ``{"reserved": True, "replayed": bool, "event_id": str, "state": str, "quota": dict}``
    or ``{"reserved": False, "replayed": False, "quota": dict}``.
    """
    from .ccu import begin_owner_transaction

    if not _has_sql_store(store):
        raise RuntimeError("官方 REST API 创建需要持久化配额账本")
    base = _base_store(store)
    now_f = float(time.time() if now is None else now)
    effective_cfg = dict(cfg) if cfg is not None else rest_allocation_retry_settings(base, owner_id)

    with base.db_lock(), base.Session.begin() as session:
        begin_owner_transaction(session, owner_id)
        job = session.get(GpuJobRow, job_id)
        if (require_job and job is None) or (job is not None and job.owner_id != owner_id):
            raise ValueError("无法确认 REST 任务归属")
        existing = session.scalar(
            select(ColabRestQuotaEventRow).where(
                ColabRestQuotaEventRow.owner_id == owner_id,
                ColabRestQuotaEventRow.request_id == request_id,
            )
        )
        if existing is not None and existing.state != STATE_FAILED_BEFORE_SEND:
            if (existing.job_id, existing.lease_id, existing.account_id, existing.google_sub, existing.gcp_project_key) != (
                job_id, lease_id, account_id, google_sub, gcp_project_key,
            ):
                raise ValueError("REST request_id 与原任务、租约或账号不一致")
            return {
                "reserved": True,
                "replayed": True,
                "event_id": existing.id,
                "state": existing.state,
                "quota": evaluate_subject_quota_in_tx(
                    session,
                    owner_id,
                    google_sub=google_sub,
                    gcp_project_key=gcp_project_key,
                    cfg=effective_cfg,
                    now=now_f,
                    exclude_request_id=request_id,
                ),
            }

        if job is not None:
            attempts = job_attempts_in_tx(session, owner_id, job_id)
            if (
                sum(attempts.values()) >= effective_rest_max_attempts(job.data, effective_cfg)
                or attempts.get(account_id, 0) >= effective_cfg["max_attempts_per_account"]
            ):
                return {
                    "reserved": False, "replayed": False, "event_id": None, "state": None,
                    "quota": {"error_code": ERR_ATTEMPT_BUDGET_EXHAUSTED, "block_reason": "attempt_budget"},
                }

        quota = evaluate_subject_quota_in_tx(
            session,
            owner_id,
            google_sub=google_sub,
            gcp_project_key=gcp_project_key,
            cfg=effective_cfg,
            now=now_f,
            exclude_request_id=request_id,
        )
        if not quota["can_send_now"]:
            return {
                "reserved": False,
                "replayed": False,
                "event_id": None,
                "state": None,
                "quota": quota,
            }

        if existing is not None and existing.state == STATE_FAILED_BEFORE_SEND:
            existing.lease_id = lease_id
            existing.job_id = job_id
            existing.account_id = account_id
            existing.google_sub = google_sub
            existing.gcp_project_key = gcp_project_key
            existing.spec_id = spec_id
            existing.state = STATE_RESERVED
            existing.reserved_at_epoch = now_f
            existing.sent_at_epoch = None
            existing.finished_at_epoch = None
            existing.cooldown_until_epoch = None
            session.flush()
            event_id = existing.id
        else:
            event_id = str(uuid.uuid4())
            ins = _dialect_insert(session)(ColabRestQuotaEventRow).values(
                id=event_id,
                owner_id=owner_id,
                request_id=request_id,
                lease_id=lease_id,
                job_id=job_id,
                account_id=account_id,
                google_sub=google_sub,
                gcp_project_key=gcp_project_key,
                spec_id=spec_id,
                state=STATE_RESERVED,
                reserved_at_epoch=now_f,
                sent_at_epoch=None,
                finished_at_epoch=None,
                cooldown_until_epoch=None,
            ).on_conflict_do_nothing(index_elements=["owner_id", "request_id"])
            session.execute(ins)
            row = session.scalar(
                select(ColabRestQuotaEventRow).where(
                    ColabRestQuotaEventRow.owner_id == owner_id,
                    ColabRestQuotaEventRow.request_id == request_id,
                )
            )
            if row is not None:
                event_id = row.id
        prune_expired_events_in_tx(session, now=now_f)
        return {
            "reserved": True,
            "replayed": False,
            "event_id": event_id,
            "state": STATE_RESERVED,
            "quota": quota,
        }


def mark_rest_create_sent(
    store,
    owner_id: str,
    request_id: str,
    *,
    now: float | None = None,
) -> bool:
    """Mark a reserved event as actually sent on the wire (idempotent across 401 refresh retries)."""
    if not _has_sql_store(store) or not request_id:
        return False
    base = _base_store(store)
    now_f = float(time.time() if now is None else now)
    with base.db_lock(), base.Session.begin() as session:
        base.begin_immediate(session)
        row = session.scalar(
            select(ColabRestQuotaEventRow).where(
                ColabRestQuotaEventRow.owner_id == owner_id,
                ColabRestQuotaEventRow.request_id == request_id,
            ).with_for_update()
        )
        if row is None or row.state != STATE_RESERVED:
            return False
        row.state = STATE_SENT
        row.sent_at_epoch = now_f
        session.flush()
        return True


def mark_rest_create_failed_before_send(
    store,
    owner_id: str,
    request_id: str,
    *,
    pool_timeout: bool = False,
    now: float | None = None,
) -> bool:
    """Release a reserved 1-minute slot when failure occurs strictly before sending POST /v1beta/runtimes."""
    if not _has_sql_store(store) or not request_id:
        return False
    base = _base_store(store)
    now_f = float(time.time() if now is None else now)
    with base.db_lock(), base.Session.begin() as session:
        base.begin_immediate(session)
        row = session.scalar(
            select(ColabRestQuotaEventRow).where(
                ColabRestQuotaEventRow.owner_id == owner_id,
                ColabRestQuotaEventRow.request_id == request_id,
            ).with_for_update()
        )
        expected = STATE_SENT if pool_timeout else STATE_RESERVED
        if row is None or row.state != expected:
            return False
        row.sent_at_epoch = None
        row.state = STATE_FAILED_BEFORE_SEND
        row.finished_at_epoch = now_f
        session.flush()
        return True


def mark_rest_create_rate_limited(
    store,
    owner_id: str,
    request_id: str,
    *,
    scope: Literal["project", "user"] = "user",
    now: float | None = None,
) -> dict[str, Any] | None:
    """Record an upstream HTTP 429 and compute progressive backoff cooldown (65s -> 300s -> 900s)."""
    if not _has_sql_store(store) or not request_id:
        return None
    base = _base_store(store)
    now_f = float(time.time() if now is None else now)
    target_state = STATE_RATE_LIMITED_PROJECT if scope == "project" else STATE_RATE_LIMITED_USER

    with base.db_lock(), base.Session.begin() as session:
        base.begin_immediate(session)
        row = session.scalar(
            select(ColabRestQuotaEventRow).where(
                ColabRestQuotaEventRow.owner_id == owner_id,
                ColabRestQuotaEventRow.request_id == request_id,
            )
        )
        if row is None:
            return None
        if row.state in {STATE_RATE_LIMITED_USER, STATE_RATE_LIMITED_PROJECT} and row.cooldown_until_epoch is not None:
            return {
                "scope": "project" if row.state == STATE_RATE_LIMITED_PROJECT else "user",
                "cooldown_until": float(row.cooldown_until_epoch),
                "cooldown_seconds": max(0.0, float(row.cooldown_until_epoch) - now_f),
                "state": row.state,
            }

        cutoff = now_f - RATE_LIMIT_STREAK_WINDOW_SECONDS
        stmt = select(ColabRestQuotaEventRow).where(
            ColabRestQuotaEventRow.owner_id == owner_id,
            ColabRestQuotaEventRow.reserved_at_epoch >= cutoff,
            ColabRestQuotaEventRow.request_id != request_id,
        )
        if scope == "project":
            stmt = stmt.where(ColabRestQuotaEventRow.gcp_project_key == row.gcp_project_key)
        else:
            stmt = stmt.where(ColabRestQuotaEventRow.google_sub == row.google_sub)
        stmt = stmt.order_by(ColabRestQuotaEventRow.reserved_at_epoch.desc())

        prior_429_streak = 0
        for prev in session.scalars(stmt).all():
            if prev.state == STATE_SUCCEEDED:
                break
            if prev.state == target_state:
                prior_429_streak += 1

        cooldown_idx = min(prior_429_streak, len(RATE_LIMIT_COOLDOWN_SCHEDULE) - 1)
        cooldown_seconds = float(RATE_LIMIT_COOLDOWN_SCHEDULE[cooldown_idx])
        cooldown_until = now_f + cooldown_seconds

        row.state = target_state
        if row.sent_at_epoch is None:
            row.sent_at_epoch = row.reserved_at_epoch
        row.finished_at_epoch = now_f
        row.cooldown_until_epoch = cooldown_until
        session.flush()
        return {
            "scope": scope,
            "cooldown_until": cooldown_until,
            "cooldown_seconds": cooldown_seconds,
            "consecutive_429": prior_429_streak + 1,
            "state": target_state,
        }


def mark_rest_create_outcome(
    store,
    owner_id: str,
    request_id: str,
    *,
    state: str,
    now: float | None = None,
    only_if_inflight: bool = False,
) -> bool:
    """Finalize an inflight REST create ledger event (succeeded / no_runtimes / failed_unknown)."""
    if not _has_sql_store(store) or not request_id:
        return False
    if state not in {STATE_SUCCEEDED, STATE_NO_RUNTIMES, STATE_FAILED_UNKNOWN}:
        raise ValueError(f"不支持的终态: {state!r}")
    base = _base_store(store)
    now_f = float(time.time() if now is None else now)
    with base.db_lock(), base.Session.begin() as session:
        base.begin_immediate(session)
        row = session.scalar(
            select(ColabRestQuotaEventRow).where(
                ColabRestQuotaEventRow.owner_id == owner_id,
                ColabRestQuotaEventRow.request_id == request_id,
            )
        )
        if row is None:
            return False
        if only_if_inflight and row.state not in INFLIGHT_STATES:
            return False
        # Never downgrade a confirmed succeeded or explicit 429 row into failed_unknown.
        if row.state == STATE_SUCCEEDED and state != STATE_SUCCEEDED:
            return False
        if row.state in {STATE_RATE_LIMITED_USER, STATE_RATE_LIMITED_PROJECT} and state == STATE_FAILED_UNKNOWN:
            return False
        row.state = state
        if row.sent_at_epoch is None:
            row.sent_at_epoch = row.reserved_at_epoch
        if row.finished_at_epoch is None or state == STATE_SUCCEEDED:
            row.finished_at_epoch = now_f
        session.flush()
        return True


def account_rest_quota_map(
    repo,
    owner_id: str,
    accounts: Sequence[Mapping[str, Any]],
    credentials: Sequence[Mapping[str, Any]],
    *,
    now: float | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Batch-compute per-account REST quota snapshots for GET /api/gpu/accounts."""
    if not accounts:
        return {}
    now_f = float(time.time() if now is None else now)
    base = _base_store(repo)
    cfg = rest_allocation_retry_settings(base, owner_id)

    identities: dict[str, tuple[str, str]] = {}
    for acct in accounts:
        aid = str(acct.get("account_id") or acct.get("id") or "")
        if not aid:
            continue
        ok_id, _, sub, proj = rest_credential_identity(acct, credentials)
        if ok_id and sub and proj:
            identities[aid] = (sub, proj)

    if not identities:
        return {str(acct.get("account_id") or acct.get("id") or ""): None for acct in accounts}

    rows: list[ColabRestQuotaEventRow] = []
    if _has_sql_store(base):
        with base.db_lock(), base.Session() as session:
            rows = load_owner_window_rows_in_tx(session, owner_id, now=now_f)

    sub_to_accounts: dict[str, list[str]] = {}
    for aid, (sub, _) in identities.items():
        sub_to_accounts.setdefault(sub, []).append(aid)

    out: dict[str, dict[str, Any] | None] = {}
    for acct in accounts:
        aid = str(acct.get("account_id") or acct.get("id") or "")
        if not aid:
            continue
        pair = identities.get(aid)
        if pair is None:
            out[aid] = None
            continue
        sub, proj = pair
        snap = evaluate_subject_quota_from_rows(rows, google_sub=sub, gcp_project_key=proj, cfg=cfg, now=now_f)
        snap["shared_account_ids"] = sorted(sub_to_accounts.get(sub, [aid]))
        out[aid] = snap
    return out


def rest_quota_overview(
    repo,
    owner_id: str,
    *,
    now: float | None = None,
) -> dict[str, Any]:
    """Full REST quota overview for GET /api/gpu/compute/rest-quota and native status summary."""
    now_f = float(time.time() if now is None else now)
    base = _base_store(repo)
    cfg = rest_allocation_retry_settings(base, owner_id)
    accounts = [row for row in repo.list("accounts", owner_id) if not row.get("archived")]
    credentials = repo.list("credentials", owner_id)

    rows: list[ColabRestQuotaEventRow] = []
    if _has_sql_store(base):
        with base.db_lock(), base.Session() as session:
            rows = load_owner_window_rows_in_tx(session, owner_id, now=now_f)

    sub_accounts: dict[str, list[str]] = {}
    proj_accounts: dict[str, list[str]] = {}
    acct_identities: dict[str, tuple[bool, str | None, str | None, str | None]] = {}

    for acct in accounts:
        aid = str(acct.get("account_id") or acct.get("id") or "")
        if not aid:
            continue
        ok_id, err_code, sub, proj = rest_credential_identity(acct, credentials)
        acct_identities[aid] = (ok_id, err_code, sub, proj)
        if ok_id and sub and proj:
            sub_accounts.setdefault(sub, []).append(aid)
            proj_accounts.setdefault(proj, []).append(aid)

    account_items: list[dict[str, Any]] = []
    seen_subs: set[str] = set()
    total_4h_succ = 0
    total_4h_att = 0
    total_24h_succ = 0
    total_24h_att = 0
    bound_accounts = 0
    ready_accounts = 0
    active_cooldown_subs: set[str] = set()
    earliest_ready_candidates: list[float] = []

    for acct in accounts:
        aid = str(acct.get("account_id") or acct.get("id") or "")
        if not aid:
            continue
        alias = str(acct.get("alias") or acct.get("label") or aid)
        cli_cred = account_credential(acct, "colab", credentials)
        cli_state, _ = credential_state("colab", cli_cred)
        rest_cred = account_credential(acct, "colab_rest", credentials)
        rest_state, _ = credential_state("colab_rest", rest_cred)
        ok_id, err_code, sub, proj = acct_identities[aid]

        snap = None
        if ok_id and sub and proj:
            bound_accounts += 1
            snap = evaluate_subject_quota_from_rows(rows, google_sub=sub, gcp_project_key=proj, cfg=cfg, now=now_f)
            snap["shared_account_ids"] = sorted(sub_accounts.get(sub, [aid]))
            if snap["can_send_now"] and acct.get("enabled", True) is not False and acct.get("allow_allocation", True) is not False:
                ready_accounts += 1
            if snap["next_ready_at"] is not None:
                earliest_ready_candidates.append(float(snap["next_ready_at"]))
            if snap["active_cooldown_until"] is not None:
                active_cooldown_subs.add(sub)
            if sub not in seen_subs:
                seen_subs.add(sub)
                total_4h_succ += int(snap["window_4h_succeeded"])
                total_4h_att += int(snap["window_4h_attempts"])
                total_24h_succ += int(snap["window_24h_succeeded"])
                total_24h_att += int(snap["window_24h_attempts"])

        account_items.append({
            "account_id": aid,
            "alias": alias,
            "enabled": acct.get("enabled", True) is not False,
            "allow_allocation": bool(acct.get("allow_allocation", False)),
            "colab_cli_connected": cli_state == "healthy" and is_cli_tunnel_credential(cli_cred),
            "colab_rest_connected": rest_state == "healthy",
            "colab_rest_auth_state": rest_state,
            "rest_ready": bool(ok_id and snap and snap["can_send_now"] and acct.get("enabled", True) is not False and acct.get("allow_allocation", False)),
            "reason_code": err_code if not ok_id else (snap["block_reason"] if snap else None),
            "google_sub_group": google_sub_group_key(sub),
            "shared_account_ids": sorted(sub_accounts.get(sub, [])) if sub else [],
            "gcp_project_key": proj,
            "rest_quota": snap,
        })

    # Project-level aggregation
    cutoff_1m = now_f - WINDOW_1M_SECONDS
    project_1m_limit = int(cfg["quota_per_project_per_minute"])
    projects_out: list[dict[str, Any]] = []
    for proj_key in sorted(proj_accounts.keys()):
        p_1m_ts = [
            float(r.reserved_at_epoch)
            for r in rows
            if r.gcp_project_key == proj_key
            and r.state in COUNTED_ATTEMPT_STATES
            and float(r.reserved_at_epoch) >= cutoff_1m
        ]
        p_cd_list = [
            float(r.cooldown_until_epoch)
            for r in rows
            if r.gcp_project_key == proj_key
            and r.state == STATE_RATE_LIMITED_PROJECT
            and r.cooldown_until_epoch is not None
            and float(r.cooldown_until_epoch) > now_f
        ]
        p_cd = max(p_cd_list) if p_cd_list else None
        p_unlock_1m = _kth_unlock_epoch(p_1m_ts, project_1m_limit, WINDOW_1M_SECONDS)
        if p_unlock_1m is not None and p_unlock_1m <= now_f:
            p_unlock_1m = None
        next_ready_vals = [t for t in (p_cd, p_unlock_1m) if t is not None and t > now_f]
        p_next_ready = max(next_ready_vals) if next_ready_vals else None
        projects_out.append({
            "gcp_project_key": proj_key,
            "account_ids": sorted(proj_accounts[proj_key]),
            "window_1m_attempts": len(p_1m_ts),
            "window_1m_limit": project_1m_limit,
            "cooldown_until": round(p_cd, 1) if p_cd is not None else None,
            "can_send_now": p_next_ready is None,
            "next_ready_at": round(p_next_ready, 1) if p_next_ready is not None else None,
        })

    earliest_ready_at = (
        round(min(earliest_ready_candidates), 1)
        if ready_accounts == 0 and earliest_ready_candidates
        else None
    )

    return {
        "settings": cfg,
        "summary": {
            "bound_accounts": bound_accounts,
            "ready_accounts": ready_accounts,
            "distinct_google_subs": len(seen_subs),
            "window_4h_succeeded": total_4h_succ,
            "window_4h_attempts": total_4h_att,
            "window_24h_succeeded": total_24h_succ,
            "window_24h_attempts": total_24h_att,
            "active_cooldown_count": len(active_cooldown_subs),
            "earliest_ready_at": earliest_ready_at,
        },
        "accounts": account_items,
        "projects": projects_out,
    }


def rest_quota_summary(repo, owner_id: str, *, now: float | None = None) -> dict[str, Any]:
    """Compact REST quota summary for GET /api/gpu/native/status."""
    overview = rest_quota_overview(repo, owner_id, now=now)
    return {
        **overview["summary"],
        "retry_enabled": bool(overview["settings"].get("enabled")),
        "enforce_local_window_limits": bool(overview["settings"].get("enforce_local_window_limits")),
    }
