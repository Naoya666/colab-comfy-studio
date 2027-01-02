"""Colab v1beta runtime lifecycle + v1 long-running Operations (official discoveries)."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
import secrets
import time
import uuid
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Literal
from urllib.parse import urlencode, urlparse

import httpx

from app.security import decrypt_secret, encrypt_secret

from .google import GoogleAuthStateError, GoogleError, GoogleService, GoogleTransientRefreshError

logger = logging.getLogger(__name__)

RUNTIME_MISSING = "provider_runtime_missing"
RUNTIME_MISSING_MESSAGE = "Colab 运行时已回收"
KEEPALIVE_INTERVAL_SECONDS = 60.0
KEEPALIVE_RETRY_SECONDS = 30.0
KERNEL_EXEC_INTERVAL_SECONDS = 240.0
TUNNEL_RECONCILE_WINDOW_SECONDS = 60.0
TUNNEL_RECONCILE_503_GRACE_SECONDS = 5.0


def tunnel_reconcile_ready_at(lease: dict | None, *, require_nbh: bool = True) -> float | None:
    """Return the epoch when an unknown CLI-tunnel assign POST may be reconciled via read-only GETs.

    - For explicit HTTP 503 during ``assign_post``: wait a short 5s grace window after the 503 response
      (capped at ``create_started + 60s``), then verify via ``nbh`` GET + assignments list.
    - For all other unknown failures (ReadTimeout, TCP/proxy disconnect, 500/502/504, invalid response):
      keep the full 60s window from ``create_started`` to guard against late remote provisioning.
    """
    if not isinstance(lease, dict):
        return None
    if require_nbh and not lease.get("tunnel_nbh"):
        return None
    if (
        lease.get("tunnel_endpoint")
        or int(lease.get("create_attempts") or 0) <= 0
        or lease.get("operation_done")
        or lease.get("create_started") is None
    ):
        return None
    try:
        create_started = float(lease["create_started"])
    except (TypeError, ValueError):
        return None
    default_ready = create_started + TUNNEL_RECONCILE_WINDOW_SECONDS
    diag = lease.get("last_create_diagnostics")
    if (
        isinstance(diag, dict)
        and diag.get("phase") == "assign_post"
        and diag.get("http_status") == 503
    ):
        failed_at: float | None = None
        raw_failed = lease.get("last_create_failed_at")
        if raw_failed is not None:
            try:
                failed_at = float(raw_failed)
            except (TypeError, ValueError):
                failed_at = None
        if failed_at is None and diag.get("elapsed_seconds") is not None:
            try:
                failed_at = create_started + max(0.0, float(diag["elapsed_seconds"]))
            except (TypeError, ValueError):
                failed_at = None
        if failed_at is not None:
            return min(default_ready, max(create_started, failed_at + TUNNEL_RECONCILE_503_GRACE_SECONDS))
    return default_ready

_SAFE_OUTCOME = re.compile(r"^[A-Z0-9_]{1,64}$")
_TUNNEL_OUTCOME_NUMERIC = {
    1: "QUOTA_DENIED_REQUESTED_VARIANTS",
    2: "QUOTA_EXCEEDED_USAGE_TIME",
    4: "SUCCESS",
    5: "DENYLISTED",
}


def runtime_status(result):
    if not isinstance(result, dict) or any(
        result.get(flag) for flag in ("allocation_unknown", "operation_pending", "ambiguous", "pending")
    ):
        return "unknown"
    if result.get("deleted") is True:
        return "missing"
    return "present" if result.get("deleted") is False else "unknown"


class ColabError(GoogleError):
    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        category: str | None = None,
        phase: str | None = None,
        http_status: int | None = None,
        timeout_kind: str | None = None,
        elapsed_seconds: float | None = None,
        outcome: str | None = None,
        remote_state_unknown: bool = False,
        retryable_before_post: bool = False,
        extra_diagnostics: dict | None = None,
    ):
        super().__init__(message)
        self.error_code = error_code
        self.category = category
        self.phase = phase
        self.http_status = http_status
        self.timeout_kind = timeout_kind
        self.elapsed_seconds = round(float(elapsed_seconds), 1) if elapsed_seconds is not None else None
        self.outcome = outcome
        self.remote_state_unknown = bool(remote_state_unknown)
        self.retryable_before_post = bool(retryable_before_post)
        self.extra_diagnostics = dict(extra_diagnostics) if isinstance(extra_diagnostics, Mapping) else {}

    def to_diagnostics(self) -> dict:
        data = {}
        for key in (
            "error_code",
            "category",
            "phase",
            "http_status",
            "timeout_kind",
            "elapsed_seconds",
            "outcome",
        ):
            value = getattr(self, key, None)
            if value is not None:
                data[key] = value
        for key in (
            "rate_limit_scope",
            "cooldown_until",
            "cooldown_seconds",
            "consecutive_429",
            "retry_after_epoch",
            "block_reason",
            "is_long_block",
            "activation_url",
        ):
            if key in self.extra_diagnostics and self.extra_diagnostics[key] is not None:
                data[key] = self.extra_diagnostics[key]
        return data


class ColabAllocationError(ColabError):
    def __init__(
        self,
        code,
        reason,
        *,
        message: str | None = None,
        error_code: str | None = None,
        category: str | None = None,
        phase: str | None = None,
        http_status: int | None = None,
        elapsed_seconds: float | None = None,
        outcome: str | None = None,
        remote_state_unknown: bool = False,
        extra_diagnostics: dict | None = None,
    ):
        self.reason = reason
        # Only the numeric code is shown; Google's own text may carry private data.
        if message is None:
            if reason == "NO_RUNTIMES":
                message = "Colab 暂时无法分配运行时（NO_RUNTIMES）；请稍后重试"
            else:
                message = f"Colab 分配 Operation 失败（code {code}）"
        resolved_code = error_code or ("gpu_capacity_unavailable" if reason == "NO_RUNTIMES" else "gpu_allocation_failed")
        resolved_category = category or ("capacity" if reason == "NO_RUNTIMES" else "upstream")
        resolved_outcome = outcome
        if resolved_outcome is None and isinstance(reason, str):
            norm = reason.strip().upper()
            if _SAFE_OUTCOME.fullmatch(norm):
                resolved_outcome = norm
        super().__init__(
            message,
            error_code=resolved_code,
            category=resolved_category,
            phase=phase,
            http_status=http_status,
            elapsed_seconds=elapsed_seconds,
            outcome=resolved_outcome,
            remote_state_unknown=remote_state_unknown,
            retryable_before_post=False,
            extra_diagnostics=extra_diagnostics,
        )

    @classmethod
    def from_operation_failure(cls, failure, **kwargs):
        if failure.get("rate_limit_scope") in ("user", "project"):
            from .colab_rest_quota import ERR_RATE_LIMITED

            kwargs.update(
                error_code=ERR_RATE_LIMITED, category="quota",
                message="官方 REST API 创建操作触发限流，请等待冷却结束后再试",
                extra_diagnostics={key: failure[key] for key in (
                    "rate_limit_scope", "cooldown_until", "cooldown_seconds", "consecutive_429",
                ) if key in failure},
            )
        return cls(failure.get("allocation_error_code"), failure.get("allocation_failure_reason"), **kwargs)


def _normalize_outcome(raw) -> str | None:
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, int):
        return _TUNNEL_OUTCOME_NUMERIC.get(raw)
    if isinstance(raw, str):
        norm = raw.strip().upper()
        if norm.startswith("OUTCOME_"):
            norm = norm[len("OUTCOME_"):]
        if _SAFE_OUTCOME.fullmatch(norm):
            return norm
    return None


def _classify_httpx_error(
    exc: httpx.HTTPError,
    *,
    phase: str | None,
    mutating: bool,
    elapsed: float,
    channel: str,
) -> ColabError:
    if isinstance(exc, httpx.ReadTimeout):
        timeout_kind, label, category = "read", "响应超时", "timeout"
        error_code = "colab_assign_timeout" if phase in {"assign_get", "assign_post", "v1beta_create"} else "colab_network_error"
    elif isinstance(exc, httpx.ConnectTimeout):
        timeout_kind, label, category, error_code = "connect", "连接超时", "network", "colab_network_error"
    elif isinstance(exc, httpx.WriteTimeout):
        timeout_kind, label, category, error_code = "write", "发送超时", "timeout", "colab_network_error"
    elif isinstance(exc, httpx.PoolTimeout):
        timeout_kind, label, category, error_code = "pool", "连接池等待超时", "timeout", "colab_network_error"
    elif isinstance(exc, httpx.ProxyError):
        timeout_kind, label, category, error_code = "proxy", "代理连接失败", "network", "colab_network_error"
    elif isinstance(exc, httpx.ConnectError):
        timeout_kind, label, category, error_code = "connect", "网络连接失败", "network", "colab_network_error"
    else:
        timeout_kind, label, category, error_code = "transport", "网络传输中断", "network", "colab_network_error"

    if mutating:
        if timeout_kind == "read":
            message = (
                f"等待 Colab 分配响应超时（{elapsed:.1f}s），可能是上游算力排队或网络波动；"
                "远端结果待确认，正在安全释放租约，完成后可重试"
            )
        else:
            message = (
                f"Colab {channel}网络异常（{label}，耗时 {elapsed:.1f}s）；"
                "远端结果可能未知，正在确认释放租约，完成后可重试"
            )
    elif phase == "assign_get":
        message = f"Colab 分配握手失败（{label}，耗时 {elapsed:.1f}s），未发送开机请求；请检查网络或稍后重试"
    else:
        message = f"Colab {channel}网络异常（{label}，耗时 {elapsed:.1f}s），远端结果可能未知，将保留租约进行协调"

    return ColabError(
        message,
        error_code=error_code,
        category=category,
        phase=phase,
        timeout_kind=timeout_kind,
        elapsed_seconds=elapsed,
        remote_state_unknown=bool(mutating),
        retryable_before_post=(not mutating) and (phase == "assign_get"),
    )


def _classify_http_status(
    status_code: int,
    *,
    phase: str | None,
    mutating: bool,
    elapsed: float,
    channel: str,
    response=None,
    is_rest_channel: bool = False,
) -> ColabError:
    if status_code == 403 and is_rest_channel and response is not None:
        from .google import parse_service_disabled_error

        disabled = parse_service_disabled_error(response)
        if disabled is not None:
            extra = {"activation_url": disabled["activation_url"]} if disabled.get("activation_url") else None
            return ColabError(
                "当前 GCP 项目尚未启用 Colaboratory API，请先在 GCP 控制台启用后再重试",
                error_code="COLAB_REST_API_DISABLED",
                category="auth",
                phase=phase,
                http_status=403,
                elapsed_seconds=elapsed,
                remote_state_unknown=False,
                retryable_before_post=False,
                extra_diagnostics=extra,
            )
    if status_code in {401, 403}:
        return ColabError(
            f"Colab 账号授权无效或无访问权限（HTTP {status_code}，耗时 {elapsed:.1f}s）；请检查账号授权或重新连接",
            error_code="colab_auth_failed",
            category="auth",
            phase=phase,
            http_status=status_code,
            elapsed_seconds=elapsed,
            remote_state_unknown=False,
            retryable_before_post=False,
        )
    if status_code == 412:
        return ColabError(
            f"Colab 拒绝分配运行时（HTTP 412，可能达到并发或配额上限，耗时 {elapsed:.1f}s）",
            error_code="colab_quota_exceeded",
            category="quota",
            phase=phase,
            http_status=status_code,
            elapsed_seconds=elapsed,
            remote_state_unknown=False,
            retryable_before_post=False,
        )
    if status_code == 429:
        if is_rest_channel:
            from .colab_rest_quota import ERR_RATE_LIMITED, classify_rest_429_scope

            scope = classify_rest_429_scope(response)
            scope_label = "项目级" if scope == "project" else "账号级"
            return ColabError(
                f"Colab 官方 REST API 触发上游 429 限流（{scope_label}，耗时 {elapsed:.1f}s）；已进入动态冷却保护",
                error_code=ERR_RATE_LIMITED,
                category="quota",
                phase=phase,
                http_status=429,
                elapsed_seconds=elapsed,
                remote_state_unknown=False,
                retryable_before_post=False,
                extra_diagnostics={"rate_limit_scope": scope},
            )
        return ColabError(
            f"Colab 请求过于频繁或触发限流（HTTP 429，耗时 {elapsed:.1f}s）；请稍后重试",
            error_code="colab_rate_limited",
            category="quota",
            phase=phase,
            http_status=status_code,
            elapsed_seconds=elapsed,
            remote_state_unknown=False,
            retryable_before_post=False,
        )
    if 400 <= status_code < 500:
        if phase == "assign_get":
            target = "分配握手请求"
        elif phase == "assign_post":
            target = "算力分配请求"
        elif phase == "v1beta_create":
            target = "运行时创建请求"
        elif channel == "隧道":
            target = " CLI 控制面请求"
        else:
            target = f"{channel}请求"
        if status_code == 400:
            reason = (
                "请求参数或 GPU 规格不被支持"
                if phase in {"assign_get", "assign_post", "v1beta_create"}
                else "请求参数无效"
            )
            message = f"Colab 拒绝了{target}（HTTP 400，{reason}，耗时 {elapsed:.1f}s）"
        else:
            message = f"Colab 拒绝了{target}（HTTP {status_code}，耗时 {elapsed:.1f}s）"
        return ColabError(
            message,
            error_code="colab_request_rejected",
            category="upstream",
            phase=phase,
            http_status=status_code,
            elapsed_seconds=elapsed,
            remote_state_unknown=False,
            retryable_before_post=False,
        )
    if mutating:
        return ColabError(
            f"Colab 服务端暂时不可用（HTTP {status_code}，等待 {elapsed:.1f}s），可能是上游算力分配繁忙；"
            "正在确认远端未创建实例后释放租约，完成后可重试",
            error_code="colab_upstream_unavailable",
            category="upstream",
            phase=phase,
            http_status=status_code,
            elapsed_seconds=elapsed,
            remote_state_unknown=True,
            retryable_before_post=False,
        )
    return ColabError(
        f"Colab 服务端暂时不可用（HTTP {status_code}，耗时 {elapsed:.1f}s）；请稍后重试",
        error_code="colab_upstream_unavailable",
        category="upstream",
        phase=phase,
        http_status=status_code,
        elapsed_seconds=elapsed,
        remote_state_unknown=False,
        retryable_before_post=(phase == "assign_get"),
    )


def _classify_tunnel_outcome(payload: dict, *, elapsed: float) -> ColabError | None:
    norm = _normalize_outcome(payload.get("outcome"))
    if not norm or norm == "SUCCESS":
        return None
    if any(key in norm for key in ("QUOTA_DENIED", "NO_RUNTIME", "UNAVAILABLE")):
        return ColabAllocationError(
            "TUNNEL_DENIED",
            "NO_RUNTIMES",
            message=f"Colab 拒绝分配所请求的 GPU 规格（{norm}，耗时 {elapsed:.1f}s）；请切换 GPU 规格或稍后重试",
            error_code="gpu_capacity_unavailable",
            category="capacity",
            phase="assign_post",
            http_status=200,
            elapsed_seconds=elapsed,
            outcome=norm,
            remote_state_unknown=False,
        )
    if any(key in norm for key in ("QUOTA_EXCEEDED", "TOO_MANY", "LIMIT")):
        return ColabAllocationError(
            "TUNNEL_QUOTA",
            norm,
            message=f"Colab 账号配额或并发已达上限（{norm}，耗时 {elapsed:.1f}s），拒绝分配新运行时",
            error_code="colab_quota_exceeded",
            category="quota",
            phase="assign_post",
            http_status=200,
            elapsed_seconds=elapsed,
            outcome=norm,
            remote_state_unknown=False,
        )
    if any(key in norm for key in ("DENYLIST", "BANNED", "RESTRICTED")):
        return ColabAllocationError(
            "TUNNEL_DENYLISTED",
            norm,
            message=f"Colab 账号当前受限（{norm}，耗时 {elapsed:.1f}s），拒绝分配运行时",
            error_code="colab_auth_failed",
            category="auth",
            phase="assign_post",
            http_status=200,
            elapsed_seconds=elapsed,
            outcome=norm,
            remote_state_unknown=False,
        )
    return None


_CLI_PUBLIC_CLIENT_ID = "764086051850-6qr4p6gpi6hn506pt8ejuq83di341hur.apps.googleusercontent.com"
_TUNNEL_BASE_URL = "https://colab.research.google.com"
_XSSI_PREFIX = ")]}'\n"
# Single-shape accelerators in Colab CLI `/tun/m/assign`: passing `shape=hm` causes HTTP 400.
_HIGH_MEM_ONLY_ACCELERATORS = frozenset({"L4", "G4", "H100", "V5E1", "V6E1"})


def _uuid_to_web_safe_base64(uuid_val: uuid.UUID) -> str:
    uuid_str = str(uuid_val)
    return uuid_str.replace("-", "_") + ("." * (44 - len(uuid_str)))


_RUNTIME_ID = re.compile(r"^[a-z](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_RUNTIME = re.compile(r"^runtimes/([a-z](?:[a-z0-9-]{0,61}[a-z0-9])?)$")
_OPERATION = re.compile(r"^operations/[A-Za-z0-9._~-]+$")
_VARIANTS = {"VARIANT_CPU", "VARIANT_GPU", "VARIANT_TPU"}
_VARIANT_ALIASES = {"CPU": "VARIANT_CPU", "GPU": "VARIANT_GPU", "TPU": "VARIANT_TPU"}
_SHAPES = {"SHAPE_STANDARD", "SHAPE_HIGHMEM"}
_SHAPE_ALIASES = {"STANDARD": "SHAPE_STANDARD", "HIGHMEM": "SHAPE_HIGHMEM"}


ALLOCATION_CHANNEL_CLI = "colab_cli"
ALLOCATION_CHANNEL_REST = "colab_rest"
ALLOCATION_CHANNEL_REST_LEGACY = "colab_rest_legacy"
ALLOCATION_CHANNEL_UNKNOWN = "unknown"
_VALID_EXPLICIT_ALLOCATION_CHANNELS = frozenset({ALLOCATION_CHANNEL_CLI, ALLOCATION_CHANNEL_REST})
_RFC3339_RE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2})(?:\.(\d+))?(Z|[+-]\d{2}:\d{2})$"
)


def proxy_host_hash(url: str | None) -> str | None:
    """Return an irreversible 16-hex-char SHA-256 digest of a Colab proxy hostname."""
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        host = (urlparse(url.strip()).hostname or "").strip().lower()
    except ValueError:
        return None
    if not host:
        return None
    return hashlib.sha256(host.encode("utf-8")).hexdigest()[:16]


_proxy_host_hash = proxy_host_hash


def _parse_rfc3339_epoch(value: object) -> float | None:
    """Parse an RFC3339 timestamp (including nanosecond precision) into a UTC epoch float."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if value > 0 else None
    if not isinstance(value, str):
        return None
    raw = value.strip()
    if not raw:
        return None
    match = _RFC3339_RE.fullmatch(raw)
    if match:
        base, frac, tz = match.groups()
        base = base.replace(" ", "T")
        if frac:
            frac_us = (frac[:6]).ljust(6, "0")
            normalized = f"{base}.{frac_us}{'+00:00' if tz == 'Z' else tz}"
        else:
            normalized = f"{base}{'+00:00' if tz == 'Z' else tz}"
    else:
        normalized = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _rest_connection_patch(
    info: Mapping[str, object] | None,
    *,
    now: float | None = None,
) -> dict[str, object]:
    """Extract persisted proxy URL, encrypted token, expiry epoch, and proxy_host_hash from REST connectionInfo."""
    if not isinstance(info, Mapping):
        return {}
    patch: dict[str, object] = {}
    raw_url = info.get("url")
    if isinstance(raw_url, str) and raw_url.strip():
        clean_url = raw_url.strip().rstrip("/")
        patch["proxy_url"] = clean_url
        ph = proxy_host_hash(clean_url)
        if ph:
            patch["proxy_host_hash"] = ph
    raw_tok = info.get("token")
    if isinstance(raw_tok, str) and raw_tok:
        current = time.time() if now is None else float(now)
        parsed_exp = _parse_rfc3339_epoch(info.get("expireTime"))
        exp_ts = max(current + 60.0, parsed_exp - 60.0) if parsed_exp is not None else current + 3540.0
        patch["encrypted_proxy_token"] = encrypt_secret(raw_tok)
        patch["proxy_token_expires_at"] = exp_ts
    return patch


def is_cli_tunnel_credential(credential: Mapping[str, object] | None) -> bool:
    client_id = str((credential or {}).get("client_id") or "").strip()
    return client_id == _CLI_PUBLIC_CLIENT_ID or client_id.startswith("764086051850-")


def _has_cli_tunnel_lease_evidence(lease: Mapping[str, object]) -> bool:
    op_name = lease.get("operation_name")
    return bool(
        (isinstance(lease.get("tunnel_endpoint"), str) and lease["tunnel_endpoint"])
        or (isinstance(lease.get("tunnel_nbh"), str) and lease["tunnel_nbh"])
        or (isinstance(lease.get("tunnel_assign_params"), Mapping) and bool(lease["tunnel_assign_params"]))
        or lease.get("runtime_origin") == "external_adopted"
        or (isinstance(op_name, str) and op_name.startswith("operations/tunnel-"))
    )


def resolve_lease_allocation_channel(
    lease: Mapping[str, object] | None,
    *,
    colab_credential: Mapping[str, object] | None = None,
) -> Literal["colab_cli", "colab_rest", "colab_rest_legacy", "unknown"]:
    """Determine the authoritative allocation channel for a lease without misclassifying legacy REST leases.

    Rules (NATIVE_COMFYUI_COLAB_REST_CHANNEL.md §4.1.1):
    1. Explicit ``allocation_channel`` ('colab_cli' or 'colab_rest') has highest authority.
    2. Deterministic CLI tunnel fields/markers -> 'colab_cli'.
    3. Legacy REST evidence (non-tunnel ``operation_name``, ``allocation_confirmed=True`` without
       tunnel fields, or account's ``purpose='colab'`` credential is non-CLI/web_oauth) -> 'colab_rest_legacy'.
    4. No evidence above, yet ``create_attempts > 0`` or a non-empty ``handle`` exists -> 'unknown'
       (inspect reports ``allocation_unknown=True``, delete returns ``False`` to prevent silent billing).
    5. Confirmed untouched shell record (``create_attempts == 0`` and no ``handle``) -> 'colab_cli'.
    """
    if not isinstance(lease, Mapping):
        return ALLOCATION_CHANNEL_CLI
    explicit = lease.get("allocation_channel")
    if explicit in _VALID_EXPLICIT_ALLOCATION_CHANNELS:
        return explicit
    if _has_cli_tunnel_lease_evidence(lease):
        return ALLOCATION_CHANNEL_CLI
    op_name = lease.get("operation_name")
    has_non_tunnel_op = isinstance(op_name, str) and bool(op_name.strip()) and not op_name.startswith("operations/tunnel-")
    has_non_cli_cred = isinstance(colab_credential, Mapping) and not is_cli_tunnel_credential(colab_credential)
    if has_non_tunnel_op or lease.get("allocation_confirmed") is True or has_non_cli_cred:
        return ALLOCATION_CHANNEL_REST_LEGACY
    try:
        attempts = int(lease.get("create_attempts") or 0)
    except (TypeError, ValueError):
        attempts = 1
    has_handle = isinstance(lease.get("handle"), Mapping) and bool(lease["handle"])
    if attempts > 0 or has_handle:
        return ALLOCATION_CHANNEL_UNKNOWN
    return ALLOCATION_CHANNEL_CLI


class GoogleColabProvider:
    is_mock = False
    allocation_channel: Literal["colab_cli", "colab_rest"] | None = None
    _active_credential_purpose: str = "colab"

    def __init__(
        self,
        store,
        owner_id,
        *,
        account_id=None,
        allocation_channel: Literal["colab_cli", "colab_rest"] | None = None,
        client=None,
        google=None,
        base_url="https://colaboratory.googleapis.com",
        timeout=10.0,
        create_timeout=60.0,
    ):
        if allocation_channel is not None and allocation_channel not in _VALID_EXPLICIT_ALLOCATION_CHANNELS:
            raise ValueError(f"不支持的 allocation_channel: {allocation_channel!r}")
        self.store, self.owner_id, self.account_id = store, owner_id, account_id
        self.allocation_channel: Literal["colab_cli", "colab_rest"] | None = allocation_channel
        self._active_credential_purpose: str = (
            "colab_rest" if allocation_channel == ALLOCATION_CHANNEL_REST else "colab"
        )
        self.create_timeout = max(float(timeout), float(create_timeout))
        if client is not None:
            self.client = client
        else:
            from .mcp import _make_colab_http_client

            self.client = _make_colab_http_client(timeout)
        self._owns_client = client is None
        self.google = google or GoogleService(store, owner_id, account_id=account_id, client=self.client)
        self.base_url = base_url.rstrip("/")

    def _create_http_timeout(self) -> httpx.Timeout:
        return httpx.Timeout(connect=10.0, read=self.create_timeout, write=15.0, pool=10.0)

    @contextmanager
    def _channel_scope(self, channel: str):
        prev = getattr(self, "_active_credential_purpose", "colab")
        self._active_credential_purpose = "colab_rest" if channel == ALLOCATION_CHANNEL_REST else "colab"
        try:
            yield
        finally:
            self._active_credential_purpose = prev

    @contextmanager
    def _request_phase(self, phase: str, *, mutating: bool = False):
        prev = getattr(self, "_active_request_meta", (None, False))
        self._active_request_meta = (phase, bool(mutating))
        try:
            yield
        finally:
            self._active_request_meta = prev

    def _access_token(self, phase: str | None, *, failed_token=None) -> str:
        t0 = time.monotonic()
        purpose = getattr(self, "_active_credential_purpose", "colab")
        try:
            if failed_token is None:
                return self.google.access_token(purpose)
            return self.google.access_token(purpose, refresh_mode="recover_401", failed_token=failed_token)
        except GoogleAuthStateError as exc:
            if exc.auth_state == "client_misconfigured":
                code = "colab_client_misconfigured"
            elif exc.auth_subreason == "token_expired_or_revoked":
                code = "colab_auth_revoked"
            else:
                code = "colab_reauth_required"
            raise ColabError(str(exc), error_code=code, category="auth", phase="auth",
                             http_status=401, remote_state_unknown=False) from exc
        except GoogleTransientRefreshError as exc:
            raise ColabError(str(exc), error_code="colab_network_error", category="network", phase="auth",
                             http_status=exc.http_status, remote_state_unknown=False, retryable_before_post=True) from exc
        except GoogleError as exc:
            if phase not in {"assign_get", "assign_post", "v1beta_create"}:
                raise
            elapsed = time.monotonic() - t0
            if isinstance(exc.__cause__, httpx.HTTPError):
                raise ColabError(
                    f"刷新 Google 授权凭据时网络异常（耗时 {elapsed:.1f}s）；请检查网络或稍后重试",
                    error_code="colab_network_error",
                    category="network",
                    phase="auth",
                    timeout_kind="transport",
                    elapsed_seconds=elapsed,
                    remote_state_unknown=False,
                    retryable_before_post=True,
                ) from exc
            raise ColabError(
                str(exc) or "Google 账号授权无效，请重新连接账号",
                error_code="colab_auth_failed",
                category="auth",
                phase="auth",
                elapsed_seconds=elapsed,
                remote_state_unknown=False,
                retryable_before_post=False,
            ) from exc

    def _execute_with_auth_retry(self, method, url, channel, *, on_before_send=None, **kwargs):
        phase, mutating = getattr(self, "_active_request_meta", (None, False))
        token = self._access_token(phase)
        headers = kwargs.pop("headers")
        t0 = time.monotonic()
        is_rest_channel = getattr(self, "_active_credential_purpose", "colab") == "colab_rest"

        def send(bearer):
            if on_before_send is not None:
                on_before_send()
            try:
                return self.client.request(method, url, headers={**headers, "Authorization": "Bearer " + bearer}, **kwargs)
            except httpx.HTTPError as exc:
                raise _classify_httpx_error(
                    exc, phase=phase, mutating=mutating, elapsed=time.monotonic() - t0, channel=channel,
                ) from exc

        response = send(token)
        if response.status_code == 401:
            response = send(self._access_token(phase, failed_token=token))
        if response.status_code >= 400 and response.status_code != 404:
            raise _classify_http_status(
                response.status_code, phase=phase, mutating=mutating,
                elapsed=time.monotonic() - t0, channel=channel,
                response=response, is_rest_channel=is_rest_channel,
            )
        return response

    def _request(self, method, path, *, params=None, json=None, timeout=None, on_before_send=None):
        kwargs = {"params": params, "json": json, "headers": {"Accept": "application/json"}}
        if timeout is not None:
            kwargs["timeout"] = timeout
        return self._execute_with_auth_retry(
            method, self.base_url + path, "API ", on_before_send=on_before_send, **kwargs
        )

    @staticmethod
    def _json(response):
        try:
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError()
            return payload
        except ValueError as exc:
            raise ColabError("Colab API 返回无效 JSON", error_code="colab_invalid_response", category="upstream") from exc

    def _colab_credential(self) -> dict | None:
        try:
            cred_fn = getattr(self.google, "_credential", None)
            if callable(cred_fn):
                return cred_fn("colab", account_id=self.account_id)
        except Exception:
            return None
        return None

    def _is_cli_tunnel_overridden(self) -> bool:
        if "_is_cli_tunnel" in self.__dict__:
            return True
        return getattr(type(self), "_is_cli_tunnel", None) is not _BASE_IS_CLI_TUNNEL

    def _resolve_channel(
        self,
        lease: dict | None = None,
        *,
        for_create: bool = False,
        handle: dict | None = None,
    ) -> str:
        explicit_self = getattr(self, "allocation_channel", None)
        if (
            self._is_cli_tunnel_overridden()
            and explicit_self is None
            and (not isinstance(lease, Mapping) or not lease.get("allocation_channel"))
        ):
            try:
                is_cli = self._is_cli_tunnel() if lease is None else self._is_cli_tunnel(lease)
            except TypeError:
                is_cli = self._is_cli_tunnel()
            return ALLOCATION_CHANNEL_CLI if is_cli else ALLOCATION_CHANNEL_REST_LEGACY

        if lease is None:
            if explicit_self is not None:
                return explicit_self
            return (
                ALLOCATION_CHANNEL_CLI
                if is_cli_tunnel_credential(self._colab_credential())
                else ALLOCATION_CHANNEL_REST_LEGACY
            )

        if (
            for_create
            and isinstance(lease, Mapping)
            and not lease.get("allocation_channel")
            and not _has_cli_tunnel_lease_evidence(lease)
            and not lease.get("operation_name")
            and lease.get("allocation_confirmed") is not True
            and not lease.get("prior_create_remote_unknown")
            and int(lease.get("create_attempts") or 0) <= 1
            and not (isinstance(lease.get("handle"), Mapping) and bool(lease["handle"]))
        ):
            if explicit_self is not None:
                return explicit_self
            return (
                ALLOCATION_CHANNEL_CLI
                if is_cli_tunnel_credential(self._colab_credential())
                else ALLOCATION_CHANNEL_REST_LEGACY
            )

        effective_lease: Mapping[str, object] = lease
        if (
            isinstance(handle, Mapping)
            and isinstance(handle.get("operation_name"), str)
            and handle["operation_name"]
            and not lease.get("operation_name")
        ):
            effective_lease = {**lease, "operation_name": handle["operation_name"]}

        if (
            explicit_self is None
            and not callable(getattr(self.google, "_credential", None))
            and not effective_lease.get("allocation_channel")
            and not _has_cli_tunnel_lease_evidence(effective_lease)
        ):
            return ALLOCATION_CHANNEL_REST_LEGACY

        lease_channel = resolve_lease_allocation_channel(effective_lease, colab_credential=self._colab_credential())
        if explicit_self is not None:
            if lease_channel == ALLOCATION_CHANNEL_CLI and explicit_self != ALLOCATION_CHANNEL_CLI:
                raise ColabError(
                    "租约通道与 Provider 通道不一致",
                    error_code="colab_channel_mismatch",
                    category="protocol",
                    remote_state_unknown=False,
                )
            if lease_channel == ALLOCATION_CHANNEL_REST and explicit_self != ALLOCATION_CHANNEL_REST:
                raise ColabError(
                    "租约通道与 Provider 通道不一致",
                    error_code="colab_channel_mismatch",
                    category="protocol",
                    remote_state_unknown=False,
                )
            if (
                lease_channel == ALLOCATION_CHANNEL_REST_LEGACY
                and explicit_self == ALLOCATION_CHANNEL_CLI
            ):
                raise ColabError(
                    "租约通道与 Provider 通道不一致",
                    error_code="colab_channel_mismatch",
                    category="protocol",
                    remote_state_unknown=False,
                )
        return lease_channel

    def _is_cli_tunnel(self, lease: dict | None = None) -> bool:
        return self._resolve_channel(lease) == ALLOCATION_CHANNEL_CLI


    def _tunnel_request(self, method: str, path: str, *, params: dict | None = None, headers: dict | None = None, timeout=None):
        req_params = {"authuser": "0", **(params or {})}
        req_headers = {"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli", **(headers or {})}
        kwargs = {"params": req_params, "headers": req_headers}
        if timeout is not None:
            kwargs["timeout"] = timeout
        return self._execute_with_auth_retry(method, _TUNNEL_BASE_URL + path, "隧道", **kwargs)

    @staticmethod
    def _tunnel_json(response) -> dict:
        text = response.text or ""
        if text.startswith(_XSSI_PREFIX):
            text = text[len(_XSSI_PREFIX) :]
        if not text.strip():
            return {}
        try:
            payload = json.loads(text)
            if not isinstance(payload, dict):
                raise ValueError()
            return payload
        except ValueError as exc:
            raise ColabError("Colab 隧道返回无效 JSON", error_code="colab_invalid_response", category="upstream") from exc

    def _tunnel_assignments(self) -> list[dict]:
        response = self._tunnel_request("GET", "/tun/m/assignments")
        if response.status_code != 200:
            raise ColabError("Colab 隧道分配列表不可用")
        payload = self._tunnel_json(response)
        rows = payload.get("assignments")
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) or not isinstance(row.get("endpoint"), str) or not row["endpoint"]
            for row in rows
        ):
            raise ColabError("Colab 隧道分配列表无效")
        return rows

    def list_specs(self):
        channel = self._resolve_channel()
        with self._channel_scope(channel):
            if channel == ALLOCATION_CHANNEL_CLI:
                info = self._tunnel_json(self._tunnel_request("GET", "/tun/m/ccu-info"))
                specs = [
                    {
                        "key": {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"},
                        "eligible": True,
                    }
                ]
                for gpu in info.get("eligibleGpus") or []:
                    if isinstance(gpu, str) and gpu:
                        specs.append(
                            {
                                "key": {"variant": "VARIANT_GPU", "accelerator": gpu.upper(), "shape": "SHAPE_STANDARD"},
                                "eligible": True,
                            }
                        )
                        if gpu.upper() not in _HIGH_MEM_ONLY_ACCELERATORS:
                            specs.append(
                                {
                                    "key": {"variant": "VARIANT_GPU", "accelerator": gpu.upper(), "shape": "SHAPE_HIGHMEM"},
                                    "eligible": True,
                                }
                            )
                for tpu in info.get("eligibleTpus") or []:
                    if isinstance(tpu, str) and tpu:
                        specs.append(
                            {
                                "key": {"variant": "VARIANT_TPU", "accelerator": tpu.upper(), "shape": "SHAPE_STANDARD"},
                                "eligible": True,
                            }
                        )
                return specs
            return self._json(self._request("GET", "/v1beta/runtimespecs")).get("runtimeSpecs", [])

    def subscription(self):
        channel = self._resolve_channel()
        with self._channel_scope(channel), self._request_phase("subscription"):
            if channel == ALLOCATION_CHANNEL_CLI:
                response = self._tunnel_request("GET", "/tun/m/ccu-info")
                if response.status_code != 200:
                    raise ColabError("Colab 隧道余额查询不可用")
                info = self._tunnel_json(response)
                return {
                    "name": "subscription",
                    "tier": "SUBSCRIPTION_TIER_PRO" if float(info.get("currentBalance") or 0) > 0 else "SUBSCRIPTION_TIER_NONE",
                    "paidComputeUnitsBalance": info.get("currentBalance"),
                    "consumptionRateHourly": info.get("consumptionRateHourly", 0),
                    "assignmentsCount": info.get("assignmentsCount", 0),
                    "eligibleGpus": info.get("eligibleGpus", []),
                }
            return self._json(self._request("GET", "/v1beta/subscription"))

    def list_runtimes(self):
        channel = self._resolve_channel()
        with self._channel_scope(channel):
            if channel == ALLOCATION_CHANNEL_CLI:
                out = []
                for a in self._tunnel_assignments():
                    endpoint = a.get("endpoint")
                    if not endpoint:
                        continue
                    variant_num = a.get("variant")
                    variant = "VARIANT_GPU" if variant_num in (1, "GPU", "VARIANT_GPU") else ("VARIANT_TPU" if variant_num in (2, "TPU", "VARIANT_TPU") else "VARIANT_CPU")
                    accelerator = str(a.get("accelerator") or "NONE").upper()
                    shape_num = a.get("machineShape")
                    shape = "SHAPE_HIGHMEM" if shape_num in (1, "HIGH_RAM", "SHAPE_HIGHMEM") else "SHAPE_STANDARD"
                    if accelerator in _HIGH_MEM_ONLY_ACCELERATORS:
                        shape = "SHAPE_STANDARD"
                    out.append(
                        {
                            "name": f"runtimes/{endpoint}",
                            "runtimeSpec": {
                                "variant": variant,
                                "accelerator": accelerator,
                                "shape": shape,
                            },
                            "version": "colab-cli-tunnel",
                        }
                    )
                return out
            # Never return Google's raw connectionInfo to routes.
            rows = self._json(self._request("GET", "/v1beta/runtimes")).get("runtimes", [])
            return [
                {"name": r.get("name"), "runtimeSpec": r.get("runtimeSpec"), "version": r.get("version")}
                for r in rows
            ]

    def list_runtime_inventory(self) -> list[dict]:
        """Return safe per-runtime metadata (never proxy/connection secrets) for orphan reconciliation."""
        channel = self._resolve_channel()
        with self._channel_scope(channel):
            if channel == ALLOCATION_CHANNEL_CLI:
                out: list[dict] = []
                for a in self._tunnel_assignments():
                    endpoint = a.get("endpoint")
                    if not isinstance(endpoint, str) or not endpoint:
                        continue
                    spec = self._assignment_spec(a)
                    if spec is None:
                        variant_num = a.get("variant")
                        variant = (
                            "VARIANT_GPU"
                            if variant_num in (1, "GPU", "VARIANT_GPU")
                            else ("VARIANT_TPU" if variant_num in (2, "TPU", "VARIANT_TPU") else "VARIANT_CPU")
                        )
                        accelerator = str(a.get("accelerator") or "NONE").upper()
                        shape_num = a.get("machineShape")
                        shape = "SHAPE_HIGHMEM" if shape_num in (1, "HIGH_RAM", "HIGHMEM", "SHAPE_HIGHMEM") else "SHAPE_STANDARD"
                        if accelerator in _HIGH_MEM_ONLY_ACCELERATORS:
                            shape = "SHAPE_STANDARD"
                        if any(k in a for k in ("variant", "accelerator", "machineShape")):
                            spec = {"variant": variant, "accelerator": accelerator, "shape": shape}
                    nbh = a.get("nbh")
                    rpi = a.get("runtimeProxyInfo") if isinstance(a.get("runtimeProxyInfo"), Mapping) else {}
                    ph = proxy_host_hash(rpi.get("url"))
                    out.append(
                        {
                            "endpoint": endpoint,
                            "runtime_name": f"runtimes/{endpoint}",
                            "nbh": nbh if isinstance(nbh, str) and nbh else None,
                            "runtime_spec": spec,
                            "proxy_host_hash": ph,
                            "source": "colab_tunnel",
                        }
                    )
                return out
            rows = self._json(self._request("GET", "/v1beta/runtimes")).get("runtimes", [])
            out = []
            for r in rows:
                if not isinstance(r, dict):
                    continue
                name = r.get("name")
                if not isinstance(name, str) or not name:
                    continue
                runtime_id = name.split("/", 1)[1] if name.startswith("runtimes/") else name
                spec = r.get("runtimeSpec") if isinstance(r.get("runtimeSpec"), dict) else None
                conn = r.get("connectionInfo") if isinstance(r.get("connectionInfo"), Mapping) else {}
                ph = proxy_host_hash(conn.get("url"))
                out.append(
                    {
                        "endpoint": runtime_id,
                        "runtime_name": name,
                        "nbh": None,
                        "runtime_spec": spec,
                        "proxy_host_hash": ph,
                        "source": "colab_rest",
                    }
                )
            return out

    def _lease(self, runtime_id, request_id=None, job_id=None):
        for lease in self.store.list("leases", self.owner_id):
            if (
                lease.get("runtime_id") != runtime_id
                or not lease.get("owner_job_id")
                or not lease.get("request_id")
            ):
                continue
            if request_id and request_id != lease.get("request_id"):
                continue
            if job_id and job_id != lease.get("owner_job_id"):
                continue
            if lease.get("provider", "colab") != "colab":
                continue
            return lease
        raise ColabError("拒绝操作未登记归属的 runtime；不会触碰用户手动运行时")

    def _owned(self, handle):
        if not isinstance(handle, dict) or handle.get("owner_id") != self.owner_id:
            raise ColabError("Colab 租约归属无效")
        runtime = handle.get("runtime_name", "")
        match = _RUNTIME.fullmatch(runtime)
        if not match or handle.get("runtime_id") != match.group(1):
            raise ColabError("Colab runtime 句柄无效")
        lease = self._lease(
            match.group(1), handle.get("request_id"), handle.get("owner_job_id") or handle.get("job_id")
        )
        if handle.get("inspection_lease_id") and (
            handle["inspection_lease_id"] != lease["id"] or lease.get("account_id") != self.account_id
        ):
            raise ColabError("Colab 检查租约绑定已改变")
        return lease

    @staticmethod
    def _spec(spec):
        if not isinstance(spec, dict):
            raise ColabError("runtimeSpec 必须来自当前账户真实可用规格的 key")
        if "key" in spec:
            if spec.get("eligible") is not True:
                raise ColabError("runtimeSpec 必须明确标记 eligible=true")
            key = spec["key"]
        else:
            key = spec
        if not isinstance(key, dict):
            raise ColabError("runtimeSpec 必须来自当前账户真实可用规格的 key")
        key = dict(key)
        key["variant"] = _VARIANT_ALIASES.get(key.get("variant"), key.get("variant"))
        key["shape"] = _SHAPE_ALIASES.get(key.get("shape"), key.get("shape"))
        if (
            set(key) != {"variant", "accelerator", "shape"}
            or key.get("variant") not in _VARIANTS
            or key.get("shape") not in _SHAPES
        ):
            raise ColabError("runtimeSpec 必须来自当前账户真实可用规格的 key")
        if not isinstance(key.get("accelerator"), str) or not key["accelerator"]:
            raise ColabError("runtimeSpec accelerator 无效")
        return dict(key)

    @staticmethod
    def _operation_failure(operation):
        """Summarise a failed allocation Operation by its code and ErrorInfo reason only.

        Google's message and metadata may contain credentials or notebook data.
        """
        error = operation.get("error")
        if not error:
            return {}
        reason = next((d.get("reason") for d in error.get("details") or []
                       if isinstance(d, Mapping) and d.get("@type") == "type.googleapis.com/google.rpc.ErrorInfo"), None)
        return {"allocation_failed": True,
                "allocation_error_code": error.get("code", "unknown"),
                "allocation_failure_reason": reason}

    def _record_rest_operation_failure(self, request_id, operation, failure):
        """Record an Operation error once, without exposing its raw message or quota metadata."""
        from . import colab_rest_quota as quota

        reason = failure["allocation_failure_reason"]
        scope = quota.operation_rate_limit_scope(operation, reason)
        if scope:
            cooldown = quota.mark_rest_create_rate_limited(self.store, self.owner_id, request_id, scope=scope) or {}
            return {
                **failure, "rate_limit_scope": cooldown.get("scope", scope),
                **{k: cooldown[k] for k in ("cooldown_until", "cooldown_seconds", "consecutive_429") if k in cooldown},
            }
        state = quota.STATE_NO_RUNTIMES if reason == "NO_RUNTIMES" else quota.STATE_FAILED_UNKNOWN
        quota.mark_rest_create_outcome(self.store, self.owner_id, request_id, state=state)
        return failure

    @staticmethod
    def _raise_operation_error(
        operation,
        *,
        phase: str | None = None,
        http_status: int | None = None,
        elapsed_seconds: float | None = None,
    ):
        failure = GoogleColabProvider._operation_failure(operation)
        if failure:
            raise ColabAllocationError.from_operation_failure(
                failure, phase=phase,
                http_status=http_status,
                elapsed_seconds=elapsed_seconds,
            )

    def _create_tunnel(self, lease: dict, key: dict, request_uuid: uuid.UUID, request_id: str, runtime_id: str) -> dict:
        nbh = _uuid_to_web_safe_base64(request_uuid)
        params: dict[str, str] = {"nbh": nbh}
        variant = key.get("variant")
        accelerator = str(key.get("accelerator") or "NONE").upper()
        shape = key.get("shape")
        if variant == "VARIANT_GPU":
            params["variant"] = "GPU"
            if accelerator and accelerator != "NONE":
                params["accelerator"] = accelerator
        elif variant == "VARIANT_TPU":
            params["variant"] = "TPU"
            if accelerator and accelerator != "NONE":
                params["accelerator"] = accelerator
        if shape == "SHAPE_HIGHMEM" and accelerator not in _HIGH_MEM_ONLY_ACCELERATORS:
            params["shape"] = "hm"

        pre_patch: dict[str, object] = {
            "tunnel_nbh": nbh,
            "tunnel_assign_params": params,
            "tunnel_post_sent": False,
        }
        if lease.get("tunnel_post_sent") and not lease.get("allocation_reconciliation"):
            pre_patch["prior_create_remote_unknown"] = True
        self.store.update(
            "leases",
            lease["id"],
            pre_patch,
            self.owner_id,
        )
        assign_timeout = self._create_http_timeout()
        t_get = time.monotonic()
        with self._request_phase("assign_get", mutating=False):
            first_resp = self._tunnel_request("GET", "/tun/m/assign", params=params, timeout=assign_timeout)
            try:
                first = self._tunnel_json(first_resp)
            except ColabError as exc:
                raise ColabError(
                    str(exc),
                    error_code="colab_invalid_response",
                    category="protocol",
                    phase="assign_get",
                    http_status=getattr(first_resp, "status_code", 200),
                    elapsed_seconds=time.monotonic() - t_get,
                    remote_state_unknown=False,
                    retryable_before_post=True,
                ) from exc
        if "endpoint" in first and isinstance(first.get("runtimeProxyInfo"), dict):
            assigned = first
            elapsed_post = time.monotonic() - t_get
        else:
            xsrf = first.get("token")
            if not isinstance(xsrf, str) or not xsrf:
                raise ColabError(
                    "Colab 隧道分配未返回 XSRF 令牌",
                    error_code="colab_invalid_response",
                    category="protocol",
                    phase="assign_get",
                    http_status=getattr(first_resp, "status_code", 200),
                    elapsed_seconds=time.monotonic() - t_get,
                    remote_state_unknown=False,
                    retryable_before_post=True,
                )
            self.store.update("leases", lease["id"], {"tunnel_post_sent": True}, self.owner_id)
            t_post = time.monotonic()
            with self._request_phase("assign_post", mutating=True):
                post_resp = self._tunnel_request(
                    "POST",
                    "/tun/m/assign",
                    params=params,
                    headers={"X-Goog-Colab-Token": xsrf},
                    timeout=assign_timeout,
                )
                elapsed_post = time.monotonic() - t_post
                try:
                    assigned = self._tunnel_json(post_resp)
                except ColabError as exc:
                    raise ColabError(
                        f"{exc}（耗时 {elapsed_post:.1f}s）；远端结果待确认，正在安全释放租约，完成后可重试",
                        error_code="colab_invalid_response",
                        category="protocol",
                        phase="assign_post",
                        http_status=getattr(post_resp, "status_code", 200),
                        elapsed_seconds=elapsed_post,
                        remote_state_unknown=True,
                        retryable_before_post=False,
                    ) from exc
        endpoint = assigned.get("endpoint")
        proxy = assigned.get("runtimeProxyInfo") or {}
        proxy_url = proxy.get("url")
        proxy_token = proxy.get("token")
        if not (isinstance(endpoint, str) and endpoint and isinstance(proxy_url, str) and proxy_url and isinstance(proxy_token, str) and proxy_token):
            denial = _classify_tunnel_outcome(assigned, elapsed=elapsed_post)
            if denial is not None:
                raise denial
            norm = _normalize_outcome(assigned.get("outcome"))
            raise ColabError(
                f"Colab 隧道分配响应缺少 endpoint 或代理连接信息（耗时 {elapsed_post:.1f}s）；"
                "远端结果待确认，正在安全释放租约，完成后可重试",
                error_code="colab_invalid_response",
                category="protocol",
                phase="assign_post",
                http_status=200,
                elapsed_seconds=elapsed_post,
                outcome=norm,
                remote_state_unknown=True,
                retryable_before_post=False,
            )
        canonical_key = dict(key)
        canonical_key["accelerator"] = accelerator
        if accelerator in _HIGH_MEM_ONLY_ACCELERATORS:
            canonical_key["shape"] = "SHAPE_STANDARD"
        ttl = int(proxy.get("tokenExpiresInSeconds") or 3600)
        op_name = f"operations/tunnel-{runtime_id}"
        clean_proxy_url = proxy_url.rstrip("/")
        tunnel_patch: dict[str, object] = {
            "operation_name": op_name,
            "operation_done": True,
            "last_create_error": None,
            "requested_spec": canonical_key,
            "tunnel_endpoint": endpoint,
            "tunnel_nbh": nbh,
            "proxy_url": clean_proxy_url,
            "encrypted_proxy_token": encrypt_secret(proxy_token),
            "proxy_token_expires_at": time.time() + max(60, ttl - 60),
        }
        ph = proxy_host_hash(clean_proxy_url)
        if ph:
            tunnel_patch["proxy_host_hash"] = ph
        if not lease.get("allocation_channel"):
            tunnel_patch["allocation_channel"] = ALLOCATION_CHANNEL_CLI
        self.store.update(
            "leases",
            lease["id"],
            tunnel_patch,
            self.owner_id,
        )
        return {
            "runtime_name": "runtimes/" + runtime_id,
            "operation_name": op_name,
            "ready": True,
            "runtime_id": runtime_id,
            "request_id": request_id,
            "owner_id": self.owner_id,
        }

    def create(self, spec, request_id, job_id, runtime_id):
        if not isinstance(runtime_id, str) or not _RUNTIME_ID.fullmatch(runtime_id):
            raise ColabError("runtimeId 必须是字母开头的 RFC1034 标识")
        try:
            request_uuid = uuid.UUID(request_id)
        except (TypeError, ValueError, AttributeError) as exc:
            raise ColabError("Colab requestId 必须是 UUID4") from exc
        if request_uuid.version != 4:
            raise ColabError("Colab requestId 必须是 UUID4")
        lease = self._lease(runtime_id, request_id, job_id)
        key = self._spec(spec)
        channel = self._resolve_channel(lease, for_create=True)
        if channel == ALLOCATION_CHANNEL_UNKNOWN:
            raise ColabError(
                "无法确定历史租约的分配通道，已拒绝操作",
                error_code="colab_channel_unknown",
                category="protocol",
                remote_state_unknown=True,
            )
        try:
            with self._channel_scope(channel):
                if channel == ALLOCATION_CHANNEL_CLI:
                    return self._create_tunnel(lease, key, request_uuid, request_id, runtime_id)
                ledger_active = False
                send_count = 0
                if channel == ALLOCATION_CHANNEL_REST:
                    from . import colab_rest_quota
                    from .account_health import credential_state
                    from .google import extract_gcp_project_key, web_oauth_guard
                    from .specs import spec_id as _spec_id

                    try:
                        # An existing revoke must finish first. The registered lease
                        # prevents a new revoke after this credential check.
                        with web_oauth_guard(self.store, self.owner_id):
                            rest_cred = self.google._credential("colab_rest", account_id=self.account_id)
                            if credential_state("colab_rest", rest_cred)[0] != "healthy":
                                raise ValueError("REST 授权不可用")
                        google_sub = (rest_cred or {}).get("google_sub")
                        if not isinstance(google_sub, str) or not google_sub.strip():
                            raise ValueError("缺少 REST Google 账号主体")
                        google_sub = google_sub.strip()
                        gcp_project_key = (
                            str((rest_cred or {}).get("gcp_project_number") or "").strip()
                            or extract_gcp_project_key((rest_cred or {}).get("client_id"))
                            or "default"
                        )
                        reservation = colab_rest_quota.reserve_rest_create_slot(
                            self.store,
                            self.owner_id,
                            request_id=request_id,
                            lease_id=str(lease.get("id") or ""),
                            job_id=lease["owner_job_id"],
                            require_job=True,
                            account_id=str(self.account_id or lease.get("account_id") or ""),
                            google_sub=google_sub,
                            gcp_project_key=gcp_project_key,
                            spec_id=_spec_id(key),
                        )
                    except Exception as exc:
                        raise ColabError(
                            "无法确认官方 REST API 账号身份或预占创建配额，已停止发包",
                            error_code="colab_rest_reservation_failed", category="quota",
                            phase="rest_quota_guard", remote_state_unknown=False,
                        ) from exc
                    if not reservation.get("reserved"):
                        q = reservation.get("quota") or {}
                        err_code = q.get("error_code") or colab_rest_quota.ERR_THROTTLED
                        block_reason = q.get("block_reason")
                        if err_code == colab_rest_quota.ERR_ATTEMPT_BUDGET_EXHAUSTED:
                            msg = "官方 REST API 任务或账号已达到创建次数上限"
                        elif err_code == colab_rest_quota.ERR_RATE_LIMITED:
                            msg = "官方 REST API 处于上游 429 限流冷却中，暂不可发送新创建请求"
                        elif err_code == colab_rest_quota.ERR_QUOTA_EXHAUSTED:
                            msg = "官方 REST API 已达到本地 4h/24h 硬配额上限，暂不可发送新创建请求"
                        else:
                            msg = "官方 REST API 处于发包间隔或每分钟速率节流保护中，稍后自动继续"
                        raise ColabError(
                            msg,
                            error_code=err_code,
                            category="quota",
                            phase="rest_quota_guard",
                            remote_state_unknown=False,
                            retryable_before_post=False,
                            extra_diagnostics={
                                "retry_after_epoch": q.get("next_ready_at"),
                                "block_reason": block_reason,
                                "is_long_block": bool(q.get("is_long_block")),
                                "rate_limit_scope": q.get("active_cooldown_scope"),
                                "cooldown_until": q.get("active_cooldown_until"),
                            },
                        )
                    ledger_active = True

                def _on_before_send():
                    nonlocal send_count
                    if send_count:
                        send_count += 1
                        return
                    if not colab_rest_quota.mark_rest_create_sent(self.store, self.owner_id, request_id):
                        if not reservation["replayed"] or reservation["state"] == colab_rest_quota.STATE_RESERVED:
                            raise ColabError(
                                "未能确认官方 REST API 创建配额预占，已停止发包",
                                error_code="colab_rest_reservation_failed", category="quota",
                                phase="rest_quota_guard", remote_state_unknown=False,
                            )
                    send_count = 1

                t_post = time.monotonic()
                try:
                    with self._request_phase("v1beta_create", mutating=True):
                        response = self._request(
                            "POST",
                            "/v1beta/runtimes",
                            params={"requestId": request_id, "runtimeId": runtime_id},
                            json={"runtimeSpec": key},
                            timeout=self._create_http_timeout(),
                            on_before_send=_on_before_send if ledger_active else None,
                        )
                        elapsed_post = time.monotonic() - t_post
                        try:
                            operation = self._json(response)
                        except ColabError as exc:
                            raise ColabError(
                                f"{exc}（耗时 {elapsed_post:.1f}s）；远端结果待确认，正在安全释放租约，完成后可重试",
                                error_code="colab_invalid_response",
                                category="protocol",
                                phase="v1beta_create",
                                http_status=getattr(response, "status_code", 200),
                                elapsed_seconds=elapsed_post,
                                remote_state_unknown=True,
                            ) from exc
                except ColabError as exc:
                    if ledger_active:
                        from . import colab_rest_quota

                        # Pool acquisition failed before a connection existed. A 401
                        # refresh or replay may already have sent this request ID.
                        if (
                            exc.timeout_kind == "pool" and send_count == 1 and not reservation["replayed"]
                            and colab_rest_quota.mark_rest_create_failed_before_send(
                                self.store, self.owner_id, request_id, pool_timeout=True,
                            )
                        ):
                            raise ColabError(
                                "Colab 连接池等待超时，未发送创建请求",
                                error_code=exc.error_code, category=exc.category, phase=exc.phase,
                                timeout_kind=exc.timeout_kind, elapsed_seconds=exc.elapsed_seconds,
                                remote_state_unknown=False, retryable_before_post=True,
                            ) from exc
                        if exc.timeout_kind == "pool" and send_count == 2 and not reservation["replayed"]:
                            # Only the rejected 401 reached Google. It still counts.
                            colab_rest_quota.mark_rest_create_outcome(
                                self.store, self.owner_id, request_id,
                                state=colab_rest_quota.STATE_FAILED_UNKNOWN, only_if_inflight=True,
                            )
                            raise ColabError(
                                "Colab 刷新令牌后等待连接超时，未发送第二次请求",
                                error_code=exc.error_code, category=exc.category, phase=exc.phase,
                                timeout_kind=exc.timeout_kind, elapsed_seconds=exc.elapsed_seconds,
                                remote_state_unknown=False,
                            ) from exc
                        if not send_count:
                            colab_rest_quota.mark_rest_create_failed_before_send(
                                self.store, self.owner_id, request_id
                            )
                        elif exc.http_status == 429:
                            scope = (exc.extra_diagnostics or {}).get("rate_limit_scope") or "user"
                            cd = colab_rest_quota.mark_rest_create_rate_limited(
                                self.store, self.owner_id, request_id, scope=scope
                            )
                            if isinstance(cd, dict):
                                exc.extra_diagnostics.update(
                                    rate_limit_scope=cd["scope"],
                                    cooldown_until=cd["cooldown_until"],
                                    cooldown_seconds=cd["cooldown_seconds"],
                                    consecutive_429=cd.get("consecutive_429"),
                                )
                        elif not exc.remote_state_unknown:
                            colab_rest_quota.mark_rest_create_outcome(
                                self.store,
                                self.owner_id,
                                request_id,
                                state=colab_rest_quota.STATE_FAILED_UNKNOWN,
                                only_if_inflight=True,
                            )
                    raise
                except Exception:
                    if ledger_active and not send_count:
                        from . import colab_rest_quota

                        colab_rest_quota.mark_rest_create_failed_before_send(
                            self.store, self.owner_id, request_id
                        )
                    raise
                name = operation.get("name")
                if not isinstance(name, str) or not _OPERATION.fullmatch(name):
                    raise ColabError(
                        "创建响应缺少合法 Operation，保留既定 runtimeId 待协调",
                        error_code="colab_invalid_response",
                        category="protocol",
                        phase="v1beta_create",
                        http_status=getattr(response, "status_code", 200),
                        elapsed_seconds=elapsed_post,
                        remote_state_unknown=True,
                    )
                create_patch: dict[str, object] = {
                    "operation_name": name,
                    "operation_done": operation.get("done") is True,
                    "last_create_error": None,
                    "requested_spec": key,
                }
                if channel == ALLOCATION_CHANNEL_REST and not lease.get("allocation_channel"):
                    create_patch["allocation_channel"] = ALLOCATION_CHANNEL_REST
                op_response = operation.get("response") if isinstance(operation.get("response"), Mapping) else None
                if operation.get("done") is True and op_response and isinstance(op_response.get("connectionInfo"), Mapping):
                    create_patch["allocation_confirmed"] = True
                    create_patch.update(_rest_connection_patch(op_response.get("connectionInfo")))
                self.store.update(
                    "leases",
                    lease["id"],
                    create_patch,
                    self.owner_id,
                )
                if ledger_active and operation.get("done") is True:
                    from . import colab_rest_quota

                    failure = self._operation_failure(operation)
                    if failure:
                        failure = self._record_rest_operation_failure(request_id, operation, failure)
                        raise ColabAllocationError.from_operation_failure(
                            failure, phase="v1beta_create", http_status=response.status_code, elapsed_seconds=elapsed_post,
                        )
                    colab_rest_quota.mark_rest_create_outcome(
                        self.store, self.owner_id, request_id, state=colab_rest_quota.STATE_SUCCEEDED
                    )
                else:
                    self._raise_operation_error(
                        operation,
                        phase="v1beta_create",
                        http_status=getattr(response, "status_code", 200),
                        elapsed_seconds=elapsed_post,
                    )
                return {
                    "runtime_name": "runtimes/" + runtime_id,
                    "operation_name": name,
                    "ready": operation.get("done") is True,
                    "runtime_id": runtime_id,
                    "request_id": request_id,
                    "owner_id": self.owner_id,
                }
        except ColabError as exc:
            if (
                exc.remote_state_unknown
                and exc.phase == "assign_post"
                and exc.http_status == 503
                and lease.get("id")
                and self.store is not None
                and hasattr(self.store, "update")
            ):
                self.store.update(
                    "leases",
                    lease["id"],
                    {
                        "last_create_diagnostics": exc.to_diagnostics(),
                        "last_create_failed_at": time.time(),
                    },
                    self.owner_id,
                )
            logger.warning(
                "colab_create_failed job=%s lease=%s spec=%s:%s phase=%s code=%s category=%s http_status=%s timeout=%s outcome=%s elapsed_s=%s unknown=%s retryable=%s",
                job_id,
                lease.get("id"),
                str(key.get("accelerator") or "NONE").upper(),
                key.get("shape"),
                exc.phase,
                exc.error_code,
                exc.category,
                exc.http_status,
                exc.timeout_kind,
                exc.outcome,
                exc.elapsed_seconds,
                exc.remote_state_unknown,
                exc.retryable_before_post,
            )
            raise

    def _operation(self, handle, lease):
        name = handle.get("operation_name") or lease.get("operation_name")
        if not name:
            return None
        if not _OPERATION.fullmatch(name):
            raise ColabError("Operation 名称无效")
        response = self._request("GET", "/v1/" + name)
        if response.status_code == 404:
            # Missing operation is not proof of runtime deletion; inspect runtime below.
            return None
        return self._json(response)

    def _verify_adopted_identity(self, lease: dict, matched: dict | None = None) -> None:
        if lease.get("runtime_origin") != "external_adopted":
            return
        from .native_external_adoption import (
            _account_auth_subject,
            _compute_target_digest,
            _extract_created_id,
            endpoint_occupancy_key,
            usable_proxy_ttl,
        )
        from .native_ssh import proxy_host
        from .specs import spec_key

        if not self.account_id or self.account_id != lease.get("account_id") or self.owner_id != lease.get("owner_id"):
            raise ColabError("接管实例的算力账号绑定不一致，已停止操作", error_code="adopted_account_mismatch")
        endpoint = lease.get("tunnel_endpoint")
        handle = lease.get("handle")
        if (
            not isinstance(endpoint, str) or not endpoint
            or lease.get("adopted_endpoint_key") != endpoint_occupancy_key(endpoint)
            or not isinstance(handle, dict) or handle.get("tunnel_endpoint") != endpoint
            or any(
                not lease.get(key) or handle.get(key) != lease.get(key)
                for key in ("runtime_id", "request_id", "account_id", "owner_id", "owner_job_id")
            )
            or lease.get("state") == "deleted"
        ):
            raise ColabError("接管实例的租约绑定不完整或已改变", error_code="adopted_identity_mismatch")
        if lease.get("tunnel_auth_subject") != _account_auth_subject(self.store, self.owner_id, self.account_id):
            raise ColabError("接管实例的 Google 授权主体已变更，已停止操作", error_code="adopted_auth_subject_mismatch")
        if matched is None:
            return
        try:
            actual = spec_key(self._assignment_spec(matched))
            recorded = spec_key(lease.get("selected_spec"))
        except (ValueError, TypeError) as exc:
            raise ColabError("无法确认接管实例的硬件规格", error_code="adopted_identity_mismatch") from exc
        nbh = matched.get("nbh") or None
        # Older leases only pinned endpoint, nbh and spec. Never infer a missing creation
        # marker from a later assignment or silently replace an existing fingerprint.
        if (
            matched.get("endpoint") != endpoint or actual != recorded
            or nbh != (lease.get("tunnel_nbh") or None)
            or ("adopted_target_digest" in lease and lease["adopted_target_digest"] !=
                _compute_target_digest(endpoint, actual, nbh, _extract_created_id(matched)))
        ):
            raise ColabError("接管实例的远端身份与记录不一致", error_code="adopted_identity_mismatch")
        proxy = matched.get("runtimeProxyInfo")
        if not isinstance(proxy, dict) or usable_proxy_ttl(proxy) is None:
            raise ColabError("接管实例刷新代理凭据失败，禁止沿用旧 Token", error_code="adopted_proxy_refresh_failed")
        try:
            proxy_host(proxy["url"].rstrip("/"))
        except (ValueError, TypeError) as exc:
            raise ColabError("接管实例代理地址不受信任", error_code="untrusted_proxy_host") from exc

    def _matched_tunnel_assignment(self, lease: dict) -> dict | None:
        self._verify_adopted_identity(lease)
        endpoint = lease.get("tunnel_endpoint")
        assignments = self._tunnel_assignments()
        matched = next((a for a in assignments if a.get("endpoint") == endpoint), None) if endpoint else None
        if lease.get("runtime_origin") == "external_adopted":
            from .native_external_adoption import duplicate_assignment_ids

            # Recheck even on absence: the OAuth binding may have changed during the request.
            self._verify_adopted_identity(lease, matched)
            dup_eps, dup_nbhs = duplicate_assignment_ids(assignments)
            nbh = lease.get("tunnel_nbh")
            if endpoint in dup_eps or nbh in dup_nbhs or (
                matched is None and nbh and any(row.get("nbh") == nbh for row in assignments)
            ):
                raise ColabError("接管实例的远端标识不唯一或已迁移", error_code="adopted_identity_mismatch")
        return matched

    def _sync_tunnel_lease(self, lease: dict) -> dict | None:
        matched = self._matched_tunnel_assignment(lease)
        if matched is None:
            return None
        proxy = matched.get("runtimeProxyInfo") or {}
        patch: dict = {}
        if isinstance(proxy.get("url"), str) and proxy["url"]:
            clean_url = proxy["url"].rstrip("/")
            patch["proxy_url"] = clean_url
            ph = proxy_host_hash(clean_url)
            if ph:
                patch["proxy_host_hash"] = ph
        if isinstance(proxy.get("token"), str) and proxy["token"]:
            patch["encrypted_proxy_token"] = encrypt_secret(proxy["token"])
            ttl = int(proxy.get("tokenExpiresInSeconds") or 3600)
            patch["proxy_token_expires_at"] = time.time() + max(0 if lease.get("runtime_origin") == "external_adopted" else 60, ttl - 60)
        if patch:
            lease = self.store.update("leases", lease["id"], patch, self.owner_id)
        return matched

    def _reconcile_tunnel_intent(self, lease):
        """Resolve a lost assign response with read-only GETs, never another POST."""
        if lease.get("runtime_origin") == "external_adopted":
            self._verify_adopted_identity(lease)
            return lease
        if (
            not lease.get("tunnel_endpoint")
            and lease.get("tunnel_post_sent")
            and lease.get("allocation_reconciliation") == "exact_nbh_unassigned_and_absent"
        ):
            # Older schedulers could carry the absence proof across a later POST.
            lease = self._persist_lease_patch(lease, {"operation_done": False, "allocation_reconciliation": None})
        if lease.get("tunnel_endpoint") or lease.get("operation_done") or not lease.get("create_attempts"):
            return lease
        # Do not interpret an empty list while the original POST may still run.
        ready_at = tunnel_reconcile_ready_at(lease, require_nbh=False)
        if ready_at is None or time.time() < ready_at:
            return lease
        params = lease.get("tunnel_assign_params")
        if not params:
            key = (lease.get("selected_spec") or {}).get("key") or lease.get("requested_spec") or {}
            params = {"nbh": _uuid_to_web_safe_base64(uuid.UUID(lease["request_id"]))}
            variant = key.get("variant")
            if variant in {"VARIANT_GPU", "VARIANT_TPU"}:
                params.update(variant=variant.removeprefix("VARIANT_"), accelerator=key.get("accelerator", "NONE"))
            if key.get("shape") == "SHAPE_HIGHMEM" and key.get("accelerator") not in _HIGH_MEM_ONLY_ACCELERATORS:
                params["shape"] = "hm"
        status = self._tunnel_json(self._tunnel_request("GET", "/tun/m/assign", params=params))
        endpoint = status.get("endpoint")
        if isinstance(endpoint, str) and endpoint:
            return self.store.update("leases", lease["id"], {
                "tunnel_endpoint": endpoint, "tunnel_nbh": params["nbh"], "operation_done": True,
            }, self.owner_id)
        # A valid unassigned response for this exact notebook plus absence from
        # assignments is required. Empty/malformed replies are not confirmation.
        if not isinstance(status.get("token"), str) or not status["token"] or status.get("nbh") != params["nbh"]:
            return lease
        assignments = self._tunnel_assignments()
        matched = next((a for a in assignments if a.get("nbh") == params["nbh"]), None)
        if matched:
            if not matched.get("endpoint"):
                return lease
            return self.store.update("leases", lease["id"], {
                "tunnel_endpoint": matched["endpoint"], "tunnel_nbh": params["nbh"], "operation_done": True,
            }, self.owner_id)
        return self.store.update("leases", lease["id"], {
            "operation_done": True, "tunnel_nbh": params["nbh"], "tunnel_post_sent": False,
            "allocation_reconciliation": "exact_nbh_unassigned_and_absent",
        }, self.owner_id)

    @staticmethod
    def _assignment_spec(assignment):
        """Only report provider evidence; an assignment without hardware fields is unknown."""
        if not all(field in assignment for field in ("variant", "accelerator", "machineShape")):
            return None
        variant = assignment["variant"]
        variant = {0: "VARIANT_CPU", 1: "VARIANT_GPU", 2: "VARIANT_TPU"}.get(variant, variant)
        variant = _VARIANT_ALIASES.get(variant, variant)
        accelerator = str(assignment["accelerator"]).upper()
        if variant not in _VARIANTS or not accelerator or assignment["machineShape"] not in (0, 1, "STANDARD", "SHAPE_STANDARD", "HIGH_RAM", "HIGHMEM", "SHAPE_HIGHMEM"):
            return None
        shape = "SHAPE_HIGHMEM" if assignment["machineShape"] in (1, "HIGH_RAM", "HIGHMEM", "SHAPE_HIGHMEM") else "SHAPE_STANDARD"
        # CLI has no separate high-RAM choice for these accelerators.
        if accelerator in _HIGH_MEM_ONLY_ACCELERATORS:
            shape = "SHAPE_STANDARD"
        return {"variant": variant, "accelerator": accelerator, "shape": shape}

    def _persist_lease_patch(self, lease: dict, patch: dict) -> dict:
        store = getattr(self, "store", None)
        lease_id = lease.get("id")
        if store is not None and lease_id and hasattr(store, "update"):
            return store.update("leases", lease_id, patch, getattr(self, "owner_id", None))
        return {**lease, **patch}

    def inspect(self, handle):
        lease = self._owned(handle)
        channel = self._resolve_channel(lease, handle=handle)
        if channel == ALLOCATION_CHANNEL_UNKNOWN:
            return {"ready": False, "deleted": False, "allocation_unknown": True}
        reclaim_check = bool(handle.get("inspection_lease_id"))
        with self._channel_scope(channel):
            if channel == ALLOCATION_CHANNEL_CLI:
                if not reclaim_check:
                    lease = self._reconcile_tunnel_intent(lease)
                endpoint = lease.get("tunnel_endpoint")
                if not endpoint:
                    unknown = reclaim_check or (
                        int(lease.get("create_attempts", 0)) > 0 and not lease.get("operation_done")
                    )
                    return {"ready": False, "deleted": not unknown, "allocation_unknown": unknown}
                matched = self._matched_tunnel_assignment(lease) if reclaim_check else self._sync_tunnel_lease(lease)
                if matched is None:
                    return {"ready": False, "deleted": True}
                return {
                    "ready": True,
                    "deleted": False,
                    "runtime_name": handle["runtime_name"],
                    "runtime_spec": self._assignment_spec(matched),
                    "version": "colab-cli-tunnel",
                }
            operation = (
                None
                if (reclaim_check and lease.get("allocation_confirmed") is True)
                else self._operation(handle, lease)
            )
            if operation is not None and operation.get("done") is not True:
                return {"ready": False, "deleted": False, "operation_pending": True}
            if (
                not reclaim_check
                and operation is not None
                and operation.get("done") is True
                and not lease.get("operation_done")
            ):
                lease = self._persist_lease_patch(lease, {"operation_done": True})
            # A failed Operation still needs the runtime GET: a runtime that exists must be cleaned up.
            failure = self._operation_failure(operation) if operation is not None else {}
            if not reclaim_check and channel == ALLOCATION_CHANNEL_REST and failure:
                req_id = lease.get("request_id") or handle.get("request_id")
                if req_id:
                    failure = self._record_rest_operation_failure(req_id, operation, failure)
            response = self._request("GET", "/v1beta/" + handle["runtime_name"])
            if response.status_code == 404:
                # No Operation + a previously attempted create whose response was lost is ambiguous.
                unknown = (
                    operation is None
                    and int(lease.get("create_attempts", 0)) > 0
                    and not lease.get("operation_done")
                    and lease.get("allocation_confirmed") is not True
                )
                return {"ready": False, "deleted": not unknown, "allocation_unknown": unknown, **failure}
            if failure:
                return {"ready": False, "deleted": False, **failure}
            runtime = self._json(response)
            conn_info = runtime.get("connectionInfo")
            ready = bool(conn_info)
            if ready and not reclaim_check:
                if channel == ALLOCATION_CHANNEL_REST:
                    req_id = lease.get("request_id") or handle.get("request_id")
                    if req_id:
                        from . import colab_rest_quota

                        colab_rest_quota.mark_rest_create_outcome(
                            self.store, self.owner_id, req_id, state=colab_rest_quota.STATE_SUCCEEDED
                        )
                ready_patch: dict[str, object] = {}
                if (
                    not lease.get("operation_done")
                    or lease.get("allocation_confirmed") is not True
                    or lease.get("last_create_error")
                ):
                    ready_patch.update(
                        {"operation_done": True, "allocation_confirmed": True, "last_create_error": None}
                    )
                conn_patch = _rest_connection_patch(conn_info if isinstance(conn_info, Mapping) else None)
                existing_exp = lease.get("proxy_token_expires_at")
                token_needs_refresh = (
                    not lease.get("encrypted_proxy_token")
                    or existing_exp is None
                    or float(existing_exp) <= time.time() + 300.0
                )
                for key, value in conn_patch.items():
                    if key in {"encrypted_proxy_token", "proxy_token_expires_at"}:
                        if token_needs_refresh:
                            ready_patch[key] = value
                    elif lease.get(key) != value:
                        ready_patch[key] = value
                if ready_patch:
                    lease = self._persist_lease_patch(lease, ready_patch)
            return {
                "ready": ready,
                "deleted": False,
                "runtime_name": handle["runtime_name"],
                "runtime_spec": runtime.get("runtimeSpec"),
                "version": runtime.get("version"),
            }

    def connection_info(self, handle):
        lease = self._owned(handle)
        channel = self._resolve_channel(lease)
        if channel == ALLOCATION_CHANNEL_UNKNOWN:
            raise ColabError(
                "无法确定历史租约的分配通道，已拒绝读取连接信息",
                error_code="colab_channel_unknown",
                category="protocol",
                remote_state_unknown=True,
            )
        with self._channel_scope(channel):
            if channel == ALLOCATION_CHANNEL_CLI:
                matched = self._sync_tunnel_lease(lease)
                if matched is None and lease.get("runtime_origin") == "external_adopted":
                    raise ColabError("接管实例已不存在", error_code="adopted_runtime_missing")
                fresh = self.store.get("leases", lease["id"], self.owner_id) or lease
                url = fresh.get("proxy_url")
                enc_tok = fresh.get("encrypted_proxy_token")
                if not url or not enc_tok:
                    raise ColabError("Colab connectionInfo 未就绪")
                return {
                    "url": url,
                    "token": decrypt_secret(enc_tok),
                    "expire_time": fresh.get("proxy_token_expires_at"),
                }
            response = self._request("GET", "/v1beta/" + handle["runtime_name"])
            info = self._json(response).get("connectionInfo", {})
            if not info.get("url") or not info.get("token"):
                raise ColabError("Colab connectionInfo 未就绪")
            conn_patch = _rest_connection_patch(info)
            if conn_patch:
                self._persist_lease_patch(lease, conn_patch)
            return {"url": info["url"], "token": info["token"], "expire_time": info.get("expireTime")}

    def _resolve_proxy_credentials(self, lease: dict, *, force_refresh: bool = False) -> tuple[str, str, dict]:
        channel = self._resolve_channel(lease)
        if channel == ALLOCATION_CHANNEL_UNKNOWN:
            raise ColabError(
                "无法确定历史租约的分配通道，已拒绝刷新代理凭据",
                error_code="colab_channel_unknown",
                category="protocol",
                remote_state_unknown=True,
            )
        is_adopted = lease.get("runtime_origin") == "external_adopted"
        url = lease.get("proxy_url")
        enc_tok = lease.get("encrypted_proxy_token")
        exp = float(lease.get("proxy_token_expires_at") or 0)
        if (
            not is_adopted and not force_refresh
            and isinstance(url, str)
            and url
            and isinstance(enc_tok, str)
            and enc_tok
            and (exp == 0 or exp > time.time() + 180)
        ):
            clean_url = url.rstrip("/")
            cache_patch: dict[str, object] = {}
            if not lease.get("proxy_host_hash"):
                ph = proxy_host_hash(clean_url)
                if ph:
                    cache_patch["proxy_host_hash"] = ph
            return clean_url, decrypt_secret(enc_tok), cache_patch
        with self._channel_scope(channel):
            if channel == ALLOCATION_CHANNEL_CLI:
                endpoint = lease.get("tunnel_endpoint")
                if not isinstance(endpoint, str) or not endpoint:
                    raise ColabError("Colab 隧道缺少 endpoint")
                matched = self._matched_tunnel_assignment(lease)
                if matched is None:
                    raise ColabError("Colab 隧道运行时不存在")
                proxy = matched.get("runtimeProxyInfo") or {}
                new_url = proxy.get("url")
                raw_tok = proxy.get("token")
                patch: dict = {}
                if isinstance(new_url, str) and new_url:
                    url = new_url.rstrip("/")
                    patch["proxy_url"] = url
                    ph = proxy_host_hash(url)
                    if ph:
                        patch["proxy_host_hash"] = ph
                if isinstance(raw_tok, str) and raw_tok:
                    ttl = int(proxy.get("tokenExpiresInSeconds") or 3600)
                    patch["encrypted_proxy_token"] = encrypt_secret(raw_tok)
                    patch["proxy_token_expires_at"] = time.time() + max(0 if is_adopted else 60, ttl - 60)
                    if not isinstance(url, str) or not url:
                        raise ColabError("Colab 隧道缺少代理地址")
                    return url.rstrip("/"), raw_tok, patch
                if is_adopted:
                    raise ColabError("接管实例刷新代理凭据失败，禁止沿用旧 Token", error_code="adopted_proxy_refresh_failed")
                if isinstance(url, str) and url and isinstance(enc_tok, str) and enc_tok:
                    return url.rstrip("/"), decrypt_secret(enc_tok), patch
                raise ColabError("Colab 隧道缺少代理凭据")
            handle = lease.get("handle")
            runtime_name = handle.get("runtime_name") if isinstance(handle, dict) else None
            if (not isinstance(runtime_name, str) or not runtime_name) and isinstance(lease.get("runtime_id"), str) and lease["runtime_id"]:
                runtime_name = f"runtimes/{lease['runtime_id']}"
            if not isinstance(runtime_name, str) or not runtime_name:
                raise ColabError("Colab 运行时缺少 runtime_name")
            info = self._json(self._request("GET", "/v1beta/" + runtime_name)).get("connectionInfo") or {}
            if not info.get("url") or not info.get("token"):
                raise ColabError("Colab connectionInfo 未就绪")
            clean_url = str(info["url"]).rstrip("/")
            raw_tok = str(info["token"])
            patch = _rest_connection_patch(info)
            return clean_url, raw_tok, patch

    def keep_alive(
        self,
        lease: dict,
        *,
        run_kernel_exec: bool = False,
        tfe_only: bool = False,
        ws_connect_fn=None,
    ) -> dict:
        """Send dual-layer Colab keep-alive without mutating DB state directly."""
        channel = self._resolve_channel(lease)
        if channel == ALLOCATION_CHANNEL_UNKNOWN:
            raise ColabError(
                "无法确定历史租约的分配通道，已拒绝保活",
                error_code="colab_channel_unknown",
                category="protocol",
                remote_state_unknown=True,
            )
        is_cli = channel == ALLOCATION_CHANNEL_CLI
        with self._channel_scope(channel):
            return self._keep_alive_scoped(
                lease,
                is_cli=is_cli,
                run_kernel_exec=run_kernel_exec,
                tfe_only=tfe_only,
                ws_connect_fn=ws_connect_fn,
            )

    def _keep_alive_scoped(
        self,
        lease: dict,
        *,
        is_cli: bool,
        run_kernel_exec: bool = False,
        tfe_only: bool = False,
        ws_connect_fn=None,
    ) -> dict:
        # Validate before even the lightweight TFE heartbeat. Reuse this same snapshot
        # for the Jupyter probe so a single heartbeat only requests one token.
        adopted_proxy = (
            self._resolve_proxy_credentials(lease)
            if lease.get("runtime_origin") == "external_adopted" else None
        )
        tfe_status = "skipped"
        if is_cli and isinstance(lease.get("tunnel_endpoint"), str) and lease["tunnel_endpoint"]:
            endpoint = lease["tunnel_endpoint"]
            try:
                token = self.google.access_token("colab")
                tfe_headers = {
                    "Authorization": "Bearer " + token,
                    "Accept": "application/json, text/plain, */*",
                    "X-Colab-Client-Agent": "colab-cli",
                    "X-Colab-Tunnel": "Google",
                }
                tfe_timeout = httpx.Timeout(connect=6.0, read=4.0, write=6.0, pool=6.0)
                with self.client.stream(
                    "GET",
                    f"{_TUNNEL_BASE_URL}/tun/m/{endpoint}/keep-alive/",
                    params={"authuser": "0"},
                    headers=tfe_headers,
                    timeout=tfe_timeout,
                ) as resp:
                    if 200 <= resp.status_code < 300:
                        cl = resp.headers.get("Content-Length")
                        if cl and cl.isdigit() and int(cl) <= 4096:
                            resp.read()
                        tfe_status = f"ok:{resp.status_code}"
                    else:
                        tfe_status = f"http:{resp.status_code}"
            except httpx.ReadTimeout:
                # TFE keep-alive streams may hold the response open after updating LastActiveTime.
                tfe_status = "read_timeout_ack"
            except Exception as exc:
                tfe_status = f"err:{type(exc).__name__}"

        if tfe_only:
            tfe_ok = (tfe_status.startswith("ok:") or tfe_status == "read_timeout_ack") if is_cli else False
            return {
                "ok": bool(tfe_ok),
                "tfe": tfe_status,
                "proxy": "skipped",
                "kernel_exec": "skipped",
                "lease_patch": {},
            }

        proxy_status = "skipped"
        kernel_exec_status = "skipped"
        lease_patch: dict = {}
        raw_kernel_id = lease.get("kernel_id")
        kernel_id = raw_kernel_id if isinstance(raw_kernel_id, str) and raw_kernel_id else None
        requires_dedicated = bool(
            lease.get("dedicated_kernel_required")
            or lease.get("runtime_origin") == "external_adopted"
        )
        proxy_url = proxy_token = None
        if requires_dedicated and not kernel_id:
            # Never hijack a browser kernel before bootstrap binds a dedicated kernel_id.
            tfe_ok = (tfe_status.startswith("ok:") or tfe_status == "read_timeout_ack") if is_cli else True
            return {
                "ok": bool(tfe_ok),
                "tfe": tfe_status,
                "proxy": "waiting_dedicated_kernel",
                "kernel_exec": "skipped",
                "lease_patch": lease_patch,
            }
        try:
            proxy_url, proxy_token, patch = adopted_proxy or self._resolve_proxy_credentials(lease)
            lease_patch.update(patch)
            for attempt in range(2):
                auth_params = {"colab-runtime-proxy-token": proxy_token, "authuser": "0"}
                p_headers = {
                    "Accept": "application/json",
                    "Content-Type": "application/json",
                    "X-Colab-Client-Agent": "colab-cli",
                    "X-Colab-Runtime-Proxy-Token": proxy_token,
                }
                target = f"{proxy_url}/api/kernels/{kernel_id}" if kernel_id else f"{proxy_url}/api/kernels"
                r = self.client.get(target, headers=p_headers, params=auth_params, timeout=8.0)
                if r.status_code in {401, 403} and attempt == 0:
                    proxy_url, proxy_token, patch = self._resolve_proxy_credentials(lease, force_refresh=True)
                    lease_patch.update(patch)
                    continue
                if kernel_id and r.status_code == 404:
                    if requires_dedicated:
                        proxy_status = "dedicated_kernel_missing"
                        kernel_id = None
                        break
                    kernel_id = None
                    r = self.client.get(f"{proxy_url}/api/kernels", headers=p_headers, params=auth_params, timeout=8.0)
                if r.status_code == 200:
                    if not kernel_id:
                        if requires_dedicated:
                            proxy_status = "waiting_dedicated_kernel"
                            break
                        if not is_cli and not run_kernel_exec and lease.get("state") == "active":
                            # Lightweight L0 active REST probe: HTTP 200 on /api/kernels confirms
                            # proxy liveness and token validity without spawning an extra kernel.
                            proxy_status = "ok"
                            break
                        existing = r.json()
                        if isinstance(existing, list) and existing and isinstance(existing[0].get("id"), str) and existing[0]["id"]:
                            kernel_id = existing[0]["id"]
                        else:
                            rc = self.client.post(
                                f"{proxy_url}/api/kernels",
                                json={"name": "python3"},
                                headers=p_headers,
                                params=auth_params,
                                timeout=10.0,
                            )
                            if rc.status_code < 400:
                                created = rc.json().get("id")
                                if isinstance(created, str) and created:
                                    kernel_id = created
                        if kernel_id:
                            lease_patch["kernel_id"] = kernel_id
                    proxy_status = "ok" if kernel_id else "no_kernel"
                else:
                    proxy_status = f"http:{r.status_code}"
                break
        except Exception as exc:
            proxy_status = f"err:{type(exc).__name__}"

        if run_kernel_exec and proxy_status == "ok" and kernel_id and proxy_url and proxy_token:
            try:
                from .mcp import MCPGPUExecutor, _connect_ipv4_socket

                custom_ws = ws_connect_fn is not None
                if ws_connect_fn is None:
                    from websockets.sync.client import connect as ws_connect_fn
                ws_base = re.sub(r"^http", "ws", proxy_url, count=1)
                session_id = uuid.uuid4().hex
                msg_id = uuid.uuid4().hex
                query = urlencode({
                    "colab-runtime-proxy-token": proxy_token,
                    "authuser": "0",
                    "session_id": session_id,
                })
                ws_url = f"{ws_base}/api/kernels/{kernel_id}/channels?{query}"
                req_msg = {
                    "header": {
                        "msg_id": msg_id,
                        "username": "studio",
                        "session": session_id,
                        "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "msg_type": "execute_request",
                        "version": "5.3",
                    },
                    "parent_header": {},
                    "metadata": {},
                    "content": {
                        "code": "1 + 1",
                        "silent": False,
                        "store_history": False,
                        "user_expressions": {},
                        "allow_stdin": False,
                        "stop_on_error": True,
                    },
                    "channel": "shell",
                }
                reply_seen = False
                idle_seen = False
                has_error = False
                deadline = time.monotonic() + 8.0
                ws_kwargs = {
                    "additional_headers": {
                        "X-Colab-Client-Agent": "colab-cli",
                        "X-Colab-Runtime-Proxy-Token": proxy_token,
                    },
                    "open_timeout": 6.0,
                    "close_timeout": 3.0,
                    "max_size": 4 * 1024 * 1024,
                }
                if not custom_ws:
                    from ..net_proxy import ws_proxy_kwargs

                    ws_kwargs.update(ws_proxy_kwargs("google", target_url=ws_url))
                    sock = _connect_ipv4_socket(ws_url, 6.0)
                    if sock is not None:
                        ws_kwargs["sock"] = sock
                with ws_connect_fn(ws_url, **ws_kwargs) as ws:
                    ws.send(MCPGPUExecutor._ws_pack_default(req_msg))
                    while time.monotonic() < deadline:
                        remaining = max(0.3, deadline - time.monotonic())
                        raw = ws.recv(timeout=remaining)
                        msg = MCPGPUExecutor._ws_unpack_default(raw)
                        if (msg.get("parent_header") or {}).get("msg_id") != msg_id:
                            continue
                        mtype = (msg.get("header") or {}).get("msg_type") or msg.get("msg_type")
                        content = msg.get("content") or {}
                        if mtype == "error":
                            has_error = True
                        elif mtype == "execute_reply":
                            reply_seen = True
                            if content.get("status") == "error":
                                has_error = True
                        elif mtype == "status" and content.get("execution_state") == "idle":
                            idle_seen = True
                        if reply_seen and idle_seen:
                            break
                kernel_exec_status = "ok" if (reply_seen and idle_seen and not has_error) else "incomplete"
            except Exception as exc:
                kernel_exec_status = f"err:{type(exc).__name__}"

        tfe_ok = (tfe_status.startswith("ok:") or tfe_status == "read_timeout_ack") if is_cli else True
        proxy_ok = proxy_status == "ok"
        exec_ok = (not run_kernel_exec) or kernel_exec_status == "ok"
        return {
            "ok": bool(tfe_ok and proxy_ok and exec_ok),
            "tfe": tfe_status,
            "proxy": proxy_status,
            "kernel_exec": kernel_exec_status,
            "lease_patch": lease_patch,
        }

    def delete(self, handle):
        lease = self._owned(handle)
        channel = self._resolve_channel(lease, handle=handle)
        if channel == ALLOCATION_CHANNEL_UNKNOWN:
            return False
        with self._channel_scope(channel):
            if channel == ALLOCATION_CHANNEL_CLI:
                lease = self._reconcile_tunnel_intent(lease)
                endpoint = lease.get("tunnel_endpoint")
                if not endpoint:
                    unknown = int(lease.get("create_attempts", 0)) > 0 and not lease.get("operation_done")
                    return not unknown
                matched = self._sync_tunnel_lease(lease)
                if matched is None:
                    return True
                unassign_get = self._tunnel_request("GET", f"/tun/m/unassign/{endpoint}")
                if unassign_get.status_code == 404:
                    if lease.get("runtime_origin") == "external_adopted":
                        return self._matched_tunnel_assignment(lease) is None
                    return True
                xsrf = self._tunnel_json(unassign_get).get("token")
                if not isinstance(xsrf, str) or not xsrf:
                    raise ColabError("Colab 隧道释放缺少 XSRF 令牌")
                if lease.get("runtime_origin") == "external_adopted" and self._matched_tunnel_assignment(lease) is None:
                    return True
                self._tunnel_request(
                    "POST",
                    f"/tun/m/unassign/{endpoint}",
                    headers={"X-Goog-Colab-Token": xsrf},
                )
                return self._sync_tunnel_lease(lease) is None
            operation = self._operation(handle, lease)
            if operation is not None and operation.get("done") is not True:
                # Deleting a missing runtime during a still-pending create is not release confirmation.
                return False
            if operation is not None and operation.get("done") is True and not lease.get("operation_done"):
                lease = self._persist_lease_patch(lease, {"operation_done": True})
            # A failed completed Operation may still have allocated transient state; GET/DELETE regardless.
            current = self._request("GET", "/v1beta/" + handle["runtime_name"])
            if current.status_code == 404:
                if (
                    operation is None
                    and int(lease.get("create_attempts", 0)) > 0
                    and not lease.get("operation_done")
                    and lease.get("allocation_confirmed") is not True
                ):
                    # Reconcile lost create response by looking for only our deterministic runtime metadata.
                    response = self._request("GET", "/v1/operations")
                    operations = self._json(response).get("operations", []) if response.status_code != 404 else []
                    matches = [
                        o
                        for o in operations
                        if (o.get("metadata") or {}).get("runtime") == handle["runtime_name"]
                    ]
                    if not matches or any(o.get("done") is not True for o in matches):
                        return False
                return True
            self._request("DELETE", "/v1beta/" + handle["runtime_name"], params={"allowMissing": "true"})
            return self._request("GET", "/v1beta/" + handle["runtime_name"]).status_code == 404

    def close(self):
        if self._owns_client:
            self.client.close()


_BASE_IS_CLI_TUNNEL = GoogleColabProvider._is_cli_tunnel


STDIN_SECRET_PROMPT_PREFIX = "CGS-DRIVE-KEY-V1"
STDIN_SECRET_DEFAULT_TIMEOUT_SECONDS = 20.0
_STDIN_SAFE_TOKEN_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class StdinSecretDeliveryError(ColabError):
    """Fail-closed error for the controlled Colab Jupyter WSS stdin secret channel."""

    def __init__(self, message: str, *, reason: str = "stdin_delivery_rejected") -> None:
        self.reason = reason
        super().__init__(
            message,
            error_code=f"colab_stdin_{reason}",
            category="security",
            phase="stdin_secret_delivery",
            remote_state_unknown=False,
            retryable_before_post=False,
        )


def build_stdin_secret_challenge(*, lease_id: str, execution_id: str) -> str:
    """Build a single-use random Jupyter stdin prompt bound to ``lease_id`` and ``execution_id``."""
    clean_lease = str(lease_id or "").strip()
    clean_exec = str(execution_id or "").strip()
    if not _STDIN_SAFE_TOKEN_RE.fullmatch(clean_lease):
        raise StdinSecretDeliveryError("保密取钥通道缺少合法的 lease_id", reason="invalid_lease_id")
    if not _STDIN_SAFE_TOKEN_RE.fullmatch(clean_exec):
        raise StdinSecretDeliveryError("保密取钥通道缺少合法的 execution_id", reason="invalid_execution_id")
    nonce = secrets.token_hex(16)
    return f"{STDIN_SECRET_PROMPT_PREFIX}:{clean_lease}:{clean_exec}:{nonce}"


class StdinSecretDelivery:
    """Controlled single-use Jupyter WSS ``stdin`` (``password=True``) secret delivery guard.

    Security invariants (see ``docs/specs/DRIVE_CLIENT_SIDE_ENCRYPTION.md`` §4.2 & Phase 0c PoC):
    - Only attached to trusted bootstrap ``execute_request`` calls; all normal executions keep
      ``allow_stdin=False``.
    - Strictly validates ``kernel_id``, ``lease_id``, ``execution_id``, ``parent_header.msg_id``,
      ``channel``, ``password=True``, exact one-time ``expected_prompt`` challenge (constant-time),
      delivery count limit (default 1), and tight wall-clock deadline.
    - Any mismatch, replay, non-password prompt, or timeout returns an empty ``input_reply`` to
      unblock the kernel without releasing any key bytes and marks the delivery as rejected so the
      caller fails closed immediately.
    - Clears its in-memory secret reference immediately after delivery or on ``clear()``, and
      redacts all secrets from ``__repr__``.
    """

    def __init__(
        self,
        *,
        lease_id: str,
        execution_id: str,
        expected_prompt: str,
        secret_payload: str,
        secret_needles: Iterable[str] = (),
        max_deliveries: int = 1,
        timeout_seconds: float = STDIN_SECRET_DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        if not isinstance(lease_id, str) or not _STDIN_SAFE_TOKEN_RE.fullmatch(lease_id.strip()):
            raise StdinSecretDeliveryError("保密取钥通道缺少合法的 lease_id", reason="invalid_lease_id")
        if not isinstance(execution_id, str) or not _STDIN_SAFE_TOKEN_RE.fullmatch(execution_id.strip()):
            raise StdinSecretDeliveryError("保密取钥通道缺少合法的 execution_id", reason="invalid_execution_id")
        if not isinstance(expected_prompt, str) or not expected_prompt.startswith(f"{STDIN_SECRET_PROMPT_PREFIX}:"):
            raise StdinSecretDeliveryError("保密取钥通道挑战提示无效", reason="invalid_prompt")
        if not isinstance(secret_payload, str) or not secret_payload:
            raise StdinSecretDeliveryError("保密取钥通道载荷为空", reason="empty_secret")
        if not isinstance(max_deliveries, int) or isinstance(max_deliveries, bool) or max_deliveries < 1:
            raise StdinSecretDeliveryError("保密取钥通道限次配置无效", reason="invalid_limit")
        if timeout_seconds <= 0:
            raise StdinSecretDeliveryError("保密取钥通道超时窗口无效", reason="invalid_timeout")

        self.lease_id = lease_id.strip()
        self.execution_id = execution_id.strip()
        self.expected_prompt = expected_prompt
        self._secret_payload: str = secret_payload
        self._needles: tuple[str, ...] = tuple(
            dict.fromkeys(n for n in (*secret_needles, secret_payload) if isinstance(n, str) and len(n) >= 16)
        )
        self.max_deliveries = max_deliveries
        self.timeout_seconds = float(timeout_seconds)
        self.kernel_id: str | None = None
        self.parent_msg_id: str | None = None
        self.started_at: float | None = None
        self.deliveries: int = 0
        self.rejected_reasons: list[str] = []

    def __repr__(self) -> str:
        return (
            f"StdinSecretDelivery(lease_id={self.lease_id!r}, execution_id={self.execution_id!r}, "
            f"kernel_id={self.kernel_id!r}, deliveries={self.deliveries}, "
            f"rejected={self.rejected_reasons!r}, secret='<redacted>')"
        )

    def bind_request(self, *, kernel_id: str, parent_msg_id: str, now: float | None = None) -> None:
        """Bind this delivery strictly to one ``kernel_id`` and ``execute_request`` ``msg_id``."""
        if self.deliveries > 0 or self.rejected_reasons:
            raise StdinSecretDeliveryError("保密取钥通道已使用或已拒绝，禁止重放绑定", reason="already_used")
        if not isinstance(kernel_id, str) or not kernel_id.strip():
            raise StdinSecretDeliveryError("保密取钥通道缺少 kernel_id", reason="invalid_kernel_id")
        if not isinstance(parent_msg_id, str) or not parent_msg_id.strip():
            raise StdinSecretDeliveryError("保密取钥通道缺少 parent_msg_id", reason="invalid_msg_id")
        self.kernel_id = kernel_id.strip()
        self.parent_msg_id = parent_msg_id.strip()
        self.started_at = time.monotonic() if now is None else float(now)

    def check_no_echo(self, raw_frame: str | bytes | bytearray) -> None:
        """Abort immediately if any received WS frame echoes key material."""
        if not self._needles:
            return
        if isinstance(raw_frame, (bytes, bytearray)):
            raw_bytes = bytes(raw_frame)
            for needle in self._needles:
                if needle.encode("utf-8") in raw_bytes:
                    self.rejected_reasons.append("secret_echo_detected")
                    self.clear()
                    raise StdinSecretDeliveryError(
                        "保密取钥通道检测到远端异常回显密钥，已立即中止会话",
                        reason="secret_echo_detected",
                    )
        else:
            text = str(raw_frame)
            for needle in self._needles:
                if needle in text:
                    self.rejected_reasons.append("secret_echo_detected")
                    self.clear()
                    raise StdinSecretDeliveryError(
                        "保密取钥通道检测到远端异常回显密钥，已立即中止会话",
                        reason="secret_echo_detected",
                    )

    @staticmethod
    def _build_input_reply(request_msg: dict, *, session_id: str, value: str) -> dict:
        return {
            "header": {
                "msg_id": uuid.uuid4().hex,
                "username": "studio",
                "session": session_id,
                "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "msg_type": "input_reply",
                "version": "5.3",
            },
            "parent_header": request_msg.get("header") or {},
            "metadata": {},
            "content": {"value": value},
            "channel": "stdin",
        }

    def handle_input_request(
        self,
        msg: dict,
        *,
        kernel_id: str,
        session_id: str,
        now: float | None = None,
    ) -> tuple[bool, dict, str | None]:
        """Validate a Jupyter ``input_request`` and produce an ``input_reply``.

        Returns ``(accepted, reply_msg, reject_reason)``.
        When rejected, ``reply_msg`` carries an empty string (never any secret) so the kernel
        unblocks cleanly and fails closed.
        """
        current = time.monotonic() if now is None else float(now)
        parent_msg_id = (msg.get("parent_header") or {}).get("msg_id")
        channel = msg.get("channel")
        content = msg.get("content") or {}
        prompt = content.get("prompt")
        password_flag = content.get("password")

        reason: str | None = None
        if not self.kernel_id or not self.parent_msg_id or self.started_at is None:
            reason = "delivery_not_bound"
        elif kernel_id != self.kernel_id:
            reason = "kernel_mismatch"
        elif parent_msg_id != self.parent_msg_id:
            reason = "parent_msg_id_mismatch"
        elif channel not in {None, "stdin"}:
            reason = "unexpected_channel"
        elif current > self.started_at + self.timeout_seconds:
            reason = "stdin_timeout"
        elif self.deliveries >= self.max_deliveries:
            reason = "replay_exceeded"
        elif password_flag is not True:
            reason = "password_flag_not_true"
        elif not isinstance(prompt, str) or not hmac.compare_digest(prompt, self.expected_prompt):
            reason = "prompt_mismatch"
        elif not self._secret_payload:
            reason = "no_secret_configured"

        if reason is not None:
            self.rejected_reasons.append(reason)
            logger.warning(
                "colab_stdin_secret_rejected lease=%s exec=%s reason=%s deliveries=%d",
                self.lease_id,
                self.execution_id,
                reason,
                self.deliveries,
            )
            return False, self._build_input_reply(msg, session_id=session_id, value=""), reason

        secret_value = self._secret_payload
        self.deliveries += 1
        if self.deliveries >= self.max_deliveries:
            # Drop reference immediately after single-use handoff.
            self._secret_payload = ""
        logger.info(
            "colab_stdin_secret_delivered lease=%s exec=%s deliveries=%d elapsed_ms=%.1f",
            self.lease_id,
            self.execution_id,
            self.deliveries,
            (current - self.started_at) * 1000.0,
        )
        return True, self._build_input_reply(msg, session_id=session_id, value=secret_value), None

    def verify_completed(self, result: dict | None = None) -> None:
        """Assert that secret delivery completed cleanly without rejections or unexpected omission."""
        if self.rejected_reasons:
            reason = self.rejected_reasons[0]
            raise StdinSecretDeliveryError(
                f"保密取钥通道拒绝交付（{reason}），已中止加密会话启动",
                reason=reason,
            )
        if self.deliveries > self.max_deliveries:
            raise StdinSecretDeliveryError(
                "保密取钥通道交付次数超过限制，已中止加密会话启动",
                reason="replay_exceeded",
            )
        if isinstance(result, dict) and result.get("existing") is True and not result.get("started"):
            return
        if self.deliveries < 1:
            raise StdinSecretDeliveryError(
                "启动脚本未通过受控 Jupyter stdin 通道完成密钥交付，已中止加密会话启动",
                reason="delivery_not_completed",
            )

    def clear(self) -> None:
        """Drop in-memory secret payload reference."""
        self._secret_payload = ""
