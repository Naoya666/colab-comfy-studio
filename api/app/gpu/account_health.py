"""Purpose-specific credential state and account eligibility."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from app.errors import APIError

_ALLOCATION_KEY_RE = re.compile(r"^[A-Z0-9][A-Z0-9_-]{0,31}$")


def normalize_allocation_key(value: Any) -> str | None:
    """Normalize a compute spec dict or resource name to an allocation key ('CPU', 'T4', 'A100', ...)."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip().upper()
        if not cleaned:
            return None
        if ":" in cleaned:
            cleaned = cleaned.split(":", 1)[0].strip()
        if cleaned in {"NONE", "CPU", "VARIANT_CPU"}:
            return "CPU"
        if cleaned.startswith("VARIANT_"):
            cleaned = cleaned[len("VARIANT_"):]
        return cleaned if _ALLOCATION_KEY_RE.match(cleaned) else None
    if isinstance(value, Mapping):
        inner = value.get("key") if isinstance(value.get("key"), Mapping) else value
        variant = str(inner.get("variant") or "").strip().upper()
        accel = str(inner.get("accelerator") or inner.get("gpu") or "").strip().upper()
        if variant in {"CPU", "VARIANT_CPU"} or (not variant and accel in {"", "NONE", "CPU"}):
            if variant in {"CPU", "VARIANT_CPU"} or accel in {"NONE", "CPU"}:
                return "CPU"
        if accel and accel not in {"NONE"}:
            return normalize_allocation_key(accel)
        if variant in {"CPU", "VARIANT_CPU"}:
            return "CPU"
        return None
    return None


def normalize_disallowed_allocations(value: Any, *, strict: bool = False) -> list[str]:
    """Normalize an account's disallowed_allocations list to unique uppercase keys."""
    if value is None:
        return []
    if not isinstance(value, (list, tuple, set)):
        if strict:
            raise APIError("VALIDATION_ERROR", "disallowed_allocations必须为字符串数组", 422)
        return []
    result: list[str] = []
    seen: set[str] = set()
    for item in value:
        if not isinstance(item, str):
            if strict:
                raise APIError("VALIDATION_ERROR", "disallowed_allocations元素必须为字符串", 422)
            continue
        key = normalize_allocation_key(item)
        if not key:
            if strict:
                raise APIError("VALIDATION_ERROR", f"不支持的算力分配标识：{item}", 422)
            continue
        if key not in seen:
            seen.add(key)
            result.append(key)
    return result


def account_allows_allocation_spec(account_row: Mapping, spec: Any) -> bool:
    """Return True unless the account explicitly disallows allocating this resource type/accelerator."""
    key = normalize_allocation_key(spec)
    if not key:
        return True
    disallowed = normalize_disallowed_allocations(account_row.get("disallowed_allocations"))
    return key not in disallowed

SCOPES = {
    "colab": "https://www.googleapis.com/auth/colaboratory",
    "colab_rest": "https://www.googleapis.com/auth/colaboratory",
    "drive": "https://www.googleapis.com/auth/drive.file",
}
UNHEALTHY = {"reauth_required", "client_misconfigured"}
COLAB_AUTH_ERRORS = {
    "colab_auth_revoked": "reauth_required",
    "colab_reauth_required": "reauth_required",
    "colab_client_misconfigured": "client_misconfigured",
}
UNRELEASED_LEASE_STATES = frozenset({
    "creating",
    "active",
    "busy",
    "idle",
    "releasing",
    "deleting",
    "cleanup_pending",
    "quarantined",
})


def lease_credential_purpose(lease: Mapping[str, Any] | None) -> str:
    """Return the credential purpose ('colab_rest' or 'colab') owning a Colab lease.

    Historical leases without ``allocation_channel`` (including legacy web_oauth REST leases)
    always bound the original ``purpose='colab'`` credential slot.
    """
    if isinstance(lease, Mapping) and lease.get("allocation_channel") == "colab_rest":
        return "colab_rest"
    return "colab"


def scope_sufficient(purpose, scope):
    return not scope or SCOPES[purpose] in (
        scope if isinstance(scope, (list, tuple, set)) else str(scope).split()
    )


def credential_state(purpose, credential):
    if not credential or credential.get("revoked") or not credential.get("encrypted_refresh_token"):
        return "not_connected", None
    if credential.get("auth_state") in UNHEALTHY:
        return credential["auth_state"], credential.get("auth_subreason")
    if not scope_sufficient(purpose, credential.get("scope")):
        return "reauth_required", "scope_insufficient"
    return "healthy", None


def account_credential(account, purpose, credentials):
    owner = account.get("owner_id")
    account_id = account.get("account_id") or account.get("id")
    from .accounts import AccountService

    legacy = owner and account_id == AccountService.default_account_id(owner)
    return next((
        row for row in credentials
        if row.get("purpose") == purpose and row.get("provider", "google") == "google"
        and not row.get("revoked")
        and (row.get("account_id") == account_id or (legacy and not row.get("account_id")))
    ), None)


def is_colab_account_schedulable(
    account_row: Mapping, *, require_allow_allocation=True, colab_credential=None, project_id=None,
    requested_spec=None,
):
    if account_row.get("archived"):
        return False, "ACCOUNT_ARCHIVED"
    if account_row.get("enabled") is False or account_row.get("disabled"):
        return False, "ACCOUNT_DISABLED"
    state = account_row.get("colab_auth_state")
    if state is None and colab_credential is not None:
        state, _ = credential_state("colab", colab_credential)
    if state == "client_misconfigured":
        return False, "OAUTH_CLIENT_MISCONFIGURED"
    if state == "reauth_required" or (state is None and account_row.get("auth_status") == "needs_reauth"):
        return False, "ACCOUNT_COLAB_REAUTH_REQUIRED"
    if state != "healthy":
        return False, "ACCOUNT_COLAB_NOT_CONNECTED"
    if require_allow_allocation and account_row.get("allow_allocation", True) is not True:
        return False, "ACCOUNT_ALLOCATION_DISABLED"
    if require_allow_allocation and requested_spec is not None and not account_allows_allocation_spec(account_row, requested_spec):
        return False, "ACCOUNT_SPEC_ALLOCATION_DISABLED"
    return True, None


def is_drive_account_usable(storage_account_row: Mapping, *, drive_credential=None):
    if storage_account_row.get("archived"):
        return False, "ACCOUNT_ARCHIVED"
    if storage_account_row.get("enabled") is False or storage_account_row.get("disabled"):
        return False, "ACCOUNT_DISABLED"
    state = storage_account_row.get("drive_auth_state")
    if state is None and drive_credential is not None:
        state, _ = credential_state("drive", drive_credential)
    if state == "healthy":
        return True, None
    return False, {
        "client_misconfigured": "OAUTH_CLIENT_MISCONFIGURED",
        "reauth_required": "DRIVE_ACCOUNT_REAUTH_REQUIRED",
    }.get(state, "DRIVE_ACCOUNT_NOT_CONNECTED")


def account_error(code, *, account_alias: str | None = None, spec: Any = None):
    if code == "ACCOUNT_SPEC_ALLOCATION_DISABLED":
        spec_label = normalize_allocation_key(spec) or "所选算力"
        if account_alias:
            return APIError(code, f"账号「{account_alias}」未允许分配 {spec_label}，请在账号设置中开启", 409)
        return APIError(code, f"指定账号未允许分配 {spec_label}，请在账号设置中开启", 409)
    messages = {
        "ACCOUNT_ARCHIVED": "账号已归档，请切换账号",
        "ACCOUNT_COLAB_REAUTH_REQUIRED": "Colab 授权已失效，请重新授权或在账号目录换号",
        "ACCOUNT_COLAB_REST_REAUTH_REQUIRED": "官方 REST API 授权已失效，请重新授权",
        "ACCOUNT_COLAB_REST_NOT_CONNECTED": "账号尚未绑定官方 REST API 抢卡通道",
        "ALL_ACCOUNTS_REAUTH_REQUIRED": "算力池内没有授权可用的账号，请重新授权或添加备用账号",
        "OAUTH_CLIENT_MISCONFIGURED": "OAuth 客户端配置异常，请修复配置后检测连接",
        "DRIVE_ACCOUNT_REAUTH_REQUIRED": "Google Drive 授权已失效，请重新授权或更换存储账号",
        "DRIVE_ACCOUNT_NOT_CONNECTED": "Google Drive 未授权",
        "ACCOUNT_COLAB_NOT_CONNECTED": "账号尚未授权 Colab 算力",
        "ACCOUNT_DISABLED": "账号已停用，请启用或切换账号",
        "ACCOUNT_ALLOCATION_DISABLED": "账号未允许分配算力",
    }
    return APIError(code, messages[code], 409)


def auth_lost_quarantine(row):
    return row.get("state") == "quarantined" and row.get("quarantine_reason") == "credential_revoked"


def colab_account_eligibility(account, credentials, *, project_id=None, require_allow_allocation=True,
                              allow_test_stub=False, requested_spec=None):
    credential = account_credential(account, "colab", credentials)
    if allow_test_stub and credential is None and not credentials and account.get("colab_auth_state") is None:
        import os

        if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("STUDIO_OFFLINE_TEST") == "1":
            status = account.get("auth_status", account.get("status", "connected"))
            if account.get("connected", status == "connected"):
                account = {"allow_allocation": True, **account, "colab_auth_state": "healthy"}
    return is_colab_account_schedulable(
        account, colab_credential=credential, project_id=project_id,
        require_allow_allocation=require_allow_allocation,
        requested_spec=requested_spec,
    )


def require_drive_account(repo, owner, account_id, *, resolve=True):
    from .accounts import AccountService

    service = AccountService(repo, owner)
    if resolve:
        account_id = service.resolve_drive_account_id(account_id)
    account_id = account_id or service.default_account_id(owner)
    row = repo.get("accounts", account_id, owner) or {"id": account_id, "owner_id": owner}
    credential = account_credential(row, "drive", repo.list("credentials", owner))
    usable, code = is_drive_account_usable(row, drive_credential=credential)
    if not usable:
        raise account_error(code)
    return account_id
