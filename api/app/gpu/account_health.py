"""Purpose-specific credential state and account eligibility."""
from __future__ import annotations

from collections.abc import Mapping

from app.common import APIError

SCOPES = {
    "colab": "https://www.googleapis.com/auth/colaboratory",
    "drive": "https://www.googleapis.com/auth/drive.file",
}
UNHEALTHY = {"reauth_required", "client_misconfigured"}
COLAB_AUTH_ERRORS = {
    "colab_auth_revoked": "reauth_required",
    "colab_reauth_required": "reauth_required",
    "colab_client_misconfigured": "client_misconfigured",
}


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
    allowed_projects = None
    for key in ("allowed_projects", "allowed_project_ids", "project_ids", "projects"):
        value = account_row.get(key)
        if value:
            allowed_projects = value
            break
    if project_id and allowed_projects and project_id not in set(allowed_projects):
        return False, "ACCOUNT_PROJECT_NOT_ALLOWED"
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


def account_error(code):
    messages = {
        "ACCOUNT_ARCHIVED": "账号已归档，请切换账号",
        "ACCOUNT_COLAB_REAUTH_REQUIRED": "Colab 授权已失效，请重新授权或在账号目录换号",
        "ALL_ACCOUNTS_REAUTH_REQUIRED": "算力池内没有授权可用的账号，请重新授权或添加备用账号",
        "OAUTH_CLIENT_MISCONFIGURED": "OAuth 客户端配置异常，请修复配置后检测连接",
        "DRIVE_ACCOUNT_REAUTH_REQUIRED": "Google Drive 授权已失效，请重新授权或更换存储账号",
        "DRIVE_ACCOUNT_NOT_CONNECTED": "Google Drive 未授权",
        "ACCOUNT_COLAB_NOT_CONNECTED": "账号尚未授权 Colab 算力",
        "ACCOUNT_DISABLED": "账号已停用，请启用或切换账号",
        "ACCOUNT_ALLOCATION_DISABLED": "账号未允许分配算力",
        "ACCOUNT_PROJECT_NOT_ALLOWED": "账号未授权当前项目",
    }
    return APIError(code, messages[code], 409)


def auth_lost_quarantine(row):
    return row.get("state") == "quarantined" and row.get("quarantine_reason") == "credential_revoked"


def colab_account_eligibility(account, credentials, *, project_id=None, require_allow_allocation=True,
                              allow_test_stub=False):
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
