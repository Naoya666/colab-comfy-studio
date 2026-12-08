"""Account eligibility, Google status, and Drive resolution helpers shared by Native & Reverse."""

from __future__ import annotations

from ..common import APIError


def _resource(repo, kind, resource_id, user, code, message):
    value = repo.get(kind, resource_id, user["id"])
    if not value:
        raise APIError(code, message, 404)
    return value


def _account_is_usable(account: dict) -> bool:
    return (
        not account.get("archived")
        and not account.get("disabled")
        and account.get("enabled") is not False
        and account.get("allow_allocation") is not False
        and account.get("provider", "colab") in {"colab", "google"}
        and not account.get("is_mock")
    )


def _google_status(repo, owner_id, account_id):
    from .google import GoogleService

    return GoogleService(repo, owner_id, account_id=account_id).status()


def _resolve_drive_account_id(repo, owner_id, account_id):
    from .accounts import AccountService

    return AccountService(repo, owner_id).resolve_drive_account_id(account_id)


def _account_alias_snapshot(repo, owner_id, account_id):
    if not account_id:
        return None
    account = repo.get("accounts", account_id, owner_id)
    if not isinstance(account, dict):
        return None
    return account.get("alias") or account.get("label") or None


def _drive(repo, user):
    from .drive import DriveStorage

    return DriveStorage({"owner_id": user["id"]}, repo)


def _colab_eligibility(repo, owner, row, credentials, *, status_checker=None, **kwargs):
    from .account_health import colab_account_eligibility

    allowed, code = colab_account_eligibility(row, credentials, **kwargs)
    if code == "ACCOUNT_COLAB_NOT_CONNECTED" and row.get("colab_auth_state") is None:
        status = (status_checker or _google_status)(repo, owner, row.get("account_id") or row["id"])["colab"]
        if status.get("connected"):
            return colab_account_eligibility({**row, "colab_auth_state": "healthy"}, credentials, **kwargs)
    return allowed, code


def _eligible_colab_accounts(repo, owner, *, project_id=None, allow_test_stub=False, requested_spec=None):
    rows = [row for row in repo.list("accounts", owner) if _account_is_usable(row)]
    credentials = repo.list("credentials", owner)
    valid, rejected = [], []
    for row in rows:
        usable, code = _colab_eligibility(
            repo,
            owner,
            row,
            credentials,
            project_id=project_id,
            allow_test_stub=allow_test_stub,
            requested_spec=requested_spec,
        )
        (valid if usable else rejected).append(row if usable else code)
    return valid, rejected


def _require_colab_account(
    repo,
    owner,
    account,
    *,
    require_allocation=True,
    allow_test_stub=False,
    status_checker=None,
    requested_spec=None,
):
    from .account_health import account_error

    row = _resource(repo, "accounts", account, {"id": owner}, "ACCOUNT_NOT_FOUND", "指定的 Google 账号不存在或不属于当前用户")
    usable, code = _colab_eligibility(
        repo,
        owner,
        row,
        repo.list("credentials", owner),
        require_allow_allocation=require_allocation,
        allow_test_stub=allow_test_stub,
        status_checker=status_checker,
        requested_spec=requested_spec,
    )
    if not usable:
        raise account_error(code, account_alias=row.get("alias"), spec=requested_spec)
    return row


def _validate_allocation(repo, user, policy: dict) -> dict:
    """Validate explicit account requests without cross-identity fallback."""
    checked = dict(policy)
    if checked.get("account_id"):
        account = _resource(
            repo,
            "accounts",
            checked["account_id"],
            user,
            "ACCOUNT_NOT_FOUND",
            "指定的 Google 账号不存在或不属于当前用户",
        )
        if checked.get("provider") == "colab":
            _require_colab_account(repo, user["id"], checked["account_id"])
        elif account.get("archived") or account.get("enabled") is False:
            raise APIError("ACCOUNT_UNAVAILABLE", "指定账号已停用、未授权或不允许自动分配", 409)

    if checked.get("provider") == "colab" and not checked.get("account_id"):
        from .account_health import account_error

        usable, rejected = _eligible_colab_accounts(repo, user["id"])
        if not usable and any(code in {"ACCOUNT_COLAB_REAUTH_REQUIRED", "OAUTH_CLIENT_MISCONFIGURED"} for code in rejected):
            raise account_error("ALL_ACCOUNTS_REAUTH_REQUIRED")
        if not usable and not rejected and repo.list("accounts", user["id"]):
            raise APIError("ACCOUNT_UNAVAILABLE", "没有允许分配且已授权的 Google 账号", 409)
        if len(usable) == 1:
            checked["account_id"] = usable[0].get("account_id") or usable[0]["id"]
    return checked
