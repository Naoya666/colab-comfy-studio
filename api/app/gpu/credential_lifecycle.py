"""Transactional projections shared by refresh, authorization and disconnection."""
from __future__ import annotations

import uuid
from datetime import datetime, timezone

from sqlalchemy import select

from app.db import utc_isoformat, utcnow

from .account_health import (
    UNHEALTHY,
    account_credential,
    auth_lost_quarantine,
    is_colab_account_schedulable,
    lease_credential_purpose,
)
from .accounts import AccountService
from .repository import GpuAccountRow, GpuCredentialRow, GpuInstanceRow, GpuLeaseRow


def patch_row(row, patch, now=None):
    row.data = {**(row.data or {}), **patch}
    if "state" in patch:
        row.state = patch["state"]
    row.version += 1
    row.updated_at = now or utcnow()


def health_patch(state, subreason, code, subtype, message, now, previous=None):
    previous = previous or {}
    failed = state in UNHEALTHY
    return {
        "auth_state": state,
        "auth_subreason": subreason,
        "auth_error_code": code,
        "auth_error_subtype": subtype,
        "auth_error_message": message,
        "auth_failed_at": (previous.get("auth_failed_at") or now) if failed else None,
        "auth_checked_at": now,
        "auth_failure_count": int(previous.get("auth_failure_count") or 0) + 1 if failed else 0,
        "refresh_retry_until": None,
    }


def account_projection(purpose, state):
    connected = state == "healthy"
    projection = {f"{purpose}_auth_state": state, f"{purpose}_connected": connected}
    if purpose == "colab":
        projection.update(
            auth_status="connected" if connected else "needs_reauth" if state in UNHEALTHY else "not_connected",
            connected=connected,
        )
    return projection


def reset_alerts(session, owner, account, purpose):
    from app.telegram_notify import TelegramNotificationRow

    keys = [f"auth_revoked:{account}:{purpose}", f"auth_policy:{account}:{purpose}"]
    if purpose == "colab":
        keys.append(f"cu_sample_failed:{account}")
    for row in session.scalars(select(TelegramNotificationRow).where(
        TelegramNotificationRow.owner_id == owner, TelegramNotificationRow.dedupe_key.in_(keys),
    ).with_for_update()):
        row.dedupe_key = None


def _notify(session, repo, owner, account, purpose, data, now):
    from app import telegram_notify as tg

    code = data["auth_error_code"]
    reason = data["auth_subreason"]
    lines = [
        ("账号", (account.data or {}).get("alias") if account else "Google"),
        ("用途", purpose),
        ("错误码", code),
        data["auth_error_message"],
    ]
    if reason == "token_expired_or_revoked":
        kind, title, key, cooldown = "account_auth_revoked", "Google 授权已失效", f"auth_revoked:{account.id if account else 'default'}:{purpose}", 86400
        creds = [repo._row(row) for row in session.scalars(select(GpuCredentialRow).where(GpuCredentialRow.owner_id == owner))]
        remaining = sum(
            is_colab_account_schedulable(row, colab_credential=account_credential(row, "colab", creds))[0]
            for item in session.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner))
            if (row := repo._row(item))
        )
        lines.append(("可用 Colab 账号", remaining if remaining else "0 · 当前无可用算力账号"))
    elif reason == "oauth_client_misconfigured":
        kind, title, key, cooldown = "oauth_client_misconfigured", "OAuth 客户端配置异常", f"oauth_client_cfg:{owner}:{purpose}", 3600
    else:
        kind, title, key, cooldown = "account_reauth_policy", "Google 账号需要重新授权", f"auth_policy:{account.id if account else 'default'}:{purpose}", 86400
    tg.enqueue_in_tx(session, owner, kind, title, lines, dedupe_key=key, cooldown_seconds=cooldown,
                     link_url=tg._site_link("/#/settings"), now=now)


def _row_credential_purpose(session, row) -> str:
    data = row.data or {}
    if data.get("allocation_channel") == "colab_rest":
        return "colab_rest"
    if isinstance(row, GpuInstanceRow) and data.get("lease_id"):
        lease = session.get(GpuLeaseRow, data["lease_id"])
        if lease is not None and (lease.data or {}).get("allocation_channel") == "colab_rest":
            return "colab_rest"
    return "colab"


def _resume_cleanup(session, owner, account_id, now, *, purpose: str = "colab"):
    for model in (GpuInstanceRow, GpuLeaseRow):
        rows = session.scalars(select(model).where(
            model.owner_id == owner, model.account_id == account_id,
            model.state.in_(("quarantined", "cleanup_pending")),
        ).with_for_update())
        for row in rows:
            if _row_credential_purpose(session, row) != purpose:
                continue
            data = {**(row.data or {}), "state": row.state}
            if auth_lost_quarantine(data) or (row.state == "cleanup_pending" and data.get("cleanup_auth_paused")):
                patch_row(row, {
                    "state": "cleanup_pending", "quarantine_reason": None, "delete_attempts": 0,
                    "cleanup_next_epoch": now, "cleanup_next_at": None, "cleanup_auth_paused": False,
                    "cleanup_claim_token": None, "cleanup_claimed_at": None,
                })


def project_health(session, repo, owner, account_id, purpose, data, previous, now):
    from .ccu import _snapshot_key, setting

    account_id = account_id or AccountService.default_account_id(owner)
    account = session.get(GpuAccountRow, account_id, with_for_update=True)
    if account and account.owner_id != owner:
        account = None
    state = data["auth_state"]
    old_state = previous.get("auth_state")
    if account:
        patch = account_projection(purpose, state)
        patch["last_checked_at"] = utc_isoformat(datetime.fromtimestamp(now, timezone.utc))
        if state in UNHEALTHY:
            patch["last_error_code"] = f"{purpose}_{data['auth_error_code']}"
        elif str((account.data or {}).get("last_error_code") or "").startswith(f"{purpose}_"):
            patch["last_error_code"] = None
        patch_row(account, patch)
    if purpose == "colab":
        key = _snapshot_key(owner, account_id)
        saved = setting(session, key)
        if state in UNHEALTHY:
            setting(session, key, {
                **saved, "error": state, "error_subreason": data["auth_subreason"], "error_code": data["auth_error_code"],
                "error_at": now, "attempted_at": now, "consecutive_failures": 0,
            }, owner)
        elif state == "healthy":
            if saved.get("error") in UNHEALTHY:
                for name in ("error", "error_subreason", "error_code", "error_at"):
                    saved.pop(name, None)
                setting(session, key, saved, owner)
            if old_state in UNHEALTHY:
                _resume_cleanup(session, owner, account_id, now, purpose="colab")
    elif purpose == "colab_rest":
        if state == "healthy" and old_state in UNHEALTHY:
            _resume_cleanup(session, owner, account_id, now, purpose="colab_rest")
    if state in UNHEALTHY and (old_state, previous.get("auth_subreason")) != (state, data["auth_subreason"]):
        _notify(session, repo, owner, account, purpose, data, now)
    elif state == "healthy" and old_state in UNHEALTHY:
        reset_alerts(session, owner, account_id, purpose)


def _has_unreleased_colab_leases(session, owner, resolved_account_id, purpose=None) -> bool:
    from .account_health import lease_credential_purpose

    default_id = AccountService.default_account_id(owner)
    rows = session.scalars(
        select(GpuLeaseRow)
        .where(
            GpuLeaseRow.owner_id == owner,
            GpuLeaseRow.state.not_in(("deleted", "released")),
        )
        .with_for_update()
    ).all()
    for lease in rows:
        lease_account = lease.account_id or (lease.data or {}).get("account_id")
        if lease_account == resolved_account_id or (
            resolved_account_id == default_id and lease_account in (None, "")
        ):
            provider = (lease.data or {}).get("provider", "colab")
            if provider == "colab" and (purpose is None or lease_credential_purpose(lease.data) == purpose):
                return True
    return False


def save_authorization(repo, owner, account_id, data, now, *, matches):
    """Serialize authorization with archive and enforce atomic Google identity invariants."""
    from .account_health import credential_state
    from .ccu import transaction
    from .google import GoogleOAuthError, _is_cli_credential

    resolved = account_id or AccountService.default_account_id(owner)
    purpose = data["purpose"]
    invalidated_rest = False
    with transaction(repo, owner) as session:
        account = session.get(GpuAccountRow, resolved, with_for_update=True)
        if account and (account.data or {}).get("archived"):
            raise GoogleOAuthError("账号已归档，请先取消归档")
        locked_creds = list(
            session.scalars(
                select(GpuCredentialRow)
                .where(GpuCredentialRow.owner_id == owner)
                .order_by(GpuCredentialRow.updated_at.desc(), GpuCredentialRow.id)
                .with_for_update()
            )
        )
        row = next(
            (
                item
                for item in locked_creds
                if (item.data or {}).get("purpose") == purpose and matches(repo._row(item))
            ),
            None,
        )
        cli_row = next(
            (
                item
                for item in locked_creds
                if (item.data or {}).get("purpose") == "colab"
                and not (item.data or {}).get("revoked")
                and matches(repo._row(item))
            ),
            None,
        )
        rest_row = next(
            (
                item
                for item in locked_creds
                if (item.data or {}).get("purpose") == "colab_rest"
                and not (item.data or {}).get("revoked")
                and matches(repo._row(item))
            ),
            None,
        )

        payload = dict(data)
        previous = dict(row.data or {}) if row else {}

        if purpose == "colab_rest":
            new_sub = str(payload.get("google_sub") or "").strip()
            if not new_sub:
                raise GoogleOAuthError(
                    "无法获取 Google 账号主体标识（google_sub），已拒绝绑定",
                    error_code="GOOGLE_IDENTITY_UNAVAILABLE",
                    status_code=422,
                )
            if (
                cli_row is None
                or not _is_cli_credential(cli_row.data)
                or credential_state("colab", cli_row.data)[0] != "healthy"
            ):
                raise GoogleOAuthError(
                    "当前账号的 Colab CLI 底座已失效或不存在，无法完成官方 REST API 绑定",
                    error_code="ACCOUNT_IDENTITY_MISMATCH",
                    status_code=409,
                )
            cli_sub = str((cli_row.data or {}).get("google_sub") or "").strip()
            if not cli_sub or cli_sub != new_sub:
                raise GoogleOAuthError(
                    "官方 REST API 授权的 Google 账号与当前 Colab CLI 底座不一致，请使用同一 Google 账号重新授权",
                    error_code="ACCOUNT_IDENTITY_MISMATCH",
                    status_code=409,
                )
            expected_sub = str(payload.pop("_expected_cli_sub", "") or "").strip()
            expected_id = payload.pop("_expected_cli_cred_id", None)
            if (expected_sub and expected_sub != new_sub) or (expected_id and expected_id != cli_row.id):
                raise GoogleOAuthError(
                    "官方 REST API 授权的 Google 账号与发起授权时的 Colab CLI 主体不一致",
                    error_code="ACCOUNT_IDENTITY_MISMATCH",
                    status_code=409,
                )
            prev_rest_sub = str(previous.get("google_sub") or "").strip() if not previous.get("revoked") else ""
            if prev_rest_sub and prev_rest_sub != new_sub and _has_unreleased_colab_leases(session, owner, resolved):
                raise GoogleOAuthError(
                    "该账号存在未释放的算力租约，禁止更换为其他 Google 账号主体",
                    error_code="ACCOUNT_ACTIVE_LEASE_IDENTITY_LOCKED",
                    status_code=409,
                )
            payload["bound_cli_cred_id"] = cli_row.id
            payload["bound_cli_credential_version"] = int((cli_row.data or {}).get("credential_version") or cli_row.version or 1)
        elif purpose == "colab":
            new_sub = str(payload.get("google_sub") or "").strip()
            if not new_sub:
                raise GoogleOAuthError(
                    "无法获取 Google 账号主体标识（google_sub），已拒绝绑定",
                    error_code="GOOGLE_IDENTITY_UNAVAILABLE",
                    status_code=422,
                )
            current_sub = ""
            if cli_row is not None:
                current_sub = str((cli_row.data or {}).get("google_sub") or "").strip()
            legacy_web_cli = cli_row is not None and not _is_cli_credential(cli_row.data)
            if _has_unreleased_colab_leases(session, owner, resolved):
                # A REST subject can establish identity for its own leases only.
                if cli_row is None and rest_row is not None and not _has_unreleased_colab_leases(session, owner, resolved, "colab"):
                    current_sub = str(rest_row.data.get("google_sub") or "").strip()
                if new_sub != current_sub or legacy_web_cli:
                    raise GoogleOAuthError(
                        "该账号存在未释放的算力租约，禁止跨 Google 账号重授权或覆盖旧凭据；请先释放或核销所有租约",
                        error_code="ACCOUNT_ACTIVE_LEASE_IDENTITY_LOCKED",
                        status_code=409,
                    )
            payload["credential_version"] = int(previous.get("credential_version") or 0) + 1
            if rest_row is not None:
                rest_prev = dict(rest_row.data or {})
                rest_sub = str(rest_prev.get("google_sub") or "").strip()
                if not rest_sub or rest_sub != new_sub:
                    rest_patch = health_patch(
                        "reauth_required",
                        "identity_mismatch",
                        "identity_mismatch",
                        None,
                        "Colab CLI 底座已更换 Google 账号，请重新绑定同一 Google 账号的官方 REST API 授权",
                        now,
                        rest_prev,
                    )
                    rest_patch["expires_at"] = 0
                    patch_row(rest_row, rest_patch)
                    project_health(session, repo, owner, account_id, "colab_rest", rest_row.data, rest_prev, now)
                    invalidated_rest = True

        if row is None:
            row = GpuCredentialRow(id=str(uuid.uuid4()), owner_id=owner, account_id=account_id, version=0, data={})
            session.add(row)
        elif previous.get("revoked"):
            row.account_id = account_id
        state, reason = credential_state(purpose, payload)
        updates = health_patch(state, reason, "invalid_scope" if reason else None, None,
                               "Google权限不足，请重新授权" if reason else None, now, previous)
        patch_row(row, {**payload, **updates, "disconnect_status": None, "disconnect_remote_confirmed": None})
        project_health(session, repo, owner, account_id, purpose, row.data, previous, now)
    return {"invalidated_rest": invalidated_rest}


def backfill_credential_identity(
    repo,
    owner: str,
    credential_id: str,
    *,
    expected_version: int,
    google_sub: str,
    google_email: str | None = None,
) -> dict | None:
    """Persist backfilled google_sub / masked google_email on an existing non-revoked credential."""
    from .ccu import transaction
    from .google import _is_cli_credential

    with transaction(repo, owner) as session:
        row = session.get(GpuCredentialRow, credential_id, with_for_update=True)
        if (
            row is None or row.owner_id != owner or row.version != expected_version
            or row.data.get("revoked") or row.data.get("purpose") != "colab"
            or not _is_cli_credential(row.data) or row.data.get("google_sub") not in (None, "", google_sub)
        ):
            return None
        patch = {"google_sub": google_sub}
        if google_email:
            patch["google_email"] = google_email
        patch_row(row, patch)
        return repo._row(row)


def mark_credentials_reauth_required(
    repo,
    owner: str,
    credential_ids: list[str],
    *,
    subreason: str,
    code: str,
    message: str,
    now: float,
) -> list[tuple[str | None, str]]:
    """Atomically mark affected sibling credentials as reauth_required (e.g. after project-wide remote revoke)."""
    from .ccu import transaction

    affected: list[tuple[str | None, str]] = []
    if not credential_ids:
        return affected
    with transaction(repo, owner) as session:
        for cred_id in credential_ids:
            row = session.get(GpuCredentialRow, cred_id, with_for_update=True)
            if row is None or row.owner_id != owner or (row.data or {}).get("revoked"):
                continue
            previous = dict(row.data or {})
            purpose = previous.get("purpose")
            if purpose not in {"colab", "colab_rest", "drive"}:
                continue
            patch = health_patch("reauth_required", subreason, code, None, message, now, previous)
            patch["expires_at"] = 0
            patch_row(row, patch)
            project_health(session, repo, owner, row.account_id, purpose, row.data, previous, now)
            affected.append((row.account_id, purpose))
    return affected


def _protect_disconnect(session, repo, owner, credential, revoke_sibling_ids):
    from .google import GoogleOAuthError, GoogleService

    affected = [credential]
    if revoke_sibling_ids is not None and credential["purpose"] in {"drive", "colab_rest"}:
        credentials = [
            repo._row(row) for row in session.scalars(
                select(GpuCredentialRow).where(GpuCredentialRow.owner_id == owner).with_for_update()
            )
        ]
        siblings = GoogleService(repo, owner, account_id=credential.get("account_id")).shared_web_oauth_siblings(
            credential["purpose"], credential=credential, credentials=credentials,
        )
        if {row["id"] for row in siblings} != revoke_sibling_ids:
            raise GoogleOAuthError("项目关联授权已变更，请重新确认", error_code="PROJECT_SCOPE_REVOKE_CONFIRMATION_REQUIRED", status_code=409)
        affected.extend(siblings)
    for item in affected:
        purpose = item["purpose"]
        account = item.get("account_id") or AccountService.default_account_id(owner)
        if purpose in {"colab", "colab_rest"} and _has_unreleased_colab_leases(session, owner, account, purpose):
            raise GoogleOAuthError(
                "受影响的账号仍有未释放的 Colab 租约，请先停止并确认释放后再解绑",
                error_code="ACCOUNT_ACTIVE_LEASE_EXISTS", status_code=409,
            )


def commit_refresh(repo, owner, account_id, purpose, credential, patch, now, *, transient=False, revoke_sibling_ids=None):
    from .ccu import transaction

    with transaction(repo, owner) as session:
        row = session.get(GpuCredentialRow, credential["id"], with_for_update=True)
        if row is None or row.owner_id != owner or (row.data or {}).get("revoked"):
            return None, False
        if row.version != credential.get("version", 0):
            return repo._row(row), False
        if patch.get("revoked"):
            _protect_disconnect(session, repo, owner, repo._row(row), revoke_sibling_ids)
        if patch.get("revoked") and purpose == "drive":
            from .account_lifecycle import _accounts, _check_library, _inventory

            resolved = account_id or AccountService.default_account_id(owner)
            _check_library(
                _inventory(session, owner, resolved, _accounts(session, owner))[0],
                allow_credential_revoke=True,
            )
        previous = dict(row.data or {})
        if transient:
            row.data = {**previous, **patch}
        else:
            patch_row(row, patch)
            project_health(session, repo, owner, account_id, purpose, row.data, previous, now)
        return repo._row(row), True


def confirm_remote_revoke(repo, owner, credential_id, version, status):
    from .ccu import transaction

    with transaction(repo, owner) as session:
        row = session.get(GpuCredentialRow, credential_id, with_for_update=True)
        if row and row.owner_id == owner and row.version == version and (row.data or {}).get("revoked"):
            patch_row(row, {"disconnect_remote_confirmed": True, "disconnect_status": status})


def invalidate_drive_caches(owner, *, store=None, account_id=None):
    from . import drive_storage_governance, native_workspace_cache
    from .drive_usage import invalidate_drive_usage_cache
    from .native_outputs import invalidate_native_outputs_cache
    from .repository import Repository

    invalidate_native_outputs_cache(owner, store=store, account_id=account_id)
    invalidate_drive_usage_cache(owner)
    try:
        repo = store if hasattr(store, "store") else (Repository(store) if store is not None and hasattr(store, "Session") else None)
        native_workspace_cache.invalidate_workspace_cache(owner, repo=repo, drive_account_id=account_id)
    except Exception:
        pass
    try:
        drive_storage_governance.invalidate_model_reference_cache(owner)
    except Exception:
        pass


def confirmed_unallocated_lease(data) -> bool:
    """True when allocation failed without leaving any remote runtime unconfirmed."""
    if not isinstance(data, dict) or data.get("runtime_origin") == "external_adopted":
        return False
    recon = data.get("allocation_reconciliation")
    if recon not in {"pre_post_unallocated", "explicit_provider_refusal"}:
        return False
    if (
        data.get("handle")
        or data.get("tunnel_endpoint")
        or data.get("operation_name")
        or data.get("create_in_flight")
        or data.get("prior_create_remote_unknown")
    ):
        return False
    if recon == "pre_post_unallocated" and data.get("tunnel_post_sent"):
        return False
    return True


def handle_lease_auth_failure(repo, lease, now, *, claim_token=None, cleanup=False):
    """Fence an affected lease against newer credentials and active workers."""
    import os

    from app import telegram_notify as tg

    from .account_health import credential_state
    from .ccu import close_instance_session, transaction
    from .repository import GpuEventRow, GpuExecutionRow, GpuJobRow

    if (
        lease.get("provider") != "colab" or not lease.get("account_id")
        or os.getenv("CREDENTIAL_HEALTH_V2_WRITE", "1") == "0"
    ):
        return None
    if auth_lost_quarantine(lease):
        return "quarantined"
    owner, account_id = lease["owner_id"], lease["account_id"]
    cred_purpose = lease_credential_purpose(lease)
    account = {"id": account_id, "owner_id": owner}
    state, reason = credential_state(cred_purpose, account_credential(account, cred_purpose, repo.list("credentials", owner)))
    if state not in UNHEALTHY:
        return None
    with transaction(repo, owner) as session:
        creds = [repo._row(row) for row in session.scalars(select(GpuCredentialRow).where(GpuCredentialRow.owner_id == owner))]
        state, reason = credential_state(cred_purpose, account_credential(account, cred_purpose, creds))
        if state not in UNHEALTHY:
            return None
        row = session.get(GpuLeaseRow, lease["id"], with_for_update=True)
        if row is None or row.owner_id != owner or row.account_id != account_id or row.state in {"deleted", "released"}:
            return None
        data = row.data or {}
        if row.state == "quarantined":
            return "quarantined" if data.get("quarantine_reason") == "credential_revoked" else None
        if confirmed_unallocated_lease(data):
            return None
        if row.state == "creating" and not any(
            data.get(key) for key in ("handle", "create_attempts", "tunnel_endpoint", "operation_name")
        ):
            return None
        job = session.get(GpuJobRow, data.get("owner_job_id"), with_for_update=True) if data.get("owner_job_id") else None
        if job and job.owner_id == owner and (job.data or {}).get("claim_token") not in {None, claim_token}:
            if float((job.data or {}).get("claim_until") or 0) > now:
                return "paused"
        instance = session.get(GpuInstanceRow, row.instance_id, with_for_update=True) if row.instance_id else None
        if instance and (instance.owner_id != owner or instance.account_id != account_id
                         or (instance.data or {}).get("lease_id") != row.id
                         or instance.state in {"deleted", "quarantined", "transferring"}):
            instance = None
        if reason != "token_expired_or_revoked":
            if cleanup or row.state in {"releasing", "deleting", "cleanup_pending"}:
                if now >= float(data.get("cleanup_next_epoch") or 0):
                    patch = {"cleanup_next_epoch": now + 1800, "cleanup_auth_paused": True,
                             "cleanup_claim_token": None, "cleanup_claimed_at": None, "state": "cleanup_pending"}
                    patch_row(row, patch)
                    if instance:
                        patch_row(instance, patch)
            return "paused"

        resource_patch = {
            "state": "quarantined", "quarantine_reason": "credential_revoked", "remote_delete_unconfirmed": True,
            "auth_lost_at": now, "current_job_id": None, "native_ready": False, "force_stop": False,
            "cleanup_claim_token": None, "cleanup_claimed_at": None, "runtime_deleted": False,
        }
        lease_patch = dict(resource_patch)
        if data.get("create_in_flight"):
            lease_patch.update(create_in_flight=False, prior_create_remote_unknown=True)
        patch_row(row, lease_patch)
        if instance:
            instance.current_job_id = None
            patch_row(instance, resource_patch)
            close_instance_session(repo, owner, instance.id, now, "credential_revoked", session=session)
        message = (
            "所属官方 REST API 授权已失效，任务已中止"
            if cred_purpose == "colab_rest"
            else "所属 Colab 账号授权已失效，任务已中止"
        )
        known_job_ids = {data.get("owner_job_id"), data.get("current_job_id"), data.get("reverse_borrow_job_id")}
        for job_id in sorted(key for key in known_job_ids if key):
            current = job if job and job.id == job_id else session.get(GpuJobRow, job_id, with_for_update=True)
            if not current or current.owner_id != owner or current.state in {"failed", "completed", "cancelled"}:
                continue
            job_data = current.data or {}
            failure = {
                "state": "failed", "error_code": "colab_auth_revoked", "error_message": message,
                "finished_at": now, "finished_epoch": now, "runtime_deleted": False,
                "claim_token": None, "claim_until": None,
            }
            patch_row(current, failure)
            execution_id = job_data.get("execution_id")
            if execution_id:
                execution = session.get(GpuExecutionRow, execution_id, with_for_update=True)
                if execution and execution.owner_id == owner:
                    patch_row(execution, failure)
            session.add(GpuEventRow(id=str(uuid.uuid4()), owner_id=owner, project_id=current.project_id, state="failed",
                                    data={"job_id": current.id, "instance_id": row.instance_id, "state": "failed", "message": message}))
        tg.enqueue_in_tx(
            session, owner, "instance_auth_lost", "Colab 授权失效，待确认实例释放",
            [("实例", (row.instance_id or row.id)[:12]), "可重新授权原账号恢复清理，或在实例中心确认本地核销"],
            dedupe_key=f"instance_auth_lost:{row.instance_id or row.id}", cooldown_seconds=86400,
            link_url=tg._site_link("/#/compute"), now=now,
        )
        return "quarantined"


def acknowledge_auth_lost(repo, owner, instance_id, now):
    from app.errors import APIError

    from .ccu import transaction

    with repo.store.admission_lock() as acquired:
        if not acquired:
            raise APIError("ADMISSION_BUSY", "实例操作繁忙，请稍后重试", 409, True)
        with transaction(repo, owner) as session:
            row = session.get(GpuInstanceRow, instance_id, with_for_update=True)
            if row is None or row.owner_id != owner:
                raise APIError("NOT_FOUND", "实例不存在", 404)
            data = row.data or {}
            if row.state == "deleted" and data.get("remote_delete_source") == "local_writeoff_auth_lost":
                return repo._row(row)
            if not auth_lost_quarantine({**data, "state": row.state}):
                raise APIError("INSTANCE_AUTH_LOST_REQUIRED", "仅凭证失效隔离中的实例可核销", 409)
            leases = session.scalars(select(GpuLeaseRow).where(
                GpuLeaseRow.owner_id == owner, GpuLeaseRow.instance_id == instance_id,
                GpuLeaseRow.state.not_in(("deleted", "released")),
            ).with_for_update()).all()
            if any(not auth_lost_quarantine({**(lease.data or {}), "state": lease.state}) for lease in leases):
                raise APIError("INSTANCE_AUTH_LOST_REQUIRED", "实例还有其他活动租约，请先处理", 409)
            patch = {
                "state": "deleted", "runtime_deleted": False, "remote_deleted": False,
                "remote_delete_unconfirmed": True, "remote_delete_source": "local_writeoff_auth_lost",
                "auth_loss_acknowledged_at": now, "current_job_id": None,
            }
            row.current_job_id = None
            for item in [row, *leases]:
                patch_row(item, patch)
            return repo._row(row)
