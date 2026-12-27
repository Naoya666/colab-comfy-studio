"""Owner-scoped v0.2 Google account directory API.

This module intentionally contains no OAuth callback trust logic: the callback
uses the persisted state record in :mod:`app.gpu.google`.  These routes only
select an already authenticated owner and an account owned by that owner.
"""

from __future__ import annotations

from typing import Callable

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from .common import APIError, current_user, envelope, ok
from .gpu.accounts import AccountService
from .gpu.google import GoogleError, GoogleOAuthError
from .gpu.repository import Repository

router = APIRouter(prefix="/api/gpu/accounts", tags=["gpu-accounts"])

# Kept as a named dependency so offline contract tests can override auth without
# importing the application composition root.
get_current_user_for_tests = current_user


def _repo(request: Request):
    candidate = getattr(request.app.state, "repo", None)
    if candidate is not None:
        return candidate
    store = getattr(request.app.state, "store", None)
    if store is None:
        raise APIError("ACCOUNT_SERVICE_UNAVAILABLE", "账号存储尚未接入", 503, True)
    # Test doubles expose the Repository CRUD surface directly.  The production
    # Store needs the GPU Repository adapter so account rows use the v0.2 schema.
    if hasattr(store, "engine") and hasattr(store, "db_lock"):
        return Repository(store)
    return store


def _service(request: Request, user: dict) -> AccountService:
    return AccountService(_repo(request), user["id"])


def _idempotency(request: Request) -> str:
    key = request.headers.get("Idempotency-Key", "").strip()
    if not key or len(key) > 200:
        raise APIError("IDEMPOTENCY_REQUIRED", "写操作必须提供固定幂等键，重试沿用原值", 422)
    return key


def _error_response(request: Request, exc: APIError) -> JSONResponse:
    return JSONResponse(
        envelope(
            error={"code": exc.code, "message": exc.message, "retryable": exc.retryable, **({"detail": exc.detail} if exc.detail else {})},
            request_id=getattr(getattr(request, "state", None), "request_id", None),
        ),
        status_code=exc.status,
    )


def _invoke(request: Request, action: Callable):
    """Keep this router usable in bare FastAPI contract tests as well as main."""
    try:
        return action()
    except APIError as exc:
        return _error_response(request, exc)
    except GoogleOAuthError as exc:
        return _error_response(
            request,
            APIError(
                getattr(exc, "error_code", None) or "GOOGLE_OAUTH_ERROR",
                str(exc),
                getattr(exc, "status_code", None) or 422,
                detail=getattr(exc, "detail", None),
            ),
        )
    except GoogleError as exc:
        return _error_response(request, APIError("GOOGLE_ACCOUNT_ERROR", str(exc), 503, True))


@router.get("")
def list_accounts(request: Request, user=Depends(get_current_user_for_tests)):
    return _invoke(request, lambda: ok(_service(request, user).list(), request))


@router.post("", status_code=201)
def create_account(
    body: dict,
    request: Request,
    user=Depends(get_current_user_for_tests),
):
    def action():
        key = _idempotency(request)
        return ok(_service(request, user).create(body, key), request, 201)

    return _invoke(request, action)


@router.patch("/{account_id}")
def update_account(
    account_id: str,
    body: dict,
    request: Request,
    user=Depends(get_current_user_for_tests),
):
    def action():
        key = _idempotency(request)
        return ok(_service(request, user).update(account_id, body, key), request)

    return _invoke(request, action)


@router.post("/{account_id}/auth/colab-cli/start")
def start_account_colab_cli_auth(
    account_id: str,
    body: dict | None = None,
    request: Request = None,
    user=Depends(get_current_user_for_tests),
):
    def action():
        key = _idempotency(request)
        if body is not None and not isinstance(body, dict):
            raise APIError("VALIDATION_ERROR", "授权参数必须是对象", 422)
        service = _service(request, user)
        account = service.require(account_id)
        if account.get("archived") or (account.get("enabled", True) is False and not account.get("archived_at")):
            raise APIError("ACCOUNT_DISABLED", "该账号已停用，不能发起授权", 409)
        operation_body = {"account_id": account_id, "purpose": "colab", "auth_channel": "colab_cli"}
        previous = service._operation(key, operation_body)
        if previous is not None:
            return ok(previous, request)
        google = service_google(request, user["id"], account_id)
        try:
            result = google.start_colab_cli()
        finally:
            google.close()
        return ok(service._save_operation(key, operation_body, result, operation="colab_cli_start"), request)

    return _invoke(request, action)


@router.post("/{account_id}/auth/colab-cli/complete")
def complete_account_colab_cli_auth(
    account_id: str,
    body: dict,
    request: Request = None,
    user=Depends(get_current_user_for_tests),
):
    def action():
        key = _idempotency(request)
        if not isinstance(body, dict):
            raise APIError("VALIDATION_ERROR", "授权参数必须是对象", 422)
        state = body.get("state")
        code = body.get("code")
        if not isinstance(state, str) or not state.strip():
            raise APIError("VALIDATION_ERROR", "缺少授权会话标识 state", 422)
        if not isinstance(code, str) or not code.strip():
            raise APIError("VALIDATION_ERROR", "请粘贴 Google 页面显示的授权码", 422)
        service = _service(request, user)
        account = service.require(account_id)
        if account.get("archived") or (account.get("enabled", True) is False and not account.get("archived_at")):
            raise APIError("ACCOUNT_DISABLED", "该账号已停用，不能完成授权", 409)
        operation_body = {
            "account_id": account_id,
            "purpose": "colab",
            "auth_channel": "colab_cli",
            "state": state.strip(),
            "code_hash": service._hash(code.strip()),
        }
        previous = service._operation(key, operation_body)
        if previous is not None:
            return ok(previous, request)
        google = service_google(request, user["id"], account_id)
        try:
            result = google.complete_colab_cli(code=code, state=state.strip())
        finally:
            google.close()
        probe = probe_colab_cli_account(request, user["id"], account_id)
        payload = {
            "account_id": account_id,
            "purpose": result["purpose"],
            "auth_channel": result["auth_channel"],
            "connected": result["connected"],
            **probe,
        }
        return ok(service._save_operation(key, operation_body, payload, operation="colab_cli_complete"), request)

    return _invoke(request, action)


@router.post("/{account_id}/auth/colab-cli/import")
def import_account_colab_cli_auth(
    account_id: str,
    body: dict,
    request: Request = None,
    user=Depends(get_current_user_for_tests),
):
    def action():
        key = _idempotency(request)
        if not isinstance(body, dict) or not body:
            raise APIError("VALIDATION_ERROR", "导入参数必须是对象", 422)
        service = _service(request, user)
        account = service.require(account_id)
        if account.get("archived") or (account.get("enabled", True) is False and not account.get("archived_at")):
            raise APIError("ACCOUNT_DISABLED", "该账号已停用，不能导入授权", 409)
        operation_body = {
            "account_id": account_id,
            "purpose": "colab",
            "auth_channel": "colab_cli",
            "import_hash": service._hash(body),
        }
        previous = service._operation(key, operation_body)
        if previous is not None:
            return ok(previous, request)
        google = service_google(request, user["id"], account_id)
        try:
            result = google.import_colab_cli(body)
        finally:
            google.close()
        probe = probe_colab_cli_account(request, user["id"], account_id)
        payload = {
            "account_id": account_id,
            "purpose": result["purpose"],
            "auth_channel": result["auth_channel"],
            "connected": result["connected"],
            **probe,
        }
        return ok(service._save_operation(key, operation_body, payload, operation="colab_cli_import"), request)

    return _invoke(request, action)


@router.post("/{account_id}/auth/{purpose}/start")
def start_account_auth(
    account_id: str,
    purpose: str,
    body: dict | None = None,
    request: Request = None,
    user=Depends(get_current_user_for_tests),
):
    def action():
        if purpose == "colab":
            raise APIError(
                "COLAB_WEB_OAUTH_PURPOSE_MOVED",
                "Colab CLI 基础底座授权请走 /auth/colab-cli/start；官方 REST API 通道请走 /auth/colab_rest/start",
                422,
            )
        if purpose not in {"colab_rest", "drive"}:
            raise APIError("GOOGLE_PURPOSE_INVALID", "授权用途只能是 colab_rest 或 drive", 422)
        key = _idempotency(request)
        body_value = body or {}
        if not isinstance(body_value, dict):
            raise APIError("VALIDATION_ERROR", "授权参数必须是对象", 422)
        requested = body_value.get("purpose")
        if requested is not None and requested != purpose:
            raise APIError("GOOGLE_PURPOSE_INVALID", "请求用途与路径不一致", 422)
        service = _service(request, user)
        account = service.require(account_id)
        if account.get("archived") or (account.get("enabled", True) is False and not account.get("archived_at")):
            raise APIError("ACCOUNT_DISABLED", "该账号已停用，不能发起授权", 409)
        operation_body = {"account_id": account_id, "purpose": purpose}
        previous = service._operation(key, operation_body)
        if previous is not None:
            return ok(previous, request)
        google = service_google(request, user["id"], account_id)
        try:
            result = google.start(purpose)
        finally:
            close = getattr(google, "close", None)
            if callable(close):
                close()
        return ok(service._save_operation(key, operation_body, result, operation="oauth_start"), request)

    return _invoke(request, action)


@router.post("/{account_id}/auth/{purpose}/complete")
def complete_account_auth(
    account_id: str,
    purpose: str,
    body: dict,
    request: Request = None,
    user=Depends(get_current_user_for_tests),
):
    def action():
        if purpose == "colab":
            raise APIError(
                "COLAB_WEB_OAUTH_PURPOSE_MOVED",
                "Colab CLI 基础底座授权请走 /auth/colab-cli/complete；官方 REST API 通道请走 /auth/colab_rest/complete",
                422,
            )
        if purpose not in {"colab_rest", "drive"}:
            raise APIError("GOOGLE_PURPOSE_INVALID", "授权用途只能是 colab_rest 或 drive", 422)
        key = _idempotency(request)
        if not isinstance(body, dict):
            raise APIError("VALIDATION_ERROR", "授权参数必须是对象", 422)
        requested = body.get("purpose")
        if requested is not None and requested != purpose:
            raise APIError("GOOGLE_PURPOSE_INVALID", "请求用途与路径不一致", 422)
        callback_url = body.get("callback_url")
        code = body.get("code")
        state = body.get("state")
        if callback_url is not None and not isinstance(callback_url, str):
            raise APIError("VALIDATION_ERROR", "回调链接必须是字符串", 422)
        if code is not None and not isinstance(code, str):
            raise APIError("VALIDATION_ERROR", "授权码必须是字符串", 422)
        if state is not None and not isinstance(state, str):
            raise APIError("VALIDATION_ERROR", "授权会话标识 state 必须是字符串", 422)
        cleaned_callback = (callback_url or "").strip()
        cleaned_code = (code or "").strip()
        cleaned_state = (state or "").strip()
        if not cleaned_callback and not cleaned_code:
            raise APIError("VALIDATION_ERROR", "请粘贴跳转后的完整回调链接或授权码", 422)
        service = _service(request, user)
        account = service.require(account_id)
        if account.get("archived") or (account.get("enabled", True) is False and not account.get("archived_at")):
            raise APIError("ACCOUNT_DISABLED", "该账号已停用，不能完成授权", 409)
        operation_body = {
            "account_id": account_id,
            "purpose": purpose,
            "auth_channel": "web_oauth",
            "state": cleaned_state or None,
            "input_hash": service._hash(cleaned_callback or cleaned_code),
        }
        previous = service._operation(key, operation_body)
        if previous is not None:
            return ok(previous, request)
        google = service_google(request, user["id"], account_id)
        try:
            result = google.complete_web_oauth(
                purpose,
                callback_url=cleaned_callback or None,
                code=cleaned_code or None,
                state=cleaned_state or None,
            )
            probe: dict = {}
            if purpose == "colab_rest" and result.get("connected"):
                probe = probe_colab_rest_account(request, user["id"], account_id, google=google)
        finally:
            close = getattr(google, "close", None)
            if callable(close):
                close()
        payload = {
            "account_id": account_id,
            "purpose": result["purpose"],
            "auth_channel": result.get("auth_channel") or "web_oauth",
            "connected": result["connected"],
            **({"message": result["message"]} if result.get("message") else {}),
            **probe,
        }
        return ok(service._save_operation(key, operation_body, payload, operation="oauth_complete"), request)

    return _invoke(request, action)


def probe_colab_cli_account(request: Request, owner_id: str, account_id: str) -> dict:
    """Best-effort read-only CCU & eligible GPU probe after CLI authorization."""
    from .gpu import ccu

    if not ccu.sampling_enabled():
        return {"balance": None, "eligible_gpus": [], "probe_error": None}
    repo = _repo(request)
    provider = None
    try:
        from .gpu.colab import GoogleColabProvider

        provider = GoogleColabProvider(repo, owner_id, account_id=account_id, timeout=8.0)
        info = provider.subscription()
        normalized = ccu.normalize_subscription(info)
        if normalized.get("balance") is not None and hasattr(repo, "store"):
            try:
                ccu.sample_and_record(
                    repo,
                    owner_id,
                    account_id,
                    "cli_auth",
                    sampler=lambda *_: normalized,
                )
            except Exception:
                pass
        raw_eligible_gpus = info.get("eligibleGpus")
        if isinstance(raw_eligible_gpus, list) and hasattr(repo, "update"):
            gpus = [str(g).strip().upper() for g in raw_eligible_gpus if isinstance(g, str) and g.strip()]
            try:
                import time

                repo.update(
                    "accounts",
                    account_id,
                    {"eligible_gpus": list(dict.fromkeys(gpus)), "eligible_gpus_checked_at": time.time()},
                    owner_id,
                )
            except Exception:
                pass
        else:
            gpus = []
        return {
            "balance": normalized.get("balance"),
            "eligible_gpus": list(dict.fromkeys(gpus)),
            "probe_error": None,
        }
    except Exception:
        return {
            "balance": None,
            "eligible_gpus": [],
            "probe_error": "凭据已保存，但实时余额探测暂未响应（可稍后在算力页检查）",
        }
    finally:
        if provider is not None:
            try:
                provider.close()
            except Exception:
                pass


def probe_colab_rest_account(request: Request, owner_id: str, account_id: str, *, google=None) -> dict:
    """Read-only probe for official Colab REST API (GET subscription + GET runtimespecs, zero quota cost)."""
    own_google = google is None
    svc = google if google is not None else service_google(request, owner_id, account_id)
    try:
        result = svc.probe_colab_rest()
        return {
            "probe_ok": bool(result.get("ok")),
            "subscription_tier": result.get("subscription_tier"),
            "eligible_gpus": list(result.get("eligible_gpus") or []),
            "probe_error": result.get("probe_error"),
            **({"error_code": result["error_code"]} if result.get("error_code") else {}),
            **({"activation_url": result["activation_url"]} if result.get("activation_url") else {}),
        }
    except GoogleError as exc:
        return {
            "probe_ok": False,
            "subscription_tier": None,
            "eligible_gpus": [],
            "probe_error": str(exc),
            "error_code": getattr(exc, "error_code", None) or getattr(exc, "oauth_error", None) or "COLAB_REST_PROBE_FAILED",
        }
    except Exception:
        return {
            "probe_ok": False,
            "subscription_tier": None,
            "eligible_gpus": [],
            "probe_error": "凭据已保存，但官方 REST API 只读探测暂未响应（可稍后点击检测连接）",
        }
    finally:
        if own_google:
            close = getattr(svc, "close", None)
            if callable(close):
                close()


def service_google(request: Request, owner_id: str, account_id: str):
    # Imported lazily to keep importing the route free of network/client setup.
    from .gpu.google import GoogleService

    return GoogleService(_repo(request), owner_id, account_id=account_id)


@router.post("/{account_id}/auth/disconnect")
def disconnect_account_auth(
    account_id: str,
    body: dict | None = None,
    request: Request = None,
    user=Depends(get_current_user_for_tests),
):
    def action():
        key = request.headers.get("Idempotency-Key")
        service = _service(request, user)
        google = service_google(request, user["id"], account_id)
        try:
            result = service.disconnect_purpose(account_id, body or {}, key, google_factory=lambda: google)
        finally:
            close = getattr(google, "close", None)
            if callable(close):
                close()
        return ok(result, request)

    return _invoke(request, action)


@router.post("/{account_id}/disconnect", status_code=202)
def disconnect_account(
    account_id: str,
    body: dict | None = None,
    request: Request = None,
    user=Depends(get_current_user_for_tests),
):
    def action():
        key = _idempotency(request)
        return ok(_service(request, user).disconnect(account_id, key, body or {}), request, 202)

    return _invoke(request, action)


@router.delete("/{account_id}")
def delete_account(
    account_id: str,
    revoke_remote: bool = True,
    request: Request = None,
    user=Depends(get_current_user_for_tests),
):
    def action():
        key = _idempotency(request)
        return ok(_service(request, user).delete(account_id, key, revoke_remote=revoke_remote), request)

    return _invoke(request, action)


@router.get("/{account_id}/runtimes")
def account_runtimes(account_id: str, request: Request, user=Depends(get_current_user_for_tests)):
    return _invoke(request, lambda: ok(_service(request, user).runtimes(account_id), request))


__all__ = ["router", "get_current_user_for_tests"]



@router.get("/{account_id}/bindings")
def account_bindings(account_id: str, request: Request, user=Depends(get_current_user_for_tests)):
    from .gpu.account_lifecycle import bindings

    return _invoke(request, lambda: ok(bindings(_service(request, user), account_id), request))


def _lifecycle(account_id, action, body, request, user):
    from .gpu.account_lifecycle import change

    def run():
        key = _idempotency(request) if action == "replace" else request.headers.get("Idempotency-Key")
        return ok(change(_service(request, user), account_id, action, body or {}, key), request)

    return _invoke(request, run)


@router.post("/{account_id}/archive")
def archive_account(account_id: str, request: Request, body: dict | None = None, user=Depends(get_current_user_for_tests)):
    return _lifecycle(account_id, "archive", body, request, user)


@router.post("/{account_id}/unarchive")
def unarchive_account(account_id: str, request: Request, body: dict | None = None, user=Depends(get_current_user_for_tests)):
    return _lifecycle(account_id, "unarchive", body, request, user)


@router.post("/{account_id}/replace")
def replace_account(account_id: str, request: Request, body: dict, user=Depends(get_current_user_for_tests)):
    return _lifecycle(account_id, "replace", body, request, user)


@router.post("/{account_id}/auth/check")
def check_account_auth(account_id: str, request: Request, body: dict | None = None, user=Depends(get_current_user_for_tests)):
    import time

    from .gpu import ccu
    from .gpu.drive import DriveStorage

    def run():
        service = _service(request, user)
        account = service.require(account_id)
        if account.get("archived"):
            raise APIError("ACCOUNT_ARCHIVED", "请先取消归档再检测授权", 409)
        purpose = (body or {}).get("purpose", "all")
        if purpose not in ("all", "colab", "colab_rest", "drive"):
            raise APIError("GOOGLE_PURPOSE_INVALID", "检测用途只能是 all、colab、colab_rest 或 drive", 422)
        owner = user["id"]
        google = service_google(request, owner, account_id)
        setting_key = f"google-auth-check:{owner}:{account_id}"
        now = time.time()
        with ccu.transaction(service.repo, owner) as session:
            previous = ccu.setting(session, setting_key)
            if now < float(previous.get("next_check_at") or 0):
                raise APIError("ACCOUNT_AUTH_CHECK_COOLDOWN", "请等待 10 秒后再检测连接", 429, True)
            ccu.setting(session, setting_key, {"next_check_at": now + 10}, owner)
        summary = {}
        items = ("colab", "colab_rest", "drive") if purpose == "all" else (purpose,)
        for item in items:
            if not google._credential(item):
                summary[item] = {"ok": False, "auth_state": "not_connected"}
                continue
            balance = None
            error_code = None
            rest_probe: dict = {}
            try:
                google.access_token(item, refresh_mode="manual_probe")
                if item == "colab":
                    sample = ccu.sample_and_record(service.repo, owner, account_id, "auth_check",
                                                   sampler=ccu.sample_account_balance)
                    balance = sample.get("balance") if sample else None
                    if not sample:
                        error_code = "COLAB_PROBE_FAILED"
                elif item == "colab_rest":
                    rest_probe = probe_colab_rest_account(request, owner, account_id, google=google)
                    if not rest_probe.get("probe_ok"):
                        error_code = rest_probe.get("error_code") or "COLAB_REST_PROBE_FAILED"
                else:
                    # This endpoint probes the account's own credential even when it delegates Drive.
                    drive = DriveStorage({"id": "auth-check", "owner_id": owner}, service.repo,
                                         account_id=account_id, client=google.client, google=google, max_retries=1)
                    response = drive._request("GET", drive.base_url + "/about", params={"fields": "user"})
                    drive._ensure_ok(response, "连接检测")
            except GoogleError as exc:
                error_code = getattr(exc, "error_code", None) or getattr(exc, "oauth_error", None) or "GOOGLE_PROBE_FAILED"
            state = google.status()[item]
            entry = {
                "ok": state["connected"] and error_code is None,
                "auth_state": state["auth_state"], "auth_subreason": state["auth_subreason"],
                "error_code": state["auth_error_code"] or error_code,
                **({"balance": balance} if item == "colab" else {}),
            }
            if item == "colab_rest" and rest_probe:
                entry.update({
                    "subscription_tier": rest_probe.get("subscription_tier"),
                    "eligible_gpus": rest_probe.get("eligible_gpus", []),
                    **({"activation_url": rest_probe["activation_url"]} if rest_probe.get("activation_url") else {}),
                    **({"probe_error": rest_probe["probe_error"]} if rest_probe.get("probe_error") else {}),
                })
            summary[item] = entry
        latest = service._public(service.require(account_id))
        return ok({
            "account": latest,
            "checks": summary,
            "colab_ok": summary.get("colab", {}).get("ok"),
            "colab_rest_ok": summary.get("colab_rest", {}).get("ok"),
            "drive_ok": summary.get("drive", {}).get("ok"),
            "balance": summary.get("colab", {}).get("balance"),
        }, request)

    return _invoke(request, run)
