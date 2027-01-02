"""Google OAuth 2.0 credentials for the independent Colab GPU Studio API.

The adapter deliberately stores only encrypted token values.  OAuth callback
state is also persisted as a short-lived credential record so a callback can
resolve its owner without trusting a browser cookie or a caller supplied owner.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import secrets
import threading
import time
from contextlib import contextmanager
from importlib import resources
from typing import Any, Literal
from urllib.parse import parse_qs, urlencode, urlparse

import httpx

from app.config import settings
from app.security import decrypt_secret, encrypt_secret

from .account_health import SCOPES, UNHEALTHY, credential_state, scope_sufficient
from .credential_lifecycle import (
    backfill_credential_identity,
    health_patch,
    invalidate_drive_caches,
    mark_credentials_reauth_required,
    save_authorization,
)

log = logging.getLogger(__name__)

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"
COLAB_REST_BASE_URL = "https://colaboratory.googleapis.com"
COLAB_CLI_CLIENT_ID_PREFIX = "764086051850-"
COLAB_CLI_REDIRECT_URI = "https://sdk.cloud.google.com/applicationdefaultauthcode.html"
COLAB_CLI_SCOPES = (
    "openid",
    "https://www.googleapis.com/auth/userinfo.profile",
    "https://www.googleapis.com/auth/userinfo.email",
    "https://www.googleapis.com/auth/colaboratory",
)
COLAB_REST_SCOPES = (
    "openid",
    "email",
    "https://www.googleapis.com/auth/colaboratory",
)
COLAB_CLI_STATE_TTL_SECONDS = 1800
_GCP_PROJECT_NUMBER_RE = re.compile(r"^([0-9]{3,32})-[A-Za-z0-9_-]+\.apps\.googleusercontent\.com$")
_SAFE_ACTIVATION_URL_PREFIXES = (
    "https://console.developers.google.com/",
    "https://console.cloud.google.com/",
)


class GoogleError(RuntimeError):
    """Safe adapter error; upstream bodies are never included."""


class GoogleConfigurationError(GoogleError):
    pass


class GoogleOAuthError(GoogleError):
    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int = 422,
        detail: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.error_code = error_code
        self.status_code = status_code
        self.detail = detail


class GoogleAuthStateError(GoogleOAuthError):
    def __init__(self, credential, purpose, account_id, *, http_status=None):
        super().__init__(credential.get("auth_error_message") or "Google 权限不足，请重新授权")
        self.auth_state, self.auth_subreason = credential_state(purpose, credential)
        self.oauth_error = credential.get("auth_error_code")
        self.oauth_error_subtype = credential.get("auth_error_subtype")
        self.http_status = http_status
        self.purpose = purpose
        self.account_id = account_id


class GoogleCredentialRevokedError(GoogleAuthStateError):
    pass


class GoogleOAuthClientMisconfiguredError(GoogleAuthStateError):
    pass


class GoogleTransientRefreshError(GoogleOAuthError):
    def __init__(self, message="Google OAuth 刷新暂时失败，请稍后重试", *, http_status=None):
        super().__init__(message)
        self.http_status = http_status


RefreshMode = Literal["normal", "recover_401", "manual_probe"]
_PURPOSES = SCOPES
_OAUTH_CODE = re.compile(r"[a-z0-9_]{1,64}")
_AUTH_MESSAGES = {
    "token_expired_or_revoked": "Google 授权已过期或被撤销，请重新授权或更换账号",
    "reauth_policy_expired": "Google 会话策略到期，请重新登录授权",
    "scope_insufficient": "Google 权限不足，请重新授权",
    "oauth_client_misconfigured": "OAuth 客户端配置异常，请检查配置后检测连接",
    "identity_mismatch": "Colab CLI 底座已更换 Google 账号，请重新绑定同一 Google 账号的官方 REST API 授权",
    "project_scope_revoked": "同 GCP OAuth 项目下的其他授权已执行远端撤销，请重新授权",
}


def extract_gcp_project_number(client_id: str | None) -> str | None:
    if not isinstance(client_id, str):
        return None
    cleaned = client_id.strip()
    if not cleaned:
        return None
    match = _GCP_PROJECT_NUMBER_RE.fullmatch(cleaned)
    return match.group(1) if match else None


def extract_gcp_project_key(client_id: str | None) -> str | None:
    if not isinstance(client_id, str):
        return None
    cleaned = client_id.strip()
    if not cleaned:
        return None
    number = extract_gcp_project_number(cleaned)
    if number:
        return number
    return hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:16]


def mask_google_email(email: str | None) -> str | None:
    if not isinstance(email, str):
        return None
    cleaned = email.strip()
    if "@" not in cleaned or len(cleaned) > 320:
        return None
    local, domain = cleaned.split("@", 1)
    if not local or not domain:
        return None
    if len(local) == 1:
        masked_local = "*"
    elif len(local) == 2:
        masked_local = f"{local[0]}*"
    elif len(local) <= 4:
        masked_local = f"{local[0]}***{local[-1]}"
    else:
        masked_local = f"{local[:2]}***{local[-1]}"
    return f"{masked_local}@{domain}"


def parse_service_disabled_error(response: httpx.Response) -> dict[str, Any] | None:
    if getattr(response, "status_code", None) != 403:
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    err = body.get("error")
    if not isinstance(err, dict):
        return None
    details = err.get("details")
    if not isinstance(details, list):
        return None
    disabled_found = False
    activation_url: str | None = None
    service_name: str | None = None
    help_url: str | None = None
    for item in details:
        if not isinstance(item, dict):
            continue
        if item.get("reason") == "SERVICE_DISABLED":
            disabled_found = True
            meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
            raw_url = meta.get("activationUrl")
            if isinstance(raw_url, str) and raw_url.strip().startswith(_SAFE_ACTIVATION_URL_PREFIXES):
                activation_url = raw_url.strip()
            raw_service = meta.get("service")
            if isinstance(raw_service, str) and raw_service.strip():
                service_name = raw_service.strip()[:128]
        links = item.get("links")
        if isinstance(links, list) and not help_url:
            for link in links:
                if isinstance(link, dict):
                    candidate = link.get("url")
                    if isinstance(candidate, str) and candidate.strip().startswith(_SAFE_ACTIVATION_URL_PREFIXES):
                        help_url = candidate.strip()
                        break
    if not disabled_found:
        return None
    return {
        "error_code": "COLAB_REST_API_DISABLED",
        "activation_url": activation_url or help_url,
        "service": service_name or "colaboratory.googleapis.com",
    }


def _parse_oauth_error(response):
    media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/json" and not media_type.endswith("+json"):
        return None, None
    try:
        body = response.json()
    except ValueError:
        return None, None
    if not isinstance(body, dict):
        return None, None

    def clean(value):
        return value if isinstance(value, str) and _OAUTH_CODE.fullmatch(value) else None

    return clean(body.get("error")), clean(body.get("error_subtype"))


def _refresh_failure(status, code, subtype):
    if status in {400, 401}:
        if code in {"invalid_client", "unauthorized_client", "deleted_client"}:
            return "client_misconfigured", "oauth_client_misconfigured"
        if code == "invalid_grant":
            return "reauth_required", "reauth_policy_expired" if subtype == "invalid_rapt" else "token_expired_or_revoked"
    if status == 403 and code in {"access_denied", "invalid_scope"}:
        return "reauth_required", "scope_insufficient"
    return None


@contextmanager
def web_oauth_guard(repo, owner):
    """Keep REST creation and new Web grants out of a project revoke's network round trip."""
    lock = getattr(getattr(repo, "store", repo), "upload_lock", None)
    if lock is None:
        yield
        return
    with lock(f"google-web-oauth:{owner}") as acquired:
        if not acquired:
            raise GoogleOAuthError("Google 授权正在变更，请稍后重试", error_code="GOOGLE_OAUTH_BUSY", status_code=409)
        yield


@contextmanager
def _acquire_refresh_lock(store, identity, timeout=10.0):
    with _REFRESH_FALLBACK_GUARD:
        lock = _REFRESH_FALLBACK_LOCKS.setdefault(identity, threading.Lock())
    deadline = time.monotonic() + timeout
    if not lock.acquire(timeout=timeout):
        raise GoogleTransientRefreshError("Google OAuth 刷新等待锁超时，请稍后重试")
    try:
        upload_lock = getattr(getattr(store, "store", None), "upload_lock", None)
        if upload_lock is None:
            yield
            return
        while True:
            with upload_lock(identity) as acquired:
                if acquired:
                    yield
                    return
            if time.monotonic() >= deadline:
                raise GoogleTransientRefreshError("Google OAuth 刷新等待锁超时，请稍后重试")
            time.sleep(0.05)
    finally:
        lock.release()


_STATE_CONSUME_LOCK = threading.Lock()
_REFRESH_FALLBACK_LOCKS: dict[str, threading.Lock] = {}
_REFRESH_FALLBACK_GUARD = threading.Lock()
_ORIGINAL_HTTPX_CLIENT = httpx.Client
_SHARED_CLIENT_LOCK = threading.Lock()
_SHARED_HTTPX_CLIENT: httpx.Client | None = None
_SHARED_HTTPX_CLIENT_KEY: tuple[str | None, str] | None = None
_CLI_AVAIL_CACHE: dict[tuple[str, str, str], bool] = {}
_TOKEN_CACHE_LOCK = threading.Lock()
_TOKEN_CACHE: dict[tuple[int, str, str | None, str], tuple[str, float, str, int]] = {}


def _shared_httpx_client() -> httpx.Client:
    from ..net_proxy import httpx_proxy_kwargs, proxy_cache_key

    global _SHARED_HTTPX_CLIENT, _SHARED_HTTPX_CLIENT_KEY
    key = proxy_cache_key("google")
    client = _SHARED_HTTPX_CLIENT
    if client is not None and not client.is_closed and _SHARED_HTTPX_CLIENT_KEY == key:
        return client
    with _SHARED_CLIENT_LOCK:
        if _SHARED_HTTPX_CLIENT is None or _SHARED_HTTPX_CLIENT.is_closed or _SHARED_HTTPX_CLIENT_KEY != key:
            limits = httpx.Limits(max_connections=32, max_keepalive_connections=16)
            _SHARED_HTTPX_CLIENT = httpx.Client(
                timeout=httpx.Timeout(10.0),
                follow_redirects=False,
                limits=limits,
                **httpx_proxy_kwargs("google", trust_env=True, limits=limits),
            )
            _SHARED_HTTPX_CLIENT_KEY = key
        return _SHARED_HTTPX_CLIENT


def _token_cache_allowed(clock) -> bool:
    return clock is _now and not os.getenv("PYTEST_CURRENT_TEST") and os.getenv("STUDIO_OFFLINE_TEST") != "1"


def invalidate_token_cache(store=None, owner_id: str | None = None, account_id: str | None = None, purpose: str | None = None) -> None:
    store_id = id(store) if store is not None else None
    with _TOKEN_CACHE_LOCK:
        for key in list(_TOKEN_CACHE):
            if (
                (store_id is None or key[0] == store_id)
                and (owner_id is None or key[1] == owner_id)
                and (account_id is None or key[2] == account_id)
                and (purpose is None or key[3] == purpose)
            ):
                _TOKEN_CACHE.pop(key, None)


def _safe_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _now() -> float:
    return time.time()


def _is_cli_credential(credential: dict | None) -> bool:
    if not isinstance(credential, dict):
        return False
    if credential.get("auth_channel") == "colab_cli":
        return True
    cid = str(credential.get("client_id") or "").strip()
    return cid.startswith(COLAB_CLI_CLIENT_ID_PREFIX)


def load_colab_cli_oauth_client() -> tuple[str, str, str]:
    """Load the public Colab CLI OAuth client dynamically without hardcoding secrets."""
    env_id = os.getenv("GPU_COLAB_CLI_CLIENT_ID", "").strip()
    env_secret = os.getenv("GPU_COLAB_CLI_CLIENT_SECRET", "").strip()
    env_redirect = os.getenv("GPU_COLAB_CLI_REDIRECT_URI", "").strip() or COLAB_CLI_REDIRECT_URI
    if env_id or env_secret:
        if not env_id or not env_secret:
            raise GoogleConfigurationError("GPU_COLAB_CLI_CLIENT_ID 与 GPU_COLAB_CLI_CLIENT_SECRET 必须同时配置")
        return env_id, env_secret, env_redirect
    try:
        config_text = resources.files("colab_cli").joinpath("oauth_config.json").read_text(encoding="utf-8")
        raw = json.loads(config_text)
        installed = raw.get("installed") if isinstance(raw, dict) else None
        client_id = str(installed.get("client_id") or "").strip() if isinstance(installed, dict) else ""
        client_secret = str(installed.get("client_secret") or "").strip() if isinstance(installed, dict) else ""
    except Exception as exc:
        raise GoogleConfigurationError(
            "当前运行环境未安装 google-colab-cli（需 Python 3.12+ 或官方 Docker 镜像），无法生成 Colab CLI 授权链接"
        ) from exc
    if not client_id or not client_secret:
        raise GoogleConfigurationError("google-colab-cli 内置 OAuth 配置无效")
    return client_id, client_secret, COLAB_CLI_REDIRECT_URI


def colab_cli_oauth_available() -> bool:
    key = (
        os.getenv("GPU_COLAB_CLI_CLIENT_ID", "").strip(),
        os.getenv("GPU_COLAB_CLI_CLIENT_SECRET", "").strip(),
        os.getenv("GPU_COLAB_CLI_REDIRECT_URI", "").strip(),
    )
    if key in _CLI_AVAIL_CACHE and not os.getenv("PYTEST_CURRENT_TEST"):
        return _CLI_AVAIL_CACHE[key]
    try:
        load_colab_cli_oauth_client()
        available = True
    except GoogleConfigurationError:
        available = False
    if not os.getenv("PYTEST_CURRENT_TEST"):
        _CLI_AVAIL_CACHE[key] = available
    return available


def _extract_authorization_code(raw: Any) -> str:
    if not isinstance(raw, str):
        raise GoogleOAuthError("Colab CLI 授权码格式无效，请粘贴完整的授权码")
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    if text.startswith(("http://", "https://")):
        query = parse_qs(urlparse(text).query)
        extracted = (query.get("code") or [""])[0].strip()
        text = extracted
    elif "code=" in text:
        query = parse_qs(text.lstrip("?"))
        extracted = (query.get("code") or [""])[0].strip()
        if extracted:
            text = extracted
    if not text or len(text) > 8192 or any(ch.isspace() for ch in text):
        raise GoogleOAuthError("Colab CLI 授权码格式无效，请粘贴完整的授权码")
    return text


def _extract_web_oauth_callback(raw: Any, *, fallback_state: str | None = None) -> tuple[str, str]:
    if not isinstance(raw, str):
        raise GoogleOAuthError("请粘贴跳转后的完整回调链接或有效授权码")
    text = raw.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    if not text:
        raise GoogleOAuthError("请粘贴跳转后的完整回调链接或有效授权码")

    parsed_state = ""
    if text.startswith(("http://", "https://")):
        query = parse_qs(urlparse(text).query)
        oauth_err = (query.get("error") or [""])[0].strip()
        if oauth_err:
            raise GoogleOAuthError(f"Google 授权未通过（{oauth_err[:64]}），请在授权页重新点击允许")
        code = (query.get("code") or [""])[0].strip()
        parsed_state = (query.get("state") or [""])[0].strip()
    elif "code=" in text or "error=" in text or "state=" in text:
        query = parse_qs(text.lstrip("?"))
        oauth_err = (query.get("error") or [""])[0].strip()
        if oauth_err:
            raise GoogleOAuthError(f"Google 授权未通过（{oauth_err[:64]}），请在授权页重新点击允许")
        code = (query.get("code") or [""])[0].strip()
        parsed_state = (query.get("state") or [""])[0].strip()
    else:
        code = text

    if not code or len(code) > 8192 or any(ch.isspace() for ch in code):
        raise GoogleOAuthError("未从粘贴内容中识别到有效的授权码 code，请确认复制了跳转后的完整回调地址")

    effective_state = parsed_state or (fallback_state.strip() if isinstance(fallback_state, str) else "")
    if not effective_state or len(effective_state) > 512 or any(ch.isspace() for ch in effective_state):
        raise GoogleOAuthError("缺少授权会话标识 state，请粘贴完整的回调链接或重新生成授权链接")
    return code, effective_state


class GoogleService:
    """Owner-bound Google OAuth service.

    ``store`` is the independent project's Repository and must expose the
    repository CRUD surface.  Credentials are records with ``owner_id`` and
    ``purpose``.  No access or refresh token is returned from any public method.
    """

    def __init__(
        self,
        store,
        owner_id: str | None,
        *,
        account_id: str | None = None,
        client: httpx.Client | None = None,
        clock=_now,
        state_ttl_seconds: int = 600,
        strict_physical: bool = False,
    ):
        self.store = store
        self.owner_id = owner_id
        # None is the legacy single-account slot. Explicit account ids never
        # fall back to that slot or to another account.
        if strict_physical and (not isinstance(account_id, str) or not account_id.strip()):
            raise GoogleOAuthError("物理 Drive 访问必须指定有效的本地账号 ID")
        self.account_id = account_id.strip() if strict_physical and isinstance(account_id, str) else account_id
        self.strict_physical = bool(strict_physical)
        self._client = client
        self._owns_client = False
        self.clock = clock
        self.state_ttl_seconds = state_ttl_seconds

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            if httpx.Client is _ORIGINAL_HTTPX_CLIENT:
                self._client = _shared_httpx_client()
                self._owns_client = False
            else:
                from ..net_proxy import httpx_proxy_kwargs

                self._client = httpx.Client(
                    timeout=httpx.Timeout(10.0),
                    follow_redirects=False,
                    **httpx_proxy_kwargs("google", trust_env=True),
                )
                self._owns_client = True
        return self._client

    @client.setter
    def client(self, value: httpx.Client | None) -> None:
        self._client = value
        self._owns_client = False

    @staticmethod
    def callback_uri() -> str:
        return str(getattr(settings, "site_url", "")).rstrip("/") + "/api/gpu/auth/google/callback"

    def _account_matches(self, row: dict, account_id: str | None = None) -> bool:
        account = self.account_id if account_id is None else account_id
        row_account = row.get("account_id")
        if self.strict_physical:
            return isinstance(account, str) and bool(account) and row_account == account
        owner = row.get("owner_id") or self.owner_id
        legacy_default = owner and self._legacy_default_id(owner)
        if account is None:
            return row_account in (None, "", legacy_default)
        if row_account == account:
            return True
        # The deterministic migrated default account is the same identity as
        # the old unscoped slot.  Other explicit accounts never use it.
        return account == legacy_default and row_account in (None, "")

    def _legacy_default_config(self, row: dict, owner_id: str) -> bool:
        """Return whether a migrated default app may be shared owner-wide.

        The migration temporarily attached the old owner-level OAuth app to the
        deterministic legacy account.  That row is safe to reuse for a newly
        created account only when the account directory marks that identity as
        the trusted legacy default.  A normal account-specific OAuth app never
        becomes owner-wide through this path.
        """
        default_id = self._legacy_default_id(owner_id)
        if row.get("account_id") != default_id:
            return False
        from app.oauth_config_routes import config_id

        if row.get("id") == config_id(owner_id, default_id):
            return False  # Newly saved dedicated apps are never legacy-shared.
        default = self.store.get("accounts", default_id, owner_id)
        return bool(default and (default.get("legacy_default") is True or default.get("legacy_trusted") is True))

    def _client_config(
        self, owner_id: str | None = None, account_id: str | None = None, *, credentials: list[dict] | None = None
    ) -> dict | None:
        owner = self.owner_id if owner_id is None else owner_id
        if not owner:
            return None
        source_rows = credentials if credentials is not None else self._list("credentials", owner)
        rows = [
            row for row in source_rows
            if row.get("provider") == "google"
            and row.get("purpose") == "oauth_client_config"
            and not row.get("revoked")
        ]
        # Web setup saves an owner-wide OAuth application, not an account token.
        # Prefer an account-specific application, then the same owner's shared
        # application. Never borrow another account's app or another owner's app.
        candidates = rows
        exact = [row for row in candidates if account_id is not None and row.get("account_id") == account_id]
        scoped = exact or [row for row in candidates if row.get("account_id") in (None, "")]
        if scoped:
            from app.oauth_config_routes import config_id

            canonical = config_id(owner, account_id) if account_id is not None else config_id(owner)
            rows = sorted(scoped, key=lambda row: row.get("id") != canonical)
        elif account_id is not None:
            # First preserve the original owner-wide application config. If
            # migration attached that same app to the trusted legacy default,
            # permit that exact compatibility case as the final fallback.
            rows = [row for row in rows if row.get("account_id") in (None, "")]
            if not rows:
                # Never borrow a regular account's app or any account's bearer
                # token through this compatibility path.
                rows = [row for row in candidates if self._legacy_default_config(row, owner)]
        else:
            rows = [row for row in candidates if self._legacy_default_config(row, owner)]
        if not rows:
            return None
        row = rows[0]
        try:
            secret = decrypt_secret(row["encrypted_client_secret"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GoogleConfigurationError("Google OAuth配置不可用") from exc
        return {"client_id": str(row.get("client_id", "")).strip(), "client_secret": secret, "id": row.get("id")}

    @staticmethod
    def _legacy_default_id(owner_id: str) -> str:
        from .accounts import AccountService

        return AccountService.default_account_id(owner_id)

    def _config(
        self, owner_id: str | None = None, account_id: str | None = None, *, credentials: list[dict] | None = None
    ) -> tuple[str, str, str]:
        effective_owner = self.owner_id if owner_id is None else owner_id
        effective_account = self.account_id if account_id is None else account_id
        database = self._client_config(effective_owner, effective_account, credentials=credentials)
        if database:
            client_id, client_secret = database["client_id"], database["client_secret"]
        else:
            client_id = os.getenv("GPU_GOOGLE_CLIENT_ID", "").strip()
            client_secret = (
                os.getenv("GPU_GOOGLE_SECRET") or os.getenv("GPU_GOOGLE_CLIENT_SECRET") or ""
            ).strip()
        redirect = self.callback_uri()
        if not client_id or not client_secret or not redirect:
            raise GoogleConfigurationError("Google OAuth未配置，真实GPU能力已关闭")
        if not redirect.startswith("https://") and str(getattr(settings, "environment", "development")).lower() in {
            "prod",
            "production",
        }:
            raise GoogleConfigurationError("生产环境Google OAuth回调必须使用HTTPS")
        return client_id, client_secret, redirect

    def _list(self, kind: str, owner_id: str | None = None) -> list[dict]:
        return self.store.list(kind, owner_id)

    def _create(self, kind: str, owner_id: str, data: dict) -> dict:
        return self.store.create(kind, owner_id, data)

    def _update(self, kind: str, record_id: str, patch: dict, owner_id: str | None = None) -> dict:
        return self.store.update(kind, record_id, patch, owner_id)


    def _credential(
        self,
        purpose: str,
        owner_id: str | None = None,
        account_id: str | None = None,
        *,
        credentials: list[dict] | None = None,
    ) -> dict | None:
        owner = self.owner_id if owner_id is None else owner_id
        if not owner:
            return None
        source_rows = credentials if credentials is not None else self._list("credentials", owner)
        rows = [
            r
            for r in source_rows
            if r.get("purpose") == purpose
            and r.get("provider", "google") == "google"
            and not r.get("revoked")
            and self._account_matches(r, account_id)
        ]
        return rows[0] if rows else None

    def status(self, *, credentials: list[dict] | None = None) -> dict:
        creds = credentials if credentials is not None else (self._list("credentials", self.owner_id) if self.owner_id else [])
        configured = all(self._config_value(credentials=creds))
        cli_available = colab_cli_oauth_available()
        result: dict[str, dict[str, Any]] = {}
        for purpose in _PURPOSES:
            credential = self._credential(purpose, account_id=self.account_id, credentials=creds)
            state, subreason = credential_state(purpose, credential)
            connected = state == "healthy"
            cred_configured = bool(
                credential
                and str(credential.get("client_id", "")).strip()
                and credential.get("encrypted_client_secret")
            )
            auth_channel = (
                ("colab_cli" if _is_cli_credential(credential) else "web_oauth")
                if credential
                else None
            )
            entry: dict[str, Any] = {
                "connected": connected,
                "configured": configured or cred_configured,
                "expires_at": credential.get("expires_at") if credential else None,
                "auth_channel": auth_channel,
                "auth_state": state,
                "auth_subreason": subreason,
                "auth_error_code": credential.get("auth_error_code") if credential else None,
                "auth_checked_at": credential.get("auth_checked_at") if credential else None,
                "error_code": credential.get("auth_error_code") if credential else None,
                "error_subtype": credential.get("auth_error_subtype") if credential else None,
                "failed_at": credential.get("auth_failed_at") if credential else None,
                "checked_at": credential.get("auth_checked_at") if credential else None,
            }
            if purpose == "colab":
                entry["cli_available"] = cli_available
                entry["legacy_web_oauth"] = bool(credential and not _is_cli_credential(credential))
                entry["identity_bound"] = bool(credential and str(credential.get("google_sub") or "").strip())
                if credential and credential.get("google_email"):
                    entry["google_email"] = credential.get("google_email")
            elif purpose == "colab_rest":
                entry["identity_bound"] = bool(credential and str(credential.get("google_sub") or "").strip())
                if credential and credential.get("google_email"):
                    entry["google_email"] = credential.get("google_email")
                if credential and credential.get("gcp_project_number"):
                    entry["gcp_project_number"] = credential.get("gcp_project_number")
                if credential and credential.get("gcp_project_key"):
                    entry["gcp_project_key"] = credential.get("gcp_project_key")
            if state in UNHEALTHY:
                entry["message"] = _AUTH_MESSAGES.get(subreason, "Google 授权不可用，请重新授权")
            result[purpose] = entry
        return result

    @staticmethod
    def _scope_sufficient(purpose: str, scope: Any) -> bool:
        return scope_sufficient(purpose, scope)

    def _config_value(self, *, credentials: list[dict] | None = None) -> tuple[str, str, str]:
        try:
            return self._config(self.owner_id, self.account_id, credentials=credentials)
        except GoogleConfigurationError:
            return "", "", self.callback_uri()

    def invalidate_oauth_states(self, owner_id: str | None = None, *, account_id: str | None = None) -> None:
        owner = self.owner_id if owner_id is None else owner_id
        if not owner:
            return
        for row in self._list("credentials", owner):
            if account_id is not None and not self._account_matches(row, account_id):
                continue
            if row.get("purpose") == "_oauth_state" and not row.get("used_at"):
                self._update("credentials", row["id"], {"used_at": self.clock()}, owner)

    def _fetch_google_identity(self, access_token: str) -> tuple[str, str | None]:
        """Fetch authoritative immutable google_sub (and masked display email) via Google OIDC userinfo."""
        try:
            response = self._token_get(
                USERINFO_URL,
                headers={"Authorization": f"Bearer {access_token}", "Accept": "application/json"},
            )
        except httpx.HTTPError as exc:
            raise GoogleOAuthError(
                "无法联系 Google 验证账号主体身份（userinfo），请检查网络后重试",
                error_code="GOOGLE_IDENTITY_UNAVAILABLE",
                status_code=422,
            ) from exc
        if response.status_code < 200 or response.status_code >= 300:
            raise GoogleOAuthError(
                "无法获取 Google 账号主体标识（google_sub），请确认已授予 openid 权限后重新授权",
                error_code="GOOGLE_IDENTITY_UNAVAILABLE",
                status_code=422,
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise GoogleOAuthError(
                "Google 账号身份响应无效（缺少 google_sub）",
                error_code="GOOGLE_IDENTITY_UNAVAILABLE",
                status_code=422,
            ) from exc
        sub = str(body.get("sub") or "").strip() if isinstance(body, dict) else ""
        if not sub or len(sub) > 255:
            raise GoogleOAuthError(
                "Google 账号身份缺少有效的 google_sub，已拒绝绑定",
                error_code="GOOGLE_IDENTITY_UNAVAILABLE",
                status_code=422,
            )
        masked_email = mask_google_email(body.get("email") if isinstance(body, dict) else None)
        return sub, masked_email

    def _ensure_cli_base_identity(
        self,
        owner_id: str | None = None,
        account_id: str | None = None,
    ) -> tuple[dict, str]:
        owner = self.owner_id if owner_id is None else owner_id
        account = self.account_id if account_id is None else account_id
        cli_cred = self._credential("colab", owner, account)
        if (
            cli_cred is None
            or not _is_cli_credential(cli_cred)
            or credential_state("colab", cli_cred)[0] != "healthy"
        ):
            raise GoogleOAuthError(
                "请先为该账号完成健康的 Colab CLI 授权作为基础底座，再绑定官方 REST API 抢卡通道",
                error_code="COLAB_CLI_BASE_REQUIRED",
                status_code=409,
            )
        cli_sub = str(cli_cred.get("google_sub") or "").strip()
        if cli_sub:
            return cli_cred, cli_sub
        # Backfill google_sub for legacy CLI credentials created before identity binding.
        try:
            helper = (
                self
                if owner == self.owner_id and account == self.account_id
                else GoogleService(self.store, owner, account_id=account, client=self._client, clock=self.clock)
            )
            cli_access = helper.access_token("colab")
            # access_token may have refreshed the row. Pin userinfo to that exact snapshot.
            snapshot = helper._credential("colab")
            if (
                not snapshot or snapshot["id"] != cli_cred["id"]
                or snapshot.get("credential_version") != cli_cred.get("credential_version")
                or decrypt_secret(snapshot["encrypted_access_token"]) != cli_access
            ):
                raise GoogleOAuthError("Colab CLI 授权已变更，请重新绑定")
            cli_sub, cli_email = helper._fetch_google_identity(cli_access)
        except (GoogleError, KeyError, TypeError, ValueError) as exc:
            raise GoogleOAuthError(
                "现有 Colab CLI 凭据尚未记录 Google 账号主体且自动回填失败，请先重新完成 Colab CLI 授权",
                error_code="GOOGLE_IDENTITY_UNAVAILABLE",
                status_code=422,
            ) from exc
        if hasattr(self.store, "commit_credential_refresh_result"):
            updated = backfill_credential_identity(
                self.store, owner, snapshot["id"], expected_version=snapshot.get("version", 0),
                google_sub=cli_sub, google_email=cli_email,
            )
        else:
            updated = None
            if helper._credential("colab") == snapshot and snapshot.get("google_sub") in (None, "", cli_sub):
                patch = {"google_sub": cli_sub, **({"google_email": cli_email} if cli_email else {})}
                updated = self._update("credentials", snapshot["id"], patch, owner)
        if updated is None:
            raise GoogleOAuthError(
                "查询身份期间 Colab CLI 授权已变更，请重新绑定",
                error_code="ACCOUNT_IDENTITY_MISMATCH", status_code=409,
            )
        return updated, cli_sub

    def start(self, purpose: str) -> dict:
        if purpose == "colab":
            raise GoogleOAuthError(
                "Colab CLI 基础底座授权请走 /auth/colab-cli/start；官方 REST API 通道请走 /auth/colab_rest/start",
                error_code="COLAB_WEB_OAUTH_PURPOSE_MOVED",
                status_code=422,
            )
        if purpose not in {"colab_rest", "drive"}:
            raise ValueError("Google OAuth purpose无效")
        if not self.owner_id:
            raise GoogleOAuthError("当前登录用户无效")
        extra_state: dict[str, Any] = {}
        if purpose == "colab_rest":
            cli_cred, cli_sub = self._ensure_cli_base_identity()
            extra_state["expected_cli_sub"] = cli_sub
            extra_state["expected_cli_cred_id"] = cli_cred["id"]
            requested_scope = " ".join(COLAB_REST_SCOPES)
        else:
            requested_scope = "openid " + _PURPOSES["drive"]
        client_id, _secret, redirect = self._config()
        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        expires_at = self.clock() + self.state_ttl_seconds
        self._create(
            "credentials",
            self.owner_id,
            {
                "provider": "google",
                "purpose": "_oauth_state",
                "oauth_purpose": purpose,
                "auth_channel": "web_oauth",
                **({"account_id": self.account_id} if self.account_id is not None else {}),
                **extra_state,
                "state_hash": _safe_id(state),
                "encrypted_code_verifier": encrypt_secret(verifier),
                "expires_at": expires_at,
                "used_at": None,
                "in_flight_until": None,
            },
        )
        query = urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect,
                "response_type": "code",
                "scope": requested_scope,
                "access_type": "offline",
                "prompt": "consent",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        return {
            "authorization_url": AUTH_URL + "?" + query,
            "state": state,
            "expires_at": expires_at,
            "expires_in": self.state_ttl_seconds,
            "purpose": purpose,
            "redirect_uri": redirect,
        }

    def _take_state(self, state: str) -> dict:
        if not isinstance(state, str) or not state or len(state) > 512:
            raise GoogleOAuthError("OAuth state无效或已过期")
        # Lock only the read-and-consume transition.  The network token
        # exchange happens after this context is released.
        with self._state_consume_guard():
            rows = [
                r
                for r in self._list("credentials")
                if r.get("purpose") == "_oauth_state"
                and r.get("auth_channel") != "colab_cli"
                and r.get("state_hash") == _safe_id(state)
            ]
            if len(rows) != 1:
                raise GoogleOAuthError("OAuth state无效或已过期")
            row = rows[0]
            now = self.clock()
            if (
                row.get("used_at")
                or row.get("used")
                or float(row.get("expires_at", 0)) <= now
                or float(row.get("in_flight_until") or 0) > now
            ):
                raise GoogleOAuthError("OAuth state无效或已过期")
            # Repository.dispatch_lock is the cross-process SQLite lock.  The
            # process lock keeps the intentionally minimal memory repo safe.
            self._update("credentials", row["id"], {"used_at": now}, row.get("owner_id"))
            return row

    def _begin_web_oauth_state(self, purpose: str, state: str) -> dict:
        if not isinstance(state, str) or not state or len(state) > 512:
            raise GoogleOAuthError("授权会话无效或已过期，请重新生成授权链接")
        with self._state_consume_guard():
            rows = [
                r
                for r in self._list("credentials", self.owner_id)
                if r.get("purpose") == "_oauth_state"
                and r.get("auth_channel") in (None, "web_oauth")
                and r.get("oauth_purpose") == purpose
                and r.get("state_hash") == _safe_id(state)
            ]
            if len(rows) != 1:
                raise GoogleOAuthError("授权会话无效、已过期或与当前账号/用途不匹配，请重新生成授权链接")
            row = rows[0]
            if self.account_id is not None and row.get("account_id") != self.account_id:
                raise GoogleOAuthError("回调链接对应的账号与当前账号不匹配，请重新生成授权链接")
            now = self.clock()
            if row.get("used_at") or row.get("used"):
                raise GoogleOAuthError(
                    "该授权链接已完成使用或已失效；若另一台设备已完成授权，请点击「刷新授权状态」确认，否则请重新生成授权链接"
                )
            if float(row.get("expires_at", 0)) <= now:
                raise GoogleOAuthError("授权链接已过期，请重新生成授权链接")
            if float(row.get("in_flight_until") or 0) > now:
                raise GoogleOAuthError("授权回调正在验证中，请稍候片刻")
            self._update("credentials", row["id"], {"in_flight_until": now + 30}, self.owner_id)
            return row

    def _finish_web_oauth_state(self, row: dict, *, consumed: bool) -> None:
        patch: dict[str, Any] = {"in_flight_until": None}
        if consumed:
            patch["used_at"] = self.clock()
        with self._state_consume_guard():
            self._update("credentials", row["id"], patch, self.owner_id)

    @contextmanager
    def _state_consume_guard(self):
        dispatch = getattr(self.store, "dispatch_lock", None)
        with _STATE_CONSUME_LOCK:
            if callable(dispatch):
                with dispatch() as acquired:
                    if not acquired:
                        raise GoogleOAuthError("OAuth state无效或已过期")
                    yield
                return
            yield

    def _persist_web_oauth_tokens(self, row: dict, payload: dict, *, client_id: str | None = None) -> dict:
        oauth_purpose = row.get("oauth_purpose")
        if oauth_purpose == "colab":
            raise GoogleOAuthError(
                "历史 Web OAuth 不再支持写入 colab 主槽位，请改用 Colab CLI 或 colab_rest 通道",
                error_code="COLAB_WEB_OAUTH_PURPOSE_MOVED",
                status_code=422,
            )
        if oauth_purpose not in {"colab_rest", "drive"}:
            raise GoogleOAuthError("Google OAuth purpose无效")
        try:
            access = payload.get("access_token")
            refresh = payload.get("refresh_token")
            expires_in = int(payload.get("expires_in", 3600))
            if not isinstance(access, str) or not access:
                raise ValueError
        except (ValueError, TypeError, AttributeError):
            raise GoogleOAuthError("Google OAuth响应无效")
        new_sub: str | None = None
        new_email: str | None = None
        if oauth_purpose == "drive" and "openid" in str(payload.get("scope") or "").split():
            new_sub, _ = self._fetch_google_identity(access)
        if oauth_purpose == "colab_rest":
            new_sub, new_email = self._fetch_google_identity(access)
            expected_cli_sub = str(row.get("expected_cli_sub") or "").strip()
            if expected_cli_sub and new_sub != expected_cli_sub:
                raise GoogleOAuthError(
                    "官方 REST API 授权的 Google 账号与当前 Colab CLI 底座不一致，请使用同一 Google 账号重新授权",
                    error_code="ACCOUNT_IDENTITY_MISMATCH",
                    status_code=409,
                )
            # Ensure CLI base still has google_sub (backfill if a legacy CLI cred somehow lacks it).
            cli_cred, cli_sub = self._ensure_cli_base_identity(row.get("owner_id"), row.get("account_id"))
            if cli_sub != new_sub:
                raise GoogleOAuthError(
                    "官方 REST API 授权的 Google 账号与当前 Colab CLI 底座不一致，请使用同一 Google 账号重新授权",
                    error_code="ACCOUNT_IDENTITY_MISMATCH",
                    status_code=409,
                )
        old = self._credential(oauth_purpose, row.get("owner_id"), row.get("account_id"))
        if not refresh:
            old_sub = str(old.get("google_sub") or "").strip() if old else ""
            if old and new_sub and old_sub and new_sub == old_sub:
                try:
                    refresh = decrypt_secret(old["encrypted_refresh_token"])
                except (KeyError, TypeError, ValueError):
                    refresh = None
            if not refresh:
                raise GoogleOAuthError(
                    "Google 未返回新的可持久化刷新凭证，且无法确认与原凭据为同一 Google 主体，请重新授权并确认同意",
                    error_code="GOOGLE_REFRESH_TOKEN_REQUIRED",
                    status_code=409,
                )
        default_scope = " ".join(COLAB_REST_SCOPES) if oauth_purpose == "colab_rest" else _PURPOSES[oauth_purpose]
        project_number = extract_gcp_project_number(client_id)
        project_key = extract_gcp_project_key(client_id)
        data: dict[str, Any] = {
            "provider": "google",
            "purpose": oauth_purpose,
            "auth_channel": "web_oauth",
            "client_id": client_id if oauth_purpose == "colab_rest" else None,
            "encrypted_client_secret": None,
            "encrypted_access_token": encrypt_secret(access),
            "encrypted_refresh_token": encrypt_secret(refresh),
            "expires_at": self.clock() + max(0, expires_in - 60),
            "scope": payload.get("scope", default_scope),
            "token_type": payload.get("token_type", "Bearer"),
            "revoked": False,
            **({"account_id": row.get("account_id")} if row.get("account_id") is not None else {}),
            **({"gcp_project_number": project_number} if project_number else {}),
            **({"gcp_project_key": project_key} if project_key else {}),
        }
        # A legacy Drive grant without openid must not inherit a previous user's subject.
        data["google_sub"] = new_sub
        if oauth_purpose == "colab_rest":
            if new_email:
                data["google_email"] = new_email
            if row.get("expected_cli_sub"):
                data["_expected_cli_sub"] = row["expected_cli_sub"]
            if row.get("expected_cli_cred_id"):
                data["_expected_cli_cred_id"] = row["expected_cli_cred_id"]
        with web_oauth_guard(self.store, row["owner_id"]):
            self._save_authorization(row["owner_id"], row.get("account_id"), data)
        if oauth_purpose == "drive" and row.get("owner_id"):
            from .drive_usage import invalidate_drive_usage_cache
            from .native_outputs import invalidate_native_outputs_cache

            invalidate_native_outputs_cache(row["owner_id"], store=self.store, account_id=row.get("account_id"))
            invalidate_drive_usage_cache(row["owner_id"])
        connected = self._scope_sufficient(oauth_purpose, data["scope"])
        result = {"purpose": oauth_purpose, "connected": connected, "owner_id": row["owner_id"]}
        if row.get("account_id") is not None:
            result["account_id"] = row["account_id"]
        if not connected:
            result["message"] = "Google权限不足，请重新授权"
        return result

    def callback(self, code: str, state: str) -> dict:
        if not isinstance(code, str) or not code or len(code) > 8192:
            raise GoogleOAuthError("Google OAuth code无效")
        row = self._take_state(state)
        # The callback starts without an owner.  The consumed state is the
        # only authority for selecting the owner's encrypted client config.
        client_id, client_secret, redirect = self._config(row.get("owner_id"), row.get("account_id"))
        try:
            verifier = decrypt_secret(row["encrypted_code_verifier"])
            response = self._token_post(
                TOKEN_URL,
                data={
                    "code": code,
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "redirect_uri": redirect,
                    "grant_type": "authorization_code",
                    "code_verifier": verifier,
                },
            )
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise GoogleOAuthError("Google OAuth token交换失败") from exc
        if response.status_code < 200 or response.status_code >= 300:
            raise GoogleOAuthError("Google OAuth token交换失败")
        try:
            payload = response.json()
        except (ValueError, TypeError, AttributeError):
            raise GoogleOAuthError("Google OAuth响应无效")
        return self._persist_web_oauth_tokens(row, payload, client_id=client_id)

    def complete_web_oauth(
        self,
        purpose: str,
        *,
        callback_url: str | None = None,
        code: str | None = None,
        state: str | None = None,
    ) -> dict:
        if purpose == "colab":
            raise GoogleOAuthError(
                "Colab CLI 基础底座授权请走 /auth/colab-cli/complete；官方 REST API 通道请走 /auth/colab_rest/complete",
                error_code="COLAB_WEB_OAUTH_PURPOSE_MOVED",
                status_code=422,
            )
        if purpose not in {"colab_rest", "drive"}:
            raise ValueError("Google OAuth purpose无效")
        if not self.owner_id:
            raise GoogleOAuthError("当前登录用户无效")
        raw_input = callback_url if isinstance(callback_url, str) and callback_url.strip() else code
        cleaned_code, effective_state = _extract_web_oauth_callback(raw_input, fallback_state=state)
        row = self._begin_web_oauth_state(purpose, effective_state)
        consumed = False
        try:
            client_id, client_secret, redirect = self._config(row.get("owner_id"), row.get("account_id"))
            try:
                verifier = decrypt_secret(row["encrypted_code_verifier"])
                response = self._token_post(
                    TOKEN_URL,
                    data={
                        "code": cleaned_code,
                        "client_id": client_id,
                        "client_secret": client_secret,
                        "redirect_uri": redirect,
                        "grant_type": "authorization_code",
                        "code_verifier": verifier,
                    },
                )
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                raise GoogleOAuthError("Google OAuth 令牌交换失败，请检查网络连接后重试") from exc
            if response.status_code < 200 or response.status_code >= 300:
                err_code = None
                try:
                    err_body = response.json()
                    if isinstance(err_body, dict):
                        err_code = err_body.get("error")
                except ValueError:
                    err_code = None
                if err_code == "invalid_grant":
                    raise GoogleOAuthError(
                        "回调链接或授权码无效、已过期，或已在另一台设备自动回调完成；请先刷新状态确认，或重新生成授权链接"
                    )
                if err_code == "invalid_client":
                    raise GoogleConfigurationError("Google OAuth 应用配置不可用，请检查 Client ID 与 Client Secret")
                raise GoogleOAuthError("Google OAuth 令牌交换失败，请核对回调链接或重新生成授权链接")
            consumed = True
            try:
                payload = response.json()
            except (ValueError, TypeError, AttributeError) as exc:
                raise GoogleOAuthError("Google OAuth响应无效") from exc
            result = self._persist_web_oauth_tokens(row, payload, client_id=client_id)
            return {**result, "auth_channel": "web_oauth"}
        finally:
            self._finish_web_oauth_state(row, consumed=consumed)

    def start_colab_cli(self) -> dict:
        if not self.owner_id:
            raise GoogleOAuthError("当前登录用户无效")
        client_id, _secret, redirect = load_colab_cli_oauth_client()
        state = secrets.token_urlsafe(32)
        verifier = secrets.token_urlsafe(64)
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        expires_at = self.clock() + COLAB_CLI_STATE_TTL_SECONDS
        self._create(
            "credentials",
            self.owner_id,
            {
                "provider": "google",
                "purpose": "_oauth_state",
                "oauth_purpose": "colab",
                "auth_channel": "colab_cli",
                **({"account_id": self.account_id} if self.account_id is not None else {}),
                "state_hash": _safe_id(state),
                "encrypted_code_verifier": encrypt_secret(verifier),
                "expires_at": expires_at,
                "used_at": None,
                "in_flight_until": None,
            },
        )
        query = urlencode(
            {
                "client_id": client_id,
                "redirect_uri": redirect,
                "response_type": "code",
                "scope": " ".join(COLAB_CLI_SCOPES),
                "access_type": "offline",
                "prompt": "consent",
                "token_usage": "remote",
                "state": state,
                "code_challenge": challenge,
                "code_challenge_method": "S256",
            }
        )
        return {
            "authorization_url": AUTH_URL + "?" + query,
            "state": state,
            "expires_at": expires_at,
            "expires_in": COLAB_CLI_STATE_TTL_SECONDS,
            "auth_channel": "colab_cli",
            "scopes": list(COLAB_CLI_SCOPES),
        }

    def _begin_cli_state(self, state: str) -> dict:
        if not isinstance(state, str) or not state or len(state) > 512:
            raise GoogleOAuthError("Colab CLI 授权会话无效或已过期，请重新生成授权链接")
        with self._state_consume_guard():
            rows = [
                r
                for r in self._list("credentials", self.owner_id)
                if r.get("purpose") == "_oauth_state"
                and r.get("auth_channel") == "colab_cli"
                and r.get("oauth_purpose") == "colab"
                and r.get("state_hash") == _safe_id(state)
            ]
            if len(rows) != 1:
                raise GoogleOAuthError("Colab CLI 授权会话无效或已过期，请重新生成授权链接")
            row = rows[0]
            if self.account_id is not None and row.get("account_id") != self.account_id:
                raise GoogleOAuthError("Colab CLI 授权会话与当前账号不匹配，请重新生成授权链接")
            now = self.clock()
            if row.get("used_at") or row.get("used") or float(row.get("expires_at", 0)) <= now:
                raise GoogleOAuthError("Colab CLI 授权会话无效或已过期，请重新生成授权链接")
            if float(row.get("in_flight_until") or 0) > now:
                raise GoogleOAuthError("授权码正在验证中，请稍候片刻")
            self._update("credentials", row["id"], {"in_flight_until": now + 30}, self.owner_id)
            return row

    def _finish_cli_state(self, row: dict, *, consumed: bool) -> None:
        patch: dict[str, Any] = {"in_flight_until": None}
        if consumed:
            patch["used_at"] = self.clock()
        with self._state_consume_guard():
            self._update("credentials", row["id"], patch, self.owner_id)

    def _save_cli_credential(
        self,
        *,
        client_id: str,
        client_secret: str,
        access: str,
        refresh: str,
        expires_in: int,
        scope: str,
        google_sub: str,
        google_email: str | None = None,
        token_type: str = "Bearer",
    ) -> dict:
        data: dict[str, Any] = {
            "provider": "google",
            "purpose": "colab",
            "auth_channel": "colab_cli",
            "client_id": client_id,
            "encrypted_client_secret": encrypt_secret(client_secret),
            "encrypted_access_token": encrypt_secret(access),
            "encrypted_refresh_token": encrypt_secret(refresh),
            "expires_at": self.clock() + max(0, expires_in - 60),
            "scope": scope,
            "token_type": token_type,
            "google_sub": google_sub,
            "revoked": False,
            **({"google_email": google_email} if google_email else {}),
            **({"account_id": self.account_id} if self.account_id is not None else {}),
        }
        try:
            self._save_authorization(self.owner_id, self.account_id, data)
        except GoogleOAuthError as locked:
            if locked.error_code != "ACCOUNT_ACTIVE_LEASE_IDENTITY_LOCKED":
                raise
            # The locked transaction cannot wait on Google. Verify the old token outside
            # it, then repeat the full transactional check before accepting the new one.
            old = self._credential("colab")
            if not old or old.get("google_sub") or not _is_cli_credential(old):
                raise
            try:
                _, verified_sub = self._ensure_cli_base_identity()
            except GoogleError as exc:
                raise locked from exc
            if verified_sub != google_sub:
                raise
            self._save_authorization(self.owner_id, self.account_id, data)
        result: dict[str, Any] = {
            "purpose": "colab",
            "auth_channel": "colab_cli",
            "connected": True,
            "owner_id": self.owner_id,
        }
        if self.account_id is not None:
            result["account_id"] = self.account_id
        return result

    def complete_colab_cli(self, code: str, state: str) -> dict:
        if not self.owner_id:
            raise GoogleOAuthError("当前登录用户无效")
        cleaned_code = _extract_authorization_code(code)
        client_id, client_secret, redirect = load_colab_cli_oauth_client()
        row = self._begin_cli_state(state)
        consumed = False
        try:
            try:
                verifier = decrypt_secret(row["encrypted_code_verifier"])
                response = self._token_post(
                    TOKEN_URL,
                    data={
                        "code": cleaned_code,
                        "client_id": client_id,
                        "client_secret": client_secret,
                        "redirect_uri": redirect,
                        "grant_type": "authorization_code",
                        "code_verifier": verifier,
                    },
                )
            except (httpx.HTTPError, ValueError, KeyError) as exc:
                raise GoogleOAuthError("Colab CLI 授权码交换失败，请检查网络连接后重试") from exc
            if response.status_code < 200 or response.status_code >= 300:
                err_code = None
                try:
                    err_body = response.json()
                    if isinstance(err_body, dict):
                        err_code = err_body.get("error")
                except ValueError:
                    err_code = None
                if err_code == "invalid_grant":
                    raise GoogleOAuthError(
                        "授权码无效、已过期或与当前链接不匹配，请核对后重试或重新生成授权链接"
                    )
                if err_code == "invalid_client":
                    raise GoogleConfigurationError("Colab CLI 客户端配置不可用")
                raise GoogleOAuthError("Colab CLI 授权码交换失败，请核对授权码或重新生成链接")
            consumed = True
            try:
                payload = response.json()
                access = payload.get("access_token")
                refresh = payload.get("refresh_token")
                expires_in = int(payload.get("expires_in", 3600))
                if not isinstance(access, str) or not access:
                    raise ValueError
            except (ValueError, TypeError, AttributeError) as exc:
                raise GoogleOAuthError("Google OAuth响应无效") from exc
            granted_scope = str(payload.get("scope") or " ".join(COLAB_CLI_SCOPES)).strip()
            if not self._scope_sufficient("colab", granted_scope):
                raise GoogleOAuthError("授权缺少 Google Colab 权限，请重新生成链接并在授权页保留 Colab 权限")
            google_sub, google_email = self._fetch_google_identity(access)
            old = self._credential("colab", self.owner_id, self.account_id)
            if not refresh:
                old_sub = str(old.get("google_sub") or "").strip() if old else ""
                if old and _is_cli_credential(old) and old_sub and old_sub == google_sub:
                    try:
                        refresh = decrypt_secret(old["encrypted_refresh_token"])
                    except (KeyError, TypeError, ValueError):
                        refresh = None
                if not refresh:
                    raise GoogleOAuthError(
                        "Google OAuth 未返回可持久化刷新凭证，且无法确认与原凭据为同一 Google 主体，请重新生成链接并确认授权",
                        error_code="GOOGLE_REFRESH_TOKEN_REQUIRED",
                        status_code=409,
                    )
            return self._save_cli_credential(
                client_id=client_id,
                client_secret=client_secret,
                access=access,
                refresh=refresh,
                expires_in=expires_in,
                scope=granted_scope,
                google_sub=google_sub,
                google_email=google_email,
                token_type=str(payload.get("token_type") or "Bearer"),
            )
        finally:
            self._finish_cli_state(row, consumed=consumed)

    def import_colab_cli(self, payload: dict) -> dict:
        if not self.owner_id:
            raise GoogleOAuthError("当前登录用户无效")
        if not isinstance(payload, dict):
            raise GoogleOAuthError("Colab CLI 凭据参数必须是对象")
        source = payload.get("credentials_json")
        if isinstance(source, str):
            if len(source) > 65536:
                raise GoogleOAuthError("Colab CLI 凭据 JSON 过大")
            try:
                source = json.loads(source)
            except ValueError as exc:
                raise GoogleOAuthError("Colab CLI 凭据 JSON 格式无效") from exc
        if source is not None and not isinstance(source, dict):
            raise GoogleOAuthError("Colab CLI 凭据 JSON 必须是对象")
        raw = source if isinstance(source, dict) else payload
        if "web" in raw and not raw.get("refresh_token"):
            raise GoogleOAuthError(
                "这是 Web OAuth 客户端配置文件，不是已授权的 Colab CLI 凭据；请改用上方两步授权或下方 Google 应用配置"
            )
        if "installed" in raw and not raw.get("refresh_token"):
            raise GoogleOAuthError(
                "这是 OAuth 客户端定义文件，缺少 refresh_token；请使用上方两步 Colab CLI 授权流程"
            )
        refresh = str(raw.get("refresh_token") or "").strip()
        if not refresh or len(refresh) > 8192 or any(ch.isspace() for ch in refresh):
            raise GoogleOAuthError("缺少有效的 refresh_token")
        raw_cid = str(raw.get("client_id") or "").strip()
        raw_secret = str(raw.get("client_secret") or "").strip()
        if bool(raw_cid) != bool(raw_secret):
            raise GoogleOAuthError("client_id 与 client_secret 必须同时提供，或全部留空使用内置 Colab CLI 客户端")
        if raw_cid and raw_secret:
            if not raw_cid.startswith(COLAB_CLI_CLIENT_ID_PREFIX):
                raise GoogleOAuthError("仅支持 Colab CLI 公共客户端凭据（764086051850-...）")
            client_id, client_secret = raw_cid, raw_secret
        else:
            client_id, client_secret, _redirect = load_colab_cli_oauth_client()
        declared_scope = raw.get("scopes") if raw.get("scopes") is not None else raw.get("scope")
        if declared_scope and not self._scope_sufficient("colab", declared_scope):
            raise GoogleOAuthError("导入的凭据缺少 Google Colab 权限（colaboratory）")
        try:
            response = self._token_post(
                TOKEN_URL,
                data={
                    "client_id": client_id,
                    "client_secret": client_secret,
                    "refresh_token": refresh,
                    "grant_type": "refresh_token",
                },
            )
        except httpx.HTTPError as exc:
            raise GoogleOAuthError("验证 Colab CLI 凭据时网络异常，请稍后重试") from exc
        if response.status_code < 200 or response.status_code >= 300:
            raise GoogleOAuthError("Colab CLI 凭据校验失败（refresh_token 已失效或与客户端不匹配）")
        try:
            body = response.json()
            access = body.get("access_token")
            expires_in = int(body.get("expires_in", 3600))
            if not isinstance(access, str) or not access:
                raise ValueError
        except (ValueError, TypeError, AttributeError) as exc:
            raise GoogleOAuthError("Google OAuth 刷新响应无效") from exc
        returned_scope = body.get("scope")
        if returned_scope and not self._scope_sufficient("colab", returned_scope):
            raise GoogleOAuthError("导入的凭据缺少 Google Colab 权限（colaboratory）")
        if isinstance(declared_scope, (list, tuple, set)):
            fallback_scope = " ".join(str(item) for item in declared_scope)
        elif isinstance(declared_scope, str) and declared_scope.strip():
            fallback_scope = declared_scope.strip()
        else:
            fallback_scope = " ".join(COLAB_CLI_SCOPES)
        effective_scope = str(returned_scope).strip() if isinstance(returned_scope, str) and returned_scope.strip() else fallback_scope
        effective_refresh = str(body.get("refresh_token") or refresh).strip()
        google_sub, google_email = self._fetch_google_identity(access)
        return self._save_cli_credential(
            client_id=client_id,
            client_secret=client_secret,
            access=access,
            refresh=effective_refresh,
            expires_in=expires_in,
            scope=effective_scope,
            google_sub=google_sub,
            google_email=google_email,
            token_type=str(body.get("token_type") or "Bearer"),
        )

    def _offline_guard(self, url):
        client = self.client
        if os.getenv("PYTEST_CURRENT_TEST") or os.getenv("STUDIO_OFFLINE_TEST") == "1":
            if isinstance(client, _ORIGINAL_HTTPX_CLIENT) and isinstance(
                client._transport_for_url(httpx.URL(url)), httpx.HTTPTransport
            ):
                raise GoogleOAuthError("离线模式禁止访问 Google OAuth")
        return client

    def _token_post(self, url, **kwargs):
        return self._offline_guard(url).post(url, **kwargs)

    def _token_get(self, url, **kwargs):
        return self._offline_guard(url).get(url, **kwargs)

    def _save_authorization(self, owner, account, data):
        invalidated_rest = False
        if hasattr(self.store, "commit_credential_refresh_result"):
            outcome = save_authorization(
                self.store, owner, account, data, self.clock(),
                matches=lambda row: self._account_matches(row, account),
            )
            invalidated_rest = bool((outcome or {}).get("invalidated_rest"))
        else:
            payload = dict(data)
            purpose = payload["purpose"]
            expected_sub = payload.pop("_expected_cli_sub", None)
            expected_id = payload.pop("_expected_cli_cred_id", None)
            if purpose == "colab_rest":
                new_sub = str(payload.get("google_sub") or "").strip()
                cli = self._credential("colab", owner, account)
                if not new_sub:
                    raise GoogleOAuthError("无法获取 Google 账号主体标识（google_sub）", error_code="GOOGLE_IDENTITY_UNAVAILABLE", status_code=422)
                if (
                    not cli or not _is_cli_credential(cli) or str(cli.get("google_sub") or "").strip() != new_sub
                    or (expected_id and expected_id != cli.get("id")) or (expected_sub and expected_sub != new_sub)
                ):
                    raise GoogleOAuthError("官方 REST API 授权的 Google 账号与当前 Colab CLI 底座不一致", error_code="ACCOUNT_IDENTITY_MISMATCH", status_code=409)
                payload["bound_cli_cred_id"] = cli.get("id")
                payload["bound_cli_credential_version"] = int(cli.get("credential_version") or 1)
            elif purpose == "colab":
                old_cli = self._credential("colab", owner, account)
                payload["credential_version"] = int((old_cli or {}).get("credential_version") or 0) + 1
                old_rest = self._credential("colab_rest", owner, account)
                if old_rest and str(old_rest.get("google_sub") or "").strip() != str(payload.get("google_sub") or "").strip():
                    rest_patch = health_patch(
                        "reauth_required", "identity_mismatch", "identity_mismatch", None,
                        _AUTH_MESSAGES["identity_mismatch"], self.clock(), old_rest,
                    )
                    rest_patch["expires_at"] = 0
                    self._update("credentials", old_rest["id"], rest_patch, owner)
                    invalidated_rest = True
            old = self._credential(purpose, owner, account)
            saved_data = {**payload, **health_patch("healthy", None, None, None, None, self.clock())}
            if old:
                self._update("credentials", old["id"], saved_data, owner)
            else:
                self._create("credentials", owner, saved_data)
        invalidate_token_cache(self.store, owner, account, data["purpose"])
        if invalidated_rest:
            invalidate_token_cache(self.store, owner, account, "colab_rest")

    @staticmethod
    def _auth_state_error(credential, purpose, account_id, status=None):
        error = (GoogleOAuthClientMisconfiguredError if credential.get("auth_state") == "client_misconfigured"
                 else GoogleCredentialRevokedError)
        return error(credential, purpose, account_id, http_status=status)

    def _stored_token(self, credential, purpose, mode, failed_token):
        state, _ = credential_state(purpose, credential)
        if state == "not_connected":
            raise GoogleOAuthError("Google OAuth未连接，真实GPU能力已关闭")
        if mode == "manual_probe":
            return None
        if state in UNHEALTHY:
            raise self._auth_state_error(credential, purpose, self.account_id)
        if float(credential.get("expires_at") or 0) <= self.clock() + 60:
            return None
        key = (id(self.store), str(self.owner_id or ""), self.account_id, purpose)
        identity = (credential["id"], credential.get("version", 0))
        cache_enabled = _token_cache_allowed(self.clock) and mode == "normal"
        if cache_enabled:
            with _TOKEN_CACHE_LOCK:
                cached = _TOKEN_CACHE.get(key)
                if cached and cached[1] > self.clock() and cached[2:] == identity:
                    return cached[0]
        try:
            access = decrypt_secret(credential["encrypted_access_token"])
        except (KeyError, ValueError, TypeError) as exc:
            raise GoogleOAuthError("Google OAuth凭证不可用") from exc
        if mode == "recover_401" and access == failed_token:
            return None
        if cache_enabled:
            with _TOKEN_CACHE_LOCK:
                until = min(float(credential["expires_at"]) - 60, self.clock() + 60)
                _TOKEN_CACHE[key] = (access, until, *identity)
        return access

    def _commit_refresh(self, credential, purpose, patch, *, transient=False, **kwargs):
        commit = getattr(self.store, "commit_credential_refresh_result", None)
        if commit:
            return commit(self.owner_id, self.account_id, purpose, credential, patch, self.clock(), transient=transient, **kwargs)
        current = self._credential(purpose)
        if not current or current["id"] != credential["id"] or current.get("version") != credential.get("version"):
            return current, False
        return self._update("credentials", current["id"], patch, self.owner_id), True

    def _latest_access(self, purpose, current):
        current = current or self._credential(purpose)
        state, _ = credential_state(purpose, current)
        if state in UNHEALTHY:
            raise self._auth_state_error(current, purpose, self.account_id)
        if state == "healthy":
            try:
                return decrypt_secret(current["encrypted_access_token"])
            except (KeyError, ValueError, TypeError):
                pass
        raise GoogleOAuthError("Google OAuth 凭证已变更，请重新检查连接")

    def _record_transient(self, credential, purpose, error):
        current, saved = self._commit_refresh(credential, purpose, {
            "refresh_retry_until": self.clock() + 5,
            "refresh_retry_http_status": error.http_status,
        }, transient=True)
        if not saved:
            return self._latest_access(purpose, current)
        raise error

    def access_token(self, purpose: str, *, refresh_mode: RefreshMode = "normal", failed_token: str | None = None) -> str:
        if purpose not in _PURPOSES:
            raise ValueError("Google OAuth purpose无效")
        if refresh_mode not in {"normal", "recover_401", "manual_probe"} or (refresh_mode == "recover_401" and not failed_token):
            raise ValueError("Google OAuth 刷新模式或参数无效")
        if refresh_mode == "normal":
            token = self._stored_token(self._credential(purpose), purpose, refresh_mode, failed_token)
            if token:
                return token
        identity = f"google-oauth-refresh:{self.owner_id}:{self.account_id or self._legacy_default_id(self.owner_id or '')}:{purpose}"
        with _acquire_refresh_lock(self.store, identity):
            credential = self._credential(purpose)
            token = self._stored_token(credential, purpose, refresh_mode, failed_token)
            if token:
                return token
            if refresh_mode != "manual_probe" and float(credential.get("refresh_retry_until") or 0) > self.clock():
                raise GoogleTransientRefreshError(http_status=credential.get("refresh_retry_http_status"))
            return self._refresh(purpose, credential)

    def _refresh(self, purpose, credential):
        client_id = str(credential.get("client_id") or "").strip()
        try:
            refresh = decrypt_secret(credential["encrypted_refresh_token"])
            if client_id and credential.get("encrypted_client_secret"):
                client_secret = decrypt_secret(credential["encrypted_client_secret"])
            else:
                client_id, client_secret, _ = self._config()
        except (KeyError, TypeError, ValueError) as exc:
            raise GoogleConfigurationError("Google OAuth配置不可用") from exc
        try:
            response = self._token_post(TOKEN_URL, data={
                "client_id": client_id, "client_secret": client_secret,
                "refresh_token": refresh, "grant_type": "refresh_token",
            })
        except httpx.HTTPError:
            return self._record_transient(credential, purpose, GoogleTransientRefreshError())
        now = self.clock()
        if not 200 <= response.status_code < 300:
            code, subtype = _parse_oauth_error(response)
            failure = _refresh_failure(response.status_code, code, subtype)
            if not failure or os.getenv("CREDENTIAL_HEALTH_V2_WRITE", "1") == "0":
                return self._record_transient(credential, purpose, GoogleTransientRefreshError(http_status=response.status_code))
            state, reason = failure
            patch = health_patch(state, reason, code, subtype, _AUTH_MESSAGES[reason], now, credential)
            patch["expires_at"] = 0
        else:
            try:
                payload = response.json()
                access = payload["access_token"]
                refresh = payload.get("refresh_token") or refresh
                expires_in = int(payload.get("expires_in", 3600))
                if not isinstance(access, str) or not access or not isinstance(refresh, str):
                    raise ValueError
            except (ValueError, KeyError, TypeError, AttributeError):
                return self._record_transient(credential, purpose, GoogleTransientRefreshError())
            scope = payload.get("scope") or credential.get("scope")
            if not scope_sufficient(purpose, scope) and os.getenv("CREDENTIAL_HEALTH_V2_WRITE", "1") != "0":
                reason = "scope_insufficient"
                patch = health_patch("reauth_required", reason, "invalid_scope", None, _AUTH_MESSAGES[reason], now, credential)
                patch["expires_at"] = 0
            else:
                patch = health_patch("healthy", None, None, None, None, now)
                patch.update(encrypted_access_token=encrypt_secret(access), encrypted_refresh_token=encrypt_secret(refresh),
                             expires_at=now + max(0, expires_in - 60), scope=scope)
        current, applied = self._commit_refresh(credential, purpose, patch)
        invalidate_token_cache(self.store, self.owner_id, self.account_id, purpose)
        if applied and purpose == "drive" and (
            patch["auth_state"] in UNHEALTHY or credential.get("auth_state") in UNHEALTHY
        ):
            invalidate_drive_caches(self.owner_id)
        if applied and patch["auth_state"] in UNHEALTHY:
            log.warning(
                "google oauth credential state=%s subreason=%s account=%s purpose=%s http_status=%s oauth_error=%s subtype=%s",
                patch["auth_state"], patch["auth_subreason"], (self.account_id or "default")[:8],
                purpose, response.status_code, patch["auth_error_code"], patch["auth_error_subtype"],
            )
            raise self._auth_state_error(current, purpose, self.account_id, response.status_code)
        return self._latest_access(purpose, current)

    def revoke_credential(self, credential):
        try:
            token = decrypt_secret(credential.get("encrypted_refresh_token", "")) or decrypt_secret(
                credential.get("encrypted_access_token", "")
            )
            response = self._token_post(REVOKE_URL, data={"token": token})
            return 200 <= response.status_code < 300
        except (httpx.HTTPError, GoogleOAuthError, KeyError, TypeError, ValueError):
            return False

    def _effective_project_key_for_cred(
        self,
        credential: dict | None,
        *,
        owner_id: str | None = None,
        credentials: list[dict] | None = None,
    ) -> str | None:
        if not isinstance(credential, dict):
            return None
        explicit = str(credential.get("gcp_project_key") or "").strip()
        if explicit:
            return explicit
        cid = str(credential.get("client_id") or "").strip()
        if cid:
            return extract_gcp_project_key(cid)
        owner = self.owner_id if owner_id is None else owner_id
        acct = credential.get("account_id")
        try:
            cfg_cid, _, _ = self._config(owner, acct, credentials=credentials)
            return extract_gcp_project_key(cfg_cid)
        except GoogleConfigurationError:
            return None

    def shared_web_oauth_siblings(
        self,
        purpose: str,
        *,
        account_id: str | None = None,
        credential: dict | None = None,
        credentials: list[dict] | None = None,
    ) -> list[dict]:
        """Include potential project siblings when a legacy grant has no verified identity."""
        if purpose not in {"colab_rest", "drive"} or not self.owner_id:
            return []
        target_account = self.account_id if account_id is None else account_id
        all_creds = credentials if credentials is not None else self._list("credentials", self.owner_id)
        target = credential or self._credential(purpose, self.owner_id, target_account, credentials=all_creds)
        if not target:
            return []
        target_project = self._effective_project_key_for_cred(target, credentials=all_creds)
        target_sub = str(target.get("google_sub") or "").strip()
        siblings: list[dict] = []
        for row in all_creds:
            if row.get("id") == target.get("id"):
                continue
            if row.get("provider", "google") != "google" or row.get("revoked"):
                continue
            other_purpose = row.get("purpose")
            if other_purpose not in {"colab_rest", "drive"}:
                continue
            if not row.get("encrypted_refresh_token"):
                continue
            if str(row.get("client_id") or "").strip() and row.get("encrypted_client_secret"):
                continue
            other_project = self._effective_project_key_for_cred(row, credentials=all_creds)
            if target_project and other_project and target_project != other_project:
                continue
            other_sub = str(row.get("google_sub") or "").strip()
            if not target_sub or not other_sub or target_sub == other_sub:
                siblings.append(row)
        return siblings

    def probe_colab_rest(self) -> dict[str, Any]:
        """Read-only probe of official Colab REST API (GET subscription + GET runtimespecs; zero creation quota)."""
        base = COLAB_REST_BASE_URL
        token = self.access_token("colab_rest")

        def get_json_or_disabled(path: str) -> tuple[dict | None, dict | None]:
            nonlocal token
            url = base + path
            headers = {"Authorization": f"Bearer {token}", "Accept": "application/json"}
            resp = self._token_get(url, headers=headers)
            if resp.status_code == 401:
                token = self.access_token("colab_rest", refresh_mode="recover_401", failed_token=token)
                headers["Authorization"] = f"Bearer {token}"
                resp = self._token_get(url, headers=headers)
            if resp.status_code == 403:
                disabled = parse_service_disabled_error(resp)
                if disabled is not None:
                    return None, {
                        "ok": False,
                        "subscription_tier": None,
                        "eligible_gpus": [],
                        "error_code": disabled["error_code"],
                        "activation_url": disabled["activation_url"],
                        "probe_error": "当前 GCP 项目尚未启用 Colaboratory API，请先前往控制台启用后重新检测",
                    }
            if resp.status_code < 200 or resp.status_code >= 300:
                return None, {
                    "ok": False,
                    "subscription_tier": None,
                    "eligible_gpus": [],
                    "error_code": f"COLAB_REST_HTTP_{resp.status_code}",
                    "activation_url": None,
                    "probe_error": f"官方 REST API 探测失败（HTTP {resp.status_code}）",
                }
            try:
                parsed = resp.json()
                if not isinstance(parsed, dict):
                    raise ValueError
                return parsed, None
            except ValueError:
                return None, {
                    "ok": False,
                    "subscription_tier": None,
                    "eligible_gpus": [],
                    "error_code": "COLAB_REST_INVALID_RESPONSE",
                    "activation_url": None,
                    "probe_error": "官方 REST API 返回无效 JSON",
                }

        try:
            sub_body, sub_err = get_json_or_disabled("/v1beta/subscription")
            if sub_err is not None:
                return sub_err
            specs_body, specs_err = get_json_or_disabled("/v1beta/runtimespecs")
            if specs_err is not None:
                return specs_err
        except httpx.HTTPError:
            return {
                "ok": False,
                "subscription_tier": None,
                "eligible_gpus": [],
                "error_code": "COLAB_REST_PROBE_NETWORK_ERROR",
                "activation_url": None,
                "probe_error": "官方 REST API 探测网络异常，请稍后重试",
            }
        eligible_gpus: list[str] = []
        for item in (specs_body or {}).get("runtimeSpecs") or []:
            if not isinstance(item, dict) or item.get("eligible") is not True:
                continue
            key = item.get("key") if isinstance(item.get("key"), dict) else {}
            if str(key.get("variant") or "").upper() == "VARIANT_GPU":
                accel = str(key.get("accelerator") or "").strip().upper()
                if accel and accel != "NONE" and accel not in eligible_gpus:
                    eligible_gpus.append(accel)
        tier = str((sub_body or {}).get("tier") or "").strip() or None
        return {
            "ok": True,
            "subscription_tier": tier,
            "eligible_gpus": eligible_gpus,
            "error_code": None,
            "activation_url": None,
            "probe_error": None,
        }

    def disconnect(
        self,
        purpose: str,
        *,
        revoke_remote: bool | None = None,
        confirm_project_scope_revoke: bool = False,
    ) -> bool:
        if not isinstance(purpose, str) or purpose not in _PURPOSES:
            raise GoogleOAuthError("Google OAuth purpose无效", error_code="GOOGLE_PURPOSE_INVALID", status_code=422)
        if (revoke_remote is not None and not isinstance(revoke_remote, bool)) or not isinstance(confirm_project_scope_revoke, bool):
            raise GoogleOAuthError("撤销和确认参数必须为布尔值", error_code="VALIDATION_ERROR", status_code=422)
        all_creds = self._list("credentials", self.owner_id) if self.owner_id else []
        credential = self._credential(purpose, account_id=self.account_id, credentials=all_creds)
        if not credential:
            return False
        siblings = self.shared_web_oauth_siblings(
            purpose, account_id=self.account_id, credential=credential, credentials=all_creds,
        )
        if revoke_remote is None:
            if purpose == "colab_rest":
                effective_revoke = False
            elif purpose == "drive" and siblings:
                effective_revoke = False
            else:
                effective_revoke = True
        else:
            effective_revoke = revoke_remote
        if effective_revoke and purpose in {"colab_rest", "drive"} and siblings and not confirm_project_scope_revoke:
            raise GoogleOAuthError(
                "远端撤销可能导致同一 GCP 项目下关联的 Drive 或官方 REST API 授权失效。如确需远端撤销，请传入 confirm_project_scope_revoke=true 确认",
                error_code="PROJECT_SCOPE_REVOKE_CONFIRMATION_REQUIRED",
                status_code=409,
                detail={
                    "affected_credentials": [
                        {"account_id": item.get("account_id"), "purpose": item.get("purpose")}
                        for item in siblings
                    ]
                },
            )
        if effective_revoke and purpose in {"colab_rest", "drive"}:
            with web_oauth_guard(self.store, self.owner_id):
                return self._disconnect_credential(credential, purpose, effective_revoke, siblings)
        return self._disconnect_credential(credential, purpose, effective_revoke, siblings)

    def _disconnect_credential(self, credential, purpose, effective_revoke, siblings):
        patch = {
            "revoked": True, "encrypted_access_token": None, "encrypted_refresh_token": None,
            "encrypted_client_secret": None, "expires_at": 0, "disconnect_remote_confirmed": False,
            "disconnect_status": "remote_unconfirmed" if effective_revoke else "local_only",
            **health_patch("not_connected", None, None, None, None, self.clock()),
        }
        tombstone, applied = self._commit_refresh(
            credential, purpose, patch,
            revoke_sibling_ids={item["id"] for item in siblings} if effective_revoke else None,
        )
        if not applied:
            return False
        remote_revoked = False
        if effective_revoke and self.revoke_credential(credential):
            remote_revoked = True
            if hasattr(self.store, "commit_credential_refresh_result"):
                from .credential_lifecycle import confirm_remote_revoke

                confirm_remote_revoke(self.store, self.owner_id, tombstone["id"], tombstone.get("version", 0), "confirmed")
            else:
                self._update("credentials", credential["id"], {
                    "disconnect_remote_confirmed": True, "disconnect_status": "confirmed",
                }, self.owner_id)
        if remote_revoked and siblings and self.owner_id:
            sibling_ids = [item["id"] for item in siblings if item.get("id")]
            if hasattr(self.store, "commit_credential_refresh_result"):
                affected = mark_credentials_reauth_required(
                    self.store,
                    self.owner_id,
                    sibling_ids,
                    subreason="project_scope_revoked",
                    code="project_scope_revoked",
                    message=_AUTH_MESSAGES["project_scope_revoked"],
                    now=self.clock(),
                )
            else:
                affected = []
                for item in siblings:
                    spatch = health_patch(
                        "reauth_required",
                        "project_scope_revoked",
                        "project_scope_revoked",
                        None,
                        _AUTH_MESSAGES["project_scope_revoked"],
                        self.clock(),
                        item,
                    )
                    spatch["expires_at"] = 0
                    self._update("credentials", item["id"], spatch, self.owner_id)
                    affected.append((item.get("account_id"), item.get("purpose")))
            for aff_account, aff_purpose in affected:
                invalidate_token_cache(self.store, self.owner_id, aff_account, aff_purpose)
                if aff_purpose == "drive":
                    invalidate_drive_caches(self.owner_id, store=self.store, account_id=aff_account)
        invalidate_token_cache(self.store, self.owner_id, self.account_id, purpose)
        if purpose in {"drive", "colab"} and self.owner_id:
            from .drive_account_migration import stop_migration_on_credential_revoke

            try:
                stop_migration_on_credential_revoke(self.store, self.owner_id, self.account_id, purpose=purpose)
            except Exception:
                pass
        if purpose == "drive" and self.owner_id:
            from .drive_usage import invalidate_drive_usage_cache
            from .native_outputs import invalidate_native_outputs_cache

            invalidate_native_outputs_cache(self.owner_id, store=self.store, account_id=self.account_id)
            invalidate_drive_usage_cache(self.owner_id)
        return True

    def close(self) -> None:
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None


__all__ = [
    "COLAB_CLI_CLIENT_ID_PREFIX",
    "COLAB_CLI_REDIRECT_URI",
    "COLAB_CLI_SCOPES",
    "COLAB_REST_BASE_URL",
    "COLAB_REST_SCOPES",
    "USERINFO_URL",
    "GoogleConfigurationError",
    "GoogleError",
    "GoogleOAuthError",
    "GoogleService",
    "colab_cli_oauth_available",
    "extract_gcp_project_key",
    "extract_gcp_project_number",
    "load_colab_cli_oauth_client",
    "mask_google_email",
    "parse_service_disabled_error",
]
