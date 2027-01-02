"""Authenticated Studio control calls for in-runtime model preparation."""
from __future__ import annotations

import asyncio
import logging

import httpx

from .common import APIError
from .gpu import native
from .gpu.accounts import AccountService
from .gpu.google import GoogleError, GoogleService
from .gpu.model_download_priority import get_model_download_priority
from .gpu.model_library import ModelLibrary
from .security import decrypt_secret

PATH = "/studio_native/models"


def runtime_context(repo, lease, *, credentials=True):
    owner = lease["owner_id"]
    lib = ModelLibrary(repo, owner)
    accounts = AccountService(repo, owner)
    default = accounts.default_account_id(owner)
    library_account = accounts.resolve_drive_account_id(lib.storage_settings().get("account_id")) or default
    mount_account = lease.get("native_drive_account_id")
    if not mount_account:
        job = repo.get("jobs", lease.get("native_bootstrap_job_id") or lease.get("owner_job_id"), owner) or {}
        mount_account = accounts.resolve_drive_account_id(job.get("drive_account_id") or job.get("account_id")) or default
    allowed = {library_account, mount_account}
    full_catalog = native.local_catalog(repo, owner)

    # Cross-account retained model reads (§5.4): include additional physical accounts that still hold
    # ready models ONLY if the account has healthy own physical Drive credentials (never following delegation).
    retained_physical_accounts: set[str] = set()
    from .gpu.drive_usage import resolve_physical_drive_account

    for row in full_catalog:
        acct = row.get("account")
        if not acct or acct in allowed or not row.get("drive_file_id"):
            continue
        try:
            phys_id, _, _ = resolve_physical_drive_account(repo, owner, acct)
            retained_physical_accounts.add(phys_id)
        except Exception:
            continue

    allowed |= retained_physical_accounts
    catalog = [
        row for row in full_catalog
        if row["account"] in allowed or (not row.get("drive_file_id") and row.get("source"))
    ]
    download_priority = get_model_download_priority(repo, owner)
    if not credentials:
        return {"catalog": catalog, "download_priority": download_priority}
    drive_auth = {}
    for account in allowed:
        strict_phys = account in retained_physical_accounts
        with httpx.Client(trust_env=False) as client:
            # The historical default account may use the pre-account credential slot.
            slots = (account,) if strict_phys else ((account, None) if account == default else (account,))
            for slot in slots:
                google = GoogleService(repo, owner, account_id=slot, client=client, strict_physical=strict_phys)
                cred = google._credential("drive", account_id=slot)
                if not cred or not cred.get("encrypted_refresh_token"):
                    continue
                try:
                    if cred.get("client_id") and cred.get("encrypted_client_secret"):
                        client_id = cred["client_id"]
                        secret = decrypt_secret(cred["encrypted_client_secret"])
                    else:
                        client_id, secret, _ = google._config()
                    drive_auth[account] = {"client_id": client_id, "client_secret": secret,
                                           "refresh_token": decrypt_secret(cred["encrypted_refresh_token"])}
                except (GoogleError, ValueError):
                    pass
                break
    return {
        "catalog": catalog,
        "tokens": lib.tokens(),
        "drive_auth": drive_auth,
        "download_priority": download_priority,
    }


def headers(base, auth, lease, repo=None):
    return {
        **auth,
        "Origin": base,
        "X-Studio-Model-Channel": native.model_channel_for(lease["id"], repo=repo, owner=lease.get("owner_id", "owner"), lease=lease),
    }


async def rpc(client, method, base, auth, suffix, *, body=None, timeout=20):
    try:
        request = client.build_request(method, base + PATH + suffix, headers=auth, json=body, timeout=timeout)
        request.headers.pop("Cookie", None)
        response = await client.send(request)
        if response.status_code in {404, 409, 422}:
            payload = {}
            try:
                raw = response.json()
                if isinstance(raw, dict) and isinstance(raw.get("error"), dict):
                    payload = raw["error"]
            except ValueError:
                pass
            if response.status_code == 404:
                code = payload.get("code")
                if code and code != "model_preparation_failed":
                    raise APIError(code, payload.get("message") or "请求的资源不存在", 404)
                if method == "GET":
                    raise APIError("NATIVE_MODEL_PREPARATION_MISSING", "准备记录已过期或实例已切换，请重新检查", 404)
            if response.status_code == 409 and payload.get("message"):
                raise APIError(payload.get("code") or "NATIVE_WORKFLOW_EXISTS", payload["message"], 409)
            if response.status_code == 422 and payload.get("message"):
                raise APIError("NATIVE_MODEL_INPUT", payload["message"], 422)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid model preparation response")
        return data
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        logging.getLogger(__name__).warning("native_model_api rpc failed method=%s suffix=%s err=%s: %s", method, suffix, type(exc).__name__, exc)
        raise APIError("NATIVE_MODEL_UPSTREAM", "无法连接 Colab 模型准备服务，请确认当前实例就绪", 502) from exc


async def start(client, base, auth, repo, lease, workflow, dependencies, *, visual, workflow_ref=None):
    context = await asyncio.to_thread(runtime_context, repo, lease)
    payload = {**context, "dependencies": dependencies, "visual": visual}
    if workflow_ref is not None:
        payload["workflow_ref"] = workflow_ref
    else:
        payload["workflow"] = workflow
    return await rpc(client, "POST", base, auth, "/prepare", body=payload, timeout=45)


def rpc_sync(method, base, auth, suffix, *, body=None, timeout=20, client=None):
    """Synchronous variant of rpc() for watchdog / background recovery orchestration."""
    owns = client is None
    if owns:
        from .net_proxy import httpx_proxy_kwargs

        c = httpx.Client(
            timeout=timeout,
            follow_redirects=False,
            **httpx_proxy_kwargs("default", target_url=base, trust_env=False),
        )
    else:
        c = client
    try:
        request = c.build_request(method, base + PATH + suffix, headers=auth, json=body, timeout=timeout)
        request.headers.pop("Cookie", None)
        response = c.send(request)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, dict):
            raise ValueError("Invalid model preparation response")
        return data
    except (httpx.HTTPError, ValueError, KeyError) as exc:
        raise APIError("NATIVE_MODEL_UPSTREAM", "无法连接 Colab 模型准备服务，请确认当前实例就绪", 502) from exc
    finally:
        if owns:
            c.close()
