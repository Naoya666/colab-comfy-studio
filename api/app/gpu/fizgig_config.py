"""Dynamic Native Fizgig gateway setup with .env fallback and zero-GPU diagnostics.

Database configuration (stored in the existing ``settings`` table) takes precedence
over ``LORA_FIZGIG_PUBLIC_URL`` / ``LORA_FIZGIG_LISTEN_PORT`` / ``LORA_FIZGIG_ALLOW_LAN``
so changes take effect immediately without restarting the server.
"""

from __future__ import annotations

import ipaddress
import os
import socket
import threading
import time
from dataclasses import dataclass, replace
from typing import Any
from urllib.parse import urlsplit

import httpx

from app import offline
from app.api_access import gateway_hosts_overlap
from app.common import APIError
from app.config import settings
from app.db import utc_isoformat, utcnow

from . import native_config
from .google import GoogleService
from .model_library import ModelLibrary
from .train_repository import ACTIVE_FIZGIG_SESSION_STATES, TrainRepository

SETTING_PREFIX = "fizgig-setup:"
RECORD_KIND = "fizgig_setup"
DEFAULT_SUGGESTED_PORT = 8790

_CACHE_TTL_SECONDS = 2.0
_CACHE_LOCK = threading.Lock()
_ROW_CACHE: dict[tuple[int, str], tuple[float, dict | None]] = {}
_RESOLVED_CACHE: dict[tuple[int | None, str], tuple[float, ResolvedFizgigConfig]] = {}


@dataclass(frozen=True)
class ResolvedFizgigConfig:
    entry_mode: str  # "domain" | "port" | "unconfigured"
    public_url: str
    public_url_source: str
    listen_port: int | None
    listen_port_source: str
    allow_lan: bool
    has_db_override: bool
    updated_at: str | None

    @property
    def effective_public_url(self) -> str:
        if self.entry_mode == "domain" and self.public_url:
            return self.public_url
        if self.entry_mode == "port" and self.listen_port and self.listen_port > 0:
            parsed_site = urlsplit(settings.site_url or "http://127.0.0.1:8788")
            host = parsed_site.hostname or "127.0.0.1"
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            # Dedicated local port listeners serve plain HTTP via in-process Uvicorn.
            return f"http://{host}:{self.listen_port}"
        return ""

    @property
    def configured(self) -> bool:
        return bool(self.effective_public_url)


def _unwrap_store(store_or_repo):
    if store_or_repo is None:
        return None
    return getattr(store_or_repo, "store", store_or_repo)


def _cache_allowed() -> bool:
    if offline.enabled():
        return False
    if os.getenv("PYTEST_CURRENT_TEST"):
        return False
    if str(getattr(settings, "environment", "")).lower() == "offline-test":
        return False
    return True


def invalidate_cache(store_or_repo=None, owner: str | None = None) -> None:
    store = _unwrap_store(store_or_repo)
    with _CACHE_LOCK:
        if store is None and owner is None:
            _ROW_CACHE.clear()
            _RESOLVED_CACHE.clear()
            return
        store_id = id(store) if store is not None else None
        for key in list(_ROW_CACHE):
            if (store_id is None or key[0] == store_id) and (owner is None or key[1] == owner):
                _ROW_CACHE.pop(key, None)
        for key in list(_RESOLVED_CACHE):
            if (store_id is None or key[0] == store_id) and (owner is None or key[1] == owner):
                _RESOLVED_CACHE.pop(key, None)


def _load_db_row(store_or_repo, owner: str = "owner", *, use_cache: bool = True) -> dict | None:
    store = _unwrap_store(store_or_repo)
    if store is None or not hasattr(store, "get"):
        return None
    key = (id(store), owner)
    now = time.monotonic()
    can_cache = use_cache and _cache_allowed()
    if can_cache:
        with _CACHE_LOCK:
            cached = _ROW_CACHE.get(key)
            if cached is not None and now - cached[0] < _CACHE_TTL_SECONDS:
                return cached[1]
    record_id = SETTING_PREFIX + owner
    try:
        try:
            row = store.get("settings", record_id, owner)
        except TypeError:
            row = store.get("settings", record_id)
    except Exception:
        row = None
    valid = row if isinstance(row, dict) and row.get("kind") == RECORD_KIND else None
    if valid is None and owner != "owner":
        try:
            try:
                owner_row = store.get("settings", SETTING_PREFIX + "owner", "owner")
            except TypeError:
                owner_row = store.get("settings", SETTING_PREFIX + "owner")
        except Exception:
            owner_row = None
        if isinstance(owner_row, dict) and owner_row.get("kind") == RECORD_KIND:
            valid = owner_row
    if valid is None and hasattr(store, "list"):
        try:
            candidates = [
                r
                for r in (store.list("settings") or [])
                if isinstance(r, dict) and r.get("kind") == RECORD_KIND
            ]
        except Exception:
            candidates = []
        if candidates:
            candidates.sort(key=lambda r: str(r.get("updated_at") or ""), reverse=True)
            valid = candidates[0]
    if can_cache:
        with _CACHE_LOCK:
            _ROW_CACHE[key] = (now, valid)
    return valid


def _normalize_public_url(raw: str, *, store_or_repo=None, owner: str = "owner") -> str:
    text = (raw or "").strip().rstrip("/")
    if not text:
        return ""
    if "://" not in text:
        text = "https://" + text
    try:
        parsed = urlsplit(text)
        port = parsed.port
    except ValueError as exc:
        raise APIError("FIZGIG_SETUP_INPUT", "原生 Fizgig 域名或端口格式无效", 422) from exc
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or port == 0:
        raise APIError("FIZGIG_SETUP_INPUT", "原生 Fizgig 网页域名必须是有效的 http(s):// 源地址", 422)
    if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in {"", "/"}:
        raise APIError("FIZGIG_SETUP_INPUT", "原生 Fizgig 网页域名请只填写协议和域名（不要带路径、参数或账号密码）", 422)
    if parsed.scheme == "http" and not native_config._is_local_hostname(parsed.hostname):
        raise APIError("FIZGIG_SETUP_INPUT", "独立域名请使用 HTTPS，本机调试可使用 localhost 或回环地址", 422)
    normalized = f"{parsed.scheme.lower()}://{parsed.netloc.lower()}".rstrip("/")
    if gateway_hosts_overlap(normalized, settings.site_url):
        raise APIError(
            "FIZGIG_SETUP_INPUT",
            f"原生 Fizgig 域名不能与 Studio 主站地址（{settings.site_url}）相同，请使用独立子域名",
            422,
        )
    if store_or_repo is not None:
        native_url = native_config.public_url(store_or_repo, owner)
        if gateway_hosts_overlap(normalized, native_url):
            raise APIError(
                "FIZGIG_SETUP_INPUT",
                f"原生 Fizgig 域名不能与原生 ComfyUI 域名（{native_url}）相同，请使用独立子域名",
                422,
            )
    return normalized


def _bind_port() -> int:
    raw = os.getenv("BIND_PORT", "8788").strip()
    return int(raw) if raw.isdigit() else 8788


def _normalize_listen_port(raw: Any, *, store_or_repo=None, owner: str = "owner") -> int | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise APIError("FIZGIG_SETUP_INPUT", "独立端口必须是 1024–65535 之间的整数", 422)
    try:
        port = int(raw)
    except (TypeError, ValueError) as exc:
        raise APIError("FIZGIG_SETUP_INPUT", "独立端口必须是 1024–65535 之间的整数", 422) from exc
    if port < 1024 or port > 65535:
        raise APIError("FIZGIG_SETUP_INPUT", "独立端口必须在 1024–65535 范围内", 422)
    main_port = _bind_port()
    if port == main_port:
        raise APIError("FIZGIG_SETUP_INPUT", f"独立端口不能与 Studio 主端口（{main_port}）相同", 422)
    if settings.studio_internal_relay_port and port == int(settings.studio_internal_relay_port):
        raise APIError("FIZGIG_SETUP_INPUT", f"独立端口不能与内部 SSH 中继端口（{settings.studio_internal_relay_port}）冲突", 422)
    store = _unwrap_store(store_or_repo)
    if store is not None:
        from app import native_api

        n_port = native_api.policy(store, owner).get("listen_port")
        if n_port and int(n_port) == port:
            raise APIError("FIZGIG_SETUP_INPUT", f"独立端口 {port} 已被原生 ComfyUI 独立端口占用，请换一个端口", 422)
    return port


def resolve(
    store_or_repo=None,
    owner: str = "owner",
    *,
    use_cache: bool = True,
) -> ResolvedFizgigConfig:
    store = _unwrap_store(store_or_repo)
    can_cache = use_cache and _cache_allowed()
    cache_key = (id(store) if store is not None else None, owner)
    now = time.monotonic()
    if can_cache:
        with _CACHE_LOCK:
            cached = _RESOLVED_CACHE.get(cache_key)
            if cached is not None and now - cached[0] < _CACHE_TTL_SECONDS:
                return cached[1]

    row = _load_db_row(store_or_repo, owner, use_cache=use_cache)
    has_db = row is not None

    env_url = (settings.lora_fizgig_public_url or "").strip().rstrip("/")
    env_port = int(settings.lora_fizgig_listen_port or 0) or None
    env_allow_lan = bool(settings.lora_fizgig_allow_lan)

    if has_db:
        mode = str(row.get("entry_mode") or "").strip().lower()
        db_url = str(row.get("public_url") or "").strip().rstrip("/")
        raw_port = row.get("listen_port")
        db_port = int(raw_port) if isinstance(raw_port, (int, float)) and not isinstance(raw_port, bool) and int(raw_port) > 0 else None
        allow_lan = bool(row.get("allow_lan", False))
        if mode == "domain" and db_url:
            resolved = ResolvedFizgigConfig(
                entry_mode="domain",
                public_url=db_url,
                public_url_source="encrypted_database",
                listen_port=None,
                listen_port_source="unconfigured",
                allow_lan=False,
                has_db_override=True,
                updated_at=row.get("updated_at"),
            )
        elif mode == "port" and db_port:
            resolved = ResolvedFizgigConfig(
                entry_mode="port",
                public_url="",
                public_url_source="unconfigured",
                listen_port=db_port,
                listen_port_source="encrypted_database",
                allow_lan=allow_lan,
                has_db_override=True,
                updated_at=row.get("updated_at"),
            )
        else:
            resolved = ResolvedFizgigConfig(
                entry_mode="unconfigured",
                public_url="",
                public_url_source="unconfigured",
                listen_port=None,
                listen_port_source="unconfigured",
                allow_lan=False,
                has_db_override=True,
                updated_at=row.get("updated_at"),
            )
    else:
        if env_url:
            resolved = ResolvedFizgigConfig(
                entry_mode="domain",
                public_url=env_url,
                public_url_source="environment",
                listen_port=env_port,
                listen_port_source="environment" if env_port else "unconfigured",
                allow_lan=env_allow_lan,
                has_db_override=False,
                updated_at=None,
            )
        elif env_port:
            resolved = ResolvedFizgigConfig(
                entry_mode="port",
                public_url="",
                public_url_source="unconfigured",
                listen_port=env_port,
                listen_port_source="environment",
                allow_lan=env_allow_lan,
                has_db_override=False,
                updated_at=None,
            )
        else:
            resolved = ResolvedFizgigConfig(
                entry_mode="unconfigured",
                public_url="",
                public_url_source="unconfigured",
                listen_port=None,
                listen_port_source="unconfigured",
                allow_lan=False,
                has_db_override=False,
                updated_at=None,
            )

    # A legacy setting or a changed SITE_URL must never take over the main site.
    if resolved.entry_mode == "domain":
        try:
            conflict = gateway_hosts_overlap(resolved.public_url, settings.site_url) or gateway_hosts_overlap(
                resolved.public_url, native_config.public_url(store, owner)
            )
        except ValueError:
            conflict = True
        if conflict:
            resolved = replace(resolved, entry_mode="unconfigured", public_url="")

    if can_cache:
        with _CACHE_LOCK:
            _RESOLVED_CACHE[cache_key] = (now, resolved)
    return resolved


def public_url(store_or_repo=None, owner: str = "owner") -> str:
    return resolve(store_or_repo, owner).effective_public_url


def dedicated_host_url(store_or_repo=None, owner: str = "owner") -> str:
    cfg = resolve(store_or_repo, owner)
    return cfg.public_url if cfg.entry_mode == "domain" else ""


def _active_session_locked(repo, owner: str) -> bool:
    store = _unwrap_store(repo)
    if store is None:
        return False
    try:
        sess = TrainRepository(store).get_active_fizgig_session(owner)
        return bool(sess and sess.get("state") in ACTIVE_FIZGIG_SESSION_STATES)
    except Exception:
        return False


def ensure_no_active_session(repo, owner: str) -> None:
    if _active_session_locked(repo, owner):
        raise APIError(
            "FIZGIG_SESSION_ACTIVE",
            "当前已有运行中的原生 Fizgig 会话，请先关闭会话再修改或清除访问入口配置",
            409,
        )


def _drive_storage_connected(repo, owner: str) -> bool:
    # storage_account() also returns a deterministic ID before the first OAuth grant.
    try:
        account_id = ModelLibrary(repo, owner).storage_account()
        if not account_id:
            return False
        account = repo.get("accounts", account_id, owner)
        if account and account.get("archived"):
            return False
        auth = GoogleService(repo, owner, account_id=account_id).status()
        return bool((auth.get("drive") or {}).get("connected"))
    except Exception:
        return False


def public_setup(
    repo,
    owner: str = "owner",
    *,
    listener_status: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = resolve(repo, owner, use_cache=False)
    prereq = native_config._prerequisites(repo, owner)
    return {
        "enabled": bool(settings.lora_training_enabled and settings.lora_fizgig_native_enabled),
        "entry_mode": cfg.entry_mode,
        "configured": cfg.configured,
        "effective_public_url": cfg.effective_public_url,
        "has_db_override": cfg.has_db_override,
        "updated_at": cfg.updated_at,
        "site_url": (settings.site_url or "").strip().rstrip("/"),
        "native_comfy_url": native_config.public_url(repo, owner),
        "bind_port": _bind_port(),
        "suggested_port": DEFAULT_SUGGESTED_PORT,
        "pinned_commit": settings.lora_fizgig_commit,
        "active_session_locked": _active_session_locked(repo, owner),
        "listener": listener_status or {"active": False, "host": None, "port": None, "error": None},
        "values": {
            "public_url": cfg.public_url,
            "listen_port": cfg.listen_port,
            "allow_lan": cfg.allow_lan,
        },
        "sources": {
            "public_url": cfg.public_url_source,
            "listen_port": cfg.listen_port_source,
        },
        "prerequisites": {
            **prereq,
            "lora_training_enabled": bool(settings.lora_training_enabled),
            "fizgig_native_enabled": bool(settings.lora_fizgig_native_enabled),
            "drive_storage_configured": _drive_storage_connected(repo, owner),
        },
    }


def validate_setup_input(repo, owner: str, body: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise APIError("FIZGIG_SETUP_INPUT", "请求体必须是 JSON 对象", 422)
    entry_mode = str(body.get("entry_mode") or "").strip().lower()
    if entry_mode not in {"domain", "port"}:
        raise APIError("FIZGIG_SETUP_INPUT", "请选择访问模式：独立 HTTPS 域名（domain）或独立本地端口（port）", 422)
    if entry_mode == "domain":
        normalized_url = _normalize_public_url(str(body.get("public_url") or ""), store_or_repo=repo, owner=owner)
        if not normalized_url:
            raise APIError("FIZGIG_SETUP_INPUT", "请填写原生 Fizgig 独立网页域名（例如 https://fizgig.example.com）", 422)
        return {
            "entry_mode": "domain",
            "public_url": normalized_url,
            "listen_port": None,
            "allow_lan": False,
        }
    port = _normalize_listen_port(body.get("listen_port"), store_or_repo=repo, owner=owner)
    if port is None:
        raise APIError("FIZGIG_SETUP_INPUT", "独立本地端口模式下请填写 1024–65535 范围内的端口号", 422)
    return {
        "entry_mode": "port",
        "public_url": "",
        "listen_port": port,
        "allow_lan": bool(body.get("allow_lan", False)),
    }


def persist_setup(repo, owner: str, validated: dict[str, Any]) -> dict[str, Any]:
    store = _unwrap_store(repo)
    if store is None:
        raise APIError("FIZGIG_SETUP_ERROR", "存储未初始化", 500)
    record_id = SETTING_PREFIX + owner
    payload = {
        "kind": RECORD_KIND,
        "entry_mode": validated["entry_mode"],
        "public_url": validated["public_url"],
        "listen_port": validated["listen_port"],
        "allow_lan": bool(validated["allow_lan"]),
        "updated_at": utc_isoformat(utcnow()),
    }
    if store.get("settings", record_id, owner) is None:
        store.create("settings", owner, payload, record_id=record_id)
    else:
        store.update("settings", record_id, payload, owner)
    invalidate_cache(store)
    return payload


def clear_setup(repo, owner: str) -> ResolvedFizgigConfig:
    store = _unwrap_store(repo)
    if store is not None:
        record_id = SETTING_PREFIX + owner
        if store.get("settings", record_id, owner) is not None:
            try:
                store.delete("settings", record_id, owner)
            except KeyError:
                pass
            invalidate_cache(store)
    return resolve(repo, owner, use_cache=False)


def _is_forbidden_probe_host(host: str) -> bool:
    h = (host or "").strip().lower().strip("[]")
    if not h or h in {"localhost", "127.0.0.1", "::1", "0.0.0.0"} or h.endswith(".local") or h.endswith(".internal"):
        return True
    try:
        addr = ipaddress.ip_address(h)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        return not addr.is_global
    except ValueError:
        return False


def diagnose_setup(
    repo,
    owner: str,
    *,
    relay_listening: bool | None = None,
    listener_status: dict[str, Any] | None = None,
    client: httpx.Client | None = None,
) -> dict[str, Any]:
    cfg = resolve(repo, owner, use_cache=False)
    prereq = native_config._prerequisites(repo, owner)
    checks: list[dict[str, Any]] = []

    # 1. Feature switches
    if settings.lora_training_enabled and settings.lora_fizgig_native_enabled:
        checks.append({
            "id": "feature_flags",
            "label": "炼丹与原生 Fizgig 开关",
            "status": "pass",
            "detail": "LORA_TRAINING_ENABLED 与 LORA_FIZGIG_NATIVE_ENABLED 均已开启",
        })
    else:
        checks.append({
            "id": "feature_flags",
            "label": "炼丹与原生 Fizgig 开关",
            "status": "fail",
            "detail": "服务端关闭了炼丹或原生 Fizgig 开关",
            "hint": "请检查服务器 .env 中的 LORA_TRAINING_ENABLED=1 与 LORA_FIZGIG_NATIVE_ENABLED=1。",
        })

    # 2. Real GPU switch
    if prereq["real_gpu_enabled"]:
        checks.append({
            "id": "real_gpu",
            "label": "真实 GPU 开关",
            "status": "pass",
            "detail": "GPU_REAL_ENABLED=1 已开启",
        })
    else:
        checks.append({
            "id": "real_gpu",
            "label": "真实 GPU 开关",
            "status": "warn",
            "detail": "当前为离线/模拟模式（GPU_REAL_ENABLED=0）",
            "hint": "若需连接真实 Colab 显卡，请在服务器 .env 中设置 GPU_REAL_ENABLED=1 后重启。",
        })

    # 3. Native SSH eligible accounts + Drive storage
    from .native_admission import candidate_error

    eligible = prereq["native_ssh_eligible_accounts"]
    reasons = (item["reason_code"] for item in prereq["native_ssh_account_eligibility"].values())
    drive_connected = _drive_storage_connected(repo, owner)

    if eligible > 0 and drive_connected:
        checks.append({
            "id": "accounts",
            "label": "Colab Native SSH 与 Drive 账号",
            "status": "pass",
            "detail": f"已有 {eligible} 个 Native SSH 合格账号，且已绑定 Google Drive 存储账号",
        })
    elif not drive_connected:
        checks.append({
            "id": "accounts",
            "label": "Colab Native SSH 与 Drive 账号",
            "status": "fail",
            "detail": "尚未绑定 Google Drive 模型库存储账号",
            "hint": "请前往「设置 → Google 账号」连接 Google Drive，用于同步训练产物与数据集。",
        })
    else:
        checks.append({
            "id": "accounts",
            "label": "Colab Native SSH 与 Drive 账号",
            "status": "fail",
            "detail": candidate_error(reasons).message,
            "hint": "原生 Fizgig 仅支持 Native SSH 隧道，请完成 Colab CLI 隧道授权并确保账户有正 CU 余额。",
        })

    # 4. Native SSH runtime & relay
    from . import native_relay, native_ssh

    reachable = (
        bool(relay_listening) and native_relay.check_local_relay()
        if settings.studio_internal_relay_port
        else (not native_relay.docker_environment() and native_ssh.api_manager is not None)
    )
    runtime_ok = prereq["native_ssh_supported"] and bool(settings.encryption_key) and reachable
    checks.append({
        "id": "native_ssh_runtime",
        "label": "Native SSH 隧道运行环境",
        "status": "pass" if runtime_ok else "fail",
        "detail": "Native SSH 传输、密钥与内部中继均已就绪" if runtime_ok else "请检查 SSH 依赖、ENCRYPTION_KEY 与内部中继监听",
    })

    # 5. Gateway entry check
    if cfg.entry_mode == "domain" and cfg.public_url:
        parsed = urlsplit(cfg.public_url)
        host = parsed.hostname or ""
        if _is_forbidden_probe_host(host):
            checks.append({
                "id": "gateway_entry",
                "label": "独立域名反代入口",
                "status": "warn",
                "detail": f"已保存地址 {cfg.public_url}（非公网域名，跳过外网连通性探测）",
                "hint": "请确认反向代理已将该域名转发至本机 Studio 端口，并保留 Host 请求头。",
            })
        else:
            try:
                infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80), type=socket.SOCK_STREAM)
                non_global = False
                for info in infos:
                    raw_ip = info[4][0].split("%", 1)[0]
                    addr = ipaddress.ip_address(raw_ip)
                    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
                        addr = addr.ipv4_mapped
                    if not addr.is_global:
                        non_global = True
                        break
                if non_global:
                    checks.append({
                        "id": "gateway_entry",
                        "label": "独立域名反代入口",
                        "status": "warn",
                        "detail": f"域名 {host} 解析到内网地址，跳过外网探测",
                    })
                else:
                    own_client = client is None
                    http = client or httpx.Client(timeout=8.0, follow_redirects=False, trust_env=False)
                    try:
                        resp = http.get(f"{cfg.public_url}/")
                        body_text = ""
                        try:
                            body_text = resp.text[:400]
                        except Exception:
                            body_text = ""
                        if resp.status_code == 401 and ("UNAUTHENTICATED" in body_text or "Studio" in body_text):
                            checks.append({
                                "id": "gateway_entry",
                                "label": "独立域名反代入口",
                                "status": "pass",
                                "detail": f"公网域名 {cfg.public_url} 已正确路由到 Studio Fizgig 反代网关（HTTP 401 未登录拦截，符合预期）",
                            })
                        elif resp.status_code in {401, 403, 404, 503}:
                            checks.append({
                                "id": "gateway_entry",
                                "label": "独立域名反代入口",
                                "status": "warn",
                                "detail": f"公网域名 {cfg.public_url} 可访问（HTTP {resp.status_code}），但响应体未匹配标准 Fizgig 鉴权网关",
                                "hint": "请检查 Nginx/Caddy 是否正确透传 Host 请求头，并转发到 Studio 主端口。",
                            })
                        else:
                            checks.append({
                                "id": "gateway_entry",
                                "label": "独立域名反代入口",
                                "status": "warn",
                                "detail": f"访问 {cfg.public_url} 返回 HTTP {resp.status_code}，可能尚未指向 Studio Fizgig 网关",
                                "hint": "请复制向导中的 Nginx/Caddy 反代片段并重载反向代理服务。",
                            })
                    except httpx.HTTPError as exc:
                        checks.append({
                            "id": "gateway_entry",
                            "label": "独立域名反代入口",
                            "status": "fail",
                            "detail": f"无法连接到 {cfg.public_url}：{type(exc).__name__}",
                            "hint": "请确认 DNS 记录、TLS 证书与 Nginx/Caddy 反代配置已生效。",
                        })
                    finally:
                        if own_client:
                            http.close()
            except OSError:
                checks.append({
                    "id": "gateway_entry",
                    "label": "独立域名反代入口",
                    "status": "fail",
                    "detail": f"域名 {host} DNS 解析失败",
                    "hint": "请先在 DNS 服务商添加指向本服务器的 A/AAAA/CNAME 记录。",
                })
    elif cfg.entry_mode == "port" and cfg.listen_port:
        active = bool((listener_status or {}).get("active")) and (listener_status or {}).get("port") == cfg.listen_port
        err = (listener_status or {}).get("error")
        if active:
            host_label = (listener_status or {}).get("host") or ("0.0.0.0" if cfg.allow_lan else "127.0.0.1")
            checks.append({
                "id": "gateway_entry",
                "label": "独立本地端口监听",
                "status": "pass",
                "detail": f"独立端口 {host_label}:{cfg.listen_port} 正在运行（访问地址：{cfg.effective_public_url}）",
            })
        else:
            checks.append({
                "id": "gateway_entry",
                "label": "独立本地端口监听",
                "status": "fail",
                "detail": err or f"独立端口 {cfg.listen_port} 当前未在监听",
                "hint": "请确认端口未被其他进程占用，然后重新点击「保存并预检」。",
            })
    else:
        checks.append({
            "id": "gateway_entry",
            "label": "原生 Fizgig 访问入口",
            "status": "fail",
            "detail": "尚未配置独立域名或独立本地端口",
            "hint": "请选择一种访问模式并保存配置。",
        })

    ok_flag = all(item["status"] in {"pass", "warn", "skip"} for item in checks)
    has_warnings = any(item["status"] == "warn" for item in checks)
    return {
        "ok": ok_flag,
        "has_warnings": has_warnings,
        "checks": checks,
        "checked_at": utc_isoformat(utcnow()),
    }
