"""Studio control plane for native ComfyUI. Data plane lives on its own host, subpath, or port."""
import asyncio
import json
import logging
import re
import threading
import time
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote as url_quote
from urllib.parse import urlsplit
from uuid import uuid4

import httpx
from fastapi import APIRouter, Body, Depends, Query, Request

from . import native_api, native_model_api
from .api_access import build_access_urls, get_or_create_path_code, peek_path_code, reset_path_code
from .common import APIError, admin, current_user, ok
from .config import settings
from .gpu import (
    allocation_retry,
    native,
    native_config,
    native_external_adoption,
    native_form,
    native_output_attribution,
    native_presets,
    native_restart,
    native_workflow_prefs,
    native_workspace,
    recovery,
)
from .gpu.colab import RUNTIME_MISSING, RUNTIME_MISSING_MESSAGE
from .job_history import job_timing_details
from .native_proxy import get_native_gateway
from .port_listeners import probe_port_available
from .security import sign_session

router = APIRouter(prefix="/api/gpu/native")
log = logging.getLogger(__name__)

_ORIGINAL_ASYNC_CLIENT = httpx.AsyncClient
_TELEMETRY_CACHE_TTL = 4.0
_TELEMETRY_LOCK = threading.Lock()
_TELEMETRY_CACHE: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}
_FREE_MEMORY_SETTLE_DELAYS = (0.35, 0.55)
_FREE_MEMORY_SIGNIFICANT_DROP_BYTES = 64 * 1024 * 1024
_PENDING_WORKFLOW_PREP_TTL = 7200.0
_PENDING_WORKFLOW_PREP_MAX = 256
_PENDING_WORKFLOW_PREP_LOCK = threading.Lock()
_PENDING_WORKFLOW_PREPS: dict[tuple[str, str, str], dict[str, Any]] = {}


def _register_pending_workflow_prep(
    owner_id: str,
    lease_id: str,
    job_id: str,
    *,
    source: str,
    path: str,
    drive_account_id: str | None,
) -> None:
    if not job_id:
        return
    now = time.monotonic()
    cutoff = now - _PENDING_WORKFLOW_PREP_TTL
    with _PENDING_WORKFLOW_PREP_LOCK:
        stale = [k for k, v in _PENDING_WORKFLOW_PREPS.items() if v["created_at"] < cutoff]
        for k in stale:
            _PENDING_WORKFLOW_PREPS.pop(k, None)
        while len(_PENDING_WORKFLOW_PREPS) >= _PENDING_WORKFLOW_PREP_MAX:
            _PENDING_WORKFLOW_PREPS.pop(next(iter(_PENDING_WORKFLOW_PREPS)), None)
        _PENDING_WORKFLOW_PREPS[(owner_id, lease_id, job_id)] = {
            "source": source,
            "path": path,
            "drive_account_id": drive_account_id,
            "created_at": now,
        }


def _pop_pending_workflow_prep(owner_id: str, lease_id: str, job_id: str) -> dict[str, Any] | None:
    if not job_id:
        return None
    with _PENDING_WORKFLOW_PREP_LOCK:
        return _PENDING_WORKFLOW_PREPS.pop((owner_id, lease_id, job_id), None)


def invalidate_telemetry_cache(owner_id: str | None = None, instance_id: str | None = None) -> None:
    with _TELEMETRY_LOCK:
        if owner_id is None and instance_id is None:
            _TELEMETRY_CACHE.clear()
            return
        for key in list(_TELEMETRY_CACHE):
            key_owner, key_inst = key
            if owner_id is not None and key_owner != owner_id:
                continue
            if instance_id is not None and key_inst != str(instance_id):
                continue
            _TELEMETRY_CACHE.pop(key, None)


@asynccontextmanager
async def _http_client(app, *, timeout: float | None = None):
    if app is not None and httpx.AsyncClient is _ORIGINAL_ASYNC_CLIENT:
        yield get_native_gateway(app).http_client()
        return
    kwargs = {"timeout": timeout} if timeout is not None else {}
    async with httpx.AsyncClient(trust_env=False, **kwargs) as client:
        yield client


def _int_or_none(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None


def _parse_telemetry(
    lease: dict,
    storage_cfg: dict,
    stats_payload: dict | None,
    queue_payload: dict | None,
    state_payload: dict | None,
) -> dict[str, Any] | None:
    if not isinstance(stats_payload, dict) or not isinstance(stats_payload.get("system"), dict):
        return None
    system = stats_payload["system"]
    devices = stats_payload.get("devices")
    device = None
    if isinstance(devices, list) and devices:
        device = next(
            (d for d in devices if isinstance(d, dict) and str(d.get("type") or "").lower() in {"cuda", "mps", "xpu"}),
            devices[0] if isinstance(devices[0], dict) else None,
        )

    vram_total = _int_or_none(device.get("vram_total")) if device else None
    vram_free = _int_or_none(device.get("vram_free")) if device else None
    vram_used = max(0, vram_total - vram_free) if vram_total is not None and vram_free is not None else None
    torch_vram_total = _int_or_none(device.get("torch_vram_total")) if device else None
    torch_vram_free = _int_or_none(device.get("torch_vram_free")) if device else None
    torch_vram_used = (
        max(0, torch_vram_total - torch_vram_free)
        if torch_vram_total is not None and torch_vram_free is not None
        else None
    )

    ram_total = _int_or_none(system.get("ram_total"))
    ram_free = _int_or_none(system.get("ram_free"))
    ram_used = max(0, ram_total - ram_free) if ram_total is not None and ram_free is not None else None

    queue_running = None
    queue_pending = None
    if isinstance(queue_payload, dict):
        running = queue_payload.get("queue_running")
        pending = queue_payload.get("queue_pending")
        if isinstance(running, list):
            queue_running = len(running)
        if isinstance(pending, list):
            queue_pending = len(pending)

    disk_free = _int_or_none(state_payload.get("disk_free_bytes")) if isinstance(state_payload, dict) else None
    disk_total = _int_or_none(state_payload.get("disk_total_bytes")) if isinstance(state_payload, dict) else None
    disk_used = _int_or_none(state_payload.get("disk_used_bytes")) if isinstance(state_payload, dict) else None
    if disk_used is None and disk_total is not None and disk_free is not None:
        disk_used = max(0, disk_total - disk_free)
    drive_sync = state_payload.get("drive_sync") if isinstance(state_payload, dict) and isinstance(state_payload.get("drive_sync"), dict) else None
    state_busy = state_payload.get("busy") if isinstance(state_payload, dict) else None
    busy_reason = state_payload.get("busy_reason") if isinstance(state_payload, dict) else None
    if not busy_reason and ((queue_running or 0) > 0 or (queue_pending or 0) > 0):
        busy_reason = "queue"
        state_busy = True

    return {
        "sampled_at": time.time(),
        "instance_id": lease.get("instance_id"),
        "account_id": lease.get("account_id"),
        "gpu_name": str(device.get("name")) if device and device.get("name") else None,
        "vram_total_bytes": vram_total,
        "vram_free_bytes": vram_free,
        "vram_used_bytes": vram_used,
        "torch_vram_total_bytes": torch_vram_total,
        "torch_vram_free_bytes": torch_vram_free,
        "torch_vram_used_bytes": torch_vram_used,
        "ram_total_bytes": ram_total,
        "ram_free_bytes": ram_free,
        "ram_used_bytes": ram_used,
        "queue_running": queue_running,
        "queue_pending": queue_pending,
        "busy": bool(state_busy) if state_busy is not None else bool((queue_running or 0) or (queue_pending or 0)),
        "busy_reason": busy_reason,
        "disk_free_bytes": disk_free,
        "disk_total_bytes": disk_total,
        "disk_used_bytes": disk_used,
        "disk_min_free_gb": int(settings.native_comfy_local_min_free_gb),
        "drive_sync": drive_sync,
        "model_storage_mode": storage_cfg.get("model_storage_mode"),
        "cache_gb": storage_cfg.get("cache_gb"),
        "comfyui_version": system.get("comfyui_version"),
        "pytorch_version": system.get("pytorch_version"),
    }


async def _fetch_native_telemetry(
    repo, owner_id: str, lease: dict, *, force_refresh: bool = False, app=None
) -> dict[str, Any] | None:
    cache_key = (owner_id, str(lease.get("instance_id") or lease.get("id") or ""))
    now = time.monotonic()
    if not force_refresh:
        with _TELEMETRY_LOCK:
            cached = _TELEMETRY_CACHE.get(cache_key)
            if cached and now - cached[0] < _TELEMETRY_CACHE_TTL:
                return cached[1]

    try:
        url, headers = await native.backend_async(repo, owner_id, lease, app)
    except APIError:
        return None

    async def _get_json(client: httpx.AsyncClient, path: str) -> dict | None:
        try:
            resp = await client.get(url + path, headers=headers, timeout=8)
            if resp.status_code == 200:
                data = resp.json()
                return data if isinstance(data, dict) else None
        except (httpx.HTTPError, ValueError):
            pass
        return None

    try:
        async with _http_client(app, timeout=8) as client:
            stats_data, queue_data, state_data = await asyncio.gather(
                _get_json(client, "/system_stats"),
                _get_json(client, "/queue"),
                _get_json(client, "/studio_native/state"),
            )
    except httpx.HTTPError:
        return None

    storage_cfg = await asyncio.to_thread(native.lease_storage, repo, lease)
    telemetry = _parse_telemetry(lease, storage_cfg, stats_data, queue_data, state_data)
    if telemetry is not None:
        with _TELEMETRY_LOCK:
            _TELEMETRY_CACHE[cache_key] = (time.monotonic(), telemetry)
    return telemetry


def _listener_status(app):
    mgr = getattr(app.state, "port_listeners", None)
    return mgr.status("native") if mgr else {"active": False, "host": None, "port": None, "error": None}


def _access_metadata(store, owner: str, pol: dict) -> tuple[str | None, dict]:
    code = (
        get_or_create_path_code(store, f"native-api:{owner}", owner)
        if pol.get("auth_mode") in {"url_path", "local_open"}
        else peek_path_code(store, f"native-api:{owner}", owner)
    )
    urls = build_access_urls(
        kind="native",
        auth_mode=pol.get("auth_mode", "strict"),
        path_code=code,
        listen_port=pol.get("listen_port"),
        dedicated_url=native_config.public_url(store, owner),
        allow_lan=bool(pol.get("allow_lan")),
    )
    return code, urls


@router.get("/setup")
def get_setup(request: Request, user=Depends(current_user)):
    admin(user)
    response = ok(native_config.public_setup(request.app.state.repo, user["id"]), request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.put("/setup")
def save_setup(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    response = ok(native_config.save_setup(request.app.state.repo, user["id"], body), request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.delete("/setup")
def clear_setup(request: Request, user=Depends(current_user)):
    admin(user)
    response = ok(native_config.clear_setup(request.app.state.repo, user["id"]), request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/setup/diagnose")
async def diagnose_setup(request: Request, body: dict | None = None, user=Depends(current_user)):
    admin(user)
    result = await asyncio.to_thread(
        native_config.diagnose_setup, request.app.state.repo, user["id"],
        connection_mode=(body or {}).get("connection_mode"),
        relay_listening=getattr(request.app.state, "native_ssh_relay_listening", None),
    )
    response = ok(result, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/api-settings")
def api_settings(request: Request, user=Depends(current_user)):
    admin(user)
    owner = user["id"]
    repo = request.app.state.repo
    pol = native_api.policy(repo.store, owner)
    path_code, urls = _access_metadata(repo.store, owner, pol)
    keys = repo.store.list(native_api.KEYS, owner)
    starts = [job for job in repo.list("jobs", owner) if job.get("native_api_key_id")]
    return ok({
        "policy": pol,
        "url": native_config.public_url(repo.store, owner),
        "path_code": path_code,
        "urls": urls,
        "listener": _listener_status(request.app),
        "keys": [native_api.public_key(row) for row in keys],
        "recent_starts": [{"job_id": job["id"], "key_id": job["native_api_key_id"],
                           "state": job["state"], "created_at": job["created_at"]} for job in starts[:10]],
    }, request)


@router.put("/api-settings")
async def update_api_settings(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    owner = user["id"]
    repo = request.app.state.repo
    prev_pol = await asyncio.to_thread(native_api.policy, repo.store, owner)
    values = await asyncio.to_thread(native_api.validate_policy, repo, owner, body)
    mgr = getattr(request.app.state, "port_listeners", None)
    if mgr is not None:
        await mgr.apply("native", values["listen_port"], allow_lan=values["allow_lan"], strict=True)
    elif values["listen_port"] is not None:
        probe_port_available(values["listen_port"], allow_lan=values["allow_lan"])
    try:
        saved = await asyncio.to_thread(native_api.persist_policy, repo.store, owner, values)
    except Exception:
        if mgr is not None:
            await mgr.apply(
                "native",
                prev_pol.get("listen_port"),
                allow_lan=bool(prev_pol.get("allow_lan")),
                strict=False,
            )
        raise
    return ok(saved, request)


@router.post("/api-settings/reset-code")
def rotate_native_path_code(request: Request, user=Depends(current_user)):
    admin(user)
    owner = user["id"]
    store = request.app.state.repo.store
    pol = native_api.policy(store, owner)
    code = reset_path_code(store, f"native-api:{owner}", owner)
    urls = build_access_urls(
        kind="native",
        auth_mode=pol.get("auth_mode", "strict"),
        path_code=code,
        listen_port=pol.get("listen_port"),
        dedicated_url=native_config.public_url(store, owner),
        allow_lan=bool(pol.get("allow_lan")),
    )
    response = ok({"path_code": code, "urls": urls}, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/api-keys", status_code=201)
def create_api_key(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    response = ok(native_api.create_key(request.app.state.repo.store, user["id"], body), request, 201)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.patch("/api-keys/{key_id}")
def update_api_key(key_id: str, body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    store, owner = request.app.state.repo.store, user["id"]
    if set(body) != {"auto_start"} or type(body["auto_start"]) is not bool:
        raise APIError("NATIVE_API_INPUT", "开机权限无效")
    with store.admission_lock() as acquired:
        if not acquired:
            raise APIError("NATIVE_API_BUSY", "暂无法更新接入 Key，请重试", 503)
        row = store.get(native_api.KEYS, key_id, owner)
        if not row or row.get("revoked_at"):
            raise APIError("NATIVE_API_NOT_FOUND", "有效接入 Key 不存在", 404)
        row = store.update(native_api.KEYS, key_id, body, owner)
    return ok(native_api.public_key(row), request)


@router.delete("/api-keys/{key_id}")
def revoke_api_key(key_id: str, request: Request, user=Depends(current_user)):
    admin(user)
    return ok(native_api.revoke_key(request.app.state.repo.store, user["id"], key_id), request)


def _extract_api_graph_node_classes(api_graph: Mapping[str, Any] | None) -> list[str]:
    """Return sorted unique ComfyUI class_type names referenced by an API prompt graph."""
    if not isinstance(api_graph, Mapping):
        return []
    prompt = api_graph.get("prompt")
    graph = prompt if isinstance(prompt, Mapping) else api_graph
    classes: set[str] = set()
    for node in graph.values():
        if isinstance(node, Mapping):
            cls_name = node.get("class_type")
            if isinstance(cls_name, str) and cls_name.strip():
                classes.add(cls_name.strip())
    return sorted(classes)


async def _fetch_scoped_object_info(
    client: httpx.AsyncClient,
    base: str,
    headers: Mapping[str, str],
    node_classes: Iterable[str],
    *,
    per_node_timeout: float = 4.0,
    total_timeout: float = 8.0,
    concurrency: int = 4,
) -> tuple[dict[str, Any], bool]:
    """Fetch /object_info/{node_class} per class to avoid blocking ComfyUI's event loop with full /object_info."""
    unique_classes = sorted({str(c).strip() for c in node_classes if isinstance(c, str) and str(c).strip()})
    if not unique_classes:
        return {}, False

    base_clean = base.rstrip("/")
    sem = asyncio.Semaphore(max(1, concurrency))
    merged: dict[str, Any] = {}
    any_succeeded = False

    async def _fetch_one(cls_name: str) -> None:
        nonlocal any_succeeded
        encoded = url_quote(cls_name, safe="")
        async with sem:
            try:
                resp = await client.get(
                    f"{base_clean}/object_info/{encoded}",
                    headers=headers,
                    timeout=per_node_timeout,
                )
            except Exception:
                return
        if not resp.is_success:
            return
        try:
            payload = resp.json()
        except Exception:
            return
        if isinstance(payload, dict):
            any_succeeded = True
            for key, val in payload.items():
                if isinstance(key, str) and isinstance(val, dict):
                    merged[key] = val

    tasks = [asyncio.create_task(_fetch_one(cls_name)) for cls_name in unique_classes]
    try:
        async with asyncio.timeout(total_timeout):
            await asyncio.gather(*tasks, return_exceptions=True)
    except TimeoutError:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return merged, any_succeeded


async def fetch_live_native_object_info(
    app,
    repo: Any,
    owner_id: str,
    *,
    required: bool = False,
    node_classes: Iterable[str] | None = None,
) -> dict[str, Any] | None:
    """Fetch /object_info (scoped per class when node_classes is given) from the active ready native ComfyUI session."""
    lease = await asyncio.to_thread(native.active_lease, repo, owner_id)
    if not lease or not lease.get("native_ready") or native.restart_active(lease):
        if required:
            raise APIError("NATIVE_NOT_READY", "原生 ComfyUI 尚未就绪，无法自动拉取 /object_info", 409)
        return None
    scoped = [str(c).strip() for c in (node_classes or ()) if isinstance(c, str) and str(c).strip()]
    try:
        url, headers = await native.backend_async(repo, owner_id, lease, app)
        async with _http_client(app, timeout=30) as client:
            if scoped:
                data, any_ok = await _fetch_scoped_object_info(
                    client, url, headers, scoped, per_node_timeout=6.0, total_timeout=20.0
                )
                if not any_ok:
                    if required:
                        raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", "无法从原生 ComfyUI 拉取节点定义 /object_info", 502)
                    return None
                return data
            resp = await client.get(url + "/object_info", headers=headers, timeout=30)
            if not resp.is_success:
                if required:
                    raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", f"原生 ComfyUI /object_info 返回 HTTP {resp.status_code}", 502)
                return None
            data = resp.json()
            if not isinstance(data, dict):
                if required:
                    raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", "原生 ComfyUI /object_info 返回格式无效", 502)
                return None
            return data
    except APIError:
        raise
    except Exception as exc:
        if required:
            raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", f"无法从原生 ComfyUI 拉取 /object_info：{str(exc)[:160]}", 502) from exc
        return None


_PLACEHOLDER_RE = re.compile(r"%[A-Za-z0-9_]+%")


def _collect_markers(obj: Any, path: str = "") -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    if isinstance(obj, str):
        for match in _PLACEHOLDER_RE.finditer(obj):
            marker = match.group(0)
            found.append(
                {
                    "path": path,
                    "marker": marker,
                    "exact": obj == marker,
                    "known": marker in native_api.TEXT_MARKERS or marker in native_api.NUMBER_MARKERS,
                }
            )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            sub = f"{path}.{k}" if path else str(k)
            found.extend(_collect_markers(v, sub))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            found.extend(_collect_markers(item, f"{path}[{idx}]"))
    return found


def _substitute_sample_markers(graph: dict[str, Any]) -> dict[str, Any]:
    sample_text = {"%prompt%": "test prompt", "%negative_prompt%": "", "%nl%": "\n"}
    sample_num = {"%seed%": 42, "%width%": 1024, "%height%": 1024}

    def replace(val: Any) -> Any:
        if isinstance(val, str):
            if val in sample_num:
                return sample_num[val]
            if val in sample_text:
                return sample_text[val]
            out = val
            for marker, replacement in sample_text.items():
                out = out.replace(marker, replacement)
            return out
        if isinstance(val, dict):
            return {k: replace(v) for k, v in val.items()}
        if isinstance(val, list):
            return [replace(item) for item in val]
        return val

    return replace(graph)


@router.post("/api-check")
async def check_native_api_workflow(body: dict, request: Request, user=Depends(current_user)):
    """Validate a SillyTavern / Native Relay ComfyUI API workflow template."""
    admin(user)
    if not isinstance(body, dict):
        raise APIError("NATIVE_API_INPUT", "请求体必须是 JSON 对象")
    raw_workflow = body.get("workflow")
    if isinstance(raw_workflow, dict) and isinstance(raw_workflow.get("prompt"), dict):
        raw_workflow = raw_workflow["prompt"]
    if not native_api.is_graph(raw_workflow):
        raise APIError("NATIVE_API_INPUT", "请提供有效的 ComfyUI API 格式工作流 JSON")

    from .gpu.model_library import ModelLibrary
    from .gpu.native_template import build_native_st_template

    generated = None
    graph = raw_workflow
    if body.get("generate_template") is True:
        generated = build_native_st_template(
            raw_workflow,
            placeholders=body.get("placeholders"),
            include_nl=bool(body.get("include_nl")),
            prompt_placeholder=body.get("prompt_placeholder") if isinstance(body.get("prompt_placeholder"), str) else None,
        )
        graph = generated["template"]

    markers = _collect_markers(graph)
    unknown_markers = sorted({m["marker"] for m in markers if not m["known"]})
    known_markers = sorted({m["marker"] for m in markers if m["known"]})

    repo = request.app.state.repo
    store = repo.store
    owner = user["id"]

    # Check approved-mode compatibility if requested or configured.
    approved_check: dict[str, Any] = {"checked": False, "matched": None, "target": None, "reason": None}
    key_id = body.get("key_id")
    sample_graph = _substitute_sample_markers(graph)
    if key_id == "__weak__":
        pol = native_api.policy(store, owner)
        if pol.get("weak_workflow_mode") == "approved" and pol.get("weak_workflow"):
            approved_check["checked"] = True
            approved_check["target"] = "weak_workflow"
            try:
                native_api.weak_submission(pol, {"prompt": sample_graph})
                approved_check["matched"] = True
            except APIError as exc:
                approved_check["matched"] = False
                approved_check["reason"] = exc.message
    elif isinstance(key_id, str) and key_id.strip():
        key_row = store.get(native_api.KEYS, key_id.strip(), owner)
        if not key_row or key_row.get("revoked_at"):
            raise APIError("NATIVE_API_NOT_FOUND", "有效接入 Key 不存在", 404)
        approved_check["checked"] = True
        approved_check["target"] = f"key:{key_row['id']}"
        try:
            native_api.submission(key_row, {"prompt": sample_graph})
            approved_check["matched"] = True
        except APIError as exc:
            approved_check["matched"] = False
            approved_check["reason"] = exc.message

    def _inspect_models():
        lib = ModelLibrary(repo, owner)
        try:
            return lib.inspect_workflow({"prompt": sample_graph})
        finally:
            lib.close()

    model_inspection = await asyncio.to_thread(_inspect_models)

    live_nodes: dict[str, Any] = {"checked": False, "missing_classes": [], "ready": False}
    if body.get("check_live_nodes", True):
        used_classes = sorted({str(node["class_type"]) for node in graph.values()})
        live_info = await fetch_live_native_object_info(
            request.app, repo, owner, required=False, node_classes=used_classes
        )
        if isinstance(live_info, dict):
            missing_classes = [cls for cls in used_classes if cls not in live_info]
            live_nodes = {"checked": True, "ready": True, "missing_classes": missing_classes}

    warnings: list[str] = []
    if not known_markers:
        warnings.append("工作流中未检测到任何酒馆占位符（如 %prompt%、%negative_prompt%、%seed%、%width%、%height%）")
    if unknown_markers:
        warnings.append(f"检测到原生限定模式未识别的占位符：{', '.join(unknown_markers)}（可信模式透传不受影响）")
    if live_nodes["checked"] and live_nodes["missing_classes"]:
        warnings.append(f"当前运行中的原生 ComfyUI 缺少节点：{', '.join(live_nodes['missing_classes'])}")
    if not model_inspection.get("models_ready"):
        warnings.append("工作流仍有未在模型库就绪的模型依赖")

    result: dict[str, Any] = {
        "ok": (
            (not live_nodes["checked"] or not live_nodes["missing_classes"])
            and (not approved_check["checked"] or approved_check["matched"] is True)
        ),
        "valid_graph": True,
        "node_count": len(graph),
        "warnings": warnings,
        "compatibility_warnings": model_inspection.get("compatibility_warnings") or [],
        "known_markers": known_markers,
        "unknown_markers": unknown_markers,
        "approved_check": approved_check,
        "live_nodes": live_nodes,
        "models_ready": bool(model_inspection.get("models_ready")),
        "model_summary": model_inspection.get("summary"),
        "markers": markers,
        "model_inspection": model_inspection,
    }
    if generated is not None:
        result["template"] = generated["template"]
        result["template_bindings"] = generated["bindings"]
    return ok(result, request)


@router.get("/telemetry")
async def telemetry(request: Request, refresh: bool = False, user=Depends(current_user)):
    repo = request.app.state.repo
    lease = await asyncio.to_thread(native.active_lease, repo, user["id"])
    if not lease:
        return ok({"active": False, "ready": False, "restarting": False, "instance_id": None, "telemetry": None}, request)
    restarting = native.restart_active(lease)
    if not lease.get("native_ready") or restarting:
        return ok(
            {
                "active": True,
                "ready": False,
                "restarting": restarting,
                "instance_id": lease.get("instance_id"),
                "telemetry": None,
            },
            request,
        )
    data = await _fetch_native_telemetry(repo, user["id"], lease, force_refresh=refresh, app=request.app)
    return ok(
        {
            "active": True,
            "ready": data is not None,
            "restarting": False,
            "instance_id": lease.get("instance_id"),
            "telemetry": data,
        },
        request,
    )


def _freed_bytes(before: dict[str, Any] | None, after: dict[str, Any] | None, field: str) -> int | None:
    if not isinstance(before, dict) or not isinstance(after, dict):
        return None
    b_val = before.get(field)
    a_val = after.get(field)
    if type(b_val) is not int or type(a_val) is not int:
        return None
    return max(0, b_val - a_val)


@router.post("/free-memory")
async def free_memory(
    request: Request,
    body: dict[str, Any] | None = Body(default=None),
    user=Depends(current_user),
):
    payload = {} if body is None else body
    if not isinstance(payload, dict) or (set(payload) - {"unload_models", "free_memory"}):
        raise APIError("NATIVE_INPUT", "清理缓存参数无效", 422)
    unload_models = payload.get("unload_models", True)
    free_cache = payload.get("free_memory", True)
    if type(unload_models) is not bool or type(free_cache) is not bool or (not unload_models and not free_cache):
        raise APIError("NATIVE_INPUT", "unload_models 和 free_memory 必须为布尔值，且至少开启一项", 422)

    repo = request.app.state.repo
    owner_id = user["id"]
    lease = await asyncio.to_thread(native.active_lease, repo, owner_id)
    if not lease or not lease.get("native_ready"):
        raise APIError("NATIVE_NOT_READY", "原生 ComfyUI 尚未就绪，无法清理缓存", 409)
    if native.restart_active(lease):
        raise APIError("NATIVE_RESTARTING", "原生 ComfyUI 正在重启，请稍后再试", 409)

    url, headers = await native.backend_async(repo, owner_id, lease, request.app)
    before = await _fetch_native_telemetry(repo, owner_id, lease, force_refresh=True, app=request.app)
    queue_running = int(before.get("queue_running") or 0) if isinstance(before, dict) else 0
    deferred_by_queue = queue_running > 0

    try:
        async with _http_client(request.app, timeout=15) as client:
            resp = await client.post(
                url + "/free",
                headers={**headers, "Origin": url},
                json={"unload_models": unload_models, "free_memory": free_cache},
                timeout=15,
            )
            if not resp.is_success:
                raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", f"原生 ComfyUI 返回清理失败（HTTP {resp.status_code}）", 502)
    except APIError:
        raise
    except httpx.HTTPError as exc:
        raise APIError("NATIVE_UPSTREAM_UNAVAILABLE", "无法向原生 ComfyUI 发送清理指令，请确认实例连接正常", 502) from exc

    get_native_gateway(request.app).reset_workflow_fingerprint(lease.get("id"))
    invalidate_telemetry_cache(owner_id, lease.get("instance_id"))

    after: dict[str, Any] | None = None
    if not deferred_by_queue and _FREE_MEMORY_SETTLE_DELAYS:
        for delay in _FREE_MEMORY_SETTLE_DELAYS:
            if delay > 0:
                await asyncio.sleep(delay)
            after = await _fetch_native_telemetry(repo, owner_id, lease, force_refresh=True, app=request.app)
            vram_drop = _freed_bytes(before, after, "vram_used_bytes") or 0
            ram_drop = _freed_bytes(before, after, "ram_used_bytes") or 0
            if vram_drop >= _FREE_MEMORY_SIGNIFICANT_DROP_BYTES or ram_drop >= _FREE_MEMORY_SIGNIFICANT_DROP_BYTES:
                break
    else:
        after = await _fetch_native_telemetry(repo, owner_id, lease, force_refresh=True, app=request.app)

    response = ok(
        {
            "ok": True,
            "unload_models": unload_models,
            "free_memory": free_cache,
            "deferred_by_queue": deferred_by_queue,
            "before": before,
            "after": after,
            "vram_freed_bytes": _freed_bytes(before, after, "vram_used_bytes"),
            "ram_freed_bytes": _freed_bytes(before, after, "ram_used_bytes"),
        },
        request,
    )
    response.headers["Cache-Control"] = "no-store"
    return response


def _load_status_snapshot(repo, owner_id: str):
    from .gpu.specs import _instance_spec_key

    lease = native.active_lease(repo, owner_id)
    if lease is not None:
        restart_lease = lease
    elif hasattr(repo, "get_latest_native_restart_lease"):
        restart_lease = repo.get_latest_native_restart_lease(owner_id)
    else:
        restart_lease = max(
            (row for row in repo.list("leases", owner_id) if row.get("native_restart")),
            key=lambda row: row["native_restart"]["created_at"],
            default=None,
        )
    now = time.time()
    restart = native_restart.public_restart(restart_lease, now=now)
    if hasattr(repo, "get_latest_native_job"):
        job = repo.get_latest_native_job(owner_id)
    else:
        native_jobs = [j for j in repo.list("jobs", owner_id) if (j.get("snapshot") or {}).get("native_comfy")]
        job = max(native_jobs, key=lambda j: j.get("created_at") or "", default=None)
    last_instance_id = (job or {}).get("instance_id")
    lease_instance = repo.get("instances", lease.get("instance_id"), owner_id) if lease and lease.get("instance_id") else None
    instance = lease_instance or (repo.get("instances", last_instance_id, owner_id) if last_instance_id else None)

    standby_instance = None
    if (
        lease is not None
        and lease_instance is not None
        and lease_instance.get("native_bootstrap_failed") is True
        and not lease.get("native_ready")
        and lease.get("state") == "idle"
        and lease_instance.get("state") == "retained_idle"
    ):
        idle_deadline = lease_instance.get("idle_deadline_at") or lease.get("idle_deadline_at")
        if idle_deadline is None or now < float(idle_deadline):
            standby_instance = {
                "instance_id": lease_instance["id"],
                "account_id": lease_instance.get("account_id"),
                "account_alias": lease_instance.get("account_alias_snapshot"),
                "spec": _instance_spec_key(lease_instance),
                "gpu_reported": lease_instance.get("gpu_reported"),
                "idle_deadline_at": idle_deadline,
                "remaining_seconds": max(0, int(round(float(idle_deadline) - now))) if idle_deadline is not None else None,
                "error": lease_instance.get("native_bootstrap_error") or (job or {}).get("error_message"),
                "runtime_origin": lease_instance.get("runtime_origin") or lease.get("runtime_origin"),
                "adopted_at": lease_instance.get("adopted_at") or lease.get("adopted_at"),
                "adopted_endpoint_hint": lease_instance.get("adopted_endpoint_hint") or lease.get("adopted_endpoint_hint"),
            }

    job_events = (
        repo.list_events_for_job(owner_id, job["id"], asc=False)
        if job and hasattr(repo, "list_events_for_job")
        else ([e for e in repo.list("events", owner_id) if e.get("job_id") == job["id"]] if job else [])
    )
    reader = None if native.secret_file is native._default_secret_file else native.secret_file
    ncfg = native_config.resolve(repo, owner_id, use_cache=True, file_reader=reader, strict_decrypt=False)
    model_storage = (
        native.lease_storage(repo, lease)
        if lease and standby_instance is None
        else (native.model_storage(job.get("execution_policy")) if job and job["state"] not in native.TERMINAL else None)
    )
    can_restart_base = bool(lease and standby_instance is None) and native_restart.can_restart(repo, lease)
    probe_backend = bool(lease and standby_instance is None and lease.get("native_ready") and not native.restart_active(lease))
    rec_plan = recovery.public_plan(recovery.latest_plan_for_pool(repo, owner_id, "native"))
    return (
        lease,
        restart,
        job,
        instance,
        job_events,
        ncfg,
        model_storage,
        can_restart_base,
        probe_backend,
        rec_plan,
        now,
        standby_instance,
    )


def _extract_probe_error(response) -> tuple[str | None, str | None]:
    if isinstance(response, httpx.ReadTimeout):
        return (
            "NATIVE_COMFY_TIMEOUT",
            "连接通道正常，但原生 ComfyUI 响应超时（可能正在执行重负载操作），请稍候自动恢复",
        )
    if not isinstance(response, httpx.Response):
        return None, None
    try:
        payload = response.json()
    except (ValueError, TypeError):
        payload = None
    if isinstance(payload, dict):
        code = payload.get("error_code")
        message = payload.get("error_message")
        nested = payload.get("error")
        if isinstance(nested, dict):
            code = code or nested.get("code")
            message = message or nested.get("message")
        if isinstance(code, str) and code.strip() and isinstance(message, str) and message.strip():
            return code.strip(), message.strip()
        if isinstance(message, str) and message.strip():
            return "NATIVE_TUNNEL_UNREACHABLE", message.strip()
    if response.status_code >= 400:
        return "NATIVE_TUNNEL_UNREACHABLE", f"原生实例仍在运行，但连接通道暂时不可达（HTTP {response.status_code}）"
    return None, None


@router.get("/status")
async def status(request: Request, user=Depends(current_user)):
    repo = request.app.state.repo
    (
        lease,
        restart,
        job,
        instance,
        job_events,
        ncfg,
        model_storage,
        can_restart_base,
        probe_backend,
        rec_plan,
        now,
        standby_instance,
    ) = await asyncio.to_thread(_load_status_snapshot, repo, user["id"])
    reclaimed = bool(instance and instance.get("state") == "deleted"
                     and instance.get("remote_delete_source") == RUNTIME_MISSING)
    ready = False
    disk = {}
    drive_sync: dict[str, Any] | None = (
        lease.get("native_drive_sync")
        if isinstance(lease, dict) and isinstance(lease.get("native_drive_sync"), dict)
        else None
    )
    tunnel_error_code: str | None = None
    tunnel_error: str | None = None
    if probe_backend:
        try:
            url, headers = await native.backend_async(repo, user["id"], lease, request.app)
            async with _http_client(request.app, timeout=8) as client:
                if lease.get("native_model_storage") or native.resolve_lease_connection_mode(lease) == native.SSH:
                    stats_res, metrics_res = await asyncio.gather(
                        client.get(url + "/system_stats", headers=headers, timeout=8),
                        client.get(url + "/studio_native/state", headers=headers, timeout=8),
                        return_exceptions=True,
                    )
                    if not isinstance(stats_res, Exception):
                        ready = stats_res.status_code == 200 and isinstance(stats_res.json().get("system"), dict)
                    if native.resolve_lease_connection_mode(lease) == native.SSH and (isinstance(metrics_res, Exception) or not metrics_res.is_success):
                        ready = False
                    if ready and not isinstance(metrics_res, Exception) and metrics_res.is_success:
                        state = metrics_res.json()
                        if native.resolve_lease_connection_mode(lease) == native.SSH:
                            ready = state.get("lease_id") == lease["id"]
                            if not ready:
                                tunnel_error_code = "NATIVE_SSH_LEASE_MISMATCH"
                                tunnel_error = "ComfyUI 运行时租约校验失败"
                        disk = {
                            k: state[k]
                            for k in ("disk_free_bytes", "disk_total_bytes", "disk_used_bytes")
                            if type(state.get(k)) is int
                        }
                        if "disk_used_bytes" not in disk and "disk_total_bytes" in disk and "disk_free_bytes" in disk:
                            disk["disk_used_bytes"] = max(0, disk["disk_total_bytes"] - disk["disk_free_bytes"])
                        if isinstance(state.get("drive_sync"), dict):
                            drive_sync = state["drive_sync"]
                    if not ready and not tunnel_error:
                        for candidate in (metrics_res, stats_res):
                            err_code, err_msg = _extract_probe_error(candidate)
                            if err_msg:
                                tunnel_error_code, tunnel_error = err_code, err_msg
                                break
                else:
                    response = await client.get(url + "/system_stats", headers=headers, timeout=8)
                    ready = response.status_code == 200 and isinstance(response.json().get("system"), dict)
                    if not ready:
                        tunnel_error_code, tunnel_error = _extract_probe_error(response)
        except APIError as exc:
            tunnel_error_code = exc.code
            tunnel_error = exc.message
        except httpx.ReadTimeout:
            tunnel_error_code = "NATIVE_COMFY_TIMEOUT"
            tunnel_error = "连接通道正常，但原生 ComfyUI 响应超时（可能正在执行重负载操作），请稍候自动恢复"
        except (httpx.HTTPError, ValueError, AttributeError):
            tunnel_error_code = "NATIVE_TUNNEL_UNREACHABLE"
            tunnel_error = "原生实例仍在运行，但连接通道暂时不可达"
        if not ready and not tunnel_error:
            tunnel_error_code = tunnel_error_code or "NATIVE_TUNNEL_UNREACHABLE"
            tunnel_error = "原生实例仍在运行，但连接通道暂时不可达"
        if not ready:
            log.warning(
                "native_status_degraded lease=%s mode=%s error_code=%s",
                lease.get("id") if lease else None,
                native.resolve_lease_connection_mode(lease) if lease else None,
                tunnel_error_code,
            )
    timing_details = job_timing_details(job, job_events, now=now) if job else {}
    timings = {
        name: value["seconds"]
        for name, value in timing_details.items()
        if value.get("status") == "completed" and value.get("seconds") is not None
    }
    gpu_reported = (job or {}).get("gpu_reported") or (lease or {}).get("gpu_reported") or (instance or {}).get("gpu_reported")
    can_restart = ready and can_restart_base
    status_drive_account = native.resolve_lease_drive_account_id(repo, user["id"], lease=lease, job=job)
    if status_drive_account is None:
        try:
            preferred_acc = native_workspace._preferred_native_drive_account(repo, user["id"])
            status_drive_account, _ = native_workspace.resolve_owner_drive_account(
                repo, user["id"], preferred_account_id=preferred_acc
            )
        except Exception:
            status_drive_account = None
    saved_plugins = repo.store.get("settings", native.plugin_settings_key(user["id"], status_drive_account), user["id"]) or {}
    offline_pending = saved_plugins.get("offline_pending")
    has_pending_offline_plugins = bool(
        isinstance(offline_pending, dict)
        and offline_pending.get("generation")
        and offline_pending.get("generation") != (saved_plugins.get("manifest") or {}).get("generation")
    )
    resolved_state = job["state"] if job else "stopped"
    resolved_ready = False if standby_instance is not None else ready
    active_tunnel_error_code = tunnel_error_code if (probe_backend and not resolved_ready) else None
    active_tunnel_error = tunnel_error if (probe_backend and not resolved_ready) else None
    resolved_error_code = (job or {}).get("error_code") or active_tunnel_error_code
    resolved_error = (
        RUNTIME_MISSING_MESSAGE if reclaimed
        else ((job or {}).get("error_message") or active_tunnel_error)
    )
    ssh_eligibility = (
        (await asyncio.to_thread(native_config._prerequisites, repo, user["id"]))["native_ssh_account_eligibility"]
        if ncfg.connection_mode == native.SSH else None
    )
    configured = ncfg.tunnel_configured or (
        ncfg.connection_mode == native.CLOUDFLARE and not ncfg.has_db_override and ncfg.any_configured
    )
    runtime_origin = (
        (lease or {}).get("runtime_origin")
        or (instance or {}).get("runtime_origin")
        or (job or {}).get("runtime_origin")
    )
    adopted_at = (
        (lease or {}).get("adopted_at")
        or (instance or {}).get("adopted_at")
        or (job or {}).get("adopted_at")
    )
    adopted_endpoint_hint = (
        (lease or {}).get("adopted_endpoint_hint")
        or (instance or {}).get("adopted_endpoint_hint")
        or (job or {}).get("adopted_endpoint_hint")
    )
    inst_state = (instance or {}).get("state")
    release_unverified = bool(
        (
            inst_state in {"releasing", "deleting", "cleanup_pending", "quarantined"}
            and not (instance or {}).get("runtime_deleted")
        )
        or (
            (job or {}).get("state") in {"cleaning_up", "cleanup_pending"}
            and not (instance or {}).get("runtime_deleted")
        )
        or bool((instance or {}).get("remote_delete_unconfirmed"))
    )
    return ok({"configured": configured,
               "external_adoption_enabled": native_external_adoption.external_adoption_enabled(),
               "runtime_origin": runtime_origin,
               "adopted_at": adopted_at,
               "adopted_endpoint_hint": adopted_endpoint_hint,
               "release_unverified": release_unverified,
               "tunnel_configured": ncfg.tunnel_configured,
               "connection_configured": ncfg.tunnel_configured,
               "connection_mode": ncfg.connection_mode,
               "native_ssh_account_eligibility": ssh_eligibility,
               "active_connection_mode": native.resolve_lease_connection_mode(lease) if lease else None,
               "web_ui_configured": ncfg.web_ui_configured,
               "url": ncfg.native_comfy_url,
               "timeouts": native.timeout_options(), "model_storage_defaults": native.model_storage_defaults(),
               "model_storage_known": not lease or bool(lease.get("native_model_storage")),
               "model_storage": model_storage, "disk": disk, "drive_sync": drive_sync,
               "local_storage_policy": {
                   "auto_cleanup_enabled": bool(settings.native_comfy_local_auto_cleanup),
                   "min_free_gb": int(settings.native_comfy_local_min_free_gb),
               },
               "ready": resolved_ready, "instance_id": lease.get("instance_id") if lease else None,
               "job_id": job["id"] if job else None, "state": resolved_state,
               "stage": (job or {}).get("stage"), "gpu_reported": gpu_reported,
               "timings": timings, "timing_details": timing_details,
               "restart": restart, "can_restart": can_restart,
               "has_pending_offline_plugins": has_pending_offline_plugins,
               "recovery": rec_plan,
               "allocation_retry": allocation_retry.public_allocation_retry((job or {}).get("allocation_retry")),
               "auto_select_account": bool((job or {}).get("auto_select_account")),
               "self_heal": (lease or {}).get("native_self_heal"),
               "standby_instance": standby_instance,
               "reason": RUNTIME_MISSING if reclaimed else None,
               "error_code": resolved_error_code,
               "error": resolved_error,
               "tunnel_error_code": active_tunnel_error_code,
               "tunnel_error": active_tunnel_error,
               "events": [{"message": e.get("message"), "state": e.get("state"), "created_at": e.get("created_at")}
                          for e in job_events[:30]]}, request)


@router.post("/restart", status_code=202)
def restart(body: dict, request: Request, user=Depends(current_user)):
    if set(body) != {"instance_id"}:
        raise APIError("NATIVE_INPUT", "必须提供当前原生实例 ID", 422)
    restart_id = native_restart.submit(request.app.state.repo, user["id"], body["instance_id"],
                                       request.headers.get("Idempotency-Key"))
    return ok({"restart_id": restart_id}, request, 202)


@router.post("/start", status_code=202)
def start(body: dict, request: Request, user=Depends(current_user)):
    unknown = set(body) - {"account_id", "account_selection_strategy", "spec", "instance_id", "plugin_generation",
                           "retain_idle_minutes", "max_runtime_minutes", "max_allocation_attempts",
                           "migration_validation_job_id", *native.model_storage()}
    if unknown:
        raise APIError("NATIVE_INPUT", "不支持的启动参数", 422)
    job = native.admit(request.app.state.repo, user["id"], body, request.headers.get("Idempotency-Key"))
    return ok({"job_id": job["id"], "state": job["state"], "warnings": job.get("warnings") or []}, request, 202)


@router.get("/external-runtimes")
async def list_external_runtimes(
    request: Request,
    account_id: str = Query(..., min_length=1),
    user=Depends(current_user),
):
    result = await asyncio.to_thread(
        native_external_adoption.discover_external_runtimes,
        request.app.state.repo,
        user["id"],
        account_id,
    )
    response = ok(result, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/adopt", status_code=202)
async def adopt_external_runtime(body: dict, request: Request, user=Depends(current_user)):
    result = await asyncio.to_thread(
        native_external_adoption.adopt_external_runtime,
        request.app.state.repo,
        user["id"],
        body,
        request.headers.get("Idempotency-Key"),
    )
    response = ok(result, request, 202)
    response.headers["Cache-Control"] = "no-store"
    return response


def _local_lease(request, owner):
    repo = request.app.state.repo
    lease = native.active_lease(repo, owner)
    if not lease or not lease.get("native_ready") or native.lease_storage(repo, lease)["model_storage_mode"] != "local":
        raise APIError("NATIVE_NOT_LOCAL", "请先启动本地模型模式的原生 ComfyUI", 409)
    return repo, lease


@router.get("/workflows")
async def list_workflows(request: Request, refresh: bool = False, user=Depends(current_user)):
    repo, lease = await asyncio.to_thread(_local_lease, request, user["id"])
    base, auth = await native.backend_async(repo, user["id"], lease, request.app)
    suffix = "/workflows?refresh=1" if refresh else "/workflows"
    async with _http_client(request.app) as client:
        result = await native_model_api.rpc(client, "GET", base, native_model_api.headers(base, auth, lease, repo=repo), suffix)
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], lease=lease
    )
    prefs = await asyncio.to_thread(native_workflow_prefs.load_prefs, repo, user["id"], drive_account_id)
    merged = native_workflow_prefs.merge_workflows_with_prefs(result.get("workflows") or [], prefs)
    response = ok(
        {
            **result,
            "workflows": merged["workflows"],
            "categories": merged["categories"],
            "drive_account_id": drive_account_id,
        },
        request,
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@router.get("/workflow-prefs")
async def get_workflow_prefs(
    request: Request,
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    if account_id is not None and (not account_id.strip() or len(account_id) > 128):
        raise APIError("WORKFLOW_PREFS_INVALID", "account_id 格式无效", 422)
    repo = request.app.state.repo
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], account_id=account_id
    )
    prefs = await asyncio.to_thread(native_workflow_prefs.load_prefs, repo, user["id"], drive_account_id)
    response = ok(prefs, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.patch("/workflow-prefs")
async def patch_workflow_prefs(body: dict, request: Request, user=Depends(current_user)):
    if not isinstance(body, dict):
        raise APIError("WORKFLOW_PREFS_INVALID", "请求体格式无效", 422)
    account_id = _optional_account_id(body)
    repo = request.app.state.repo
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], account_id=account_id
    )
    updated = await asyncio.to_thread(
        native_workflow_prefs.update_prefs,
        repo,
        user["id"],
        body,
        drive_account_id=drive_account_id,
    )
    response = ok(updated, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/workflows", status_code=201)
async def save_workflow(body: dict, request: Request, user=Depends(current_user)):
    repo, lease = await asyncio.to_thread(_local_lease, request, user["id"])
    if (set(body) - {"name", "workflow", "overwrite"}
            or not isinstance(body.get("name"), str) or not body["name"].strip()
            or not isinstance(body.get("workflow"), dict)
            or not isinstance(body.get("overwrite", False), bool)):
        raise APIError("NATIVE_MODEL_INPUT", "请提供有效的工作流名称和 JSON 对象", 422)
    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        async with _http_client(request.app) as client:
            result = await native_model_api.rpc(
                client, "POST", base, native_model_api.headers(base, auth, lease, repo=repo), "/workflows",
                body={"name": body["name"], "workflow": body["workflow"], "overwrite": body.get("overwrite", False)},
            )
        await asyncio.to_thread(native_workspace.invalidate_workspace_cache, user["id"], repo=repo)
        saved_path = (result.get("path") if isinstance(result, dict) else None) or body["name"]
        drive_acct = await asyncio.to_thread(
            native_workflow_prefs.resolve_drive_account_id, repo, user["id"], lease=lease,
        )
        await asyncio.to_thread(
            native_workflow_prefs.upsert_cached_api_doc,
            repo,
            user["id"],
            saved_path,
            body["workflow"],
            drive_account_id=drive_acct,
        )
        return ok(result, request, 201)
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)


@router.delete("/workflows")
async def delete_workflow(source: str, path: str, request: Request, user=Depends(current_user)):
    repo, lease = await asyncio.to_thread(_local_lease, request, user["id"])
    if source != "warmup" or not isinstance(path, str) or not path.strip():
        raise APIError("NATIVE_MODEL_INPUT", "仅允许移除已保存的 API 预热工作流", 422)
    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        async with _http_client(request.app) as client:
            result = await native_model_api.rpc(
                client, "POST", base, native_model_api.headers(base, auth, lease, repo=repo), "/workflows/delete",
                body={"source": source, "path": path},
            )
        await asyncio.to_thread(native_workspace.invalidate_workspace_cache, user["id"], repo=repo)
        drive_acct = await asyncio.to_thread(
            native_workflow_prefs.resolve_drive_account_id, repo, user["id"], lease=lease,
        )
        await asyncio.to_thread(
            native_workflow_prefs.remove_cached_api_doc, repo, user["id"], path, drive_account_id=drive_acct,
        )
        await asyncio.to_thread(
            native_workflow_prefs.clear_bindings_for_api_path, repo, user["id"], path, drive_account_id=drive_acct,
        )
        await asyncio.to_thread(
            native_workflow_prefs.remove_workflow_prefs, repo, user["id"], [("warmup", path)], drive_account_id=drive_acct,
        )
        return ok(result, request)
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)


def _valid_workflow_ref(ref):
    return (isinstance(ref, dict) and set(ref) == {"source", "path"}
            and ref.get("source") in {"comfy", "warmup"}
            and isinstance(ref.get("path"), str) and bool(ref["path"].strip()))


def _merge_explicit_model_deps(
    caller_deps: Any,
    auto_deps: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Combine caller-supplied explicit model dependencies with verified preset HF sources."""
    merged: list[dict[str, Any]] = list(caller_deps) if isinstance(caller_deps, list) else []
    if not auto_deps:
        return merged
    seen: set[tuple[str, str]] = set()
    for item in merged:
        if isinstance(item, dict) and isinstance(item.get("category"), str) and isinstance(item.get("name"), str):
            seen.add((item["category"].strip().lower(), item["name"].strip().lower()))
    for item in auto_deps:
        key = (str(item.get("category") or "").strip().lower(), str(item.get("name") or "").strip().lower())
        if key not in seen:
            seen.add(key)
            merged.append(item)
    return merged


@router.post("/model-preparation", status_code=202)
async def prepare_models(body: dict, request: Request, user=Depends(current_user)):
    repo, lease = await asyncio.to_thread(_local_lease, request, user["id"])
    has_workflow = "workflow" in body
    has_ref = "workflow_ref" in body
    if (set(body) - {"workflow", "workflow_ref", "dependencies"}
            or has_workflow == has_ref
            or (has_workflow and not isinstance(body.get("workflow"), dict))
            or (has_ref and not _valid_workflow_ref(body.get("workflow_ref")))):
        raise APIError("NATIVE_MODEL_INPUT", "请提供工作流 JSON 或选择 Drive 工作流，并可附带显式模型依赖", 422)
    workflow = None
    workflow_ref = body.get("workflow_ref")
    auto_explicit: list[dict[str, Any]] = []
    if has_workflow:
        workflow = body["workflow"]
        if "prompt" not in workflow and "workflow" not in workflow:
            workflow = {"workflow": workflow} if "nodes" in workflow else {"prompt": workflow}
        api_candidate = _extract_pure_api_graph(workflow.get("prompt") if isinstance(workflow, dict) else None)
        if api_candidate:
            auto_explicit = native_presets.explicit_dependencies_for_graph(api_candidate)
    elif workflow_ref is not None:
        try:
            drive_account_id = await asyncio.to_thread(
                native_workflow_prefs.resolve_drive_account_id, repo, user["id"], lease=lease
            )
            prefs = await asyncio.to_thread(
                native_workflow_prefs.load_prefs, repo, user["id"], drive_account_id
            )
            wsrc = workflow_ref["source"]
            wpath = workflow_ref["path"]
            pref_item = (prefs.get("items") or {}).get(native_workflow_prefs.workflow_key(wsrc, wpath)) or {}
            preset_id = pref_item.get("preset_id")
            api_candidate = None
            api_lookup_path = wpath if wsrc == "warmup" else pref_item.get("bound_api_path")
            if api_lookup_path:
                cached = await asyncio.to_thread(
                    native_workflow_prefs.get_cached_api_doc,
                    repo,
                    user["id"],
                    api_lookup_path,
                    drive_account_id=drive_account_id,
                )
                if isinstance(cached, dict) and isinstance(cached.get("api_graph"), dict):
                    api_candidate = cached["api_graph"]
            if api_candidate is None and preset_id:
                preset_doc = native_presets.get_preset(preset_id)
                if preset_doc:
                    api_candidate = preset_doc["api_graph"]
            if api_candidate:
                auto_explicit = native_presets.explicit_dependencies_for_graph(
                    api_candidate,
                    preset_id=preset_id,
                )
        except Exception:
            auto_explicit = []
    effective_deps = _merge_explicit_model_deps(body.get("dependencies", []), auto_explicit)
    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        async with _http_client(request.app) as client:
            result = await native_model_api.start(
                client, base, native_model_api.headers(base, auth, lease, repo=repo), repo, lease,
                workflow, effective_deps, visual=True, workflow_ref=workflow_ref,
            )
        if workflow_ref is not None:
            try:
                drive_account_id = await asyncio.to_thread(
                    native_workflow_prefs.resolve_drive_account_id, repo, user["id"], lease=lease
                )
                job_id = str(result.get("id") or "").strip() if isinstance(result, dict) else ""
                if isinstance(result, dict) and result.get("state") == "ready":
                    await asyncio.to_thread(
                        native_workflow_prefs.record_workflow_prepared,
                        repo,
                        user["id"],
                        workflow_ref["source"],
                        workflow_ref["path"],
                        drive_account_id=drive_account_id,
                    )
                elif job_id:
                    _register_pending_workflow_prep(
                        user["id"],
                        str(lease.get("id") or ""),
                        job_id,
                        source=workflow_ref["source"],
                        path=workflow_ref["path"],
                        drive_account_id=drive_account_id,
                    )
            except Exception:
                pass
        return ok(result, request, 202)
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)


@router.get("/storage")
async def local_storage_overview(request: Request, user=Depends(current_user)):
    repo, lease = await asyncio.to_thread(_local_lease, request, user["id"])
    base, auth = await native.backend_async(repo, user["id"], lease, request.app)
    async with _http_client(request.app) as client:
        result = await native_model_api.rpc(
            client,
            "GET",
            base,
            native_model_api.headers(base, auth, lease, repo=repo),
            "/storage",
            timeout=30,
        )
    response = ok(result, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/storage/cleanup")
async def cleanup_local_storage(body: dict, request: Request, user=Depends(current_user)):
    if not isinstance(body, dict):
        raise APIError("NATIVE_STORAGE_INPUT", "请求体必须是有效的 JSON 对象", 422)
    allowed = {
        "models",
        "allow_wild",
        "evict_recoverable_lru",
        "clean_partials",
        "clean_comfy_temp",
        "clean_hf_cache",
        "unload_models_after",
    }
    unknown = set(body) - allowed
    if unknown:
        raise APIError("NATIVE_STORAGE_INPUT", "包含不支持的清理参数", 422)
    repo, lease = await asyncio.to_thread(_local_lease, request, user["id"])
    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        async with _http_client(request.app) as client:
            result = await native_model_api.rpc(
                client,
                "POST",
                base,
                native_model_api.headers(base, auth, lease, repo=repo),
                "/cleanup",
                body=body,
                timeout=60,
            )
        invalidate_telemetry_cache(user["id"], lease.get("instance_id"))
        response = ok(result, request)
        response.headers["Cache-Control"] = "no-store"
        return response
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)


@router.get("/model-preparation/{ident}")
async def model_preparation(ident: str, request: Request, user=Depends(current_user)):
    repo, lease = await asyncio.to_thread(_local_lease, request, user["id"])
    if ident != "latest" and not re.fullmatch(r"[0-9a-f]{32}", ident):
        raise APIError("NATIVE_MODEL_PREPARATION_MISSING", "准备记录不存在", 404)
    base, auth = await native.backend_async(repo, user["id"], lease, request.app)
    async with _http_client(request.app) as client:
        result = await native_model_api.rpc(client, "GET", base, native_model_api.headers(base, auth, lease, repo=repo),
                                            "/prepare/" + ident)
    if isinstance(result, dict):
        prep_state = result.get("state")
        resolved_id = str(result.get("id") or ("" if ident == "latest" else ident)).strip()
        if resolved_id and prep_state == "ready":
            pending = _pop_pending_workflow_prep(user["id"], str(lease.get("id") or ""), resolved_id)
            if pending is not None:
                try:
                    await asyncio.to_thread(
                        native_workflow_prefs.record_workflow_prepared,
                        repo,
                        user["id"],
                        pending["source"],
                        pending["path"],
                        drive_account_id=pending["drive_account_id"],
                    )
                except Exception:
                    pass
        elif resolved_id and prep_state in {"failed", "partial_disk_limit"}:
            _pop_pending_workflow_prep(user["id"], str(lease.get("id") or ""), resolved_id)
    return ok(result, request)


@router.post("/ticket")
def ticket(request: Request, user=Depends(current_user)):
    from .studio_sessions import studio_session_ref

    url = native_config.public_url(request.app.state.repo, user["id"])
    parsed = urlsplit(url)
    host = (parsed.hostname or "").lower()
    is_local_http = parsed.scheme == "http" and (host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".localhost"))
    if (parsed.scheme != "https" and not is_local_http) or not parsed.netloc or parsed.path or parsed.query or parsed.fragment:
        raise APIError("NATIVE_CONFIG", "NATIVE_COMFY_URL 必须为独立 HTTPS 源地址（或本机 http://*.localhost 地址）", 503)
    now = int(time.time())
    claims: dict = {
        "uid": user["id"],
        "aud": url,
        "purpose": "native-handoff",
        "jti": uuid4().hex,
        "iat": now,
        "exp": now + 60,
    }
    if not user.get("api_client"):
        authorization = request.headers.get("Authorization", "")
        raw_session = authorization[7:] if authorization.startswith("Bearer ") else request.cookies.get("studio_session", "")
        parent = studio_session_ref(getattr(request.app.state, "store", None), raw_session) if raw_session else None
        if parent is None:
            raise APIError("UNAUTHENTICATED", "主会话已失效，请重新登录 Studio", 401)
        claims["ss_id"] = parent["sid"]
        claims["ss_auth"] = parent["auth"]
        claims["ss_exp"] = parent["exp"]
        if parent.get("pw") is not None:
            claims["ss_pw"] = parent["pw"]
    return ok({"url": url + "/_studio/session", "ticket": sign_session(claims)}, request)


@router.get("/plugins")
def plugins(request: Request, user=Depends(current_user)):
    repo = request.app.state.repo
    lease = native.active_lease(repo, user["id"])
    online = False
    if lease and lease.get("native_ready"):
        try:
            native.sync_plugins(repo, lease)
            online = True
        except (httpx.HTTPError, ValueError, APIError):
            pass
    drive_account = native.resolve_lease_drive_account_id(repo, user["id"], lease=lease)
    if drive_account is None:
        try:
            preferred_acc = native_workspace._preferred_native_drive_account(repo, user["id"])
            drive_account, _ = native_workspace.resolve_owner_drive_account(
                repo, user["id"], preferred_account_id=preferred_acc
            )
        except Exception:
            drive_account = None
    saved = repo.store.get("settings", native.plugin_settings_key(user["id"], drive_account), user["id"]) or {}
    return ok({**saved.get("status", {}), "manifest": saved.get("manifest"), "history": saved.get("history", []),
               "offline": not online}, request)


def _require_bool(body: dict, field: str, default: bool = False) -> bool:
    if field not in body:
        return default
    val = body[field]
    if type(val) is not bool:
        raise APIError("WORKSPACE_INVALID_INPUT", f"{field} 必须为布尔值", 422)
    return val


def _optional_account_id(body: dict) -> str | None:
    if "account_id" not in body or body["account_id"] is None:
        return None
    val = body["account_id"]
    if not isinstance(val, str) or not val.strip() or len(val) > 128:
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    return val.strip()


@router.get("/workspace/overview")
async def workspace_overview(
    request: Request,
    refresh: bool = False,
    keep_history: int = Query(default=native_workspace.DEFAULT_KEEP_HISTORY, ge=1, le=native_workspace.MAX_HISTORY_ENTRIES),
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    admin(user)
    if account_id is not None and (not account_id.strip() or len(account_id) > 128):
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    data = await asyncio.to_thread(
        native_workspace.get_workspace_overview,
        request.app.state.repo,
        user["id"],
        refresh=refresh,
        keep_history=keep_history,
        account_id=account_id,
    )
    response = ok(data, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/workspace/workflows/action")
async def workspace_workflows_action(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("WORKSPACE_INVALID_INPUT", "请求体格式无效", 422)
    unknown = set(body) - {"action", "items", "overwrite", "trash_legacy", "also_plugins", "account_id"}
    if unknown:
        raise APIError("WORKSPACE_INVALID_INPUT", "包含不支持的参数字段", 422)
    overwrite = _require_bool(body, "overwrite", False)
    trash_legacy = _require_bool(body, "trash_legacy", False)
    also_plugins = body.get("also_plugins")
    if isinstance(also_plugins, dict) and "force_in_use" in also_plugins and type(also_plugins["force_in_use"]) is not bool:
        raise APIError("WORKSPACE_INVALID_INPUT", "also_plugins.force_in_use 必须为布尔值", 422)
    action_kwargs: dict[str, Any] = {
        "action": str(body.get("action") or ""),
        "items": body.get("items") or [],
        "overwrite": overwrite,
        "also_plugins": also_plugins,
        "account_id": _optional_account_id(body),
    }
    if "trash_legacy" in body:
        action_kwargs["trash_legacy"] = trash_legacy
    result = await asyncio.to_thread(
        native_workspace.apply_workflow_action,
        request.app.state.repo,
        user["id"],
        **action_kwargs,
    )
    return ok(result, request)


@router.post("/workspace/plugins/action")
async def workspace_plugins_action(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("WORKSPACE_INVALID_INPUT", "请求体格式无效", 422)
    unknown = set(body) - {"action", "paths", "force_in_use", "account_id"}
    if unknown:
        raise APIError("WORKSPACE_INVALID_INPUT", "包含不支持的参数字段", 422)
    if not isinstance(body.get("paths"), list):
        raise APIError("WORKSPACE_INVALID_INPUT", "paths 必须为数组", 422)
    force_in_use = _require_bool(body, "force_in_use", False)
    result = await asyncio.to_thread(
        native_workspace.apply_plugin_action,
        request.app.state.repo,
        user["id"],
        action=str(body.get("action") or ""),
        paths=body["paths"],
        force_in_use=force_in_use,
        account_id=_optional_account_id(body),
    )
    return ok(result, request)


@router.post("/workspace/plugins/rollback")
async def workspace_plugins_rollback(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    if not isinstance(body, dict) or not (set(body) - {"account_id"}) == {"generation"}:
        raise APIError("WORKSPACE_INVALID_INPUT", "必须提供 generation", 422)
    result = await asyncio.to_thread(
        native_workspace.rollback_plugins,
        request.app.state.repo,
        user["id"],
        generation=str(body.get("generation") or ""),
        account_id=_optional_account_id(body),
    )
    return ok(result, request)


@router.delete("/workspace/env-cache")
async def workspace_delete_env_cache(
    request: Request,
    all_caches: bool = Query(default=False, alias="all"),
    keys_query: list[str] | None = Query(default=None, alias="key"),
    account_id: str | None = Query(default=None),
    body: dict | None = Body(default=None),
    user=Depends(current_user),
):
    admin(user)
    keys = list(keys_query or [])
    delete_all = bool(all_caches)
    acct = account_id
    if acct is not None and (not acct.strip() or len(acct) > 128):
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    if body is not None:
        if not isinstance(body, dict):
            raise APIError("WORKSPACE_INVALID_INPUT", "请求体格式无效", 422)
        unknown = set(body) - {"keys", "all", "account_id"}
        if unknown:
            raise APIError("WORKSPACE_INVALID_INPUT", "包含不支持的参数字段", 422)
        if "keys" in body:
            if not isinstance(body["keys"], list):
                raise APIError("WORKSPACE_INVALID_INPUT", "keys 必须为数组", 422)
            keys.extend(body["keys"])
        if "all" in body:
            delete_all = _require_bool(body, "all", False) or delete_all
        body_acct = _optional_account_id(body)
        if body_acct is not None:
            acct = body_acct
    result = await asyncio.to_thread(
        native_workspace.delete_env_caches,
        request.app.state.repo,
        user["id"],
        keys=keys,
        delete_all=delete_all,
        account_id=acct,
    )
    return ok(result, request)


@router.post("/workspace/orphan-objects/cleanup")
async def workspace_cleanup_orphans(body: dict, request: Request, user=Depends(current_user)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("WORKSPACE_INVALID_INPUT", "请求体格式无效", 422)
    unknown = set(body) - {"keep_history", "dry_run", "account_id"}
    if unknown:
        raise APIError("WORKSPACE_INVALID_INPUT", "包含不支持的参数字段", 422)
    keep_history = body.get("keep_history", native_workspace.DEFAULT_KEEP_HISTORY)
    dry_run = _require_bool(body, "dry_run", False)
    result = await asyncio.to_thread(
        native_workspace.cleanup_orphan_objects,
        request.app.state.repo,
        user["id"],
        keep_history=keep_history,
        dry_run=dry_run,
        account_id=_optional_account_id(body),
    )
    return ok(result, request)


def _normalize_native_workflow_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise APIError("WORKFLOW_INVALID_PATH", "请提供有效的工作流文件名", 422)
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned.lower().endswith(".json"):
        cleaned = f"{cleaned}.json"
    return native_workspace._validate_workflow_relpath(cleaned)


@router.get("/workflows/content")
async def get_native_workflow_content(
    request: Request,
    path: str = Query(...),
    source: str = Query(default="comfy"),
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    from urllib.parse import quote as url_quote

    from .gpu.model_dependencies import _is_api_prompt_graph, _is_visual_workflow

    if account_id is not None and (not account_id.strip() or len(account_id) > 128):
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    relpath = native_workspace._validate_workflow_relpath(path)
    repo = request.app.state.repo

    # When Native ComfyUI is online and ready, prefer reading live comfy workflows from ComfyUI userdata.
    if source == "comfy" and account_id is None:
        lease = await asyncio.to_thread(native.active_lease, repo, user["id"])
        if (
            lease
            and lease.get("native_ready")
            and not lease.get("native_draining")
            and not native.restart_active(lease)
        ):
            try:
                base, auth = await native.backend_async(repo, user["id"], lease, request.app)
                encoded = url_quote(f"workflows/{relpath}", safe="")
                async with _http_client(request.app) as client:
                    resp = await client.get(
                        f"{base.rstrip('/')}/api/userdata/{encoded}",
                        headers=auth,
                        timeout=15.0,
                    )
                if resp.status_code == 200:
                    parsed = resp.json()
                    if isinstance(parsed, dict):
                        drive_account_id = await asyncio.to_thread(
                            native_workflow_prefs.resolve_drive_account_id, repo, user["id"], lease=lease
                        )
                        return ok(
                            {
                                "source": "comfy",
                                "path": relpath,
                                "workflow": parsed,
                                "is_ui_graph": _is_visual_workflow(parsed),
                                "is_api_graph": _is_api_prompt_graph(parsed),
                                "drive_account_id": drive_account_id,
                                "source_origin": "live_comfy",
                            },
                            request,
                        )
            except Exception:
                pass

    data = await asyncio.to_thread(
        native_workspace.read_workflow_content,
        repo,
        user["id"],
        source=source,
        path=relpath,
        account_id=account_id,
    )
    wf = data["workflow"]
    data["is_ui_graph"] = _is_visual_workflow(wf)
    data["is_api_graph"] = _is_api_prompt_graph(wf)
    return ok(data, request)


@router.post("/workflows/fetch-url")
async def fetch_native_workflow_url(body: dict, request: Request, user=Depends(current_user)):
    from .gpu import workflow_sources
    from .gpu.model_dependencies import _is_api_prompt_graph, _is_visual_workflow
    from .gpu.model_sources import ModelError, SourceHTTP, SourceNotFound

    if not isinstance(body, dict) or not isinstance(body.get("url"), str) or not body["url"].strip():
        raise APIError("WORKFLOW_URL_INVALID", "请提供有效的 HTTPS 工作流链接", 422)

    allow_preview = bool(body.get("allow_preview"))

    def _run():
        http = SourceHTTP()
        try:
            return workflow_sources.fetch_workflow_source(
                http,
                body["url"].strip(),
                allow_parameters_only=allow_preview,
                include_preview_thumbnail=True,
            )
        finally:
            http.close()

    try:
        fetched = await asyncio.to_thread(_run)
    except SourceNotFound as exc:
        raise APIError("WORKFLOW_URL_NOT_FOUND", str(exc), 404) from exc
    except ModelError as exc:
        raise APIError("WORKFLOW_URL_INVALID", str(exc), 422) from exc

    ui_graph = None
    api_graph = None
    extraction = None
    if fetched.get("kind") == "png":
        ext = fetched.get("image_extraction") or {}
        extraction = ext
        if _is_visual_workflow(ext.get("workflow")):
            ui_graph = ext["workflow"]
        if _is_api_prompt_graph(ext.get("prompt")):
            api_graph = ext["prompt"]
    else:
        payload = fetched.get("payload") or {}
        if _is_visual_workflow(payload):
            ui_graph = payload
        elif _is_api_prompt_graph(payload):
            api_graph = payload
        else:
            if _is_visual_workflow(payload.get("workflow")):
                ui_graph = payload["workflow"]
            if _is_api_prompt_graph(payload.get("prompt")):
                api_graph = payload["prompt"]
            elif _is_api_prompt_graph(payload.get("api_graph")):
                api_graph = payload["api_graph"]

    has_parameters_only = bool(
        allow_preview
        and fetched.get("kind") == "png"
        and isinstance(extraction, dict)
        and isinstance(extraction.get("parameters"), str)
        and extraction["parameters"].strip()
    )

    if ui_graph is None and api_graph is None and not has_parameters_only:
        raise APIError("WORKFLOW_INVALID_JSON", "链接内容不是有效的 ComfyUI 工作流（未检测到画布 JSON 或 API Prompt 图）", 422)

    fmt = (
        "both"
        if (ui_graph and api_graph)
        else ("ui" if ui_graph else ("api" if api_graph else "parameters"))
    )
    warnings = list(fetched.get("warnings") or [])
    if isinstance(extraction, dict) and isinstance(extraction.get("warnings"), list):
        for w in extraction["warnings"]:
            if isinstance(w, str) and w not in warnings:
                warnings.append(w)

    return ok(
        {
            "kind": fetched.get("kind"),
            "format": fmt,
            "workflow": ui_graph or api_graph,
            "ui_graph": ui_graph,
            "api_graph": api_graph,
            "extraction": extraction,
            "file_size": fetched.get("file_size"),
            "source_name": fetched.get("source_name"),
            "source_host": fetched.get("source_host"),
            "note": fetched.get("note"),
            "warnings": warnings,
            "preview_data_url": fetched.get("preview_data_url"),
        },
        request,
    )


async def _write_warmup_api_doc(
    request: Request,
    repo,
    owner_id: str,
    *,
    api_path: str,
    api_graph: dict[str, Any],
    overwrite: bool = True,
    account_id: str | None = None,
) -> dict[str, Any]:
    """Persist an API workflow JSON to Drive (`warmup/`) online or offline, AND immediately cache locally in SQLite."""
    relpath = _normalize_native_workflow_path(api_path)
    lease = await asyncio.to_thread(native.active_lease, repo, owner_id)
    if lease:
        if not lease.get("native_ready") or lease.get("native_draining") or native.restart_active(lease):
            raise APIError(
                "NATIVE_INSTANCE_TRANSITIONING",
                "原生 ComfyUI 正在启动、重启或停止中，请等待就绪后再写入 API 工作流",
                409,
                True,
            )
        write_id = uuid4().hex
        await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
        try:
            base, auth = await native.backend_async(repo, owner_id, lease, request.app)
            async with _http_client(request.app) as client:
                await native_model_api.rpc(
                    client,
                    "POST",
                    base,
                    native_model_api.headers(base, auth, lease, repo=repo),
                    "/workflows",
                    body={"name": relpath, "workflow": api_graph, "overwrite": overwrite},
                )
            await asyncio.to_thread(native_workspace.invalidate_workspace_cache, owner_id, repo=repo)
            drive_account_id = await asyncio.to_thread(
                native_workflow_prefs.resolve_drive_account_id, repo, owner_id, lease=lease
            )
            await asyncio.to_thread(
                native_workflow_prefs.upsert_cached_api_doc,
                repo,
                owner_id,
                relpath,
                api_graph,
                modified_at=time.time(),
                drive_account_id=drive_account_id,
            )
            return {"mode": "online", "path": relpath, "drive_account_id": drive_account_id}
        finally:
            await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)

    result = await asyncio.to_thread(
        native_workspace.import_workflow_offline,
        repo,
        owner_id,
        path=relpath,
        workflow=api_graph,
        target="warmup",
        overwrite=overwrite,
        account_id=account_id,
    )
    return {
        "mode": "offline",
        "path": relpath,
        "file_id": result.get("file_id"),
        "drive_account_id": result.get("drive_account_id"),
    }


def _extract_pure_api_graph(raw: Any) -> dict[str, Any] | None:
    from .gpu.model_dependencies import _is_api_prompt_graph, _is_visual_workflow

    if not isinstance(raw, dict) or not raw:
        return None
    if _is_api_prompt_graph(raw) and not _is_visual_workflow(raw):
        return raw
    if isinstance(raw.get("prompt"), dict) and _is_api_prompt_graph(raw["prompt"]):
        return raw["prompt"]
    return None


@router.post("/workflows/import", status_code=201)
async def import_native_workflow(body: dict, request: Request, user=Depends(current_user)):
    """Import a ComfyUI workflow JSON (online via live ComfyUI or offline directly into Google Drive)."""
    from urllib.parse import quote as url_quote

    from .gpu.model_dependencies import _is_api_prompt_graph, _is_visual_workflow
    from .gpu.workflow_lint import extract_workflow_fingerprint

    admin(user)
    if not isinstance(body, dict):
        raise APIError("WORKFLOW_IMPORT_INVALID", "请求体格式无效", 422)
    allowed = {
        "path",
        "name",
        "workflow",
        "api_workflow",
        "bind_api",
        "overwrite",
        "target",
        "account_id",
        "metadata",
        "convert_api_to_canvas",
    }
    unknown = set(body) - allowed
    if unknown:
        raise APIError("WORKFLOW_IMPORT_INVALID", "包含不支持的参数字段", 422)

    raw_path = body.get("path") if body.get("path") is not None else body.get("name")
    relpath = _normalize_native_workflow_path(raw_path)
    wf = body.get("workflow")
    if not isinstance(wf, dict) or not wf:
        raise APIError("WORKFLOW_INVALID_JSON", "请提供有效的工作流 JSON 对象", 422)
    if not (_is_visual_workflow(wf) or _is_api_prompt_graph(wf)):
        raise APIError("WORKFLOW_INVALID_JSON", "不是有效的 ComfyUI 画布工作流或 API Prompt 图", 422)

    raw_api_wf = body.get("api_workflow")
    parsed_api_wf: dict[str, Any] | None = None
    if raw_api_wf is not None:
        parsed_api_wf = _extract_pure_api_graph(raw_api_wf)
        if parsed_api_wf is None:
            raise APIError("WORKFLOW_INVALID_JSON", "api_workflow 不是有效的 ComfyUI API Prompt 图", 422)

    overwrite = _require_bool(body, "overwrite", False)
    convert_api = _require_bool(body, "convert_api_to_canvas", True)
    bind_api = _require_bool(body, "bind_api", parsed_api_wf is not None)
    target = str(body.get("target") or "comfy").strip()
    if target not in {"comfy", "warmup"}:
        raise APIError("WORKFLOW_IMPORT_INVALID", "target 仅支持 comfy 或 warmup", 422)
    account_id = _optional_account_id(body)
    metadata = body.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise APIError("WORKFLOW_IMPORT_INVALID", "metadata 必须为对象", 422)

    repo = request.app.state.repo
    lease = await asyncio.to_thread(native.active_lease, repo, user["id"])
    converted_to_canvas = False
    is_api_only = _is_api_prompt_graph(wf) and not _is_visual_workflow(wf)
    # If converting a pure API graph to canvas and bind_api is enabled, keep original API graph as binding!
    if target == "comfy" and is_api_only and convert_api and parsed_api_wf is None and bind_api:
        parsed_api_wf = wf

    saved_canvas_doc: dict[str, Any] = wf
    if lease:
        if not lease.get("native_ready") or lease.get("native_draining") or native.restart_active(lease):
            raise APIError(
                "NATIVE_INSTANCE_TRANSITIONING",
                "原生 ComfyUI 正在启动、重启或停止中，请等待就绪后再在线导入，或等待停止后离线导入",
                409,
                True,
            )
        # Online import path: push directly to live ComfyUI!
        write_id = uuid4().hex
        await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
        try:
            base, auth = await native.backend_async(repo, user["id"], lease, request.app)
            wf_to_save = wf
            if target == "comfy" and is_api_only and convert_api:
                try:
                    from colab_studio_client.canvas import api_graph_to_canvas

                    object_info = {}
                    wf_classes = _extract_api_graph_node_classes(wf)
                    if wf_classes:
                        async with _http_client(request.app) as client:
                            object_info, _ = await _fetch_scoped_object_info(
                                client,
                                base,
                                auth,
                                wf_classes,
                                per_node_timeout=6.0,
                                total_timeout=20.0,
                            )
                    converted_res = api_graph_to_canvas(wf, object_info=object_info)
                    canvas_doc = converted_res.get("canvas") if isinstance(converted_res, dict) and isinstance(converted_res.get("canvas"), dict) else converted_res
                    if isinstance(canvas_doc, dict) and isinstance(canvas_doc.get("nodes"), list):
                        wf_to_save = canvas_doc
                        converted_to_canvas = True
                except Exception:
                    wf_to_save = wf
            saved_canvas_doc = wf_to_save

            if target == "warmup":
                async with _http_client(request.app) as client:
                    await native_model_api.rpc(
                        client,
                        "POST",
                        base,
                        native_model_api.headers(base, auth, lease, repo=repo),
                        "/workflows",
                        body={"name": relpath, "workflow": wf_to_save, "overwrite": overwrite},
                    )
            else:
                encoded = url_quote(f"workflows/{relpath}", safe="")
                raw_bytes = json.dumps(wf_to_save, ensure_ascii=False, indent=2).encode("utf-8")
                async with _http_client(request.app) as client:
                    try:
                        resp = await client.post(
                            f"{base.rstrip('/')}/api/userdata/{encoded}",
                            params={"overwrite": "true" if overwrite else "false", "full_info": "true"},
                            headers={**auth, "Content-Type": "application/json"},
                            content=raw_bytes,
                            timeout=30.0,
                        )
                    except httpx.HTTPError as exc:
                        raise APIError(
                            "NATIVE_WORKFLOW_PUSH_FAILED",
                            "在线写入原生 ComfyUI 连接失败，请确认原生实例在线",
                            502,
                            retryable=True,
                        ) from exc
                if resp.status_code == 409:
                    raise APIError("WORKFLOW_CONFLICT", f"工作流「{relpath}」已存在，如需覆盖请勾选覆盖选项", 409)
                if resp.status_code >= 400:
                    raise APIError("NATIVE_WORKFLOW_PUSH_FAILED", f"在线写入原生 ComfyUI 失败（HTTP {resp.status_code}）", 502)

            await asyncio.to_thread(native_workspace.invalidate_workspace_cache, user["id"], repo=repo)
            drive_account_id = await asyncio.to_thread(
                native_workflow_prefs.resolve_drive_account_id, repo, user["id"], lease=lease
            )
            if target == "warmup":
                api_candidate = _extract_pure_api_graph(wf_to_save)
                if api_candidate is not None:
                    await asyncio.to_thread(
                        native_workflow_prefs.upsert_cached_api_doc,
                        repo,
                        user["id"],
                        relpath,
                        api_candidate,
                        modified_at=time.time(),
                        drive_account_id=drive_account_id,
                    )
            result: dict[str, Any] = {
                "mode": "online",
                "source": target,
                "path": relpath,
                "converted_to_canvas": converted_to_canvas,
                "drive_account_id": drive_account_id,
            }
        finally:
            await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)
    else:
        # Offline import path: write directly into Google Drive!
        wf_to_save = wf
        if target == "comfy" and is_api_only and convert_api:
            try:
                from colab_studio_client.canvas import api_graph_to_canvas

                converted_res = api_graph_to_canvas(wf, object_info={})
                canvas_doc = converted_res.get("canvas") if isinstance(converted_res, dict) and isinstance(converted_res.get("canvas"), dict) else converted_res
                if isinstance(canvas_doc, dict) and isinstance(canvas_doc.get("nodes"), list):
                    wf_to_save = canvas_doc
                    converted_to_canvas = True
            except Exception:
                wf_to_save = wf
        saved_canvas_doc = wf_to_save

        result = await asyncio.to_thread(
            native_workspace.import_workflow_offline,
            repo,
            user["id"],
            path=relpath,
            workflow=wf_to_save,
            target=target,
            overwrite=overwrite,
            account_id=account_id,
        )
        result["converted_to_canvas"] = converted_to_canvas
        drive_account_id = result.get("drive_account_id")

    # Optional dual-import: also save & bind companion API graph into Drive warmup/ + local cache
    if target == "comfy" and bind_api and parsed_api_wf is not None:
        bound_res = await _write_warmup_api_doc(
            request,
            repo,
            user["id"],
            api_path=relpath,
            api_graph=parsed_api_wf,
            overwrite=True,
            account_id=account_id,
        )
        canvas_fp = extract_workflow_fingerprint(saved_canvas_doc)
        canvas_digest = canvas_fp.get("digest") if isinstance(canvas_fp, dict) else None
        await asyncio.to_thread(
            native_workflow_prefs.set_workflow_api_binding,
            repo,
            user["id"],
            relpath,
            api_path=bound_res["path"],
            canvas_mtime=time.time(),
            canvas_digest=canvas_digest,
            drive_account_id=drive_account_id or bound_res.get("drive_account_id"),
        )
        result["bound_api_path"] = bound_res["path"]

    if metadata:
        meta_item: dict[str, Any] = {"source": target, "path": relpath}
        for key in ("display_name", "description", "category", "cover_asset_id", "llm_prompt_notes", "preset_id", "favorite", "hidden"):
            if key in metadata:
                meta_item[key] = metadata[key]
        if len(meta_item) > 2:
            prefs_payload: dict[str, Any] = {"items": [meta_item]}
            cat_val = metadata.get("category")
            if isinstance(cat_val, str) and cat_val.strip():
                prefs_payload["add_category"] = cat_val.strip()
            prefs = await asyncio.to_thread(
                native_workflow_prefs.update_prefs,
                repo,
                user["id"],
                prefs_payload,
                drive_account_id=drive_account_id,
            )
            result["prefs"] = prefs

    return ok(result, request, 201)


@router.get("/presets")
async def list_native_presets(
    request: Request,
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    """List built-in Native ComfyUI preset workflows (Core 8 + Advanced 3) with installed state."""
    if account_id is not None and (not account_id.strip() or len(account_id) > 128):
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    repo = request.app.state.repo
    lease = await asyncio.to_thread(native.active_lease, repo, user["id"])
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id,
        repo,
        user["id"],
        account_id=account_id,
        lease=lease,
    )
    prefs = await asyncio.to_thread(
        native_workflow_prefs.load_prefs, repo, user["id"], drive_account_id
    )
    installed_paths: set[str] = set()
    installed_path_sources: dict[str, str] = {}
    existing_refs: set[tuple[str, str]] = set()
    cache_authoritative = False
    try:
        ws_cache = await asyncio.to_thread(
            native_workspace._load_persisted_workspace_cache, repo, user["id"], drive_account_id
        )
        snap = (ws_cache or {}).get("overview_snapshot") or {}
        wfs = snap.get("workflows") if isinstance(snap.get("workflows"), dict) else None
        if wfs is not None:
            for row in wfs.get("active") or []:
                if isinstance(row, dict) and isinstance(row.get("path"), str):
                    p = row["path"]
                    existing_refs.add(("comfy", p))
                    installed_paths.add(p)
                    installed_path_sources[p.lower()] = "comfy"
            for row in wfs.get("warmup") or []:
                if isinstance(row, dict) and isinstance(row.get("path"), str):
                    p = row["path"]
                    existing_refs.add(("warmup", p))
                    installed_paths.add(p)
                    installed_path_sources.setdefault(p.lower(), "warmup")
            cache_authoritative = not bool((ws_cache or {}).get("invalidated"))
    except Exception:
        pass

    installed_by_preset_id: dict[str, dict[str, str]] = {}
    items_map = prefs.get("items") if isinstance(prefs.get("items"), dict) else {}
    for key, item in items_map.items():
        if not isinstance(item, dict):
            continue
        pid = item.get("preset_id")
        if isinstance(pid, str) and pid and ":" in key:
            src, wpath = key.split(":", 1)
            if src not in {"comfy", "warmup"}:
                continue
            if cache_authoritative and (src, wpath) not in existing_refs:
                continue
            existing_entry = installed_by_preset_id.get(pid)
            if existing_entry is None or (existing_entry["source"] == "warmup" and src == "comfy"):
                installed_by_preset_id[pid] = {"source": src, "path": wpath}
    presets = native_presets.list_presets(
        installed_by_preset_id=installed_by_preset_id,
        installed_paths=installed_paths,
        installed_path_sources=installed_path_sources,
    )
    return ok({"presets": presets, "drive_account_id": drive_account_id}, request)


@router.post("/presets/{preset_id}/import", status_code=201)
async def import_native_preset(
    preset_id: str,
    request: Request,
    body: dict | None = Body(default=None),
    user=Depends(current_user),
):
    """One-click import a built-in Native ComfyUI preset workflow into the user's workspace."""
    admin(user)
    preset = native_presets.get_preset(preset_id)
    if not preset:
        raise APIError("PRESET_NOT_FOUND", f"找不到内置预设工作流：{preset_id}", 404)
    opts = body if isinstance(body, dict) else {}
    unknown = set(opts) - {"path", "overwrite", "target", "account_id", "category"}
    if unknown:
        raise APIError("WORKFLOW_IMPORT_INVALID", "包含不支持的参数字段", 422)
    target = str(opts.get("target") or "comfy").strip()
    if target not in {"comfy", "warmup"}:
        raise APIError("WORKFLOW_IMPORT_INVALID", "target 仅支持 comfy 或 warmup", 422)
    relpath = str(opts.get("path") or preset["default_path"]).strip()
    overwrite = _require_bool(opts, "overwrite", False)
    category = str(opts.get("category") or preset.get("default_category") or "").strip() or None

    metadata: dict[str, Any] = {
        "display_name": preset["title"],
        "description": preset["description"],
        "preset_id": preset["id"],
    }
    if category:
        metadata["category"] = category
    if preset.get("llm_prompt_notes"):
        metadata["llm_prompt_notes"] = preset["llm_prompt_notes"]

    import_payload: dict[str, Any] = {
        "path": relpath,
        "workflow": preset["api_graph"],
        "api_workflow": preset["api_graph"],
        "convert_api_to_canvas": target == "comfy",
        "bind_api": target == "comfy",
        "overwrite": overwrite,
        "target": target,
        "metadata": metadata,
    }
    if opts.get("account_id") is not None:
        import_payload["account_id"] = opts["account_id"]

    resp = await import_native_workflow(import_payload, request, user=user)
    try:
        payload = json.loads(resp.body) if hasattr(resp, "body") else resp
        if isinstance(payload, dict) and isinstance(payload.get("data"), dict):
            return ok(
                {**payload["data"], "preset_id": preset["id"], "title": preset["title"]},
                request,
                201,
            )
    except Exception:
        pass
    return resp


@router.post("/workflows/bind-api")
async def bind_native_workflow_api(body: dict, request: Request, user=Depends(current_user)):
    """Bind or update an executable API workflow for a canvas workflow (Drive backup + local SQLite cache)."""
    admin(user)
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    allowed = {
        "canvas_path",
        "api_workflow",
        "api_path",
        "warmup_path",
        "use_captured",
        "source_asset_id",
        "cover_asset_id",
        "set_cover_if_empty",
        "account_id",
    }
    if set(body) - allowed:
        raise APIError("VALIDATION_ERROR", "包含不支持的参数字段", 422)

    canvas_path = _normalize_native_workflow_path(body.get("canvas_path"))
    account_id = _optional_account_id(body)
    use_captured = _require_bool(body, "use_captured", False)
    set_cover_if_empty = _require_bool(body, "set_cover_if_empty", False)
    warmup_path_raw = body.get("warmup_path")
    api_path_raw = body.get("api_path")
    raw_api_workflow = body.get("api_workflow")
    source_asset_id_raw = body.get("source_asset_id")
    cover_asset_id_raw = body.get("cover_asset_id")

    source_file_id: str | None = None
    if source_asset_id_raw is not None:
        if not isinstance(source_asset_id_raw, str) or not source_asset_id_raw.strip():
            raise APIError("VALIDATION_ERROR", "source_asset_id 必须为非空字符串", 422)
        cleaned_src = source_asset_id_raw.strip()
        source_file_id = cleaned_src[len("native:"):] if cleaned_src.startswith("native:") else cleaned_src
        if not source_file_id:
            raise APIError("VALIDATION_ERROR", "source_asset_id 格式无效", 422)

    cover_candidate: str | None = None
    if set_cover_if_empty:
        if isinstance(cover_asset_id_raw, str) and cover_asset_id_raw.strip():
            cover_candidate = cover_asset_id_raw.strip()
        elif source_file_id:
            cover_candidate = f"native:{source_file_id}"

    repo = request.app.state.repo
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], account_id=account_id
    )

    # Snapshot current canvas mtime & fingerprint from workspace cache (best-effort, zero Drive round-trip)
    canvas_mtime: float | None = None
    canvas_digest: str | None = None
    try:
        ws_cache = await asyncio.to_thread(
            native_workspace._load_persisted_workspace_cache, repo, user["id"], drive_account_id
        )
        snap = (ws_cache or {}).get("overview_snapshot") or {}
        for row in [*(snap.get("workflows", {}).get("active") or []), *(snap.get("workflows", {}).get("archived") or [])]:
            if isinstance(row, dict) and row.get("path") == canvas_path:
                canvas_mtime = row.get("modified_at")
                fp = row.get("fingerprint") if isinstance(row.get("fingerprint"), dict) else None
                canvas_digest = fp.get("digest") if fp else None
                break
    except Exception:
        pass

    bound_api_path: str
    write_mode = "existing"

    if use_captured:
        captured = await asyncio.to_thread(
            native_workflow_prefs.get_captured_canvas_api,
            repo,
            user["id"],
            canvas_path,
            drive_account_id=drive_account_id,
        )
        if not captured or not isinstance(captured.get("api_graph"), dict):
            raise APIError("CAPTURED_API_NOT_FOUND", "暂无该画布最近一次运行的 API 记录，请先在原生 ComfyUI 中运行一次该画布", 404)
        target_api_path = _normalize_native_workflow_path(api_path_raw) if api_path_raw else canvas_path
        res = await _write_warmup_api_doc(
            request,
            repo,
            user["id"],
            api_path=target_api_path,
            api_graph=captured["api_graph"],
            overwrite=True,
            account_id=account_id,
        )
        bound_api_path = res["path"]
        write_mode = res["mode"]
        drive_account_id = drive_account_id or res.get("drive_account_id")
        await asyncio.to_thread(
            native_workflow_prefs.clear_captured_canvas_api,
            repo,
            user["id"],
            canvas_path,
            drive_account_id=drive_account_id,
        )
    elif isinstance(warmup_path_raw, str) and warmup_path_raw.strip():
        bound_api_path = _normalize_native_workflow_path(warmup_path_raw)
        # Ensure local API cache has this warmup doc (best-effort)
        cached = await asyncio.to_thread(
            native_workflow_prefs.get_cached_api_doc,
            repo,
            user["id"],
            bound_api_path,
            drive_account_id=drive_account_id,
        )
        if cached is None:
            try:
                loaded = await asyncio.to_thread(
                    native_workspace.read_workflow_content,
                    repo,
                    user["id"],
                    source="warmup",
                    path=bound_api_path,
                    account_id=account_id,
                )
                api_doc = _extract_pure_api_graph(loaded.get("workflow"))
                if api_doc is not None:
                    await asyncio.to_thread(
                        native_workflow_prefs.upsert_cached_api_doc,
                        repo,
                        user["id"],
                        bound_api_path,
                        api_doc,
                        file_id=loaded.get("file_id"),
                        drive_account_id=drive_account_id or loaded.get("drive_account_id"),
                    )
            except APIError:
                raise
            except Exception:
                pass
    elif source_file_id:
        from .gpu import native_outputs

        extracted = await asyncio.to_thread(
            native_outputs.extract_native_output_workflow,
            repo,
            user["id"],
            source_file_id,
        )
        api_graph = _extract_pure_api_graph(extracted.get("api_graph"))
        if api_graph is None:
            raise APIError(
                "WORKFLOW_INVALID_JSON",
                "所选历史图片中未检测到可执行的 ComfyUI API Prompt 元数据",
                422,
            )
        target_api_path = _normalize_native_workflow_path(api_path_raw) if api_path_raw else canvas_path
        res = await _write_warmup_api_doc(
            request,
            repo,
            user["id"],
            api_path=target_api_path,
            api_graph=api_graph,
            overwrite=True,
            account_id=account_id,
        )
        bound_api_path = res["path"]
        write_mode = res["mode"]
        drive_account_id = drive_account_id or res.get("drive_account_id")
    else:
        api_graph = _extract_pure_api_graph(raw_api_workflow)
        if api_graph is None:
            raise APIError("WORKFLOW_INVALID_JSON", "请提供有效的 ComfyUI API Prompt 格式工作流 JSON", 422)
        target_api_path = _normalize_native_workflow_path(api_path_raw) if api_path_raw else canvas_path
        res = await _write_warmup_api_doc(
            request,
            repo,
            user["id"],
            api_path=target_api_path,
            api_graph=api_graph,
            overwrite=True,
            account_id=account_id,
        )
        bound_api_path = res["path"]
        write_mode = res["mode"]
        drive_account_id = drive_account_id or res.get("drive_account_id")

    pref = await asyncio.to_thread(
        native_workflow_prefs.set_workflow_api_binding,
        repo,
        user["id"],
        canvas_path,
        api_path=bound_api_path,
        canvas_mtime=canvas_mtime or time.time(),
        canvas_digest=canvas_digest,
        cover_asset_id_if_empty=cover_candidate,
        drive_account_id=drive_account_id,
    )
    return ok(
        {
            "canvas_path": canvas_path,
            "bound_api_path": bound_api_path,
            "mode": write_mode,
            "bound_api_updated_at": pref.get("bound_api_updated_at"),
            "cover_assigned": bool(pref.get("_cover_assigned")),
            "cover_asset_id": pref.get("cover_asset_id"),
        },
        request,
    )


@router.delete("/workflows/bind-api")
async def unbind_native_workflow_api(
    request: Request,
    canvas_path: str = Query(...),
    delete_warmup_file: bool = Query(default=False),
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    """Unbind the API workflow from a canvas workflow (optionally trashing the Drive warmup file when offline)."""
    admin(user)
    norm_canvas = _normalize_native_workflow_path(canvas_path)
    repo = request.app.state.repo
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], account_id=account_id
    )
    prefs = await asyncio.to_thread(native_workflow_prefs.load_prefs, repo, user["id"], drive_account_id)
    prev_api_path = (prefs["items"].get(native_workflow_prefs.workflow_key("comfy", norm_canvas)) or {}).get("bound_api_path")

    removed = await asyncio.to_thread(
        native_workflow_prefs.clear_workflow_api_binding,
        repo,
        user["id"],
        norm_canvas,
        drive_account_id=drive_account_id,
    )
    deleted_file = False
    if delete_warmup_file and prev_api_path:
        try:
            await asyncio.to_thread(
                native_workspace.apply_workflow_action,
                repo,
                user["id"],
                action="trash",
                items=[{"source": "warmup", "path": prev_api_path}],
                account_id=account_id,
            )
            deleted_file = True
        except APIError:
            deleted_file = False
    return ok(
        {
            "canvas_path": norm_canvas,
            "unbound": removed,
            "previous_api_path": prev_api_path,
            "deleted_warmup_file": deleted_file,
        },
        request,
    )


@router.get("/workflows/export-tavern")
async def export_native_workflow_tavern(
    request: Request,
    path: str = Query(...),
    source: str = Query(default="comfy"),
    include_fixed_prompts: bool = Query(default=True),
    include_nl: bool = Query(default=False),
    prompt_placeholder: str | None = Query(default=None),
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    """Export a workflow's executable API graph as a SillyTavern placeholder template JSON."""
    if source not in {"comfy", "warmup"}:
        raise APIError("WORKSPACE_INVALID_SOURCE", "仅支持 comfy 或 warmup 目录中的工作流", 422)
    repo = request.app.state.repo
    relpath = native_workspace._validate_workflow_relpath(path)
    api_graph, _origin, drive_account_id, pref_item, _bound_path = await _load_executable_api_for_workflow(
        request, repo, user["id"], source=source, path=relpath, account_id=account_id
    )
    if api_graph is None:
        raise APIError(
            "WORKFLOW_NOT_API_FORMAT",
            "该画布工作流尚未绑定可执行 API 工作流，请先绑定 API 工作流后再导出酒馆模板",
            422,
        )
    custom_fields = list(pref_item.get("form_fields") or [])
    fixed_prompts = pref_item.get("fixed_prompts")
    built = native_form.build_tavern_template(
        api_graph,
        custom_fields=custom_fields,
        fixed_prompts=fixed_prompts,
        include_fixed_prompts=include_fixed_prompts,
        include_nl=include_nl,
        prompt_placeholder=prompt_placeholder,
    )
    pref_key = native_workflow_prefs.workflow_key(source, relpath)
    title = (
        str(pref_item.get("display_name")).strip()
        if isinstance(pref_item.get("display_name"), str) and pref_item["display_name"].strip()
        else native_workflow_prefs.default_workflow_title(relpath)
    )
    stem = native_workflow_prefs.default_workflow_title(relpath)
    return ok(
        {
            "workflow_key": pref_key,
            "workflow_title": title,
            "filename": f"{stem}.tavern.json",
            "template": built["template"],
            "replaced": built["replaced"],
            "missing": built["missing"],
            "drive_account_id": drive_account_id,
        },
        request,
    )


# ──────────────────── Phase 2: Native Quick-Create Form API ────────────────────

_SAFE_COMFY_NAME_RE = re.compile(r"^[^/\\\x00-\x1f]{1,200}$")
_SAFE_COMFY_SUBFOLDER_RE = re.compile(r"^[A-Za-z0-9._/\- ]{0,200}$")
_SAFE_INLINE_MEDIA_TYPES = frozenset({
    "image/png",
    "image/jpeg",
    "image/jpg",
    "image/webp",
    "image/gif",
    "image/avif",
    "video/mp4",
    "video/webm",
    "video/quicktime",
    "audio/mpeg",
    "audio/wav",
    "audio/x-wav",
    "audio/flac",
    "audio/ogg",
    "audio/mp4",
    "audio/webm",
})
_MAX_CREATE_UPLOAD_BYTES = 32 * 1024 * 1024
_MAX_CREATE_VIDEO_UPLOAD_BYTES = 128 * 1024 * 1024
_VIDEO_EXTS = frozenset({".mp4", ".webm", ".mov", ".mkv"})
_AUDIO_EXTS = frozenset({".wav", ".mp3", ".flac", ".ogg"})


async def _load_workflow_doc_for_create(
    request: Request,
    repo,
    owner_id: str,
    *,
    source: str,
    path: str,
    account_id: str | None = None,
) -> tuple[dict[str, Any], str, str | None]:
    """Load workflow JSON (preferring live ComfyUI for `comfy` when ready) -> (workflow, source_origin, drive_account_id)."""
    from urllib.parse import quote as url_quote

    relpath = native_workspace._validate_workflow_relpath(path)
    if source == "comfy" and account_id is None:
        lease = await asyncio.to_thread(native.active_lease, repo, owner_id)
        if (
            lease
            and lease.get("native_ready")
            and not lease.get("native_draining")
            and not native.restart_active(lease)
        ):
            try:
                base, auth = await native.backend_async(repo, owner_id, lease, request.app)
                encoded = url_quote(f"workflows/{relpath}", safe="")
                async with _http_client(request.app) as client:
                    resp = await client.get(f"{base.rstrip('/')}/api/userdata/{encoded}", headers=auth, timeout=15.0)
                if resp.status_code == 200:
                    parsed = resp.json()
                    if isinstance(parsed, dict):
                        drive_account_id = await asyncio.to_thread(
                            native_workflow_prefs.resolve_drive_account_id, repo, owner_id, lease=lease
                        )
                        return parsed, "live_comfy", drive_account_id
            except Exception:
                pass

    data = await asyncio.to_thread(
        native_workspace.read_workflow_content,
        repo,
        owner_id,
        source=source,
        path=relpath,
        account_id=account_id,
    )
    return data["workflow"], str(data.get("source_origin") or "drive"), data.get("drive_account_id")


def _require_ready_native_lease(repo, owner_id: str) -> dict[str, Any]:
    lease = native.active_lease(repo, owner_id)
    if not lease:
        raise APIError(
            "NATIVE_NOT_RUNNING",
            "原生 ComfyUI 尚未启动，请先启动原生 ComfyUI 实例后再生成",
            409,
            True,
        )
    if not lease.get("native_ready") or lease.get("native_draining") or native.restart_active(lease):
        raise APIError(
            "NATIVE_INSTANCE_TRANSITIONING",
            "原生 ComfyUI 正在启动、重启或停止中，请等待就绪后再提交生成",
            409,
            True,
        )
    return lease


async def _load_executable_api_for_workflow(
    request: Request,
    repo,
    owner_id: str,
    *,
    source: str,
    path: str,
    account_id: str | None = None,
) -> tuple[dict[str, Any] | None, str, str | None, dict[str, Any], str | None]:
    """Resolve an executable API graph for `comfy` (via bound_api_path) or `warmup`.

    Uses VPS persisted SQLite API cache first for zero-Drive-latency reads, falling back to Drive/live ComfyUI
    and populating the cache on miss.
    Returns: (api_graph_or_None, source_origin, drive_account_id, pref_item, bound_api_path)
    """
    relpath = native_workspace._validate_workflow_relpath(path)
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, owner_id, account_id=account_id
    )
    prefs = await asyncio.to_thread(native_workflow_prefs.load_prefs, repo, owner_id, drive_account_id)
    pref_key = native_workflow_prefs.workflow_key(source, relpath)
    pref_item = dict(prefs["items"].get(pref_key) or {})

    # Determine which warmup API path to read (either direct warmup or bound_api_path of canvas workflow)
    target_api_path: str | None = relpath if source == "warmup" else pref_item.get("bound_api_path")
    bound_api_path: str | None = pref_item.get("bound_api_path") if source == "comfy" else None

    if target_api_path:
        cached = await asyncio.to_thread(
            native_workflow_prefs.get_cached_api_doc,
            repo,
            owner_id,
            target_api_path,
            drive_account_id=drive_account_id,
        )
        if cached and isinstance(cached.get("api_graph"), dict):
            return cached["api_graph"], "local_cache", drive_account_id, pref_item, bound_api_path

        try:
            wf, origin, resolved_acc = await _load_workflow_doc_for_create(
                request, repo, owner_id, source="warmup", path=target_api_path, account_id=account_id
            )
            drive_account_id = resolved_acc or drive_account_id
            api_graph = _extract_pure_api_graph(wf)
            if api_graph is not None:
                await asyncio.to_thread(
                    native_workflow_prefs.upsert_cached_api_doc,
                    repo,
                    owner_id,
                    target_api_path,
                    api_graph,
                    modified_at=time.time(),
                    drive_account_id=drive_account_id,
                )
                return api_graph, origin, drive_account_id, pref_item, bound_api_path
        except APIError:
            if source == "warmup":
                raise
            # Bound warmup file missing on Drive — fall through to inspect canvas doc itself

    # Fallback: read the workflow file directly (for unbound canvas workflows that may contain embedded prompt)
    wf, origin, resolved_acc = await _load_workflow_doc_for_create(
        request, repo, owner_id, source=source, path=relpath, account_id=account_id
    )
    drive_account_id = resolved_acc or drive_account_id
    api_graph = _extract_pure_api_graph(wf)
    return api_graph, origin, drive_account_id, pref_item, bound_api_path


@router.get("/create/schema")
async def get_native_create_schema(
    request: Request,
    path: str = Query(...),
    source: str = Query(default="warmup"),
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    if source not in {"comfy", "warmup"}:
        raise APIError("WORKSPACE_INVALID_SOURCE", "快捷创作仅支持 comfy 或 warmup 目录中的工作流", 422)
    if account_id is not None and (not account_id.strip() or len(account_id) > 128):
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)

    repo = request.app.state.repo
    relpath = native_workspace._validate_workflow_relpath(path)
    api_graph, source_origin, drive_account_id, pref_item, bound_api_path = await _load_executable_api_for_workflow(
        request, repo, user["id"], source=source, path=relpath, account_id=account_id
    )
    custom_fields = list(pref_item.get("form_fields") or [])
    fixed_prompts = pref_item.get("fixed_prompts")
    presets = list(pref_item.get("presets") or [])

    bound_api_stale = False
    canvas_captured_api_available = False
    if source == "comfy":
        try:
            ws_cache = await asyncio.to_thread(
                native_workspace._load_persisted_workspace_cache, repo, user["id"], drive_account_id
            )
            snap = (ws_cache or {}).get("overview_snapshot") or {}
            for row in snap.get("workflows", {}).get("active") or []:
                if isinstance(row, dict) and row.get("path") == relpath:
                    cmtime = row.get("modified_at")
                    bmtime = pref_item.get("bound_api_canvas_mtime")
                    if isinstance(cmtime, (int, float)) and isinstance(bmtime, (int, float)) and float(cmtime) > float(bmtime) + 1.0:
                        bound_api_stale = True
                    fp = row.get("fingerprint") if isinstance(row.get("fingerprint"), dict) else None
                    if fp and fp.get("digest") and pref_item.get("bound_api_canvas_digest") and fp["digest"] != pref_item["bound_api_canvas_digest"]:
                        bound_api_stale = True
                    break
            cap = await asyncio.to_thread(
                native_workflow_prefs.get_captured_canvas_api, repo, user["id"], relpath, drive_account_id=drive_account_id
            )
            if isinstance(cap, dict) and isinstance(cap.get("api_graph"), dict):
                bind_ts = pref_item.get("bound_api_updated_at") or 0.0
                if not bound_api_path or float(cap.get("captured_at") or 0.0) > float(bind_ts) + 0.5:
                    canvas_captured_api_available = True
        except Exception:
            pass

    if api_graph is None:
        node_count = 0
        try:
            wf_doc, _, _ = await _load_workflow_doc_for_create(
                request, repo, user["id"], source=source, path=relpath, account_id=account_id
            )
            if isinstance(wf_doc.get("nodes"), list):
                node_count = len(wf_doc["nodes"])
        except Exception:
            pass
        paired_api_workflow: dict[str, str] | None = None
        if source == "comfy":
            try:
                ov = await asyncio.to_thread(native_workspace.get_workspace_overview, repo, user["id"])
                warmups = (ov.get("workflows") or {}).get("warmup") or []
                stem = relpath.rsplit("/", 1)[-1].rsplit(".", 1)[0].strip().lower()
                for w in warmups:
                    if not isinstance(w, dict):
                        continue
                    wpath = str(w.get("path") or "")
                    wstem = wpath.rsplit("/", 1)[-1].rsplit(".", 1)[0].strip().lower()
                    if wpath and (wpath.lower() == relpath.lower() or wstem == stem):
                        paired_api_workflow = {"source": "warmup", "path": wpath}
                        break
            except Exception:
                paired_api_workflow = None
        return ok(
            {
                "runnable": False,
                "format": "ui",
                "source": source,
                "path": relpath,
                "source_origin": source_origin,
                "node_count": node_count,
                "bound_api_path": bound_api_path,
                "bound_api_stale": False,
                "canvas_captured_api_available": canvas_captured_api_available,
                "reason": "该画布工作流尚未绑定可执行 API 工作流。你可以点击「绑定 API」上传 Save (API Format) JSON、拖入出图 PNG，或在原生 ComfyUI 画布中运行一次后一键同步。",
                "paired_api_workflow": paired_api_workflow,
                "fields": [],
                "available_inputs": [],
                "custom_fields": custom_fields,
                "fixed_prompts": fixed_prompts,
                "presets": presets,
                "object_info_source": "none",
                "display_name": pref_item.get("display_name"),
                "description": pref_item.get("description"),
                "category": pref_item.get("category"),
                "cover_asset_id": pref_item.get("cover_asset_id"),
                "llm_prompt_notes": pref_item.get("llm_prompt_notes"),
                "preset_id": pref_item.get("preset_id"),
            },
            request,
        )

    # Best-effort scoped live /object_info/{node_class} lookup (merged into VPS SQLite cache so
    # offline sessions keep dropdowns without ever triggering ComfyUI's full blocking /object_info scan).
    cached_info = await asyncio.to_thread(
        native_workflow_prefs.load_cached_object_info,
        repo,
        user["id"],
        drive_account_id,
    )
    object_info: dict[str, Any] | None = None
    object_info_source = "none"
    node_classes = _extract_api_graph_node_classes(api_graph)
    lease = await asyncio.to_thread(native.active_lease, repo, user["id"])
    if (
        node_classes
        and lease
        and lease.get("native_ready")
        and not lease.get("native_draining")
        and not native.restart_active(lease)
    ):
        try:
            base, auth = await native.backend_async(repo, user["id"], lease, request.app)
            async with _http_client(request.app) as client:
                live_info, any_ok = await _fetch_scoped_object_info(
                    client,
                    base,
                    auth,
                    node_classes,
                    per_node_timeout=4.0,
                    total_timeout=8.0,
                )
            if any_ok and live_info:
                object_info = {**(cached_info or {}), **live_info}
                object_info_source = "live"
                slim = native_form.slim_object_info(live_info)
                if slim:
                    await asyncio.to_thread(
                        native_workflow_prefs.save_cached_object_info,
                        repo,
                        user["id"],
                        slim,
                        drive_account_id,
                        merge=True,
                    )
        except Exception:
            object_info = None

    if object_info is None and cached_info:
        object_info = cached_info
        object_info_source = "cache"

    extracted = native_form.inspect_api_graph_form(
        api_graph,
        custom_fields=custom_fields,
        object_info=object_info,
        preset_id=pref_item.get("preset_id"),
    )
    return ok(
        {
            "runnable": True,
            "format": "api",
            "source": source,
            "path": relpath,
            "source_origin": source_origin,
            "bound_api_path": bound_api_path,
            "bound_api_stale": bound_api_stale,
            "canvas_captured_api_available": canvas_captured_api_available,
            "node_count": extracted["node_count"],
            "fields": extracted["fields"],
            "available_inputs": extracted["available_inputs"],
            "video_profile": extracted.get("video_profile"),
            "custom_fields": custom_fields,
            "fixed_prompts": fixed_prompts,
            "presets": presets,
            "object_info_source": object_info_source,
            "display_name": pref_item.get("display_name"),
            "description": pref_item.get("description"),
            "category": pref_item.get("category"),
            "cover_asset_id": pref_item.get("cover_asset_id"),
            "llm_prompt_notes": pref_item.get("llm_prompt_notes"),
            "preset_id": pref_item.get("preset_id"),
        },
        request,
    )


@router.post("/create/upload-image")
async def upload_native_create_image(request: Request, user=Depends(current_user)):
    """Upload a reference image (multipart file or Studio asset ID) to live Native ComfyUI /upload/image."""
    from .common import own
    from .storage import read_asset

    repo = request.app.state.repo
    lease = await asyncio.to_thread(_require_ready_native_lease, repo, user["id"])
    content_type = (request.headers.get("content-type") or "").lower()

    filename = "reference.png"
    mime = "image/png"
    raw_bytes: bytes

    if content_type.startswith("application/json"):
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("studio_asset_id"), str) or not body["studio_asset_id"].strip():
            raise APIError("VALIDATION_ERROR", "请提供有效的 studio_asset_id", 422)
        aid = body["studio_asset_id"].strip()
        if aid.startswith("native:"):
            file_id = aid.removeprefix("native:").strip()
            if not file_id:
                raise APIError("VALIDATION_ERROR", "请提供有效的原生作品 ID", 422)
            from .gpu import native_outputs

            item, raw_bytes = await asyncio.to_thread(
                native_outputs.download_native_output_bytes,
                repo,
                user["id"],
                file_id,
                max_bytes=_MAX_CREATE_UPLOAD_BYTES,
            )
            filename = str(item.get("filename") or "reference.png")
            mime = str(item.get("mime") or "image/png")
        else:
            asset = await asyncio.to_thread(own, repo.store, "assets", aid, user)
            if asset.get("local_offloaded") is True:
                raise APIError("ASSET_LOCAL_OFFLOADED", "该作品本地原图已清理，请先从图床拉回本地后再作为参考图", 409)
            raw_bytes = await asyncio.to_thread(read_asset, asset)
            filename = str(asset.get("filename") or "reference.png")
            mime = str(asset.get("mime") or "image/png")
    else:
        form = await request.form()
        upload = form.get("file")
        try:
            if upload is None or not hasattr(upload, "read"):
                raise APIError("VALIDATION_ERROR", "请上传有效的参考图片文件", 422)
            buf = bytearray()
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                if len(buf) + len(chunk) > _MAX_CREATE_UPLOAD_BYTES:
                    raise APIError("PAYLOAD_TOO_LARGE", "参考图片不能超过 32 MiB", 413)
                buf.extend(chunk)
            raw_bytes = bytes(buf)
            filename = str(getattr(upload, "filename", None) or "reference.png")
            mime = str(getattr(upload, "content_type", None) or "image/png")
        finally:
            if upload is not None and hasattr(upload, "close"):
                try:
                    await upload.close()
                except Exception:
                    pass
            try:
                await form.close()
            except Exception:
                pass

    if not raw_bytes:
        raise APIError("VALIDATION_ERROR", "上传的参考图为空", 422)
    if len(raw_bytes) > _MAX_CREATE_UPLOAD_BYTES:
        raise APIError("PAYLOAD_TOO_LARGE", "参考图片不能超过 32 MiB", 413)

    detected_mime: str | None = None
    if raw_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        detected_mime = "image/png"
    elif raw_bytes.startswith(b"\xff\xd8\xff"):
        detected_mime = "image/jpeg"
    elif len(raw_bytes) >= 12 and raw_bytes[:4] == b"RIFF" and raw_bytes[8:12] == b"WEBP":
        detected_mime = "image/webp"
    elif raw_bytes.startswith((b"GIF87a", b"GIF89a")):
        detected_mime = "image/gif"
    if detected_mime is None:
        raise APIError("VALIDATION_ERROR", "参考图仅支持 PNG / JPG / WebP / GIF 图片格式", 422)
    mime = detected_mime

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename.split("/")[-1].split("\\")[-1])[:120] or "reference.png"

    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        async with _http_client(request.app) as client:
            try:
                resp = await client.post(
                    f"{base.rstrip('/')}/upload/image",
                    headers=auth,
                    data={"type": "input", "overwrite": "true"},
                    files={"image": (safe_name, raw_bytes, mime)},
                    timeout=30.0,
                )
            except httpx.HTTPError as exc:
                raise APIError(
                    "NATIVE_UPLOAD_FAILED",
                    "上传参考图至原生 ComfyUI 连接失败，请确认实例在线后重试",
                    502,
                    retryable=True,
                ) from exc
        if resp.status_code >= 400:
            raise APIError("NATIVE_UPLOAD_FAILED", f"上传参考图至原生 ComfyUI 失败（HTTP {resp.status_code}）", 502)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise APIError(
                "NATIVE_UPLOAD_FAILED",
                "原生 ComfyUI 上传参考图返回了无效响应",
                502,
                retryable=True,
            ) from exc
        if not isinstance(payload, dict):
            raise APIError("NATIVE_UPLOAD_FAILED", "原生 ComfyUI 上传参考图返回了无效响应", 502, retryable=True)
        return ok(
            {
                "name": str(payload.get("name") or safe_name),
                "subfolder": str(payload.get("subfolder") or ""),
                "type": str(payload.get("type") or "input"),
            },
            request,
        )
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)


def _detect_video_upload_mime(raw_bytes: bytes, filename: str) -> str | None:
    ext = Path(filename).suffix.lower()
    if len(raw_bytes) >= 12 and raw_bytes[4:8] == b"ftyp":
        if raw_bytes[8:12] == b"qt  " or ext == ".mov":
            return "video/quicktime"
        return "video/mp4"
    if raw_bytes.startswith(b"\x1a\x45\xdf\xa3"):
        if ext == ".mkv":
            return "video/x-matroska"
        return "video/webm"
    return None


@router.post("/create/upload-video")
async def upload_native_create_video(request: Request, user=Depends(current_user)):
    """Upload a source video (multipart file or Native Drive asset ID) to live Native ComfyUI /upload/image."""
    from .common import own
    from .storage import read_asset

    repo = request.app.state.repo
    lease = await asyncio.to_thread(_require_ready_native_lease, repo, user["id"])
    content_type = (request.headers.get("content-type") or "").lower()

    filename = "source_clip.mp4"
    raw_bytes: bytes

    if content_type.startswith("application/json"):
        body = await request.json()
        if not isinstance(body, dict) or not isinstance(body.get("studio_asset_id"), str) or not body["studio_asset_id"].strip():
            raise APIError("VALIDATION_ERROR", "请提供有效的 studio_asset_id", 422)
        aid = body["studio_asset_id"].strip()
        if aid.startswith("native:"):
            file_id = aid.removeprefix("native:").strip()
            if not file_id:
                raise APIError("VALIDATION_ERROR", "请提供有效的原生作品 ID", 422)
            from .gpu import native_outputs

            item, raw_bytes = await asyncio.to_thread(
                native_outputs.download_native_output_bytes,
                repo,
                user["id"],
                file_id,
                max_bytes=_MAX_CREATE_VIDEO_UPLOAD_BYTES,
            )
            filename = str(item.get("filename") or "source_clip.mp4")
        else:
            asset = await asyncio.to_thread(own, repo.store, "assets", aid, user)
            if asset.get("local_offloaded") is True:
                raise APIError("ASSET_LOCAL_OFFLOADED", "该作品本地文件已清理，请先恢复本地后再使用", 409)
            raw_bytes = await asyncio.to_thread(read_asset, asset)
            filename = str(asset.get("filename") or "source_clip.mp4")
    else:
        form = await request.form()
        upload = form.get("file")
        try:
            if upload is None or not hasattr(upload, "read"):
                raise APIError("VALIDATION_ERROR", "请上传有效的视频文件", 422)
            buf = bytearray()
            while True:
                chunk = await upload.read(65536)
                if not chunk:
                    break
                if len(buf) + len(chunk) > _MAX_CREATE_VIDEO_UPLOAD_BYTES:
                    raise APIError("PAYLOAD_TOO_LARGE", "源视频文件不能超过 128 MiB", 413)
                buf.extend(chunk)
            raw_bytes = bytes(buf)
            filename = str(getattr(upload, "filename", None) or "source_clip.mp4")
        finally:
            if upload is not None and hasattr(upload, "close"):
                try:
                    await upload.close()
                except Exception:
                    pass
            try:
                await form.close()
            except Exception:
                pass

    if not raw_bytes:
        raise APIError("VALIDATION_ERROR", "上传的视频文件为空", 422)
    if len(raw_bytes) > _MAX_CREATE_VIDEO_UPLOAD_BYTES:
        raise APIError("PAYLOAD_TOO_LARGE", "源视频文件不能超过 128 MiB", 413)

    detected_mime = _detect_video_upload_mime(raw_bytes, filename)
    if detected_mime is None:
        raise APIError("VALIDATION_ERROR", "源视频仅支持 MP4 / WebM / MOV / MKV 格式", 422)

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", filename.split("/")[-1].split("\\")[-1])[:120] or "source_clip.mp4"
    if Path(safe_name).suffix.lower() not in _VIDEO_EXTS:
        ext_default = ".webm" if "webm" in detected_mime else (".mov" if "quicktime" in detected_mime else ".mp4")
        safe_name = f"{safe_name}{ext_default}"

    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        async with _http_client(request.app) as client:
            try:
                resp = await client.post(
                    f"{base.rstrip('/')}/upload/image",
                    headers=auth,
                    data={"type": "input", "overwrite": "true"},
                    files={"image": (safe_name, raw_bytes, detected_mime)},
                    timeout=120.0,
                )
            except httpx.HTTPError as exc:
                raise APIError(
                    "NATIVE_UPLOAD_FAILED",
                    "上传源视频至原生 ComfyUI 连接失败，请确认实例在线后重试",
                    502,
                    retryable=True,
                ) from exc
        if resp.status_code >= 400:
            raise APIError("NATIVE_UPLOAD_FAILED", f"上传源视频至原生 ComfyUI 失败（HTTP {resp.status_code}）", 502)
        try:
            payload = resp.json()
        except ValueError as exc:
            raise APIError(
                "NATIVE_UPLOAD_FAILED",
                "原生 ComfyUI 上传源视频返回了无效响应",
                502,
                retryable=True,
            ) from exc
        if not isinstance(payload, dict):
            raise APIError("NATIVE_UPLOAD_FAILED", "原生 ComfyUI 上传源视频返回了无效响应", 502, retryable=True)
        return ok(
            {
                "name": str(payload.get("name") or safe_name),
                "subfolder": str(payload.get("subfolder") or ""),
                "type": str(payload.get("type") or "input"),
            },
            request,
        )
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)


@router.post("/create/prepare", status_code=202)
async def prepare_native_create_models(body: dict, request: Request, user=Depends(current_user)):
    """Prepare required models for a patched Quick-Create graph before submitting prompts.

    If Google Drive does not yet contain a preset model, Colab downloads it straight from the
    preset's verified HuggingFace URL to Colab local storage without requiring Drive ingestion.
    """
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    source = str(body.get("source") or "warmup").strip()
    if source not in {"comfy", "warmup"}:
        raise APIError("WORKSPACE_INVALID_SOURCE", "仅支持 comfy 或 warmup 目录中的工作流", 422)
    relpath = _normalize_native_workflow_path(body.get("path"))
    values = body.get("values") if isinstance(body.get("values"), dict) else {}
    account_id = _optional_account_id(body)

    repo = request.app.state.repo
    lease = await asyncio.to_thread(_require_ready_native_lease, repo, user["id"])
    storage = await asyncio.to_thread(native.lease_storage, repo, lease)
    if storage.get("model_storage_mode") != "local":
        return ok({"state": "ready", "models": [], "skipped": True}, request, 202)

    api_graph, _origin, drive_account_id, pref_item, _bound_path = await _load_executable_api_for_workflow(
        request, repo, user["id"], source=source, path=relpath, account_id=account_id
    )
    if api_graph is None:
        raise APIError("WORKFLOW_NOT_API_FORMAT", "该工作流尚未绑定可执行 API 格式，无法准备模型", 422)

    custom_fields = list(pref_item.get("form_fields") or [])
    extracted = native_form.inspect_api_graph_form(
        api_graph,
        custom_fields=custom_fields,
        preset_id=pref_item.get("preset_id"),
    )
    patched_graph, _resolved, _seed = native_form.apply_form_values(
        api_graph, extracted["fields"], values, randomize_seed=False
    )
    explicit_deps = native_presets.explicit_dependencies_for_graph(
        patched_graph,
        preset_id=pref_item.get("preset_id"),
    )

    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        async with _http_client(request.app) as client:
            result = await native_model_api.start(
                client,
                base,
                native_model_api.headers(base, auth, lease, repo=repo),
                repo,
                lease,
                {"prompt": patched_graph},
                explicit_deps,
                visual=False,
            )
        if isinstance(result, dict):
            job_id = str(result.get("id") or "").strip()
            if job_id and not result.get("state"):
                result = {
                    **result,
                    "state": "preparing",
                    "models": result.get("models") if isinstance(result.get("models"), list) else [],
                }
        try:
            job_id = str(result.get("id") or "").strip() if isinstance(result, dict) else ""
            if isinstance(result, dict) and result.get("state") == "ready":
                await asyncio.to_thread(
                    native_workflow_prefs.record_workflow_prepared,
                    repo,
                    user["id"],
                    source,
                    relpath,
                    drive_account_id=drive_account_id,
                )
            elif job_id:
                _register_pending_workflow_prep(
                    user["id"],
                    str(lease.get("id") or ""),
                    job_id,
                    source=source,
                    path=relpath,
                    drive_account_id=drive_account_id,
                )
        except Exception:
            pass
        return ok(result, request, 202)
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)


@router.post("/create/submit", status_code=201)
async def submit_native_create(body: dict, request: Request, user=Depends(current_user)):
    """Patch an API-format Native workflow (or canvas workflow's bound API) and submit 1..20 prompts to live ComfyUI."""
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    source = str(body.get("source") or "warmup").strip()
    if source not in {"comfy", "warmup"}:
        raise APIError("WORKSPACE_INVALID_SOURCE", "仅支持 comfy 或 warmup 目录中的工作流", 422)
    relpath = _normalize_native_workflow_path(body.get("path"))
    values = body.get("values") if isinstance(body.get("values"), dict) else {}
    randomize_seed = _require_bool(body, "randomize_seed", False)
    account_id = _optional_account_id(body)
    try:
        batch_count = int(body.get("batch_count", 1))
    except (TypeError, ValueError) as exc:
        raise APIError("VALIDATION_ERROR", "batch_count 必须为 1~20 的整数", 422) from exc
    if batch_count < 1 or batch_count > 20:
        raise APIError("VALIDATION_ERROR", "单次批量生成张数限制为 1~20 张", 422)

    repo = request.app.state.repo
    lease = await asyncio.to_thread(_require_ready_native_lease, repo, user["id"])
    api_graph, _origin, _drive_account_id, pref_item, _bound_path = await _load_executable_api_for_workflow(
        request, repo, user["id"], source=source, path=relpath, account_id=account_id
    )
    if api_graph is None:
        raise APIError("WORKFLOW_NOT_API_FORMAT", "该工作流尚未绑定可执行 API 格式，无法直接通过表单提交", 422)

    pref_key = native_workflow_prefs.workflow_key(source, relpath)
    wf_title = (
        str(pref_item.get("display_name")).strip()
        if isinstance(pref_item.get("display_name"), str) and pref_item["display_name"].strip()
        else native_workflow_prefs.default_workflow_title(relpath)
    )
    custom_fields = list(pref_item.get("form_fields") or [])
    extracted = native_form.inspect_api_graph_form(
        api_graph,
        custom_fields=custom_fields,
        preset_id=pref_item.get("preset_id"),
    )
    fields = extracted["fields"]
    video_profile = extracted.get("video_profile") or {}

    client_id = f"studio-create-{uuid4().hex[:12]}"
    studio_meta = {
        "workflow_key": pref_key,
        "workflow_title": wf_title,
        "origin": "create",
    }
    submitted: list[dict[str, Any]] = []

    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        submit_object_info: dict[str, Any] | None = None
        async with _http_client(request.app) as client:
            if video_profile.get("has_save_video"):
                try:
                    sv_info, any_ok = await _fetch_scoped_object_info(
                        client,
                        base,
                        auth,
                        ["SaveVideo"],
                        per_node_timeout=4.0,
                        total_timeout=5.0,
                    )
                    if any_ok and sv_info:
                        submit_object_info = sv_info
                except Exception:
                    submit_object_info = None
                if submit_object_info is None:
                    try:
                        submit_object_info = await asyncio.to_thread(
                            native_workflow_prefs.load_cached_object_info,
                            repo,
                            user["id"],
                            _drive_account_id,
                        )
                    except Exception:
                        submit_object_info = None
            for idx in range(batch_count):
                force_random = randomize_seed or idx > 0
                patched_graph, resolved_vals, used_seed = native_form.apply_form_values(
                    api_graph,
                    fields,
                    values,
                    randomize_seed=force_random,
                    object_info=submit_object_info,
                )
                try:
                    resp = await client.post(
                        f"{base.rstrip('/')}/prompt",
                        headers={**auth, "Content-Type": "application/json"},
                        json={
                            "prompt": patched_graph,
                            "client_id": client_id,
                            "extra_data": {"extra_pnginfo": {"studio_meta": studio_meta}},
                        },
                        timeout=30.0,
                    )
                except httpx.HTTPError as exc:
                    raise APIError(
                        "NATIVE_PROMPT_FAILED",
                        "提交原生 ComfyUI 连接失败，请确认实例在线后重试",
                        502,
                        retryable=True,
                    ) from exc
                if resp.status_code >= 400:
                    detail_msg = f"提交原生 ComfyUI 失败（HTTP {resp.status_code}）"
                    try:
                        err_body = resp.json()
                        if isinstance(err_body, dict):
                            err_obj = err_body.get("error")
                            if isinstance(err_obj, dict) and err_obj.get("message"):
                                detail_msg = f"ComfyUI 拒绝执行：{err_obj['message']}"
                            node_errs = err_body.get("node_errors")
                            if isinstance(node_errs, dict) and node_errs:
                                first_nid, first_info = next(iter(node_errs.items()))
                                detail_msg += f"（节点 #{first_nid}：{first_info.get('class_type', '')} 参数校验失败）"
                    except Exception:
                        pass
                    raise APIError("NATIVE_PROMPT_REJECTED", detail_msg, 422 if resp.status_code == 400 else 502)
                try:
                    res_json = resp.json()
                except ValueError as exc:
                    raise APIError(
                        "NATIVE_PROMPT_FAILED",
                        "原生 ComfyUI 提交返回了无效响应",
                        502,
                        retryable=True,
                    ) from exc
                if not isinstance(res_json, dict):
                    raise APIError("NATIVE_PROMPT_FAILED", "原生 ComfyUI 提交返回了无效响应", 502, retryable=True)
                prompt_id = str(res_json.get("prompt_id") or "")
                if not prompt_id:
                    raise APIError("NATIVE_PROMPT_FAILED", "原生 ComfyUI 未返回有效的 prompt_id", 502)
                await asyncio.to_thread(
                    native_output_attribution.record_prompt_attribution,
                    repo.store,
                    user["id"],
                    prompt_id,
                    workflow_key=pref_key,
                    workflow_title=wf_title,
                    origin="create",
                    lease_id=lease.get("id"),
                )
                submitted.append({
                    "prompt_id": prompt_id,
                    "number": res_json.get("number"),
                    "used_seed": used_seed,
                    "resolved_values": resolved_vals,
                })
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)

    return ok(
        {
            "client_id": client_id,
            "source": source,
            "path": relpath,
            "items": submitted,
        },
        request,
        201,
    )


@router.post("/create/submit-batch", status_code=201)
async def submit_native_create_batch(body: dict, request: Request, user=Depends(current_user)):
    """Patch an API-format Native workflow and sequentially submit multiple distinct prompt/parameter items."""
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    source = str(body.get("source") or "warmup").strip()
    if source not in {"comfy", "warmup"}:
        raise APIError("WORKSPACE_INVALID_SOURCE", "仅支持 comfy 或 warmup 目录中的工作流", 422)
    relpath = _normalize_native_workflow_path(body.get("path"))
    base_values = body.get("base_values") if isinstance(body.get("base_values"), dict) else {}
    default_randomize_seed = _require_bool(body, "randomize_seed", True)
    continue_on_error = _require_bool(body, "continue_on_error", False)
    account_id = _optional_account_id(body)

    raw_items = body.get("items")
    if not isinstance(raw_items, list) or not raw_items:
        raise APIError("VALIDATION_ERROR", "items 必须为非空数组", 422)
    if len(raw_items) > 50:
        raise APIError("VALIDATION_ERROR", "单次批量分镜提交最多支持 50 条任务", 422)

    normalized_entries: list[dict[str, Any]] = []
    total_prompts = 0
    for entry_idx, raw_entry in enumerate(raw_items):
        if not isinstance(raw_entry, dict):
            raise APIError("VALIDATION_ERROR", f"第 {entry_idx + 1} 条批量任务格式无效", 422)
        entry_values = raw_entry.get("values") if isinstance(raw_entry.get("values"), dict) else {}
        try:
            entry_count = int(raw_entry.get("batch_count", 1))
        except (TypeError, ValueError) as exc:
            raise APIError("VALIDATION_ERROR", f"第 {entry_idx + 1} 条任务的 batch_count 必须为 1~20 的整数", 422) from exc
        if entry_count < 1 or entry_count > 20:
            raise APIError("VALIDATION_ERROR", f"第 {entry_idx + 1} 条任务的 batch_count 限制为 1~20", 422)
        total_prompts += entry_count
        if total_prompts > 60:
            raise APIError("VALIDATION_ERROR", "单次批量分镜总提交张数不能超过 60 张", 422)
        raw_rand = raw_entry.get("randomize_seed")
        entry_randomize = raw_rand if isinstance(raw_rand, bool) else default_randomize_seed
        raw_title = raw_entry.get("title")
        entry_title = str(raw_title).strip()[:120] if isinstance(raw_title, str) and raw_title.strip() else f"分镜 {entry_idx + 1}"
        normalized_entries.append({
            "index": entry_idx,
            "title": entry_title,
            "values": {**base_values, **entry_values},
            "batch_count": entry_count,
            "randomize_seed": entry_randomize,
        })

    repo = request.app.state.repo
    lease = await asyncio.to_thread(_require_ready_native_lease, repo, user["id"])
    api_graph, _origin, _drive_account_id, pref_item, _bound_path = await _load_executable_api_for_workflow(
        request, repo, user["id"], source=source, path=relpath, account_id=account_id
    )
    if api_graph is None:
        raise APIError("WORKFLOW_NOT_API_FORMAT", "该工作流尚未绑定可执行 API 格式，无法直接通过表单提交", 422)

    pref_key = native_workflow_prefs.workflow_key(source, relpath)
    wf_title = (
        str(pref_item.get("display_name")).strip()
        if isinstance(pref_item.get("display_name"), str) and pref_item["display_name"].strip()
        else native_workflow_prefs.default_workflow_title(relpath)
    )
    custom_fields = list(pref_item.get("form_fields") or [])
    extracted = native_form.inspect_api_graph_form(
        api_graph,
        custom_fields=custom_fields,
        preset_id=pref_item.get("preset_id"),
    )
    fields = extracted["fields"]
    video_profile = extracted.get("video_profile") or {}

    client_id = f"studio-batch-{uuid4().hex[:12]}"
    submitted: list[dict[str, Any]] = []
    failed_items: list[dict[str, Any]] = []
    first_error: APIError | None = None

    write_id = uuid4().hex
    await asyncio.to_thread(native.begin_write, repo, lease, write_id=write_id)
    try:
        base, auth = await native.backend_async(repo, user["id"], lease, request.app)
        submit_object_info: dict[str, Any] | None = None
        async with _http_client(request.app) as client:
            if video_profile.get("has_save_video"):
                try:
                    sv_info, any_ok = await _fetch_scoped_object_info(
                        client,
                        base,
                        auth,
                        ["SaveVideo"],
                        per_node_timeout=4.0,
                        total_timeout=5.0,
                    )
                    if any_ok and sv_info:
                        submit_object_info = sv_info
                except Exception:
                    submit_object_info = None
                if submit_object_info is None:
                    try:
                        submit_object_info = await asyncio.to_thread(
                            native_workflow_prefs.load_cached_object_info,
                            repo,
                            user["id"],
                            _drive_account_id,
                        )
                    except Exception:
                        submit_object_info = None

            stop_batch = False
            for entry in normalized_entries:
                if stop_batch:
                    break
                studio_meta = {
                    "workflow_key": pref_key,
                    "workflow_title": wf_title,
                    "origin": "create_batch",
                    "batch_title": entry["title"],
                }
                for sub_idx in range(entry["batch_count"]):
                    force_random = bool(entry["randomize_seed"]) or sub_idx > 0
                    patched_graph, resolved_vals, used_seed = native_form.apply_form_values(
                        api_graph,
                        fields,
                        entry["values"],
                        randomize_seed=force_random,
                        object_info=submit_object_info,
                    )
                    item_err: APIError | None = None
                    res_json: dict[str, Any] | None = None
                    try:
                        resp = await client.post(
                            f"{base.rstrip('/')}/prompt",
                            headers={**auth, "Content-Type": "application/json"},
                            json={
                                "prompt": patched_graph,
                                "client_id": client_id,
                                "extra_data": {"extra_pnginfo": {"studio_meta": studio_meta}},
                            },
                            timeout=30.0,
                        )
                    except httpx.HTTPError:
                        item_err = APIError(
                            "NATIVE_PROMPT_FAILED",
                            "提交原生 ComfyUI 连接失败，请确认实例在线后重试",
                            502,
                            retryable=True,
                        )
                    else:
                        if resp.status_code >= 400:
                            detail_msg = f"提交原生 ComfyUI 失败（HTTP {resp.status_code}）"
                            try:
                                err_body = resp.json()
                                if isinstance(err_body, dict):
                                    err_obj = err_body.get("error")
                                    if isinstance(err_obj, dict) and err_obj.get("message"):
                                        detail_msg = f"ComfyUI 拒绝执行：{err_obj['message']}"
                                    node_errs = err_body.get("node_errors")
                                    if isinstance(node_errs, dict) and node_errs:
                                        first_nid, first_info = next(iter(node_errs.items()))
                                        detail_msg += f"（节点 #{first_nid}：{first_info.get('class_type', '')} 参数校验失败）"
                            except Exception:
                                pass
                            item_err = APIError("NATIVE_PROMPT_REJECTED", detail_msg, 422 if resp.status_code == 400 else 502)
                        else:
                            try:
                                parsed_json = resp.json()
                            except ValueError:
                                item_err = APIError(
                                    "NATIVE_PROMPT_FAILED",
                                    "原生 ComfyUI 提交返回了无效响应",
                                    502,
                                    retryable=True,
                                )
                            else:
                                if not isinstance(parsed_json, dict) or not str(parsed_json.get("prompt_id") or ""):
                                    item_err = APIError("NATIVE_PROMPT_FAILED", "原生 ComfyUI 未返回有效的 prompt_id", 502)
                                else:
                                    res_json = parsed_json

                    if item_err is not None:
                        if first_error is None:
                            first_error = item_err
                        failed_items.append({
                            "item_index": entry["index"],
                            "title": entry["title"],
                            "error": item_err.message,
                        })
                        if not continue_on_error:
                            stop_batch = True
                        break

                    assert res_json is not None
                    prompt_id = str(res_json.get("prompt_id") or "")
                    await asyncio.to_thread(
                        native_output_attribution.record_prompt_attribution,
                        repo.store,
                        user["id"],
                        prompt_id,
                        workflow_key=pref_key,
                        workflow_title=wf_title,
                        origin="create_batch",
                        lease_id=lease.get("id"),
                    )
                    submitted.append({
                        "prompt_id": prompt_id,
                        "number": res_json.get("number"),
                        "used_seed": used_seed,
                        "resolved_values": resolved_vals,
                        "item_index": entry["index"],
                        "title": entry["title"],
                    })
    finally:
        await asyncio.to_thread(native.update_write, repo, lease, write_id, finished=True)

    if not submitted and first_error is not None:
        raise first_error

    return ok(
        {
            "client_id": client_id,
            "source": source,
            "path": relpath,
            "items": submitted,
            "failed_items": failed_items,
            "partial": bool(failed_items),
        },
        request,
        201,
    )


def _media_kind_for_filename(filename: str) -> str:
    low = filename.lower()
    for ext in _VIDEO_EXTS:
        if low.endswith(ext):
            return "video"
    for ext in _AUDIO_EXTS:
        if low.endswith(ext):
            return "audio"
    return "image"


@router.get("/create/status")
async def get_native_create_status(
    request: Request,
    prompt_ids: str = Query(default=""),
    user=Depends(current_user),
):
    """Poll live queue & history status for submitted Native Quick-Create prompt_ids."""
    from urllib.parse import urlencode

    raw_ids = [p.strip() for p in prompt_ids.split(",") if p.strip()]
    ids = [p for p in raw_ids if native_api.PROMPT_ID.fullmatch(p)][:20]
    if not ids:
        return ok({"online": True, "items": {}}, request)

    repo = request.app.state.repo
    lease = await asyncio.to_thread(native.active_lease, repo, user["id"])
    if not lease or not lease.get("native_ready") or lease.get("native_draining") or native.restart_active(lease):
        return ok(
            {
                "online": False,
                "items": {pid: {"state": "offline", "queue_position": None, "error": None, "outputs": []} for pid in ids},
            },
            request,
        )

    base, auth = await native.backend_async(repo, user["id"], lease, request.app)
    running_ids: set[str] = set()
    pending_pos: dict[str, int] = {}

    async with _http_client(request.app) as client:
        try:
            q_resp = await client.get(f"{base.rstrip('/')}/queue", headers=auth, timeout=10.0)
            if q_resp.status_code == 200:
                q_data = q_resp.json()
                for entry in q_data.get("queue_running") or []:
                    if isinstance(entry, list) and len(entry) >= 2:
                        running_ids.add(str(entry[1]))
                for idx, entry in enumerate(q_data.get("queue_pending") or [], 1):
                    if isinstance(entry, list) and len(entry) >= 2:
                        pending_pos[str(entry[1])] = idx
        except Exception:
            pass

        items_out: dict[str, Any] = {}
        for pid in ids:
            if pid in running_ids:
                items_out[pid] = {"state": "running", "queue_position": 0, "error": None, "outputs": []}
                continue
            if pid in pending_pos:
                items_out[pid] = {"state": "queued", "queue_position": pending_pos[pid], "error": None, "outputs": []}
                continue

            try:
                h_resp = await client.get(f"{base.rstrip('/')}/history/{pid}", headers=auth, timeout=10.0)
            except Exception:
                items_out[pid] = {"state": "unknown", "queue_position": None, "error": None, "outputs": []}
                continue
            if h_resp.status_code != 200:
                items_out[pid] = {"state": "unknown", "queue_position": None, "error": None, "outputs": []}
                continue

            try:
                hist_doc = h_resp.json()
            except ValueError:
                items_out[pid] = {"state": "unknown", "queue_position": None, "error": None, "outputs": []}
                continue
            rec = hist_doc.get(pid) if isinstance(hist_doc, dict) else None
            if not isinstance(rec, dict):
                items_out[pid] = {"state": "queued", "queue_position": None, "error": None, "outputs": []}
                continue

            status_obj = rec.get("status") if isinstance(rec.get("status"), dict) else {}
            status_str = str(status_obj.get("status_str") or "")
            completed_flag = bool(status_obj.get("completed"))

            error_msg: str | None = None
            if status_str == "error":
                for msg in status_obj.get("messages") or []:
                    if isinstance(msg, list) and len(msg) >= 2 and msg[0] == "execution_error" and isinstance(msg[1], dict):
                        em = msg[1].get("exception_message") or msg[1].get("exception_type")
                        nt = msg[1].get("node_type") or ""
                        error_msg = f"{nt}: {em}".strip(": ") if em else "节点执行失败"
                        break
                if not error_msg:
                    error_msg = "原生 ComfyUI 执行失败"

            outputs: list[dict[str, Any]] = []
            raw_outputs = rec.get("outputs") if isinstance(rec.get("outputs"), dict) else {}
            for node_id, node_out in raw_outputs.items():
                if not isinstance(node_out, dict):
                    continue
                for media_bucket in ("images", "gifs", "videos", "audio"):
                    entries = node_out.get(media_bucket)
                    if not isinstance(entries, list):
                        continue
                    for entry in entries:
                        if not isinstance(entry, dict):
                            continue
                        fname = str(entry.get("filename") or "").strip()
                        if not fname or not _SAFE_COMFY_NAME_RE.fullmatch(fname):
                            continue
                        subf = str(entry.get("subfolder") or "").strip()
                        ftype = str(entry.get("type") or "output").strip()
                        if ftype not in {"output", "temp", "input"}:
                            continue
                        qs = urlencode({"filename": fname, "subfolder": subf, "type": ftype})
                        outputs.append({
                            "node_id": str(node_id),
                            "filename": fname,
                            "subfolder": subf,
                            "type": ftype,
                            "media_kind": _media_kind_for_filename(fname),
                            "view_url": f"/api/gpu/native/create/view?{qs}",
                        })

            state = "failed" if status_str == "error" else ("completed" if (completed_flag or outputs) else "running")
            if outputs:
                output_pairs = [
                    (str(o.get("subfolder") or ""), str(o.get("filename") or ""))
                    for o in outputs
                    if o.get("type") == "output" and o.get("filename")
                ]
                if output_pairs:
                    await asyncio.to_thread(
                        native_output_attribution.record_prompt_outputs,
                        repo.store,
                        user["id"],
                        pid,
                        output_pairs,
                        lease_id=lease.get("id"),
                    )
                    await asyncio.to_thread(native.sync_output_completions, repo, lease)
            items_out[pid] = {
                "state": state,
                "queue_position": None,
                "error": error_msg,
                "outputs": outputs,
            }

    return ok({"online": True, "items": items_out}, request)


@router.get("/create/view")
async def view_native_create_output(
    request: Request,
    filename: str = Query(...),
    subfolder: str = Query(default=""),
    type: str = Query(default="output"),
    download: bool = Query(default=False),
    user=Depends(current_user),
):
    """Stream an output image/video from live Native ComfyUI /view without buffering or duplicating to VPS disk."""
    from urllib.parse import quote as url_quote

    from fastapi.responses import StreamingResponse
    from starlette.background import BackgroundTask

    if not _SAFE_COMFY_NAME_RE.fullmatch(filename) or filename in {".", ".."}:
        raise APIError("VALIDATION_ERROR", "文件名格式无效", 422)
    if (
        not _SAFE_COMFY_SUBFOLDER_RE.fullmatch(subfolder)
        or subfolder.startswith("/")
        or subfolder.endswith("/")
        or "//" in subfolder
        or ".." in subfolder.split("/")
    ):
        raise APIError("VALIDATION_ERROR", "子目录格式无效", 422)
    if type not in {"output", "temp", "input"}:
        raise APIError("VALIDATION_ERROR", "输出类型无效", 422)

    repo = request.app.state.repo
    lease = await asyncio.to_thread(_require_ready_native_lease, repo, user["id"])
    base, auth = await native.backend_async(repo, user["id"], lease, request.app)

    req_headers = {**auth, "Accept-Encoding": "identity"}
    range_hdr = request.headers.get("range")
    if range_hdr:
        req_headers["Range"] = range_hdr

    client_cm = _http_client(request.app)
    client = await client_cm.__aenter__()
    try:
        req = client.build_request(
            "GET",
            f"{base.rstrip('/')}/view",
            params={"filename": filename, "subfolder": subfolder, "type": type},
            headers=req_headers,
            timeout=httpx.Timeout(30.0, read=120.0),
        )
        resp = await client.send(req, stream=True)
    except httpx.HTTPError as exc:
        await client_cm.__aexit__(type(exc), exc, exc.__traceback__)
        raise APIError("NATIVE_VIEW_FAILED", "读取原生输出连接失败，请确认原生 ComfyUI 在线", 502) from exc
    except BaseException as exc:
        await client_cm.__aexit__(type(exc), exc, exc.__traceback__)
        raise

    if resp.status_code == 404:
        await resp.aclose()
        await client_cm.__aexit__(None, None, None)
        raise APIError("NOT_FOUND", "输出文件在当前 ComfyUI 实例中不存在（如已关机请在「作品 → 原生作品」中查看）", 404)
    if resp.status_code >= 400:
        status_code = resp.status_code
        await resp.aclose()
        await client_cm.__aexit__(None, None, None)
        raise APIError("NATIVE_VIEW_FAILED", f"读取原生输出失败（HTTP {status_code}）", 502)

    raw_ctype = (resp.headers.get("content-type") or "application/octet-stream").split(";", 1)[0].strip().lower()
    safe_inline = (not download) and (raw_ctype in _SAFE_INLINE_MEDIA_TYPES)
    media_type = raw_ctype if safe_inline else "application/octet-stream"
    headers = {
        "Cache-Control": "private, max-age=3600",
        "X-Content-Type-Options": "nosniff",
        "Vary": "Cookie, Authorization",
    }
    upstream_encoded = bool((resp.headers.get("content-encoding") or "").strip())
    for passthrough_key in ("content-length", "content-range", "accept-ranges", "etag"):
        if passthrough_key == "content-length" and upstream_encoded:
            continue
        val = resp.headers.get(passthrough_key)
        if val:
            headers[passthrough_key.title()] = val
    if not safe_inline:
        headers["Content-Disposition"] = f"attachment; filename*=UTF-8''{url_quote(filename)}"

    upstream_closed = False

    async def _close_upstream():
        nonlocal upstream_closed
        if upstream_closed:
            return
        upstream_closed = True
        try:
            await resp.aclose()
        finally:
            await client_cm.__aexit__(None, None, None)

    async def _stream_body():
        try:
            async for chunk in resp.aiter_bytes(65536):
                if chunk:
                    yield chunk
        finally:
            await _close_upstream()

    return StreamingResponse(
        _stream_body(),
        status_code=resp.status_code,
        media_type=media_type,
        headers=headers,
        background=BackgroundTask(_close_upstream),
    )


@router.post("/create/interrupt")
async def interrupt_native_create(request: Request, user=Depends(current_user)):
    """Interrupt the currently executing prompt on live Native ComfyUI."""
    repo = request.app.state.repo
    lease = await asyncio.to_thread(_require_ready_native_lease, repo, user["id"])
    base, auth = await native.backend_async(repo, user["id"], lease, request.app)
    async with _http_client(request.app) as client:
        try:
            resp = await client.post(f"{base.rstrip('/')}/interrupt", headers=auth, timeout=15.0)
        except httpx.HTTPError as exc:
            raise APIError(
                "NATIVE_INTERRUPT_FAILED",
                "中断请求连接原生 ComfyUI 失败，请确认实例在线后重试",
                502,
                retryable=True,
            ) from exc
    if resp.status_code >= 400:
        raise APIError("NATIVE_INTERRUPT_FAILED", f"中断请求失败（HTTP {resp.status_code}）", 502)
    return ok({"interrupted": True}, request)


@router.put("/create/fixed-prompts")
async def save_native_create_fixed_prompts(body: dict, request: Request, user=Depends(current_user)):
    """Save per-workflow fixed prompts (prefix/suffix) in VPS native workflow preferences."""
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    source = str(body.get("source") or "warmup").strip()
    path = _normalize_native_workflow_path(body.get("path"))
    account_id = _optional_account_id(body)
    repo = request.app.state.repo
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], account_id=account_id
    )
    saved = await asyncio.to_thread(
        native_workflow_prefs.save_workflow_fixed_prompts,
        repo,
        user["id"],
        source,
        path,
        body.get("fixed_prompts"),
        drive_account_id=drive_account_id,
    )
    return ok({"source": source, "path": path, "fixed_prompts": saved}, request)


@router.post("/create/presets", status_code=201)
async def create_native_create_preset(body: dict, request: Request, user=Depends(current_user)):
    """Create a per-workflow parameter preset in VPS native workflow preferences."""
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    source = str(body.get("source") or "warmup").strip()
    path = _normalize_native_workflow_path(body.get("path"))
    account_id = _optional_account_id(body)
    repo = request.app.state.repo
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], account_id=account_id
    )
    preset = await asyncio.to_thread(
        native_workflow_prefs.upsert_workflow_preset,
        repo,
        user["id"],
        source,
        path,
        body,
        drive_account_id=drive_account_id,
    )
    return ok(preset, request, 201)


@router.patch("/create/presets/{preset_id}")
async def update_native_create_preset(preset_id: str, body: dict, request: Request, user=Depends(current_user)):
    """Update a per-workflow parameter preset (rename, overwrite params, star, set/clear cover)."""
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    source = str(body.get("source") or "warmup").strip()
    path = _normalize_native_workflow_path(body.get("path"))
    account_id = _optional_account_id(body)
    repo = request.app.state.repo
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], account_id=account_id
    )
    preset = await asyncio.to_thread(
        native_workflow_prefs.upsert_workflow_preset,
        repo,
        user["id"],
        source,
        path,
        body,
        preset_id=preset_id,
        drive_account_id=drive_account_id,
    )
    return ok(preset, request)


@router.delete("/create/presets/{preset_id}")
async def delete_native_create_preset(
    preset_id: str,
    request: Request,
    source: str = Query(default="warmup"),
    path: str = Query(...),
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    """Delete a per-workflow parameter preset."""
    norm_path = _normalize_native_workflow_path(path)
    repo = request.app.state.repo
    drive_account_id = await asyncio.to_thread(
        native_workflow_prefs.resolve_drive_account_id, repo, user["id"], account_id=account_id
    )
    deleted = await asyncio.to_thread(
        native_workflow_prefs.delete_workflow_preset,
        repo,
        user["id"],
        source,
        norm_path,
        preset_id,
        drive_account_id=drive_account_id,
    )
    payload: dict[str, Any] = {"deleted": deleted, "id": preset_id, "path": norm_path, "source": source}
    if not deleted:
        prefs = await asyncio.to_thread(native_workflow_prefs.load_prefs, repo, user["id"], drive_account_id)
        key = native_workflow_prefs.workflow_key(source, norm_path)
        payload["reason"] = "preset_not_found" if key in (prefs.get("items") or {}) else "workflow_not_found"
    return ok(payload, request)

