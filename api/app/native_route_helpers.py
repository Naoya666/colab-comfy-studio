"""Shared helper primitives for Native ComfyUI route sub-routers.

Strictly unidirectional leaf module: never imports ``native_routes`` or any
``native_*_routes`` sub-router.
"""
from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Iterable, Mapping
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import quote as url_quote

import httpx
from fastapi import Request

from .common import APIError
from .gpu import native, native_lease_rules, native_workflow_prefs, native_workspace, native_workspace_rules
from .native_proxy import get_native_gateway

_ORIGINAL_ASYNC_CLIENT = httpx.AsyncClient
_PENDING_WORKFLOW_PREP_TTL = 7200.0
_PENDING_WORKFLOW_PREP_MAX = 256
_PENDING_WORKFLOW_PREP_LOCK = threading.Lock()
_PENDING_WORKFLOW_PREPS: dict[tuple[str, str, str], dict[str, Any]] = {}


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


@asynccontextmanager
async def _http_client(app, *, timeout: float | None = None):
    if app is not None and httpx.AsyncClient is _ORIGINAL_ASYNC_CLIENT:
        yield get_native_gateway(app).http_client()
        return
    from .net_proxy import httpx_proxy_kwargs

    kwargs = {"timeout": timeout} if timeout is not None else {}
    async with httpx.AsyncClient(**httpx_proxy_kwargs("default", trust_env=False, is_async=True), **kwargs) as client:
        yield client


def _local_lease(request, owner):
    repo = request.app.state.repo
    lease = native.active_lease(repo, owner)
    if not lease or not lease.get("native_ready") or native.lease_storage(repo, lease)["model_storage_mode"] != "local":
        raise APIError("NATIVE_NOT_LOCAL", "请先启动本地模型模式的原生 ComfyUI", 409)
    return repo, lease


def _require_ready_native_lease(repo, owner_id: str) -> dict[str, Any]:
    lease = native.active_lease(repo, owner_id)
    if not lease:
        raise APIError(
            "NATIVE_NOT_RUNNING",
            "原生 ComfyUI 尚未启动，请先启动原生 ComfyUI 实例后再生成",
            409,
            True,
        )
    if not lease.get("native_ready") or lease.get("native_draining") or native_lease_rules.restart_active(lease):
        raise APIError(
            "NATIVE_INSTANCE_TRANSITIONING",
            "原生 ComfyUI 正在启动、重启或停止中，请等待就绪后再提交生成",
            409,
            True,
        )
    return lease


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
    if not lease or not lease.get("native_ready") or native_lease_rules.restart_active(lease):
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


def _normalize_native_workflow_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise APIError("WORKFLOW_INVALID_PATH", "请提供有效的工作流文件名", 422)
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned.lower().endswith(".json"):
        cleaned = f"{cleaned}.json"
    return native_workspace_rules.validate_workflow_relpath(cleaned)


def _extract_pure_api_graph(raw: Any) -> dict[str, Any] | None:
    from .gpu.model_dependencies import _is_api_prompt_graph, _is_visual_workflow

    if not isinstance(raw, dict) or not raw:
        return None
    if _is_api_prompt_graph(raw) and not _is_visual_workflow(raw):
        return raw
    if isinstance(raw.get("prompt"), dict) and _is_api_prompt_graph(raw["prompt"]):
        return raw["prompt"]
    return None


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
    relpath = native_workspace_rules.validate_workflow_relpath(path)
    if source == "comfy" and account_id is None:
        lease = await asyncio.to_thread(native.active_lease, repo, owner_id)
        if (
            lease
            and lease.get("native_ready")
            and not lease.get("native_draining")
            and not native_lease_rules.restart_active(lease)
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
    relpath = native_workspace_rules.validate_workflow_relpath(path)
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
