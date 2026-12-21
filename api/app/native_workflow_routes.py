"""Native ComfyUI workflow management, preferences, presets, API binding, and Tavern export routes."""
from __future__ import annotations

import asyncio
import json
import time
from typing import Any
from urllib.parse import quote as url_quote
from uuid import uuid4

import httpx
from fastapi import APIRouter, Body, Depends, Query, Request

from . import native_model_api, native_route_helpers
from .common import APIError, admin, current_user, ok
from .gpu import (
    native,
    native_form,
    native_lease_rules,
    native_presets,
    native_workflow_prefs,
    native_workspace,
    native_workspace_cache,
    native_workspace_rules,
)
from .native_route_helpers import (
    _extract_api_graph_node_classes,
    _extract_pure_api_graph,
    _fetch_scoped_object_info,
    _local_lease,
    _normalize_native_workflow_path,
    _optional_account_id,
    _require_bool,
)

router = APIRouter()


@router.get("/workflows")
async def list_workflows(request: Request, refresh: bool = False, user=Depends(current_user)):
    repo, lease = await asyncio.to_thread(_local_lease, request, user["id"])
    base, auth = await native.backend_async(repo, user["id"], lease, request.app)
    suffix = "/workflows?refresh=1" if refresh else "/workflows"
    async with native_route_helpers._http_client(request.app) as client:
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
        async with native_route_helpers._http_client(request.app) as client:
            result = await native_model_api.rpc(
                client, "POST", base, native_model_api.headers(base, auth, lease, repo=repo), "/workflows",
                body={"name": body["name"], "workflow": body["workflow"], "overwrite": body.get("overwrite", False)},
            )
        await asyncio.to_thread(native_workspace_cache.invalidate_workspace_cache, user["id"], repo=repo)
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
        async with native_route_helpers._http_client(request.app) as client:
            result = await native_model_api.rpc(
                client, "POST", base, native_model_api.headers(base, auth, lease, repo=repo), "/workflows/delete",
                body={"source": source, "path": path},
            )
        await asyncio.to_thread(native_workspace_cache.invalidate_workspace_cache, user["id"], repo=repo)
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


@router.get("/workflows/content")
async def get_native_workflow_content(
    request: Request,
    path: str = Query(...),
    source: str = Query(default="comfy"),
    account_id: str | None = Query(default=None),
    user=Depends(current_user),
):
    from .gpu.model_dependencies import _is_api_prompt_graph, _is_visual_workflow

    if account_id is not None and (not account_id.strip() or len(account_id) > 128):
        raise APIError("WORKSPACE_INVALID_INPUT", "account_id 格式无效", 422)
    relpath = native_workspace_rules.validate_workflow_relpath(path)
    repo = request.app.state.repo

    # When Native ComfyUI is online and ready, prefer reading live comfy workflows from ComfyUI userdata.
    if source == "comfy" and account_id is None:
        lease = await asyncio.to_thread(native.active_lease, repo, user["id"])
        if (
            lease
            and lease.get("native_ready")
            and not lease.get("native_draining")
            and not native_lease_rules.restart_active(lease)
        ):
            try:
                base, auth = await native.backend_async(repo, user["id"], lease, request.app)
                encoded = url_quote(f"workflows/{relpath}", safe="")
                async with native_route_helpers._http_client(request.app) as client:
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
        if not lease.get("native_ready") or lease.get("native_draining") or native_lease_rules.restart_active(lease):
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
            async with native_route_helpers._http_client(request.app) as client:
                await native_model_api.rpc(
                    client,
                    "POST",
                    base,
                    native_model_api.headers(base, auth, lease, repo=repo),
                    "/workflows",
                    body={"name": relpath, "workflow": api_graph, "overwrite": overwrite},
                )
            await asyncio.to_thread(native_workspace_cache.invalidate_workspace_cache, owner_id, repo=repo)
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


@router.post("/workflows/import", status_code=201)
async def import_native_workflow(body: dict, request: Request, user=Depends(current_user)):
    """Import a ComfyUI workflow JSON (online via live ComfyUI or offline directly into Google Drive)."""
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
        if not lease.get("native_ready") or lease.get("native_draining") or native_lease_rules.restart_active(lease):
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
                        async with native_route_helpers._http_client(request.app) as client:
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
                async with native_route_helpers._http_client(request.app) as client:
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
                async with native_route_helpers._http_client(request.app) as client:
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

            await asyncio.to_thread(native_workspace_cache.invalidate_workspace_cache, user["id"], repo=repo)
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
            native_workspace_cache.load_persisted_workspace_cache, repo, user["id"], drive_account_id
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
            native_workspace_cache.load_persisted_workspace_cache, repo, user["id"], drive_account_id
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
    relpath = native_workspace_rules.validate_workflow_relpath(path)
    api_graph, _origin, drive_account_id, pref_item, _bound_path = await native_route_helpers._load_executable_api_for_workflow(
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
