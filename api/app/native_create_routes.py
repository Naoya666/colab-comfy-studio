"""Native ComfyUI Quick-Create form schema, media upload, submit, status, output view, and preset routes."""
from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from fastapi import APIRouter, Depends, Query, Request

from . import native_api, native_model_api, native_route_helpers
from .common import APIError, current_user, ok
from .gpu import (
    native,
    native_form,
    native_lease_rules,
    native_output_attribution,
    native_presets,
    native_workflow_prefs,
    native_workspace,
    native_workspace_cache,
    native_workspace_rules,
)
from .native_route_helpers import (
    _extract_api_graph_node_classes,
    _fetch_scoped_object_info,
    _load_workflow_doc_for_create,
    _normalize_native_workflow_path,
    _optional_account_id,
    _register_pending_workflow_prep,
    _require_bool,
)

router = APIRouter()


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
    relpath = native_workspace_rules.validate_workflow_relpath(path)
    api_graph, source_origin, drive_account_id, pref_item, bound_api_path = await native_route_helpers._load_executable_api_for_workflow(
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
                native_workspace_cache.load_persisted_workspace_cache, repo, user["id"], drive_account_id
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
        and not native_lease_rules.restart_active(lease)
    ):
        try:
            base, auth = await native.backend_async(repo, user["id"], lease, request.app)
            async with native_route_helpers._http_client(request.app) as client:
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
    lease = await asyncio.to_thread(native_route_helpers._require_ready_native_lease, repo, user["id"])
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
        async with native_route_helpers._http_client(request.app) as client:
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
    lease = await asyncio.to_thread(native_route_helpers._require_ready_native_lease, repo, user["id"])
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
        async with native_route_helpers._http_client(request.app) as client:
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
    lease = await asyncio.to_thread(native_route_helpers._require_ready_native_lease, repo, user["id"])
    storage = await asyncio.to_thread(native.lease_storage, repo, lease)
    if storage.get("model_storage_mode") != "local":
        return ok({"state": "ready", "models": [], "skipped": True}, request, 202)

    api_graph, _origin, drive_account_id, pref_item, _bound_path = await native_route_helpers._load_executable_api_for_workflow(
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
        async with native_route_helpers._http_client(request.app) as client:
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
    lease = await asyncio.to_thread(native_route_helpers._require_ready_native_lease, repo, user["id"])
    api_graph, _origin, _drive_account_id, pref_item, _bound_path = await native_route_helpers._load_executable_api_for_workflow(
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
        async with native_route_helpers._http_client(request.app) as client:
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
    lease = await asyncio.to_thread(native_route_helpers._require_ready_native_lease, repo, user["id"])
    api_graph, _origin, _drive_account_id, pref_item, _bound_path = await native_route_helpers._load_executable_api_for_workflow(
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
        async with native_route_helpers._http_client(request.app) as client:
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
    if not lease or not lease.get("native_ready") or lease.get("native_draining") or native_lease_rules.restart_active(lease):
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

    async with native_route_helpers._http_client(request.app) as client:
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
    lease = await asyncio.to_thread(native_route_helpers._require_ready_native_lease, repo, user["id"])
    base, auth = await native.backend_async(repo, user["id"], lease, request.app)

    req_headers = {**auth, "Accept-Encoding": "identity"}
    range_hdr = request.headers.get("range")
    if range_hdr:
        req_headers["Range"] = range_hdr

    client_cm = native_route_helpers._http_client(request.app)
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
    lease = await asyncio.to_thread(native_route_helpers._require_ready_native_lease, repo, user["id"])
    base, auth = await native.backend_async(repo, user["id"], lease, request.app)
    async with native_route_helpers._http_client(request.app) as client:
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

