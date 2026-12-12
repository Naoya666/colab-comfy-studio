"""Authenticated routes for built-in LLM provider settings, presets, image staging, and streaming prompt assistant."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Body, Depends, Header, Query, Request, Response
from fastapi.responses import StreamingResponse
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser

from .common import APIError, admin, current_user, get_store, ok
from .db import utc_isoformat, utcnow
from .integrations import openai_compat
from .llm_image_prep import (
    MAX_IMAGE_BYTES,
    delete_llm_stage,
    read_generation_thumb,
    stage_llm_image,
)
from .llm_presets import (
    create_preset,
    delete_preset,
    export_presets,
    get_preset,
    import_presets,
    list_presets,
    output_format_instruction,
    render_preset_messages,
    resolve_output_mode,
    update_preset,
    validate_preset_payload,
)
from .llm_runner import (
    cancel_generation,
    clear_generations,
    delete_generation,
    get_generation_detail,
    list_generations,
    start_generation,
    stream_generation_sse,
)
from .llm_workflow_context import build_moss_layout_context, build_workflow_context

settings_router = APIRouter(prefix="/api/settings/llm", tags=["llm settings"])
llm_router = APIRouter(prefix="/api/llm", tags=["llm prompt assistant"])

_NO_STORE_HEADERS = {
    "Cache-Control": "private, no-store",
    "Pragma": "no-cache",
    "X-Content-Type-Options": "nosniff",
}


# ---------------------------------------------------------------------------
# 8.1 Provider & Default Settings (/api/settings/llm/...)
# ---------------------------------------------------------------------------


@settings_router.get("/config")
def get_config(request: Request, user=Depends(current_user), store=Depends(get_store)):
    return ok(openai_compat.get_llm_config(store, user["id"]), request)


@settings_router.patch("/defaults")
def patch_defaults(
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    admin(user)
    updated = openai_compat.update_llm_defaults(store, user["id"], body)
    return ok(updated, request)


@settings_router.post("/providers")
def post_provider(
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    admin(user)
    created = openai_compat.create_provider(store, user["id"], body)
    return ok(created, request, 201)


@settings_router.post("/providers/models")
async def post_provider_models(
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    admin(user)
    endpoint, api_key, extra_headers, _, timeout_s, _ = openai_compat.resolve_draft_or_saved_target(
        store, user["id"], body
    )
    try:
        result = await openai_compat.fetch_models_async(
            endpoint,
            api_key=api_key or None,
            extra_headers=extra_headers,
            timeout_seconds=min(timeout_s, 45.0),
        )
    except openai_compat.LlmApiError as exc:
        raise APIError(exc.code, exc.message, exc.status_code) from exc
    return ok(result, request)


@settings_router.post("/providers/test")
async def post_provider_test(
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    admin(user)
    endpoint, api_key, extra_headers, model, timeout_s, saved = openai_compat.resolve_draft_or_saved_target(
        store, user["id"], body
    )
    try:
        result = await openai_compat.test_model_async(
            endpoint,
            model=model,
            api_key=api_key or None,
            extra_headers=extra_headers,
            timeout_seconds=min(timeout_s, 60.0),
        )
    except openai_compat.LlmApiError as exc:
        if saved is not None:
            await run_in_threadpool(
                openai_compat.record_provider_test_result,
                store,
                user["id"],
                saved["id"],
                int(saved.get("version") or 0),
                status="error",
                checked_at=utc_isoformat(utcnow()),
                error=exc.message,
            )
        raise APIError(exc.code, exc.message, exc.status_code) from exc

    if saved is not None:
        await run_in_threadpool(
            openai_compat.record_provider_test_result,
            store,
            user["id"],
            saved["id"],
            int(saved.get("version") or 0),
            status="ok",
            checked_at=result["checked_at"],
            error="",
        )
    return ok(result, request)


@settings_router.patch("/providers/{provider_id}")
def patch_provider(
    provider_id: str,
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    admin(user)
    updated = openai_compat.update_provider(store, user["id"], provider_id, body)
    return ok(updated, request)


@settings_router.delete("/providers/{provider_id}")
def remove_provider(
    provider_id: str,
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    admin(user)
    openai_compat.delete_provider(store, user["id"], provider_id)
    return ok({"deleted": True, "id": provider_id}, request)


# ---------------------------------------------------------------------------
# 8.2 Prompt Presets (/api/llm/presets/...)
# ---------------------------------------------------------------------------


@llm_router.get("/presets")
def get_presets(
    request: Request,
    scope: str | None = Query(default=None),
    user=Depends(current_user),
    store=Depends(get_store),
):
    if scope is not None and scope not in {"creation", "reverse"}:
        raise APIError("LLM_PRESET_INVALID", "scope 仅支持 creation 或 reverse", 422)
    items = list_presets(store, user["id"], scope=scope)
    return ok({"presets": items}, request)


@llm_router.get("/presets/export")
def get_presets_export(
    request: Request,
    preset_id: str | None = Query(default=None),
    scope: str | None = Query(default=None),
    user=Depends(current_user),
    store=Depends(get_store),
):
    bundle = export_presets(store, user["id"], preset_id=preset_id, scope=scope)
    return ok(bundle, request)


@llm_router.post("/presets/import")
def post_presets_import(
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    imported = import_presets(store, user["id"], body)
    return ok({"imported": imported, "count": len(imported)}, request, 201)


@llm_router.post("/presets/dry-run")
def post_presets_dry_run(
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("LLM_REQUEST_INVALID", "dry-run 参数必须是对象", 422)

    if isinstance(body.get("preset"), dict):
        preset = validate_preset_payload(body["preset"], partial=False)
        preset["id"] = str(body["preset"].get("id") or "draft")
    else:
        preset_id = str(body.get("preset_id") or "builtin:creation_smart_expand")
        preset = get_preset(store, user["id"], preset_id)

    workflow_id = str(body.get("workflow_id") or "").strip() or None
    params_snapshot = body.get("params_snapshot") if isinstance(body.get("params_snapshot"), dict) else {}

    wf_ctx = build_workflow_context(
        store,
        user["id"],
        workflow_id=workflow_id,
        params_snapshot=params_snapshot,
    )
    effective_slots = wf_ctx["effective_slots"]
    resolved_mode = resolve_output_mode(str(preset.get("output_mode") or "auto"), effective_slots)

    attached_labels = body.get("attached_image_labels") or []
    if not isinstance(attached_labels, list):
        attached_labels = []
    preview_imgs = [
        {"label": str(lbl or f"图{i + 1}"), "data_url": "data:image/jpeg;base64,<DRY_RUN_OMITTED>"}
        for i, lbl in enumerate(attached_labels[:6])
    ]
    attached_info = ", ".join(f"[{img['label']}]" for img in preview_imgs)

    from .gpu.reverse_models import PROMPTS as REVERSE_PROMPTS

    output_style = str(body.get("output_style") or "english_detailed")
    macros = {
        "workflow_context": wf_ctx["workflow_context"],
        "workflow_models": wf_ctx["workflow_models"],
        "workflow_slots": wf_ctx["workflow_slots"],
        "workflow_notes": wf_ctx["workflow_notes"],
        "workflow_raw_json": wf_ctx["workflow_raw_json"],
        "dialect": wf_ctx["dialect"],
        "dialect_guide": wf_ctx["dialect_guide"],
        "lora_triggers": wf_ctx["lora_triggers"],
        "fixed_prompts": wf_ctx["fixed_prompts"],
        "json_schema": wf_ctx["json_schema"],
        "moss_layout_context": build_moss_layout_context(params_snapshot, str(body.get("current_prompt") or "")),
        "current_prompt": str(body.get("current_prompt") or ""),
        "current_negative_prompt": str(body.get("current_negative_prompt") or ""),
        "attached_images_info": attached_info,
        "user_input": str(body.get("user_input") or ""),
        "previous_positive": str(body.get("previous_positive") or ""),
        "previous_negative": str(body.get("previous_negative") or ""),
        "previous_json": str(body.get("previous_json") or ""),
        "output_style": output_style,
        "output_style_instruction": REVERSE_PROMPTS.get(output_style, ""),
        "output_format_instruction": output_format_instruction(resolved_mode, preset.get("postprocess") or {}),
    }

    supports_prefill = bool(body.get("supports_prefill", True))
    rendered = render_preset_messages(
        preset,
        macros,
        images=preview_imgs,
        supports_prefill=supports_prefill,
    )
    return ok(
        {
            "effective_slots": effective_slots,
            "dialect": wf_ctx["dialect"],
            "resolved_output_mode": resolved_mode,
            "workflow_context": wf_ctx["workflow_context"],
            "messages": rendered["preview_messages"],
            "prefill_text": rendered["prefill_text"],
            "warnings": rendered["warnings"],
        },
        request,
    )


@llm_router.post("/presets")
def post_preset(
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    created = create_preset(store, user["id"], body)
    return ok(created, request, 201)


@llm_router.patch("/presets/{preset_id}")
def patch_preset(
    preset_id: str,
    body: dict[str, Any],
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    updated = update_preset(store, user["id"], preset_id, body)
    return ok(updated, request)


@llm_router.delete("/presets/{preset_id}")
def remove_preset(
    preset_id: str,
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    delete_preset(store, user["id"], preset_id)
    return ok({"deleted": True, "id": preset_id}, request)


# ---------------------------------------------------------------------------
# 8.3 Image Staging, Idempotent Generation, Replayable SSE & History
# ---------------------------------------------------------------------------


async def _limited_body(request: Request, limit: int):
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            raise APIError("LLM_IMAGE_TOO_LARGE", "单张图片不能超过 20 MiB", 413)
        yield chunk


class _LlmImageMultipart(MultiPartParser):
    def on_part_data(self, data, start, end):
        size = getattr(self, "image_size", 0) + end - start
        if size > MAX_IMAGE_BYTES:
            raise APIError("LLM_IMAGE_TOO_LARGE", "单张图片不能超过 20 MiB", 413)
        self.image_size = size
        super().on_part_data(data, start, end)


@llm_router.post("/stage-image")
async def post_stage_image(
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("multipart/form-data"):
        raise APIError("LLM_IMAGE_INVALID", "请以 multipart/form-data 上传图片文件（字段名 image）", 400)
    try:
        form = await _LlmImageMultipart(
            request.headers,
            _limited_body(request, MAX_IMAGE_BYTES + 65536),
            max_files=1,
            max_fields=2,
        ).parse()
    except MultiPartException as exc:
        raise APIError("LLM_IMAGE_INVALID", "请选择一张图片上传", 400) from exc
    try:
        upload = form.get("image")
        if not isinstance(upload, UploadFile):
            raise APIError("LLM_IMAGE_INVALID", "请选择一张图片上传（字段名 image）", 400)
        data = await upload.read(MAX_IMAGE_BYTES + 1)
    finally:
        await form.close()

    defaults = openai_compat.get_llm_defaults(store, user["id"])
    edge_cfg = int(defaults.get("image_max_edge") if defaults.get("image_max_edge") is not None else 1536)
    stage_max_edge = 0 if edge_cfg == 0 else 2048
    result = await run_in_threadpool(
        stage_llm_image,
        store,
        user["id"],
        data,
        stage_max_edge=stage_max_edge,
    )
    return ok(result, request, 201)


@llm_router.delete("/stage-image/{stage_id}")
def delete_stage_image(
    stage_id: str,
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    delete_llm_stage(store, user["id"], stage_id)
    return ok({"deleted": True, "stage_id": stage_id}, request)


@llm_router.post("/generations")
def post_generation(
    body: dict[str, Any],
    request: Request,
    idempotency_key: Annotated[str | None, Header()] = None,
    user=Depends(current_user),
    store=Depends(get_store),
):
    result = start_generation(
        store,
        user["id"],
        body,
        idempotency_key=idempotency_key or "",
    )
    return ok(result, request, 202)


@llm_router.get("/generations/{generation_id}/stream")
async def get_generation_stream(
    generation_id: str,
    after_seq: int | None = Query(default=None),
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
    user=Depends(current_user),
    store=Depends(get_store),
):
    cursor: int | None = after_seq
    if cursor is None and last_event_id is not None and str(last_event_id).strip().isdigit():
        cursor = int(str(last_event_id).strip())

    # Validate existence & ownership before returning StreamingResponse
    row = store.get("llm_generations", generation_id, user["id"])
    if not row:
        raise APIError("NOT_FOUND", "提示词生成记录不存在", 404)

    headers = {
        "Cache-Control": "private, no-store, no-transform",
        "X-Accel-Buffering": "no",
        "Connection": "keep-alive",
    }
    return StreamingResponse(
        stream_generation_sse(store, user["id"], generation_id, after_seq=cursor),
        media_type="text/event-stream",
        headers=headers,
    )


@llm_router.post("/generations/{generation_id}/cancel")
def post_generation_cancel(
    generation_id: str,
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    result = cancel_generation(store, user["id"], generation_id)
    return ok(result, request)


@llm_router.post("/generations/clear")
def post_generations_clear(
    request: Request,
    body: dict[str, Any] | None = Body(default=None),
    user=Depends(current_user),
    store=Depends(get_store),
):
    payload = body or {}
    state = str(payload.get("state") or "").strip() or None
    older_than_days = payload.get("older_than_days")
    generation_ids = None
    if "generation_ids" in payload:
        ids = payload["generation_ids"]
        if not isinstance(ids, list) or not all(isinstance(i, str) and i.strip() for i in ids):
            raise APIError("VALIDATION_ERROR", "generation_ids 必须是记录 ID 数组", 422)
        generation_ids = set(ids)
    if older_than_days is not None:
        if isinstance(older_than_days, bool) or not isinstance(older_than_days, int) or older_than_days < 0:
            raise APIError("VALIDATION_ERROR", "older_than_days 必须为非负整数", 422)
    result = clear_generations(
        store,
        user["id"],
        state=state,
        older_than_days=older_than_days,
        generation_ids=generation_ids,
    )
    return ok(result, request)


@llm_router.get("/generations")
def get_generations(
    request: Request,
    workflow_key: str | None = Query(default=None),
    state: str | None = Query(default=None),
    q: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    include_summary: bool = Query(default=False),
    user=Depends(current_user),
    store=Depends(get_store),
):
    result = list_generations(
        store,
        user["id"],
        workflow_key=workflow_key,
        state=state,
        q=q,
        limit=limit,
        offset=offset,
        include_summary=include_summary,
    )
    return ok(result, request)


@llm_router.get("/generations/{generation_id}")
def get_generation(
    generation_id: str,
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    return ok(get_generation_detail(store, user["id"], generation_id), request)


@llm_router.get("/generations/{generation_id}/thumbs/{index}")
def get_generation_thumb(
    generation_id: str,
    index: int,
    user=Depends(current_user),
    store=Depends(get_store),
):
    row = store.get("llm_generations", generation_id, user["id"])
    if not row:
        return Response(status_code=404, headers=_NO_STORE_HEADERS)
    content = read_generation_thumb(user["id"], generation_id, index)
    if content is None:
        return Response(status_code=404, headers=_NO_STORE_HEADERS)
    return Response(content=content, media_type="image/webp", headers=_NO_STORE_HEADERS)


@llm_router.delete("/generations/{generation_id}")
def remove_generation(
    generation_id: str,
    request: Request,
    user=Depends(current_user),
    store=Depends(get_store),
):
    delete_generation(store, user["id"], generation_id)
    return ok({"deleted": True, "id": generation_id}, request)
