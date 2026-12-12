"""FastAPI routes for LoRA Training Studio (Stage 1: datasets, chunked ZIP import & standard ZIP export)."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from typing import Annotated

from fastapi import APIRouter, Body, Depends, File, Form, Header, Query, Request, Response, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from .common import APIError, admin, current_user, get_store, ok
from .config import settings
from .gpu import fizgig_config
from .gpu.caption_service import (
    CaptionService,
    open_drive_readonly_stream,
    resolve_signed_download_context,
)
from .gpu.dataset_service import DatasetService
from .gpu.fizgig_session_service import FizgigSessionService
from .gpu.instances import InstanceService
from .gpu.repository import Repository
from .gpu.train_service import TrainRunService
from .port_listeners import probe_port_available
from .studio_sessions import read_studio_session

router = APIRouter(prefix="/api/gpu/train", tags=["lora-training"])


def _require_lora_training_enabled() -> None:
    if not settings.lora_training_enabled:
        raise APIError("LORA_TRAINING_DISABLED", "服务端已通过 LORA_TRAINING_ENABLED=0 关闭炼丹工作台", 403)


class CreateDatasetBody(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = Field(default="", max_length=1000)
    target_arch: str = Field(default="anima")
    concept_type: str = Field(default="style")
    trigger_word: str = Field(default="", max_length=120)
    keep_tokens: int = Field(default=1, ge=0, le=20)
    default_caption_prompt: str = Field(default="", max_length=2000)
    rgba_bg_color: str = Field(default="#FFFFFF")


class UpdateDatasetBody(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=120)
    description: str | None = Field(default=None, max_length=1000)
    target_arch: str | None = None
    concept_type: str | None = None
    trigger_word: str | None = Field(default=None, max_length=120)
    keep_tokens: int | None = Field(default=None, ge=0, le=20)
    default_caption_prompt: str | None = Field(default=None, max_length=2000)
    rgba_bg_color: str | None = None


class GalleryImportPreviewBody(BaseModel):
    file_ids: list[str] = Field(..., min_length=1, max_length=100)


class GalleryImportBody(BaseModel):
    file_ids: list[str] = Field(..., min_length=1, max_length=100)
    inherit_prompt: bool = False


class UpdateDatasetItemBody(BaseModel):
    expected_version: int = Field(..., ge=0)
    caption: str | None = Field(default=None, max_length=8000)
    included: bool | None = None


class BatchCaptionEditBody(BaseModel):
    action: str
    item_ids: list[str] | None = None
    trigger_word: str | None = Field(default=None, max_length=120)
    tags: list[str] | None = None
    find: str | None = Field(default=None, max_length=1000)
    replace: str | None = Field(default=None, max_length=1000)
    text: str | None = Field(default=None, max_length=1000)
    included: bool | None = None
    case_sensitive: bool = False


class InitZipImportBody(BaseModel):
    filename: str = Field(..., min_length=1, max_length=255)
    total_bytes: int = Field(..., ge=1)
    chunk_size_bytes: int | None = Field(default=None, ge=1)
    inherit_prompt: bool = False


class ExportDatasetZipBody(BaseModel):
    include_excluded: bool = False


class CaptionPreviewBody(BaseModel):
    engine: str = Field(default="wd14-swinv2-v3", min_length=1, max_length=64)
    wd14_model_key: str | None = Field(default=None, max_length=64)
    vlm_model_key: str | None = Field(default=None, max_length=64)
    provider: str | None = Field(default=None, max_length=32)
    account_id: str | None = Field(default=None, max_length=128)
    compute_spec: dict | None = None
    lifecycle: str = Field(default="save")
    retain_idle_minutes: int = Field(default=0, ge=0, le=15)
    overwrite_mode: str = Field(default="uncaptioned_only")
    item_ids: list[str] | None = None
    resume_from_run_id: str | None = Field(default=None, max_length=80)
    retry_failed: bool = False
    llm_provider_id: str | None = Field(default=None, max_length=128)


class CaptionSubmitBody(CaptionPreviewBody):
    target_mode: str = Field(default="create_new")
    target_instance_id: str | None = Field(default=None, max_length=128)
    confirm_lifetime_shortening: bool = False
    max_runtime_minutes: int | None = Field(default=None, ge=10, le=240)
    prompt_template: str = Field(default="style_debias", max_length=64)
    custom_system_prompt: str | None = Field(default=None, max_length=4000)
    custom_user_prompt: str | None = Field(default=None, max_length=4000)
    save_prompt_to_dataset: bool = False
    prepend_trigger: bool = False
    wd14_general_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    wd14_character_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    wd14_general_mcut: bool = False
    wd14_character_mcut: bool = False
    wd14_keep_rating: bool = False
    wd14_replace_underscores: bool = True


class ResolveConflictItem(BaseModel):
    item_id: str = Field(..., min_length=1, max_length=80)
    decision: str = Field(..., pattern="^(accept_new|keep_manual)$")
    expected_version: int | None = Field(default=None, ge=0)


class ResolveCaptionConflictsBody(BaseModel):
    resolutions: list[ResolveConflictItem] = Field(..., min_length=1, max_length=500)


@router.get("/datasets")
def list_datasets(request: Request, user=Depends(current_user), st=Depends(get_store)):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok({"datasets": svc.list_datasets()}, request)


@router.post("/datasets")
def create_dataset(
    body: CreateDatasetBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    dataset = svc.create_dataset(
        name=body.name,
        description=body.description,
        target_arch=body.target_arch,
        concept_type=body.concept_type,
        trigger_word=body.trigger_word,
        keep_tokens=body.keep_tokens,
        default_caption_prompt=body.default_caption_prompt,
        rgba_bg_color=body.rgba_bg_color,
    )
    return ok(dataset, request)


@router.get("/datasets/{dataset_id}")
def get_dataset(
    dataset_id: str,
    request: Request,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=48, ge=1, le=200),
    q: str = Query(default=""),
    tag: str = Query(default=""),
    included: bool | None = Query(default=None),
    captioned: bool | None = Query(default=None),
    warning: str = Query(default=""),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    detail = svc.get_dataset_detail(
        dataset_id,
        page=page,
        page_size=page_size,
        q=q,
        tag=tag,
        included=included,
        captioned=captioned,
        warning=warning,
    )
    return ok(detail, request)


@router.patch("/datasets/{dataset_id}")
def update_dataset(
    dataset_id: str,
    body: UpdateDatasetBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    updated = svc.update_dataset(dataset_id, body.model_dump(exclude_unset=True))
    return ok(updated, request)


@router.delete("/datasets/{dataset_id}")
def delete_dataset(
    dataset_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok(svc.delete_dataset(dataset_id), request)


@router.post("/datasets/{dataset_id}/import/files")
async def import_dataset_files(
    dataset_id: str,
    request: Request,
    files: Annotated[list[UploadFile], File(...)],
    inherit_prompt: Annotated[bool, Form()] = False,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    if not files:
        raise APIError("VALIDATION_ERROR", "请至少选择一张图片上传", 422)
    payloads: list[tuple[str, bytes]] = []
    for upload in files:
        raw = await upload.read()
        payloads.append((upload.filename or "image.png", raw))
    svc = DatasetService(st, user["id"])
    result = svc.import_local_files(dataset_id, payloads, inherit_prompt=inherit_prompt)
    return ok(result, request)


@router.post("/datasets/{dataset_id}/import/gallery/preview")
def preview_gallery_import(
    dataset_id: str,
    body: GalleryImportPreviewBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok(svc.preview_gallery_import(dataset_id, body.file_ids), request)


@router.post("/datasets/{dataset_id}/import/gallery")
def import_from_gallery(
    dataset_id: str,
    body: GalleryImportBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok(
        svc.import_from_gallery(
            dataset_id,
            body.file_ids,
            inherit_prompt=body.inherit_prompt,
        ),
        request,
    )


@router.patch("/datasets/{dataset_id}/items/{item_id}")
def update_dataset_item(
    dataset_id: str,
    item_id: str,
    body: UpdateDatasetItemBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    updated = svc.update_item(
        dataset_id,
        item_id,
        expected_version=body.expected_version,
        caption=body.caption,
        included=body.included,
    )
    return ok(updated, request)


@router.delete("/datasets/{dataset_id}/items/{item_id}")
def delete_dataset_item(
    dataset_id: str,
    item_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok(svc.delete_item(dataset_id, item_id), request)


@router.post("/datasets/{dataset_id}/items/batch-caption-edit")
def batch_caption_edit(
    dataset_id: str,
    body: BatchCaptionEditBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok(svc.batch_edit_captions(dataset_id, body.model_dump(exclude_none=True)), request)


@router.get("/datasets/{dataset_id}/items/{item_id}/thumb")
def get_dataset_item_thumb(
    dataset_id: str,
    item_id: str,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    thumb_bytes = svc.read_item_thumb(dataset_id, item_id)
    return Response(
        content=thumb_bytes,
        media_type="image/webp",
        headers={"Cache-Control": "private, no-store"},
    )


# ── Chunked Resumable ZIP Import ──────────────────────────────────────────────


@router.post("/datasets/{dataset_id}/import/zip/init")
def init_dataset_zip_import(
    dataset_id: str,
    body: InitZipImportBody,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    record = svc.init_zip_import(
        dataset_id,
        filename=body.filename,
        total_bytes=body.total_bytes,
        chunk_size_bytes=body.chunk_size_bytes,
        inherit_prompt=body.inherit_prompt,
        idempotency_key=str(idempotency_key or ""),
    )
    return ok(record, request)


def _parse_int_param(value: int | None, header_value: str | None, name: str) -> int:
    if value is not None:
        return int(value)
    if header_value is not None and header_value.strip():
        try:
            return int(header_value.strip())
        except ValueError as exc:
            raise APIError("VALIDATION_ERROR", f"参数 {name} 必须为整数", 422) from exc
    raise APIError("VALIDATION_ERROR", f"缺少必填分片校验参数 {name}", 422)


@router.put("/datasets/{dataset_id}/import/zip/{import_id}/chunks/{chunk_idx}")
async def upload_dataset_zip_chunk(
    dataset_id: str,
    import_id: str,
    chunk_idx: int,
    request: Request,
    offset: int | None = Query(default=None, ge=0),
    size: int | None = Query(default=None, ge=1),
    chunk_sha256: str | None = Query(default=None),
    x_chunk_offset: str | None = Header(default=None, alias="X-Chunk-Offset"),
    x_chunk_size: str | None = Header(default=None, alias="X-Chunk-Size"),
    x_chunk_sha256: str | None = Header(default=None, alias="X-Chunk-Sha256"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    eff_offset = _parse_int_param(offset, x_chunk_offset, "offset")
    eff_size = _parse_int_param(size, x_chunk_size, "size")
    eff_sha = (chunk_sha256 or x_chunk_sha256 or "").strip()
    if not eff_sha:
        raise APIError("VALIDATION_ERROR", "缺少必填分片校验参数 chunk_sha256", 422)

    svc = DatasetService(st, user["id"])
    chunks_dir = svc.validate_zip_chunk_precheck(
        dataset_id,
        import_id,
        chunk_idx=chunk_idx,
        offset=eff_offset,
        size=eff_size,
        chunk_sha256=eff_sha,
    )

    tmp_path = chunks_dir / f".chunk_{chunk_idx}_{uuid.uuid4().hex[:10]}.tmp"
    digest = hashlib.sha256()
    written = 0
    max_chunk_bytes = int(settings.lora_dataset_upload_chunk_mb) * 1024 * 1024
    try:
        with open(tmp_path, "wb") as fh:
            async for piece in request.stream():
                if not piece:
                    continue
                written += len(piece)
                if written > max_chunk_bytes:
                    raise APIError(
                        "CHUNK_SIZE_TOO_LARGE",
                        f"分片体积超过 {settings.lora_dataset_upload_chunk_mb} MiB 上限",
                        413,
                    )
                if written > eff_size:
                    raise APIError(
                        "CHUNK_SIZE_MISMATCH",
                        f"实际上传字节超过声明分片长度 ({eff_size})",
                        400,
                    )
                digest.update(piece)
                fh.write(piece)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise

    record = svc.commit_zip_chunk_temp_file(
        dataset_id,
        import_id,
        chunk_idx=chunk_idx,
        offset=eff_offset,
        size=eff_size,
        chunk_sha256=eff_sha,
        tmp_path=tmp_path,
        actual_size=written,
        actual_sha256=digest.hexdigest(),
    )
    return ok(record, request)


@router.post("/datasets/{dataset_id}/import/zip/{import_id}/complete")
def complete_dataset_zip_import(
    dataset_id: str,
    import_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok(svc.complete_zip_import(dataset_id, import_id), request)


@router.get("/datasets/{dataset_id}/imports")
def list_dataset_imports(
    dataset_id: str,
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok({"imports": svc.list_zip_imports(dataset_id, limit=limit)}, request)


@router.get("/datasets/{dataset_id}/imports/{import_id}")
def get_dataset_import(
    dataset_id: str,
    import_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok(svc.get_zip_import(dataset_id, import_id), request)


@router.delete("/datasets/{dataset_id}/imports/{import_id}")
def cancel_dataset_import(
    dataset_id: str,
    import_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    return ok(svc.cancel_zip_import(dataset_id, import_id), request)


# ── Standard Fizgig/Kohya ZIP Export ──────────────────────────────────────────


@router.post("/datasets/{dataset_id}/export-zip")
def export_dataset_zip(
    dataset_id: str,
    body: ExportDatasetZipBody | None = Body(default=None),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = DatasetService(st, user["id"])
    include_excluded = bool(body.include_excluded) if body is not None else False
    return svc.export_dataset_zip(dataset_id, include_excluded=include_excluded)


# ── Batch Dataset Captioning (`dataset_caption`) ─────────────────────────────


@router.post("/datasets/{dataset_id}/caption/preview")
def preview_dataset_caption(
    dataset_id: str,
    body: CaptionPreviewBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = CaptionService(st, user["id"])
    return ok(svc.preview(dataset_id, body.model_dump(exclude_none=True)), request)


@router.post("/datasets/{dataset_id}/caption/jobs")
def submit_dataset_caption_job(
    dataset_id: str,
    body: CaptionSubmitBody,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = CaptionService(st, user["id"])
    result = svc.submit(
        dataset_id,
        body.model_dump(exclude_none=True),
        idempotency_key=str(idempotency_key or ""),
    )
    return ok(result, request, 202)


@router.get("/datasets/{dataset_id}/caption/runs")
def list_dataset_caption_runs(
    dataset_id: str,
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = CaptionService(st, user["id"])
    return ok({"runs": svc.list_runs(dataset_id, limit=limit)}, request)


@router.get("/caption/runs/{run_id}")
def get_caption_run(
    run_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = CaptionService(st, user["id"])
    return ok(svc.get_run(run_id), request)


@router.post("/caption/runs/{run_id}/resolve-conflicts")
def resolve_caption_conflicts(
    run_id: str,
    body: ResolveCaptionConflictsBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = CaptionService(st, user["id"])
    return ok(
        svc.resolve_conflicts(run_id, [item.model_dump() for item in body.resolutions]),
        request,
    )


@router.post("/caption/jobs/{job_id}/cancel")
def cancel_caption_job(
    job_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = CaptionService(st, user["id"])
    return ok(svc.cancel_job(job_id), request)


@router.get("/caption/internal-download/{job_id}/{file_id}")
def internal_caption_download(
    job_id: str,
    file_id: str,
    request: Request,
    exp: int = Query(...),
    sig: str = Query(..., min_length=16, max_length=128),
    st=Depends(get_store),
):
    """HMAC-signed, job_id+file_id-bound zero-disk read-only streaming proxy for Colab caption worker."""
    _require_lora_training_enabled()
    owner_id, drive_account_id = resolve_signed_download_context(
        st,
        job_id,
        file_id,
        exp=exp,
        sig=sig,
    )
    status_code, headers, chunk_iter = open_drive_readonly_stream(
        st,
        owner_id,
        drive_account_id,
        file_id,
        range_header=request.headers.get("range"),
    )
    return StreamingResponse(
        chunk_iter,
        status_code=status_code,
        headers=headers,
        media_type=headers.get("Content-Type", "application/octet-stream"),
    )


# ── Stage 2: Light Training (`lora_train`), Native Fizgig & Artifact Promotion ─


class TrainRunPreviewBody(BaseModel):
    dataset_id: str = Field(..., min_length=1, max_length=80)
    recipe_id: str | None = Field(default=None, max_length=64)
    arch: str | None = Field(default=None, max_length=32)
    account_id: str | None = Field(default=None, max_length=128)
    requested_spec: dict | None = None
    compute_spec: dict | None = None
    download_priority: str | None = Field(default="external_first", max_length=32)
    base_model_overrides: dict | None = None
    config: dict | None = None
    network_type: str | None = None
    network_dim: int | None = None
    network_alpha: int | None = None
    learning_rate: float | None = None
    optimizer: str | None = None
    lr_scheduler: str | None = None
    max_train_epochs: int | None = None
    num_repeats: int | None = None
    batch_size: int | None = None
    save_every_n_epochs: int | None = None
    sample_every_n_epochs: int | None = None
    sample_prompts: list[str] | None = None
    sample_seed: int | None = None
    resolution: int | None = None
    precision_mode: str | None = None
    enable_dop: bool | None = None
    block_swap: int | str | None = None
    save_state: bool | None = None
    keep_tokens: int | None = None
    use_speed_lora_preview: bool | None = None
    moss_lownoise_schedule: str | None = Field(default=None, max_length=64)
    post_completion_retention: dict | None = None
    max_cu_budget: float | None = None
    max_runtime_minutes: int | None = None


class TrainRunSubmitBody(TrainRunPreviewBody):
    name: str | None = Field(default=None, max_length=80)
    trigger_word: str | None = Field(default=None, max_length=120)
    allow_hot_reuse: bool = True


class TrainRunStopBody(BaseModel):
    mode: str = Field(default="save_and_stop", pattern="^(save_and_stop|force_abort)$")


class TrainRunResumeBody(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    account_id: str | None = Field(default=None, max_length=128)
    requested_spec: dict | None = None
    max_train_epochs: int | None = Field(default=None, ge=1, le=200)
    max_cu_budget: float | None = None
    post_completion_retention: dict | None = None
    use_speed_lora_preview: bool | None = None
    sample_every_n_epochs: int | None = Field(default=None, ge=0, le=200)
    sample_prompts: list[str] | None = None
    moss_lownoise_schedule: str | None = Field(default=None, max_length=64)


class BindBaseModelPresetBody(BaseModel):
    mode: str = Field(default="remote_only", pattern="^(remote_only|import_drive)$")
    include_optional: bool = False
    roles: list[str] | None = None


class PromoteCheckpointBody(BaseModel):
    filename: str | None = Field(default=None, max_length=200)
    display_name: str | None = Field(default=None, max_length=300)
    relative_path: str | None = Field(default=None, max_length=300)
    trigger_words: list[str] | None = None


class CleanupArtifactsBody(BaseModel):
    delete_unpromoted_checkpoints: bool = True
    delete_state: bool = True


class FizgigSessionPreviewBody(BaseModel):
    arch_list: list[str] = Field(default_factory=lambda: ["anima"])
    download_priority: str | None = Field(default="external_first", max_length=32)
    account_id: str | None = Field(default=None, max_length=128)
    requested_spec: dict | None = None
    compute_spec: dict | None = None
    mounted_dataset_ids: list[str] = Field(default_factory=list)
    base_model_overrides: dict | None = None
    extra_model_ids: list[str] = Field(default_factory=list)
    include_optional_roles: list[str] = Field(default_factory=list)
    mounted_loras: list[dict] = Field(default_factory=list)
    sync_state_enabled: bool = False
    retain_idle_minutes: int | None = Field(default=None, ge=5, le=60)
    max_runtime_minutes: int | None = Field(default=None, ge=30, le=720)
    max_cu_budget: float | None = None


class FizgigSessionStartBody(FizgigSessionPreviewBody):
    name: str | None = Field(default=None, max_length=80)
    allow_hot_reuse: bool = True


class FizgigSessionCloseBody(BaseModel):
    force: bool = False


@router.get("/slot")
def get_training_slot(request: Request, user=Depends(current_user), st=Depends(get_store)):
    _require_lora_training_enabled()
    repo = Repository(st)
    slot = InstanceService(repo).training_slot_status(user["id"])
    from .gpu import ccu
    from .gpu.train_repository import ACTIVE_TRAIN_RUN_STATES, TrainRepository

    train_repo = TrainRepository(st)
    runs = train_repo.list_train_runs(user["id"], limit=20)
    active_run = next((r for r in runs if r.get("state") in ACTIVE_TRAIN_RUN_STATES), None)
    active_session = FizgigSessionService(st, user["id"]).get_active_session()
    inst = slot.get("active_instance")
    live_cu_spent = 0.0
    if isinstance(inst, dict) and inst.get("id"):
        try:
            cu_info = ccu.instance_allocated_cu(repo, user["id"], inst["id"])
            live_cu_spent = round(float(cu_info.get("total_cu") or 0.0), 4)
        except Exception:
            live_cu_spent = 0.0
    enriched = {
        **slot,
        "active_run": active_run,
        "active_session": active_session,
        "live_cu_spent": live_cu_spent,
        "fizgig_native_enabled": bool(settings.lora_fizgig_native_enabled),
    }
    return ok(enriched, request)


@router.get("/recipes")
def get_train_recipes(
    request: Request,
    gpu: str | None = Query(default=None, max_length=32),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    return ok(svc.recipes(gpu_spec=gpu), request)


@router.post("/presets/{arch}/bind-models")
def bind_train_base_model_preset(
    arch: str,
    body: BindBaseModelPresetBody | None = Body(default=None),
    request: Request = None,  # type: ignore[assignment]
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    payload = body or BindBaseModelPresetBody()
    result = svc.bind_preset_models(
        arch,
        mode=payload.mode,
        include_optional=payload.include_optional,
        roles=payload.roles,
    )
    return ok(result, request)


@router.post("/runs/preview")
def preview_train_run(
    body: TrainRunPreviewBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    return ok(svc.preview_run(body.model_dump(exclude_none=True)), request)


@router.post("/runs")
def submit_train_run(
    body: TrainRunSubmitBody,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    run = svc.submit_run(body.model_dump(exclude_none=True), idempotency_key=str(idempotency_key or ""))
    return ok(run, request, 202)


@router.get("/runs")
def list_train_runs(
    request: Request,
    dataset_id: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    return ok({"runs": svc.list_runs(dataset_id=dataset_id, limit=limit)}, request)


@router.get("/runs/{run_id}")
def get_train_run_detail(
    run_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    return ok(svc.get_run_detail(run_id), request)


@router.post("/runs/{run_id}/stop")
def stop_train_run(
    run_id: str,
    body: TrainRunStopBody | None = Body(default=None),
    request: Request = None,  # type: ignore[assignment]
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    mode = body.mode if body is not None else "save_and_stop"
    return ok(svc.stop_run(run_id, mode=mode), request)


@router.post("/runs/{run_id}/resume")
def resume_train_run(
    run_id: str,
    body: TrainRunResumeBody | None = Body(default=None),
    request: Request = None,  # type: ignore[assignment]
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    payload = body.model_dump(exclude_none=True) if body is not None else {}
    return ok(svc.resume_run(run_id, payload, idempotency_key=str(idempotency_key or "")), request, 202)


@router.get("/runs/{run_id}/samples/{ckpt_id}/{prompt_idx}/thumb")
def get_train_sample_thumb(
    run_id: str,
    ckpt_id: str,
    prompt_idx: int,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    thumb = svc.read_sample_thumb(run_id, ckpt_id, prompt_idx)
    return Response(content=thumb, media_type="image/webp", headers={"Cache-Control": "private, no-store"})


@router.post("/runs/{run_id}/checkpoints/{ckpt_id}/promote")
def promote_train_checkpoint(
    run_id: str,
    ckpt_id: str,
    body: PromoteCheckpointBody | None = Body(default=None),
    request: Request = None,  # type: ignore[assignment]
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    payload = body.model_dump(exclude_none=True) if body is not None else {}
    return ok(svc.promote_checkpoint(run_id, ckpt_id, payload, idempotency_key=str(idempotency_key or "")), request)


@router.post("/runs/{run_id}/cleanup-artifacts")
def cleanup_train_run_artifacts(
    run_id: str,
    body: CleanupArtifactsBody | None = Body(default=None),
    request: Request = None,  # type: ignore[assignment]
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = TrainRunService(st, user["id"])
    del_ckpts = body.delete_unpromoted_checkpoints if body is not None else True
    del_state = body.delete_state if body is not None else True
    return ok(
        svc.cleanup_artifacts(run_id, delete_unpromoted_checkpoints=del_ckpts, delete_state=del_state),
        request,
    )


def _fizgig_listener_status(app) -> dict:
    mgr = getattr(app.state, "port_listeners", None)
    return mgr.status("fizgig") if mgr else {"active": False, "host": None, "port": None, "error": None}


@router.get("/fizgig/setup")
def get_fizgig_setup(request: Request, user=Depends(current_user), st=Depends(get_store)):
    _require_lora_training_enabled()
    admin(user)
    repo = Repository(st)
    response = ok(
        fizgig_config.public_setup(repo, user["id"], listener_status=_fizgig_listener_status(request.app)),
        request,
    )
    response.headers["Cache-Control"] = "no-store"
    return response


@router.put("/fizgig/setup")
async def save_fizgig_setup(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    _require_lora_training_enabled()
    admin(user)
    owner = user["id"]
    repo = Repository(st)
    await asyncio.to_thread(fizgig_config.ensure_no_active_session, repo, owner)
    prev_cfg = await asyncio.to_thread(fizgig_config.resolve, repo, owner, use_cache=False)
    validated = await asyncio.to_thread(fizgig_config.validate_setup_input, repo, owner, body)
    mgr = getattr(request.app.state, "port_listeners", None)
    if mgr is not None:
        await mgr.apply(
            "fizgig",
            validated["listen_port"],
            allow_lan=bool(validated["allow_lan"]),
            strict=True,
        )
    elif validated["listen_port"] is not None:
        probe_port_available(validated["listen_port"], allow_lan=bool(validated["allow_lan"]))
    try:
        await asyncio.to_thread(fizgig_config.persist_setup, repo, owner, validated)
    except Exception:
        if mgr is not None:
            await mgr.apply(
                "fizgig",
                prev_cfg.listen_port if prev_cfg.entry_mode == "port" else None,
                allow_lan=bool(prev_cfg.allow_lan),
                strict=False,
            )
        raise
    payload = await asyncio.to_thread(
        fizgig_config.public_setup,
        repo,
        owner,
        listener_status=_fizgig_listener_status(request.app),
    )
    response = ok(payload, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.delete("/fizgig/setup")
async def clear_fizgig_setup(request: Request, user=Depends(current_user), st=Depends(get_store)):
    _require_lora_training_enabled()
    admin(user)
    owner = user["id"]
    repo = Repository(st)
    await asyncio.to_thread(fizgig_config.ensure_no_active_session, repo, owner)
    fallback_cfg = await asyncio.to_thread(fizgig_config.clear_setup, repo, owner)
    mgr = getattr(request.app.state, "port_listeners", None)
    if mgr is not None:
        target_port = (
            int(fallback_cfg.listen_port)
            if fallback_cfg.entry_mode == "port" and fallback_cfg.listen_port and int(fallback_cfg.listen_port) > 0
            else None
        )
        await mgr.apply("fizgig", target_port, allow_lan=bool(fallback_cfg.allow_lan), strict=False)
    payload = await asyncio.to_thread(
        fizgig_config.public_setup,
        repo,
        owner,
        listener_status=_fizgig_listener_status(request.app),
    )
    response = ok(payload, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/fizgig/setup/diagnose")
async def diagnose_fizgig_setup(request: Request, user=Depends(current_user), st=Depends(get_store)):
    _require_lora_training_enabled()
    admin(user)
    repo = Repository(st)
    result = await asyncio.to_thread(
        fizgig_config.diagnose_setup,
        repo,
        user["id"],
        relay_listening=getattr(request.app.state, "native_ssh_relay_listening", None),
        listener_status=_fizgig_listener_status(request.app),
    )
    response = ok(result, request)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/fizgig/sessions/preview")
def preview_fizgig_session(
    body: FizgigSessionPreviewBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = FizgigSessionService(st, user["id"])
    return ok(svc.preview(body.model_dump(exclude_none=True)), request)


@router.post("/fizgig/sessions")
def start_fizgig_session(
    body: FizgigSessionStartBody,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = FizgigSessionService(st, user["id"])
    return ok(svc.start_session(body.model_dump(exclude_none=True), idempotency_key=str(idempotency_key or "")), request, 202)


@router.get("/fizgig/sessions/active")
def get_active_fizgig_session(
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = FizgigSessionService(st, user["id"])
    return ok({"session": svc.get_active_session()}, request)


@router.get("/fizgig/sessions/{session_id}")
def get_fizgig_session_detail(
    session_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = FizgigSessionService(st, user["id"])
    return ok(svc.get_session(session_id), request)


@router.post("/fizgig/sessions/{session_id}/handoff")
def issue_fizgig_handoff(
    session_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    studio_claims = read_studio_session(st, request.cookies.get("studio_session", ""))
    svc = FizgigSessionService(st, user["id"])
    return ok(svc.issue_handoff(session_id, studio_session_claims=studio_claims), request)


@router.post("/fizgig/sessions/{session_id}/close")
def close_fizgig_session(
    session_id: str,
    body: FizgigSessionCloseBody | None = Body(default=None),
    request: Request = None,  # type: ignore[assignment]
    user=Depends(current_user),
    st=Depends(get_store),
):
    _require_lora_training_enabled()
    svc = FizgigSessionService(st, user["id"])
    force = bool(body.force) if body is not None else False
    return ok(svc.close_session(session_id, force=force), request)
