"""FastAPI routes for LoRA Training Studio (Stage 1: datasets, chunked ZIP import & standard ZIP export)."""

from __future__ import annotations

import hashlib
import uuid
from typing import Annotated

from fastapi import APIRouter, Body, Depends, File, Form, Header, Query, Request, Response, UploadFile
from pydantic import BaseModel, Field

from .common import APIError, current_user, get_store, ok
from .config import settings
from .gpu.dataset_service import DatasetService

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
