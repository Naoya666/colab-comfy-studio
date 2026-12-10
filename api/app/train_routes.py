"""FastAPI routes for LoRA Training Studio (Stage 1: dataset management & gallery import)."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, Request, Response, UploadFile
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
