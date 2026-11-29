"""Settings and asset management endpoints for CloudFlare-ImgBed integration."""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any

from fastapi import APIRouter, Body, Depends, Query, Request

from .common import APIError, admin, current_user, get_store, ok, own
from .config import settings
from .db import utc_isoformat, utcnow
from .image_metadata import (
    ImageMetadataStripError,
    clean_download_filename,
    is_strippable_image_mime,
    strip_image_metadata,
)
from .integrations.imgbed import (
    CloudFlareImgBedClient,
    ImgBedError,
    build_remote_url,
    compose_upload_folder,
    mask_api_token,
    normalize_base_url,
    normalize_upload_channel,
    sanitize_folder_path,
    sanitize_project_segment,
    verify_public_image_url,
)
from .presenters import public_asset
from .security import decrypt_secret, encrypt_secret
from .storage import asset_mutation_lock, asset_path, delete_pinned_thumb, restore_asset_image_bytes

router = APIRouter(tags=["imgbed"])

_MAX_BATCH_IMGBED_ITEMS = 100
_BATCH_MAX_WORKERS = 3


def _config_id(owner_id: str) -> str:
    return "imgbed:" + hashlib.sha256(owner_id.encode("utf-8")).hexdigest()[:48]


def _load_raw_config(st, owner_id: str) -> dict[str, Any] | None:
    return st.get("provider_credentials", _config_id(owner_id), owner_id)


def _extract_secret(row: dict[str, Any] | None) -> dict[str, Any]:
    if not row or not row.get("encrypted_secret"):
        return {}
    try:
        parsed = json.loads(decrypt_secret(row["encrypted_secret"]))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def get_public_imgbed_config(st, owner_id: str) -> dict[str, Any]:
    row = _load_raw_config(st, owner_id)
    secret = _extract_secret(row)
    token = str(secret.get("api_token") or "").strip()
    base_url = str(row.get("base_url") or "") if row else ""
    root_folder = str(row.get("default_root_folder") or "") if row else "colab-studio"
    return {
        "configured": bool(row and base_url and token),
        "base_url": base_url,
        "api_token_configured": bool(token),
        "api_token_hint": mask_api_token(token),
        "default_root_folder": root_folder,
        "upload_channel": str(row.get("upload_channel") or "") if row else "",
        "channel_name": str(row.get("channel_name") or "") if row else "",
        "server_compress": bool(row.get("server_compress", False)) if row else False,
        "last_checked": row.get("last_checked") if row else None,
    }


def _client_factory(base_url: str, api_token: str) -> CloudFlareImgBedClient:
    return CloudFlareImgBedClient(base_url, api_token)


@contextmanager
def _open_client(st, owner_id: str):
    row = _load_raw_config(st, owner_id)
    secret = _extract_secret(row)
    token = str(secret.get("api_token") or "").strip()
    base_url = str(row.get("base_url") or "").strip() if row else ""
    if not row or not base_url or not token:
        raise APIError("IMGBED_NOT_CONFIGURED", "请先在「设置 → CloudFlare-ImgBed 图床」中完成配置", 422)
    with _client_factory(base_url, token) as client:
        yield client, row


@contextmanager
def open_optional_client(st, owner_id: str):
    """Yield ``(client, cfg)`` when ImgBed is configured, or ``None`` otherwise."""
    row = _load_raw_config(st, owner_id)
    secret = _extract_secret(row)
    token = str(secret.get("api_token") or "").strip()
    base_url = str(row.get("base_url") or "").strip() if row else ""
    if not row or not base_url or not token:
        yield None
        return
    with _client_factory(base_url, token) as client:
        yield client, row


def _normalize_site_key(raw_url: Any) -> str:
    text = str(raw_url or "").strip()
    if not text:
        return ""
    try:
        return normalize_base_url(text).lower()
    except ValueError:
        return text.rstrip("/").lower()


def _sites_match(asset_base_url: Any, current_base_url: Any) -> bool:
    asset_key = _normalize_site_key(asset_base_url)
    if not asset_key:
        return True
    current_key = _normalize_site_key(current_base_url)
    return bool(current_key) and asset_key == current_key


def _assert_matching_site(
    imgbed: dict[str, Any],
    cfg: dict[str, Any],
    *,
    action_label: str,
    allow_force_unlink_hint: bool = False,
) -> None:
    if _sites_match(imgbed.get("base_url"), cfg.get("base_url")):
        return
    asset_base = str(imgbed.get("base_url") or "").strip()
    current_base = str(cfg.get("base_url") or "").strip()
    hint = "如需仅清理本地关联记录，请勾选「仅解除本地关联（不请求远端）」。" if allow_force_unlink_hint else ""
    raise APIError(
        "IMGBED_SITE_MISMATCH",
        f"该图片上传于图床站点 {asset_base}，与当前配置的图床站点 {current_base} 不一致，已阻止{action_label}以防误操作新站文件。{hint}",
        409,
    )


def verify_asset_remote_copy(
    st,
    owner_id: str,
    asset: dict[str, Any],
    *,
    client_bundle: tuple[CloudFlareImgBedClient, dict[str, Any]] | None = None,
) -> bool:
    """Confirm the remote ImgBed copy is still reachable before deleting a local original."""
    imgbed = asset.get("imgbed")
    if not isinstance(imgbed, dict):
        return False
    url = str(imgbed.get("url") or "").strip()
    if not url:
        return False
    if client_bundle is not None:
        client, cfg = client_bundle
        allow_auth = _sites_match(imgbed.get("base_url"), cfg.get("base_url"))
        return client.verify_file_exists(url, allow_auth=allow_auth)
    return verify_public_image_url(url)


def _raise_imgbed_error(exc: ImgBedError) -> None:
    raise APIError(exc.code, exc.message, exc.status_code) from exc


def _validate_upload_mode(raw: Any) -> str:
    mode = str(raw or "original").strip().lower()
    if mode not in {"original", "stripped"}:
        raise APIError("VALIDATION_ERROR", "上传模式必须为 original（原图）或 stripped（去元数据）", 422)
    return mode


def _prepare_upload_payload(asset: dict, mode: str) -> tuple[bytes, str, str]:
    mime = str(asset.get("mime") or "")
    if not mime.startswith("image/"):
        raise APIError("IMGBED_IMAGE_ONLY", "仅支持上传图片作品到图床", 422)
    if asset.get("local_offloaded") is True:
        raise APIError("ASSET_LOCAL_OFFLOADED", "本地原图已清理，无法重新上传", 409)
    path = asset_path(asset)
    if not path.is_file():
        raise APIError("NOT_FOUND", "本地图片文件不存在", 404)
    file_size = path.stat().st_size
    if file_size > settings.max_upload_bytes:
        raise APIError("PAYLOAD_TOO_LARGE", "图片大小超过上传限制", 413)
    raw_bytes = path.read_bytes()
    filename = str(asset.get("filename") or f"{asset['id']}.png")
    if mode == "stripped":
        if not is_strippable_image_mime(mime):
            raise APIError("STRIP_METADATA_UNSUPPORTED", f"当前图片格式（{mime}）不支持去除元数据上传，请改用原图上传", 422)
        try:
            cleaned = strip_image_metadata(raw_bytes, mime)
        except ImageMetadataStripError as exc:
            raise APIError("IMAGE_METADATA_STRIP_FAILED", f"去除图片元数据失败：{exc}", 422) from exc
        return cleaned, clean_download_filename(filename), mime
    return raw_bytes, filename, mime


def _upload_single_asset_sync(
    st,
    owner_id: str,
    asset: dict,
    cfg: dict[str, Any],
    client: CloudFlareImgBedClient,
    *,
    mode: str,
    sub_folder: str,
) -> dict[str, Any]:
    with asset_mutation_lock(owner_id, str(asset["id"])):
        fresh_asset = st.get("assets", asset["id"], owner_id)
        if fresh_asset is None:
            raise APIError("NOT_FOUND", "素材不存在", 404)
        if fresh_asset.get("imgbed"):
            raise APIError("IMGBED_ALREADY_UPLOADED", "该图片已上传到图床", 409)
        try:
            full_folder, root_folder, norm_sub = compose_upload_folder(cfg.get("default_root_folder"), sub_folder)
        except ValueError as exc:
            raise APIError("VALIDATION_ERROR", str(exc), 422) from exc

        content, upload_name, mime = _prepare_upload_payload(fresh_asset, mode)
        try:
            uploaded = client.upload_file(
                content,
                upload_name,
                mime,
                upload_folder=full_folder,
                upload_channel=str(cfg.get("upload_channel") or ""),
                channel_name=str(cfg.get("channel_name") or ""),
                server_compress=bool(cfg.get("server_compress", False)),
            )
        except ImgBedError as exc:
            _raise_imgbed_error(exc)

        imgbed_record = {
            "remote_id": uploaded["remote_id"],
            "url": uploaded["url"],
            "url_prefix": uploaded["url_prefix"],
            "folder": uploaded["folder"] or full_folder,
            "root_folder": root_folder,
            "sub_folder": norm_sub,
            "upload_mode": mode,
            "uploaded_at": utc_isoformat(utcnow()),
            "base_url": str(cfg.get("base_url") or ""),
        }
        return st.update("assets", fresh_asset["id"], {"imgbed": imgbed_record}, owner_id)


# ---------------------------------------------------------------------------
# Settings routes
# ---------------------------------------------------------------------------


@router.get("/api/settings/imgbed")
def get_imgbed_settings(request: Request, user=Depends(current_user), st=Depends(get_store)):
    return ok(get_public_imgbed_config(st, user["id"]), request)


@router.put("/api/settings/imgbed")
def put_imgbed_settings(body: dict, request: Request, user=Depends(current_user), st=Depends(get_store)):
    admin(user)
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    previous = _load_raw_config(st, user["id"])
    if body.get("disconnect") is True:
        if previous:
            st.delete("provider_credentials", previous["id"], user["id"])
        return ok(get_public_imgbed_config(st, user["id"]), request)

    old_secret = _extract_secret(previous)
    try:
        base_url = normalize_base_url(body.get("base_url"))
        default_root_folder = sanitize_folder_path(
            body.get("default_root_folder", ""),
            allow_empty=True,
            field_label="默认上传根目录",
        )
        upload_channel = normalize_upload_channel(body.get("upload_channel", ""))
    except ValueError as exc:
        raise APIError("INVALID_IMGBED_SETTINGS", str(exc), 422) from exc

    channel_name = str(body.get("channel_name") or "").strip()[:80]
    server_compress = body.get("server_compress", False) is True

    raw_token = body.get("api_token")
    clear_token = body.get("clear_api_token") is True
    if isinstance(raw_token, str) and raw_token.strip():
        api_token = raw_token.strip()
    elif clear_token:
        api_token = ""
    else:
        api_token = str(old_secret.get("api_token") or "").strip()

    if not api_token:
        raise APIError("INVALID_IMGBED_SETTINGS", "请填写 CloudFlare-ImgBed API Token", 422)

    row = {
        "base_url": base_url,
        "default_root_folder": default_root_folder,
        "upload_channel": upload_channel,
        "channel_name": channel_name,
        "server_compress": server_compress,
        "encrypted_secret": encrypt_secret(json.dumps({"api_token": api_token})),
        "last_checked": previous.get("last_checked") if previous and previous.get("base_url") == base_url else None,
    }
    if previous:
        st.update("provider_credentials", previous["id"], row, user["id"])
    else:
        st.create("provider_credentials", user["id"], row, record_id=_config_id(user["id"]))
    return ok(get_public_imgbed_config(st, user["id"]), request)


@router.post("/api/settings/imgbed/test")
async def test_imgbed_settings(
    request: Request,
    body: dict | None = Body(default=None),
    user=Depends(current_user),
    st=Depends(get_store),
):
    admin(user)
    payload = body if isinstance(body, dict) else {}
    previous = _load_raw_config(st, user["id"])
    old_secret = _extract_secret(previous)

    raw_url = payload.get("base_url") if payload.get("base_url") is not None else (previous.get("base_url") if previous else "")
    raw_token = payload.get("api_token")
    api_token = (
        raw_token.strip()
        if isinstance(raw_token, str) and raw_token.strip()
        else str(old_secret.get("api_token") or "").strip()
    )
    try:
        base_url = normalize_base_url(raw_url)
    except ValueError as exc:
        raise APIError("INVALID_IMGBED_SETTINGS", str(exc), 422) from exc
    if not api_token:
        raise APIError("INVALID_IMGBED_SETTINGS", "请填写 CloudFlare-ImgBed API Token 后再测试连接", 422)

    def _run_test():
        with _client_factory(base_url, api_token) as client:
            return client.test_connection()

    try:
        result = await asyncio.to_thread(_run_test)
    except ImgBedError as exc:
        _raise_imgbed_error(exc)

    checked_at = time.time()
    if previous and previous.get("base_url") == base_url:
        st.update("provider_credentials", previous["id"], {"last_checked": checked_at}, user["id"])
    result["checked_at"] = checked_at
    return ok(result, request)


# ---------------------------------------------------------------------------
# Single-asset ImgBed routes
# ---------------------------------------------------------------------------


@router.post("/api/assets/{asset_id}/imgbed/upload")
async def upload_asset_to_imgbed(
    asset_id: str,
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    mode = _validate_upload_mode(body.get("mode", "original"))
    sub_folder = str(body.get("sub_folder") or "")
    asset = own(st, "assets", asset_id, user)

    def _run():
        with _open_client(st, user["id"]) as (client, cfg):
            return _upload_single_asset_sync(
                st,
                user["id"],
                asset,
                cfg,
                client,
                mode=mode,
                sub_folder=sub_folder,
            )

    updated = await asyncio.to_thread(_run)
    return ok({"asset": public_asset(updated)}, request)


@router.post("/api/assets/{asset_id}/imgbed/move")
async def move_asset_in_imgbed(
    asset_id: str,
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    sub_folder = str(body.get("sub_folder") or "")
    asset = own(st, "assets", asset_id, user)
    imgbed = asset.get("imgbed")
    if not isinstance(imgbed, dict) or not imgbed.get("remote_id"):
        raise APIError("IMGBED_NOT_UPLOADED", "该图片尚未上传到图床", 409)

    def _run():
        with asset_mutation_lock(user["id"], str(asset["id"])):
            fresh_asset = st.get("assets", asset["id"], user["id"])
            if fresh_asset is None:
                raise APIError("NOT_FOUND", "素材不存在", 404)
            fresh_imgbed = fresh_asset.get("imgbed")
            if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("remote_id"):
                raise APIError("IMGBED_NOT_UPLOADED", "该图片尚未上传到图床", 409)
            with _open_client(st, user["id"]) as (client, cfg):
                _assert_matching_site(fresh_imgbed, cfg, action_label="移动目录")
                locked_root = str(cfg.get("default_root_folder") or "")
                try:
                    target_folder, root_folder, norm_sub = compose_upload_folder(locked_root, sub_folder)
                except ValueError as exc:
                    raise APIError("VALIDATION_ERROR", str(exc), 422) from exc

                current_remote_id = str(fresh_imgbed["remote_id"]).strip("/")
                current_folder = current_remote_id.rsplit("/", 1)[0] if "/" in current_remote_id else ""
                old_url = str(fresh_imgbed.get("url") or "")
                if target_folder == current_folder:
                    return fresh_asset, False, old_url, old_url

                try:
                    moved = client.move_file(current_remote_id, target_folder)
                except ImgBedError as exc:
                    _raise_imgbed_error(exc)

                new_remote_id = moved["new_remote_id"]
                url_prefix = str(fresh_imgbed.get("url_prefix") or f"{str(cfg.get('base_url') or '').rstrip('/')}/file")
                new_url = build_remote_url(url_prefix, new_remote_id)
                next_imgbed = {
                    **fresh_imgbed,
                    "remote_id": new_remote_id,
                    "url": new_url,
                    "url_prefix": url_prefix,
                    "folder": moved["folder"],
                    "root_folder": root_folder,
                    "sub_folder": norm_sub,
                }
                updated = st.update("assets", fresh_asset["id"], {"imgbed": next_imgbed}, user["id"])
                return updated, True, old_url, new_url

    updated, did_move, old_url, new_url = await asyncio.to_thread(_run)
    return ok(
        {
            "asset": public_asset(updated),
            "moved": did_move,
            "old_url": old_url,
            "new_url": new_url,
        },
        request,
    )


@router.delete("/api/assets/{asset_id}/imgbed")
async def delete_asset_from_imgbed(
    asset_id: str,
    request: Request,
    confirm_data_loss: bool = Query(default=False),
    force_unlink: bool = Query(default=False),
    user=Depends(current_user),
    st=Depends(get_store),
):
    asset = own(st, "assets", asset_id, user)
    imgbed = asset.get("imgbed")
    if not isinstance(imgbed, dict) or not imgbed.get("remote_id"):
        raise APIError("IMGBED_NOT_UPLOADED", "该图片尚未上传到图床", 409)
    if asset.get("local_offloaded") is True and not confirm_data_loss:
        raise APIError(
            "IMGBED_DATA_LOSS_CONFIRM_REQUIRED",
            "本地原图已清理，从图床删除后原图将永久丢失（仅保留本地缩略图），请确认后重试。",
            409,
        )

    def _run():
        with asset_mutation_lock(user["id"], str(asset["id"])):
            fresh_asset = st.get("assets", asset["id"], user["id"])
            if fresh_asset is None:
                raise APIError("NOT_FOUND", "素材不存在", 404)
            fresh_imgbed = fresh_asset.get("imgbed")
            if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("remote_id"):
                raise APIError("IMGBED_NOT_UPLOADED", "该图片尚未上传到图床", 409)
            if fresh_asset.get("local_offloaded") is True and not confirm_data_loss:
                raise APIError(
                    "IMGBED_DATA_LOSS_CONFIRM_REQUIRED",
                    "本地原图已清理，从图床删除后原图将永久丢失（仅保留本地缩略图），请确认后重试。",
                    409,
                )
            existed = True
            if not force_unlink:
                with _open_client(st, user["id"]) as (client, cfg):
                    _assert_matching_site(
                        fresh_imgbed,
                        cfg,
                        action_label="远端删除",
                        allow_force_unlink_hint=True,
                    )
                    try:
                        res = client.delete_file(str(fresh_imgbed["remote_id"]))
                        existed = bool(res.get("existed", True))
                    except ImgBedError as exc:
                        _raise_imgbed_error(exc)
            updated = st.update("assets", fresh_asset["id"], {"imgbed": None}, user["id"])
            return updated, existed

    updated, existed = await asyncio.to_thread(_run)
    return ok({"asset": public_asset(updated), "deleted": True, "existed": existed}, request)


@router.post("/api/assets/{asset_id}/imgbed/pull-local")
async def pull_asset_from_imgbed_to_local(
    asset_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    asset = own(st, "assets", asset_id, user)
    imgbed = asset.get("imgbed")
    if not isinstance(imgbed, dict) or not imgbed.get("url"):
        raise APIError("IMGBED_NOT_UPLOADED", "该图片没有关联的图床外链，无法拉回本地", 409)

    local_path = asset_path(asset)
    if asset.get("local_offloaded") is not True and local_path.is_file():
        return ok({"asset": public_asset(asset), "pulled": False, "already_local": True}, request)

    def _run():
        with asset_mutation_lock(user["id"], str(asset["id"])):
            fresh_asset = st.get("assets", asset["id"], user["id"])
            if fresh_asset is None:
                raise APIError("NOT_FOUND", "素材不存在", 404)
            fresh_imgbed = fresh_asset.get("imgbed")
            if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("url"):
                raise APIError("IMGBED_NOT_UPLOADED", "该图片没有关联的图床外链，无法拉回本地", 409)
            fresh_local_path = asset_path(fresh_asset)
            if fresh_asset.get("local_offloaded") is not True and fresh_local_path.is_file():
                return fresh_asset, False, 0
            with _open_client(st, user["id"]) as (client, cfg):
                allow_auth = _sites_match(fresh_imgbed.get("base_url"), cfg.get("base_url"))
                try:
                    content, _ctype = client.download_file(
                        str(fresh_imgbed["url"]),
                        max_bytes=settings.max_upload_bytes,
                        allow_auth=allow_auth,
                    )
                except ImgBedError as exc:
                    _raise_imgbed_error(exc)
            try:
                restored_fields = restore_asset_image_bytes(fresh_asset, content)
            except ValueError as exc:
                raise APIError("IMGBED_INVALID_IMAGE", str(exc), 422) from exc
            except OSError as exc:
                raise APIError("LOCAL_STORAGE_WRITE_FAILED", f"写入本地文件失败：{exc}", 500) from exc
            updated = st.update("assets", fresh_asset["id"], restored_fields, user["id"])
            delete_pinned_thumb(fresh_asset)
            return updated, True, len(content)

    updated, did_pull, restored_bytes = await asyncio.to_thread(_run)
    if not did_pull:
        return ok({"asset": public_asset(updated), "pulled": False, "already_local": True}, request)
    return ok(
        {
            "asset": public_asset(updated),
            "pulled": True,
            "already_local": False,
            "restored_bytes": restored_bytes,
        },
        request,
    )


# ---------------------------------------------------------------------------
# Batch ImgBed routes
# ---------------------------------------------------------------------------


def _resolve_batch_assets(st, user: dict, raw_ids: Any) -> list[dict]:
    if (
        not isinstance(raw_ids, list)
        or not raw_ids
        or len(raw_ids) > _MAX_BATCH_IMGBED_ITEMS
        or any(not isinstance(item, str) or not item.strip() for item in raw_ids)
    ):
        raise APIError("VALIDATION_ERROR", f"请提供 1~{_MAX_BATCH_IMGBED_ITEMS} 个素材编号", 422)
    unique_ids = list(dict.fromkeys(item.strip() for item in raw_ids))
    asset_map = st.get_many("assets", unique_ids, user["id"]) if hasattr(st, "get_many") else {}
    return [asset_map[aid] if aid in asset_map else own(st, "assets", aid, user) for aid in unique_ids]


@router.post("/api/assets/batch-imgbed-upload")
async def batch_upload_assets_to_imgbed(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    mode = _validate_upload_mode(body.get("mode", "original"))
    folder_mode = str(body.get("folder_mode") or "custom").strip().lower()
    if folder_mode not in {"custom", "by_project"}:
        raise APIError("VALIDATION_ERROR", "folder_mode 必须为 custom 或 by_project", 422)
    custom_sub = str(body.get("sub_folder") or "")
    assets = _resolve_batch_assets(st, user, body.get("asset_ids"))

    def _run():
        with _open_client(st, user["id"]) as (client, cfg):
            root_folder = str(cfg.get("default_root_folder") or "")
            if folder_mode == "custom":
                try:
                    compose_upload_folder(root_folder, custom_sub)
                except ValueError as exc:
                    raise APIError("VALIDATION_ERROR", str(exc), 422) from exc

            project_titles: dict[str, str] = {}
            if folder_mode == "by_project":
                for proj in st.list("projects", user["id"]):
                    project_titles[str(proj["id"])] = sanitize_project_segment(str(proj.get("title") or ""))

            # Partition into pre-skipped vs actionable
            results: list[dict[str, Any] | None] = [None] * len(assets)
            actionable: list[tuple[int, dict, str]] = []
            for idx, asset in enumerate(assets):
                fname = str(asset.get("filename") or asset["id"])
                if asset.get("imgbed"):
                    results[idx] = {
                        "asset_id": asset["id"],
                        "filename": fname,
                        "status": "skipped",
                        "reason": "已在图床",
                        "url": asset["imgbed"].get("url"),
                        "folder": asset["imgbed"].get("folder"),
                    }
                    continue
                mime = str(asset.get("mime") or "")
                if not mime.startswith("image/"):
                    results[idx] = {
                        "asset_id": asset["id"],
                        "filename": fname,
                        "status": "skipped",
                        "reason": "非图片文件",
                    }
                    continue
                if asset.get("local_offloaded") is True:
                    results[idx] = {
                        "asset_id": asset["id"],
                        "filename": fname,
                        "status": "skipped",
                        "reason": "本地原图已清理",
                    }
                    continue
                sub = project_titles.get(str(asset.get("project_id") or ""), "") if folder_mode == "by_project" else custom_sub
                actionable.append((idx, asset, sub))

            updated_assets: list[dict[str, Any]] = []

            def _do_one(item: tuple[int, dict, str]):
                idx, asset, sub = item
                fname = str(asset.get("filename") or asset["id"])
                try:
                    updated = _upload_single_asset_sync(
                        st,
                        user["id"],
                        asset,
                        cfg,
                        client,
                        mode=mode,
                        sub_folder=sub,
                    )
                    ib = updated.get("imgbed") or {}
                    return idx, {
                        "asset_id": asset["id"],
                        "filename": fname,
                        "status": "uploaded",
                        "url": ib.get("url"),
                        "folder": ib.get("folder"),
                    }, public_asset(updated)
                except APIError as exc:
                    return idx, {
                        "asset_id": asset["id"],
                        "filename": fname,
                        "status": "failed",
                        "reason": exc.message,
                    }, None
                except Exception as exc:
                    return idx, {
                        "asset_id": asset["id"],
                        "filename": fname,
                        "status": "failed",
                        "reason": str(exc)[:200],
                    }, None

            if actionable:
                workers = min(_BATCH_MAX_WORKERS, len(actionable))
                if workers <= 1:
                    for item in actionable:
                        idx, res, pub = _do_one(item)
                        results[idx] = res
                        if pub is not None:
                            updated_assets.append(pub)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        for idx, res, pub in pool.map(_do_one, actionable):
                            results[idx] = res
                            if pub is not None:
                                updated_assets.append(pub)

            final_results = [r for r in results if r is not None]
            return {
                "uploaded_count": sum(1 for r in final_results if r["status"] == "uploaded"),
                "skipped_count": sum(1 for r in final_results if r["status"] == "skipped"),
                "failed_count": sum(1 for r in final_results if r["status"] == "failed"),
                "results": final_results,
                "assets": updated_assets,
            }

    payload = await asyncio.to_thread(_run)
    return ok(payload, request)


@router.post("/api/assets/batch-imgbed-delete")
async def batch_delete_assets_from_imgbed(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    confirm_data_loss = body.get("confirm_data_loss") is True
    force_unlink = body.get("force_unlink") is True
    assets = _resolve_batch_assets(st, user, body.get("asset_ids"))

    offloaded_on_imgbed = [
        a for a in assets if isinstance(a.get("imgbed"), dict) and a["imgbed"].get("remote_id") and a.get("local_offloaded") is True
    ]
    if offloaded_on_imgbed and not confirm_data_loss:
        raise APIError(
            "IMGBED_DATA_LOSS_CONFIRM_REQUIRED",
            f"所选中有 {len(offloaded_on_imgbed)} 张图片已清理本地原图，从图床删除后将永久丢失原图（仅保留本地缩略图），请确认后重试。",
            409,
        )

    def _run():
        results: list[dict[str, Any]] = []
        updated_assets: list[dict[str, Any]] = []
        to_delete = [a for a in assets if isinstance(a.get("imgbed"), dict) and a["imgbed"].get("remote_id")]
        skipped = [a for a in assets if not (isinstance(a.get("imgbed"), dict) and a["imgbed"].get("remote_id"))]
        for a in skipped:
            results.append({
                "asset_id": a["id"],
                "filename": str(a.get("filename") or a["id"]),
                "status": "skipped",
                "reason": "未上传图床",
            })

        if to_delete:
            if force_unlink:
                for a in to_delete:
                    fname = str(a.get("filename") or a["id"])
                    with asset_mutation_lock(user["id"], str(a["id"])):
                        fresh = st.get("assets", a["id"], user["id"])
                        fresh_imgbed = fresh.get("imgbed") if isinstance(fresh, dict) else None
                        if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("remote_id"):
                            results.append({
                                "asset_id": a["id"],
                                "filename": fname,
                                "status": "skipped",
                                "reason": "未上传图床",
                            })
                            continue
                        if fresh.get("local_offloaded") is True and not confirm_data_loss:
                            results.append({
                                "asset_id": a["id"],
                                "filename": fname,
                                "status": "failed",
                                "reason": "本地原图已清理，从图床解除关联后原图将永久丢失，请确认后重试。",
                            })
                            continue
                        updated = st.update("assets", fresh["id"], {"imgbed": None}, user["id"])
                        updated_assets.append(public_asset(updated))
                        results.append({
                            "asset_id": fresh["id"],
                            "filename": fname,
                            "status": "deleted",
                            "existed": False,
                        })
            else:
                with _open_client(st, user["id"]) as (client, cfg):
                    for a in to_delete:
                        fname = str(a.get("filename") or a["id"])
                        try:
                            with asset_mutation_lock(user["id"], str(a["id"])):
                                fresh = st.get("assets", a["id"], user["id"])
                                fresh_imgbed = fresh.get("imgbed") if isinstance(fresh, dict) else None
                                if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("remote_id"):
                                    results.append({
                                        "asset_id": a["id"],
                                        "filename": fname,
                                        "status": "skipped",
                                        "reason": "未上传图床",
                                    })
                                    continue
                                if fresh.get("local_offloaded") is True and not confirm_data_loss:
                                    results.append({
                                        "asset_id": a["id"],
                                        "filename": fname,
                                        "status": "failed",
                                        "reason": "本地原图已清理，从图床删除后原图将永久丢失，请确认后重试。",
                                    })
                                    continue
                                _assert_matching_site(
                                    fresh_imgbed,
                                    cfg,
                                    action_label="远端删除",
                                    allow_force_unlink_hint=True,
                                )
                                res = client.delete_file(str(fresh_imgbed["remote_id"]))
                                updated = st.update("assets", fresh["id"], {"imgbed": None}, user["id"])
                                updated_assets.append(public_asset(updated))
                                results.append({
                                    "asset_id": fresh["id"],
                                    "filename": fname,
                                    "status": "deleted",
                                    "existed": bool(res.get("existed", True)),
                                })
                        except APIError as exc:
                            results.append({
                                "asset_id": a["id"],
                                "filename": fname,
                                "status": "failed",
                                "reason": exc.message,
                            })
                        except ImgBedError as exc:
                            results.append({
                                "asset_id": a["id"],
                                "filename": fname,
                                "status": "failed",
                                "reason": exc.message,
                            })
                        except Exception as exc:
                            results.append({
                                "asset_id": a["id"],
                                "filename": fname,
                                "status": "failed",
                                "reason": str(exc)[:200],
                            })

        return {
            "deleted_count": sum(1 for r in results if r["status"] == "deleted"),
            "skipped_count": sum(1 for r in results if r["status"] == "skipped"),
            "failed_count": sum(1 for r in results if r["status"] == "failed"),
            "results": results,
            "assets": updated_assets,
        }

    payload = await asyncio.to_thread(_run)
    return ok(payload, request)
