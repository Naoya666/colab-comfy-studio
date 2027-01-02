"""Authenticated routes for browsing and acting on Native ComfyUI Drive outputs."""

from __future__ import annotations

import asyncio
import hashlib
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import date as LocalDate
from typing import Any
from urllib.parse import quote

import httpx
from fastapi import APIRouter, Depends, Header, Query, Request
from fastapi.responses import Response, StreamingResponse
from starlette.background import BackgroundTask

from . import imgbed_routes
from .batch_zip import (
    NATIVE_BATCH_ZIP_MAX_BYTES,
    NATIVE_BATCH_ZIP_MAX_ITEMS,
    STREAM_CHUNK_BYTES,
    ZIP_STRIP_MAX_PIXELS,
    build_zip_archive_filename,
    create_download_ticket,
    effective_zip_strip_max_bytes,
    load_download_ticket,
    open_zip_spool,
    spooled_file_streaming_response,
    strip_image_metadata_bounded,
    unique_zip_entry_name,
    write_zip_bytes_entry,
)
from .common import APIError, admin, current_user, get_store, ok
from .config import settings
from .db import utc_isoformat, utcnow
from .gpu import native_outputs
from .gpu.drive_encrypted_reader import (
    RangeNotSatisfiableError,
    detect_actual_media_mime,
    is_inline_preview_mime,
)
from .image_metadata import (
    ImageMetadataStripError,
    clean_download_filename,
    content_disposition_header,
    is_strippable_image_mime,
    strip_image_metadata,
)
from .integrations.imgbed import (
    ImgBedError,
    build_remote_url,
    compose_upload_folder,
    sanitize_project_segment,
)
from .storage import asset_mutation_lock

router = APIRouter(prefix="/api/gpu/native/outputs")
_ORIGINAL_ASYNC_CLIENT = httpx.AsyncClient


def _get_stream_client(app) -> tuple[httpx.AsyncClient, bool]:
    """Reuse a persistent Drive streaming client in production; honor monkeypatches in tests."""
    from .net_proxy import httpx_proxy_kwargs, proxy_cache_key

    key = proxy_cache_key("google")
    if app is not None and httpx.AsyncClient is _ORIGINAL_ASYNC_CLIENT:
        client = getattr(app.state, "_native_outputs_http_client", None)
        cached_key = getattr(app.state, "_native_outputs_http_client_proxy_key", None)
        if client is None or client.is_closed or cached_key != key:
            limits = httpx.Limits(max_connections=40, max_keepalive_connections=20)
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0),
                limits=limits,
                follow_redirects=False,
                **httpx_proxy_kwargs("google", trust_env=False, limits=limits, is_async=True),
            )
            app.state._native_outputs_http_client = client
            app.state._native_outputs_http_client_proxy_key = key
        return client, False
    return httpx.AsyncClient(
        timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0),
        follow_redirects=False,
        **httpx_proxy_kwargs("google", trust_env=False, is_async=True),
    ), True


def _drive_stream_error_status(status: int) -> int:
    # Never forward raw Google Drive 401/403 directly (browser treats 401 as Studio session expiry).
    if status >= 500 or status in {401, 403}:
        return 502
    return status


def _refresh_drive_token(storage, failed_token: str) -> str | None:
    try:
        refreshed = storage.google.access_token("drive", failed_token=failed_token)
        if isinstance(refreshed, str) and refreshed and refreshed != failed_token:
            return refreshed
    except TypeError:
        try:
            refreshed = storage.google.access_token("drive")
            if isinstance(refreshed, str) and refreshed and refreshed != failed_token:
                return refreshed
        except Exception:
            pass
    except Exception:
        pass
    return None


def _etag_matches(header: str | None, etag: str) -> bool:
    if not header:
        return False
    target = etag.removeprefix("W/").strip()
    for part in header.split(","):
        token = part.strip()
        if token == "*" or token == etag or token.removeprefix("W/").strip() == target:
            return True
    return False


def _content_disposition(filename: str) -> str:
    return content_disposition_header(filename, disposition="inline")


@router.get("")
async def list_outputs(
    request: Request,
    refresh: bool = False,
    limit: int = 48,
    offset: int = 0,
    media_type: str = "all",
    favorite: str = "all",
    imgbed: str = "all",
    q: str = "",
    subfolder: str = "",
    workflow_key: str = "",
    origin: str = "all",
    storage: str = "all",
    sort: str = "newest",
    start_date: LocalDate | None = None,
    end_date: LocalDate | None = None,
    user=Depends(current_user),
):
    if media_type not in {"all", "image", "video"}:
        raise APIError("VALIDATION_ERROR", "无效的媒体类型筛选", 422)
    if favorite not in {"all", "only", "unfavorited"}:
        raise APIError("VALIDATION_ERROR", "无效的收藏筛选", 422)
    if imgbed not in {"all", "only", "not_uploaded"}:
        raise APIError("VALIDATION_ERROR", "无效的图床筛选", 422)
    if storage not in {"all", "on_drive", "offloaded"}:
        raise APIError("VALIDATION_ERROR", "无效的存储状态筛选", 422)
    if sort not in {"newest", "largest"}:
        raise APIError("VALIDATION_ERROR", "无效的排序方式", 422)
    if start_date and end_date and start_date > end_date:
        raise APIError("INVALID_DATE_RANGE", "起始日期不能晚于终止日期", 422)
    try:
        native_outputs.parse_origin_filter(origin)
    except ValueError:
        raise APIError("VALIDATION_ERROR", "无效的来源筛选", 422)
    result = await asyncio.to_thread(
        native_outputs.list_native_outputs,
        request.app.state.repo,
        user["id"],
        refresh=refresh,
        limit=limit,
        offset=offset,
        media_type=media_type,
        favorite=favorite,
        imgbed=imgbed,
        query=q,
        subfolder=subfolder,
        workflow_key=workflow_key,
        origin=origin,
        storage=storage,
        sort=sort,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
    )
    return ok(result, request)


def _validate_native_batch_items(items: list[dict], *, strip_metadata: bool) -> tuple[int, int]:
    total_bytes = 0
    strippable_count = 0
    strip_limit = effective_zip_strip_max_bytes()
    for item in items:
        native_outputs.assert_readable_output_item(item)
        mime = str(item.get("mime") or "")
        size = int(item.get("size") or 0)
        strippable = is_strippable_image_mime(mime)
        if strippable:
            strippable_count += 1
            if strip_metadata:
                if size > strip_limit:
                    raise APIError("PAYLOAD_TOO_LARGE", "存在超过大小限制的图片，无法去除元数据后打包", 413)
                w = item.get("width")
                h = item.get("height")
                if isinstance(w, int) and isinstance(h, int) and w > 0 and h > 0 and (w * h) > ZIP_STRIP_MAX_PIXELS:
                    raise APIError(
                        "IMAGE_TOO_MANY_PIXELS",
                        f"存在超过像素上限（{ZIP_STRIP_MAX_PIXELS:,} 像素）的图片，无法去除元数据后打包",
                        413,
                    )
        total_bytes += max(0, size)
        if total_bytes > NATIVE_BATCH_ZIP_MAX_BYTES:
            raise APIError(
                "PAYLOAD_TOO_LARGE",
                f"所选原生作品总大小超过单次打包上限（{NATIVE_BATCH_ZIP_MAX_BYTES // (1024 * 1024)} MB），请分批下载",
                413,
            )
    return total_bytes, strippable_count


@router.post("/backfill-attribution")
async def backfill_output_attributions(
    request: Request,
    body: dict | None = None,
    user=Depends(current_user),
):
    payload = body if isinstance(body, dict) else {}
    raw_max = payload.get("max_scan", 300)
    try:
        max_scan = int(raw_max)
    except (TypeError, ValueError) as exc:
        raise APIError("VALIDATION_ERROR", "max_scan 必须为整数", 422) from exc
    if max_scan < 1 or max_scan > 1000:
        raise APIError("VALIDATION_ERROR", "max_scan 必须在 1~1000 之间", 422)
    force_rescan = bool(payload.get("force_rescan", False))
    only_missing_covers = bool(payload.get("only_missing_covers", False))
    refresh = bool(payload.get("refresh", False))
    result = await asyncio.to_thread(
        native_outputs.backfill_native_output_attributions,
        request.app.state.repo,
        user["id"],
        max_scan=max_scan,
        force_rescan=force_rescan,
        only_missing_covers=only_missing_covers,
        refresh=refresh,
    )
    return ok(result, request)


@router.post("/batch-download")
async def create_native_batch_download_ticket(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效")
    raw_ids = body.get("file_ids")
    if (
        not isinstance(raw_ids, list)
        or not raw_ids
        or len(raw_ids) > NATIVE_BATCH_ZIP_MAX_ITEMS
        or any(not isinstance(fid, str) or not fid.strip() for fid in raw_ids)
    ):
        raise APIError("VALIDATION_ERROR", f"请提供 1~{NATIVE_BATCH_ZIP_MAX_ITEMS} 个待下载的原生作品编号")
    raw_strip = body.get("strip_metadata", False)
    if not isinstance(raw_strip, bool):
        raise APIError("VALIDATION_ERROR", "strip_metadata 必须为布尔值")
    strip_metadata = raw_strip
    unique_ids = list(dict.fromkeys(fid.strip() for fid in raw_ids))

    def _resolve():
        items, storage, owns = native_outputs.resolve_output_items(request.app.state.repo, user["id"], unique_ids)
        try:
            return items
        finally:
            if owns and storage._owns_client:
                storage.client.close()

    items = await asyncio.to_thread(_resolve)
    total_bytes, strippable_count = _validate_native_batch_items(items, strip_metadata=strip_metadata)
    effective_strip = strip_metadata and strippable_count > 0
    filename = build_zip_archive_filename("native-gallery", strip_metadata=effective_strip)
    ticket = await asyncio.to_thread(
        create_download_ticket,
        st,
        user["id"],
        "native_batch_zip",
        {
            "file_ids": [item["id"] for item in items],
            "strip_metadata": strip_metadata,
            "filename": filename,
        },
    )
    ticket_id = ticket["ticket_id"]
    return ok(
        {
            "ticket_id": ticket_id,
            "download_url": f"/api/gpu/native/outputs/batch-download/{ticket_id}",
            "filename": filename,
            "item_count": len(items),
            "total_bytes": total_bytes,
            "strippable_count": strippable_count,
            "skipped_strip_count": len(items) - strippable_count if strip_metadata else 0,
            "strip_metadata": strip_metadata,
            "expires_at": ticket["expires_at"],
        },
        request,
    )


@router.get("/batch-download/{ticket_id}")
async def download_native_batch_zip(
    ticket_id: str,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    payload = await asyncio.to_thread(load_download_ticket, st, user["id"], ticket_id, "native_batch_zip")
    strip_metadata = bool(payload.get("strip_metadata", False))
    file_ids = payload.get("file_ids")
    if not isinstance(file_ids, list) or not file_ids or len(file_ids) > NATIVE_BATCH_ZIP_MAX_ITEMS:
        raise APIError("DOWNLOAD_TICKET_INVALID", "下载票据内容无效", 404)
    filename = str(payload.get("filename") or build_zip_archive_filename("native-gallery", strip_metadata=strip_metadata))

    def _resolve_and_tokens():
        items, storages_by_acct, owned_storages = native_outputs.resolve_output_items_with_storages(
            request.app.state.repo, user["id"], file_ids
        )
        try:
            tokens_by_acct: dict[str | None, tuple[str, str]] = {}
            for acct_key, st_obj in storages_by_acct.items():
                tok = st_obj.google.access_token("drive")
                tokens_by_acct[acct_key] = (tok, st_obj.base_url)
            return items, storages_by_acct, owned_storages, tokens_by_acct
        except BaseException:
            for st_obj in owned_storages:
                if getattr(st_obj, "_owns_client", False):
                    st_obj.client.close()
            raise

    items, storages_by_acct, owned_storages, tokens_by_acct = await asyncio.to_thread(_resolve_and_tokens)
    default_storage = storages_by_acct.get(None) or next(iter(storages_by_acct.values()))
    try:
        total_bytes, _strippable = _validate_native_batch_items(items, strip_metadata=strip_metadata)
    except BaseException:
        for st_obj in owned_storages:
            if getattr(st_obj, "_owns_client", False):
                st_obj.client.close()
        raise

    strip_limit = effective_zip_strip_max_bytes()
    client, owns_client = _get_stream_client(request.app)
    try:
        spool = open_zip_spool(required_disk_bytes=total_bytes)
    except BaseException:
        if owns_client:
            await client.aclose()
        for st_obj in owned_storages:
            if getattr(st_obj, "_owns_client", False):
                st_obj.client.close()
        raise
    running_bytes = 0
    used_lower: set[str] = set()
    try:
        with zipfile.ZipFile(spool, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for item in items:
                fid = item["id"]
                item_acct = item.get("account_id")
                item_storage = storages_by_acct.get(item_acct) or default_storage
                token, base_url = tokens_by_acct.get(item_acct) or tokens_by_acct.get(None) or next(iter(tokens_by_acct.values()))
                mime = str(item.get("mime") or "")
                strippable = is_strippable_image_mime(mime)
                arcname = unique_zip_entry_name(
                    item.get("filename"),
                    used_lower,
                    strip_metadata=strip_metadata,
                    strippable=strippable,
                    subfolder=str(item.get("subfolder") or ""),
                    fallback=fid,
                )
                if item.get("encrypted"):
                    native_outputs.assert_readable_output_item(item)
                    enc_scope = native_outputs.scope_for_output(
                        user["id"],
                        item_acct or getattr(item_storage, "account_id", None),
                        subdir=item.get("subdir"),
                    )
                    remote_meta = native_outputs.remote_meta_from_output_item(item)
                    try:
                        dec_stream = await native_outputs._get_encrypted_reader().open_decrypted_stream_async(
                            item_storage,
                            client,
                            enc_scope,
                            remote_meta,
                            range_header=None,
                            expected_category="output",
                            use_cache=True,
                            verify_version=True,
                        )
                    except Exception as exc:
                        raise native_outputs.translate_encrypted_read_error(exc) from exc
                    try:
                        if strip_metadata and strippable:
                            buf = bytearray()
                            async for chunk in dec_stream.aiter_bytes():
                                buf.extend(chunk)
                                running_bytes += len(chunk)
                                if len(buf) > strip_limit:
                                    raise APIError("PAYLOAD_TOO_LARGE", "图片超过大小限制，无法去除元数据", 413)
                                if running_bytes > NATIVE_BATCH_ZIP_MAX_BYTES:
                                    raise APIError("PAYLOAD_TOO_LARGE", "所选原生作品总大小超过单次打包上限，请分批下载", 413)
                            raw_img = bytes(buf)
                            buf.clear()
                            cleaned = await asyncio.to_thread(strip_image_metadata_bounded, raw_img, mime)
                            del raw_img
                            await asyncio.to_thread(write_zip_bytes_entry, zf, arcname, cleaned)
                            del cleaned
                        else:
                            info = zipfile.ZipInfo(filename=arcname)
                            info.compress_type = zipfile.ZIP_STORED
                            with zf.open(info, "w") as dst:
                                async for chunk in dec_stream.aiter_bytes():
                                    running_bytes += len(chunk)
                                    if running_bytes > NATIVE_BATCH_ZIP_MAX_BYTES:
                                        raise APIError("PAYLOAD_TOO_LARGE", "所选原生作品总大小超过单次打包上限，请分批下载", 413)
                                    await asyncio.to_thread(dst.write, chunk)
                    except APIError:
                        raise
                    except Exception as exc:
                        raise native_outputs.translate_encrypted_read_error(exc) from exc
                    finally:
                        await dec_stream.aclose()
                    continue

                url = f"{base_url}/files/{quote(fid, safe='')}?alt=media"
                req = client.build_request(
                    "GET",
                    url,
                    headers={"Authorization": "Bearer " + token, "Accept-Encoding": "identity"},
                )
                try:
                    upstream = await client.send(req, stream=True)
                except httpx.HTTPError as exc:
                    raise APIError("DRIVE_STREAM_FAILED", "连接 Google Drive 批量读取失败", 502, True) from exc
                try:
                    if upstream.status_code != 200:
                        status = upstream.status_code
                        raise APIError(
                            "DRIVE_STREAM_FAILED",
                            f"读取 Drive 原生作品失败（HTTP {status}）",
                            _drive_stream_error_status(status),
                        )
                    if strip_metadata and strippable:
                        buf = bytearray()
                        async for chunk in upstream.aiter_bytes(STREAM_CHUNK_BYTES):
                            buf.extend(chunk)
                            running_bytes += len(chunk)
                            if len(buf) > strip_limit:
                                raise APIError("PAYLOAD_TOO_LARGE", "图片超过大小限制，无法去除元数据", 413)
                            if running_bytes > NATIVE_BATCH_ZIP_MAX_BYTES:
                                raise APIError("PAYLOAD_TOO_LARGE", "所选原生作品总大小超过单次打包上限，请分批下载", 413)
                        raw_img = bytes(buf)
                        buf.clear()
                        cleaned = await asyncio.to_thread(strip_image_metadata_bounded, raw_img, mime)
                        del raw_img
                        await asyncio.to_thread(write_zip_bytes_entry, zf, arcname, cleaned)
                        del cleaned
                    else:
                        info = zipfile.ZipInfo(filename=arcname)
                        info.compress_type = zipfile.ZIP_STORED
                        with zf.open(info, "w") as dst:
                            async for chunk in upstream.aiter_bytes(STREAM_CHUNK_BYTES):
                                running_bytes += len(chunk)
                                if running_bytes > NATIVE_BATCH_ZIP_MAX_BYTES:
                                    raise APIError("PAYLOAD_TOO_LARGE", "所选原生作品总大小超过单次打包上限，请分批下载", 413)
                                await asyncio.to_thread(dst.write, chunk)
                except httpx.HTTPError as exc:
                    raise APIError("DRIVE_STREAM_FAILED", "读取 Google Drive 文件流失败", 502, True) from exc
                finally:
                    await upstream.aclose()
    except BaseException:
        spool.close()
        raise
    finally:
        if owns_client:
            await client.aclose()
        for st_obj in owned_storages:
            if getattr(st_obj, "_owns_client", False):
                st_obj.client.close()

    return spooled_file_streaming_response(spool, filename=filename, media_type="application/zip")


# ---------------------------------------------------------------------------
# Native output CloudFlare-ImgBed helpers & routes
# ---------------------------------------------------------------------------


def _sanitize_drive_subfolder_segments(subfolder: str) -> str:
    parts = [seg for seg in str(subfolder or "").replace("\\", "/").split("/") if seg.strip()]
    cleaned = [sanitize_project_segment(seg) for seg in parts]
    return "/".join(seg for seg in cleaned if seg)


def _compose_native_by_subfolder(drive_subfolder: str, base_sub_folder: str = "") -> str:
    base = str(base_sub_folder or "").strip().strip("/")
    clean_sub = _sanitize_drive_subfolder_segments(drive_subfolder)
    if base and clean_sub:
        return f"{base}/{clean_sub}"
    return base or clean_sub


def _upload_single_native_output_sync(
    st,
    owner_id: str,
    item: dict[str, Any],
    storage,
    cfg: dict[str, Any],
    client,
    *,
    mode: str,
    sub_folder: str,
    drive_token: str | None = None,
    confirm_plaintext_export: bool = False,
) -> dict[str, Any]:
    file_id = str(item["id"])
    native_outputs.assert_readable_output_item(item)
    if item.get("encrypted") and confirm_plaintext_export is not True:
        raise APIError(
            "PLAINTEXT_EXPORT_CONFIRMATION_REQUIRED",
            "该作品在 Google Drive 中为客户端加密存储；上传到外部图床将解密并以明文形式外发，请完成独立明文外发二次确认（confirm_plaintext_export=true）后重试",
            409,
        )
    with asset_mutation_lock(owner_id, f"native:{file_id}"):
        if native_outputs.get_native_output_imgbed(st, owner_id, file_id):
            raise APIError("IMGBED_ALREADY_UPLOADED", "该图片已上传到图床", 409)
        mime = str(item.get("mime") or "")
        if not mime.startswith("image/"):
            raise APIError("IMGBED_IMAGE_ONLY", "仅支持上传图片作品到图床", 422)
        try:
            full_folder, root_folder, norm_sub = compose_upload_folder(cfg.get("default_root_folder"), sub_folder)
        except ValueError as exc:
            raise APIError("VALIDATION_ERROR", str(exc), 422) from exc

        if mode == "stripped" and not is_strippable_image_mime(mime):
            raise APIError(
                "STRIP_METADATA_UNSUPPORTED",
                f"当前图片格式（{mime}）不支持去除元数据上传，请改用原图上传",
                422,
            )

        raw_bytes = native_outputs.download_native_output_item_bytes(
            item,
            storage,
            max_bytes=effective_zip_strip_max_bytes() if mode == "stripped" else settings.max_upload_bytes,
            token=drive_token,
            owner_id=owner_id,
        )
        filename = str(item.get("filename") or f"{file_id}.png")
        if mode == "stripped":
            content = strip_image_metadata_bounded(raw_bytes, mime)
            upload_name = clean_download_filename(filename)
        else:
            content = raw_bytes
            upload_name = filename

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
            imgbed_routes._raise_imgbed_error(exc)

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
        native_outputs.set_native_output_imgbed(st, owner_id, file_id, imgbed_record)
        return native_outputs.format_native_output_item(st, owner_id, item)


def _validate_native_batch_imgbed_ids(raw_ids: Any) -> list[str]:
    max_items = imgbed_routes._MAX_BATCH_IMGBED_ITEMS
    if (
        not isinstance(raw_ids, list)
        or not raw_ids
        or len(raw_ids) > max_items
        or any(not isinstance(item, str) or not item.strip() for item in raw_ids)
    ):
        raise APIError("VALIDATION_ERROR", f"请提供 1~{max_items} 个原生作品编号", 422)
    return list(dict.fromkeys(item.strip() for item in raw_ids))


@router.post("/batch-imgbed-upload")
async def batch_upload_native_outputs_to_imgbed(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    mode = imgbed_routes._validate_upload_mode(body.get("mode", "original"))
    folder_mode = str(body.get("folder_mode") or "by_subfolder").strip().lower()
    if folder_mode not in {"custom", "by_subfolder"}:
        raise APIError("VALIDATION_ERROR", "folder_mode 必须为 custom 或 by_subfolder", 422)
    custom_sub = str(body.get("sub_folder") if body.get("sub_folder") is not None else "")
    raw_confirm_export = body.get("confirm_plaintext_export", False)
    if not isinstance(raw_confirm_export, bool):
        raise APIError("VALIDATION_ERROR", "confirm_plaintext_export 必须为布尔值", 422)
    confirm_plaintext_export = raw_confirm_export
    unique_ids = _validate_native_batch_imgbed_ids(body.get("file_ids"))

    def _run():
        from .gpu.drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(st, user["id"], operation="business_write")
        items, storages_by_acct, owned_storages = native_outputs.resolve_output_items_with_storages(
            request.app.state.repo, user["id"], unique_ids
        )
        default_storage = storages_by_acct.get(None) or next(iter(storages_by_acct.values()))
        try:
            with imgbed_routes._open_client(st, user["id"]) as (client, cfg):
                root_folder = str(cfg.get("default_root_folder") or "")
                if folder_mode == "custom":
                    try:
                        compose_upload_folder(root_folder, custom_sub)
                    except ValueError as exc:
                        raise APIError("VALIDATION_ERROR", str(exc), 422) from exc

                imgbed_map = native_outputs.load_native_output_imgbed_map(st, user["id"])
                results: list[dict[str, Any] | None] = [None] * len(items)
                actionable: list[tuple[int, dict[str, Any], str]] = []
                for idx, item in enumerate(items):
                    fname = str(item.get("filename") or item["id"])
                    existing = imgbed_map.get(item["id"])
                    if existing:
                        results[idx] = {
                            "asset_id": item["id"],
                            "filename": fname,
                            "status": "skipped",
                            "reason": "已在图床",
                            "url": existing.get("url"),
                            "folder": existing.get("folder"),
                        }
                        continue
                    mime = str(item.get("mime") or "")
                    if not mime.startswith("image/"):
                        results[idx] = {
                            "asset_id": item["id"],
                            "filename": fname,
                            "status": "skipped",
                            "reason": "非图片文件",
                        }
                        continue
                    sub = (
                        _compose_native_by_subfolder(str(item.get("subfolder") or ""))
                        if folder_mode == "by_subfolder"
                        else custom_sub
                    )
                    actionable.append((idx, item, sub))

                if any(entry_item.get("encrypted") for _, entry_item, _ in actionable) and not confirm_plaintext_export:
                    raise APIError(
                        "PLAINTEXT_EXPORT_CONFIRMATION_REQUIRED",
                        "所选作品包含客户端加密文件；上传到外部图床将解密并以明文形式外发，请完成独立明文外发二次确认（confirm_plaintext_export=true）后重试",
                        409,
                    )

                updated_assets: list[dict[str, Any]] = []
                drive_tokens: dict[str | None, str] = {}
                if actionable:
                    for acct_key, st_obj in storages_by_acct.items():
                        drive_tokens[acct_key] = st_obj.google.access_token("drive")

                def _do_one(entry: tuple[int, dict[str, Any], str]):
                    idx, item, sub = entry
                    fname = str(item.get("filename") or item["id"])
                    item_acct = item.get("account_id")
                    item_storage = storages_by_acct.get(item_acct) or default_storage
                    item_token = drive_tokens.get(item_acct) or drive_tokens.get(None)
                    try:
                        updated = _upload_single_native_output_sync(
                            st,
                            user["id"],
                            item,
                            item_storage,
                            cfg,
                            client,
                            mode=mode,
                            sub_folder=sub,
                            drive_token=item_token,
                            confirm_plaintext_export=confirm_plaintext_export,
                        )
                        ib = updated.get("imgbed") or {}
                        return idx, {
                            "asset_id": item["id"],
                            "filename": fname,
                            "status": "uploaded",
                            "url": ib.get("url"),
                            "folder": ib.get("folder"),
                        }, updated
                    except APIError as exc:
                        return idx, {
                            "asset_id": item["id"],
                            "filename": fname,
                            "status": "failed",
                            "reason": exc.message,
                        }, None
                    except Exception as exc:  # noqa: BLE001
                        return idx, {
                            "asset_id": item["id"],
                            "filename": fname,
                            "status": "failed",
                            "reason": str(exc)[:200],
                        }, None

                if actionable:
                    workers = min(imgbed_routes._BATCH_MAX_WORKERS, len(actionable))
                    if workers <= 1:
                        for entry in actionable:
                            idx, res, pub = _do_one(entry)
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
        finally:
            for st_obj in owned_storages:
                if getattr(st_obj, "_owns_client", False):
                    st_obj.client.close()

    payload = await asyncio.to_thread(_run)
    return ok(payload, request)


@router.post("/batch-imgbed-delete")
async def batch_delete_native_outputs_from_imgbed(
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    force_unlink = body.get("force_unlink") is True
    unique_ids = _validate_native_batch_imgbed_ids(body.get("file_ids"))

    def _run():
        items, storage, owns = native_outputs.resolve_output_items(request.app.state.repo, user["id"], unique_ids)
        try:
            imgbed_map = native_outputs.load_native_output_imgbed_map(st, user["id"])
            results: list[dict[str, Any]] = []
            updated_assets: list[dict[str, Any]] = []
            to_delete = [item for item in items if item["id"] in imgbed_map]
            skipped = [item for item in items if item["id"] not in imgbed_map]
            for item in skipped:
                results.append({
                    "asset_id": item["id"],
                    "filename": str(item.get("filename") or item["id"]),
                    "status": "skipped",
                    "reason": "未上传图床",
                })

            if to_delete:
                if force_unlink:
                    for item in to_delete:
                        fid = str(item["id"])
                        fname = str(item.get("filename") or fid)
                        with asset_mutation_lock(user["id"], f"native:{fid}"):
                            fresh_imgbed = native_outputs.get_native_output_imgbed(st, user["id"], fid)
                            if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("remote_id"):
                                results.append({
                                    "asset_id": fid,
                                    "filename": fname,
                                    "status": "skipped",
                                    "reason": "未上传图床",
                                })
                                continue
                            native_outputs.set_native_output_imgbed(st, user["id"], fid, None)
                            updated_assets.append(native_outputs.format_native_output_item(st, user["id"], item))
                            results.append({
                                "asset_id": fid,
                                "filename": fname,
                                "status": "deleted",
                                "existed": False,
                            })
                else:
                    with imgbed_routes._open_client(st, user["id"]) as (client, cfg):
                        for item in to_delete:
                            fid = str(item["id"])
                            fname = str(item.get("filename") or fid)
                            try:
                                with asset_mutation_lock(user["id"], f"native:{fid}"):
                                    fresh_imgbed = native_outputs.get_native_output_imgbed(st, user["id"], fid)
                                    if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("remote_id"):
                                        results.append({
                                            "asset_id": fid,
                                            "filename": fname,
                                            "status": "skipped",
                                            "reason": "未上传图床",
                                        })
                                        continue
                                    imgbed_routes._assert_matching_site(
                                        fresh_imgbed,
                                        cfg,
                                        action_label="远端删除",
                                        allow_force_unlink_hint=True,
                                    )
                                    res = client.delete_file(str(fresh_imgbed["remote_id"]))
                                    native_outputs.set_native_output_imgbed(st, user["id"], fid, None)
                                    updated_assets.append(native_outputs.format_native_output_item(st, user["id"], item))
                                    results.append({
                                        "asset_id": fid,
                                        "filename": fname,
                                        "status": "deleted",
                                        "existed": bool(res.get("existed", True)),
                                    })
                            except APIError as exc:
                                results.append({
                                    "asset_id": fid,
                                    "filename": fname,
                                    "status": "failed",
                                    "reason": exc.message,
                                })
                            except ImgBedError as exc:
                                results.append({
                                    "asset_id": fid,
                                    "filename": fname,
                                    "status": "failed",
                                    "reason": exc.message,
                                })
                            except Exception as exc:  # noqa: BLE001
                                results.append({
                                    "asset_id": fid,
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
        finally:
            if owns and storage._owns_client:
                storage.client.close()

    payload = await asyncio.to_thread(_run)
    return ok(payload, request)


@router.patch("/{file_id}")
async def favorite_output(
    file_id: str,
    body: dict,
    request: Request,
    user=Depends(current_user),
):
    if not isinstance(body, dict) or not isinstance(body.get("favorite"), bool):
        raise APIError("VALIDATION_ERROR", "favorite 必须为布尔值", 422)
    updated = await asyncio.to_thread(
        native_outputs.set_native_output_favorite,
        request.app.state.repo,
        user["id"],
        file_id,
        body["favorite"],
    )
    return ok(updated, request)


@router.get("/{file_id}/workflow")
async def get_native_output_workflow(
    file_id: str,
    request: Request,
    user=Depends(current_user),
):
    """Extract embedded ComfyUI API Prompt / UI workflow metadata from a Drive PNG via Range read."""
    result = await asyncio.to_thread(
        native_outputs.extract_native_output_workflow,
        request.app.state.repo,
        user["id"],
        file_id,
    )
    return ok(result, request)


@router.get("/{file_id}/thumbnail")
async def output_thumbnail(
    file_id: str,
    request: Request,
    user=Depends(current_user),
):
    data, media_type = await asyncio.to_thread(
        native_outputs.get_native_output_thumbnail,
        request.app.state.repo,
        user["id"],
        file_id,
    )
    digest = hashlib.sha256(data).hexdigest()[:16]
    etag = f'W/"native-thumb-{file_id[:32]}-{digest}"'
    headers = {
        "Cache-Control": "private, no-cache",
        "ETag": etag,
        "Vary": "Cookie, Authorization",
        "X-Content-Type-Options": "nosniff",
    }
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    return Response(
        data,
        media_type=media_type,
        headers=headers,
    )


@router.get("/{file_id}/preview")
async def output_preview(
    file_id: str,
    request: Request,
    user=Depends(current_user),
):
    result = await asyncio.to_thread(
        native_outputs.get_native_output_preview,
        request.app.state.repo,
        user["id"],
        file_id,
    )
    if result.get("kind") == "fallback_content":
        resolved_id = str(result.get("file_id") or file_id)
        return await output_content(
            resolved_id,
            request,
            download=False,
            strip_metadata=False,
            user=user,
        )
    data: bytes = result["data"]
    media_type = str(result.get("media_type") or "image/webp")
    resolved_id = str(result.get("file_id") or file_id)
    rev = str(result.get("rev") or "v0")
    digest = hashlib.sha256(data).hexdigest()[:16]
    etag = f'W/"native-preview-{resolved_id[:32]}-{rev}-{digest}"'
    headers = {
        "Cache-Control": "private, max-age=86400",
        "ETag": etag,
        "Vary": "Cookie, Authorization",
    }
    if _etag_matches(request.headers.get("if-none-match"), etag):
        return Response(status_code=304, headers=headers)
    return Response(
        data,
        media_type=media_type,
        headers=headers,
    )


async def _serve_encrypted_output_content(
    *,
    request: Request,
    repo,
    owner_id: str,
    file_id: str,
    item: dict[str, Any],
    storage,
    owns_storage: bool,
    download: bool,
    strip_metadata: bool,
):
    """Stream-decrypt a Drive ``.cgsenc`` v1 output with 200/206/416, MIME verification & strip support."""
    native_outputs.assert_readable_output_item(item)
    item_acct = item.get("account_id")
    storage_acct = getattr(storage, "account_id", None)
    if item_acct and storage_acct and item_acct != storage_acct:
        if owns_storage and storage._owns_client:
            storage.client.close()
        raise APIError("DRIVE_SCOPE_MISMATCH", "加密作品所属 Drive 账号与当前作用域不匹配", 403)

    enc_scope = native_outputs.scope_for_output(
        owner_id, item_acct or storage_acct, subdir=item.get("subdir")
    )
    remote_meta = native_outputs.remote_meta_from_output_item(item)
    client, owns_client = _get_stream_client(request.app)

    def _close_storage_sync() -> None:
        if owns_storage and storage._owns_client:
            storage.client.close()

    if strip_metadata:
        try:
            mime = str(item.get("mime") or "")
            if not is_strippable_image_mime(mime):
                raise APIError("STRIP_METADATA_UNSUPPORTED", "仅支持对图片去除元数据", 422)
            strip_limit = effective_zip_strip_max_bytes()
            declared_size = int(item.get("size") or 0)
            if declared_size > strip_limit:
                raise APIError("PAYLOAD_TOO_LARGE", "图片超过大小限制，无法去除元数据", 413)
            safe_rev = re.sub(r"[^A-Za-z0-9_-]+", "", str(item.get("revision") or "v0"))[:32] or "v0"
            clean_etag = f'W/"cgs-clean-{file_id[:24]}-{safe_rev}"'
            clean_headers = {
                "Cache-Control": "private, max-age=3600",
                "ETag": clean_etag,
                "Vary": "Cookie, Authorization",
                "X-Content-Type-Options": "nosniff",
            }
            if _etag_matches(request.headers.get("if-none-match"), clean_etag):
                return Response(status_code=304, headers=clean_headers)

            try:
                dec_stream = await native_outputs._get_encrypted_reader().open_decrypted_stream_async(
                    storage,
                    client,
                    enc_scope,
                    remote_meta,
                    range_header=None,
                    expected_category="output",
                    use_cache=True,
                    verify_version=True,
                )
            except Exception as exc:
                raise native_outputs.translate_encrypted_read_error(exc) from exc

            buf = bytearray()
            try:
                async for piece in dec_stream.aiter_bytes():
                    buf.extend(piece)
                    if len(buf) > strip_limit:
                        raise APIError("PAYLOAD_TOO_LARGE", "图片超过大小限制，无法去除元数据", 413)
            except APIError:
                raise
            except Exception as exc:
                raise native_outputs.translate_encrypted_read_error(exc) from exc
            finally:
                await dec_stream.aclose()

            raw_plain = bytes(buf)
            buf.clear()
            if str(dec_stream.mime).lower() == "image/png":
                try:
                    from .gpu import native_output_attribution

                    await asyncio.to_thread(
                        native_output_attribution.backfill_attribution_from_png_bytes,
                        repo,
                        owner_id,
                        file_id,
                        raw_plain,
                        mime="image/png",
                        drive_account_id=item_acct,
                    )
                except Exception:
                    pass

            cleaned = await asyncio.to_thread(strip_image_metadata_bounded, raw_plain, dec_stream.mime)
            clean_name = clean_download_filename(dec_stream.filename)
            clean_headers["Content-Disposition"] = content_disposition_header(
                clean_name,
                disposition="attachment" if download else "inline",
            )
            return Response(cleaned, media_type=dec_stream.mime, headers=clean_headers)
        finally:
            if owns_client:
                await client.aclose()
            _close_storage_sync()

    range_header = request.headers.get("range")
    try:
        dec_stream = await native_outputs._get_encrypted_reader().open_decrypted_stream_async(
            storage,
            client,
            enc_scope,
            remote_meta,
            range_header=range_header,
            expected_category="output",
            use_cache=True,
            verify_version=True,
        )
    except RangeNotSatisfiableError as exc:
        if owns_client:
            await client.aclose()
        _close_storage_sync()
        return Response(
            status_code=416,
            headers={
                "Content-Range": exc.content_range,
                "Accept-Ranges": "bytes",
                "Cache-Control": "private, no-store",
                "Vary": "Cookie, Authorization",
            },
        )
    except Exception as exc:
        if owns_client:
            await client.aclose()
        _close_storage_sync()
        raise native_outputs.translate_encrypted_read_error(exc) from exc

    if dec_stream.status_code == 200 and not range_header:
        if _etag_matches(request.headers.get("if-none-match"), dec_stream.etag):
            await dec_stream.aclose()
            if owns_client:
                await client.aclose()
            _close_storage_sync()
            return Response(
                status_code=304,
                headers={
                    "Cache-Control": "private, max-age=3600",
                    "ETag": dec_stream.etag,
                    "Vary": "Cookie, Authorization",
                },
            )

    disposition = "inline" if (not download and is_inline_preview_mime(dec_stream.mime)) else "attachment"
    response_media_type = dec_stream.mime

    aiter = dec_stream.aiter_bytes()
    first_chunk: bytes | None = None
    stream_exhausted = False
    if disposition == "inline" and dec_stream.status_code == 200:
        try:
            first_chunk = await aiter.__anext__()
        except StopAsyncIteration:
            stream_exhausted = True
        except Exception as exc:
            await dec_stream.aclose()
            if owns_client:
                await client.aclose()
            _close_storage_sync()
            raise native_outputs.translate_encrypted_read_error(exc) from exc
        if first_chunk is not None:
            actual_mime = detect_actual_media_mime(first_chunk)
            if actual_mime is None or not is_inline_preview_mime(actual_mime):
                disposition = "attachment"
                response_media_type = "application/octet-stream"

    resp_headers: dict[str, str] = {
        "Accept-Ranges": "bytes",
        "Content-Length": str(dec_stream.content_length),
        "ETag": dec_stream.etag,
        "Cache-Control": "private, max-age=3600",
        "Vary": "Cookie, Authorization",
        "X-Content-Type-Options": "nosniff",
        "Content-Disposition": content_disposition_header(dec_stream.filename, disposition=disposition),
    }
    if dec_stream.content_range is not None:
        resp_headers["Content-Range"] = dec_stream.content_range

    sniffer = None
    if dec_stream.status_code == 200 and str(dec_stream.mime).lower() == "image/png":
        try:
            from .gpu import native_output_attribution

            if await asyncio.to_thread(native_output_attribution.needs_png_backfill, repo.store, owner_id, file_id):
                sniffer = native_output_attribution.StreamingPngTextSniffer()
        except Exception:
            sniffer = None

    closed = False
    backfill_ran = False

    async def close_resources():
        nonlocal closed, backfill_ran
        if not closed:
            closed = True
            try:
                await dec_stream.aclose()
            finally:
                try:
                    if owns_client:
                        await client.aclose()
                finally:
                    _close_storage_sync()
        if (
            not backfill_ran
            and sniffer is not None
            and sniffer.saw_signature
            and (sniffer.has_attribution_chunks or sniffer.done)
        ):
            backfill_ran = True
            try:
                from .gpu import native_output_attribution

                await asyncio.to_thread(
                    native_output_attribution.backfill_attribution_from_png_chunks,
                    repo,
                    owner_id,
                    file_id,
                    dict(sniffer.chunks),
                    mime="image/png",
                    drive_account_id=item_acct,
                )
            except Exception:
                pass

    async def body_stream():
        try:
            if first_chunk is not None:
                if sniffer is not None:
                    sniffer.feed(first_chunk)
                yield first_chunk
            if not stream_exhausted:
                async for piece in aiter:
                    if sniffer is not None:
                        sniffer.feed(piece)
                    yield piece
        finally:
            await close_resources()

    return StreamingResponse(
        body_stream(),
        status_code=dec_stream.status_code,
        media_type=response_media_type,
        headers=resp_headers,
        background=BackgroundTask(close_resources),
    )


@router.get("/{file_id}/content")
async def output_content(
    file_id: str,
    request: Request,
    download: bool = False,
    strip_metadata: bool = False,
    user=Depends(current_user),
):
    from .gpu import drive_outputs_governance

    repo = request.app.state.repo
    st = getattr(request.app.state, "store", None) or getattr(repo, "store", None)
    if st is not None:
        target = await asyncio.to_thread(
            drive_outputs_governance.resolve_output_redirect_target, st, user["id"], file_id
        )
        resolved_id = str(target["file_id"])
    else:
        resolved_id = file_id
    offloaded = (
        await asyncio.to_thread(
            drive_outputs_governance.get_offloaded_output, st, user["id"], resolved_id
        )
        if st is not None
        else None
    )
    if offloaded is not None:
        def _fetch_offloaded():
            ib = native_outputs.get_native_output_imgbed(st, user["id"], resolved_id) or offloaded.get("imgbed")
            if not isinstance(ib, dict) or not ib.get("url"):
                raise APIError("IMGBED_NOT_UPLOADED", "该托管作品缺少有效的图床链接", 404)
            with imgbed_routes._open_client(st, user["id"]) as (ib_client, cfg):
                allow_auth = imgbed_routes._sites_match(ib.get("base_url"), cfg.get("base_url"))
                try:
                    raw_bytes, _ctype = ib_client.download_file(
                        str(ib["url"]),
                        max_bytes=settings.max_upload_bytes,
                        allow_auth=allow_auth,
                    )
                except ImgBedError as exc:
                    imgbed_routes._raise_imgbed_error(exc)
            mime = str(offloaded.get("mime") or "image/png")
            fname = str(offloaded.get("filename") or f"{resolved_id}.png")
            if strip_metadata:
                if not is_strippable_image_mime(mime):
                    raise APIError(
                        "STRIP_METADATA_UNSUPPORTED",
                        "仅支持对 PNG / JPEG / WebP 图片执行去元数据净化下载",
                        422,
                    )
                try:
                    raw_bytes = strip_image_metadata(raw_bytes, mime)
                except ImageMetadataStripError as exc:
                    raise APIError("STRIP_METADATA_FAILED", str(exc), 422) from exc
                fname = clean_download_filename(fname)
            return raw_bytes, mime, fname

        raw_bytes, mime, fname = await asyncio.to_thread(_fetch_offloaded)
        return Response(
            raw_bytes,
            media_type=mime,
            headers={
                "Cache-Control": "private, max-age=3600",
                "Vary": "Cookie, Authorization",
                "Content-Disposition": content_disposition_header(
                    fname, disposition="attachment" if download else "inline"
                ),
            },
        )

    file_id = resolved_id
    item, storage, owns = await asyncio.to_thread(
        native_outputs.resolve_output_item, repo, user["id"], file_id,
    )
    if item.get("encrypted"):
        return await _serve_encrypted_output_content(
            request=request,
            repo=repo,
            owner_id=user["id"],
            file_id=file_id,
            item=item,
            storage=storage,
            owns_storage=owns,
            download=download,
            strip_metadata=strip_metadata,
        )
    clean_headers: dict[str, str] = {}
    try:
        if strip_metadata:
            mime = str(item.get("mime") or "")
            if not is_strippable_image_mime(mime):
                raise APIError("STRIP_METADATA_UNSUPPORTED", "仅支持对图片去除元数据", 422)
            declared_size = int(item.get("size") or 0)
            if declared_size > settings.max_upload_bytes:
                raise APIError("PAYLOAD_TOO_LARGE", "图片超过大小限制，无法去除元数据", 413)
            safe_rev = re.sub(r"[^A-Za-z0-9_-]+", "", str(item.get("revision") or "v0"))[:32] or "v0"
            clean_etag = f'W/"native-clean-{file_id[:32]}-{safe_rev}"'
            clean_headers = {
                "Cache-Control": "private, max-age=3600",
                "ETag": clean_etag,
                "Vary": "Cookie, Authorization",
            }
            if _etag_matches(request.headers.get("if-none-match"), clean_etag):
                return Response(status_code=304, headers=clean_headers)

        token = await asyncio.to_thread(storage.google.access_token, "drive")
        base_url = storage.base_url
        headers = {"Authorization": "Bearer " + token, "Accept-Encoding": "identity"}
        range_header = None if strip_metadata else request.headers.get("range")
        if range_header:
            headers["Range"] = range_header
        if_none_match = None if strip_metadata else request.headers.get("if-none-match")
        if if_none_match and not range_header:
            headers["If-None-Match"] = if_none_match
        url = f"{base_url}/files/{quote(file_id, safe='')}?alt=media"

        client, owns_client = _get_stream_client(request.app)
        req = client.build_request("GET", url, headers=headers)
        try:
            upstream = await client.send(req, stream=True)
            if upstream.status_code == 401:
                refreshed = await asyncio.to_thread(_refresh_drive_token, storage, token)
                if refreshed:
                    await upstream.aclose()
                    headers["Authorization"] = "Bearer " + refreshed
                    upstream = await client.send(client.build_request("GET", url, headers=headers), stream=True)
        except httpx.HTTPError as exc:
            if owns_client:
                await client.aclose()
            raise APIError("DRIVE_STREAM_FAILED", "连接 Google Drive 流式读取失败", 502, True) from exc
    finally:
        if owns and storage._owns_client:
            storage.client.close()

    if strip_metadata:
        try:
            if upstream.status_code != 200:
                status = upstream.status_code
                raise APIError(
                    "DRIVE_STREAM_FAILED",
                    f"读取 Drive 原生作品失败（HTTP {status}）",
                    _drive_stream_error_status(status),
                )
            buf = bytearray()
            async for chunk in upstream.aiter_bytes(65536):
                buf.extend(chunk)
                if len(buf) > settings.max_upload_bytes:
                    raise APIError("PAYLOAD_TOO_LARGE", "图片超过大小限制，无法去除元数据", 413)
        except httpx.HTTPError as exc:
            raise APIError("DRIVE_STREAM_FAILED", "读取 Google Drive 图片流失败", 502, True) from exc
        finally:
            await upstream.aclose()
            if owns_client:
                await client.aclose()

        if str(item.get("mime") or "") == "image/png":
            try:
                from .gpu import native_output_attribution

                await asyncio.to_thread(
                    native_output_attribution.backfill_attribution_from_png_bytes,
                    repo,
                    user["id"],
                    file_id,
                    bytes(buf),
                    mime="image/png",
                    drive_account_id=item.get("account_id"),
                )
            except Exception:
                pass

        try:
            cleaned = await asyncio.to_thread(strip_image_metadata, bytes(buf), item["mime"])
        except ImageMetadataStripError as exc:
            raise APIError("IMAGE_METADATA_STRIP_FAILED", f"去除图片元数据失败：{exc}", 422) from exc

        clean_name = clean_download_filename(item["filename"])
        clean_headers["Content-Disposition"] = content_disposition_header(
            clean_name,
            disposition="attachment" if download else "inline",
        )
        return Response(cleaned, media_type=item["mime"], headers=clean_headers)

    if upstream.status_code == 304:
        not_modified_headers: dict[str, str] = {
            "Cache-Control": "private, max-age=3600",
            "Vary": "Cookie, Authorization",
        }
        etag_val = upstream.headers.get("etag")
        if etag_val:
            not_modified_headers["ETag"] = etag_val
        await upstream.aclose()
        if owns_client:
            await client.aclose()
        return Response(status_code=304, headers=not_modified_headers)

    if upstream.status_code not in {200, 206}:
        status = upstream.status_code
        await upstream.aclose()
        if owns_client:
            await client.aclose()
        raise APIError(
            "DRIVE_STREAM_FAILED",
            f"读取 Drive 原生作品失败（HTTP {status}）",
            _drive_stream_error_status(status),
        )

    resp_headers: dict[str, str] = {
        "Accept-Ranges": "bytes",
        "Cache-Control": "private, max-age=3600",
        "Vary": "Cookie, Authorization",
        "Content-Disposition": (
            _content_disposition(item["filename"]).replace("inline;", "attachment;", 1)
            if download
            else _content_disposition(item["filename"])
        ),
    }
    has_upstream_encoding = bool(upstream.headers.get("content-encoding"))
    for key in ("content-length", "content-range", "etag"):
        if key == "content-length" and has_upstream_encoding:
            continue
        val = upstream.headers.get(key)
        if val:
            resp_headers[key.title()] = val

    sniffer = None
    if upstream.status_code == 200 and str(item.get("mime") or "") == "image/png":
        try:
            from .gpu import native_output_attribution

            if await asyncio.to_thread(native_output_attribution.needs_png_backfill, repo.store, user["id"], file_id):
                sniffer = native_output_attribution.StreamingPngTextSniffer()
        except Exception:
            sniffer = None

    closed = False
    backfill_ran = False

    async def close_upstream():
        nonlocal closed, backfill_ran
        if not closed:
            closed = True
            try:
                await upstream.aclose()
            finally:
                if owns_client:
                    await client.aclose()
        if (
            not backfill_ran
            and sniffer is not None
            and sniffer.saw_signature
            and (sniffer.has_attribution_chunks or sniffer.done)
        ):
            backfill_ran = True
            try:
                from .gpu import native_output_attribution

                await asyncio.to_thread(
                    native_output_attribution.backfill_attribution_from_png_chunks,
                    repo,
                    user["id"],
                    file_id,
                    dict(sniffer.chunks),
                    mime="image/png",
                    drive_account_id=item.get("account_id"),
                )
            except Exception:
                pass

    async def body_stream():
        try:
            async for chunk in upstream.aiter_bytes(65536):
                if sniffer is not None and not sniffer.done:
                    sniffer.feed(chunk)
                yield chunk
        finally:
            await close_upstream()

    return StreamingResponse(
        body_stream(),
        status_code=upstream.status_code,
        media_type=item["mime"],
        headers=resp_headers,
        background=BackgroundTask(close_upstream),
    )


@router.post("/{file_id}/imgbed/upload")
async def upload_native_output_to_imgbed(
    file_id: str,
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    mode = imgbed_routes._validate_upload_mode(body.get("mode", "original"))
    explicit_sub = body.get("sub_folder")
    raw_confirm_export = body.get("confirm_plaintext_export", False)
    if not isinstance(raw_confirm_export, bool):
        raise APIError("VALIDATION_ERROR", "confirm_plaintext_export 必须为布尔值", 422)
    confirm_plaintext_export = raw_confirm_export

    def _run():
        from .gpu.drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(st, user["id"], operation="business_write")
        item, storage, owns = native_outputs.resolve_output_item(request.app.state.repo, user["id"], file_id)
        try:
            sub_folder = (
                str(explicit_sub)
                if explicit_sub is not None
                else _compose_native_by_subfolder(str(item.get("subfolder") or ""))
            )
            with imgbed_routes._open_client(st, user["id"]) as (client, cfg):
                return _upload_single_native_output_sync(
                    st,
                    user["id"],
                    item,
                    storage,
                    cfg,
                    client,
                    mode=mode,
                    sub_folder=sub_folder,
                    confirm_plaintext_export=confirm_plaintext_export,
                )
        finally:
            if owns and storage._owns_client:
                storage.client.close()

    updated = await asyncio.to_thread(_run)
    return ok({"asset": updated}, request)


@router.post("/{file_id}/imgbed/move")
async def move_native_output_in_imgbed(
    file_id: str,
    body: dict,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体格式无效", 422)
    sub_folder = str(body.get("sub_folder") or "")

    def _run():
        from .gpu.drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(st, user["id"], operation="business_write")
        item, storage, owns = native_outputs.resolve_output_item(request.app.state.repo, user["id"], file_id)
        effective_id = str(item.get("id") or file_id)
        try:
            with asset_mutation_lock(user["id"], f"native:{effective_id}"):
                fresh_imgbed = native_outputs.get_native_output_imgbed(st, user["id"], effective_id)
                if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("remote_id"):
                    raise APIError("IMGBED_NOT_UPLOADED", "该图片尚未上传到图床", 409)
                with imgbed_routes._open_client(st, user["id"]) as (client, cfg):
                    imgbed_routes._assert_matching_site(fresh_imgbed, cfg, action_label="移动目录")
                    locked_root = str(cfg.get("default_root_folder") or "")
                    try:
                        target_folder, root_folder, norm_sub = compose_upload_folder(locked_root, sub_folder)
                    except ValueError as exc:
                        raise APIError("VALIDATION_ERROR", str(exc), 422) from exc

                    current_remote_id = str(fresh_imgbed["remote_id"]).strip("/")
                    current_folder = current_remote_id.rsplit("/", 1)[0] if "/" in current_remote_id else ""
                    old_url = str(fresh_imgbed.get("url") or "")
                    if target_folder == current_folder:
                        return native_outputs.format_native_output_item(st, user["id"], item), False, old_url, old_url

                    try:
                        moved = client.move_file(current_remote_id, target_folder)
                    except ImgBedError as exc:
                        imgbed_routes._raise_imgbed_error(exc)

                    new_remote_id = moved["new_remote_id"]
                    url_prefix = str(
                        fresh_imgbed.get("url_prefix") or f"{str(cfg.get('base_url') or '').rstrip('/')}/file"
                    )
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
                    native_outputs.set_native_output_imgbed(st, user["id"], effective_id, next_imgbed)
                    return native_outputs.format_native_output_item(st, user["id"], item), True, old_url, new_url
        finally:
            if owns and storage._owns_client:
                storage.client.close()

    updated, did_move, old_url, new_url = await asyncio.to_thread(_run)
    return ok(
        {
            "asset": updated,
            "moved": did_move,
            "old_url": old_url,
            "new_url": new_url,
        },
        request,
    )


@router.delete("/{file_id}/imgbed")
async def delete_native_output_from_imgbed(
    file_id: str,
    request: Request,
    force_unlink: bool = Query(default=False),
    user=Depends(current_user),
    st=Depends(get_store),
):
    from .gpu import drive_outputs_governance

    def _run():
        target = drive_outputs_governance.resolve_output_redirect_target(st, user["id"], file_id)
        resolved_id = str(target["file_id"])
        from .gpu.drive_account_migration import assert_no_active_account_migration

        assert_no_active_account_migration(st, user["id"], operation="business_write")
        if drive_outputs_governance.get_offloaded_output(st, user["id"], resolved_id) is not None:
            raise APIError(
                "OFFLOADED_IMGBED_PROTECTED",
                "该作品 Drive 原图已释放，当前仅由外部图床托管；为避免留下空壳记录，请先「拉回 Google Drive」或连同作品记录一并删除。",
                409,
            )
        item, storage, owns = native_outputs.resolve_output_item(request.app.state.repo, user["id"], resolved_id)
        effective_id = str(item.get("id") or resolved_id)
        try:
            with asset_mutation_lock(user["id"], f"native:{effective_id}"):
                fresh_imgbed = native_outputs.get_native_output_imgbed(st, user["id"], effective_id)
                if not isinstance(fresh_imgbed, dict) or not fresh_imgbed.get("remote_id"):
                    raise APIError("IMGBED_NOT_UPLOADED", "该图片尚未上传到图床", 409)
                existed = True
                if not force_unlink:
                    with imgbed_routes._open_client(st, user["id"]) as (client, cfg):
                        imgbed_routes._assert_matching_site(
                            fresh_imgbed,
                            cfg,
                            action_label="远端删除",
                            allow_force_unlink_hint=True,
                        )
                        try:
                            res = client.delete_file(str(fresh_imgbed["remote_id"]))
                            existed = bool(res.get("existed", True))
                        except ImgBedError as exc:
                            imgbed_routes._raise_imgbed_error(exc)
                native_outputs.set_native_output_imgbed(st, user["id"], effective_id, None)
                return native_outputs.format_native_output_item(st, user["id"], item), existed
        finally:
            if owns and storage._owns_client:
                storage.client.close()

    updated, existed = await asyncio.to_thread(_run)
    return ok({"asset": updated, "deleted": True, "existed": existed}, request)


@router.post("/{file_id}/import-reference", status_code=201)
async def import_reference(
    file_id: str,
    body: dict | None = None,
    request: Request = None,
    user=Depends(current_user),
):
    asset = await asyncio.to_thread(
        native_outputs.import_native_output_as_reference,
        request.app.state.repo,
        user["id"],
        file_id,
    )
    return ok(asset, request, 201)


@router.post("/{file_id}/offload-drive")
async def offload_native_output_drive(
    file_id: str,
    body: dict,
    request: Request,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    user=Depends(current_user),
):
    from .gpu import drive_outputs_governance

    admin(user)
    if not isinstance(body, dict):
        raise APIError("VALIDATION_ERROR", "请求体必须为 JSON 对象", 422)
    job, http_status = await asyncio.to_thread(
        drive_outputs_governance.offload_single_output_to_imgbed,
        request.app.state.repo,
        user["id"],
        file_id,
        body=body,
        idempotency_key=str(idempotency_key or ""),
    )
    return ok(job, request, status=http_status)


@router.post("/{file_id}/restore-drive")
async def restore_native_output_drive(
    file_id: str,
    request: Request,
    user=Depends(current_user),
):
    from .gpu import drive_outputs_governance

    admin(user)
    result = await asyncio.to_thread(
        drive_outputs_governance.restore_offloaded_output_to_drive,
        request.app.state.repo,
        user["id"],
        file_id,
    )
    return ok(result, request)


@router.delete("/{file_id}")
async def delete_output(
    file_id: str,
    request: Request,
    permanent: bool = Query(default=False),
    delete_imgbed: bool = Query(default=False),
    user=Depends(current_user),
):
    result = await asyncio.to_thread(
        native_outputs.trash_native_output,
        request.app.state.repo,
        user["id"],
        file_id,
        permanent=permanent,
        delete_imgbed=delete_imgbed,
    )
    from .gpu import native_workflow_prefs

    await asyncio.to_thread(
        native_workflow_prefs.clear_cover_asset,
        request.app.state.repo,
        user["id"],
        f"native:{file_id}",
    )
    resolved_deleted_id = str((result or {}).get("id") or "")
    if resolved_deleted_id and resolved_deleted_id != file_id:
        await asyncio.to_thread(
            native_workflow_prefs.clear_cover_asset,
            request.app.state.repo,
            user["id"],
            f"native:{resolved_deleted_id}",
        )
    return ok(result, request)
