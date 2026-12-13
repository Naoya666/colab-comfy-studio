"""FastAPI routes for prompt dictionary, favorites, PoseWear, Danbooru, and Wildcards."""

from __future__ import annotations

import mimetypes
import re
from pathlib import Path
from typing import Any

import httpx
from fastapi import APIRouter, Depends, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from .common import APIError, current_user, get_store, ok, own
from .prompt_library import (
    DANBOORU_ALLOWED_HOSTS,
    DANBOORU_BASE,
    DANBOORU_UA,
    POSEWEAR_ALLOWED_HOSTS,
    WildcardSequence,
    add_danbooru_quick_tag,
    add_favorite,
    create_wildcard_type,
    delete_danbooru_quick_tag,
    delete_favorite,
    delete_favorite_category,
    delete_wildcard_card,
    delete_wildcard_type,
    expand_wildcards_in_text,
    find_wildcard_cover,
    format_danbooru_post,
    get_danbooru_quick_tags,
    get_prompt_meta,
    list_favorites,
    list_wildcard_cards,
    list_wildcard_types,
    lookup_zh_batch,
    posewear_draw_payload,
    posewear_list_payload,
    posewear_meta_payload,
    read_cached_image,
    reset_danbooru_quick_tags,
    resolve_proxy_url,
    save_prompt_meta,
    save_wildcard_card,
    save_wildcard_cover,
    save_wildcard_types_order,
    search_zh_to_en,
    suggest_tags,
    validate_proxy_image_url,
    write_cached_image,
)
from .storage import asset_path

router = APIRouter(prefix="/api/prompt-library", tags=["prompt-library"])


class SuggestBody(BaseModel):
    keyword: str = ""
    text: str = ""
    limit: int = Field(default=20, ge=1, le=50)
    artists_only: bool = False


class TranslateBody(BaseModel):
    tags: list[str] = Field(default_factory=list)


class FavoriteAddBody(BaseModel):
    text: str
    category: str = "默认"
    zh: str = ""


class FavoriteDeleteBody(BaseModel):
    text: str


class FavoriteDeleteCategoryBody(BaseModel):
    category: str


class PromptMetaBody(BaseModel):
    hidden_tags: list[str] | None = None
    hidden_categories: list[str] | None = None
    category_order: list[str] | None = None
    categories: list[str] | None = None


class WildcardTypeBody(BaseModel):
    type: str


class WildcardOrderBody(BaseModel):
    types: list[str]


class WildcardCardBody(BaseModel):
    type: str
    name: str
    tags: str = ""


class WildcardCoverFromAssetBody(BaseModel):
    asset_id: str


class WildcardPreviewBody(BaseModel):
    text: str = ""


class DanbooruQuickTagBody(BaseModel):
    label: str = ""
    query: str = ""


def _build_http_client(
    kind: str,
    *,
    timeout: float = 15.0,
    headers: dict[str, str] | None = None,
    follow_redirects: bool = False,
) -> httpx.AsyncClient:
    proxy_url = resolve_proxy_url(kind)
    kwargs: dict[str, Any] = {
        "timeout": timeout,
        "follow_redirects": follow_redirects,
        "headers": headers or {},
    }
    if proxy_url:
        kwargs["proxy"] = proxy_url
    return httpx.AsyncClient(**kwargs)


# ---------------------------------------------------------------------------
# Dictionary Suggest & Offline Translation
# ---------------------------------------------------------------------------


@router.post("/suggest")
def api_suggest_tags(body: SuggestBody, request: Request, user=Depends(current_user)):
    keyword = (body.keyword or "").strip()
    if not keyword and body.text:
        keyword = re.split(r"[,，\n]", body.text.strip())[-1].strip().rstrip(",")
    if not keyword:
        return ok({"keyword": "", "items": []}, request)
    items = suggest_tags(keyword, limit=body.limit, artists_only=body.artists_only)
    return ok({"keyword": keyword, "items": items}, request)


@router.post("/translate")
def api_translate_tags(body: TranslateBody, request: Request, user=Depends(current_user)):
    translations = lookup_zh_batch(body.tags)
    return ok({"translations": translations}, request)


# ---------------------------------------------------------------------------
# User Prompt Favorites & Meta
# ---------------------------------------------------------------------------


@router.get("/favorites")
def api_favorites_list(request: Request, user=Depends(current_user)):
    return ok(
        {"items": list_favorites(user["id"]), "meta": get_prompt_meta(user["id"])},
        request,
    )


@router.post("/favorites")
def api_favorites_add(body: FavoriteAddBody, request: Request, user=Depends(current_user)):
    try:
        items = add_favorite(user["id"], body.text, body.category, body.zh)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    return ok({"items": items}, request)


@router.post("/favorites/delete")
def api_favorites_delete(body: FavoriteDeleteBody, request: Request, user=Depends(current_user)):
    items = delete_favorite(user["id"], body.text)
    return ok({"items": items}, request)


@router.post("/favorites/delete-category")
def api_favorites_delete_category(
    body: FavoriteDeleteCategoryBody, request: Request, user=Depends(current_user)
):
    try:
        items, meta = delete_favorite_category(user["id"], body.category)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    return ok({"items": items, "meta": meta}, request)


@router.get("/meta")
def api_meta_get(request: Request, user=Depends(current_user)):
    return ok(get_prompt_meta(user["id"]), request)


@router.post("/meta")
def api_meta_save(body: PromptMetaBody, request: Request, user=Depends(current_user)):
    payload = body.model_dump(exclude_none=True)
    return ok(save_prompt_meta(user["id"], payload), request)


# ---------------------------------------------------------------------------
# PoseWear 19 Catalogs + Blindbox + Cached Image Proxy
# ---------------------------------------------------------------------------


@router.get("/posewear/meta")
def api_posewear_meta(request: Request, user=Depends(current_user)):
    return ok(posewear_meta_payload(), request)


@router.get("/posewear/list")
def api_posewear_list(
    request: Request,
    catalog: str = "poses",
    cat: str = "",
    q: str = "",
    adult: str = "all",
    page: int = 1,
    limit: int = 20,
    user=Depends(current_user),
):
    return ok(
        posewear_list_payload(catalog=catalog, cat=cat, q=q, adult=adult, page=page, limit=limit),
        request,
    )


@router.get("/posewear/draw")
def api_posewear_draw(
    request: Request,
    slots: str = "character,poses,outfit,expressions",
    char_mode: str = "anime_char",
    char_series: str = "all",
    pose_lib: str = "poses",
    people: str = "solo",
    outfit: str = "anime",
    adult: str = "all",
    exclude: str = "",
    user=Depends(current_user),
):
    return ok(
        posewear_draw_payload(
            slots=slots,
            char_mode=char_mode,
            char_series=char_series,
            pose_lib=pose_lib,
            people=people,
            outfit=outfit,
            adult=adult,
            exclude=exclude,
        ),
        request,
    )


@router.get("/posewear/image")
async def api_posewear_image_proxy(url: str = "", user=Depends(current_user)):
    try:
        clean_url = validate_proxy_image_url(url, POSEWEAR_ALLOWED_HOSTS)
    except ValueError as exc:
        raise APIError("INVALID_IMAGE_SOURCE", str(exc), 400) from exc

    cached = await run_in_threadpool(read_cached_image, "posewear", clean_url)
    if cached is not None:
        content, ctype = cached
        return Response(
            content=content,
            status_code=200,
            media_type=ctype,
            headers={"Cache-Control": "private, max-age=604800"},
        )

    try:
        async with _build_http_client(
            "posewear",
            timeout=15.0,
            follow_redirects=False,
            headers={"User-Agent": DANBOORU_UA, "Referer": "https://posewear.pages.dev/"},
        ) as client:
            r = await client.get(clean_url)
            if r.status_code != 200:
                raise APIError("UPSTREAM_ERROR", f"上游图片返回 {r.status_code}", 502)
            ctype = r.headers.get("content-type", "image/webp").split(";")[0].strip()
            if not ctype.startswith("image/"):
                raise APIError("UPSTREAM_ERROR", "上游响应非图片", 502)
            content = r.content
    except APIError:
        raise
    except Exception as exc:
        raise APIError("UPSTREAM_ERROR", f"代理 PoseWear 图片失败: {exc}", 502) from exc

    await run_in_threadpool(write_cached_image, "posewear", clean_url, content, ctype)
    return Response(
        content=content,
        status_code=200,
        media_type=ctype,
        headers={"Cache-Control": "private, max-age=604800"},
    )


# ---------------------------------------------------------------------------
# Danbooru Quick Tags, Search, Autocomplete & Cached Image Proxy
# ---------------------------------------------------------------------------


@router.get("/danbooru/quick-tags")
def api_danbooru_quick_tags_get(request: Request, user=Depends(current_user)):
    store = get_store(request)
    return ok(get_danbooru_quick_tags(store, user["id"]), request)


@router.post("/danbooru/quick-tags")
def api_danbooru_quick_tags_add(
    body: DanbooruQuickTagBody, request: Request, user=Depends(current_user)
):
    store = get_store(request)
    try:
        data = add_danbooru_quick_tag(store, user["id"], body.label, body.query)
    except ValueError as exc:
        raise APIError("INVALID_INPUT", str(exc), 400) from exc
    return ok(data, request)


@router.delete("/danbooru/quick-tags/{tag_id}")
def api_danbooru_quick_tags_delete(
    tag_id: str, request: Request, user=Depends(current_user)
):
    store = get_store(request)
    try:
        data = delete_danbooru_quick_tag(store, user["id"], tag_id)
    except ValueError as exc:
        raise APIError("INVALID_INPUT", str(exc), 400) from exc
    return ok(data, request)


@router.post("/danbooru/quick-tags/reset")
def api_danbooru_quick_tags_reset(request: Request, user=Depends(current_user)):
    store = get_store(request)
    return ok(reset_danbooru_quick_tags(store, user["id"]), request)


@router.get("/danbooru/autocomplete")
async def api_danbooru_autocomplete(
    request: Request, q: str = "", limit: int = 10, user=Depends(current_user)
):
    query = (q or "").strip()
    lim = max(1, min(20, int(limit or 10)))
    if not query:
        return ok({"items": []}, request)
    if re.search(r"[\u4e00-\u9fff]", query):
        return ok({"items": await run_in_threadpool(search_zh_to_en, query, lim)}, request)

    try:
        async with _build_http_client(
            "danbooru", timeout=10.0, headers={"User-Agent": DANBOORU_UA}
        ) as client:
            r = await client.get(
                f"{DANBOORU_BASE}/autocomplete.json",
                params={"search[query]": query, "search[type]": "tag_query", "limit": lim},
            )
            r.raise_for_status()
            data = r.json()
    except Exception as exc:
        raise APIError("DANBOORU_UPSTREAM_ERROR", f"Danbooru 标签联想失败: {exc}", 502) from exc

    items = []
    if isinstance(data, list):
        raw_rows = [row for row in data[:lim] if str(row.get("value") or "").strip()]
        zh_by_val = await run_in_threadpool(
            lookup_zh_batch,
            [str(row.get("value") or "").strip() for row in raw_rows],
        )
        for row in raw_rows:
            val = str(row.get("value") or "").strip()
            items.append({
                "value": val,
                "label": str(row.get("label") or val.replace("_", " ")),
                "zh": zh_by_val.get(val, ""),
                "count": int(row.get("post_count") or 0),
            })
    return ok({"items": items}, request)


@router.get("/danbooru/search")
async def api_danbooru_search(
    request: Request,
    q: str = "",
    rating: str = "all",
    page: int = 1,
    limit: int = 18,
    user=Depends(current_user),
):
    raw_q = (q or "").strip()
    pg = max(1, min(100, int(page or 1)))
    lim = max(1, min(24, int(limit or 18)))
    safe_only = (rating or "").lower() in {"safe", "g", "general"}

    m_url = re.search(r"(?:danbooru|safebooru)\.donmai\.us/posts/(\d+)", raw_q, re.I)
    m_id = re.fullmatch(r"(\d{4,10})", raw_q)
    post_id = m_url.group(1) if m_url else (m_id.group(1) if m_id else None)

    if post_id:
        try:
            async with _build_http_client(
                "danbooru", timeout=12.0, headers={"User-Agent": DANBOORU_UA}
            ) as client:
                r = await client.get(f"{DANBOORU_BASE}/posts/{post_id}.json")
                if r.status_code == 404:
                    return ok(
                        {"mode": "post", "posts": [], "page": 1, "has_more": False, "note": f"未找到帖子 #{post_id}"},
                        request,
                    )
                r.raise_for_status()
                post = r.json()
        except Exception as exc:
            raise APIError("DANBOORU_UPSTREAM_ERROR", f"拉取 Danbooru 帖子 #{post_id} 失败: {exc}", 502) from exc
        formatted = await run_in_threadpool(format_danbooru_post, post) if isinstance(post, dict) else None
        if not formatted:
            return ok(
                {
                    "mode": "post",
                    "posts": [],
                    "page": 1,
                    "has_more": False,
                    "note": f"帖子 #{post_id} 为动图/受限图，无法预览",
                },
                request,
            )
        return ok(
            {
                "mode": "post",
                "posts": [formatted],
                "page": 1,
                "has_more": False,
                "note": f"已精准解析帖子 #{post_id}",
            },
            request,
        )

    norm_q = re.sub(r"[,，]+", " ", raw_q).strip()
    raw_tokens = [t.strip() for t in norm_q.split() if t.strip()]
    tokens: list[str] = []
    notes: list[str] = []
    for tok in raw_tokens[:2]:
        if re.search(r"[\u4e00-\u9fff]", tok):
            hits = await run_in_threadpool(search_zh_to_en, tok, 1)
            if hits:
                en = hits[0]["value"]
                tokens.append(en)
                notes.append(f"「{tok}」→ {en}")
            else:
                notes.append(f"未在词库找到「{tok}」，建议点联想词或输英文")
        else:
            tokens.append(tok)

    if len(raw_tokens) > 2:
        notes.append("Danbooru 匿名搜索最多 2 个标签，已取前 2 个")

    if not tokens:
        if raw_tokens:
            return ok(
                {"mode": "search", "posts": [], "page": pg, "has_more": False, "note": "；".join(notes)},
                request,
            )
        query_tags = "order:rank rating:g" if safe_only else "order:rank"
        notes.append("今日热门全年龄" if safe_only else "今日热门高赞")
    elif len(tokens) == 1:
        query_tags = f"{tokens[0]} rating:g" if safe_only else f"{tokens[0]} order:score"
    else:
        query_tags = " ".join(tokens[:2])

    fetch_limit = min(80, max(lim * 3, 60))
    try:
        async with _build_http_client(
            "danbooru", timeout=14.0, headers={"User-Agent": DANBOORU_UA}
        ) as client:
            r = await client.get(
                f"{DANBOORU_BASE}/posts.json",
                params={"tags": query_tags, "page": pg, "limit": fetch_limit},
            )
            r.raise_for_status()
            rows = r.json()
    except Exception as exc:
        raise APIError("DANBOORU_UPSTREAM_ERROR", f"Danbooru 搜索失败: {exc}", 502) from exc

    posts = []
    if isinstance(rows, list):
        for row in rows:
            if safe_only and str(row.get("rating") or "") != "g":
                continue
            item = await run_in_threadpool(format_danbooru_post, row)
            if item:
                posts.append(item)
            if len(posts) > lim:
                break

    raw_len = len(rows) if isinstance(rows, list) else 0
    has_more = (len(posts) > lim) or (raw_len >= fetch_limit)
    posts = posts[:lim]
    return ok(
        {
            "mode": "search",
            "posts": posts,
            "page": pg,
            "has_more": has_more,
            "note": " · ".join(notes),
        },
        request,
    )


@router.get("/danbooru/image")
async def api_danbooru_image_proxy(url: str = "", user=Depends(current_user)):
    try:
        clean_url = validate_proxy_image_url(url, DANBOORU_ALLOWED_HOSTS)
    except ValueError as exc:
        raise APIError("INVALID_IMAGE_SOURCE", str(exc), 400) from exc

    cached = await run_in_threadpool(read_cached_image, "danbooru", clean_url)
    if cached is not None:
        content, ctype = cached
        return Response(
            content=content,
            status_code=200,
            media_type=ctype,
            headers={"Cache-Control": "private, max-age=86400"},
        )

    try:
        async with _build_http_client(
            "danbooru",
            timeout=15.0,
            follow_redirects=False,
            headers={"User-Agent": DANBOORU_UA, "Referer": f"{DANBOORU_BASE}/"},
        ) as client:
            r = await client.get(clean_url)
            if r.status_code != 200:
                raise APIError("UPSTREAM_ERROR", f"上游图片返回 {r.status_code}", 502)
            ctype = r.headers.get("content-type", "image/jpeg").split(";")[0].strip()
            if not ctype.startswith("image/"):
                raise APIError("UPSTREAM_ERROR", "上游响应非图片", 502)
            content = r.content
    except APIError:
        raise
    except Exception as exc:
        raise APIError("UPSTREAM_ERROR", f"代理 Danbooru 图片失败: {exc}", 502) from exc

    await run_in_threadpool(write_cached_image, "danbooru", clean_url, content, ctype)
    return Response(
        content=content,
        status_code=200,
        media_type=ctype,
        headers={"Cache-Control": "private, max-age=86400"},
    )


# ---------------------------------------------------------------------------
# Wildcards Card Library & Preview
# ---------------------------------------------------------------------------


@router.get("/wildcards/types")
def api_wildcards_types(request: Request, user=Depends(current_user)):
    return ok({"types": list_wildcard_types(user["id"])}, request)


@router.post("/wildcards/types")
def api_wildcards_create_type(body: WildcardTypeBody, request: Request, user=Depends(current_user)):
    try:
        created, types = create_wildcard_type(user["id"], body.type)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    return ok({"created": created, "types": types}, request)


@router.post("/wildcards/types/delete")
def api_wildcards_delete_type(body: WildcardTypeBody, request: Request, user=Depends(current_user)):
    try:
        types = delete_wildcard_type(user["id"], body.type)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    except FileNotFoundError as exc:
        raise APIError("NOT_FOUND", str(exc), 404) from exc
    return ok({"types": types}, request)


@router.post("/wildcards/types/reorder")
def api_wildcards_reorder_types(body: WildcardOrderBody, request: Request, user=Depends(current_user)):
    types = save_wildcard_types_order(user["id"], body.types)
    return ok({"types": types}, request)


@router.get("/wildcards/{wtype}/cards")
async def api_wildcards_cards(wtype: str, request: Request, user=Depends(current_user)):
    try:
        cards = await run_in_threadpool(list_wildcard_cards, user["id"], wtype)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    return ok({"type": wtype, "cards": cards}, request)


@router.post("/wildcards/cards")
def api_wildcards_save_card(body: WildcardCardBody, request: Request, user=Depends(current_user)):
    try:
        card = save_wildcard_card(user["id"], body.type, body.name, body.tags)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    return ok({"card": card}, request)


@router.delete("/wildcards/{wtype}/{name}")
def api_wildcards_delete_card(wtype: str, name: str, request: Request, user=Depends(current_user)):
    try:
        delete_wildcard_card(user["id"], wtype, name)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    return ok({"deleted": True}, request)


@router.post("/wildcards/{wtype}/{name}/cover")
async def api_wildcards_upload_cover(
    wtype: str, name: str, file: UploadFile, request: Request, user=Depends(current_user)
):
    content = await file.read()
    if not content:
        raise APIError("VALIDATION_ERROR", "封面图片不能为空", 400)
    if len(content) > 10 * 1024 * 1024:
        raise APIError("PAYLOAD_TOO_LARGE", "封面图片不能超过 10 MB", 413)
    ext = Path(file.filename or "cover.png").suffix.lower()
    if ext not in {".png", ".jpg", ".jpeg", ".webp", ".gif"}:
        ext = ".png"
    try:
        cover_url = await run_in_threadpool(save_wildcard_cover, user["id"], wtype, name, content, ext)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    return ok({"cover_url": cover_url}, request)


@router.post("/wildcards/{wtype}/{name}/cover-from-asset")
def api_wildcards_cover_from_asset(
    wtype: str,
    name: str,
    body: WildcardCoverFromAssetBody,
    request: Request,
    user=Depends(current_user),
    st=Depends(get_store),
):
    asset = own(st, "assets", body.asset_id, user)
    src = asset_path(asset)
    if not src or not src.is_file():
        raise APIError("NOT_FOUND", "所选素材文件不存在", 404)
    ext = src.suffix.lower() if src.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif"} else ".png"
    try:
        cover_url = save_wildcard_cover(user["id"], wtype, name, src.read_bytes(), ext)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    return ok({"cover_url": cover_url}, request)


@router.get("/wildcards/cover/{wtype}/{name}")
def api_wildcards_get_cover(wtype: str, name: str, user=Depends(current_user)):
    try:
        cover = find_wildcard_cover(user["id"], wtype, name)
    except ValueError as exc:
        raise APIError("VALIDATION_ERROR", str(exc), 400) from exc
    if cover is None:
        raise APIError("NOT_FOUND", "封面不存在", 404)
    media_type = mimetypes.guess_type(str(cover))[0] or "image/png"
    return FileResponse(cover, media_type=media_type, headers={"Cache-Control": "private, max-age=3600"})


@router.post("/wildcards/preview")
def api_wildcards_preview(
    body: WildcardPreviewBody, request: Request, user=Depends(current_user), st=Depends(get_store),
):
    expanded, expansions = expand_wildcards_in_text(
        user["id"], body.text, advance_seq=False, sequence=WildcardSequence(st, user["id"]),
    )
    return ok({"expanded": expanded, "expansions": expansions}, request)
