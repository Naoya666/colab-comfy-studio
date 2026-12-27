"""Local stdio MCP Server (`ccs-mcp` / `ccs mcp`) for Colab GPU Studio.

Exposes Colab GPU Studio capabilities over the Model Context Protocol (MCP) for local
clients such as Claude Desktop, Cursor, Codex CLI, AGY CLI, and T3 Code.

Design highlights:
- Strictly separated from `app.gpu.mcp` (which is the outbound Google Colab MCP client).
- Reuses `StudioClient` and `agent_service` so CLI and MCP share one business logic layer.
- Permission profiles (`readonly` / `generate` / `admin`) + toolsets (`generate` / `native` / `onboarding` / `all`).
- Bounded multimodal `ImageContent` previews (WebP/JPEG thumbnails) alongside structured JSON metadata.
- Short-wait defaults with graceful `timed_out` + `resume_hint` responses and MCP progress notifications.
- Permanent secret redaction (never exposes raw `path_code` or tokenized relay URLs).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import anyio
from mcp.server.fastmcp import Context, FastMCP
from mcp.types import CallToolResult, ImageContent, TextContent, ToolAnnotations

from .client import (
    StudioClient,
    StudioClientError,
    load_json_file,
)
from .payload_guard import (
    DEFAULT_MAX_RESPONSE_BYTES,
    dumps_compact,
    enforce_response_budget,
    resolve_max_response_bytes,
)
from .service import (
    ACTIVE_JOB_STATES,
    ACTIVE_MODEL_STATES,
    add_single_model_item,
    api_graph_to_canvas,
    build_native_prep_payload,
    coerce_int_seed,
    extract_prefs_patch_keys,
    get_studio_status,
    gpu_spec,
    inspect_models_with_dedupe,
    list_accounts_data,
    list_models_data,
    list_native_workflow_fingerprints,
    load_workflow_input,
    make_preview_thumbnail,
    normalize_allocation_channel,
    prepare_and_submit_native_create,
    redact_api_access,
    resolve_connection,
    submit_image_reverse_job,
    summarize_create_schema,
    summarize_gallery_page,
    summarize_hf_files_result,
    summarize_job_detail,
    summarize_job_row,
    summarize_model_ingest_item,
    summarize_models_wait_output,
    summarize_native_api_check,
    summarize_native_api_template,
    summarize_native_history,
    summarize_native_plugins,
    summarize_native_presets,
    summarize_native_queue,
    summarize_native_status,
    summarize_workflow_prefs,
    summarize_workspace_overview,
)

PROFILE_LEVELS: dict[str, int] = {"readonly": 0, "generate": 1, "admin": 2}
ALL_TOOLSETS: tuple[str, ...] = ("generate", "native", "onboarding")
DEFAULT_PROFILE = "generate"
DEFAULT_TOOLSETS = ("generate",)
DEFAULT_IMAGE_MAX_DIM = 1024
DEFAULT_WAIT_SECONDS = 90.0
DEFAULT_LONG_WAIT_SECONDS = 180.0
DEFAULT_MAX_WAIT_SECONDS = 300.0
MAX_INLINE_IMAGES = 4

_RO_LOCAL = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=False)
_RO_EXTERNAL = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True, openWorldHint=True)
_MUTATE_CLOUD = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=True)
_MUTATE_SAFE = ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False, openWorldHint=False)
_MUTATE_DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False)
_MUTATE_CLOUD_DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=True)
_DESTRUCTIVE = ToolAnnotations(readOnlyHint=False, destructiveHint=True, idempotentHint=False, openWorldHint=False)
_DESTRUCTIVE_IDEMPOTENT = ToolAnnotations(
    readOnlyHint=False, destructiveHint=True, idempotentHint=True, openWorldHint=False
)


def parse_profile(raw: str | None) -> str:
    val = (raw or os.getenv("STUDIO_MCP_PROFILE") or DEFAULT_PROFILE).strip().lower()
    if val not in PROFILE_LEVELS:
        raise ValueError(f"Unsupported STUDIO_MCP_PROFILE={val!r}; expected one of {sorted(PROFILE_LEVELS)}")
    return val


def parse_toolsets(raw: str | Iterable[str] | None) -> frozenset[str]:
    if raw is None:
        raw = os.getenv("STUDIO_MCP_TOOLSETS") or ",".join(DEFAULT_TOOLSETS)
    if isinstance(raw, str):
        tokens = [part.strip().lower() for part in raw.split(",") if part.strip()]
    else:
        tokens = [str(part).strip().lower() for part in raw if str(part).strip()]
    if not tokens:
        return frozenset(DEFAULT_TOOLSETS)
    out: set[str] = set()
    for tok in tokens:
        if tok == "all":
            out.update(ALL_TOOLSETS)
        elif tok in ALL_TOOLSETS:
            out.add(tok)
        else:
            raise ValueError(f"Unsupported toolset {tok!r}; expected 'all' or subset of {ALL_TOOLSETS}")
    return frozenset(out)


def _pretty_json_enabled() -> bool:
    return os.getenv("STUDIO_MCP_PRETTY_JSON", "").strip().lower() in {"1", "true", "yes"}


def _ok(
    data: dict[str, Any],
    images: list[tuple[bytes, str]] | None = None,
    *,
    tool_name: str = "tool",
    max_response_bytes: int | None = None,
    spill_dir: Path | None = None,
) -> CallToolResult:
    pretty = _pretty_json_enabled()
    guarded = enforce_response_budget(
        data,
        max_bytes=max_response_bytes,
        tool_name=tool_name,
        pretty=pretty,
        spill_dir=spill_dir,
    )
    content: list[TextContent | ImageContent] = [
        TextContent(type="text", text=dumps_compact(guarded, pretty=pretty))
    ]
    for img_bytes, mime in images or []:
        content.append(
            ImageContent(
                type="image",
                data=base64.b64encode(img_bytes).decode("ascii"),
                mimeType=mime,
            )
        )
    return CallToolResult(content=content, structuredContent=guarded, isError=False)


def _format_err(
    exc: Exception,
    *,
    max_response_bytes: int | None = None,
    spill_dir: Path | None = None,
) -> CallToolResult:
    if isinstance(exc, StudioClientError):
        payload: dict[str, Any] = {"ok": False, **exc.to_dict()}
    else:
        payload = {"ok": False, "error": str(exc), "code": "MCP_TOOL_ERROR"}
    pretty = _pretty_json_enabled()
    guarded = enforce_response_budget(
        payload,
        max_bytes=max_response_bytes,
        tool_name="error",
        pretty=pretty,
        spill_dir=spill_dir,
    )
    return CallToolResult(
        content=[TextContent(type="text", text=dumps_compact(guarded, pretty=pretty))],
        structuredContent=guarded,
        isError=True,
    )


_err = _format_err


def _resolve_max_wait_seconds(max_wait_seconds: float | None = None) -> float:
    raw = max_wait_seconds
    if raw is None:
        env_raw = os.getenv("STUDIO_MCP_MAX_WAIT_SECONDS", "").strip()
        if env_raw:
            try:
                raw = float(env_raw)
            except ValueError:
                raw = DEFAULT_MAX_WAIT_SECONDS
        else:
            raw = DEFAULT_MAX_WAIT_SECONDS
    return max(5.0, min(float(raw), 600.0))


def _clamp_wait(
    wait_seconds: float | None,
    default: float = DEFAULT_WAIT_SECONDS,
    *,
    max_wait: float | None = None,
) -> float:
    ceiling = _resolve_max_wait_seconds(max_wait)
    val = default if wait_seconds is None else float(wait_seconds)
    return max(1.0, min(val, ceiling))


def _make_progress_callback(ctx: Context | None, label: str) -> Callable[[dict[str, Any]], None] | None:
    """Bridge synchronous StudioClient polling updates to MCP progress/log notifications."""
    if ctx is None:
        return None
    state = {"step": 0, "last_sig": None, "last_ts": 0.0}

    def _cb(info: dict[str, Any]) -> None:
        now = time.monotonic()
        if not isinstance(info, dict):
            info = {"message": str(info)}
        retry_obj = info.get("allocation_retry") if isinstance(info.get("allocation_retry"), dict) else None
        sig = (
            info.get("state"),
            info.get("stage"),
            info.get("ready"),
            info.get("done"),
            info.get("total"),
            info.get("queue_position"),
            retry_obj.get("attempt") if retry_obj else None,
        )
        if sig == state["last_sig"] and (now - state["last_ts"]) < 5.0:
            return
        state["last_sig"] = sig
        state["last_ts"] = now
        state["step"] += 1
        summary_parts = [
            f"{k}={info[k]}"
            for k in ("state", "stage", "ready", "done", "total", "gpu_reported", "queue_position")
            if info.get(k) is not None
        ]
        if retry_obj and retry_obj.get("attempt") is not None:
            summary_parts.append(f"attempt={retry_obj['attempt']}")
            if retry_obj.get("last_error_code"):
                summary_parts.append(f"last_err={retry_obj['last_error_code']}")
        if info.get("message"):
            summary_parts.append(str(info["message"]))
        msg = f"[{label}] " + (" ".join(summary_parts) if summary_parts else "polling")

        async def _notify() -> None:
            try:
                await ctx.report_progress(float(state["step"]), None, msg)
            except Exception:
                pass

        try:
            anyio.from_thread.run(_notify)
        except Exception:
            pass

    return _cb


def _collect_job_outputs(
    client: StudioClient,
    job_id: str,
    *,
    out_dir: str | None = None,
    return_image: str = "thumbnail",
    image_max_dim: int = DEFAULT_IMAGE_MAX_DIM,
) -> tuple[list[dict[str, Any]], list[tuple[bytes, str]]]:
    images: list[tuple[bytes, str]] = []
    if out_dir:
        saved = client.download_job_outputs(job_id, out_dir)
        if return_image == "thumbnail":
            for item in saved:
                if len(images) >= MAX_INLINE_IMAGES:
                    break
                local_path = item.get("local_path")
                if not local_path:
                    continue
                thumb = make_preview_thumbnail(Path(local_path).read_bytes(), max_dim=image_max_dim)
                if thumb is not None:
                    thumb_bytes, mime, meta = thumb
                    item["preview"] = {k: meta[k] for k in ("thumb_width", "thumb_height", "thumb_bytes", "thumb_mime_type")}
                    images.append((thumb_bytes, mime))
        return saved, images

    outputs = client.job_outputs(job_id)
    enriched: list[dict[str, Any]] = []
    for asset in outputs:
        row = dict(asset)
        if return_image == "thumbnail" and len(images) < MAX_INLINE_IMAGES and asset.get("id"):
            try:
                blob, _ = client.download_asset_bytes(str(asset["id"]))
                thumb = make_preview_thumbnail(blob, max_dim=image_max_dim)
                if thumb is not None:
                    thumb_bytes, mime, meta = thumb
                    row.update(meta)
                    images.append((thumb_bytes, mime))
            except StudioClientError:
                pass
        enriched.append(row)
    return enriched, images


def _collect_comfy_outputs_images(
    client: StudioClient,
    result: dict[str, Any],
    *,
    view_path: str,
    return_image: str = "thumbnail",
    image_max_dim: int = DEFAULT_IMAGE_MAX_DIM,
) -> list[tuple[bytes, str]]:
    if return_image != "thumbnail":
        return []
    images: list[tuple[bytes, str]] = []
    for item in result.get("outputs") or []:
        if len(images) >= MAX_INLINE_IMAGES or not isinstance(item, dict):
            break
        blob: bytes | None = None
        local_path = item.get("local_path")
        if local_path and Path(local_path).is_file():
            blob = Path(local_path).read_bytes()
        elif item.get("filename"):
            try:
                blob, _ = client.request_bytes(
                    "GET",
                    view_path,
                    params={
                        "filename": item["filename"],
                        "subfolder": item.get("subfolder", ""),
                        "type": item.get("type", "output"),
                    },
                )
            except StudioClientError:
                blob = None
        if blob is None:
            continue
        thumb = make_preview_thumbnail(blob, max_dim=image_max_dim)
        if thumb is not None:
            thumb_bytes, mime, meta = thumb
            item.update({k: v for k, v in meta.items() if k not in item or k.startswith("thumb_")})
            images.append((thumb_bytes, mime))
    return images


def create_mcp_server(
    *,
    base_url: str | None = None,
    token: str | None = None,
    client: StudioClient | None = None,
    client_factory: Callable[[], StudioClient] | None = None,
    profile: str | None = None,
    toolsets: str | Iterable[str] | None = None,
    image_max_dim: int | None = None,
    default_wait_seconds: float | None = None,
    max_wait_seconds: float | None = None,
    max_response_bytes: int | None = None,
    spill_dir: Path | None = None,
) -> FastMCP:
    """Build and configure the Colab GPU Studio FastMCP server instance."""
    resolved_profile = parse_profile(profile)
    profile_level = PROFILE_LEVELS[resolved_profile]
    active_toolsets = parse_toolsets(toolsets)
    max_dim = int(image_max_dim or os.getenv("STUDIO_MCP_IMAGE_MAX_DIM") or DEFAULT_IMAGE_MAX_DIM)
    effective_max_wait = _resolve_max_wait_seconds(max_wait_seconds)
    effective_max_response_bytes = resolve_max_response_bytes(max_response_bytes)

    def _reply(
        data: dict[str, Any],
        images: list[tuple[bytes, str]] | None = None,
        *,
        tool_name: str = "tool",
    ) -> CallToolResult:
        return _ok(
            data,
            images,
            tool_name=tool_name,
            max_response_bytes=effective_max_response_bytes,
            spill_dir=spill_dir,
        )

    def _err(exc: Exception) -> CallToolResult:
        return _format_err(
            exc,
            max_response_bytes=effective_max_response_bytes,
            spill_dir=spill_dir,
        )

    def _wait_budget(
        wait_seconds: float | None,
        default: float | None = None,
        *,
        long_running: bool = False,
    ) -> float:
        if default is not None:
            fallback = default
        elif default_wait_seconds is not None:
            fallback = float(default_wait_seconds)
        else:
            fallback = DEFAULT_LONG_WAIT_SECONDS if long_running else DEFAULT_WAIT_SECONDS
        return _clamp_wait(
            wait_seconds,
            fallback,
            max_wait=effective_max_wait,
        )

    def _get_client() -> tuple[StudioClient, bool]:
        if client is not None:
            return client, False
        if client_factory is not None:
            return client_factory(), True
        resolved_url, resolved_token = resolve_connection(base_url=base_url, token=token)
        return StudioClient(resolved_url, resolved_token), True

    async def _run(fn: Callable[[StudioClient], Any]) -> Any:
        def _exec() -> Any:
            c, owns = _get_client()
            try:
                return fn(c)
            finally:
                if owns:
                    c.close()

        return await anyio.to_thread.run_sync(_exec)

    instructions = (
        "Colab GPU Studio MCP Server (v2 Native ComfyUI unified architecture). Always run `studio_status` "
        "(and `studio_accounts_list` when selecting accounts) before allocating GPU compute. Prefer reusing warm "
        "instances and using `native_create_schema` + `native_create_run` for daily saved-workflow generation. "
        "If a long-running tool returns `timed_out=True`, NEVER re-submit; resume with `job_status`, "
        "`native_create_run(action='wait', prompt_ids=...)`, `native_wait`, or `models_wait` using the returned ID."
    )
    mcp = FastMCP("colab-gpu-studio", instructions=instructions)

    def _enabled(toolset: str, min_profile: str) -> bool:
        return toolset in active_toolsets and profile_level >= PROFILE_LEVELS[min_profile]

    def _enabled_any(toolset_names: tuple[str, ...], min_profile: str) -> bool:
        return any(ts in active_toolsets for ts in toolset_names) and profile_level >= PROFILE_LEVELS[min_profile]

    # ══════════════════════════════════════════════════════════════════════════
    # TOOLSET: generate (Daily generation, gallery, image reverse, preflight)
    # ══════════════════════════════════════════════════════════════════════════

    if _enabled("generate", "readonly"):

        @mcp.tool(
            name="studio_status",
            description=(
                "Preflight summary: Studio health, real GPU enabled flag, storage, CU usage & fuse guard, "
                "Native ComfyUI readiness & allocation_channel, REST channel quota summary (rest_channels), "
                "and active GPU instances. Always call before booting a GPU."
            ),
            annotations=_RO_LOCAL,
        )
        async def studio_status() -> CallToolResult:
            try:
                return _reply(await _run(get_studio_status), tool_name="studio_status")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="studio_accounts_list",
            description="List sanitized Google Colab/Drive accounts with active instance counts and idle status.",
            annotations=_RO_LOCAL,
        )
        async def studio_accounts_list(
            idle_only: bool = False,
            include_archived: bool = False,
            full: bool = False,
        ) -> CallToolResult:
            try:
                data = await _run(
                    lambda c: list_accounts_data(
                        c, idle_only=idle_only, include_archived=include_archived, full=full
                    )
                )
                return _reply(data, tool_name="studio_accounts_list")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="job_list",
            description="List Studio jobs (native sessions, image reverse, etc.). Compact paginated summary by default.",
            annotations=_RO_LOCAL,
        )
        async def job_list(
            active_only: bool = False,
            include_cleared: bool = False,
            limit: int = 20,
            offset: int = 0,
            full: bool = False,
        ) -> CallToolResult:
            try:
                capped_limit = max(1, min(int(limit), 100))
                safe_offset = max(0, int(offset))

                def _work(c: StudioClient) -> dict[str, Any]:
                    rows = [r for r in c.list_jobs(include_cleared=include_cleared) if isinstance(r, dict)]
                    if active_only:
                        rows = [
                            r
                            for r in rows
                            if str(r.get("state") or "").lower() in ACTIVE_JOB_STATES
                        ]
                    total = len(rows)
                    sliced = rows[safe_offset : safe_offset + capped_limit]
                    has_more = (safe_offset + len(sliced)) < total
                    if not full:
                        sliced = [summarize_job_row(r) for r in sliced]
                    return {
                        "total": total,
                        "returned": len(sliced),
                        "offset": safe_offset,
                        "limit": capped_limit,
                        "has_more": has_more,
                        **({"next_offset": safe_offset + len(sliced)} if has_more else {}),
                        "jobs": sliced,
                    }

                return _reply(await _run(_work), tool_name="job_list")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="job_status",
            description=(
                "Inspect or resume waiting on an existing Studio job (native session or image reverse). "
                "Defaults to compact job detail (summarized allocation_retry/resolved_params/gpu_diagnostics; pass full=True for raw) "
                "and a 180s wait window (capped at 300s). When completed, returns outputs and optional inline ImageContent preview thumbnails."
            ),
            annotations=_RO_LOCAL,
        )
        async def job_status(
            job_id: str,
            wait: bool = False,
            wait_seconds: float | None = None,
            max_attempts: int | None = None,
            include_events: bool = False,
            out_dir: str | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            full: bool = False,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds, long_running=True)
                on_progress = _make_progress_callback(ctx, f"job:{job_id[:8]}") if wait else None

                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
                    timed_out = False
                    if wait:
                        try:
                            job = c.wait_job(
                                job_id,
                                timeout=timeout,
                                max_attempts=max_attempts,
                                on_progress=on_progress,
                            )
                        except StudioClientError as exc:
                            if exc.code in {"WAIT_TIMEOUT", "WAIT_LEASE_TIMEOUT"}:
                                timed_out = True
                                if isinstance(exc.detail, dict) and isinstance(exc.detail.get("job"), dict):
                                    job = exc.detail["job"]
                                elif isinstance(exc.detail, dict):
                                    job = exc.detail
                                else:
                                    job = c.get_job(job_id)
                            else:
                                raise
                    else:
                        job = c.get_job(job_id)

                    outputs: list[dict[str, Any]] = []
                    images: list[tuple[bytes, str]] = []
                    if job.get("state") == "completed" and job.get("job_kind") != "image_reverse":
                        outputs, images = _collect_job_outputs(
                            c,
                            job["id"],
                            out_dir=out_dir,
                            return_image=return_image,
                            image_max_dim=max_dim,
                        )
                    payload: dict[str, Any] = {}
                    if timed_out:
                        ma_part = f", max_attempts={max_attempts}" if max_attempts is not None else ""
                        payload["timed_out"] = True
                        payload["still_running"] = True
                        payload["effective_wait_seconds"] = timeout
                        payload["resume_hint"] = (
                            f"Job is still running; call job_status(job_id={job_id!r}, wait=True{ma_part}) to resume waiting."
                        )
                    payload["outputs"] = outputs
                    payload["job"] = summarize_job_detail(job, include_events=False, full=full)
                    if include_events:
                        payload["events"] = c.job_events(job["id"])
                    return payload, images

                data, imgs = await _run(_work)
                return _reply(data, imgs, tool_name="job_status")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="gallery_search",
            description=(
                "List or search generated works in Studio gallery with true server-side pagination and filters "
                "(keyword, date range start_date/end_date, origin, workflow_key, media_type, favorite, imgbed, subfolder). "
                "Defaults to Native ComfyUI Drive outputs (IDs prefixed with 'native:<file_id>' for asset_get / image_reverse_run / Quick-Create)."
            ),
            annotations=_RO_LOCAL,
        )
        async def gallery_search(
            query: str | None = None,
            limit: int = 20,
            offset: int = 0,
            source: Literal["auto", "native", "legacy"] = "auto",
            media_type: Literal["all", "image", "video"] | None = None,
            favorite: Literal["all", "only", "unfavorited"] | None = None,
            imgbed: Literal["all", "only", "not_uploaded"] | None = None,
            subfolder: str | None = None,
            workflow_key: str | None = None,
            origin: str | None = None,
            start_date: str | None = None,
            end_date: str | None = None,
            refresh: bool = False,
            full: bool = False,
        ) -> CallToolResult:
            try:
                capped_limit = max(1, min(int(limit), 100))
                safe_offset = max(0, int(offset))

                def _work(c: StudioClient) -> dict[str, Any]:
                    page = c.gallery_page(
                        query=query,
                        source=source,
                        limit=capped_limit,
                        offset=safe_offset,
                        refresh=refresh,
                        media_type=media_type,
                        favorite=favorite,
                        imgbed=imgbed,
                        subfolder=subfolder,
                        workflow_key=workflow_key,
                        origin=origin,
                        start_date=start_date,
                        end_date=end_date,
                    )
                    return summarize_gallery_page(page, full=full)

                return _reply(await _run(_work), tool_name="gallery_search")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="asset_get",
            description=(
                "Fetch a Studio asset or Native ComfyUI Drive output by asset_id (supports 'native:<drive_file_id>'). "
                "Returns inline ImageContent preview thumbnail (when image), optionally saves original bytes to out_path, "
                "and when extract_workflow=True extracts embedded ComfyUI API/UI workflow metadata from a Drive PNG."
            ),
            annotations=_RO_LOCAL,
        )
        async def asset_get(
            asset_id: str,
            out_path: str | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            extract_workflow: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
                    if extract_workflow:
                        wf_res = c.native_output_workflow(asset_id)
                        if out_path and isinstance(wf_res, dict):
                            graph = wf_res.get("api_graph") or wf_res.get("ui_graph") or wf_res.get("workflow")
                            if isinstance(graph, dict):
                                dest = Path(out_path)
                                dest.parent.mkdir(parents=True, exist_ok=True)
                                dest.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                                return (
                                    {
                                        "asset_id": asset_id,
                                        **{k: v for k, v in wf_res.items() if k not in {"api_graph", "ui_graph", "workflow"}},
                                        "saved_to": str(dest.resolve()),
                                    },
                                    [],
                                )
                        return {"asset_id": asset_id, **(wf_res if isinstance(wf_res, dict) else {"workflow": wf_res})}, []

                    blob, content_type = c.download_asset_bytes(asset_id)
                    saved_to = None
                    if out_path:
                        dest = Path(out_path)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(blob)
                        saved_to = str(dest.resolve())
                    info: dict[str, Any] = {
                        "asset_id": asset_id,
                        "content_type": content_type,
                        "bytes": len(blob),
                        **({"saved_to": saved_to} if saved_to else {}),
                    }
                    images: list[tuple[bytes, str]] = []
                    if return_image == "thumbnail":
                        thumb = make_preview_thumbnail(blob, max_dim=max_dim)
                        if thumb is not None:
                            thumb_bytes, mime, meta = thumb
                            info.update(meta)
                            images.append((thumb_bytes, mime))
                    return info, images

                data, imgs = await _run(_work)
                return _reply(data, imgs, tool_name="asset_get")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="image_reverse_catalog",
            description=(
                "List available image reverse / prompt extraction models (WD14 taggers, LLM Vision API, Colab VLMs), "
                "output styles, eligible compute specs, and Hugging Face Space / LLM Vision provider settings."
            ),
            annotations=_RO_LOCAL,
        )
        async def image_reverse_catalog(
            provider: Literal["hf_space", "llm_api", "colab", "mock"] = "hf_space",
            account_id: str | None = None,
            account_selection_strategy: Literal["smart", "round_robin", "max_balance", "idle_first"] | None = None,
        ) -> CallToolResult:
            try:
                data = await _run(
                    lambda c: c.reverse_catalog(
                        provider=provider,
                        account_id=account_id,
                        account_selection_strategy=account_selection_strategy,
                    )
                )
                return _reply(data, tool_name="image_reverse_catalog")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="instance_list",
            description="List active GPU instances (set include_all=True for deleted history; paginated).",
            annotations=_RO_LOCAL,
        )
        async def instance_list(
            include_all: bool = False,
            limit: int = 20,
            offset: int = 0,
        ) -> CallToolResult:
            try:
                capped_limit = max(1, min(int(limit), 100))
                safe_offset = max(0, int(offset))

                def _work(c: StudioClient) -> dict[str, Any]:
                    rows = [r for r in c.list_instances() if isinstance(r, dict)]
                    if not include_all:
                        rows = [
                            r
                            for r in rows
                            if not r.get("runtime_deleted") and r.get("state") != "deleted"
                        ]
                    total = len(rows)
                    sliced = rows[safe_offset : safe_offset + capped_limit]
                    has_more = (safe_offset + len(sliced)) < total
                    return {
                        "total": total,
                        "returned": len(sliced),
                        "offset": safe_offset,
                        "limit": capped_limit,
                        "has_more": has_more,
                        **({"next_offset": safe_offset + len(sliced)} if has_more else {}),
                        "instances": sliced,
                    }

                return _reply(await _run(_work), tool_name="instance_list")
            except Exception as exc:
                return _err(exc)

    if _enabled("generate", "generate"):

        @mcp.tool(
            name="job_cancel",
            description="Cancel a queued or running Studio job by job_id.",
            annotations=_DESTRUCTIVE_IDEMPOTENT,
        )
        async def job_cancel(job_id: str) -> CallToolResult:
            try:
                return _reply(await _run(lambda c: c.cancel_job(job_id)), tool_name="job_cancel")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="image_reverse_run",
            description=(
                "Extract prompt/tags from an image (local file_path, Studio asset_id / 'native:<file_id>', or image url). "
                "Defaults to free cloud Hugging Face Space WD14 tagger (provider='hf_space'); also supports "
                "provider='llm_api' (configured LLM Vision API; auto-selects model_key='llm-api-vision' and accepts "
                "optional llm_provider_id / llm_preset_id), provider='colab' (VLM/WD14 on Colab GPU), or provider='mock'. "
                "Also returns any embedded A1111/ComfyUI metadata detected during staging."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def image_reverse_run(
            file_path: str | None = None,
            asset_id: str | None = None,
            url: str | None = None,
            model_key: str | None = None,
            tag_model_key: str | None = None,
            provider: Literal["hf_space", "llm_api", "colab", "mock"] = "hf_space",
            output_style: str = "danbooru_tags",
            target_mode: Literal["create_new", "reuse_instance", "hf_space", "llm_api"] | None = None,
            target_instance_id: str | None = None,
            gpu: str | None = None,
            account_id: str | None = None,
            account_selection_strategy: Literal["smart", "round_robin", "max_balance", "idle_first"] | None = None,
            llm_provider_id: str | None = None,
            llm_preset_id: str | None = None,
            extra_instruction: str = "",
            wd14_general_threshold: float | None = None,
            wd14_character_threshold: float | None = None,
            wd14_general_mcut: bool | None = None,
            wd14_character_mcut: bool | None = None,
            wd14_keep_rating: bool | None = None,
            wd14_replace_underscores: bool | None = None,
            idempotency_key: str | None = None,
            wait: bool = True,
            wait_seconds: float | None = None,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds)

                def _work(c: StudioClient) -> dict[str, Any]:
                    submitted = submit_image_reverse_job(
                        c,
                        file_path=file_path,
                        asset_id=asset_id,
                        url=url,
                        model_key=model_key,
                        tag_model_key=tag_model_key,
                        provider=provider,
                        output_style=output_style,
                        target_mode=target_mode,
                        target_instance_id=target_instance_id,
                        gpu=gpu,
                        account_id=account_id,
                        account_selection_strategy=account_selection_strategy,
                        llm_provider_id=llm_provider_id,
                        llm_preset_id=llm_preset_id,
                        extra_instruction=extra_instruction,
                        wd14_general_threshold=wd14_general_threshold,
                        wd14_character_threshold=wd14_character_threshold,
                        wd14_general_mcut=wd14_general_mcut,
                        wd14_character_mcut=wd14_character_mcut,
                        wd14_keep_rating=wd14_keep_rating,
                        wd14_replace_underscores=wd14_replace_underscores,
                        idempotency_key=idempotency_key,
                    )
                    job = submitted["job"]
                    if not wait:
                        return submitted
                    on_progress = _make_progress_callback(ctx, f"reverse:{str(job['id'])[:8]}")
                    try:
                        final_job = c.wait_job(job["id"], timeout=timeout, on_progress=on_progress)
                        return {"staged": submitted["staged"], "job": summarize_job_detail(final_job)}
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            latest = exc.detail if isinstance(exc.detail, dict) else job
                            return {
                                "timed_out": True,
                                "still_running": True,
                                "effective_wait_seconds": timeout,
                                "resume_hint": (
                                    f"Reverse job is still running; call job_status(job_id={job['id']!r}, wait=True)."
                                ),
                                "staged": submitted["staged"],
                                "job": summarize_job_detail(latest),
                            }
                        raise

                return _reply(await _run(_work), tool_name="image_reverse_run")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="gallery_manage",
            description=(
                "Manage Native ComfyUI Drive gallery outputs: action='favorite' (pass asset_id & favorite=True/False), "
                "'import_reference' (import native:<file_id> as Studio reference asset), "
                "'delete' (admin only: move native:<file_id> to Drive trash), or "
                "'backfill_attribution' (admin only: scan historical Drive PNGs to backfill workflow attributions & missing covers)."
            ),
            annotations=_MUTATE_DESTRUCTIVE,
        )
        async def gallery_manage(
            action: Literal["favorite", "import_reference", "delete", "backfill_attribution"],
            asset_id: str | None = None,
            favorite: bool = True,
            max_scan: int = 300,
            force_rescan: bool = False,
            only_missing_covers: bool = False,
            refresh: bool = False,
        ) -> CallToolResult:
            try:
                if action in {"delete", "backfill_attribution"} and profile_level < PROFILE_LEVELS["admin"]:
                    raise StudioClientError(
                        f"gallery_manage(action={action!r}) 需要 admin 权限档位",
                        code="PROFILE_FORBIDDEN",
                    )

                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "backfill_attribution":
                        return c.native_outputs_backfill_attribution(
                            max_scan=max_scan,
                            force_rescan=force_rescan,
                            only_missing_covers=only_missing_covers,
                            refresh=refresh,
                        )
                    if not asset_id:
                        raise StudioClientError(f"{action} 操作需要提供 asset_id（例如 native:<file_id>）", code="CLI_INPUT")
                    if action == "favorite":
                        return c.native_output_favorite(asset_id, favorite=favorite)
                    if action == "import_reference":
                        return c.native_output_import_reference(asset_id)
                    return c.native_output_delete(asset_id)

                return _reply(await _run(_work), tool_name="gallery_manage")
            except Exception as exc:
                return _err(exc)

    if _enabled("generate", "admin"):

        @mcp.tool(
            name="instance_manage",
            description="Manage a GPU instance: action='stop' releases the Colab GPU runtime.",
            annotations=_DESTRUCTIVE,
        )
        async def instance_manage(
            instance_id: str,
            action: Literal["stop"] = "stop",
            idempotency_key: str | None = None,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    return c.stop_instance(instance_id, idempotency_key=idempotency_key)

                return _reply(await _run(_work), tool_name="instance_manage")
            except Exception as exc:
                return _err(exc)

    # ══════════════════════════════════════════════════════════════════════════
    # SHARED DAILY NATIVE CORE (available in both `generate` and `native` toolsets)
    # ══════════════════════════════════════════════════════════════════════════

    if _enabled_any(("generate", "native"), "readonly"):

        @mcp.tool(
            name="native_status",
            description=(
                "Get Native ComfyUI session status including allocation_channel and rest_quota_summary "
                "(compact by default; collapses succeeded allocation_retry history), "
                "optionally including VRAM/RAM telemetry, full lifecycle events, or blocking with wait_until_ready=True "
                "when a startup/restart is already in progress (returns immediately if idle; never allocates a new GPU)."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_status(
            include_telemetry: bool = False,
            refresh_telemetry: bool = False,
            include_events: bool = False,
            wait_until_ready: bool = False,
            wait_seconds: float | None = None,
            full: bool = False,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds, long_running=True) if wait_until_ready else 0.0
                on_progress = _make_progress_callback(ctx, "native-wait-ready") if wait_until_ready else None

                def _work(c: StudioClient) -> dict[str, Any]:
                    if wait_until_ready:
                        try:
                            raw_st = c.wait_native_ready(
                                timeout=timeout,
                                on_progress=on_progress,
                                return_if_idle=True,
                            )
                        except StudioClientError as exc:
                            if exc.code == "WAIT_TIMEOUT":
                                detail = exc.detail if isinstance(exc.detail, dict) else {}
                                compact_detail = summarize_native_status(
                                    detail, include_events=include_events, full=full
                                )
                                return {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "ready": False,
                                    "state": detail.get("state"),
                                    "stage": detail.get("stage"),
                                    "resume_hint": (
                                        "Native ComfyUI is still booting; call native_status(wait_until_ready=True) "
                                        "to keep waiting instead of calling native_start again."
                                    ),
                                    "status": compact_detail,
                                }
                            raise
                        st = summarize_native_status(raw_st, include_events=include_events, full=full)
                        if isinstance(st, dict) and not st.get("ready"):
                            st = {
                                **st,
                                "waited": False,
                                "note": "No active Native ComfyUI startup in progress; call native_start to launch a session.",
                            }
                    else:
                        st = summarize_native_status(c.native_status(), include_events=include_events, full=full)
                    if include_telemetry:
                        return {"status": st, "telemetry": c.native_telemetry(refresh=refresh_telemetry)}
                    return st if isinstance(st, dict) else {"status": st}

                return _reply(await _run(_work), tool_name="native_status")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_workflows_read",
            description=(
                "Read saved Native ComfyUI workflows (works both online and offline via Drive cache): "
                "action='list' (paginated list with query/offline), 'pull' (download/read workflow JSON by name), "
                "'fingerprint' (model/LoRA recipe fingerprints & comparison), 'presets' (15 built-in zero-plugin presets), "
                "'overview' (offline Drive workspace overview), 'export_tavern' (export SillyTavern placeholder template), "
                "or 'fetch_url' (fetch & inspect a remote HTTPS workflow JSON/PNG URL)."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_workflows_read(
            action: Literal["list", "pull", "fingerprint", "presets", "overview", "export_tavern", "fetch_url"] = "list",
            name: str | None = None,
            source: Literal["comfy", "warmup"] = "comfy",
            url: str | None = None,
            offline: bool = False,
            account_id: str | None = None,
            refresh: bool = False,
            include_fixed_prompts: bool = True,
            include_nl: bool = False,
            prompt_placeholder: str | None = None,
            out_path: str | None = None,
            compare_path: str | None = None,
            compare_workflow: dict[str, Any] | None = None,
            query: str | None = None,
            limit: int = 30,
            offset: int = 0,
            full: bool = False,
        ) -> CallToolResult:
            try:
                capped_limit = max(1, min(int(limit), 200))
                safe_offset = max(0, int(offset))

                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "presets":
                        return summarize_native_presets(c.native_presets_list(account_id=account_id), full=full)
                    if action == "overview":
                        return summarize_workspace_overview(
                            c.native_workspace_overview(refresh=refresh, account_id=account_id),
                            full=full,
                        )
                    if action == "fetch_url":
                        if not url:
                            raise StudioClientError("fetch_url 操作需要提供 url", code="CLI_INPUT")
                        res = c.native_workflow_fetch_url(url)
                        if out_path and isinstance(res, dict) and isinstance(res.get("workflow"), dict):
                            dest = Path(out_path)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_text(json.dumps(res["workflow"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                            return {
                                **{k: v for k, v in res.items() if k not in {"workflow", "ui_graph", "api_graph", "preview_data_url"}},
                                "saved_to": str(dest.resolve()),
                            }
                        return {k: v for k, v in res.items() if k != "preview_data_url"} if isinstance(res, dict) else {"result": res}
                    if action == "export_tavern":
                        if not name:
                            raise StudioClientError("export_tavern 操作需要提供 name（例如 demo.json）", code="CLI_INPUT")
                        res = c.native_workflow_export_tavern(
                            name,
                            source=source,
                            include_fixed_prompts=include_fixed_prompts,
                            include_nl=include_nl,
                            prompt_placeholder=prompt_placeholder,
                            account_id=account_id,
                        )
                        if out_path and isinstance(res, dict) and isinstance(res.get("template"), dict):
                            dest = Path(out_path)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_text(json.dumps(res["template"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                            return {**{k: v for k, v in res.items() if k != "template"}, "saved_to": str(dest.resolve())}
                        return res
                    if action == "list":
                        raw = c.native_workflows_list(refresh=refresh, offline=offline, account_id=account_id)
                        if not isinstance(raw, dict):
                            return {"workflows": raw}
                        if isinstance(raw.get("workflows"), list):
                            wf_rows = [w for w in raw["workflows"] if isinstance(w, dict)]
                            q = (query or "").strip().lower()
                            if q:
                                wf_rows = [
                                    w
                                    for w in wf_rows
                                    if q in str(w.get("path") or w.get("name") or "").lower()
                                    or q in str(w.get("display_name") or "").lower()
                                    or q in str(w.get("category") or "").lower()
                                ]
                            total = len(wf_rows)
                            sliced = wf_rows[safe_offset : safe_offset + capped_limit]
                            has_more = (safe_offset + len(sliced)) < total
                            if not full:
                                sliced = [
                                    {
                                        k: w[k]
                                        for k in (
                                            "source",
                                            "path",
                                            "name",
                                            "display_name",
                                            "category",
                                            "bound_api_path",
                                            "preset_id",
                                            "favorite",
                                            "node_count",
                                            "size",
                                            "updated_at",
                                            "modified_at",
                                        )
                                        if k in w and w[k] is not None
                                    }
                                    for w in sliced
                                ]
                            out_list: dict[str, Any] = {
                                "total": total,
                                "returned": len(sliced),
                                "offset": safe_offset,
                                "limit": capped_limit,
                                "has_more": has_more,
                                **({"next_offset": safe_offset + len(sliced)} if has_more else {}),
                                **({"via": raw["via"]} if raw.get("via") else {}),
                                "workflows": sliced,
                            }
                            for extra_k in ("categories", "drive_account_id"):
                                if extra_k in raw:
                                    out_list[extra_k] = raw[extra_k]
                            return out_list
                        return raw
                    if action == "fingerprint":
                        return list_native_workflow_fingerprints(
                            c,
                            refresh=refresh,
                            compare_path=compare_path,
                            compare_workflow=compare_workflow,
                            query=query,
                            limit=capped_limit,
                            offset=safe_offset,
                            full=full,
                        )
                    if not name:
                        raise StudioClientError("pull 操作需要提供 name（例如 demo.json）", code="CLI_INPUT")
                    raw_bytes, meta = c.native_workflows_pull(name, source=source, account_id=account_id)
                    if out_path:
                        dest = Path(out_path)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(raw_bytes)
                        return {**meta, "saved_to": str(dest.resolve())}
                    try:
                        parsed: Any = json.loads(raw_bytes.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError):
                        parsed = raw_bytes.decode("utf-8", errors="replace")
                    return {**meta, "workflow": parsed}

                return _reply(await _run(_work), tool_name="native_workflows_read")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_create_schema",
            description=(
                "Inspect the structured Native Quick-Create form schema for a saved Drive workflow "
                "(prompts, size/aspect, samplers, seeds, LoRAs, image/mask fields, fixed_prompts, and saved presets). "
                "Works offline from cached schema/API bindings. Compact by default (pass full=True for raw available_inputs)."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_create_schema(
            path: str,
            source: Literal["comfy", "warmup"] = "comfy",
            account_id: str | None = None,
            full: bool = False,
        ) -> CallToolResult:
            try:
                data = await _run(
                    lambda c: summarize_create_schema(
                        c.native_create_schema(path, source=source, account_id=account_id),
                        full=full,
                    )
                )
                return _reply(data, tool_name="native_create_schema")
            except Exception as exc:
                return _err(exc)

    if _enabled_any(("generate", "native"), "generate"):

        @mcp.tool(
            name="native_start",
            description=(
                "Start a Native ComfyUI Colab GPU session (always uses local SSD model storage + Drive API v3 sync; "
                "legacy storage='drive_mount' is mapped to 'local'). Supports explicit channel='cli' (default, Colab CLI tunnel "
                "with optional GPU pool fallback) or channel='rest' (official Colab REST API: locks requested GPU spec with NO "
                "upgrade/downgrade, never silently switches between CLI and REST — inspect studio_status.rest_channels or "
                "native_status.rest_quota_summary first). Confirm GPU spec and CU budget with user first. "
                "Defaults to 180s wait (capped at 300s); returns timed_out=True + status when still booting."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def native_start(
            gpu: str | None = None,
            channel: Literal["cli", "rest"] = "cli",
            storage: Literal["local", "drive_mount"] | None = None,
            account_id: str | None = None,
            account_selection_strategy: Literal["smart", "round_robin", "max_balance", "idle_first"] | None = None,
            instance_id: str | None = None,
            idle_minutes: int | None = None,
            max_minutes: int | None = None,
            max_attempts: int | None = None,
            idempotency_key: str | None = None,
            wait: bool = True,
            wait_seconds: float | None = None,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds, long_running=True)
                on_progress = _make_progress_callback(ctx, "native-start") if wait else None
                resolved_channel = normalize_allocation_channel(channel) or "colab_cli"

                def _work(c: StudioClient) -> dict[str, Any]:
                    payload: dict[str, Any] = {"allocation_channel": resolved_channel}
                    if gpu:
                        payload["spec"] = gpu_spec(gpu)
                    if storage:
                        payload["model_storage_mode"] = "local" if storage == "drive_mount" else storage
                    if account_id:
                        payload["account_id"] = account_id
                    if account_selection_strategy:
                        payload["account_selection_strategy"] = account_selection_strategy
                    if instance_id:
                        payload["instance_id"] = instance_id
                    if idle_minutes is not None:
                        payload["retain_idle_minutes"] = idle_minutes
                    if max_minutes is not None:
                        payload["max_runtime_minutes"] = max_minutes
                    if max_attempts is not None:
                        payload["max_allocation_attempts"] = int(max_attempts)
                    started = c.native_start(payload, idempotency_key=idempotency_key)
                    if not wait:
                        return started
                    try:
                        ready = c.wait_native_ready(timeout=timeout, on_progress=on_progress)
                        return {"started": started, "status": summarize_native_status(ready)}
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            return {
                                "timed_out": True,
                                "still_running": True,
                                "effective_wait_seconds": timeout,
                                "resume_hint": (
                                    "Native ComfyUI is still booting; call native_status(wait_until_ready=True) "
                                    "to keep waiting instead of calling native_start again."
                                ),
                                "started": started,
                                "status": summarize_native_status(exc.detail),
                            }
                        raise

                return _reply(await _run(_work), tool_name="native_start")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_create_run",
            description=(
                "Run, poll, resume waiting on, or interrupt Native Quick-Create form generations for a saved Drive workflow "
                "(automatically records workflow output attribution). "
                "action='run' (default): pass path + values dict (field keys from native_create_schema), optional images/videos dicts "
                "mapping field_key -> local file path or 'native:<file_id>'/asset_id (auto-uploaded), batch_count (1-20), "
                "randomize_seed, and prep=True to prepare local SSD models first; returns outputs + inline ImageContent previews. "
                "action='wait' or 'status': pass prompt_ids to inspect or resume waiting without re-submitting. "
                "action='interrupt': stop the currently executing prompt."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def native_create_run(
            action: Literal["run", "status", "wait", "interrupt"] = "run",
            path: str | None = None,
            source: Literal["comfy", "warmup"] = "comfy",
            values: dict[str, Any] | None = None,
            images: dict[str, str] | None = None,
            videos: dict[str, str] | None = None,
            batch_count: int = 1,
            randomize_seed: bool = False,
            account_id: str | None = None,
            prep: bool = False,
            prep_timeout: float = 300.0,
            prompt_ids: list[str] | None = None,
            wait: bool = True,
            wait_seconds: float | None = None,
            out_dir: str | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds)

                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
                    if action == "interrupt":
                        return c.native_create_interrupt(), []
                    if action == "status":
                        if not prompt_ids:
                            raise StudioClientError("status 操作需要提供 prompt_ids", code="CLI_INPUT")
                        return c.native_create_status(prompt_ids), []
                    if action == "wait":
                        if not prompt_ids:
                            raise StudioClientError("wait 操作需要提供 prompt_ids", code="CLI_INPUT")
                        on_progress = _make_progress_callback(ctx, "native-create-wait")
                        try:
                            res = c.native_create_wait(
                                prompt_ids, out_dir=out_dir, timeout=timeout, on_progress=on_progress
                            )
                        except StudioClientError as exc:
                            if exc.code == "WAIT_TIMEOUT":
                                return (
                                    {
                                        "timed_out": True,
                                        "still_running": True,
                                        "effective_wait_seconds": timeout,
                                        "prompt_ids": list(prompt_ids),
                                        "resume_hint": (
                                            f"Quick-Create prompts are still running; DO NOT re-submit. "
                                            f"Call native_create_run(action='wait', prompt_ids={list(prompt_ids)!r}) to resume."
                                        ),
                                        "latest": exc.detail,
                                    },
                                    [],
                                )
                            raise
                        imgs = (
                            _collect_comfy_outputs_images(
                                c,
                                res,
                                view_path="/api/gpu/native/create/view",
                                return_image=return_image,
                                image_max_dim=max_dim,
                            )
                            if res.get("status") != "error"
                            else []
                        )
                        return res, imgs

                    if not path:
                        raise StudioClientError("run 操作需要提供 path（例如 demo.json）", code="CLI_INPUT")
                    prep_budget = _wait_budget(prep_timeout, long_running=True)
                    try:
                        sub_res = prepare_and_submit_native_create(
                            c,
                            path=path,
                            source=source,
                            values=values,
                            images=images,
                            videos=videos,
                            batch_count=batch_count,
                            randomize_seed=randomize_seed,
                            account_id=account_id,
                            prep=prep,
                            prep_timeout=prep_budget,
                            on_prep_progress=_make_progress_callback(ctx, "native-create-prep"),
                        )
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            return (
                                {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": prep_budget,
                                    "stage": "prep",
                                    "resume_hint": "Model preparation is still running; check native_status() or call native_prep(prep_id='latest', wait=True).",
                                    "latest": exc.detail,
                                },
                                [],
                            )
                        raise
                    pids = sub_res["prompt_ids"]
                    if not wait:
                        return sub_res, []
                    on_progress = _make_progress_callback(ctx, f"create:{pids[0][:8]}")
                    try:
                        waited = c.native_create_wait(
                            pids, out_dir=out_dir, timeout=timeout, on_progress=on_progress
                        )
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            return (
                                {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "prompt_ids": pids,
                                    "resume_hint": (
                                        f"Quick-Create prompts are still running; DO NOT re-submit. "
                                        f"Call native_create_run(action='wait', prompt_ids={pids!r}) to resume."
                                    ),
                                    **{k: v for k, v in sub_res.items() if k in {"uploaded_images", "uploaded_videos", "prep"}},
                                },
                                [],
                            )
                        raise
                    imgs = (
                        _collect_comfy_outputs_images(
                            c,
                            waited,
                            view_path="/api/gpu/native/create/view",
                            return_image=return_image,
                            image_max_dim=max_dim,
                        )
                        if waited.get("status") != "error"
                        else []
                    )
                    merged = {**waited, **{k: v for k, v in sub_res.items() if k in {"uploaded_images", "uploaded_videos", "prep"}}}
                    return merged, imgs

                data, imgs = await _run(_work)
                return _reply(data, imgs, tool_name="native_create_run")
            except Exception as exc:
                return _err(exc)

    # ══════════════════════════════════════════════════════════════════════════
    # TOOLSET: native (Deep ComfyUI execution, diagnostics & workspace management)
    # ══════════════════════════════════════════════════════════════════════════

    if _enabled("native", "readonly"):

        @mcp.tool(
            name="native_diagnose",
            description=(
                "Inspect Native ComfyUI without SSH: action='queue' (running/pending prompt IDs), "
                "'logs' (tail runtime logs), 'plugins' (persisted + live Manager extensions), "
                "'object_info' (node specs or class names), 'history' (execution history), "
                "'storage' (active local SSD model/cache usage), or 'workspace' (offline Drive workspace overview)."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_diagnose(
            action: Literal["queue", "logs", "plugins", "object_info", "history", "storage", "workspace"],
            tail: int = 200,
            include_live_plugins: bool = True,
            nodes: list[str] | None = None,
            keys_only: bool = False,
            prompt_id: str | None = None,
            max_items: int | None = None,
            refresh: bool = False,
            account_id: str | None = None,
            full: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "queue":
                        return summarize_native_queue(c.native_queue(), full=full)
                    if action == "logs":
                        return c.native_logs(tail=tail)
                    if action == "plugins":
                        return summarize_native_plugins(c.native_plugins(include_live=include_live_plugins), full=full)
                    if action == "storage":
                        return c.native_storage()
                    if action == "workspace":
                        return summarize_workspace_overview(
                            c.native_workspace_overview(refresh=refresh, account_id=account_id),
                            full=full,
                        )
                    if action == "object_info":
                        data = c.native_object_info(nodes=nodes)
                        if keys_only and isinstance(data, dict):
                            return {"node_count": len(data), "nodes": sorted(data.keys())}
                        return data if isinstance(data, dict) else {"object_info": data}
                    effective_max = max_items if (max_items is not None or prompt_id or full) else 10
                    return summarize_native_history(c.native_history(prompt_id, max_items=effective_max), full=full)

                return _reply(await _run(_work), tool_name="native_diagnose")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_api_to_canvas",
            description=(
                "Convert a ComfyUI API prompt JSON into a clean, grouped Native ComfyUI LiteGraph canvas JSON "
                "with semantic stage groups and an optional Note info card. Works offline for official core nodes, "
                "or pass from_native=True / object_info_path for exact live node schemas. Pass out_path to save directly."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_api_to_canvas(
            workflow_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            from_native: bool = False,
            object_info_path: str | None = None,
            object_info: dict[str, Any] | None = None,
            title: str | None = None,
            note_text: str | None = None,
            include_note: bool = True,
            include_groups: bool = True,
            seed_control: Literal["fixed", "randomize", "increment", "decrement"] = "fixed",
            out_path: str | None = None,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    graph = load_workflow_input(workflow_path=workflow_path, workflow=workflow, unwrap_prompt=True)
                    resolved_info: dict[str, Any] | None = None
                    if object_info is not None:
                        resolved_info = object_info
                    elif object_info_path:
                        loaded = load_json_file(object_info_path)
                        resolved_info = loaded if isinstance(loaded, dict) else None
                    elif from_native:
                        used_classes = sorted(
                            {str(n.get("class_type")) for n in graph.values() if isinstance(n, dict) and n.get("class_type")}
                        )
                        fetched = c.native_object_info(nodes=used_classes or None)
                        resolved_info = fetched if isinstance(fetched, dict) else None
                    converted = api_graph_to_canvas(
                        graph,
                        object_info=resolved_info,
                        title=title,
                        note_text=note_text,
                        include_note=include_note,
                        include_groups=include_groups,
                        seed_control=seed_control,
                    )
                    if out_path:
                        dest = Path(out_path)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(
                            json.dumps(converted["canvas"], ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8",
                        )
                        return {"saved_to": str(dest.resolve()), "summary": converted["summary"]}
                    return converted

                return _reply(await _run(_work), tool_name="native_api_to_canvas")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_wait",
            description=(
                "Resume waiting on an existing Native ComfyUI prompt_id and fetch outputs "
                "(with optional inline ImageContent preview thumbnails and/or disk download)."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_wait(
            prompt_id: str,
            wait_seconds: float | None = None,
            out_dir: str | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds)
                on_progress = _make_progress_callback(ctx, f"native:{prompt_id[:8]}")

                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
                    try:
                        res = c.native_wait(prompt_id, out_dir=out_dir, timeout=timeout, on_progress=on_progress)
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            return (
                                {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "prompt_id": prompt_id,
                                    "resume_hint": f"Prompt still running; call native_wait(prompt_id={prompt_id!r}) to resume.",
                                },
                                [],
                            )
                        raise
                    images = (
                        _collect_comfy_outputs_images(
                            c, res, view_path="/comfy/native/view", return_image=return_image, image_max_dim=max_dim
                        )
                        if res.get("status") != "error"
                        else []
                    )
                    return res, images

                data, imgs = await _run(_work)
                return _reply(data, imgs, tool_name="native_wait")
            except Exception as exc:
                return _err(exc)

    if _enabled("native", "admin"):

        @mcp.tool(
            name="native_prep",
            description=(
                "Prepare workflow models onto the Native ComfyUI local SSD, or resume waiting on an existing prep_id. "
                "Pass prep_id to inspect/resume, or pass exactly one of: workflow_path (local JSON), "
                "workflow (inline JSON dict), or ref (e.g. 'comfy:demo.json'). Defaults to 180s wait (capped at 300s)."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def native_prep(
            workflow_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            ref: str | None = None,
            prep_id: str | None = None,
            wait: bool = True,
            wait_seconds: float | None = None,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds, long_running=True)

                def _work(c: StudioClient) -> dict[str, Any]:
                    clean_prep_id = (prep_id or "").strip() or None
                    if clean_prep_id:
                        if any(x is not None and x != "" for x in (workflow_path, workflow, ref)):
                            raise StudioClientError(
                                "提供 prep_id 续等时请勿同时传入 workflow_path / workflow / ref",
                                code="CLI_INPUT",
                            )
                        if not wait:
                            return c.native_prep_status(clean_prep_id)
                        on_progress = _make_progress_callback(ctx, f"native-prep:{clean_prep_id[:8]}")
                        try:
                            final = c.wait_native_prep(clean_prep_id, timeout=timeout, on_progress=on_progress)
                            return {"prep_id": clean_prep_id, "final": final}
                        except StudioClientError as exc:
                            if exc.code == "WAIT_TIMEOUT":
                                return {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "prep_id": clean_prep_id,
                                    "resume_hint": (
                                        f"Model preparation is still running on native SSD; "
                                        f"call native_prep(prep_id={clean_prep_id!r}, wait=True) to resume."
                                    ),
                                    "latest": exc.detail,
                                }
                            raise
                    payload = build_native_prep_payload(workflow_path=workflow_path, workflow=workflow, ref=ref)
                    started = c.native_prep_models(payload)
                    ident = started.get("id") or started.get("job_id")
                    if not wait or not ident:
                        return started
                    on_progress = _make_progress_callback(ctx, f"native-prep:{str(ident)[:8]}")
                    try:
                        final = c.wait_native_prep(str(ident), timeout=timeout, on_progress=on_progress)
                        return {"started": started, "final": final}
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            return {
                                "timed_out": True,
                                "still_running": True,
                                "effective_wait_seconds": timeout,
                                "prep_id": str(ident),
                                "resume_hint": (
                                    f"Model preparation is still running on native SSD; "
                                    f"call native_prep(prep_id={str(ident)!r}, wait=True) to resume."
                                ),
                                "started": started,
                                "latest": exc.detail,
                            }
                        raise

                return _reply(await _run(_work), tool_name="native_prep")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_run",
            description=(
                "Execute a ComfyUI API graph on Native ComfyUI (accepts local workflow_path or inline workflow dict). "
                "Optionally prepares models on local SSD first (prep=True). Returns outputs and inline ImageContent previews."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def native_run(
            workflow_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            prep: bool = False,
            wait: bool = True,
            wait_seconds: float | None = None,
            prep_timeout: float = 300.0,
            out_dir: str | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds)

                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
                    graph = load_workflow_input(workflow_path=workflow_path, workflow=workflow, unwrap_prompt=True)
                    prep_result: dict[str, Any] | None = None
                    if prep:
                        prep_budget = _wait_budget(prep_timeout, long_running=True)
                        prep_id: Any = None
                        try:
                            started_prep = c.native_prep_models({"workflow": graph})
                            prep_id = started_prep.get("id") or started_prep.get("job_id")
                            if prep_id:
                                final_prep = c.wait_native_prep(
                                    str(prep_id),
                                    timeout=prep_budget,
                                    on_progress=_make_progress_callback(ctx, f"native-prep:{str(prep_id)[:8]}"),
                                )
                                prep_result = {"started": started_prep, "final": final_prep}
                                if final_prep.get("state") not in {"ready", "completed"}:
                                    raise StudioClientError(
                                        final_prep.get("message") or f"原生模型预热未就绪：{final_prep.get('state')}",
                                        code="NATIVE_PREP_FAILED",
                                        detail=final_prep,
                                    )
                            else:
                                prep_result = {"started": started_prep}
                        except StudioClientError as exc:
                            if exc.code == "NATIVE_NOT_LOCAL":
                                prep_result = {"skipped": True, "reason": "drive_mount"}
                            elif exc.code == "WAIT_TIMEOUT":
                                pid_str = str(prep_id) if prep_id else None
                                hint = (
                                    f"Model preparation is still running; call native_prep(prep_id={pid_str!r}, wait=True) "
                                    f"and re-run native_run once models are ready."
                                    if pid_str
                                    else (
                                        "Model preparation is still running; check native_status() or call "
                                        "native_prep(wait=True) and re-run native_run once models are ready."
                                    )
                                )
                                return (
                                    {
                                        "timed_out": True,
                                        "still_running": True,
                                        "effective_wait_seconds": prep_budget,
                                        "prep_id": pid_str,
                                        "stage": "prep",
                                        "resume_hint": hint,
                                    },
                                    [],
                                )
                            else:
                                raise

                    submitted = c.native_prompt(graph)
                    prompt_id = submitted.get("prompt_id")
                    if not prompt_id:
                        raise StudioClientError("原生 ComfyUI 未返回 prompt_id", detail=submitted)
                    if not wait:
                        return (
                            {"prompt_id": str(prompt_id), "submitted": submitted, **({"prep": prep_result} if prep_result else {})},
                            [],
                        )
                    on_progress = _make_progress_callback(ctx, f"native-run:{str(prompt_id)[:8]}")
                    try:
                        run_res = c.native_wait(
                            str(prompt_id), out_dir=out_dir, timeout=timeout, on_progress=on_progress
                        )
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            return (
                                {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "prompt_id": str(prompt_id),
                                    "resume_hint": (
                                        f"Native prompt is still running; DO NOT re-submit. "
                                        f"Call native_wait(prompt_id={str(prompt_id)!r}) to resume."
                                    ),
                                    **({"prep": prep_result} if prep_result else {}),
                                },
                                [],
                            )
                        raise
                    images = (
                        _collect_comfy_outputs_images(
                            c, run_res, view_path="/comfy/native/view", return_image=return_image, image_max_dim=max_dim
                        )
                        if run_res.get("status") != "error"
                        else []
                    )
                    if prep_result is not None:
                        run_res = {**run_res, "prep": prep_result}
                    return run_res, images

                data, imgs = await _run(_work)
                return _reply(data, imgs, tool_name="native_run")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_workflow_push",
            description=(
                "Push a workflow JSON (local file_path or inline workflow dict) to Native ComfyUI / Google Drive "
                "(works both online and offline via /workflows/import fallback), verify SHA-256 / JSON readback parity, "
                "and optionally bind a companion API graph (api_file_path / api_workflow) and set category / cover_asset_id / "
                "display_name / metadata in the same call."
            ),
            annotations=_MUTATE_SAFE,
        )
        async def native_workflow_push(
            name: str | None = None,
            file_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            overwrite: bool = False,
            refresh: bool = True,
            via_userdata: bool = False,
            sync_local: bool = False,
            target: Literal["comfy", "warmup"] = "comfy",
            convert_api_to_canvas: bool = False,
            bind_api: bool | None = None,
            api_file_path: str | None = None,
            api_workflow: dict[str, Any] | None = None,
            category: str | None = None,
            cover_asset_id: str | None = None,
            display_name: str | None = None,
            metadata: dict[str, Any] | None = None,
            account_id: str | None = None,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    sync_path: Path | None = None
                    if file_path:
                        src = Path(file_path)
                        if not src.is_file():
                            raise StudioClientError(f"本地工作流文件不存在：{src}", code="FILE_NOT_FOUND")
                        raw_bytes = src.read_bytes()
                        target_name = name or src.name
                        if sync_local:
                            sync_path = src
                    elif workflow is not None:
                        if not name:
                            raise StudioClientError("内联推送工作流时必须提供 name（例如 demo.json）", code="CLI_INPUT")
                        raw_bytes = (json.dumps(workflow, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
                        target_name = name
                    else:
                        raise StudioClientError("请提供 file_path 或 workflow", code="CLI_INPUT")

                    resolved_api = api_workflow
                    if resolved_api is None and api_file_path:
                        resolved_api = load_json_file(api_file_path)
                    resolved_bind_api = True if (bind_api is None and resolved_api is not None) else bind_api
                    merged_meta = dict(metadata or {})
                    if category is not None and "category" not in merged_meta:
                        merged_meta["category"] = category
                    if cover_asset_id is not None and "cover_asset_id" not in merged_meta:
                        merged_meta["cover_asset_id"] = cover_asset_id
                    if display_name is not None and "display_name" not in merged_meta:
                        merged_meta["display_name"] = display_name

                    res = c.native_workflows_push(
                        target_name,
                        raw_bytes,
                        overwrite=overwrite,
                        refresh=refresh,
                        via_userdata=via_userdata,
                        sync_local=sync_path,
                        target=target,
                        convert_api_to_canvas=convert_api_to_canvas,
                        bind_api=resolved_bind_api,
                        api_workflow=resolved_api,
                        metadata=merged_meta or None,
                        account_id=account_id,
                    )
                    if isinstance(res, dict) and isinstance(res.get("workflow"), dict) and isinstance(res["workflow"].get("prefs"), dict):
                        wf_meta = dict(res["workflow"])
                        wf_key = f"{res.get('source') or target}:{res.get('path') or target_name}"
                        wf_meta["prefs"] = summarize_workflow_prefs(wf_meta["prefs"], updated_keys=[wf_key])
                        res = {**res, "workflow": wf_meta}
                    return res

                return _reply(await _run(_work), tool_name="native_workflow_push")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_workflow_manage",
            description=(
                "Manage Native ComfyUI Drive workflows (works online & offline): "
                "action='import' (import local JSON, inline workflow, or HTTPS url with optional auto canvas conversion, API binding & metadata), "
                "'import_preset' (one-click import one of the 15 built-in zero-plugin presets by preset_id), "
                "'bind_api' (bind API graph from file/inline/warmup_path/use_captured/source_asset_id PNG), "
                "'unbind_api' (unbind API graph), 'prefs_get' (compact by default; supports path/query filter or full=True), "
                "'prefs_patch' (accepts prefs_patch={...}, top-level items=[{'source':'comfy','path':'...','category':...,'cover_asset_id':...}], "
                "or single-item shortcut path + category/cover_asset_id/metadata; returns only updated_items by default, pass full=True for full prefs), "
                "'delete_warmup' (delete online warmup API workflow), or 'archive' / 'restore' / 'trash' (workspace workflow actions)."
            ),
            annotations=_MUTATE_CLOUD_DESTRUCTIVE,
        )
        async def native_workflow_manage(
            action: Literal[
                "import",
                "import_preset",
                "bind_api",
                "unbind_api",
                "prefs_get",
                "prefs_patch",
                "delete_warmup",
                "archive",
                "restore",
                "trash",
            ],
            path: str | None = None,
            preset_id: str | None = None,
            file_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            url: str | None = None,
            api_file_path: str | None = None,
            api_workflow: dict[str, Any] | None = None,
            api_path: str | None = None,
            warmup_path: str | None = None,
            use_captured: bool = False,
            source_asset_id: str | None = None,
            cover_asset_id: str | None = None,
            set_cover_if_empty: bool = False,
            delete_warmup_file: bool = False,
            bind_api: bool | None = None,
            convert_api_to_canvas: bool = True,
            overwrite: bool = False,
            target: Literal["comfy", "warmup", "archived"] | None = None,
            category: str | None = None,
            metadata: dict[str, Any] | None = None,
            prefs_patch: dict[str, Any] | None = None,
            items: list[dict[str, Any]] | None = None,
            query: str | None = None,
            full: bool = False,
            account_id: str | None = None,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "import_preset":
                        if not preset_id:
                            raise StudioClientError("import_preset 操作需要提供 preset_id", code="CLI_INPUT")
                        resolved_target = target or "comfy"
                        if resolved_target not in {"comfy", "warmup"}:
                            raise StudioClientError("import_preset 操作的 target 仅支持 comfy 或 warmup", code="CLI_INPUT")
                        return c.native_preset_import(
                            preset_id,
                            path=path,
                            overwrite=overwrite,
                            target=resolved_target,
                            category=category,
                            account_id=account_id,
                        )
                    if action == "import":
                        resolved_target = target or "comfy"
                        if resolved_target not in {"comfy", "warmup"}:
                            raise StudioClientError("import 操作的 target 仅支持 comfy 或 warmup", code="CLI_INPUT")
                        resolved_api = api_workflow
                        if resolved_api is None and api_file_path:
                            resolved_api = load_json_file(api_file_path)
                        resolved_wf = workflow
                        target_path = path
                        if resolved_wf is None and url:
                            fetched = c.native_workflow_fetch_url(url)
                            resolved_wf = fetched.get("workflow")
                            if resolved_api is None and isinstance(fetched.get("api_graph"), dict):
                                resolved_api = fetched["api_graph"]
                            target_path = target_path or str(fetched.get("source_name") or "imported-workflow.json")
                        elif resolved_wf is None and file_path:
                            src = Path(file_path)
                            if not src.is_file():
                                raise StudioClientError(f"本地工作流文件不存在：{src}", code="FILE_NOT_FOUND")
                            resolved_wf = load_json_file(src)
                            target_path = target_path or src.name
                        if not isinstance(resolved_wf, dict) or not target_path:
                            raise StudioClientError("import 操作需要提供 path 以及 workflow / file_path / url 之一", code="CLI_INPUT")
                        meta = dict(metadata or {})
                        if category and "category" not in meta:
                            meta["category"] = category
                        if cover_asset_id and "cover_asset_id" not in meta:
                            meta["cover_asset_id"] = cover_asset_id
                        res = c.native_workflow_import(
                            target_path,
                            resolved_wf,
                            api_workflow=resolved_api,
                            bind_api=True if (bind_api is None and resolved_api is not None) else bind_api,
                            overwrite=overwrite,
                            target=resolved_target,
                            account_id=account_id,
                            metadata=meta or None,
                            convert_api_to_canvas=convert_api_to_canvas,
                        )
                        if not full and isinstance(res, dict) and isinstance(res.get("prefs"), dict):
                            wf_key = f"{res.get('source') or resolved_target}:{res.get('path') or target_path}"
                            res = {**res, "prefs": summarize_workflow_prefs(res["prefs"], updated_keys=[wf_key])}
                        return res
                    if action == "bind_api":
                        if not path:
                            raise StudioClientError("bind_api 操作需要提供 path（画布工作流路径）", code="CLI_INPUT")
                        resolved_api = api_workflow
                        if resolved_api is None and api_file_path:
                            resolved_api = load_json_file(api_file_path)
                        return c.native_workflow_bind_api(
                            path,
                            api_workflow=resolved_api,
                            api_path=api_path,
                            warmup_path=warmup_path,
                            use_captured=use_captured,
                            source_asset_id=source_asset_id,
                            cover_asset_id=cover_asset_id,
                            set_cover_if_empty=set_cover_if_empty,
                            account_id=account_id,
                        )
                    if action == "unbind_api":
                        if not path:
                            raise StudioClientError("unbind_api 操作需要提供 path", code="CLI_INPUT")
                        return c.native_workflow_unbind_api(
                            path,
                            delete_warmup_file=delete_warmup_file,
                            account_id=account_id,
                        )
                    if action == "prefs_get":
                        return summarize_workflow_prefs(
                            c.native_workflow_prefs_get(account_id=account_id),
                            full=full,
                            path=path,
                            query=query,
                        )
                    if action == "prefs_patch":
                        default_src = target if target in {"comfy", "warmup"} else "comfy"
                        patch_payload: dict[str, Any] = {}
                        if isinstance(prefs_patch, dict):
                            patch_payload = dict(prefs_patch)
                        if items:
                            norm_items: list[dict[str, Any]] = []
                            for row in items:
                                if not isinstance(row, dict):
                                    raise StudioClientError("items 中的每一项必须为对象", code="CLI_INPUT")
                                norm_row = dict(row)
                                if not norm_row.get("source"):
                                    norm_row["source"] = default_src
                                norm_items.append(norm_row)
                            if "items" not in patch_payload:
                                patch_payload["items"] = norm_items
                        elif not patch_payload and path:
                            shortcut_item: dict[str, Any] = {"source": default_src, "path": path}
                            if isinstance(metadata, dict):
                                for mk in (
                                    "category",
                                    "hidden",
                                    "favorite",
                                    "display_name",
                                    "description",
                                    "cover_asset_id",
                                    "llm_prompt_notes",
                                    "preset_id",
                                    "form_fields",
                                ):
                                    if mk in metadata:
                                        shortcut_item[mk] = metadata[mk]
                            if category is not None:
                                shortcut_item["category"] = category
                            if cover_asset_id is not None:
                                shortcut_item["cover_asset_id"] = cover_asset_id
                            if len(shortcut_item) > 2:
                                patch_payload["items"] = [shortcut_item]
                        if not patch_payload:
                            raise StudioClientError(
                                "prefs_patch 操作需要提供 prefs_patch 对象、顶层 items 数组，或 path + category/cover_asset_id/metadata",
                                code="CLI_INPUT",
                            )
                        if account_id and not patch_payload.get("account_id"):
                            patch_payload["account_id"] = account_id
                        updated = c.native_workflow_prefs_patch(patch_payload)
                        return summarize_workflow_prefs(
                            updated,
                            full=full,
                            updated_keys=extract_prefs_patch_keys(patch_payload),
                        )
                    if action == "delete_warmup":
                        if not path:
                            raise StudioClientError("delete_warmup 操作需要提供 path", code="CLI_INPUT")
                        return c.native_workflow_delete(path, source="warmup")
                    if not items:
                        if not path:
                            raise StudioClientError(f"{action} 操作需要提供 items 或 path", code="CLI_INPUT")
                        default_source = "archived" if action == "restore" else "comfy"
                        wf_items = [{"source": target if target is not None else default_source, "path": path}]
                    else:
                        wf_items = items
                    return c.native_workspace_workflows_action(
                        action,
                        wf_items,
                        overwrite=overwrite,
                        account_id=account_id,
                    )

                return _reply(await _run(_work), tool_name="native_workflow_manage")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_create_config",
            description=(
                "Configure per-workflow Native Quick-Create settings: "
                "action='save_fixed_prompts' (save/clear prefix/suffix fixed prompts), "
                "'preset_create' / 'preset_update' / 'preset_delete' (manage saved parameter presets)."
            ),
            annotations=_MUTATE_DESTRUCTIVE,
        )
        async def native_create_config(
            action: Literal["save_fixed_prompts", "preset_create", "preset_update", "preset_delete"],
            path: str,
            source: Literal["comfy", "warmup"] = "comfy",
            fixed_prompts: dict[str, Any] | None = None,
            preset_id: str | None = None,
            preset: dict[str, Any] | None = None,
            account_id: str | None = None,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "save_fixed_prompts":
                        return c.native_create_save_fixed_prompts(
                            path, fixed_prompts, source=source, account_id=account_id
                        )
                    if action == "preset_create":
                        if not isinstance(preset, dict):
                            raise StudioClientError("preset_create 需要提供 preset 对象", code="CLI_INPUT")
                        return c.native_create_preset_create(path, preset, source=source, account_id=account_id)
                    if not preset_id:
                        raise StudioClientError(f"{action} 需要提供 preset_id", code="CLI_INPUT")
                    if action == "preset_update":
                        if not isinstance(preset, dict):
                            raise StudioClientError("preset_update 需要提供 preset 对象", code="CLI_INPUT")
                        return c.native_create_preset_update(
                            preset_id, path, preset, source=source, account_id=account_id
                        )
                    return c.native_create_preset_delete(preset_id, path, source=source, account_id=account_id)

                return _reply(await _run(_work), tool_name="native_create_config")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_control",
            description=(
                "Control an active Native ComfyUI instance or maintain its Drive workspace: "
                "action='free_memory', 'interrupt', 'queue_clear', 'queue_delete' (pass delete_ids), "
                "'restart' (supports wait=True & wait_for_plugins_durable=True), "
                "'cleanup_storage' (clean local SSD models/caches via cleanup_options), "
                "'plugin_install' / 'plugin_uninstall' (online ComfyUI-Manager queue task by plugin_id; supports wait=True), "
                "'plugin_action' (pass plugin_action in 'disable' | 'enable' | 'remove' | 'purge_disabled' & plugin_paths), "
                "'plugin_rollback' (pass generation), "
                "'clean_env_cache' (pass env_cache_keys or delete_all=True), or 'clean_orphans' (dry_run=True by default)."
            ),
            annotations=_DESTRUCTIVE,
        )
        async def native_control(
            action: Literal[
                "free_memory",
                "interrupt",
                "queue_clear",
                "queue_delete",
                "restart",
                "cleanup_storage",
                "plugin_install",
                "plugin_uninstall",
                "plugin_action",
                "plugin_rollback",
                "clean_env_cache",
                "clean_orphans",
            ],
            prompt_id: str | None = None,
            delete_ids: list[str] | None = None,
            instance_id: str | None = None,
            cleanup_options: dict[str, Any] | None = None,
            plugin_id: str | None = None,
            plugin_version: str = "latest",
            plugin_channel: str = "default",
            plugin_mode: str = "remote",
            plugin_action: Literal["disable", "enable", "remove", "purge_disabled"] | None = None,
            plugin_paths: list[str] | None = None,
            force_in_use: bool = False,
            generation: str | None = None,
            env_cache_keys: list[str] | None = None,
            delete_all: bool = False,
            keep_history: int | None = None,
            dry_run: bool = True,
            wait: bool = False,
            wait_for_plugins_durable: bool = False,
            wait_seconds: float | None = None,
            account_id: str | None = None,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds, default=DEFAULT_LONG_WAIT_SECONDS)
                on_progress = _make_progress_callback(ctx, f"native:{action}")

                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "free_memory":
                        return c.native_free_memory()
                    if action == "interrupt":
                        return c.native_interrupt(prompt_id=prompt_id)
                    if action == "queue_clear":
                        resp = c.native_queue_update(clear=True)
                        return {"updated": True, "response": resp, "queue": c.native_queue()}
                    if action == "queue_delete":
                        resp = c.native_queue_update(delete_ids=delete_ids)
                        return {"updated": True, "response": resp, "queue": c.native_queue()}
                    if action == "cleanup_storage":
                        if not isinstance(cleanup_options, dict) or not cleanup_options:
                            raise StudioClientError("cleanup_storage 需要提供 cleanup_options 字典", code="CLI_INPUT")
                        return c.native_storage_cleanup(cleanup_options)
                    if action in {"plugin_install", "plugin_uninstall"}:
                        if not plugin_id:
                            raise StudioClientError(f"{action} 需要提供 plugin_id", code="CLI_INPUT")
                        return c.native_manager_plugin_task(
                            "install" if action == "plugin_install" else "uninstall",
                            plugin_id,
                            version=plugin_version,
                            channel=plugin_channel,
                            mode=plugin_mode,
                            wait=wait,
                            timeout=timeout,
                            on_progress=on_progress,
                        )
                    if action == "plugin_action":
                        if not plugin_action or not plugin_paths:
                            raise StudioClientError("plugin_action 需要提供 plugin_action 与 plugin_paths", code="CLI_INPUT")
                        return c.native_workspace_plugins_action(
                            plugin_action, plugin_paths, force_in_use=force_in_use, account_id=account_id
                        )
                    if action == "plugin_rollback":
                        if not generation:
                            raise StudioClientError("plugin_rollback 需要提供 generation", code="CLI_INPUT")
                        return c.native_workspace_plugins_rollback(generation, account_id=account_id)
                    if action == "clean_env_cache":
                        return c.native_workspace_delete_env_cache(
                            keys=env_cache_keys, delete_all=delete_all, account_id=account_id
                        )
                    if action == "clean_orphans":
                        return c.native_workspace_cleanup_orphans(
                            keep_history=keep_history, dry_run=dry_run, account_id=account_id
                        )
                    return c.native_restart(
                        instance_id=instance_id,
                        wait=wait,
                        wait_for_plugins_durable=wait_for_plugins_durable,
                        timeout=timeout,
                        on_progress=on_progress,
                    )

                return _reply(await _run(_work), tool_name="native_control")
            except Exception as exc:
                return _err(exc)

    # ══════════════════════════════════════════════════════════════════════════
    # TOOLSET: onboarding (M1-M3: models, Native Relay SillyTavern API)
    # ══════════════════════════════════════════════════════════════════════════

    if _enabled("onboarding", "readonly"):

        @mcp.tool(
            name="models_list",
            description=(
                "List models in Studio Model Library (compact paginated summary by default including non-empty "
                "trigger_words and source_url; supports batch exact/basename lookup via filenames=[...], "
                "lightweight filenames_only=True, selective columns via fields=[...], and limit/offset pagination), "
                "optionally including active transfer tasks (include_tasks=True) or Google Drive storage usage (include_drive_usage=True)."
            ),
            annotations=_RO_LOCAL,
        )
        async def models_list(
            model_type: str | None = None,
            query: str | None = None,
            state: str | None = None,
            architecture: str | None = None,
            filenames: list[str] | None = None,
            filenames_only: bool = False,
            fields: list[str] | None = None,
            limit: int = 30,
            offset: int = 0,
            summary: bool = True,
            include_tasks: bool = False,
            include_drive_usage: bool = False,
        ) -> CallToolResult:
            try:
                eff_limit = max(1, min(int(limit), 200))
                if filenames:
                    eff_limit = max(eff_limit, len(filenames))
                elif filenames_only and limit == 30:
                    eff_limit = 100
                safe_offset = max(0, int(offset))

                def _work(c: StudioClient) -> dict[str, Any]:
                    data = list_models_data(
                        c,
                        model_type=model_type,
                        query=query,
                        state=state,
                        architecture=architecture,
                        filenames=filenames,
                        filenames_only=filenames_only,
                        limit=eff_limit,
                        offset=safe_offset,
                        summary=summary,
                        fields=fields,
                    )
                    out = data if isinstance(data, dict) else {"items": data}
                    if include_tasks:
                        out = {**out, "tasks": c.list_model_tasks()}
                    if include_drive_usage:
                        out = {**out, "drive_usage": c.model_drive_usage()}
                    return out

                return _reply(await _run(_work), tool_name="models_list")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="models_inspect",
            description=(
                "M1 zero-GPU inspection: extract model dependencies from a ComfyUI workflow (local file path, "
                "remote URL, or inline workflow dict) and run exact + fuzzy near-duplicate matching against Model Library."
            ),
            annotations=_RO_LOCAL,
        )
        async def models_inspect(
            source: str | None = None,
            workflow: dict[str, Any] | None = None,
            summary: bool = True,
            include_optional: bool = False,
        ) -> CallToolResult:
            try:
                target: str | dict[str, Any]
                if workflow is not None:
                    target = workflow
                elif source:
                    target = source
                else:
                    raise StudioClientError("请提供 source（文件路径或 URL）或 workflow（JSON 对象）", code="CLI_INPUT")
                return _reply(
                    await _run(
                        lambda c: inspect_models_with_dedupe(
                            c,
                            target,
                            summary=summary,
                            include_optional=include_optional,
                        )
                    ),
                    tool_name="models_inspect",
                )
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="models_search_resolve",
            description=(
                "M1 source discovery: "
                "action='search' searches Hugging Face, Civitai & Civitai.red (with include_nsfw=True by default, "
                "optional include_civitai_red, creator/username filter, source filter, model_type filter, and base_model filter); "
                "action='resolve' verifies a single model URL into downloadable files, exact filenames, sizes, and Early Access flags; "
                "action='resolve_batch' concurrently verifies multiple urls/items in one call; "
                "action='search_hf_files' searches weight files inside explicit Hugging Face repo_id/repo_ids by query or filenames."
            ),
            annotations=_RO_EXTERNAL,
        )
        async def models_search_resolve(
            action: Literal["search", "resolve", "resolve_batch", "search_hf_files"],
            query: str | None = None,
            url: str | None = None,
            urls: list[str] | None = None,
            items: list[dict[str, Any]] | None = None,
            repo_id: str | None = None,
            repo_ids: list[str] | None = None,
            filenames: list[str] | None = None,
            revision: str = "main",
            repo_type: Literal["models", "datasets"] = "models",
            model_type: str | None = None,
            base_model: str | None = None,
            include_nsfw: bool = True,
            include_civitai_red: bool = False,
            creator: str | None = None,
            source: Literal["all", "civitai", "civitai_red", "huggingface"] | None = None,
            limit: int = 20,
            max_files_per_url: int | None = None,
            full: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "search":
                        if not (query and query.strip()) and not (creator and creator.strip()):
                            raise StudioClientError("search 操作需要提供 query 或 creator", code="CLI_INPUT")
                        return c.search_models(
                            query or "",
                            include_nsfw=include_nsfw,
                            include_civitai_red=include_civitai_red,
                            creator=creator,
                            source=source,
                            model_type=model_type,
                            base_model=base_model,
                            limit=limit,
                        )
                    if action == "resolve_batch":
                        if not urls and not items:
                            raise StudioClientError("resolve_batch 操作需要提供 urls 或 items", code="CLI_INPUT")
                        return c.resolve_model_urls_batch(
                            urls=urls,
                            items=items,
                            model_type=model_type,
                            max_files_per_url=max_files_per_url,
                        )
                    if action == "search_hf_files":
                        if not (repo_id and repo_id.strip()) and not repo_ids:
                            raise StudioClientError("search_hf_files 操作需要提供 repo_id 或 repo_ids", code="CLI_INPUT")
                        return summarize_hf_files_result(
                            c.search_hf_files(
                                repo_id=repo_id,
                                repo_ids=repo_ids,
                                query=query or "",
                                filenames=filenames,
                                model_type=model_type,
                                revision=revision,
                                repo_type=repo_type,
                                limit=limit,
                            ),
                            full=full,
                        )
                    if not url:
                        raise StudioClientError("resolve 操作需要提供 url", code="CLI_INPUT")
                    return c.resolve_model_url(url, model_type=model_type)

                return _reply(await _run(_work), tool_name="models_search_resolve")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="models_wait",
            description=(
                "Concurrently wait for one or more library model IDs (or all_active=True) to finish ingestion. "
                "Defaults to 180s wait (capped at 300s). Returns timed_out=True with current status if still downloading."
            ),
            annotations=_RO_LOCAL,
        )
        async def models_wait(
            model_ids: list[str] | None = None,
            all_active: bool = False,
            wait_seconds: float | None = None,
            full: bool = False,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds, long_running=True)
                on_progress = _make_progress_callback(ctx, "models-wait")

                def _work(c: StudioClient) -> dict[str, Any]:
                    targets = list(model_ids or [])
                    if all_active:
                        lib = c.list_model_library()
                        active_ids = [
                            str(item["id"])
                            for item in (lib.get("items") or [])
                            if isinstance(item, dict) and item.get("id") and item.get("state") in ACTIVE_MODEL_STATES
                        ]
                        targets = list(dict.fromkeys([*targets, *active_ids]))
                    if not targets:
                        if all_active:
                            return {
                                "all_ready": True,
                                "summary": {"total": 0, "ready": 0, "failed": 0, "cancelled": 0},
                                "models": [],
                            }
                        raise StudioClientError("请提供至少一个 model_ids，或设 all_active=True", code="CLI_INPUT")
                    try:
                        res = c.wait_library_models(targets, timeout=timeout, on_progress=on_progress)
                        return summarize_models_wait_output(res, full=full)
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            latest = summarize_models_wait_output(exc.detail, full=full)
                            return {
                                "timed_out": True,
                                "still_running": True,
                                "effective_wait_seconds": timeout,
                                "model_ids": targets,
                                "resume_hint": f"Models are still ingesting; call models_wait(model_ids={targets!r}) to resume.",
                                "latest": latest,
                            }
                        raise

                return _reply(await _run(_work), tool_name="models_wait")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="relay_api_check",
            description=(
                "Read-only check & redacted status for SillyTavern Native Relay (M3) API. "
                "Secrets (path_code / tokenized URLs) are ALWAYS redacted."
            ),
            annotations=_RO_LOCAL,
        )
        async def relay_api_check(
            kind: Literal["native"] = "native",
            action: Literal["status", "check"] = "status",
            workflow_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            key_id: str | None = None,
            weak: bool = False,
            check_live_nodes: bool = True,
            summary: bool = True,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "status":
                        return redact_api_access(c.native_api_settings())
                    graph = load_workflow_input(workflow_path=workflow_path, workflow=workflow, unwrap_prompt=True)
                    eff_key = "__weak__" if weak else key_id
                    res = c.native_api_check(
                        graph,
                        key_id=eff_key,
                        check_live_nodes=check_live_nodes,
                        generate_template=False,
                    )
                    return summarize_native_api_check(res) if summary and isinstance(res, dict) else res

                return _reply(await _run(_work), tool_name="relay_api_check")
            except Exception as exc:
                return _err(exc)

    if _enabled("onboarding", "admin"):

        @mcp.tool(
            name="models_ingest",
            description=(
                "M2 zero-GPU model ingestion & maintenance: action='add' registers & enqueues one or more models into "
                "Model Library (pass url+model_type or items=[{url, model_type, filename?, sha256?}]); action='prepare' "
                "retries an existing model_id; action='cancel_task' cancels a transfer task_id; action='deduplicate' "
                "detects (dry_run=True) or safely merges (dry_run=False) duplicate library rows; "
                "action='check' checks remote status of model_id; action='update' patches metadata (update_fields); "
                "action='delete' removes a model_id (optional confirm_references / delete_file). Wait defaults to 180s (capped at 300s)."
            ),
            annotations=_MUTATE_CLOUD_DESTRUCTIVE,
        )
        async def models_ingest(
            action: Literal["add", "prepare", "cancel_task", "deduplicate", "check", "update", "delete"] = "add",
            url: str | None = None,
            model_type: str | None = None,
            filename: str | None = None,
            sha256: str | None = None,
            items: list[dict[str, Any]] | None = None,
            model_id: str | None = None,
            prepare_action: Literal["prepare", "verify"] = "prepare",
            task_id: str | None = None,
            update_fields: dict[str, Any] | None = None,
            confirm_references: bool = False,
            delete_file: bool = False,
            dry_run: bool = True,
            no_prepare: bool = False,
            remote_only: bool = False,
            wait: bool = False,
            wait_seconds: float | None = None,
            full: bool = False,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds, long_running=True)

                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "deduplicate":
                        return c.deduplicate_model_library(dry_run=dry_run)
                    if action == "cancel_task":
                        if not task_id:
                            raise StudioClientError("cancel_task 需要提供 task_id", code="CLI_INPUT")
                        return c.cancel_model_task(task_id)
                    if action == "check":
                        if not model_id:
                            raise StudioClientError("check 需要提供 model_id", code="CLI_INPUT")
                        return c.check_library_model(model_id)
                    if action == "update":
                        if not model_id or not isinstance(update_fields, dict) or not update_fields:
                            raise StudioClientError("update 需要提供 model_id 与 update_fields", code="CLI_INPUT")
                        return c.update_library_model(model_id, update_fields)
                    if action == "delete":
                        if not model_id:
                            raise StudioClientError("delete 需要提供 model_id", code="CLI_INPUT")
                        return c.delete_library_model(
                            model_id, confirm_references=confirm_references, delete_file=delete_file
                        )
                    if action == "prepare":
                        if not model_id:
                            raise StudioClientError("prepare 需要提供 model_id", code="CLI_INPUT")
                        prep = c.prepare_library_model(model_id, action=prepare_action)
                        if not wait:
                            return {"prepare": prep}
                        try:
                            final = c.wait_library_model(
                                model_id,
                                timeout=timeout,
                                on_progress=_make_progress_callback(ctx, f"model:{model_id[:8]}"),
                            )
                            return {"prepare": prep, "final": final}
                        except StudioClientError as exc:
                            if exc.code == "WAIT_TIMEOUT":
                                return {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "model_id": model_id,
                                    "resume_hint": f"Call models_wait(model_ids=[{model_id!r}]) to resume.",
                                    "prepare": prep,
                                    "latest": exc.detail,
                                }
                            raise

                    specs: list[dict[str, Any]] = []
                    for entry in items or []:
                        if not isinstance(entry, dict) or not entry.get("url"):
                            raise StudioClientError("items 中每一项必须包含 url 字段", code="CLI_INPUT")
                        specs.append(
                            {
                                "url": str(entry["url"]),
                                "model_type": entry.get("model_type") or entry.get("type") or model_type,
                                "filename": entry.get("filename"),
                                "sha256": entry.get("sha256") or entry.get("expected_sha256"),
                                "remote_only": bool(entry.get("remote_only")) or remote_only,
                            }
                        )
                    if url:
                        specs.append(
                            {
                                "url": url,
                                "model_type": model_type,
                                "filename": filename,
                                "sha256": sha256,
                                "remote_only": remote_only,
                            }
                        )
                    if not specs:
                        raise StudioClientError("请提供 url + model_type，或 items 数组", code="CLI_INPUT")

                    results: list[dict[str, Any]] = []
                    wait_ids: list[str] = []
                    for spec in specs:
                        if not spec.get("model_type"):
                            results.append({"url": spec["url"], "ok": False, "error": "缺少 model_type"})
                            continue
                        try:
                            outcome = add_single_model_item(
                                c,
                                url=spec["url"],
                                model_type=str(spec["model_type"]),
                                filename=spec.get("filename"),
                                sha256=spec.get("sha256"),
                                no_prepare=no_prepare,
                                remote_only=bool(spec.get("remote_only")),
                            )
                            if outcome.get("requires_selection"):
                                results.append({"url": spec["url"], "ok": False, **outcome})
                            else:
                                mid = outcome.get("model_id")
                                if mid:
                                    wait_ids.append(mid)
                                results.append({"url": spec["url"], "ok": True, **outcome})
                        except StudioClientError as exc:
                            results.append({"url": spec["url"], "ok": False, **exc.to_dict()})

                    out: dict[str, Any] = {
                        "summary": {
                            "total": len(results),
                            "submitted": sum(1 for r in results if r.get("ok")),
                            "failed": sum(1 for r in results if not r.get("ok")),
                        },
                        "model_ids": wait_ids,
                        "results": [summarize_model_ingest_item(r, full=full) for r in results],
                    }
                    if wait and wait_ids:
                        try:
                            waited = c.wait_library_models(
                                wait_ids,
                                timeout=timeout,
                                on_progress=_make_progress_callback(ctx, "models-ingest"),
                            )
                            out["wait"] = summarize_models_wait_output(waited, full=full)
                        except StudioClientError as exc:
                            if exc.code == "WAIT_TIMEOUT":
                                out = {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "resume_hint": f"Call models_wait(model_ids={wait_ids!r}) to resume.",
                                    **out,
                                    "latest": summarize_models_wait_output(exc.detail, full=full),
                                }
                            else:
                                raise
                    return out

                return _reply(await _run(_work), tool_name="models_ingest")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="relay_api_manage",
            description=(
                "M3 SillyTavern Native Relay API operations: "
                "'native_template' (generate ST native template), 'native_test' (E2E run on /comfy/native; "
                "pass seed or lossless seed_str for 53-bit+ seeds in float64 JSON hosts), "
                "'key_create' (create API key with name, mode='approved'|'trusted', auto_start, optional workflow), "
                "'key_update' (toggle auto_start on key_id), and 'key_revoke' (revoke key_id)."
            ),
            annotations=_MUTATE_CLOUD_DESTRUCTIVE,
        )
        async def relay_api_manage(
            action: Literal["native_template", "native_test", "key_create", "key_update", "key_revoke"],
            workflow_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            key_id: str | None = None,
            key_name: str | None = None,
            key_mode: Literal["approved", "trusted"] = "approved",
            auto_start: bool = False,
            include_prompt: bool = True,
            include_negative: bool = True,
            include_seed: bool = True,
            include_width: bool = True,
            include_height: bool = True,
            include_nl: bool = False,
            prompt_placeholder: str | None = None,
            check_live_nodes: bool = True,
            prompt: str = "a quiet studio test scene",
            negative: str = "",
            nl: str | None = None,
            seed: int | None = None,
            seed_str: str | None = None,
            width: int | None = None,
            height: int | None = None,
            out_path: str | None = None,
            out_dir: str | None = None,
            wait_seconds: float | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            full: bool = False,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds)
                parsed_seed_int = coerce_int_seed(seed, field_name="seed")
                parsed_seed_str = coerce_int_seed(seed_str, field_name="seed_str")
                if parsed_seed_int is not None and parsed_seed_str is not None and parsed_seed_int != parsed_seed_str:
                    raise StudioClientError("同时提供 seed 与 seed_str 时两者数值必须一致", code="CLI_INPUT")
                resolved_seed = parsed_seed_str if parsed_seed_str is not None else parsed_seed_int

                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
                    if action == "key_create":
                        if not key_name or not key_name.strip():
                            raise StudioClientError("key_create 需要提供 key_name", code="CLI_INPUT")
                        wf_obj = None
                        if workflow is not None or workflow_path:
                            wf_obj = load_workflow_input(
                                workflow_path=workflow_path, workflow=workflow, unwrap_prompt=True
                            )
                        created = c.native_api_create_key(
                            key_name.strip(),
                            mode=key_mode,
                            auto_start=auto_start,
                            workflow=wf_obj,
                        )
                        return created, []
                    if action == "key_update":
                        if not key_id:
                            raise StudioClientError("key_update 需要提供 key_id", code="CLI_INPUT")
                        return c.native_api_update_key(key_id, auto_start=auto_start), []
                    if action == "key_revoke":
                        if not key_id:
                            raise StudioClientError("key_revoke 需要提供 key_id", code="CLI_INPUT")
                        return c.native_api_revoke_key(key_id), []
                    if action == "native_template":
                        graph = load_workflow_input(workflow_path=workflow_path, workflow=workflow, unwrap_prompt=True)
                        res = c.native_api_check(
                            graph,
                            check_live_nodes=check_live_nodes,
                            generate_template=True,
                            placeholders={
                                "prompt": include_prompt,
                                "negative_prompt": include_negative,
                                "seed": include_seed,
                                "width": include_width,
                                "height": include_height,
                            },
                            include_nl=include_nl,
                            prompt_placeholder=prompt_placeholder,
                        )
                        saved_to: str | None = None
                        if out_path and isinstance(res.get("template"), dict):
                            dest = Path(out_path)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_text(json.dumps(res["template"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                            saved_to = str(dest.resolve())
                        return summarize_native_api_template(res, saved_to=saved_to, full=full), []

                    graph = load_workflow_input(workflow_path=workflow_path, workflow=workflow, unwrap_prompt=True)
                    try:
                        res = c.native_api_test(
                            graph,
                            prompt=prompt,
                            negative=negative,
                            nl=nl,
                            seed=resolved_seed if resolved_seed is not None else 42,
                            width=width if width is not None else 1024,
                            height=height if height is not None else 1024,
                            out_dir=out_dir,
                            timeout=timeout,
                            on_progress=_make_progress_callback(ctx, "native-api-test"),
                        )
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            pid = (exc.detail or {}).get("prompt_id") if isinstance(exc.detail, dict) else None
                            return (
                                {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "prompt_id": pid,
                                    "resume_hint": (
                                        f"Native API test is still running; call native_wait(prompt_id={pid!r}) to resume."
                                    ),
                                },
                                [],
                            )
                        raise
                    imgs = (
                        _collect_comfy_outputs_images(
                            c, res, view_path="/comfy/native/view", return_image=return_image, image_max_dim=max_dim
                        )
                        if res.get("status") != "error"
                        else []
                    )
                    return res, imgs

                data, imgs = await _run(_work)
                return _reply(data, imgs, tool_name="relay_api_manage")
            except Exception as exc:
                return _err(exc)

    # ══════════════════════════════════════════════════════════════════════════
    # MCP RESOURCES (Read-only context URIs)
    # ══════════════════════════════════════════════════════════════════════════

    def _resource_json(data: Any, *, name: str) -> str:
        pretty = _pretty_json_enabled()
        guarded = (
            enforce_response_budget(
                data,
                max_bytes=effective_max_response_bytes,
                tool_name=f"resource_{name}",
                pretty=pretty,
                spill_dir=spill_dir,
            )
            if isinstance(data, dict)
            else data
        )
        return dumps_compact(guarded, pretty=pretty)

    @mcp.resource(
        "studio://status",
        name="Studio Preflight Status",
        description="Current Studio health, CU usage/fuse guard, Native ComfyUI readiness, and active instances.",
        mime_type="application/json",
    )
    async def resource_status() -> str:
        return _resource_json(await _run(get_studio_status), name="status")

    @mcp.resource(
        "studio://models",
        name="Model Library Summary",
        description="Compact paginated summary and statistics of Studio Model Library.",
        mime_type="application/json",
    )
    async def resource_models() -> str:
        data = await _run(lambda c: list_models_data(c, summary=True, limit=30))
        return _resource_json(data, name="models")

    @mcp.resource(
        "studio://accounts",
        name="Sanitized Accounts",
        description="Sanitized Google Colab/Drive accounts and active instance counts.",
        mime_type="application/json",
    )
    async def resource_accounts() -> str:
        data = await _run(lambda c: list_accounts_data(c))
        return _resource_json(data, name="accounts")

    @mcp.resource(
        "studio://instances",
        name="Active GPU Instances",
        description="Active GPU instances.",
        mime_type="application/json",
    )
    async def resource_instances() -> str:
        def _work(c: StudioClient) -> dict[str, Any]:
            rows = [
                r
                for r in c.list_instances()
                if isinstance(r, dict) and not r.get("runtime_deleted") and r.get("state") != "deleted"
            ]
            return {"instances": rows}

        return _resource_json(await _run(_work), name="instances")

    @mcp.resource(
        "studio://reverse/catalog",
        name="Image Reverse Catalog",
        description="Available image prompt reverse / WD14 models, styles, and Hugging Face Space settings.",
        mime_type="application/json",
    )
    async def resource_reverse_catalog() -> str:
        data = await _run(lambda c: c.reverse_catalog(provider="hf_space"))
        return _resource_json(data, name="reverse_catalog")

    @mcp.resource(
        "studio://native/workflows",
        name="Native Drive Workflows Overview",
        description="Compact offline-capable summary of saved Native ComfyUI workflows, categories, and API bindings.",
        mime_type="application/json",
    )
    async def resource_native_workflows() -> str:
        data = await _run(lambda c: summarize_workspace_overview(c.native_workspace_overview()))
        return _resource_json(data, name="native_workflows")

    @mcp.resource(
        "studio://native/presets",
        name="Built-in Native Presets",
        description="15 zero-plugin built-in Native ComfyUI preset workflows and their installed state.",
        mime_type="application/json",
    )
    async def resource_native_presets() -> str:
        data = await _run(lambda c: summarize_native_presets(c.native_presets_list()))
        return _resource_json(data, name="native_presets")

    # ══════════════════════════════════════════════════════════════════════════
    # MCP PROMPTS (Distilled SOPs from studio-generate & studio-workflow-onboarding)
    # ══════════════════════════════════════════════════════════════════════════

    @mcp.prompt(
        name="studio_generate_workflow",
        description="Guided Native ComfyUI Quick-Create image/video generation SOP with preflight, hot-instance reuse, and visual inspection.",
    )
    def prompt_generate(goal: str, workflow_hint: str = "") -> str:
        wf_line = f"Preferred workflow hint: `{workflow_hint}`.\n" if workflow_hint else ""
        return (
            f"Generate media in Colab GPU Studio (v2 Native ComfyUI) for goal: {goal}\n"
            f"{wf_line}\n"
            "Follow this strict SOP:\n"
            "1. Preflight: Call `studio_status`, `native_status`, and `studio_accounts_list(idle_only=True)`. Check CU budget, fuse guard, "
            "and whether Native ComfyUI is already ready before booting a new GPU.\n"
            "2. Discover workflow & schema (works offline): Call `native_workflows_read(action='list')` (or `action='presets'` for built-in presets), "
            "then call `native_create_schema(path=..., source='comfy')` to inspect form fields, presets, and fixed prompts.\n"
            "3. Start Native ComfyUI if needed: Confirm GPU spec and CU budget with the user, then call `native_start(gpu=..., storage='local', wait=True)`.\n"
            "4. Run via Quick-Create (preferred for saved workflows): Call `native_create_run(path=..., values={...}, images={...}, prep=True, return_image='thumbnail')` "
            "(or `native_run` / `relay_api_manage(action='native_test')` for raw API graphs / SillyTavern templates).\n"
            "5. Long-running safety: If `native_create_run` returns `timed_out=True`, NEVER re-submit; resume with `native_create_run(action='wait', prompt_ids=...)`.\n"
            "6. Visually inspect the returned inline preview image(s), report key parameters/seed, and iterate if needed.\n"
        )

    @mcp.prompt(
        name="studio_image_reverse_and_regen",
        description="Extract prompt/tags from a reference image and optionally regenerate an improved variant.",
    )
    def prompt_reverse_and_regen(image_source: str, refinement_goal: str = "") -> str:
        refine = f"Refinement instructions: {refinement_goal}\n" if refinement_goal else ""
        return (
            f"Analyze reference image `{image_source}` with Colab GPU Studio.\n"
            f"{refine}\n"
            "1. Call `image_reverse_catalog(provider='hf_space')` (or `provider='llm_api'` for Vision LLM) if needed to confirm model/style.\n"
            "2. Call `image_reverse_run(...)` (supports local `file_path`, `native:<file_id>` from `gallery_search`, or `url`; "
            "default free `provider='hf_space'` for WD14 tags, or `provider='llm_api'` for Vision LLM without GPU).\n"
            "3. Check `staged.embedded_prompt` (and `asset_get(asset_id=..., extract_workflow=True)` for Drive PNGs) alongside the inferred tags/caption.\n"
            "4. Present the cleaned prompt and ask/proceed with `native_create_run` if regeneration was requested.\n"
        )

    @mcp.prompt(
        name="studio_onboard_m1_models",
        description="M1 SOP: Inspect workflow models, fuzzy-dedupe against Model Library, discover links, and pause for 4-section confirmation.",
    )
    def prompt_onboard_m1(workflow_source: str) -> str:
        return (
            f"Run Milestone M1 (Zero Download, Zero GPU) for workflow: `{workflow_source}`.\n\n"
            "1. Call `models_inspect(source=..., summary=True)`.\n"
            "2. For items in `missing_no_source` or unverified hints, call `models_list(summary=True)` and "
            "`models_search_resolve(action='search', ...)` then verify every candidate link with `action='resolve'`.\n"
            "3. NEVER fabricate URLs for private/author-trained LoRAs. NEVER start downloads or allocate a GPU.\n"
            "4. STOP and present a 4-section confirmation table:\n"
            "   - 库内已有（精确命中）：可直接复用\n"
            "   - 库内疑似重复/可替代：工作流文件名 vs 库内文件名（请用户决定复用改引用还是另下）\n"
            "   - 缺失且已找到候选链接：模型类型、文件名、HF/Civitai 链接、大小、置信度\n"
            "   - 未找到公开来源（疑似私炼 LoRA/私有权重）：请用户补链接、换模型或删节点\n"
        )

    @mcp.prompt(
        name="studio_onboard_m3_native",
        description="M3 SOP: Validate workflow in Native ComfyUI with fixed seed, deliver/bind canvas workflow, and generate/test SillyTavern Native Relay template.",
    )
    def prompt_onboard_m3(workflow_path: str, gpu: str = "L4") -> str:
        return (
            f"Run Milestone M3 (Native ComfyUI baseline + canvas delivery & API binding + Native Relay SillyTavern API) for `{workflow_path}`.\n\n"
            f"1. Call `studio_status` and `native_status`. If a startup is already running, wait with `native_status(wait_until_ready=True)`; otherwise confirm GPU spec (`{gpu}`) and CU budget with user before calling `native_start(gpu={gpu!r}, storage='local', wait=True)`.\n"
            "2. Call `native_run(workflow_path=..., prep=True, return_image='thumbnail')` with a fixed seed. If `timed_out=True`, resume with `native_wait(prompt_id=...)`.\n"
            "3. Visually inspect the returned baseline image for black frames, NaN artifacts, or broken wiring. Use `native_diagnose` (`logs`/`plugins`/`queue`/`object_info`/`storage`) on failure.\n"
            "4. Deliver the workflow into Drive in one step via `native_workflow_push(file_path=..., api_file_path=..., category=..., cover_asset_id=..., overwrite=True, sync_local=True)` (or `native_workflow_manage(action='import', ...)`) so Quick-Create works out of the box.\n"
            "5. Export/verify the Native Relay SillyTavern template via `native_workflows_read(action='export_tavern', ...)` or `relay_api_manage(action='native_template', ...)` + `relay_api_check(kind='native', action='check', ...)`, then run E2E `relay_api_manage(action='native_test', ...)` and inspect the image.\n"
        )

    _flatten_mcp_tool_schemas(mcp)
    return mcp


def _flatten_nullable_schema(node: Any) -> Any:
    """Flatten Pydantic v2 single-nullable ``anyOf: [T, {"type": "null"}]`` into top-level ``T``.

    Strict MCP hosts (e.g. Gemini / Antigravity function-calling converters) reject
    object/array parameters whose JSON Schema lacks a top-level ``type`` key.
    Preserves ``default``, ``title``, ``description``, and genuine multi-type unions
    (stripping only the redundant ``{"type": "null"}`` branch).
    """
    if isinstance(node, list):
        return [_flatten_nullable_schema(item) for item in node]
    if not isinstance(node, dict):
        return node
    out = {k: _flatten_nullable_schema(v) for k, v in node.items()}
    any_of = out.get("anyOf")
    if isinstance(any_of, list) and any_of:
        non_null = [
            branch
            for branch in any_of
            if not (isinstance(branch, dict) and branch.get("type") == "null" and len(branch) == 1)
        ]
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            target = dict(non_null[0])
            out.pop("anyOf", None)
            # Outer metadata (default, title, description, etc.) overrides inner defaults.
            merged = {**target, **out}
            return merged
        if 1 < len(non_null) < len(any_of):
            out["anyOf"] = non_null
    return out


def _flatten_mcp_tool_schemas(mcp: FastMCP) -> None:
    tool_manager = getattr(mcp, "_tool_manager", None)
    if tool_manager is None or not hasattr(tool_manager, "list_tools"):
        return
    for tool in tool_manager.list_tools():
        params = getattr(tool, "parameters", None)
        if isinstance(params, dict):
            tool.parameters = _flatten_nullable_schema(params)


def run_stdio_server(
    *,
    base_url: str | None = None,
    token: str | None = None,
    profile: str | None = None,
    toolsets: str | Iterable[str] | None = None,
    image_max_dim: int | None = None,
    max_wait_seconds: float | None = None,
    max_response_bytes: int | None = None,
) -> None:
    server = create_mcp_server(
        base_url=base_url,
        token=token,
        profile=profile,
        toolsets=toolsets,
        image_max_dim=image_max_dim,
        max_wait_seconds=max_wait_seconds,
        max_response_bytes=max_response_bytes,
    )
    server.run(transport="stdio")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ccs-mcp",
        description="Colab GPU Studio local stdio MCP server",
    )
    parser.add_argument("--base-url", help="Studio root URL (or env STUDIO_BASE_URL / ~/.config/colab-comfy-studio/cli.json)")
    parser.add_argument("--token", help="STUDIO_API_TOKEN (or env STUDIO_API_TOKEN / cli.json)")
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILE_LEVELS),
        default=None,
        help="Permission profile: readonly, generate (default), or admin (env STUDIO_MCP_PROFILE)",
    )
    parser.add_argument(
        "--toolsets",
        default=None,
        help="Comma-separated toolsets: generate (default), native, onboarding, or all (env STUDIO_MCP_TOOLSETS)",
    )
    parser.add_argument(
        "--image-max-dim",
        type=int,
        default=None,
        help=f"Max thumbnail dimension for inline MCP ImageContent (default: {DEFAULT_IMAGE_MAX_DIM})",
    )
    parser.add_argument(
        "--max-wait-seconds",
        type=float,
        default=None,
        help=f"Upper cap for per-call wait_seconds (default: {int(DEFAULT_MAX_WAIT_SECONDS)}s; env STUDIO_MCP_MAX_WAIT_SECONDS)",
    )
    parser.add_argument(
        "--max-response-bytes",
        type=int,
        default=None,
        help=(
            f"Hard UTF-8 byte budget per tool response before safe structured trimming + local spill file "
            f"(default: {DEFAULT_MAX_RESPONSE_BYTES}; 0 disables; env STUDIO_MCP_MAX_RESPONSE_BYTES)"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_stdio_server(
        base_url=args.base_url,
        token=args.token,
        profile=args.profile,
        toolsets=args.toolsets,
        image_max_dim=args.image_max_dim,
        max_wait_seconds=args.max_wait_seconds,
        max_response_bytes=args.max_response_bytes,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
