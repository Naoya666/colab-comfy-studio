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
    DEFAULT_LARGE_SEED,
    StudioClient,
    StudioClientError,
    has_st_placeholders,
    load_json_file,
    substitute_st_placeholders,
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
    build_transfer_payload,
    coerce_int_seed,
    coerce_workflow_params,
    export_creation_api_template,
    get_studio_status,
    gpu_spec,
    inspect_models_with_dedupe,
    list_accounts_data,
    list_models_data,
    list_native_workflow_fingerprints,
    list_workflows_data,
    load_workflow_input,
    make_preview_thumbnail,
    redact_api_access,
    resolve_connection,
    resolve_workflow_row,
    submit_generation_job,
    submit_image_reverse_job,
    summarize_creation_api_check,
    summarize_creation_api_status,
    summarize_job_detail,
    summarize_job_row,
    summarize_model_ingest_item,
    summarize_models_wait_output,
    summarize_native_api_check,
    summarize_native_api_template,
    summarize_native_history,
    summarize_native_queue,
    summarize_native_status,
    summarize_scaffold_report,
    summarize_workflow_publish,
    summarize_workflow_review,
    summarize_workflow_row,
    summarize_workflow_upsert,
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


def _err(exc: Exception) -> CallToolResult:
    if isinstance(exc, StudioClientError):
        payload: dict[str, Any] = {"ok": False, **exc.to_dict()}
    else:
        payload = {"ok": False, "error": str(exc), "code": "MCP_TOOL_ERROR"}
    pretty = _pretty_json_enabled()
    guarded = enforce_response_budget(payload, tool_name="error", pretty=pretty)
    return CallToolResult(
        content=[TextContent(type="text", text=dumps_compact(guarded, pretty=pretty))],
        structuredContent=guarded,
        isError=True,
    )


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
        retry_obj = info.get("allocation_retry") if isinstance(info.get("allocation_retry"), dict) else None
        sig = (
            info.get("state"),
            info.get("stage"),
            info.get("ready"),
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
            for k in ("state", "stage", "ready", "total", "gpu_reported", "queue_position")
            if info.get(k) is not None
        ]
        if retry_obj and retry_obj.get("attempt") is not None:
            summary_parts.append(f"attempt={retry_obj['attempt']}")
            if retry_obj.get("last_error_code"):
                summary_parts.append(f"last_err={retry_obj['last_error_code']}")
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
        "Colab GPU Studio MCP Server. Always run `studio_status` (and `studio_accounts_list` when selecting accounts) "
        "before allocating GPU compute. Prefer reusing warm instances or `provider='mock'` for zero-cost dry runs. "
        "If a long-running tool returns `timed_out=True`, NEVER re-submit; resume with `job_status`, `native_wait`, "
        "or `models_wait` using the returned ID."
    )
    mcp = FastMCP("colab-gpu-studio", instructions=instructions)

    def _enabled(toolset: str, min_profile: str) -> bool:
        return toolset in active_toolsets and profile_level >= PROFILE_LEVELS[min_profile]

    # ══════════════════════════════════════════════════════════════════════════
    # TOOLSET: generate (Daily generation, gallery, image reverse, preflight)
    # ══════════════════════════════════════════════════════════════════════════

    if _enabled("generate", "readonly"):

        @mcp.tool(
            name="studio_status",
            description=(
                "Preflight summary: Studio health, real GPU enabled flag, storage, CU usage & fuse guard, "
                "Native ComfyUI readiness, and active GPU instances. Always call before booting a GPU."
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
            name="workflow_list",
            description=(
                "List Creation Mode workflows (ultra-slim paginated summary with base model/LoRA summary by default). "
                "Filter by state='published', model_id, active_only=True, or query (matches key/title/model/LoRA); "
                "paginate with limit (default 20) & offset."
            ),
            annotations=_RO_LOCAL,
        )
        async def workflow_list(
            model_id: str | None = None,
            state: str | None = None,
            active_only: bool = False,
            query: str | None = None,
            limit: int = 20,
            offset: int = 0,
            include_models: bool = True,
            full: bool = False,
        ) -> CallToolResult:
            try:
                capped_limit = max(1, min(int(limit), 100))
                safe_offset = max(0, int(offset))
                data = await _run(
                    lambda c: list_workflows_data(
                        c,
                        model_id=model_id,
                        state=state,
                        active_only=active_only,
                        query=query,
                        limit=capped_limit,
                        offset=safe_offset,
                        include_models=include_models,
                        full=full,
                    )
                )
                return _reply(data, tool_name="workflow_list")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="workflow_schema",
            description=(
                "Inspect parameter schema (and optionally full workflow metadata) for a workflow by "
                "workflow_key or workflow ID."
            ),
            annotations=_RO_LOCAL,
        )
        async def workflow_schema(
            workflow: str,
            version: str | None = None,
            include_full_record: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    row = resolve_workflow_row(c, workflow, version=version)
                    schema = c.workflow_schema(row["id"])
                    if include_full_record:
                        return {"workflow": row, "schema": schema}
                    return {"workflow_id": row["id"], "workflow_key": row.get("workflow_key"), "schema": schema}

                return _reply(await _run(_work), tool_name="workflow_schema")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="job_list",
            description="List Studio jobs (generation, smoke, warmup, image reverse). Compact paginated summary by default.",
            annotations=_RO_LOCAL,
        )
        async def job_list(
            active_only: bool = False,
            project_id: str | None = None,
            include_cleared: bool = False,
            limit: int = 20,
            offset: int = 0,
            full: bool = False,
        ) -> CallToolResult:
            try:
                capped_limit = max(1, min(int(limit), 100))
                safe_offset = max(0, int(offset))

                def _work(c: StudioClient) -> dict[str, Any]:
                    rows = [r for r in c.list_jobs(project_id=project_id, include_cleared=include_cleared) if isinstance(r, dict)]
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
                "Inspect or resume waiting on an existing Studio job (generation, smoke, warmup, or image reverse). "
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
            description="List or search generated works in Studio gallery by keyword or project_id.",
            annotations=_RO_LOCAL,
        )
        async def gallery_search(
            query: str | None = None,
            project_id: str | None = None,
            limit: int = 20,
            offset: int = 0,
        ) -> CallToolResult:
            try:
                capped_limit = max(1, min(int(limit), 100))
                safe_offset = max(0, int(offset))

                def _work(c: StudioClient) -> dict[str, Any]:
                    items = c.gallery(project_id=project_id, query=query)
                    all_items = items if isinstance(items, list) else []
                    total = len(all_items)
                    sliced = all_items[safe_offset : safe_offset + capped_limit]
                    has_more = (safe_offset + len(sliced)) < total
                    return {
                        "total": total,
                        "returned": len(sliced),
                        "offset": safe_offset,
                        "limit": capped_limit,
                        "has_more": has_more,
                        **({"next_offset": safe_offset + len(sliced)} if has_more else {}),
                        "items": sliced,
                    }

                return _reply(await _run(_work), tool_name="gallery_search")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="asset_get",
            description=(
                "Fetch a Studio asset by asset_id. Returns inline ImageContent preview thumbnail (when image) "
                "and optionally saves original bytes to out_path."
            ),
            annotations=_RO_LOCAL,
        )
        async def asset_get(
            asset_id: str,
            out_path: str | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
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
                "List available image reverse / prompt extraction models (WD14 taggers, VLMs), output styles, "
                "eligible compute specs, and Hugging Face Space cloud tagger settings."
            ),
            annotations=_RO_LOCAL,
        )
        async def image_reverse_catalog(
            provider: Literal["hf_space", "colab", "mock"] = "hf_space",
            account_id: str | None = None,
            project_id: str | None = None,
        ) -> CallToolResult:
            try:
                data = await _run(
                    lambda c: c.reverse_catalog(provider=provider, account_id=account_id, project_id=project_id)
                )
                return _reply(data, tool_name="image_reverse_catalog")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="instance_list",
            description="List active GPU instances across creation and native pools (set include_all=True for deleted history; paginated).",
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
            name="generate_run",
            description=(
                "Submit a Creation Mode image/video generation job. Automatically resolves prompt/negative/seed parameter "
                "names and uploads local reference images (`refs`). For >15-digit 53-bit seeds, pass `seed` (or seed keys "
                "in `params`) as a decimal string to prevent host JSON float rounding. Defaults to 90s wait (capped "
                "at 300s) with inline ImageContent preview thumbnails; if still running at timeout, returns timed_out=True "
                "+ job_id so you can resume with job_status without duplicating compute. Use provider='mock' for zero-cost dry runs."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def generate_run(
            workflow: str,
            prompt: str | None = None,
            negative: str | None = None,
            seed: int | str | None = None,
            params: dict[str, Any] | None = None,
            refs: dict[str, str] | None = None,
            ref_asset_ids: dict[str, str] | None = None,
            version: str | None = None,
            project_id: str | None = None,
            provider: Literal["colab", "mock"] = "colab",
            gpu: str | None = None,
            lifecycle: Literal["save", "batch", "smart", "retain"] | None = None,
            account_id: str | None = None,
            instance_id: str | None = None,
            idempotency_key: str | None = None,
            wait: bool = True,
            wait_seconds: float | None = None,
            max_attempts: int | None = None,
            out_dir: str | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            full: bool = False,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds)

                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
                    job = submit_generation_job(
                        c,
                        workflow,
                        version=version,
                        project_id=project_id,
                        provider=provider,
                        gpu=gpu,
                        lifecycle=lifecycle,
                        account_id=account_id,
                        instance_id=instance_id,
                        prompt=prompt,
                        negative=negative,
                        seed=seed,
                        params=params,
                        refs=refs,
                        ref_asset_ids=ref_asset_ids,
                        max_attempts=max_attempts,
                        idempotency_key=idempotency_key,
                    )
                    if not wait:
                        return {"outputs": [], "job": summarize_job_detail(job, full=full)}, []

                    on_progress = _make_progress_callback(ctx, f"gen:{str(job['id'])[:8]}")
                    try:
                        final_job = c.wait_job(
                            job["id"],
                            timeout=timeout,
                            max_attempts=max_attempts,
                            on_progress=on_progress,
                        )
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            latest = exc.detail if isinstance(exc.detail, dict) else job
                            ma_part = f", max_attempts={max_attempts}" if max_attempts is not None else ""
                            return (
                                {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "resume_hint": (
                                        f"Generation is still running; DO NOT re-submit. "
                                        f"Call job_status(job_id={job['id']!r}, wait=True{ma_part}) to resume."
                                    ),
                                    "outputs": [],
                                    "job": summarize_job_detail(latest, full=full),
                                },
                                [],
                            )
                        raise

                    outputs: list[dict[str, Any]] = []
                    images: list[tuple[bytes, str]] = []
                    if final_job.get("state") == "completed":
                        outputs, images = _collect_job_outputs(
                            c,
                            final_job["id"],
                            out_dir=out_dir,
                            return_image=return_image,
                            image_max_dim=max_dim,
                        )
                    return {"outputs": outputs, "job": summarize_job_detail(final_job, full=full)}, images

                data, imgs = await _run(_work)
                return _reply(data, imgs, tool_name="generate_run")
            except Exception as exc:
                return _err(exc)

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
                "Extract prompt/tags from an image (local file_path, Studio asset_id, or image url). "
                "Defaults to free cloud Hugging Face Space WD14 tagger (provider='hf_space'); also supports "
                "provider='colab' (VLM/WD14 on Colab GPU, can reuse warm instance) or provider='mock' for dry runs. "
                "Also returns any embedded A1111/ComfyUI metadata detected during staging."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def image_reverse_run(
            file_path: str | None = None,
            asset_id: str | None = None,
            url: str | None = None,
            model_key: str = "wd14-eva02-large-v3",
            tag_model_key: str | None = None,
            provider: Literal["hf_space", "colab", "mock"] = "hf_space",
            output_style: str = "danbooru_tags",
            target_mode: Literal["create_new", "reuse_instance", "hf_space"] | None = None,
            target_instance_id: str | None = None,
            gpu: str | None = None,
            account_id: str | None = None,
            project_id: str | None = None,
            workflow_id: str | None = None,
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
                        project_id=project_id,
                        model_key=model_key,
                        tag_model_key=tag_model_key,
                        provider=provider,
                        output_style=output_style,
                        target_mode=target_mode,
                        target_instance_id=target_instance_id,
                        gpu=gpu,
                        account_id=account_id,
                        workflow_id=workflow_id,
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

    if _enabled("generate", "admin"):

        @mcp.tool(
            name="instance_manage",
            description=(
                "Manage a GPU instance: action='stop' releases the runtime; action='transfer_preview' checks "
                "domain transfer across native, creation, and ephemeral (smoke) pools (target_pool optional); "
                "action='transfer' executes the domain transfer with optional creation_options/native_options/"
                "retain_idle_minutes and wait=True to poll transfer_job_id until complete."
            ),
            annotations=_DESTRUCTIVE,
        )
        async def instance_manage(
            instance_id: str,
            action: Literal["stop", "transfer_preview", "transfer"],
            target_pool: Literal["creation", "native", "ephemeral"] | None = None,
            retain_idle_minutes: int | None = None,
            creation_options: dict[str, Any] | None = None,
            native_options: dict[str, Any] | None = None,
            expected_version: int | None = None,
            idempotency_key: str | None = None,
            wait: bool = False,
            wait_seconds: float | None = None,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds)

                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "stop":
                        return c.stop_instance(instance_id, idempotency_key=idempotency_key)
                    if action == "transfer_preview":
                        return c.transfer_instance_preview(instance_id, target_pool)
                    if not target_pool:
                        raise StudioClientError("transfer 需要提供 target_pool", code="CLI_INPUT")
                    payload = build_transfer_payload(
                        target_pool,
                        retain_idle_minutes=retain_idle_minutes,
                        creation_options=creation_options,
                        native_options=native_options,
                        expected_version=expected_version,
                    )
                    res = c.transfer_instance(
                        instance_id,
                        payload,
                        idempotency_key=idempotency_key,
                    )
                    transfer_job_id = res.get("transfer_job_id") or res.get("job_id") if isinstance(res, dict) else None
                    if not wait or not transfer_job_id:
                        return res
                    on_progress = _make_progress_callback(ctx, f"transfer:{str(transfer_job_id)[:8]}")
                    try:
                        final_job = c.wait_job(
                            str(transfer_job_id),
                            timeout=timeout,
                            on_progress=on_progress,
                        )
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            latest = exc.detail if isinstance(exc.detail, dict) else {}
                            return {
                                "timed_out": True,
                                "still_running": True,
                                "effective_wait_seconds": timeout,
                                "resume_hint": (
                                    f"Transfer job is still running; DO NOT re-submit. "
                                    f"Call job_status(job_id={str(transfer_job_id)!r}, wait=True) to resume."
                                ),
                                "transfer": res,
                                "job": summarize_job_detail(latest) if latest else {"id": transfer_job_id},
                            }
                        raise
                    return {
                        "transfer": res,
                        "job": summarize_job_detail(final_job),
                    }

                return _reply(await _run(_work), tool_name="instance_manage")
            except Exception as exc:
                return _err(exc)

    # ══════════════════════════════════════════════════════════════════════════
    # TOOLSET: native (Native ComfyUI lifecycle, model prep, execution, debug)
    # ══════════════════════════════════════════════════════════════════════════

    if _enabled("native", "readonly"):

        @mcp.tool(
            name="native_status",
            description=(
                "Get Native ComfyUI session status (compact by default), optionally including VRAM/RAM telemetry "
                "or full lifecycle events."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_status(
            include_telemetry: bool = False,
            refresh_telemetry: bool = False,
            include_events: bool = False,
            full: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    st = summarize_native_status(c.native_status(), include_events=include_events, full=full)
                    if include_telemetry:
                        return {"status": st, "telemetry": c.native_telemetry(refresh=refresh_telemetry)}
                    return st if isinstance(st, dict) else {"status": st}

                return _reply(await _run(_work), tool_name="native_status")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_diagnose",
            description=(
                "Inspect Native ComfyUI without SSH: action='queue' (running/pending prompt IDs), "
                "'logs' (tail runtime logs), 'plugins' (persisted + live Manager extensions), "
                "'object_info' (node specs or class names), or 'history' (execution history)."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_diagnose(
            action: Literal["queue", "logs", "plugins", "object_info", "history"],
            tail: int = 200,
            include_live_plugins: bool = True,
            nodes: list[str] | None = None,
            keys_only: bool = False,
            prompt_id: str | None = None,
            max_items: int | None = None,
            full: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "queue":
                        return summarize_native_queue(c.native_queue(), full=full)
                    if action == "logs":
                        return c.native_logs(tail=tail)
                    if action == "plugins":
                        return c.native_plugins(include_live=include_live_plugins)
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
            name="native_workflows_read",
            description=(
                "List saved Native ComfyUI workflows (action='list', supports query/limit/offset pagination), "
                "pull one by relative name (action='pull'), or compute/compare recipe fingerprints across BOTH "
                "Native ComfyUI and Creation Mode workflows (action='fingerprint', include_creation=True by default)."
            ),
            annotations=_RO_LOCAL,
        )
        async def native_workflows_read(
            action: Literal["list", "pull", "fingerprint"] = "list",
            name: str | None = None,
            refresh: bool = False,
            out_path: str | None = None,
            compare_path: str | None = None,
            compare_workflow: dict[str, Any] | None = None,
            include_creation: bool = True,
            creation_state: str | None = "published",
            query: str | None = None,
            limit: int = 30,
            offset: int = 0,
            full: bool = False,
        ) -> CallToolResult:
            try:
                capped_limit = max(1, min(int(limit), 200))
                safe_offset = max(0, int(offset))

                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "list":
                        raw = c.native_workflows_list(refresh=refresh)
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
                                ]
                            total = len(wf_rows)
                            sliced = wf_rows[safe_offset : safe_offset + capped_limit]
                            has_more = (safe_offset + len(sliced)) < total
                            if not full:
                                sliced = [
                                    {
                                        k: w[k]
                                        for k in ("source", "path", "name", "display_name", "category", "node_count", "size", "updated_at")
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
                            include_creation=include_creation,
                            creation_state=creation_state,
                            query=query,
                            limit=capped_limit,
                            offset=safe_offset,
                            full=full,
                        )
                    if not name:
                        raise StudioClientError("pull 操作需要提供 name（例如 demo.json）", code="CLI_INPUT")
                    raw_bytes, meta = c.native_workflows_pull(name)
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
            name="native_start",
            description=(
                "Start a Native ComfyUI Colab GPU session. Confirm GPU spec and CU budget with user first. "
                "Defaults to 180s wait (capped at 300s); returns timed_out=True + status when still booting."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def native_start(
            gpu: str | None = None,
            storage: Literal["local", "drive_mount"] | None = None,
            account_id: str | None = None,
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

                def _work(c: StudioClient) -> dict[str, Any]:
                    payload: dict[str, Any] = {}
                    if gpu:
                        payload["spec"] = gpu_spec(gpu)
                    if storage:
                        payload["model_storage_mode"] = storage
                    if account_id:
                        payload["account_id"] = account_id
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
                                "resume_hint": "Native ComfyUI is still booting; poll with native_status() instead of calling native_start again.",
                                "started": started,
                                "status": summarize_native_status(exc.detail),
                            }
                        raise

                return _reply(await _run(_work), tool_name="native_start")
            except Exception as exc:
                return _err(exc)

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
                "Push a workflow JSON (local file_path or inline workflow dict) to Native ComfyUI userdata/Drive "
                "and verify SHA-256 / JSON readback parity."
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
                    return c.native_workflows_push(
                        target_name,
                        raw_bytes,
                        overwrite=overwrite,
                        refresh=refresh,
                        via_userdata=via_userdata,
                        sync_local=sync_path,
                    )

                return _reply(await _run(_work), tool_name="native_workflow_push")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="native_control",
            description=(
                "Control an active Native ComfyUI instance: action='free_memory', 'interrupt', 'queue_clear', "
                "'queue_delete' (pass delete_ids), or 'restart'."
            ),
            annotations=_DESTRUCTIVE,
        )
        async def native_control(
            action: Literal["free_memory", "interrupt", "queue_clear", "queue_delete", "restart"],
            prompt_id: str | None = None,
            delete_ids: list[str] | None = None,
            instance_id: str | None = None,
        ) -> CallToolResult:
            try:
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
                    return c.native_restart(instance_id=instance_id)

                return _reply(await _run(_work), tool_name="native_control")
            except Exception as exc:
                return _err(exc)

    # ══════════════════════════════════════════════════════════════════════════
    # TOOLSET: onboarding (M1-M5: models, workflow scaffold/publish, relay APIs)
    # ══════════════════════════════════════════════════════════════════════════

    if _enabled("onboarding", "readonly"):

        @mcp.tool(
            name="models_list",
            description=(
                "List models in Studio Model Library (compact paginated summary by default; supports batch exact/basename "
                "lookup via filenames=[...], lightweight filenames_only=True, and limit/offset pagination) and optionally active transfer tasks."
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
            limit: int = 30,
            offset: int = 0,
            summary: bool = True,
            include_tasks: bool = False,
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
                    )
                    out = data if isinstance(data, dict) else {"items": data}
                    if include_tasks:
                        out = {**out, "tasks": c.list_model_tasks()}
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
                "action='search' searches Hugging Face & Civitai (with include_nsfw=True by default, "
                "optional creator/username filter, source filter, and model_type filter); "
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
            include_nsfw: bool = True,
            creator: str | None = None,
            source: Literal["all", "civitai", "huggingface"] | None = None,
            limit: int = 20,
            max_files_per_url: int | None = None,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "search":
                        if not (query and query.strip()) and not (creator and creator.strip()):
                            raise StudioClientError("search 操作需要提供 query 或 creator", code="CLI_INPUT")
                        return c.search_models(
                            query or "",
                            include_nsfw=include_nsfw,
                            creator=creator,
                            source=source,
                            model_type=model_type,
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
                        return c.search_hf_files(
                            repo_id=repo_id,
                            repo_ids=repo_ids,
                            query=query or "",
                            filenames=filenames,
                            model_type=model_type,
                            revision=revision,
                            repo_type=repo_type,
                            limit=limit,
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
                "Read-only check & redacted status for SillyTavern Native Relay (M3) or Creation Relay (M5) APIs. "
                "Secrets (path_code / tokenized URLs) are ALWAYS redacted."
            ),
            annotations=_RO_LOCAL,
        )
        async def relay_api_check(
            kind: Literal["native", "creation"],
            action: Literal["status", "check"] = "status",
            workflow_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            key_id: str | None = None,
            weak: bool = False,
            check_live_nodes: bool = True,
            summary: bool = True,
            substitute: bool | None = None,
            prompt: str = "sample verification prompt",
            negative: str = "",
            nl: str | None = None,
            seed: int | str = DEFAULT_LARGE_SEED,
            width: int = 1024,
            height: int = 1024,
        ) -> CallToolResult:
            try:
                resolved_seed = coerce_int_seed(seed, field_name="seed")
                if resolved_seed is None:
                    resolved_seed = DEFAULT_LARGE_SEED

                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "status":
                        if kind == "native":
                            return redact_api_access(c.native_api_settings())
                        return summarize_creation_api_status(
                            c.creation_api_status(),
                            show_secrets=False,
                            full=not summary,
                        )
                    graph = load_workflow_input(workflow_path=workflow_path, workflow=workflow, unwrap_prompt=True)
                    if kind == "native":
                        eff_key = "__weak__" if weak else key_id
                        res = c.native_api_check(
                            graph,
                            key_id=eff_key,
                            check_live_nodes=check_live_nodes,
                            generate_template=False,
                        )
                        return summarize_native_api_check(res) if summary and isinstance(res, dict) else res

                    did_sub = False
                    should_sub = has_st_placeholders(graph) if substitute is None else bool(substitute)
                    sample_values: dict[str, Any] | None = None
                    if should_sub:
                        did_sub = True
                        sample_values = {
                            "prompt": prompt,
                            "negative": negative,
                            **({"nl": nl} if nl is not None else {}),
                            "seed": resolved_seed,
                            "width": width,
                            "height": height,
                        }
                        graph = substitute_st_placeholders(
                            graph,
                            prompt=prompt,
                            negative=negative,
                            nl=nl,
                            seed=resolved_seed,
                            width=width,
                            height=height,
                        )
                    eff_key = "__weak_default__" if weak else key_id
                    res = c.creation_api_check(graph, key_id=eff_key)
                    if isinstance(res, dict):
                        payload_out = {
                            **res,
                            "substituted": did_sub,
                            **({"sample_values": sample_values} if sample_values is not None else {}),
                        }
                        return summarize_creation_api_check(payload_out, full=not summary)
                    return {"result": res}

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
                "detects (dry_run=True) or safely merges (dry_run=False) duplicate library rows pointing to the same "
                "physical Drive file + SHA-256 without touching Drive. Wait defaults to 180s (capped at 300s)."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def models_ingest(
            action: Literal["add", "prepare", "cancel_task", "deduplicate"] = "add",
            url: str | None = None,
            model_type: str | None = None,
            filename: str | None = None,
            sha256: str | None = None,
            items: list[dict[str, Any]] | None = None,
            model_id: str | None = None,
            prepare_action: Literal["prepare", "verify"] = "prepare",
            task_id: str | None = None,
            dry_run: bool = True,
            no_prepare: bool = False,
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
                            }
                        )
                    if url:
                        specs.append(
                            {
                                "url": url,
                                "model_type": model_type,
                                "filename": filename,
                                "sha256": sha256,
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
            name="workflow_scaffold",
            description=(
                "M4 scaffold: generate a Creation Mode workflow draft + node/model compliance report from a "
                "ComfyUI API graph (local workflow_path or inline workflow dict). Automatically normalizes "
                "HF subpath display names, fills a clean default description, and sets adaptive steps/cfg bounds; "
                "optionally pass model_display_name / description / modality explicitly. Use from_native=True "
                "while Native ComfyUI is warm to auto-fetch exact live /object_info."
            ),
            annotations=_MUTATE_SAFE,
        )
        async def workflow_scaffold(
            workflow_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            from_native: bool = False,
            object_info_path: str | None = None,
            object_info: dict[str, Any] | None = None,
            workflow_key: str | None = None,
            model_id: str | None = None,
            model_display_name: str | None = None,
            version: str = "1.0.0",
            title: str | None = None,
            description: str | None = None,
            modality: Literal["image", "video"] | None = None,
            gpu: str = "L4",
            param_preset: Literal["standard", "full"] = "standard",
            out_path: str | None = None,
            full: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    graph = load_workflow_input(workflow_path=workflow_path, workflow=workflow, unwrap_prompt=False)
                    payload: dict[str, Any] = {
                        "api_graph": graph,
                        "from_native": from_native,
                        "version": version,
                        "param_preset": param_preset,
                    }
                    if object_info is not None:
                        payload["object_info"] = object_info
                    elif object_info_path:
                        payload["object_info"] = load_json_file(object_info_path)
                    if workflow_key:
                        payload["workflow_key"] = workflow_key
                    if model_id:
                        payload["model_id"] = model_id
                    if model_display_name:
                        payload["model_display_name"] = model_display_name
                    if title:
                        payload["title"] = title
                    if description:
                        payload["description"] = description
                    if modality:
                        payload["modality"] = modality
                    if gpu:
                        payload["compute_spec"] = gpu_spec(gpu)
                    result = c.scaffold_workflow(payload)
                    compact_report = summarize_scaffold_report(result.get("report"), full=full)
                    if out_path and isinstance(result.get("draft"), dict):
                        dest = Path(out_path)
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_text(json.dumps(result["draft"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                        return {"saved_to": str(dest.resolve()), "report": compact_report}
                    if not full and isinstance(result, dict):
                        return {**result, "report": compact_report}
                    return result

                return _reply(await _run(_work), tool_name="workflow_scaffold")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="workflow_draft_manage",
            description=(
                "M4 draft management: action='upsert' imports or updates an unpublished draft (and validates it); "
                "'validate' validates workflow_id; 'deps' inspects model dependencies; 'delete' deletes a draft."
            ),
            annotations=_MUTATE_SAFE,
        )
        async def workflow_draft_manage(
            action: Literal["upsert", "validate", "deps", "delete"],
            draft_path: str | None = None,
            draft: dict[str, Any] | None = None,
            workflow_id: str | None = None,
            auto_validate: bool = True,
            full: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    if action == "upsert":
                        bundle = load_workflow_input(workflow_path=draft_path, workflow=draft, unwrap_prompt=False)
                        raw = c.upsert_workflow_draft(bundle, workflow_id=workflow_id, auto_validate=auto_validate)
                        return summarize_workflow_upsert(raw, full=full)
                    if not workflow_id:
                        raise StudioClientError(f"{action} 操作需要提供 workflow_id", code="CLI_INPUT")
                    if action == "validate":
                        val = c.validate_workflow(workflow_id)
                        return val if full or not isinstance(val, dict) else summarize_workflow_row(val)
                    if action == "deps":
                        return c.workflow_dependencies(workflow_id)
                    return c.delete_workflow(workflow_id)

                return _reply(await _run(_work), tool_name="workflow_draft_manage")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="workflow_review_publish",
            description=(
                "M4 review & publish: action='review' approves model (unless skip_model=True) and workflow; "
                "action='publish' optionally accepts smoke_job_id and publishes the workflow."
            ),
            annotations=_DESTRUCTIVE,
        )
        async def workflow_review_publish(
            workflow_id: str,
            action: Literal["review", "publish"],
            skip_model: bool = False,
            smoke_job_id: str | None = None,
            full: bool = False,
        ) -> CallToolResult:
            try:
                def _work(c: StudioClient) -> dict[str, Any]:
                    wf = resolve_workflow_row(c, workflow_id)
                    if action == "review":
                        model_review = None
                        if not skip_model:
                            models = c.list_registered_models()
                            model_row = next((m for m in models if m.get("model_id") == wf.get("model_id")), None)
                            if model_row and not (model_row.get("review_approved") and model_row.get("license_accepted")):
                                model_review = c.review_model(model_row["id"], confirmed=True, license_accepted=True)
                        wf_review = c.review_workflow(wf["id"], confirmed=True)
                        return summarize_workflow_review(model_review, wf_review, full=full)
                    accepted = c.accept_smoke(wf["id"], smoke_job_id, confirmed=True) if smoke_job_id else None
                    published = c.publish_workflow(wf["id"], confirmed=True)
                    return summarize_workflow_publish(accepted, published, full=full)

                return _reply(await _run(_work), tool_name="workflow_review_publish")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="workflow_smoke",
            description=(
                "M4 real GPU smoke test for a reviewed workflow draft. Always confirm GPU spec, target account, "
                "and CU budget with the user first. Supports reusing an online ephemeral/standby instance via "
                "`instance_id`/`requested_instance_id` and keeping it alive via `retain_after_smoke=True`. "
                "For >15-digit 53-bit seeds in `params`, pass them as decimal strings to avoid float rounding. "
                "Defaults to 180s wait (capped at 300s) and compact job detail (pass full=True for raw). "
                "Returns outputs + inline ImageContent thumbnails for visual review."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def workflow_smoke(
            workflow_id: str,
            gpu: str | None = None,
            account_id: str | None = None,
            project_id: str | None = None,
            params: dict[str, Any] | None = None,
            refs: dict[str, str] | None = None,
            instance_id: str | None = None,
            requested_instance_id: str | None = None,
            retain_after_smoke: bool = False,
            preserve_original_images: bool | None = None,
            idempotency_key: str | None = None,
            wait: bool = True,
            wait_seconds: float | None = None,
            max_attempts: int | None = None,
            out_dir: str | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            full: bool = False,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                timeout = _wait_budget(wait_seconds, long_running=True)
                req_inst = (requested_instance_id or "").strip() or None
                alias_inst = (instance_id or "").strip() or None
                if req_inst and alias_inst and req_inst != alias_inst:
                    raise StudioClientError("instance_id 与 requested_instance_id 不一致", code="CLI_INPUT")
                target_instance_id = req_inst or alias_inst

                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
                    wf = resolve_workflow_row(c, workflow_id)
                    resolved_project = c.ensure_project(project_id)
                    merged_params = coerce_workflow_params(wf, params)
                    asset_ids: list[str] = []
                    for param_key, file_path in (refs or {}).items():
                        uploaded = c.upload_asset(resolved_project, file_path)
                        aid = uploaded["id"]
                        merged_params[param_key] = aid
                        asset_ids.append(aid)
                    spec = {"key": gpu_spec(gpu)} if gpu else None
                    job = c.real_smoke(
                        wf["id"],
                        project_id=resolved_project,
                        params=merged_params,
                        asset_ids=asset_ids,
                        spec=spec,
                        account_id=account_id,
                        requested_instance_id=target_instance_id,
                        retain_after_smoke=retain_after_smoke,
                        preserve_original_images=preserve_original_images,
                        max_allocation_attempts=max_attempts,
                        idempotency_key=idempotency_key,
                    )
                    if not wait:
                        return {"outputs": [], "job": summarize_job_detail(job, full=full)}, []
                    on_progress = _make_progress_callback(ctx, f"smoke:{str(job['id'])[:8]}")
                    try:
                        final_job = c.wait_job(
                            job["id"],
                            timeout=timeout,
                            wait_lease_deleted=not retain_after_smoke,
                            max_attempts=max_attempts,
                            on_progress=on_progress,
                        )
                    except StudioClientError as exc:
                        if exc.code in {"WAIT_TIMEOUT", "WAIT_LEASE_TIMEOUT"}:
                            latest = (
                                exc.detail["job"]
                                if isinstance(exc.detail, dict) and isinstance(exc.detail.get("job"), dict)
                                else (exc.detail if isinstance(exc.detail, dict) else job)
                            )
                            ma_part = f", max_attempts={max_attempts}" if max_attempts is not None else ""
                            return (
                                {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "resume_hint": (
                                        f"Smoke job is still running; DO NOT re-submit. "
                                        f"Call job_status(job_id={job['id']!r}, wait=True{ma_part}) to resume."
                                    ),
                                    "outputs": [],
                                    "job": summarize_job_detail(latest, full=full),
                                },
                                [],
                            )
                        raise
                    outputs: list[dict[str, Any]] = []
                    images: list[tuple[bytes, str]] = []
                    if final_job.get("state") == "completed":
                        outputs, images = _collect_job_outputs(
                            c,
                            final_job["id"],
                            out_dir=out_dir,
                            return_image=return_image,
                            image_max_dim=max_dim,
                        )
                    return {"outputs": outputs, "job": summarize_job_detail(final_job, full=full)}, images

                data, imgs = await _run(_work)
                return _reply(data, imgs, tool_name="workflow_smoke")
            except Exception as exc:
                return _err(exc)

        @mcp.tool(
            name="relay_api_manage",
            description=(
                "M3 & M5 SillyTavern Relay API operations: "
                "'native_template' (generate ST native template), 'native_test' (E2E run on /comfy/native), "
                "'creation_export' (export ST creation template + unique match check), "
                "'creation_authorize' (add/remove workflow IDs on a creation API key), "
                "'creation_warmup' (warm up published workflow), 'creation_test' (E2E run on /comfy/creation)."
            ),
            annotations=_MUTATE_CLOUD,
        )
        async def relay_api_manage(
            action: Literal[
                "native_template",
                "native_test",
                "creation_export",
                "creation_authorize",
                "creation_warmup",
                "creation_test",
            ],
            workflow_id: str | None = None,
            workflow_path: str | None = None,
            workflow: dict[str, Any] | None = None,
            key_id: str | None = None,
            weak: bool = False,
            add_workflow_ids: list[str] | None = None,
            remove_workflow_ids: list[str] | None = None,
            prompt_prefix: str = "",
            prompt_nl_position: Literal["before", "after", "none"] = "before",
            negative_prefix: str = "",
            keep_negative_base: bool = False,
            include_prompt: bool = True,
            include_negative: bool = True,
            include_seed: bool = True,
            include_width: bool = True,
            include_height: bool = True,
            check_live_nodes: bool = True,
            prompt: str = "a quiet studio test scene",
            negative: str = "",
            nl: str | None = None,
            seed: int | str | None = None,
            width: int | None = None,
            height: int | None = None,
            out_path: str | None = None,
            out_dir: str | None = None,
            wait: bool = True,
            wait_seconds: float | None = None,
            return_image: Literal["thumbnail", "none"] = "thumbnail",
            full: bool = False,
            ctx: Context | None = None,
        ) -> CallToolResult:
            try:
                is_long = action in {"creation_warmup", "creation_test"}
                timeout = _wait_budget(wait_seconds, long_running=is_long)
                resolved_seed = coerce_int_seed(seed, field_name="seed")

                def _work(c: StudioClient) -> tuple[dict[str, Any], list[tuple[bytes, str]]]:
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
                        )
                        saved_to: str | None = None
                        if out_path and isinstance(res.get("template"), dict):
                            dest = Path(out_path)
                            dest.parent.mkdir(parents=True, exist_ok=True)
                            dest.write_text(json.dumps(res["template"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                            saved_to = str(dest.resolve())
                        return summarize_native_api_template(res, saved_to=saved_to, full=full), []

                    if action == "native_test":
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

                    if action == "creation_export":
                        if not workflow_id:
                            raise StudioClientError("creation_export 需要提供 workflow_id（或 workflow_key）", code="CLI_INPUT")
                        export_seed = resolved_seed if resolved_seed is not None else DEFAULT_LARGE_SEED
                        return (
                            export_creation_api_template(
                                c,
                                workflow_id,
                                out_path=out_path,
                                key_id=key_id,
                                weak=weak,
                                prompt_prefix=prompt_prefix,
                                prompt_nl_position=prompt_nl_position,
                                negative_prefix=negative_prefix,
                                keep_negative_base=keep_negative_base,
                                include_prompt=include_prompt,
                                include_negative=include_negative,
                                include_width=include_width,
                                include_height=include_height,
                                include_seed=include_seed,
                                width=width,
                                height=height,
                                seed=export_seed,
                                full=full,
                            ),
                            [],
                        )

                    if action == "creation_authorize":
                        if not key_id:
                            raise StudioClientError("creation_authorize 需要提供 key_id", code="CLI_INPUT")
                        status = c.creation_api_status()
                        key_row = next((k for k in (status.get("keys") or []) if k.get("id") == key_id), None)
                        if not key_row:
                            raise StudioClientError(f"找不到创作 API Key：{key_id}", code="KEY_NOT_FOUND")
                        wf_ids = list(key_row.get("workflow_ids") or [])
                        for wid in add_workflow_ids or []:
                            resolved = resolve_workflow_row(c, wid)["id"]
                            if resolved not in wf_ids:
                                wf_ids.append(resolved)
                        for wid in remove_workflow_ids or []:
                            resolved = resolve_workflow_row(c, wid)["id"]
                            wf_ids = [item for item in wf_ids if item != resolved]
                        updated = c.creation_api_update_key(key_row["id"], name=key_row["name"], workflow_ids=wf_ids)
                        return redact_api_access(updated), []

                    if action == "creation_warmup":
                        if not workflow_id:
                            raise StudioClientError("creation_warmup 需要提供 workflow_id（或 workflow_key）", code="CLI_INPUT")
                        wf = resolve_workflow_row(c, workflow_id)
                        started = c.creation_api_warmup(wf["id"])
                        if wait and started.get("id"):
                            try:
                                c.wait_job(
                                    started["id"],
                                    timeout=timeout,
                                    on_progress=_make_progress_callback(ctx, f"warmup:{str(started['id'])[:8]}"),
                                )
                                return c.creation_api_warmup_status(started["id"]), []
                            except StudioClientError as exc:
                                if exc.code == "WAIT_TIMEOUT":
                                    latest = exc.detail if isinstance(exc.detail, dict) else started
                                    return (
                                        {
                                            "timed_out": True,
                                            "still_running": True,
                                            "effective_wait_seconds": timeout,
                                            "resume_hint": f"Warmup still running; call job_status(job_id={started['id']!r}, wait=True).",
                                            "job": summarize_job_detail(latest, full=full),
                                        },
                                        [],
                                    )
                                raise
                        return started, []

                    # creation_test
                    graph = load_workflow_input(workflow_path=workflow_path, workflow=workflow, unwrap_prompt=True)
                    resolved_wf_id = resolve_workflow_row(c, workflow_id)["id"] if workflow_id else None
                    try:
                        res = c.creation_api_test(
                            graph,
                            prompt=prompt,
                            negative=negative,
                            nl=nl,
                            seed=resolved_seed if resolved_seed is not None else 42,
                            width=width if width is not None else 1024,
                            height=height if height is not None else 1024,
                            workflow_id=resolved_wf_id,
                            key_id=key_id,
                            out_dir=out_dir,
                            timeout=timeout,
                            on_progress=_make_progress_callback(ctx, "creation-api-test"),
                        )
                    except StudioClientError as exc:
                        if exc.code == "WAIT_TIMEOUT":
                            pid = (exc.detail or {}).get("prompt_id") if isinstance(exc.detail, dict) else None
                            hint = (
                                f"Creation API test is still running; call job_status(job_id={pid!r}, wait=True) to resume."
                                if pid
                                else (
                                    "Creation API test is still running; check job_list(active_only=True) "
                                    "and resume with job_status()."
                                )
                            )
                            return (
                                {
                                    "timed_out": True,
                                    "still_running": True,
                                    "effective_wait_seconds": timeout,
                                    "prompt_id": pid,
                                    "job_id": pid,
                                    "resume_hint": hint,
                                },
                                [],
                            )
                        raise
                    imgs = (
                        _collect_comfy_outputs_images(
                            c, res, view_path="/comfy/creation/view", return_image=return_image, image_max_dim=max_dim
                        )
                        if res.get("status") == "success"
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
        "studio://workflows",
        name="Published Workflows",
        description="Ultra-slim summary of published Creation Mode workflows and their base models / LoRAs.",
        mime_type="application/json",
    )
    async def resource_workflows() -> str:
        data = await _run(lambda c: list_workflows_data(c, state="published", limit=30))
        return _resource_json(data, name="workflows")

    @mcp.resource(
        "studio://workflows/{workflow_key}/schema",
        name="Workflow Parameter Schema",
        description="Exact parameter schema for a given workflow_key or workflow ID.",
        mime_type="application/json",
    )
    async def resource_workflow_schema(workflow_key: str) -> str:
        def _work(c: StudioClient) -> dict[str, Any]:
            row = resolve_workflow_row(c, workflow_key)
            return c.workflow_schema(row["id"])

        return _resource_json(await _run(_work), name="workflow_schema")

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
        description="Active GPU instances across creation and native pools.",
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

    # ══════════════════════════════════════════════════════════════════════════
    # MCP PROMPTS (Distilled SOPs from studio-generate & studio-workflow-onboarding)
    # ══════════════════════════════════════════════════════════════════════════

    @mcp.prompt(
        name="studio_generate_workflow",
        description="Guided daily image/video generation SOP with preflight, hot-instance reuse, and visual inspection.",
    )
    def prompt_generate(goal: str, workflow_hint: str = "") -> str:
        wf_line = f"Preferred workflow hint: `{workflow_hint}`.\n" if workflow_hint else ""
        return (
            f"Generate media in Colab GPU Studio for goal: {goal}\n"
            f"{wf_line}\n"
            "Follow this strict SOP:\n"
            "1. Preflight: Call `studio_status` and `studio_accounts_list(idle_only=True)`. Check CU budget, fuse guard, "
            "and reusable warm instances before booting a new GPU.\n"
            "2. Discover workflow: Call `workflow_list(state='published')` and `workflow_schema(workflow=...)` to inspect exact parameter keys/bounds.\n"
            "3. Submit: Call `generate_run(...)` with `return_image='thumbnail'`. Use `provider='mock'` for zero-cost dry runs if validating parameters first.\n"
            "4. Long-running safety: If `generate_run` returns `timed_out=True`, NEVER re-submit; resume with `job_status(job_id=..., wait=True)`.\n"
            "5. Visually inspect the returned inline preview image(s), report key parameters/seed, and iterate if needed.\n"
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
            "1. Call `image_reverse_catalog(provider='hf_space')` if needed to confirm model/style.\n"
            "2. Call `image_reverse_run(...)` (default free `provider='hf_space'` for WD14 tags; use `colab` only if user asks for VLM natural-language captioning and approves GPU cost).\n"
            "3. Check `staged.embedded_prompt` first (in case original PNG workflow/A1111 prompt metadata was preserved) alongside the inferred tags/caption.\n"
            "4. Present the cleaned prompt and ask/proceed with `generate_run` if regeneration was requested.\n"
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
        description="M3 SOP: Validate workflow in Native ComfyUI with fixed seed and generate/test SillyTavern Native Relay template.",
    )
    def prompt_onboard_m3(workflow_path: str, gpu: str = "L4") -> str:
        return (
            f"Run Milestone M3 (Native ComfyUI baseline + Native Relay SillyTavern API) for `{workflow_path}`.\n\n"
            f"1. Call `studio_status` and `native_status`. If not ready, confirm GPU spec (`{gpu}`) and CU budget with user, then call `native_start(gpu={gpu!r}, storage='local', wait=True)`.\n"
            "2. Call `native_run(workflow_path=..., prep=True, return_image='thumbnail')` with a fixed seed. If `timed_out=True`, resume with `native_wait(prompt_id=...)`.\n"
            "3. Visually inspect the returned baseline image for black frames, NaN artifacts, or broken wiring. Use `native_diagnose` (`logs`/`plugins`/`queue`/`object_info`) on failure.\n"
            "4. Call `relay_api_manage(action='native_template', workflow_path=...)` and verify with `relay_api_check(kind='native', action='check', ...)`.\n"
            "5. Run E2E verification via `relay_api_manage(action='native_test', ...)` and inspect the returned image before delivery.\n"
        )

    @mcp.prompt(
        name="studio_onboard_m4_creation",
        description="M4 SOP: Scaffold Creation Mode draft, replace non-allowlisted nodes with core nodes (same-seed A/B), review, real GPU smoke, and publish.",
    )
    def prompt_onboard_m4(workflow_path: str, workflow_key: str, model_id: str, gpu: str = "L4") -> str:
        return (
            f"Run Milestone M4 (Creation Mode adaptation & publish) for `{workflow_path}` "
            f"(key=`{workflow_key}`, model_id=`{model_id}`, gpu=`{gpu}`).\n\n"
            "1. While Native ComfyUI is still warm, call `workflow_scaffold(workflow_path=..., from_native=True, workflow_key=..., model_id=..., gpu=...)`.\n"
            "2. Inspect `report.dangerous_nodes` and `report.unsupported_custom_nodes`:\n"
            "   - Priority 1: Replace unsupported custom nodes with official ComfyUI core nodes and A/B test on the warm Native instance using the exact same seed (`native_run`), visually comparing baseline vs rewritten.\n"
            "   - Priority 2: If no equivalent core-node rewrite exists, STOP and present degradation choices to the user.\n"
            "3. Verify 53-bit seed max (`9007199254740991`), parameter exposure, and empty `missing_models`.\n"
            "4. Call `workflow_draft_manage(action='upsert', ...)` until validation passes.\n"
            "5. Call `workflow_review_publish(workflow_id=..., action='review')`.\n"
            "6. Confirm GPU spec, target idle account, and CU budget with user, then call `workflow_smoke(...)` with `return_image='thumbnail'`.\n"
            "7. Visually inspect the smoke image before calling `workflow_review_publish(workflow_id=..., action='publish', smoke_job_id=...)`.\n"
        )

    @mcp.prompt(
        name="studio_onboard_m5_creation_api",
        description="M5 SOP: Export SillyTavern Creation Relay template, verify unique match with 53-bit seed, authorize key, and E2E test.",
    )
    def prompt_onboard_m5(workflow_id: str, key_id: str = "") -> str:
        key_note = f"Target API key: `{key_id}`.\n" if key_id else ""
        return (
            f"Run Milestone M5 (Creation Relay SillyTavern API) for published workflow `{workflow_id}`.\n"
            f"{key_note}\n"
            "1. Call `relay_api_manage(action='creation_export', workflow_id=..., ...)` and confirm `check.status == 'matched'` with exactly 1 match.\n"
            "2. If key authorization was requested, call `relay_api_manage(action='creation_authorize', key_id=..., add_workflow_ids=[...])`.\n"
            "3. Call `relay_api_manage(action='creation_test', workflow_id=..., workflow=..., return_image='thumbnail')` and visually verify the output image.\n"
            "4. Never expose raw `path_code` or tokenized URLs; direct the user to copy secrets from the Studio Web UI if needed.\n"
        )

    return mcp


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
