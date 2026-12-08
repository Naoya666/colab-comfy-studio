"""Agent-friendly CLI (`ccs` / `studio-cli`) for Colab GPU Studio.

Outputs structured JSON to stdout and lightweight progress messages to stderr so
Coding Agents (T3 Code, Codex CLI, AGY CLI) and humans can drive model onboarding,
Native ComfyUI, Native/Creation SillyTavern APIs, and image generation without SSH.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from .client import (
    DEFAULT_LARGE_SEED,
    StudioClient,
    StudioClientError,
    has_st_placeholders,
    load_json_file,
    substitute_st_placeholders,
)
from .service import (
    ACTIVE_JOB_STATES as _ACTIVE_JOB_STATES,
)
from .service import (
    ACTIVE_MODEL_STATES as _ACTIVE_MODEL_STATES,
)
from .service import (
    CONFIG_PATH,
    add_single_model_item,
    api_graph_to_canvas,
    build_native_prep_payload,
    build_transfer_payload,
    coerce_workflow_params,
    export_creation_api_template,
    get_studio_status,
    gpu_spec,
    inspect_models_with_dedupe,
    list_accounts_data,
    list_models_data,
    list_native_workflow_fingerprints,
    list_workflows_data,
    read_config,
    redact_api_access,
    resolve_connection,
    resolve_workflow_row,
    submit_generation_job,
    submit_image_reverse_job,
    summarize_creation_api_check,
    summarize_creation_api_status,
    summarize_gallery_items,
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
    write_config,
)

_QUIET_PROGRESS = False
_PRE_RUNNING_JOB_STATES = frozenset({"queued", "validating", "waiting_for_capacity", "allocating"})


def _stderr(msg: str) -> None:
    if _QUIET_PROGRESS:
        return
    print(msg, file=sys.stderr, flush=True)


def _format_bytes(num: Any) -> str:
    if not isinstance(num, (int, float)) or isinstance(num, bool) or num < 0:
        return "?"
    units = ("B", "KB", "MB", "GB", "TB")
    val = float(num)
    for unit in units:
        if val < 1024.0 or unit == units[-1]:
            return f"{val:.1f} {unit}" if unit != "B" else f"{int(val)} B"
        val /= 1024.0
    return f"{val:.1f} TB"


class _ThrottledProgress:
    """Emit stderr progress lines on state changes or after min_interval seconds."""

    def __init__(self, *, min_interval: float = 10.0):
        self.min_interval = min_interval
        self._last_sig: Any = None
        self._last_emit: float = 0.0

    def emit(self, signature: Any, message: str, *, force: bool = False) -> None:
        now = time.monotonic()
        if force or signature != self._last_sig or (now - self._last_emit) >= self.min_interval:
            _stderr(message)
            self._last_sig = signature
            self._last_emit = now


def _make_native_start_logger() -> Any:
    printer = _ThrottledProgress(min_interval=10.0)

    def _log(s: dict[str, Any]) -> None:
        job = s.get("job") if isinstance(s.get("job"), dict) else {}
        ready = bool(s.get("ready"))
        state = s.get("state") or job.get("state")
        stage = s.get("stage") or job.get("stage")
        gpu = s.get("gpu_reported")
        sig = (ready, state, stage, gpu)
        parts = [f"ready={ready}", f"state={state}"]
        if stage:
            parts.append(f"stage={stage}")
        if gpu:
            parts.append(f"gpu={gpu}")
        printer.emit(sig, f"[native] {' '.join(parts)}", force=ready or state in {"failed", "cancelled"})

    return _log


def _make_native_prep_logger(ident: str) -> Any:
    printer = _ThrottledProgress(min_interval=10.0)
    short = str(ident)[:8]

    def _log(s: dict[str, Any]) -> None:
        state = s.get("state")
        models = s.get("models") if isinstance(s.get("models"), list) else []
        total_cnt = len(models)
        ready_cnt = sum(1 for m in models if isinstance(m, dict) and m.get("state") == "ready")
        failed_cnt = sum(1 for m in models if isinstance(m, dict) and m.get("state") == "failed")
        skipped_cnt = sum(1 for m in models if isinstance(m, dict) and m.get("state") == "skipped_disk_limit")
        active = [m for m in models if isinstance(m, dict) and m.get("state") == "downloading"]

        active_desc: list[str] = []
        pct_buckets: list[tuple[str, int]] = []
        for item in active[:3]:
            fname = Path(str(item.get("name") or "?")).name
            done_b = item.get("bytes")
            tot_b = item.get("total")
            if isinstance(done_b, (int, float)) and isinstance(tot_b, (int, float)) and tot_b > 0:
                pct = int(min(100, (done_b / tot_b) * 100))
                pct_buckets.append((fname, pct // 5))
                active_desc.append(f"{fname} {_format_bytes(done_b)}/{_format_bytes(tot_b)} ({pct}%)")
            else:
                pct_buckets.append((fname, -1))
                active_desc.append(fname)
        if len(active) > 3:
            active_desc.append(f"+{len(active) - 3} more")

        summary = [f"state={state}"]
        if total_cnt:
            summary.append(f"ready={ready_cnt}/{total_cnt}")
        if failed_cnt:
            summary.append(f"failed={failed_cnt}")
        if skipped_cnt:
            summary.append(f"disk_skipped={skipped_cnt}")
        line = f"[native-prep {short}] {' '.join(summary)}"
        if active_desc:
            line += " | downloading: " + ", ".join(active_desc)
        sig = (state, ready_cnt, failed_cnt, skipped_cnt, tuple(pct_buckets))
        printer.emit(sig, line, force=state in {"ready", "completed", "failed", "cancelled", "partial_disk_limit"})

    return _log


def _make_native_run_logger(prefix: str = "native-run") -> Any:
    printer = _ThrottledProgress(min_interval=10.0)

    def _log(p: dict[str, Any]) -> None:
        pid = str(p.get("prompt_id") or "")[:8]
        state = p.get("state") or "running"
        pos = p.get("queue_position")
        pending = p.get("queue_pending")
        elapsed = p.get("elapsed_s")
        parts = [f"state={state}"]
        if pos is not None:
            parts.append(f"pos={pos}")
        if pending is not None and state == "queued":
            parts.append(f"pending={pending}")
        if elapsed is not None:
            parts.append(f"elapsed={int(elapsed)}s")
        sig = (state, pos)
        printer.emit(sig, f"[{prefix} {pid}] {' '.join(parts)}")

    return _log


def _make_model_wait_logger(model_id: str) -> Any:
    printer = _ThrottledProgress(min_interval=10.0)
    short = str(model_id)[:8]

    def _log(m: dict[str, Any]) -> None:
        model_state = m.get("state")
        task = m.get("task") if isinstance(m.get("task"), dict) else {}
        task_state = task.get("state")
        done_b = task.get("bytes")
        tot_b = task.get("total")
        speed = task.get("speed")
        attempt = task.get("attempt")
        parts = [f"state={task_state or model_state}"]
        pct_bucket = -1
        if isinstance(done_b, (int, float)) and isinstance(tot_b, (int, float)) and tot_b > 0:
            pct = int(min(100, (done_b / tot_b) * 100))
            pct_bucket = pct // 5
            parts.append(f"{_format_bytes(done_b)}/{_format_bytes(tot_b)} ({pct}%)")
        elif isinstance(done_b, (int, float)) and done_b > 0:
            parts.append(_format_bytes(done_b))
        if isinstance(speed, (int, float)) and speed > 0:
            parts.append(f"{_format_bytes(speed)}/s")
        if isinstance(attempt, int) and attempt > 1:
            parts.append(f"attempt={attempt}")
        sig = (model_state, task_state, pct_bucket, attempt)
        printer.emit(
            sig,
            f"[model {short}] {' '.join(parts)}",
            force=model_state in {"ready", "failed", "cancelled"},
        )

    return _log


def _make_models_batch_wait_logger() -> Any:
    printer = _ThrottledProgress(min_interval=10.0)

    def _log(progress: dict[str, Any]) -> None:
        total = int(progress.get("total") or 0)
        ready = int(progress.get("ready") or 0)
        failed = int(progress.get("failed") or 0)
        cancelled = int(progress.get("cancelled") or 0)
        active = progress.get("active") if isinstance(progress.get("active"), list) else []
        parts = [f"ready={ready}/{total}"]
        if failed:
            parts.append(f"failed={failed}")
        if cancelled:
            parts.append(f"cancelled={cancelled}")
        active_desc: list[str] = []
        pct_buckets: list[tuple[str, int]] = []
        for item in active[:3]:
            fname = Path(str(item.get("filename") or item.get("id") or "?")).name
            task = item.get("task") if isinstance(item.get("task"), dict) else {}
            done_b = task.get("bytes")
            tot_b = task.get("total")
            if isinstance(done_b, (int, float)) and isinstance(tot_b, (int, float)) and tot_b > 0:
                pct = int(min(100, (done_b / tot_b) * 100))
                pct_buckets.append((fname, pct // 5))
                active_desc.append(f"{fname} {_format_bytes(done_b)}/{_format_bytes(tot_b)} ({pct}%)")
            else:
                pct_buckets.append((fname, -1))
                active_desc.append(f"{fname}({item.get('state')})")
        if len(active) > 3:
            active_desc.append(f"+{len(active) - 3} more")
        line = f"[models-wait] {' '.join(parts)}"
        if active_desc:
            line += " | " + ", ".join(active_desc)
        sig = (ready, failed, cancelled, tuple(pct_buckets))
        printer.emit(sig, line, force=(ready + failed + cancelled) >= total)

    return _log


def _make_job_wait_logger(prefix: str = "job") -> Any:
    printer = _ThrottledProgress(min_interval=10.0)

    def _log(j: dict[str, Any]) -> None:
        jid = str(j.get("id") or "")[:8]
        state = j.get("state")
        stage = j.get("stage")
        retry_info = j.get("allocation_retry") if isinstance(j.get("allocation_retry"), dict) else None
        attempt = retry_info.get("attempt") if retry_info else None
        retries_used = retry_info.get("retries_used") if retry_info else None
        last_err = retry_info.get("last_error_code") if retry_info else None
        parts = [f"state={state}"]
        if stage:
            parts.append(f"stage={stage}")
        in_alloc_phase = state in _PRE_RUNNING_JOB_STATES or not state
        show_retry = bool(retry_info and in_alloc_phase and (retry_info.get("active") or (retries_used or 0) > 0))
        if show_retry:
            if attempt is not None:
                parts.append(f"attempt={attempt}")
            if retries_used is not None:
                parts.append(f"retries={retries_used}")
            if last_err:
                parts.append(f"last_err={last_err}")
        sig = (state, stage, attempt if show_retry else None, retries_used if show_retry else None, last_err if show_retry else None)
        printer.emit(
            sig,
            f"[{prefix} {jid}] {' '.join(parts)}",
            force=state in {"completed", "failed", "cancelled"},
        )

    return _log


def _redact_api_access(data: Any) -> Any:
    return redact_api_access(data)


def _summarize_job_row(row: dict[str, Any]) -> dict[str, Any]:
    return summarize_job_row(row)


def _summarize_native_status(raw: Any, *, include_events: bool = False, full: bool = False) -> Any:
    return summarize_native_status(raw, include_events=include_events, full=full)


def _add_single_model_item(
    client: StudioClient,
    *,
    url: str,
    model_type: str | None,
    filename: str | None = None,
    sha256: str | None = None,
    no_prepare: bool = False,
) -> dict[str, Any]:
    return add_single_model_item(
        client,
        url=url,
        model_type=model_type,
        filename=filename,
        sha256=sha256,
        no_prepare=no_prepare,
    )


def _emit(data: Any, *, compact: bool = False, json_out: str | None = None) -> None:
    if compact:
        rendered = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    else:
        rendered = json.dumps(data, ensure_ascii=False, indent=2)
    if json_out:
        dest = Path(json_out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


def _job_wait_exit_code(job: Any) -> int:
    if isinstance(job, dict) and str(job.get("state") or "").lower() in {"failed", "cancelled"}:
        return 1
    return 0


def _timeout_result(
    exc: StudioClientError,
    *,
    resume_command: str,
    job: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    full: bool = False,
) -> _ExitResult:
    payload: dict[str, Any] = {
        "ok": False,
        "code": exc.code or "WAIT_TIMEOUT",
        "error": exc.message,
        "retryable": True,
        "timed_out": True,
        "still_running": True,
        "resume_command": resume_command,
    }
    if job is not None:
        payload["job"] = summarize_job_detail(job, full=full)
    elif isinstance(exc.detail, dict):
        if "id" in exc.detail and "state" in exc.detail:
            payload["job"] = summarize_job_detail(exc.detail, full=full)
        else:
            payload["detail"] = exc.detail
    if extra:
        payload.update(extra)
    return _ExitResult(payload, exit_code=1)


def _read_config() -> dict[str, Any]:
    return read_config(CONFIG_PATH)


def _write_config(data: dict[str, Any]) -> None:
    write_config(data, CONFIG_PATH)


def _resolve_connection(args: argparse.Namespace) -> tuple[str, str]:
    return resolve_connection(
        base_url=getattr(args, "base_url", None),
        token=getattr(args, "token", None),
        config_path=CONFIG_PATH,
    )


def _parse_kv(items: list[str] | None) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for raw in items or []:
        key, sep, val = raw.partition("=")
        if not sep or not key.strip():
            raise StudioClientError(f"参数格式应为 key=value，收到：{raw!r}", code="CLI_INPUT")
        k = key.strip()
        try:
            parsed = json.loads(val)
        except ValueError:
            parsed = val
        result[k] = parsed
    return result


def _parse_refs(items: list[str] | None) -> list[tuple[str, str]]:
    refs: list[tuple[str, str]] = []
    for raw in items or []:
        key, sep, path = raw.partition("=")
        if not sep or not key.strip() or not path.strip():
            raise StudioClientError(f"参考图格式应为 param_key=./file.png，收到：{raw!r}", code="CLI_INPUT")
        refs.append((key.strip(), path.strip()))
    return refs


def _gpu_spec(gpu: str | None) -> dict[str, str] | None:
    return gpu_spec(gpu)


def _resolve_workflow_row(client: StudioClient, ident: str, version: str | None = None) -> dict[str, Any]:
    return resolve_workflow_row(client, ident, version=version)


# ── Command Handlers ─────────────────────────────────────────────────────────


def _cmd_config(args: argparse.Namespace) -> Any:
    cfg = _read_config()
    if args.config_cmd == "show":
        base_url, token = _resolve_connection(args)
        masked = f"{token[:6]}...{token[-4:]}" if len(token) > 12 else ("***" if token else "")
        return {
            "config_path": str(CONFIG_PATH),
            "base_url": base_url,
            "token_configured": bool(token),
            "token_preview": masked,
        }
    if args.config_cmd == "set":
        if args.set_base_url:
            cfg["base_url"] = args.set_base_url.rstrip("/")
        if args.set_token is not None:
            cfg["token"] = args.set_token.strip()
        _write_config(cfg)
        return {"saved": True, "config_path": str(CONFIG_PATH), "base_url": cfg.get("base_url")}
    raise StudioClientError("未知的 config 子命令")


def _cmd_status(client: StudioClient, _args: argparse.Namespace) -> Any:
    return get_studio_status(client)


def _cmd_models(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.models_cmd
    if sub == "list":
        return list_models_data(
            client,
            model_type=args.model_type,
            query=args.query,
            state=args.state,
            architecture=args.architecture,
            filenames=getattr(args, "filenames", None),
            filenames_only=bool(getattr(args, "filenames_only", False)),
            limit=getattr(args, "limit", None),
            offset=int(getattr(args, "offset", 0) or 0),
            summary=not args.full,
        )
    if sub == "dedupe":
        return client.deduplicate_model_library(dry_run=not bool(getattr(args, "apply", False)))
    if sub == "inspect":
        return inspect_models_with_dedupe(
            client,
            args.source,
            summary=not args.full,
            include_optional=args.include_optional,
        )
    if sub == "search":
        q = (getattr(args, "query", None) or "").strip()
        creator = (getattr(args, "creator", None) or "").strip() or None
        if not q and not creator:
            raise StudioClientError("请提供搜索关键词或 --creator", code="CLI_INPUT")
        return client.search_models(
            q,
            include_nsfw=not bool(getattr(args, "no_nsfw", False)),
            creator=creator,
            source=getattr(args, "source", None),
            model_type=getattr(args, "model_type", None),
            limit=getattr(args, "limit", None),
        )
    if sub == "resolve":
        return client.resolve_model_url(args.url, model_type=args.model_type)
    if sub == "resolve-batch":
        return client.resolve_model_urls_batch(
            urls=args.urls,
            model_type=args.model_type,
            max_files_per_url=args.max_files_per_url,
        )
    if sub == "search-hf-files":
        return client.search_hf_files(
            repo_ids=args.repos,
            query=args.query or "",
            filenames=args.filenames,
            model_type=args.model_type,
            revision=args.revision,
            repo_type=args.repo_type,
            limit=args.limit,
        )
    if sub == "tasks":
        return {"tasks": client.list_model_tasks()}
    if sub == "prepare":
        task = client.prepare_library_model(args.model_id, action=args.action)
        if args.wait:
            final_model = client.wait_library_model(
                args.model_id,
                timeout=args.timeout,
                on_progress=_make_model_wait_logger(args.model_id),
            )
            failed = isinstance(final_model, dict) and str(final_model.get("state") or "").lower() in {"failed", "cancelled"}
            return _ExitResult({"prepare": task, "final": final_model}, exit_code=1 if failed else 0)
        return {"prepare": task}
    if sub == "wait":
        target_ids = list(args.model_ids or [])
        if args.all_active:
            lib = client.list_model_library()
            active_ids = [
                str(item["id"])
                for item in (lib.get("items") or [])
                if isinstance(item, dict) and item.get("id") and item.get("state") in _ACTIVE_MODEL_STATES
            ]
            target_ids = list(dict.fromkeys([*target_ids, *active_ids]))
        if not target_ids:
            if args.all_active:
                return {
                    "all_ready": True,
                    "summary": {"total": 0, "ready": 0, "failed": 0, "cancelled": 0},
                    "models": [],
                }
            raise StudioClientError("请提供至少一个 model_id，或使用 --all-active", code="CLI_INPUT")
        wait_res = client.wait_library_models(
            target_ids,
            timeout=args.timeout,
            on_progress=_make_models_batch_wait_logger(),
        )
        ok_all = bool(wait_res.get("all_ready")) if isinstance(wait_res, dict) else True
        return _ExitResult(summarize_models_wait_output(wait_res, full=bool(getattr(args, "full", False))), exit_code=0 if ok_all else 1)
    if sub == "cancel-task":
        return client.cancel_model_task(args.task_id)
    if sub == "add":
        urls = list(args.urls or [])
        batch_specs: list[dict[str, Any]] = []
        if args.from_json:
            raw_batch = load_json_file(args.from_json)
            if isinstance(raw_batch, dict):
                raw_batch = raw_batch.get("items") or raw_batch.get("models") or []
            if not isinstance(raw_batch, list) or not raw_batch:
                raise StudioClientError("--from-json 文件必须包含非空模型对象数组", code="CLI_INPUT")
            for idx, entry in enumerate(raw_batch):
                if not isinstance(entry, dict) or not entry.get("url"):
                    raise StudioClientError(f"--from-json 第 {idx + 1} 项缺少 url 字段", code="CLI_INPUT")
                batch_specs.append(
                    {
                        "url": str(entry["url"]),
                        "model_type": entry.get("model_type") or entry.get("type") or args.model_type,
                        "filename": entry.get("filename"),
                        "sha256": entry.get("sha256") or entry.get("expected_sha256"),
                    }
                )
        for u in urls:
            batch_specs.append(
                {
                    "url": u,
                    "model_type": args.model_type,
                    "filename": args.filename if len(urls) == 1 and not args.from_json else None,
                    "sha256": args.sha256 if len(urls) == 1 and not args.from_json else None,
                }
            )
        if not batch_specs:
            raise StudioClientError("请提供 --url（可重复）或 --from-json <file>", code="CLI_INPUT")

        # Preserve exact single-model response contract when adding a single --url without --from-json.
        if len(batch_specs) == 1 and not args.from_json:
            spec = batch_specs[0]
            if not spec["model_type"]:
                raise StudioClientError("单条入库必须提供 --type", code="CLI_INPUT")
            outcome = _add_single_model_item(
                client,
                url=spec["url"],
                model_type=spec["model_type"],
                filename=spec["filename"],
                sha256=spec["sha256"],
                no_prepare=args.no_prepare,
            )
            if outcome.get("requires_selection"):
                return outcome
            created = outcome["created"]
            prepared = outcome["prepare"]
            model_id = outcome["model_id"]
            if args.wait and model_id:
                final_model = client.wait_library_model(
                    model_id,
                    timeout=args.timeout,
                    on_progress=_make_model_wait_logger(model_id),
                )
                failed = isinstance(final_model, dict) and str(final_model.get("state") or "").lower() in {"failed", "cancelled"}
                return _ExitResult({"created": created, "prepare": prepared, "final": final_model}, exit_code=1 if failed else 0)
            if prepared is not None:
                return {"created": created, "prepare": prepared}
            return created

        # Batch ingestion path: enqueue all items concurrently, then optionally wait on all IDs together.
        results: list[dict[str, Any]] = []
        wait_ids: list[str] = []
        for spec in batch_specs:
            if not spec.get("model_type"):
                results.append(
                    {
                        "url": spec["url"],
                        "ok": False,
                        "error": "缺少 model_type（可在 JSON 条目中指定 type/model_type 或传 --type 作为默认值）",
                    }
                )
                continue
            try:
                outcome = _add_single_model_item(
                    client,
                    url=spec["url"],
                    model_type=str(spec["model_type"]),
                    filename=spec.get("filename"),
                    sha256=spec.get("sha256"),
                    no_prepare=args.no_prepare,
                )
                if outcome.get("requires_selection"):
                    results.append({"url": spec["url"], "ok": False, **outcome})
                else:
                    mid = outcome.get("model_id")
                    if mid:
                        wait_ids.append(mid)
                    results.append(
                        {
                            "url": spec["url"],
                            "ok": True,
                            "model_id": mid,
                            "created": outcome["created"],
                            **({"prepare": outcome["prepare"]} if outcome.get("prepare") is not None else {}),
                        }
                    )
            except StudioClientError as exc:
                results.append({"url": spec["url"], "ok": False, **exc.to_dict()})

        wait_result = None
        if args.wait and wait_ids:
            wait_result = client.wait_library_models(
                wait_ids,
                timeout=args.timeout,
                on_progress=_make_models_batch_wait_logger(),
            )
        ok_count = sum(1 for r in results if r.get("ok"))
        failed_count = len(results) - ok_count
        summary: dict[str, Any] = {
            "total": len(results),
            "submitted": ok_count,
            "failed": failed_count,
        }
        if args.wait:
            summary["all_ready"] = (
                failed_count == 0
                and ok_count == len(results)
                and wait_result is not None
                and bool(wait_result.get("all_ready"))
            )
        full_out = bool(getattr(args, "full", False))
        payload = {
            "summary": summary,
            "model_ids": wait_ids,
            "results": [summarize_model_ingest_item(r, full=full_out) for r in results],
            **({"wait": summarize_models_wait_output(wait_result, full=full_out)} if wait_result is not None else {}),
        }
        batch_ok = failed_count == 0 and (not args.wait or bool(summary.get("all_ready")))
        return _ExitResult(payload, exit_code=0 if batch_ok else 1)
    raise StudioClientError("未知的 models 子命令")


def _build_native_prep_payload(workflow_path: str | None, ref: str | None) -> dict[str, Any]:
    return build_native_prep_payload(workflow_path=workflow_path, ref=ref)


def _cmd_native(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.native_cmd
    if sub == "status":
        return _summarize_native_status(
            client.native_status(),
            include_events=args.events,
            full=args.full,
        )
    if sub == "telemetry":
        return client.native_telemetry(refresh=args.refresh)
    if sub == "start":
        payload: dict[str, Any] = {}
        if args.gpu:
            payload["spec"] = _gpu_spec(args.gpu)
        if args.account_id:
            payload["account_id"] = args.account_id
        if args.storage:
            payload["model_storage_mode"] = args.storage
        if args.idle_minutes is not None:
            payload["retain_idle_minutes"] = args.idle_minutes
        if args.max_minutes is not None:
            payload["max_runtime_minutes"] = args.max_minutes
        if getattr(args, "max_attempts", None) is not None:
            payload["max_allocation_attempts"] = int(args.max_attempts)
        started = client.native_start(payload)
        if args.wait:
            ready = client.wait_native_ready(timeout=args.timeout, on_progress=_make_native_start_logger())
            return {"started": started, "status": ready}
        return started
    if sub == "prep":
        clean_prep_id = (getattr(args, "prep_id", None) or "").strip() or None
        if clean_prep_id:
            if args.workflow or args.ref:
                raise StudioClientError("提供 --prep-id 续等时请勿同时传 workflow 或 --ref", code="CLI_INPUT")
            if not args.wait:
                return client.native_prep_status(clean_prep_id)
            try:
                final = client.wait_native_prep(
                    clean_prep_id,
                    timeout=args.timeout,
                    on_progress=_make_native_prep_logger(clean_prep_id),
                )
            except StudioClientError as exc:
                if exc.code == "WAIT_TIMEOUT":
                    return _timeout_result(
                        exc,
                        resume_command=f"ccs native prep --prep-id {clean_prep_id} --wait",
                        extra={"prep_id": clean_prep_id},
                    )
                raise
            exit_code = 1 if str(final.get("state") or "").lower() in {"failed", "cancelled"} else 0
            return _ExitResult({"prep_id": clean_prep_id, "final": final}, exit_code=exit_code)
        payload = _build_native_prep_payload(args.workflow, args.ref)
        started = client.native_prep_models(payload)
        ident = started.get("id") or started.get("job_id")
        if args.wait and ident:
            try:
                final = client.wait_native_prep(
                    str(ident),
                    timeout=args.timeout,
                    on_progress=_make_native_prep_logger(str(ident)),
                )
            except StudioClientError as exc:
                if exc.code == "WAIT_TIMEOUT":
                    return _timeout_result(
                        exc,
                        resume_command=f"ccs native prep --prep-id {ident} --wait",
                        extra={"started": started, "prep_id": str(ident)},
                    )
                raise
            exit_code = 1 if str(final.get("state") or "").lower() in {"failed", "cancelled"} else 0
            return _ExitResult({"started": started, "final": final}, exit_code=exit_code)
        return started
    if sub in {"workflows", "workflow"}:
        wf_sub = args.native_workflows_cmd
        if wf_sub == "list":
            return client.native_workflows_list(refresh=args.refresh)
        if wf_sub == "fingerprint":
            return list_native_workflow_fingerprints(
                client,
                refresh=args.refresh,
                compare_path=args.compare,
                include_creation=not bool(getattr(args, "no_creation", False)),
                creation_state=getattr(args, "creation_state", "published"),
                query=getattr(args, "query", None),
                limit=getattr(args, "limit", None),
                offset=int(getattr(args, "offset", 0) or 0),
                full=bool(getattr(args, "full", False)),
            )
        if wf_sub == "pull":
            raw_bytes, meta = client.native_workflows_pull(args.name)
            if args.out:
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_bytes(raw_bytes)
                return {**meta, "saved_to": str(out_path.resolve())}
            try:
                content: Any = json.loads(raw_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                content = raw_bytes.decode("utf-8", errors="replace")
            return {**meta, "workflow": content}
        if wf_sub == "push":
            src_path = Path(args.file)
            if not src_path.is_file():
                raise StudioClientError(f"本地工作流文件不存在：{src_path}", code="FILE_NOT_FOUND")
            target_name = args.name or src_path.name
            return client.native_workflows_push(
                target_name,
                src_path.read_bytes(),
                overwrite=args.overwrite,
                refresh=not args.no_refresh,
                via_userdata=args.userdata,
                sync_local=src_path if args.sync_local else None,
            )
        raise StudioClientError("未知的 native workflows 子命令")
    if sub == "api-to-canvas":
        raw = load_json_file(args.api_graph)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        resolved_info: dict[str, Any] | None = None
        if args.object_info:
            loaded = load_json_file(args.object_info)
            resolved_info = loaded if isinstance(loaded, dict) else None
        elif args.from_native:
            used_classes = sorted(
                {str(n.get("class_type")) for n in (graph.values() if isinstance(graph, dict) else ()) if isinstance(n, dict) and n.get("class_type")}
            )
            fetched = client.native_object_info(nodes=used_classes or None)
            resolved_info = fetched if isinstance(fetched, dict) else None
        converted = api_graph_to_canvas(
            graph,
            object_info=resolved_info,
            title=args.title,
            note_text=args.note,
            include_note=not args.no_note,
            include_groups=not args.no_groups,
            seed_control=args.seed_control,
        )
        if args.out:
            dest = Path(args.out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(converted["canvas"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {"saved_to": str(dest.resolve()), "summary": converted["summary"]}
        return converted
    if sub == "object-info":
        data = client.native_object_info(nodes=args.node)
        if args.keys_only and isinstance(data, dict):
            return {"node_count": len(data), "nodes": sorted(data.keys())}
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {"saved_to": str(out_path.resolve()), "node_count": len(data) if isinstance(data, dict) else 0}
        return data
    if sub == "plugins":
        return client.native_plugins(include_live=not args.no_live)
    if sub == "logs":
        return client.native_logs(tail=args.tail, raw=args.raw)
    if sub == "queue":
        if args.clear or args.delete:
            action = client.native_queue_update(clear=args.clear, delete_ids=args.delete)
            return {"updated": True, "response": action, "queue": client.native_queue()}
        return summarize_native_queue(client.native_queue(), full=args.full)
    if sub == "interrupt":
        return client.native_interrupt(prompt_id=args.prompt_id)
    if sub == "history":
        effective_max = args.max_items if (args.max_items is not None or args.prompt_id or args.full) else 10
        return summarize_native_history(client.native_history(args.prompt_id, max_items=effective_max), full=args.full)
    if sub == "wait":
        try:
            wait_res = client.native_wait(
                args.prompt_id,
                out_dir=args.out,
                timeout=args.timeout,
                on_progress=_make_native_run_logger("native-wait"),
            )
            failed = isinstance(wait_res, dict) and str(wait_res.get("status") or "").lower() in {"error", "failed"}
            return _ExitResult(wait_res, exit_code=1 if failed else 0)
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                out_arg = f" --out {args.out}" if args.out else ""
                return _timeout_result(
                    exc,
                    resume_command=f"ccs native wait {args.prompt_id}{out_arg}",
                    extra={"prompt_id": args.prompt_id},
                )
            raise
    if sub == "free-memory":
        return client.native_free_memory()
    if sub == "restart":
        return client.native_restart(instance_id=args.instance_id)
    if sub == "run":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        prep_result: dict[str, Any] | None = None
        if args.prep:
            prep_id: Any = None
            try:
                started_prep = client.native_prep_models({"workflow": graph})
                prep_id = started_prep.get("id") or started_prep.get("job_id")
                if prep_id:
                    final_prep = client.wait_native_prep(
                        str(prep_id),
                        timeout=args.prep_timeout,
                        on_progress=_make_native_prep_logger(str(prep_id)),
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
                    _stderr("[native-prep] skipped (drive_mount mode)")
                    prep_result = {"skipped": True, "reason": "drive_mount"}
                elif exc.code == "WAIT_TIMEOUT":
                    pid_str = str(prep_id) if prep_id else None
                    cmd = f"ccs native prep --prep-id {pid_str} --wait" if pid_str else "ccs native status"
                    return _timeout_result(
                        exc,
                        resume_command=cmd,
                        extra={"stage": "prep", **({"prep_id": pid_str} if pid_str else {})},
                    )
                else:
                    raise
        try:
            run_res = client.native_run(
                graph,
                out_dir=args.out,
                timeout=args.timeout,
                on_progress=_make_native_run_logger("native-run"),
            )
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                pid = (exc.detail or {}).get("prompt_id") if isinstance(exc.detail, dict) else None
                out_arg = f" --out {args.out}" if args.out else ""
                cmd = f"ccs native wait {pid}{out_arg}" if pid else "ccs native queue"
                return _timeout_result(
                    exc,
                    resume_command=cmd,
                    extra={**({"prompt_id": pid} if pid else {}), **({"prep": prep_result} if prep_result is not None else {})},
                )
            raise
        payload = {**run_res, "prep": prep_result} if prep_result is not None else run_res
        failed = isinstance(run_res, dict) and str(run_res.get("status") or "").lower() in {"error", "failed"}
        return _ExitResult(payload, exit_code=1 if failed else 0)
    raise StudioClientError("未知的 native 子命令")


def _cmd_native_api(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.native_api_cmd
    if sub == "settings":
        data = client.native_api_settings()
        return data if args.show_secrets else _redact_api_access(data)
    if sub == "template":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        placeholders = {
            "prompt": not args.no_prompt,
            "negative_prompt": not args.no_negative,
            "seed": not args.no_seed,
            "width": not args.no_width,
            "height": not args.no_height,
        }
        result = client.native_api_check(
            graph,
            check_live_nodes=not args.no_live_check,
            generate_template=True,
            placeholders=placeholders,
        )
        saved_to: str | None = None
        if args.out and isinstance(result.get("template"), dict):
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result["template"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            saved_to = str(out_path.resolve())
        return summarize_native_api_template(result, saved_to=saved_to, full=args.full)
    if sub == "check":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        key_id = "__weak__" if args.weak else args.key_id
        res = client.native_api_check(
            graph,
            key_id=key_id,
            check_live_nodes=not args.no_live_check,
            generate_template=False,
        )
        if not args.full and isinstance(res, dict):
            return summarize_native_api_check(res)
        return res
    if sub == "test":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        try:
            test_res = client.native_api_test(
                graph,
                prompt=args.prompt,
                negative=args.negative,
                nl=args.nl,
                seed=args.seed,
                width=args.width,
                height=args.height,
                out_dir=args.out,
                timeout=args.timeout,
                on_progress=_make_native_run_logger("native-api-test"),
            )
            failed = isinstance(test_res, dict) and str(test_res.get("status") or "").lower() in {"error", "failed"}
            return _ExitResult(test_res, exit_code=1 if failed else 0)
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                pid = (exc.detail or {}).get("prompt_id") if isinstance(exc.detail, dict) else None
                out_arg = f" --out {args.out}" if args.out else ""
                cmd = f"ccs native wait {pid}{out_arg}" if pid else "ccs native queue"
                return _timeout_result(exc, resume_command=cmd, extra={"prompt_id": pid} if pid else None)
            raise
    raise StudioClientError("未知的 native-api 子命令")


def _cmd_workflow(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.workflow_cmd
    if sub == "list":
        return list_workflows_data(
            client,
            model_id=args.model_id,
            state=args.state,
            active_only=args.active_only,
            query=getattr(args, "query", None),
            limit=getattr(args, "limit", None),
            offset=int(getattr(args, "offset", 0) or 0),
            include_models=not bool(getattr(args, "no_models", False)),
            full=args.full,
        )
    if sub == "get":
        row = _resolve_workflow_row(client, args.workflow, version=args.version)
        return summarize_workflow_row(row) if args.summary else row
    if sub == "schema":
        row = _resolve_workflow_row(client, args.workflow)
        return client.workflow_schema(row["id"])
    if sub == "scaffold":
        raw_graph = load_json_file(args.api_graph)
        payload: dict[str, Any] = {
            "api_graph": raw_graph,
            "from_native": args.from_native,
            "version": args.version,
            "param_preset": getattr(args, "param_preset", "standard") or "standard",
        }
        if args.object_info:
            payload["object_info"] = load_json_file(args.object_info)
        if args.key:
            payload["workflow_key"] = args.key
        if args.model_id:
            payload["model_id"] = args.model_id
        if getattr(args, "model_display_name", None):
            payload["model_display_name"] = args.model_display_name
        if args.title:
            payload["title"] = args.title
        if getattr(args, "description", None):
            payload["description"] = args.description
        if getattr(args, "modality", None):
            payload["modality"] = args.modality
        if args.gpu:
            payload["compute_spec"] = _gpu_spec(args.gpu)
        result = client.scaffold_workflow(payload)
        compact_report = summarize_scaffold_report(result.get("report"), full=bool(getattr(args, "full", False)))
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result["draft"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {"saved_to": str(out_path.resolve()), "report": compact_report}
        if not bool(getattr(args, "full", False)) and isinstance(result, dict):
            return {**result, "report": compact_report}
        return result
    if sub == "upsert":
        bundle = load_json_file(args.draft)
        raw = client.upsert_workflow_draft(
            bundle,
            workflow_id=args.workflow_id,
            auto_validate=not args.no_validate,
        )
        return summarize_workflow_upsert(raw, full=args.full)
    if sub == "validate":
        res = client.validate_workflow(args.workflow_id)
        return res if args.full or not isinstance(res, dict) else summarize_workflow_row(res)
    if sub == "deps":
        return client.workflow_dependencies(args.workflow_id)
    if sub == "review":
        wf = _resolve_workflow_row(client, args.workflow_id)
        model_review = None
        if not args.skip_model:
            models = client.list_registered_models()
            model_row = next((m for m in models if m.get("model_id") == wf.get("model_id")), None)
            if model_row and not (model_row.get("review_approved") and model_row.get("license_accepted")):
                model_review = client.review_model(model_row["id"], confirmed=True, license_accepted=True)
        wf_review = client.review_workflow(wf["id"], confirmed=True)
        return summarize_workflow_review(model_review, wf_review, full=args.full)
    if sub == "smoke":
        wf = _resolve_workflow_row(client, args.workflow_id)
        project_id = client.ensure_project(args.project_id)
        params = coerce_workflow_params(wf, _parse_kv(args.param))
        asset_ids: list[str] = []
        for param_key, file_path in _parse_refs(args.ref):
            uploaded = client.upload_asset(project_id, file_path)
            aid = uploaded["id"]
            params[param_key] = aid
            asset_ids.append(aid)
        spec = {"key": _gpu_spec(args.gpu)} if args.gpu else None
        retain_after_smoke = bool(getattr(args, "retain_after_smoke", False))
        job = client.real_smoke(
            wf["id"],
            project_id=project_id,
            params=params,
            asset_ids=asset_ids,
            spec=spec,
            account_id=args.account_id,
            requested_instance_id=getattr(args, "requested_instance_id", None),
            retain_after_smoke=retain_after_smoke,
            preserve_original_images=getattr(args, "preserve_original_images", None),
            max_allocation_attempts=args.max_attempts,
            idempotency_key=getattr(args, "idempotency_key", None),
        )
        if not args.wait:
            return {"job": summarize_job_detail(job, include_events=args.events, full=args.full)}
        try:
            final_job = client.wait_job(
                job["id"],
                timeout=args.timeout,
                wait_lease_deleted=not retain_after_smoke,
                max_attempts=args.max_attempts,
                on_progress=_make_job_wait_logger("smoke"),
            )
        except StudioClientError as exc:
            if exc.code in {"WAIT_TIMEOUT", "WAIT_LEASE_TIMEOUT"}:
                latest = exc.detail.get("job") if isinstance(exc.detail, dict) and isinstance(exc.detail.get("job"), dict) else (exc.detail if isinstance(exc.detail, dict) else job)
                out_arg = f" --out {args.out}" if args.out else ""
                ma_arg = f" --max-attempts {args.max_attempts}" if args.max_attempts is not None else ""
                return _timeout_result(
                    exc,
                    resume_command=f"ccs jobs status {job['id']} --wait{ma_arg}{out_arg}",
                    job=latest,
                    full=args.full,
                )
            raise
        saved = []
        if args.out and final_job.get("state") == "completed":
            saved = client.download_job_outputs(final_job["id"], args.out)
        payload = {
            "job": summarize_job_detail(final_job, include_events=args.events, full=args.full),
            "outputs": saved,
        }
        return _ExitResult(payload, exit_code=_job_wait_exit_code(final_job))
    if sub == "publish":
        wf = _resolve_workflow_row(client, args.workflow_id)
        accepted = None
        if args.smoke_job:
            accepted = client.accept_smoke(wf["id"], args.smoke_job, confirmed=True)
        published = client.publish_workflow(wf["id"], confirmed=True)
        return summarize_workflow_publish(accepted, published, full=args.full)
    if sub == "delete":
        return client.delete_workflow(args.workflow_id)
    raise StudioClientError("未知的 workflow 子命令")


def _cmd_creation_api(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.creation_api_cmd
    if sub == "status":
        data = client.creation_api_status()
        return summarize_creation_api_status(data, show_secrets=args.show_secrets, full=args.full)
    if sub == "export":
        return export_creation_api_template(
            client,
            args.workflow,
            out_path=args.out,
            key_id=args.key_id,
            weak=args.weak,
            prompt_prefix=args.prompt_prefix or "",
            prompt_nl_position=args.prompt_nl_position,
            negative_prefix=args.negative_prefix or "",
            keep_negative_base=args.keep_negative_base,
            include_prompt=not args.no_prompt,
            include_negative=not args.no_negative,
            include_width=not args.no_width,
            include_height=not args.no_height,
            include_seed=not args.no_seed,
            width=args.width,
            height=args.height,
            seed=args.seed,
            full=args.full,
        )
    if sub == "check":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        did_sub = False
        sample_values: dict[str, Any] | None = None
        if not args.no_substitute and (args.substitute or has_st_placeholders(graph)):
            did_sub = True
            sample_values = {
                "prompt": args.prompt,
                "negative": args.negative,
                **({"nl": args.nl} if args.nl is not None else {}),
                "seed": args.seed,
                "width": args.width,
                "height": args.height,
            }
            graph = substitute_st_placeholders(
                graph,
                prompt=args.prompt,
                negative=args.negative,
                nl=args.nl,
                seed=args.seed,
                width=args.width,
                height=args.height,
            )
        key_id = "__weak_default__" if args.weak else args.key_id
        res = client.creation_api_check(graph, key_id=key_id)
        if isinstance(res, dict):
            payload = {
                **res,
                "substituted": did_sub,
                **({"sample_values": sample_values} if sample_values is not None else {}),
            }
            return summarize_creation_api_check(payload, full=args.full)
        return res
    if sub == "authorize":
        status = client.creation_api_status()
        key_row = next((k for k in (status.get("keys") or []) if k.get("id") == args.key_id), None)
        if not key_row:
            raise StudioClientError(f"找不到创作 API Key：{args.key_id}", code="KEY_NOT_FOUND")
        wf_ids = list(key_row.get("workflow_ids") or [])
        for wid in args.add or []:
            resolved = _resolve_workflow_row(client, wid)["id"]
            if resolved not in wf_ids:
                wf_ids.append(resolved)
        for wid in args.remove or []:
            resolved = _resolve_workflow_row(client, wid)["id"]
            wf_ids = [item for item in wf_ids if item != resolved]
        return client.creation_api_update_key(key_row["id"], name=key_row["name"], workflow_ids=wf_ids)
    if sub == "warmup":
        wf = _resolve_workflow_row(client, args.workflow)
        started = client.creation_api_warmup(wf["id"])
        if args.wait and started.get("id"):
            client.wait_job(
                started["id"],
                timeout=args.timeout,
                on_progress=_make_job_wait_logger("warmup"),
            )
            return client.creation_api_warmup_status(started["id"])
        return started
    if sub == "test":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        wf_id = _resolve_workflow_row(client, args.workflow_id)["id"] if args.workflow_id else None
        try:
            test_res = client.creation_api_test(
                graph,
                prompt=args.prompt,
                negative=args.negative,
                nl=args.nl,
                seed=args.seed,
                width=args.width,
                height=args.height,
                workflow_id=wf_id,
                key_id=args.key_id,
                out_dir=args.out,
                timeout=args.timeout,
                on_progress=_make_native_run_logger("creation-api-test"),
            )
            failed = isinstance(test_res, dict) and str(test_res.get("status") or "").lower() in {"error", "failed"}
            return _ExitResult(test_res, exit_code=1 if failed else 0)
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                pid = (exc.detail or {}).get("prompt_id") if isinstance(exc.detail, dict) else None
                cmd = f"ccs jobs status {pid} --wait" if pid else "ccs jobs list --active"
                return _timeout_result(
                    exc,
                    resume_command=cmd,
                    extra={"prompt_id": pid, "job_id": pid} if pid else None,
                )
            raise
    raise StudioClientError("未知的 creation-api 子命令")


def _cmd_accounts(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.accounts_cmd
    if sub == "list":
        return list_accounts_data(
            client,
            idle_only=args.idle_only,
            include_archived=args.include_archived,
            full=args.full,
        )
    raise StudioClientError("未知的 accounts 子命令")


def _cmd_jobs(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.jobs_cmd
    if sub == "list":
        rows = [r for r in client.list_jobs(project_id=args.project_id, include_cleared=args.include_cleared) if isinstance(r, dict)]
        if args.active:
            rows = [r for r in rows if str(r.get("state") or "").lower() in _ACTIVE_JOB_STATES]
        total = len(rows)
        start = max(0, int(getattr(args, "offset", 0) or 0))
        lim = getattr(args, "limit", None)
        if lim is not None and lim > 0:
            sliced = rows[start : start + int(lim)]
            has_more = (start + len(sliced)) < total
        else:
            sliced = rows[start:]
            has_more = False
        if not args.full:
            sliced = [_summarize_job_row(r) for r in sliced]
        return {
            "total": total,
            "returned": len(sliced),
            "offset": start,
            **({"limit": int(lim)} if lim is not None and lim > 0 else {}),
            "has_more": has_more,
            **({"next_offset": start + len(sliced)} if has_more else {}),
            "jobs": sliced,
        }
    if sub == "status":
        if args.wait:
            try:
                job = client.wait_job(
                    args.job_id,
                    timeout=args.timeout,
                    max_attempts=args.max_attempts,
                    on_progress=_make_job_wait_logger("job"),
                )
            except StudioClientError as exc:
                if exc.code == "WAIT_TIMEOUT":
                    out_arg = f" --out {args.out}" if args.out else ""
                    ma_arg = f" --max-attempts {args.max_attempts}" if args.max_attempts is not None else ""
                    return _timeout_result(
                        exc,
                        resume_command=f"ccs jobs status {args.job_id} --wait{ma_arg}{out_arg}",
                        full=args.full,
                    )
                raise
        else:
            job = client.get_job(args.job_id)
        saved = []
        if args.out and job.get("state") == "completed":
            saved = client.download_job_outputs(job["id"], args.out)
        payload = {"job": summarize_job_detail(job, include_events=args.events, full=args.full), "outputs": saved}
        return _ExitResult(payload, exit_code=_job_wait_exit_code(job) if args.wait else 0)
    if sub == "cancel":
        return client.cancel_job(args.job_id)
    raise StudioClientError("未知的 jobs 子命令")


def _cmd_gen(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.gen_cmd
    if sub == "run":
        job = submit_generation_job(
            client,
            args.workflow,
            version=args.version,
            project_id=args.project_id,
            provider=args.provider,
            gpu=args.gpu,
            lifecycle=args.lifecycle,
            account_id=args.account_id,
            instance_id=args.instance_id,
            prompt=args.prompt,
            negative=args.negative,
            seed=args.seed,
            params=_parse_kv(args.param),
            refs=_parse_refs(args.ref),
            max_attempts=args.max_attempts,
        )
        if not args.wait:
            return {"job": summarize_job_detail(job, include_events=args.events, full=args.full)}
        try:
            final_job = client.wait_job(
                job["id"],
                timeout=args.timeout,
                max_attempts=args.max_attempts,
                on_progress=_make_job_wait_logger("gen"),
            )
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                out_arg = f" --out {args.out}" if args.out else ""
                ma_arg = f" --max-attempts {args.max_attempts}" if args.max_attempts is not None else ""
                return _timeout_result(
                    exc,
                    resume_command=f"ccs gen job {job['id']} --wait{ma_arg}{out_arg}",
                    full=args.full,
                )
            raise
        saved = []
        if args.out and final_job.get("state") == "completed":
            saved = client.download_job_outputs(final_job["id"], args.out)
        payload = {"job": summarize_job_detail(final_job, include_events=args.events, full=args.full), "outputs": saved}
        return _ExitResult(payload, exit_code=_job_wait_exit_code(final_job))
    if sub == "job":
        if args.wait:
            try:
                job = client.wait_job(
                    args.job_id,
                    timeout=args.timeout,
                    max_attempts=args.max_attempts,
                    on_progress=_make_job_wait_logger("job"),
                )
            except StudioClientError as exc:
                if exc.code == "WAIT_TIMEOUT":
                    out_arg = f" --out {args.out}" if args.out else ""
                    ma_arg = f" --max-attempts {args.max_attempts}" if args.max_attempts is not None else ""
                    return _timeout_result(
                        exc,
                        resume_command=f"ccs gen job {args.job_id} --wait{ma_arg}{out_arg}",
                        full=args.full,
                    )
                raise
        else:
            job = client.get_job(args.job_id)
        saved = []
        if args.out and job.get("state") == "completed":
            saved = client.download_job_outputs(job["id"], args.out)
        payload = {"job": summarize_job_detail(job, include_events=args.events, full=args.full), "outputs": saved}
        return _ExitResult(payload, exit_code=_job_wait_exit_code(job) if args.wait else 0)
    if sub == "cancel":
        return client.cancel_job(args.job_id)
    if sub == "gallery":
        items = client.gallery(project_id=args.project_id, query=args.query)
        return summarize_gallery_items(items, limit=args.limit, full=args.full)
    if sub == "download":
        path = client.download_asset(args.asset_id, args.out)
        return {"asset_id": args.asset_id, "saved_to": path}
    raise StudioClientError("未知的 gen 子命令")


def _cmd_reverse(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.reverse_cmd
    if sub == "catalog":
        return client.reverse_catalog(provider=args.provider)
    if sub == "run":
        submitted = submit_image_reverse_job(
            client,
            file_path=args.file,
            asset_id=args.asset_id,
            url=args.url,
            project_id=args.project_id,
            model_key=args.model_key,
            tag_model_key=args.tag_model_key,
            provider=args.provider,
            output_style=args.output_style,
            target_mode=args.target_mode,
            target_instance_id=args.instance_id,
            gpu=args.gpu,
            account_id=args.account_id,
            lifecycle=args.lifecycle,
            workflow_id=args.workflow_id,
            extra_instruction=args.extra_instruction or "",
        )
        job = submitted["job"]
        if not args.wait:
            return {"staged": submitted["staged"], "job": summarize_job_detail(job, full=args.full)}
        try:
            final_job = client.wait_job(
                job["id"],
                timeout=args.timeout,
                on_progress=_make_job_wait_logger("reverse"),
            )
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                return _timeout_result(
                    exc,
                    resume_command=f"ccs jobs status {job['id']} --wait",
                    full=args.full,
                )
            raise
        payload = {"staged": submitted["staged"], "job": summarize_job_detail(final_job, full=args.full)}
        return _ExitResult(payload, exit_code=_job_wait_exit_code(final_job))
    raise StudioClientError("未知的 reverse 子命令")


def _cmd_instances(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.instances_cmd
    if sub == "list":
        rows = client.list_instances()
        if not getattr(args, "include_all", False):
            rows = [r for r in rows if isinstance(r, dict) and not r.get("runtime_deleted") and r.get("state") != "deleted"]
        return {"instances": rows}
    if sub == "stop":
        return client.stop_instance(
            args.instance_id,
            idempotency_key=getattr(args, "idempotency_key", None),
        )
    if sub == "transfer":
        if args.preview:
            return client.transfer_instance_preview(args.instance_id, args.target)
        if not args.target:
            raise StudioClientError("执行域转移必须提供 --target / --target-pool（creation / native / ephemeral）", code="CLI_INPUT")
        payload = build_transfer_payload(
            args.target,
            retain_idle_minutes=getattr(args, "retain_idle_minutes", None),
            model_storage_mode=getattr(args, "model_storage_mode", None),
            cache_gb=getattr(args, "cache_gb", None),
            cache_max_age_minutes=getattr(args, "cache_max_age_minutes", None),
            max_runtime_minutes=getattr(args, "max_runtime_minutes", None),
            plugin_generation=getattr(args, "plugin_generation", None),
            expected_version=getattr(args, "expected_version", None),
        )
        res = client.transfer_instance(
            args.instance_id,
            payload,
            idempotency_key=getattr(args, "idempotency_key", None),
        )
        transfer_job_id = res.get("transfer_job_id") or res.get("job_id") if isinstance(res, dict) else None
        if not getattr(args, "wait", False) or not transfer_job_id:
            return res
        try:
            final_job = client.wait_job(
                str(transfer_job_id),
                timeout=args.timeout,
                on_progress=_make_job_wait_logger("transfer"),
            )
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                return _timeout_result(
                    exc,
                    resume_command=f"ccs jobs status {transfer_job_id} --wait",
                    full=getattr(args, "full", False),
                )
            raise
        out = {
            "transfer": res,
            "job": summarize_job_detail(final_job, full=getattr(args, "full", False)),
        }
        return _ExitResult(out, exit_code=_job_wait_exit_code(final_job))
    raise StudioClientError("未知的 instances 子命令")


# ── Parser Builder ───────────────────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ccs",
        description="Colab GPU Studio Agent CLI (JSON stdout, HTTPS API, no SSH required)",
    )
    parser.add_argument("--base-url", help="Studio root URL (or env STUDIO_BASE_URL)")
    parser.add_argument("--token", help="STUDIO_API_TOKEN (or env STUDIO_API_TOKEN)")
    parser.add_argument("--compact", action="store_true", help="Compact single-line JSON output")
    parser.add_argument(
        "-q",
        "--quiet",
        "--no-progress",
        dest="quiet",
        action="store_true",
        help="Suppress stderr progress lines (or set env CCS_NO_PROGRESS=1)",
    )
    parser.add_argument("--json-out", help="Also write pure JSON output to a local file path")

    sub = parser.add_subparsers(dest="command", required=True)

    # config
    p_cfg = sub.add_parser("config", help="Manage local CLI connection profile")
    cfg_sub = p_cfg.add_subparsers(dest="config_cmd", required=True)
    cfg_sub.add_parser("show", help="Show resolved base URL and token status")
    p_cfg_set = cfg_sub.add_parser("set", help="Save base URL / token to ~/.config/colab-comfy-studio/cli.json")
    p_cfg_set.add_argument("--set-base-url", dest="set_base_url", help="Studio base URL")
    p_cfg_set.add_argument("--set-token", dest="set_token", help="STUDIO_API_TOKEN")

    # status
    sub.add_parser("status", help="Preflight summary: health, CU usage, native status, instances")

    # models
    p_m = sub.add_parser("models", aliases=["model"], help="Model Library inspection, dedupe, search, resolve, and ingestion")
    m_sub = p_m.add_subparsers(dest="models_cmd", required=True)
    p_ml = m_sub.add_parser("list", help="List models in Studio Model Library (compact by default; pass --full for raw items)")
    p_ml.add_argument("--type", dest="model_type")
    p_ml.add_argument("--q", dest="query")
    p_ml.add_argument("--state", help="Filter by model state (e.g. ready, pending, failed)")
    p_ml.add_argument("--architecture", help="Filter by model architecture")
    p_ml.add_argument("--filename", dest="filenames", action="append", help="Exact/basename filename filter (repeatable)")
    p_ml.add_argument("--filenames-only", action="store_true", help="Return only matching filenames list")
    p_ml.add_argument("--limit", type=int, default=None, help="Page size limit")
    p_ml.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
    p_ml.add_argument("--summary", action="store_true", help="Compact summary mode (default; kept for compatibility)")
    p_ml.add_argument("--full", action="store_true", help="Return full model records including source_identity and type catalog")
    p_mded = m_sub.add_parser("dedupe", help="Preview (default) or safely merge duplicate Model Library index records sharing the same physical Drive file + SHA-256")
    p_mded.add_argument("--apply", action="store_true", help="Actually merge duplicate DB records and rebind references (never deletes Drive files)")
    p_mi = m_sub.add_parser("inspect", help="Inspect workflow JSON/URL models & near-duplicates (compact by default; pass --full for raw dependencies)")
    p_mi.add_argument("source", help="Path to workflow JSON or remote URL")
    p_mi.add_argument("--summary", action="store_true", help="Compact summary mode (default; kept for compatibility)")
    p_mi.add_argument("--full", action="store_true", help="Include raw dependencies array and full uncompacted entries")
    p_mi.add_argument("--include-optional", action="store_true", help="Include disabled / required=false optional LoRA slots in compact output")
    p_ms = m_sub.add_parser("search", help="Search Hugging Face / Civitai for candidate models (NSFW included by default)")
    p_ms.add_argument("query", nargs="?", default="", help="Search keyword (optional when --creator is provided)")
    p_ms.add_argument("--creator", help="Filter by Civitai username or Hugging Face author")
    p_ms.add_argument("--source", choices=["all", "civitai", "huggingface"], default="all", help="Upstream source filter")
    p_ms.add_argument(
        "--type",
        dest="model_type",
        help="Optional Civitai model_type filter (checkpoints, controlnet, embeddings, loras, upscale_models, vae)",
    )
    p_ms.add_argument("--no-nsfw", action="store_true", help="Exclude NSFW Civitai results (included by default)")
    p_ms.add_argument("--limit", type=int, default=20, help="Max results per source (1-50, default: 20)")
    p_mr = m_sub.add_parser("resolve", help="Resolve a model URL into downloadable files")
    p_mr.add_argument("url")
    p_mr.add_argument("--type", dest="model_type")
    p_mrb = m_sub.add_parser("resolve-batch", help="Concurrently resolve multiple model URLs into downloadable files")
    p_mrb.add_argument("urls", nargs="+", help="One or more model URLs (max 25)")
    p_mrb.add_argument("--type", dest="model_type")
    p_mrb.add_argument("--max-files-per-url", type=int, default=None, help="Cap returned files per URL (default: 50)")
    p_mhf = m_sub.add_parser("search-hf-files", help="Search weight files inside explicit Hugging Face repositories")
    p_mhf.add_argument("--repo", dest="repos", action="append", required=True, help="Hugging Face repo_id (owner/repo) or URL (repeatable)")
    p_mhf.add_argument("--q", dest="query", default="", help="Filename substring/token query")
    p_mhf.add_argument("--filename", dest="filenames", action="append", help="Exact/basename target filename (repeatable)")
    p_mhf.add_argument("--type", dest="model_type")
    p_mhf.add_argument("--revision", default="main")
    p_mhf.add_argument("--repo-type", choices=["models", "datasets"], default="models")
    p_mhf.add_argument("--limit", type=int, default=50)
    p_ma = m_sub.add_parser("add", help="Register, enqueue (/prepare), and optionally wait for one or more models in Model Library")
    p_ma.add_argument("--url", dest="urls", action="append", help="Model URL (repeatable for batch ingestion)")
    p_ma.add_argument("--type", dest="model_type", help="Model type (required for --url; optional default for --from-json)")
    p_ma.add_argument("--from-json", help="Batch JSON file containing list of {url, type/model_type, filename?, sha256?}")
    p_ma.add_argument("--filename")
    p_ma.add_argument("--sha256")
    p_ma.add_argument("--no-prepare", action="store_true", help="Only create metadata record without calling /prepare")
    p_ma.add_argument("--wait", action="store_true")
    p_ma.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=1800.0)
    p_ma.add_argument("--full", action="store_true", help="Return full uncompacted model/task payloads for batch ingestion")
    p_mprep = m_sub.add_parser("prepare", help="Enqueue or retry /prepare download task for an existing model ID")
    p_mprep.add_argument("model_id")
    p_mprep.add_argument("--action", choices=["prepare", "verify"], default="prepare")
    p_mprep.add_argument("--wait", action="store_true")
    p_mprep.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=1800.0)
    p_mwait = m_sub.add_parser("wait", help="Concurrently wait for one or more library model IDs to finish ingestion")
    p_mwait.add_argument("model_ids", nargs="*", help="Model library IDs to wait for")
    p_mwait.add_argument("--all-active", action="store_true", help="Wait for all currently active/in-progress library models")
    p_mwait.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=1800.0)
    p_mwait.add_argument("--full", action="store_true", help="Return full raw model library records")
    m_sub.add_parser("tasks", help="List model download/upload tasks")
    p_mct = m_sub.add_parser("cancel-task", help="Cancel a pending/active model download task")
    p_mct.add_argument("task_id")

    # native
    p_n = sub.add_parser("native", help="Native ComfyUI lifecycle, model prep, and direct execution")
    n_sub = p_n.add_subparsers(dest="native_cmd", required=True)
    p_nst = n_sub.add_parser("status", help="Get native ComfyUI session status (compact by default; pass --events or --full)")
    p_nst.add_argument("--events", action="store_true", help="Include full recent lifecycle events list")
    p_nst.add_argument("--full", action="store_true", help="Return full raw status payload including events and static option tables")
    p_nt = n_sub.add_parser("telemetry", help="Get native ComfyUI VRAM/RAM/queue telemetry")
    p_nt.add_argument("--refresh", action="store_true")
    p_ns = n_sub.add_parser("start", help="Start native ComfyUI session")
    p_ns.add_argument("--gpu")
    p_ns.add_argument("--account-id")
    p_ns.add_argument("--storage", choices=["local", "drive_mount"])
    p_ns.add_argument("--idle-minutes", type=int)
    p_ns.add_argument("--max-minutes", type=int)
    p_ns.add_argument("--max-attempts", type=int, help="Server-side max GPU allocation attempts (1-60)")
    p_ns.add_argument("--wait", action="store_true")
    p_ns.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)
    p_np = n_sub.add_parser("prep", help="Prepare workflow models onto native local SSD (or resume an existing --prep-id)")
    p_np.add_argument("workflow", nargs="?", help="Path to local workflow JSON (canvas or API)")
    p_np.add_argument("--ref", help="Drive workflow reference (e.g. comfy:demo.json or warmup:demo.json)")
    p_np.add_argument("--prep-id", help="Resume waiting on or inspect an existing prep job ID")
    p_np.add_argument("--wait", action="store_true")
    p_np.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=900.0)

    p_nw = n_sub.add_parser("workflows", aliases=["workflow"], help="List, pull, and push ComfyUI userdata/Drive workflows")
    nw_sub = p_nw.add_subparsers(dest="native_workflows_cmd", required=True)
    p_nwl = nw_sub.add_parser("list", help="List saved native ComfyUI workflows")
    p_nwl.add_argument("--refresh", action="store_true", help="Refresh rclone VFS cache before listing")
    p_nwfp = nw_sub.add_parser("fingerprint", help="List or cross-pool compare lightweight model/LoRA recipe fingerprints across Native & Creation workflows")
    p_nwfp.add_argument("--refresh", action="store_true", help="Refresh workflow cache before listing")
    p_nwfp.add_argument("--compare", help="Compare a local workflow JSON against saved Native + Creation workflows to detect duplicates/overlaps")
    p_nwfp.add_argument("--no-creation", action="store_true", help="Exclude Creation Mode workflows from cross-pool fingerprint comparison")
    p_nwfp.add_argument("--creation-state", default="published", help="Creation Mode state filter for cross-pool compare (default: published; use 'all' for all states)")
    p_nwfp.add_argument("--q", dest="query", help="Filter listed workflow fingerprints by path/model/LoRA substring")
    p_nwfp.add_argument("--limit", type=int, default=None, help="Page size limit when listing fingerprints")
    p_nwfp.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
    p_nwfp.add_argument("--full", action="store_true", help="Include full saved workflows list even when --compare is set")
    p_nwpull = nw_sub.add_parser("pull", help="Pull a workflow JSON from ComfyUI userdata/workflows")
    p_nwpull.add_argument("name", help="Workflow relative path (e.g. demo.json or folder/demo.json)")
    p_nwpull.add_argument("-o", "--out", help="Write raw workflow bytes to local file")
    p_nwpush = nw_sub.add_parser("push", help="Push a local workflow JSON to ComfyUI workflows and verify SHA-256")
    p_nwpush.add_argument("file", help="Path to local workflow JSON file")
    p_nwpush.add_argument("--name", help="Remote workflow name/path (default: local filename)")
    p_nwpush.add_argument("--overwrite", action="store_true", help="Overwrite if target workflow already exists")
    p_nwpush.add_argument("--no-refresh", action="store_true", help="Skip post-push workflow list refresh")
    p_nwpush.add_argument("--userdata", action="store_true", help="Write directly to /comfy/native/userdata")
    p_nwpush.add_argument("--sync-local", action="store_true", help="Write canonicalized readback bytes back to local file when json_equal")

    p_natc = n_sub.add_parser("api-to-canvas", help="Convert a ComfyUI API prompt JSON into a grouped Native LiteGraph canvas JSON")
    p_natc.add_argument("api_graph", help="Path to local ComfyUI API prompt JSON")
    p_natc.add_argument("-o", "--out", help="Write generated LiteGraph canvas JSON to file")
    p_natc.add_argument("--from-native", action="store_true", help="Fetch live /object_info from active Native ComfyUI for exact node schemas")
    p_natc.add_argument("--object-info", help="Local object_info JSON file")
    p_natc.add_argument("--title", help="Optional canvas/Note card title")
    p_natc.add_argument("--note", help="Custom Note card text (auto-generated summary if omitted)")
    p_natc.add_argument("--no-note", action="store_true", help="Omit the Note info card")
    p_natc.add_argument("--no-groups", action="store_true", help="Omit semantic stage groups")
    p_natc.add_argument("--seed-control", choices=["fixed", "randomize", "increment", "decrement"], default="fixed")

    p_noi = n_sub.add_parser("object-info", help="Fetch live /object_info from native ComfyUI")
    p_noi.add_argument("--node", action="append", help="Filter by node class_type (repeatable)")
    p_noi.add_argument("--keys-only", action="store_true", help="Only list available node class names")
    p_noi.add_argument("-o", "--out")
    p_npl = n_sub.add_parser("plugins", help="List persisted Studio plugins and live ComfyUI-Manager extensions")
    p_npl.add_argument("--no-live", action="store_true", help="Skip live /v2/customnode/installed query")
    p_nlog = n_sub.add_parser("logs", help="Tail recent ComfyUI runtime logs via /internal/logs/raw")
    p_nlog.add_argument("--tail", type=int, default=200, help="Number of trailing lines to return (default: 200)")
    p_nlog.add_argument("--raw", action="store_true", help="Include raw structured log entries")
    p_nq = n_sub.add_parser("queue", help="Inspect, delete items from, or clear the native ComfyUI queue")
    p_nq.add_argument("--clear", action="store_true", help="Clear pending queue items")
    p_nq.add_argument("--delete", nargs="+", help="Delete specific prompt IDs from pending queue")
    p_nq.add_argument("--full", action="store_true", help="Include raw ComfyUI queue payload with full prompt graphs")
    p_nint = n_sub.add_parser("interrupt", help="Interrupt the currently executing native ComfyUI prompt")
    p_nint.add_argument("--prompt-id", help="Optional specific prompt_id to interrupt")
    p_nhist = n_sub.add_parser("history", help="Inspect native ComfyUI execution history (compact by default; pass --full for prompt graphs)")
    p_nhist.add_argument("prompt_id", nargs="?", help="Optional specific prompt_id")
    p_nhist.add_argument("--max-items", type=int, help="Max history items when listing all (default: 10 in compact mode)")
    p_nhist.add_argument("--full", action="store_true", help="Include full raw prompt graphs in history entries")
    p_nwait = n_sub.add_parser("wait", help="Resume waiting on an existing prompt_id and download outputs")
    p_nwait.add_argument("prompt_id")
    p_nwait.add_argument("--out")
    p_nwait.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)
    n_sub.add_parser("free-memory", help="Free VRAM and node cache on native ComfyUI")
    p_nres = n_sub.add_parser("restart", help="Restart ComfyUI process on active native instance")
    p_nres.add_argument("--instance-id", help="Optional instance ID (auto-detected from native status if omitted)")
    p_nr = n_sub.add_parser("run", help="Run an API graph on native ComfyUI and download outputs")
    p_nr.add_argument("workflow")
    p_nr.add_argument("--prep", action="store_true", help="Prepare models on local SSD before submitting prompt")
    p_nr.add_argument("--prep-timeout", type=float, default=900.0, help="Timeout for --prep stage (default: 900s)")
    p_nr.add_argument("--out")
    p_nr.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)

    # native-api (SillyTavern Native Relay)
    p_na = sub.add_parser("native-api", help="SillyTavern Native Relay API template, validation, and testing")
    na_sub = p_na.add_subparsers(dest="native_api_cmd", required=True)
    p_nas = na_sub.add_parser("settings", help="Inspect native API access URLs, keys, and settings (redacted by default)")
    p_nas.add_argument("--show-secrets", action="store_true", help="Show unredacted path_code and tokenized URLs")
    p_nat = na_sub.add_parser("template", help="Generate SillyTavern placeholder JSON from a native API graph")
    p_nat.add_argument("workflow")
    p_nat.add_argument("-o", "--out")
    p_nat.add_argument("--no-prompt", action="store_true")
    p_nat.add_argument("--no-negative", action="store_true")
    p_nat.add_argument("--no-seed", action="store_true")
    p_nat.add_argument("--no-width", action="store_true")
    p_nat.add_argument("--no-height", action="store_true")
    p_nat.add_argument("--no-live-check", action="store_true")
    p_nat.add_argument("--full", action="store_true", help="Return full raw response including template body even with -o and full model_inspection")
    p_nac = na_sub.add_parser("check", help="Validate a SillyTavern native template against placeholders & live nodes (compact by default)")
    p_nac.add_argument("workflow")
    p_nac.add_argument("--key-id")
    p_nac.add_argument("--weak", action="store_true", help="Check against weak_workflow approved template")
    p_nac.add_argument("--no-live-check", action="store_true")
    p_nac.add_argument("--summary", action="store_true", help="Compact summary mode (default; kept for compatibility)")
    p_nac.add_argument("--full", action="store_true", help="Return full raw check payload including markers and all dependencies")
    p_natest = na_sub.add_parser("test", help="Substitute placeholders and run end-to-end on /comfy/native")
    p_natest.add_argument("workflow")
    p_natest.add_argument("--prompt", default="a quiet studio test scene")
    p_natest.add_argument("--negative", default="")
    p_natest.add_argument("--nl", default=None, help="Optional replacement for %%nl%% placeholder (default: newline '\\n'; pass text for dual-prompt workflows)")
    p_natest.add_argument("--seed", type=int, default=42)
    p_natest.add_argument("--width", type=int, default=1024)
    p_natest.add_argument("--height", type=int, default=1024)
    p_natest.add_argument("--out")
    p_natest.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)

    # workflow (Creation Mode)
    p_w = sub.add_parser("workflow", aliases=["workflows"], help="Creation-mode workflow scaffold, upsert, review, smoke, and publish")
    w_sub = p_w.add_subparsers(dest="workflow_cmd", required=True)
    p_wl = w_sub.add_parser("list", help="List workflows (ultra-slim summary with models_summary by default; pass --full for api_graph/object_info)")
    p_wl.add_argument("--model-id")
    p_wl.add_argument("--state", help="Filter by workflow state (draft, validated, published)")
    p_wl.add_argument("--active-only", action="store_true", help="Only show active published versions")
    p_wl.add_argument("--q", dest="query", help="Filter by key, title, model_id, base model, or LoRA substring")
    p_wl.add_argument("--limit", type=int, default=None, help="Page size limit")
    p_wl.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
    p_wl.add_argument("--no-models", action="store_true", help="Omit lightweight models_summary from compact rows")
    p_wl.add_argument("--full", action="store_true", help="Return full rows including api_graph and object_info")
    p_wg = w_sub.add_parser("get", help="Get full workflow record by ID or workflow_key (pass --summary for compact)")
    p_wg.add_argument("workflow")
    p_wg.add_argument("--version")
    p_wg.add_argument("--summary", action="store_true", help="Return compact workflow summary instead of full object_info/api_graph")
    p_wsc = w_sub.add_parser("schema", help="Get parameter schema for a workflow")
    p_wsc.add_argument("workflow")
    p_ws = w_sub.add_parser("scaffold", help="Generate creation-mode draft + compliance report from API graph")
    p_ws.add_argument("api_graph")
    p_ws.add_argument("--from-native", action="store_true", help="Require live native /object_info fetch")
    p_ws.add_argument("--object-info", help="Local object_info JSON file")
    p_ws.add_argument("--key", help="workflow_key override")
    p_ws.add_argument("--model-id", help="model_id override")
    p_ws.add_argument("--model-display-name", help="Human-friendly display name for draft.model.display_name")
    p_ws.add_argument("--version", default="1.0.0")
    p_ws.add_argument("--title")
    p_ws.add_argument("--description", help="Workflow description for manifest.description")
    p_ws.add_argument("--modality", choices=["image", "video"], help="Override inferred modality")
    p_ws.add_argument("--gpu", default="L4")
    p_ws.add_argument("--param-preset", choices=["standard", "full"], default="standard", help="Parameter exposure preset (default: standard)")
    p_ws.add_argument("-o", "--out", help="Write generated draft JSON to file")
    p_ws.add_argument("--full", action="store_true", help="Include full raw scaffold report (core_nodes & full model_inspection.dependencies)")
    p_wu = w_sub.add_parser("upsert", help="Import new draft or update existing unpublished draft + validate (compact by default)")
    p_wu.add_argument("draft")
    p_wu.add_argument("--workflow-id")
    p_wu.add_argument("--no-validate", action="store_true")
    p_wu.add_argument("--full", action="store_true", help="Return full raw workflow and validation rows including object_info/api_graph")
    p_wv = w_sub.add_parser("validate", help="Validate workflow draft (compact by default)")
    p_wv.add_argument("workflow_id")
    p_wv.add_argument("--full", action="store_true", help="Return full validated workflow row including object_info/api_graph")
    p_wd = w_sub.add_parser("deps", help="Inspect workflow model dependencies")
    p_wd.add_argument("workflow_id")
    p_wr = w_sub.add_parser("review", help="Review model (if needed) and workflow (compact by default)")
    p_wr.add_argument("workflow_id")
    p_wr.add_argument("--skip-model", action="store_true")
    p_wr.add_argument("--full", action="store_true", help="Return full raw review rows including object_info/api_graph")
    p_wsm = w_sub.add_parser("smoke", help="Run real GPU smoke test and wait for completion + lease release (compact by default)")
    p_wsm.add_argument("workflow_id")
    p_wsm.add_argument("--project-id")
    p_wsm.add_argument("--gpu")
    p_wsm.add_argument("--account-id")
    p_wsm.add_argument(
        "--instance-id",
        "--requested-instance-id",
        dest="requested_instance_id",
        help="Reuse a specific online ephemeral/standby GPU instance ID",
    )
    p_wsm.add_argument(
        "--retain-after-smoke",
        action="store_true",
        help="Keep the GPU instance retained after smoke instead of shutting it down immediately",
    )
    p_wsm.add_argument(
        "--preserve-original-images",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override lossless original reference image transport for smoke",
    )
    p_wsm.add_argument("--idempotency-key", default=None, help="Optional fixed Idempotency-Key for safe smoke retries")
    p_wsm.add_argument("--param", action="append", help="key=value parameter override")
    p_wsm.add_argument("--ref", action="append", help="param_key=./local_image.png")
    p_wsm.add_argument("--wait", action="store_true")
    p_wsm.add_argument("--max-attempts", type=int, help="Auto-cancel smoke job if GPU allocation retries reach N")
    p_wsm.add_argument("--out")
    p_wsm.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=900.0)
    p_wsm.add_argument("--events", action="store_true", help="Include full job events list")
    p_wsm.add_argument("--full", action="store_true", help="Return full raw job payload including events, logs, and timing_details")
    p_wp = w_sub.add_parser("publish", help="Accept smoke (optional) and publish workflow (compact by default)")
    p_wp.add_argument("workflow_id")
    p_wp.add_argument("--smoke-job")
    p_wp.add_argument("--full", action="store_true", help="Return full raw workflow rows including object_info/api_graph")
    p_wdel = w_sub.add_parser("delete", help="Delete a workflow draft")
    p_wdel.add_argument("workflow_id")

    # creation-api (SillyTavern Creation Relay)
    p_ca = sub.add_parser("creation-api", help="SillyTavern Creation Relay API export, check, authorize, and test")
    ca_sub = p_ca.add_subparsers(dest="creation_api_cmd", required=True)
    p_cas = ca_sub.add_parser("status", help="Inspect creation API status, keys, and URLs (redacted & compact by default)")
    p_cas.add_argument("--show-secrets", action="store_true", help="Show unredacted path_code and tokenized URLs")
    p_cas.add_argument("--full", action="store_true", help="Include full historical warmups, deleted pool instances, and verbose workflows")
    p_cae = ca_sub.add_parser("export", help="Export SillyTavern template (all 6 placeholders) and verify match")
    p_cae.add_argument("workflow")
    p_cae.add_argument("-o", "--out")
    p_cae.add_argument("--key-id")
    p_cae.add_argument("--weak", action="store_true", help="Check match against default weak channel")
    p_cae.add_argument(
        "--prompt-prefix",
        help="Trigger prefix or custom template containing %%prompt%% (e.g. '...@ye_jj, %%prompt%%\\n%%nl%%')",
    )
    p_cae.add_argument(
        "--prompt-nl-position",
        choices=["before", "after", "none"],
        default="before",
        help="Where to place %%nl%% relative to %%prompt%% when --prompt-prefix has no %%prompt%% (default: before)",
    )
    p_cae.add_argument(
        "--negative-prefix",
        help="Base negative prompt prefix or custom template containing %%negative_prompt%%",
    )
    p_cae.add_argument(
        "--keep-negative-base",
        action="store_true",
        help="Preserve the workflow's original negative prompt text before %%negative_prompt%%",
    )
    p_cae.add_argument("--no-prompt", action="store_true")
    p_cae.add_argument("--no-negative", action="store_true")
    p_cae.add_argument("--no-width", action="store_true")
    p_cae.add_argument("--no-height", action="store_true")
    p_cae.add_argument("--no-seed", action="store_true")
    p_cae.add_argument("--width", type=int, help="Sample width for built-in verification check")
    p_cae.add_argument("--height", type=int, help="Sample height for built-in verification check")
    p_cae.add_argument("--seed", type=int, default=DEFAULT_LARGE_SEED, help="Sample seed (default: 53-bit SillyTavern seed)")
    p_cae.add_argument("--full", action="store_true", help="Include unmatched workflow differences[] in built-in check result")
    p_cac = ca_sub.add_parser("check", help="Check SillyTavern JSON matching against published creation workflows")
    p_cac.add_argument("workflow")
    p_cac.add_argument("--key-id")
    p_cac.add_argument("--weak", action="store_true", help="Check against default weak channel")
    p_cac.add_argument("--substitute", action="store_true", help="Force placeholder substitution (auto-enabled when placeholders are present)")
    p_cac.add_argument("--no-substitute", action="store_true", help="Disable automatic placeholder substitution")
    p_cac.add_argument("--prompt", default="sample verification prompt")
    p_cac.add_argument("--negative", default="")
    p_cac.add_argument("--nl", default=None, help="Optional replacement for %%nl%% placeholder (default: newline '\\n')")
    p_cac.add_argument("--seed", type=int, default=DEFAULT_LARGE_SEED)
    p_cac.add_argument("--width", type=int, default=1024)
    p_cac.add_argument("--height", type=int, default=1024)
    p_cac.add_argument("--full", action="store_true", help="Include full differences[] even when status == matched")
    p_caa = ca_sub.add_parser("authorize", help="Add/remove authorized workflow IDs on a creation API key")
    p_caa.add_argument("--key-id", required=True)
    p_caa.add_argument("--add", action="append")
    p_caa.add_argument("--remove", action="append")
    p_caw = ca_sub.add_parser("warmup", help="Warm up a published workflow on creation pool")
    p_caw.add_argument("workflow")
    p_caw.add_argument("--wait", action="store_true")
    p_caw.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)
    p_cat = ca_sub.add_parser("test", help="Run end-to-end test through /comfy/creation")
    p_cat.add_argument("workflow")
    p_cat.add_argument("--workflow-id")
    p_cat.add_argument("--key-id")
    p_cat.add_argument("--prompt", default="a quiet studio test scene")
    p_cat.add_argument("--negative", default="")
    p_cat.add_argument("--nl", default=None, help="Optional replacement for %%nl%% placeholder (default: newline '\\n')")
    p_cat.add_argument("--seed", type=int, default=42)
    p_cat.add_argument("--width", type=int, default=1024)
    p_cat.add_argument("--height", type=int, default=1024)
    p_cat.add_argument("--out")
    p_cat.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)

    # accounts
    p_acc = sub.add_parser("accounts", aliases=["account"], help="Inspect sanitized Google Colab/Drive accounts and active instance counts")
    acc_sub = p_acc.add_subparsers(dest="accounts_cmd", required=True)
    p_accl = acc_sub.add_parser("list", help="List accounts (sanitized summary by default)")
    p_accl.add_argument("--idle-only", action="store_true", help="Only show accounts with 0 active instances")
    p_accl.add_argument("--include-archived", action="store_true", help="Include archived accounts")
    p_accl.add_argument("--full", action="store_true", help="Return full public account records")

    # jobs
    p_j = sub.add_parser("jobs", aliases=["job"], help="List, inspect/wait, or cancel Studio jobs (smoke, warmup, generation)")
    j_sub = p_j.add_subparsers(dest="jobs_cmd", required=True)
    p_jl = j_sub.add_parser("list", help="List jobs (compact summary by default)")
    p_jl.add_argument("--active", action="store_true", help="Only show active/in-progress jobs")
    p_jl.add_argument("--project-id")
    p_jl.add_argument("--include-cleared", action="store_true")
    p_jl.add_argument("--limit", type=int, default=None, help="Page size limit")
    p_jl.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
    p_jl.add_argument("--full", action="store_true")
    p_js = j_sub.add_parser("status", help="Inspect or wait on a job by ID (compact by default)")
    p_js.add_argument("job_id")
    p_js.add_argument("--wait", action="store_true")
    p_js.add_argument("--max-attempts", type=int, help="Auto-cancel job if GPU allocation retries reach N")
    p_js.add_argument("--out")
    p_js.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=900.0)
    p_js.add_argument("--events", action="store_true", help="Include full job events list")
    p_js.add_argument("--full", action="store_true", help="Return full raw job payload including events, logs, and timing_details")
    p_jc = j_sub.add_parser("cancel", help="Cancel a job by ID")
    p_jc.add_argument("job_id")

    # gen (Daily generation)
    p_g = sub.add_parser("gen", help="Creation-mode image/video generation and gallery management")
    g_sub = p_g.add_subparsers(dest="gen_cmd", required=True)
    p_gr = g_sub.add_parser("run", help="Submit a creation-mode generation job (compact by default)")
    p_gr.add_argument("workflow", help="workflow_key or workflow ID")
    p_gr.add_argument("--version")
    p_gr.add_argument("--project-id")
    p_gr.add_argument("--provider", choices=["colab", "mock"], default="colab")
    p_gr.add_argument("--gpu")
    p_gr.add_argument("--lifecycle", choices=["save", "batch", "smart", "retain"])
    p_gr.add_argument("--account-id")
    p_gr.add_argument("--instance-id")
    p_gr.add_argument("--prompt")
    p_gr.add_argument("--negative")
    p_gr.add_argument("--seed", type=int)
    p_gr.add_argument("--param", action="append")
    p_gr.add_argument("--ref", action="append")
    p_gr.add_argument("--wait", action="store_true")
    p_gr.add_argument("--max-attempts", type=int, help="Auto-cancel job if GPU allocation retries reach N")
    p_gr.add_argument("--out")
    p_gr.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=900.0)
    p_gr.add_argument("--events", action="store_true", help="Include full job events list")
    p_gr.add_argument("--full", action="store_true", help="Return full raw job payload")
    p_gj = g_sub.add_parser("job", help="Inspect or wait on an existing job (compact by default)")
    p_gj.add_argument("job_id")
    p_gj.add_argument("--wait", action="store_true")
    p_gj.add_argument("--max-attempts", type=int, help="Auto-cancel job if GPU allocation retries reach N")
    p_gj.add_argument("--out")
    p_gj.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=900.0)
    p_gj.add_argument("--events", action="store_true", help="Include full job events list")
    p_gj.add_argument("--full", action="store_true", help="Return full raw job payload")
    p_gc = g_sub.add_parser("cancel", help="Cancel a job")
    p_gc.add_argument("job_id")
    p_gg = g_sub.add_parser("gallery", help="List/search generated gallery works (compact & limited by default)")
    p_gg.add_argument("--project-id")
    p_gg.add_argument("--q", dest="query")
    p_gg.add_argument("--limit", type=int, default=20, help="Max items to return (default: 20)")
    p_gg.add_argument("--full", action="store_true", help="Return full gallery asset records")
    p_gd = g_sub.add_parser("download", help="Download a Studio asset by ID")
    p_gd.add_argument("asset_id")
    p_gd.add_argument("-o", "--out", required=True)

    # reverse (Image Prompt Reverse)
    p_rev = sub.add_parser("reverse", help="Reverse-engineer prompts/tags from an image (HF Space WD14, Colab VLM, or mock)")
    rev_sub = p_rev.add_subparsers(dest="reverse_cmd", required=True)
    p_rcat = rev_sub.add_parser("catalog", help="List available image reverse models")
    p_rcat.add_argument("--provider", choices=["hf_space", "colab", "mock"], default="hf_space")
    p_rrun = rev_sub.add_parser("run", help="Run an image prompt reverse job")
    p_rrun.add_argument("--file", help="Local image file path")
    p_rrun.add_argument("--asset-id", help="Existing Studio asset ID")
    p_rrun.add_argument("--url", help="Remote image URL")
    p_rrun.add_argument("--project-id")
    p_rrun.add_argument("--provider", choices=["hf_space", "colab", "mock"], default="hf_space")
    p_rrun.add_argument("--model-key", default="wd14-eva02-large-v3")
    p_rrun.add_argument("--tag-model-key")
    p_rrun.add_argument("--output-style", default="danbooru_tags")
    p_rrun.add_argument("--target-mode", choices=["hf_space", "create_new", "reuse_instance"])
    p_rrun.add_argument("--instance-id")
    p_rrun.add_argument("--gpu")
    p_rrun.add_argument("--account-id")
    p_rrun.add_argument("--lifecycle", choices=["save", "smart", "retain"], default="smart")
    p_rrun.add_argument("--workflow-id")
    p_rrun.add_argument("--extra-instruction", default="")
    p_rrun.add_argument("--wait", action="store_true")
    p_rrun.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=300.0)
    p_rrun.add_argument("--full", action="store_true", help="Return full raw job payload")

    # instances
    p_i = sub.add_parser("instances", aliases=["instance"], help="Inspect, stop, or domain-transfer GPU instances")
    i_sub = p_i.add_subparsers(dest="instances_cmd", required=True)
    p_il = i_sub.add_parser("list", help="List active GPU instances (pass --all for deleted history)")
    p_il.add_argument("--all", dest="include_all", action="store_true", help="Include deleted historical instances")
    p_is = i_sub.add_parser("stop", help="Stop an instance")
    p_is.add_argument("instance_id")
    p_is.add_argument("--idempotency-key", default=None, help="Optional fixed Idempotency-Key for safe stop retries")
    p_it = i_sub.add_parser("transfer", help="Domain-transfer an instance between native, creation, and ephemeral pools")
    p_it.add_argument("instance_id")
    p_it.add_argument(
        "--target",
        "--target-pool",
        dest="target",
        choices=["creation", "native", "ephemeral"],
        required=False,
        default=None,
        help="Target pool (required unless --preview is set)",
    )
    p_it.add_argument("--preview", action="store_true")
    p_it.add_argument("--retain-idle-minutes", type=int, default=None, help="Idle retain minutes for creation or native target pool")
    p_it.add_argument("--model-storage-mode", choices=["local", "drive_mount"], default=None, help="Native target model storage mode")
    p_it.add_argument("--cache-gb", type=int, default=None, help="Native local SSD cache size in GB")
    p_it.add_argument("--cache-max-age-minutes", type=int, default=None, help="Native local SSD cache max age in minutes")
    p_it.add_argument("--max-runtime-minutes", type=int, default=None, help="Native target max runtime cap in minutes")
    p_it.add_argument("--plugin-generation", default=None, help="Optional 64-hex native plugin manifest generation")
    p_it.add_argument("--expected-version", type=int, default=None, help="Optional optimistic lock expected_version")
    p_it.add_argument("--idempotency-key", default=None, help="Optional fixed Idempotency-Key for safe transfer retries")
    p_it.add_argument("--wait", action="store_true", help="Wait for transfer_job_id to finish")
    p_it.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=300.0)
    p_it.add_argument("--full", action="store_true", help="Return full raw transfer job payload when --wait is set")

    # mcp (Local stdio MCP server)
    p_mcp = sub.add_parser("mcp", help="Run local stdio MCP server for Claude Desktop / Cursor / Codex / T3 Code")
    p_mcp.add_argument(
        "--profile",
        choices=["readonly", "generate", "admin"],
        default=None,
        help="Permission profile (env STUDIO_MCP_PROFILE, default: generate)",
    )
    p_mcp.add_argument(
        "--toolsets",
        default=None,
        help="Comma-separated toolsets: generate,native,onboarding or all (env STUDIO_MCP_TOOLSETS, default: generate)",
    )
    p_mcp.add_argument(
        "--image-max-dim",
        type=int,
        default=None,
        help="Max thumbnail dimension for inline MCP ImageContent (default: 1024)",
    )
    p_mcp.add_argument(
        "--max-wait-seconds",
        type=float,
        default=None,
        help="Upper cap for per-call wait_seconds (default: 300s; env STUDIO_MCP_MAX_WAIT_SECONDS)",
    )
    p_mcp.add_argument(
        "--max-response-bytes",
        type=int,
        default=None,
        help="Hard UTF-8 byte budget per MCP tool response before safe trim + local spill file (default: 12000; 0 disables)",
    )

    return parser


class _ExitResult:
    """Wrapper allowing a CLI handler to emit structured JSON while returning a non-zero exit code."""

    def __init__(self, payload: Any, exit_code: int = 0) -> None:
        self.payload = payload
        self.exit_code = exit_code


def main(argv: list[str] | None = None, *, client: StudioClient | None = None) -> int:
    global _QUIET_PROGRESS
    parser = build_parser()
    args = parser.parse_args(argv)
    prev_quiet = _QUIET_PROGRESS
    _QUIET_PROGRESS = bool(getattr(args, "quiet", False)) or (
        os.getenv("CCS_NO_PROGRESS", "").strip().lower() in {"1", "true", "yes"}
    )
    json_out = getattr(args, "json_out", None)
    try:
        if args.command == "config":
            _emit(_cmd_config(args), compact=args.compact, json_out=json_out)
            return 0
        if args.command == "mcp":
            from .mcp_server import run_stdio_server

            base_url, token = _resolve_connection(args)
            run_stdio_server(
                base_url=base_url,
                token=token,
                profile=args.profile,
                toolsets=args.toolsets,
                image_max_dim=args.image_max_dim,
                max_wait_seconds=args.max_wait_seconds,
                max_response_bytes=args.max_response_bytes,
            )
            return 0
        owns_client = client is None
        if owns_client:
            base_url, token = _resolve_connection(args)
            client = StudioClient(base_url, token)
        try:
            dispatch = {
                "status": _cmd_status,
                "models": _cmd_models,
                "model": _cmd_models,
                "native": _cmd_native,
                "native-api": _cmd_native_api,
                "workflow": _cmd_workflow,
                "workflows": _cmd_workflow,
                "creation-api": _cmd_creation_api,
                "accounts": _cmd_accounts,
                "account": _cmd_accounts,
                "jobs": _cmd_jobs,
                "job": _cmd_jobs,
                "gen": _cmd_gen,
                "reverse": _cmd_reverse,
                "instances": _cmd_instances,
                "instance": _cmd_instances,
            }
            result = dispatch[args.command](client, args)
            exit_code = 0
            if isinstance(result, _ExitResult):
                exit_code = result.exit_code
                result = result.payload
            _emit(result, compact=args.compact, json_out=json_out)
            return exit_code
        finally:
            if owns_client and client is not None:
                client.close()
    except StudioClientError as exc:
        _emit({"ok": False, **exc.to_dict()}, compact=args.compact, json_out=json_out)
        return 1
    except Exception as exc:
        _emit({"ok": False, "error": str(exc), "code": "CLI_ERROR"}, compact=args.compact, json_out=json_out)
        return 1
    finally:
        _QUIET_PROGRESS = prev_quiet


if __name__ == "__main__":
    raise SystemExit(main())
