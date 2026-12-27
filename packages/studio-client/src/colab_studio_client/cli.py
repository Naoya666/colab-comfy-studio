"""Agent-friendly CLI (`ccs` / `studio-cli`) for Colab GPU Studio.

Outputs structured JSON to stdout and lightweight progress messages to stderr so
Coding Agents (T3 Code, Codex CLI, AGY CLI) and humans can drive model onboarding,
Native ComfyUI, Native SillyTavern Relay API, gallery, and image reverse without SSH.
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
    StudioClient,
    StudioClientError,
    load_json_file,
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
    coerce_int_seed,
    extract_prefs_patch_keys,
    get_studio_status,
    gpu_spec,
    inspect_models_with_dedupe,
    list_accounts_data,
    list_models_data,
    list_native_workflow_fingerprints,
    normalize_allocation_channel,
    parse_key_value_overrides,
    prepare_and_submit_native_create,
    read_config,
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
    summarize_rest_quota_overview,
    summarize_workflow_prefs,
    summarize_workspace_overview,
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
        if not isinstance(p, dict):
            printer.emit(("raw", str(p)), f"[{prefix}] {p}")
            return
        ident = str(p.get("prompt_id") or p.get("restart_id") or p.get("node_id") or "")[:8]
        state = p.get("state") or "running"
        stage = p.get("stage")
        pos = p.get("queue_position")
        pending = p.get("queue_pending")
        done = p.get("done")
        total = p.get("total")
        elapsed = p.get("elapsed_s")
        message = p.get("message")
        parts = [f"state={state}"]
        if stage:
            parts.append(f"stage={stage}")
        if done is not None and total is not None:
            parts.append(f"{done}/{total}")
        if pos is not None:
            parts.append(f"pos={pos}")
        if pending is not None and state == "queued":
            parts.append(f"pending={pending}")
        if elapsed is not None:
            parts.append(f"elapsed={int(elapsed)}s")
        if message:
            parts.append(str(message))
        sig = (state, stage, pos, done, total)
        tag = f"{prefix} {ident}" if ident else prefix
        printer.emit(sig, f"[{tag}] {' '.join(parts)}", force=state in {"succeeded", "failed"})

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
    remote_only: bool = False,
) -> dict[str, Any]:
    return add_single_model_item(
        client,
        url=url,
        model_type=model_type,
        filename=filename,
        sha256=sha256,
        no_prepare=no_prepare,
        remote_only=remote_only,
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
    print(rendered, flush=True)


def _silence_broken_pipe() -> None:
    devnull: int | None = None
    try:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
    except (OSError, ValueError, AttributeError):
        pass
    finally:
        if devnull is not None:
            try:
                os.close(devnull)
            except OSError:
                pass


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


def _gpu_spec(gpu: str | None) -> dict[str, str] | None:
    return gpu_spec(gpu)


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
            fields=getattr(args, "fields", None),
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
            include_civitai_red=bool(getattr(args, "include_civitai_red", False)),
            creator=creator,
            source=getattr(args, "source", None),
            model_type=getattr(args, "model_type", None),
            base_model=getattr(args, "base_model", None),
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
        return summarize_hf_files_result(
            client.search_hf_files(
                repo_ids=args.repos,
                query=args.query or "",
                filenames=args.filenames,
                model_type=args.model_type,
                revision=args.revision,
                repo_type=args.repo_type,
                limit=args.limit,
            ),
            full=bool(getattr(args, "full", False)),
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
    if sub == "drive-usage":
        return client.model_drive_usage()
    if sub == "check":
        return client.check_library_model(args.model_id)
    if sub == "update":
        patch: dict[str, Any] = {}
        if args.display_name is not None:
            patch["display_name"] = args.display_name
        if args.architecture is not None:
            patch["architecture"] = args.architecture
        if args.tags is not None:
            patch["tags"] = list(args.tags)
        if args.trigger_words is not None:
            patch["trigger_words"] = list(args.trigger_words)
        if args.external_source_url is not None:
            patch["external_source_url"] = args.external_source_url
        if not patch:
            raise StudioClientError("models update 至少需提供一个待更新字段", code="CLI_INPUT")
        return client.update_library_model(args.model_id, patch)
    if sub == "delete":
        return client.delete_library_model(
            args.model_id,
            confirm_references=bool(args.confirm_references),
            delete_file=bool(args.delete_file),
        )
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
                remote_only=bool(getattr(args, "remote_only", False)),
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
                    remote_only=bool(getattr(args, "remote_only", False)) or bool(spec.get("remote_only")),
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
        if getattr(args, "wait", False):
            try:
                raw_st = client.wait_native_ready(
                    timeout=getattr(args, "timeout", 600.0),
                    on_progress=_make_native_start_logger(),
                    return_if_idle=True,
                )
            except StudioClientError as exc:
                if exc.code == "WAIT_TIMEOUT":
                    return _timeout_result(
                        exc,
                        resume_command="ccs native status --wait",
                        extra={"status": _summarize_native_status(exc.detail, include_events=args.events, full=args.full)},
                    )
                raise
            st = _summarize_native_status(raw_st, include_events=args.events, full=args.full)
            if isinstance(st, dict) and not st.get("ready"):
                st = {**st, "waited": False, "note": "当前没有进行中的原生启动任务，可执行 ccs native start 启动。"}
            return st
        return _summarize_native_status(
            client.native_status(),
            include_events=args.events,
            full=args.full,
        )
    if sub == "telemetry":
        return client.native_telemetry(refresh=args.refresh)
    if sub == "quota":
        return summarize_rest_quota_overview(client.rest_quota(), full=bool(getattr(args, "full", False)))
    if sub == "start":
        payload: dict[str, Any] = {}
        channel = normalize_allocation_channel(getattr(args, "channel", "cli"))
        if channel:
            payload["allocation_channel"] = channel
        if args.gpu:
            payload["spec"] = _gpu_spec(args.gpu)
        if args.account_id:
            payload["account_id"] = args.account_id
        if getattr(args, "account_selection_strategy", None):
            payload["account_selection_strategy"] = args.account_selection_strategy
        if getattr(args, "instance_id", None):
            payload["instance_id"] = args.instance_id
        if args.storage:
            if args.storage == "drive_mount":
                _stderr("[native-start] --storage drive_mount is deprecated and mapped to local")
                payload["model_storage_mode"] = "local"
            else:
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
            raw = client.native_workflows_list(
                refresh=args.refresh,
                offline=bool(getattr(args, "offline", False)),
                account_id=getattr(args, "account_id", None),
            )
            q_str = (getattr(args, "query", None) or "").strip().lower()
            lim = getattr(args, "limit", None)
            off = max(0, int(getattr(args, "offset", 0) or 0))
            if (q_str or lim is not None or off > 0) and isinstance(raw, dict) and isinstance(raw.get("workflows"), list):
                rows = raw["workflows"]
                if q_str:
                    rows = [
                        w for w in rows
                        if isinstance(w, dict) and q_str in (
                            f"{w.get('path') or ''} {w.get('display_name') or ''} {w.get('category') or ''}".lower()
                        )
                    ]
                total = len(rows)
                sliced = rows[off: off + max(1, int(lim))] if lim is not None else rows[off:]
                return {**raw, "workflows": sliced, "total": total, "offset": off, "limit": lim}
            return raw
        if wf_sub == "fingerprint":
            return list_native_workflow_fingerprints(
                client,
                refresh=args.refresh,
                compare_path=args.compare,
                query=getattr(args, "query", None),
                limit=getattr(args, "limit", None),
                offset=int(getattr(args, "offset", 0) or 0),
                full=bool(getattr(args, "full", False)),
            )
        if wf_sub == "pull":
            raw_bytes, meta = client.native_workflows_pull(
                args.name,
                source=getattr(args, "source", "comfy"),
                account_id=getattr(args, "account_id", None),
            )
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
            api_wf_obj = load_json_file(args.api_file) if getattr(args, "api_file", None) else None
            meta: dict[str, Any] = {}
            if getattr(args, "category", None):
                meta["category"] = args.category
            if getattr(args, "cover_asset_id", None):
                meta["cover_asset_id"] = args.cover_asset_id
            if getattr(args, "display_name", None):
                meta["display_name"] = args.display_name
            res = client.native_workflows_push(
                target_name,
                src_path.read_bytes(),
                overwrite=args.overwrite,
                refresh=not args.no_refresh,
                via_userdata=args.userdata,
                sync_local=src_path if args.sync_local else None,
                target=getattr(args, "target", "comfy"),
                convert_api_to_canvas=bool(getattr(args, "convert_canvas", False)),
                bind_api=True if (getattr(args, "bind_api", False) or api_wf_obj is not None) else None,
                api_workflow=api_wf_obj,
                metadata=meta or None,
                account_id=getattr(args, "account_id", None),
            )
            if isinstance(res, dict) and isinstance(res.get("workflow"), dict) and isinstance(res["workflow"].get("prefs"), dict):
                wf_meta = dict(res["workflow"])
                wf_key = f"{res.get('source') or getattr(args, 'target', 'comfy')}:{res.get('path') or target_name}"
                wf_meta["prefs"] = summarize_workflow_prefs(wf_meta["prefs"], updated_keys=[wf_key])
                res = {**res, "workflow": wf_meta}
            return res
        if wf_sub == "fetch-url":
            res = client.native_workflow_fetch_url(args.url)
            if args.out and isinstance(res, dict) and isinstance(res.get("workflow"), dict):
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(res["workflow"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return {
                    **{k: v for k, v in res.items() if k not in {"workflow", "ui_graph", "api_graph", "preview_data_url"}},
                    "saved_to": str(out_path.resolve()),
                }
            if isinstance(res, dict):
                res = {k: v for k, v in res.items() if k != "preview_data_url"}
            return res
        if wf_sub == "import":
            src_str = str(args.source).strip()
            api_wf_obj = load_json_file(args.api_file) if args.api_file else None
            if src_str.startswith(("http://", "https://")):
                fetched = client.native_workflow_fetch_url(src_str)
                wf_doc = fetched.get("workflow")
                if not isinstance(wf_doc, dict):
                    raise StudioClientError("远程链接未解析出有效工作流 JSON", detail=fetched)
                if api_wf_obj is None and isinstance(fetched.get("api_graph"), dict):
                    api_wf_obj = fetched["api_graph"]
                target_name = args.name or str(fetched.get("source_name") or "imported-workflow.json")
            else:
                src_path = Path(src_str)
                if not src_path.is_file():
                    raise StudioClientError(f"本地工作流文件不存在：{src_path}", code="FILE_NOT_FOUND")
                wf_doc = load_json_file(src_path)
                target_name = args.name or src_path.name
            meta: dict[str, Any] = {}
            if args.display_name:
                meta["display_name"] = args.display_name
            if args.category:
                meta["category"] = args.category
            if args.description:
                meta["description"] = args.description
            return client.native_workflow_import(
                target_name,
                wf_doc,
                api_workflow=api_wf_obj,
                bind_api=True if (args.bind_api or api_wf_obj is not None) else None,
                overwrite=args.overwrite,
                target=args.target,
                account_id=args.account_id,
                metadata=meta or None,
                convert_api_to_canvas=not args.no_convert_canvas,
            )
        if wf_sub == "bind-api":
            api_wf_obj = load_json_file(args.api_file) if args.api_file else None
            return client.native_workflow_bind_api(
                args.canvas_path,
                api_workflow=api_wf_obj,
                api_path=args.api_path,
                warmup_path=args.warmup_path,
                use_captured=bool(args.use_captured),
                source_asset_id=args.from_output,
                cover_asset_id=args.cover_asset_id,
                set_cover_if_empty=bool(args.set_cover_if_empty),
                account_id=args.account_id,
            )
        if wf_sub == "unbind-api":
            return client.native_workflow_unbind_api(
                args.canvas_path,
                delete_warmup_file=bool(args.delete_warmup),
                account_id=args.account_id,
            )
        if wf_sub == "export-tavern":
            res = client.native_workflow_export_tavern(
                args.path,
                source=args.source,
                include_fixed_prompts=not args.no_fixed_prompts,
                include_nl=bool(getattr(args, "include_nl", False)),
                prompt_placeholder=getattr(args, "prompt_placeholder", None),
                account_id=args.account_id,
            )
            if args.out and isinstance(res, dict) and isinstance(res.get("template"), dict):
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(res["template"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return {**{k: v for k, v in res.items() if k != "template"}, "saved_to": str(out_path.resolve())}
            return res
        if wf_sub == "prefs":
            if args.prefs_cmd == "get":
                return summarize_workflow_prefs(
                    client.native_workflow_prefs_get(account_id=args.account_id),
                    full=bool(getattr(args, "full", False)),
                    path=getattr(args, "path", None),
                    query=getattr(args, "query", None),
                )
            patch_payload: dict[str, Any] = {}
            if getattr(args, "json", None):
                raw_patch = _load_json_arg(args.json)
                if not isinstance(raw_patch, dict):
                    raise StudioClientError("--json 必须为 JSON 对象", code="CLI_INPUT")
                patch_payload = dict(raw_patch)
            elif getattr(args, "path", None):
                sc_item: dict[str, Any] = {
                    "source": getattr(args, "source", "comfy") or "comfy",
                    "path": args.path,
                }
                if getattr(args, "category", None) is not None:
                    sc_item["category"] = args.category
                if getattr(args, "cover_asset_id", None) is not None:
                    sc_item["cover_asset_id"] = args.cover_asset_id
                if getattr(args, "display_name", None) is not None:
                    sc_item["display_name"] = args.display_name
                if getattr(args, "favorite", None) is not None:
                    sc_item["favorite"] = bool(args.favorite)
                if len(sc_item) <= 2:
                    raise StudioClientError("快捷 prefs patch 需要至少提供一个更新字段（--category / --cover-asset-id / --display-name / --favorite）", code="CLI_INPUT")
                patch_payload = {"items": [sc_item]}
            else:
                raise StudioClientError("prefs patch 需要提供 --json 或 --path + 更新字段", code="CLI_INPUT")
            if args.account_id and not patch_payload.get("account_id"):
                patch_payload["account_id"] = args.account_id
            updated = client.native_workflow_prefs_patch(patch_payload)
            return summarize_workflow_prefs(
                updated,
                full=bool(getattr(args, "full", False)),
                updated_keys=extract_prefs_patch_keys(patch_payload),
            )
        if wf_sub == "delete":
            return client.native_workflow_delete(args.path, source=args.source)
        if wf_sub == "action":
            default_src = "archived" if args.action == "restore" else "comfy"
            parsed_items: list[dict[str, Any]] = []
            for raw_it in args.items:
                if ":" in raw_it:
                    src, pth = raw_it.split(":", 1)
                    parsed_items.append({"source": src.strip() or default_src, "path": pth.strip()})
                else:
                    parsed_items.append({"source": default_src, "path": raw_it.strip()})
            return client.native_workspace_workflows_action(
                args.action,
                parsed_items,
                overwrite=bool(args.overwrite),
                account_id=args.account_id,
            )
        raise StudioClientError("未知的 native workflows 子命令")
    if sub in {"presets", "preset"}:
        if args.native_presets_cmd == "list":
            raw = client.native_presets_list(account_id=args.account_id)
            return summarize_native_presets(raw, full=args.full)
        if args.native_presets_cmd == "import":
            return client.native_preset_import(
                args.preset_id,
                path=args.path,
                overwrite=args.overwrite,
                target=args.target,
                category=args.category,
                account_id=args.account_id,
            )
        raise StudioClientError("未知的 native presets 子命令")
    if sub == "storage":
        if args.native_storage_cmd == "status":
            return client.native_storage()
        if args.native_storage_cmd == "cleanup":
            body: dict[str, Any] = {}
            if args.models:
                body["models"] = list(args.models)
            if args.allow_wild:
                body["allow_wild"] = True
            if args.evict_lru:
                body["evict_recoverable_lru"] = True
            if args.clean_partials:
                body["clean_partials"] = True
            if args.clean_temp:
                body["clean_comfy_temp"] = True
            if args.clean_hf_cache:
                body["clean_hf_cache"] = True
            if args.unload_after:
                body["unload_models_after"] = True
            if not body:
                raise StudioClientError("storage cleanup 至少需提供一个清理选项", code="CLI_INPUT")
            return client.native_storage_cleanup(body)
        raise StudioClientError("未知的 native storage 子命令")
    if sub == "workspace":
        ws_sub = args.native_workspace_cmd
        if ws_sub == "overview":
            raw = client.native_workspace_overview(
                refresh=args.refresh,
                keep_history=args.keep_history,
                account_id=args.account_id,
            )
            return summarize_workspace_overview(raw, full=args.full)
        if ws_sub == "plugins":
            return client.native_workspace_plugins_action(
                args.action,
                args.paths,
                force_in_use=bool(args.force_in_use),
                account_id=args.account_id,
            )
        if ws_sub == "plugins-rollback":
            return client.native_workspace_plugins_rollback(args.generation, account_id=args.account_id)
        if ws_sub == "clean-env-cache":
            return client.native_workspace_delete_env_cache(
                keys=args.keys,
                delete_all=bool(args.all_caches),
                account_id=args.account_id,
            )
        if ws_sub == "clean-orphans":
            return client.native_workspace_cleanup_orphans(
                keep_history=args.keep_history,
                dry_run=not bool(args.apply),
                account_id=args.account_id,
            )
        raise StudioClientError("未知的 native workspace 子命令")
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
        return summarize_native_plugins(
            client.native_plugins(include_live=not args.no_live),
            full=bool(getattr(args, "full", False)),
        )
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
        res = client.native_restart(
            instance_id=args.instance_id,
            wait=bool(getattr(args, "wait", False)),
            wait_for_plugins_durable=bool(getattr(args, "wait_plugins_durable", False)),
            timeout=float(getattr(args, "timeout", 300.0)),
            on_progress=_make_native_run_logger("native-restart") if getattr(args, "wait", False) or getattr(args, "wait_plugins_durable", False) else None,
        )
        failed = isinstance(res, dict) and str(res.get("phase") or "").lower() == "failed"
        return _ExitResult(res, exit_code=1 if failed else 0)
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
            include_nl=bool(getattr(args, "include_nl", False)),
            prompt_placeholder=getattr(args, "prompt_placeholder", None),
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
            resolved_seed = coerce_int_seed(args.seed, field_name="seed")
            test_res = client.native_api_test(
                graph,
                prompt=args.prompt,
                negative=args.negative,
                nl=args.nl,
                seed=resolved_seed if resolved_seed is not None else 42,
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
    if sub == "keys":
        k_sub = args.native_api_keys_cmd
        if k_sub == "create":
            wf_obj = None
            if args.workflow:
                raw_wf = load_json_file(args.workflow)
                wf_obj = raw_wf["prompt"] if isinstance(raw_wf, dict) and isinstance(raw_wf.get("prompt"), dict) else raw_wf
            return client.native_api_create_key(
                args.name,
                mode=args.mode,
                auto_start=bool(args.auto_start),
                workflow=wf_obj,
            )
        if k_sub == "update":
            return client.native_api_update_key(args.key_id, auto_start=bool(args.auto_start))
        if k_sub == "revoke":
            return client.native_api_revoke_key(args.key_id)
        raise StudioClientError("未知的 native-api keys 子命令")
    raise StudioClientError("未知的 native-api 子命令")


def _load_json_arg(raw: str) -> Any:
    stripped = raw.lstrip()
    if stripped.startswith(("{", "[")):
        try:
            return json.loads(raw)
        except ValueError as exc:
            raise StudioClientError(f"无效的 JSON 参数：{exc}", code="CLI_INPUT") from exc
    try:
        p = Path(raw)
        if p.is_file():
            return load_json_file(p)
    except OSError:
        pass
    try:
        return json.loads(raw)
    except ValueError as exc:
        raise StudioClientError(f"无效的 JSON 参数或不存在的文件：{raw}", code="CLI_INPUT") from exc


def _resolve_create_preset_args(args: argparse.Namespace) -> tuple[str, str]:
    """Resolve ``(path, preset_id)`` for ``ccs create presets update|delete``.

    Canonical order matches ``create``: ``<path> --preset-id <id>`` or ``<path> <preset_id>``.
    For backward compatibility with the older ``<preset_id> <path.json>`` positional order,
    swap automatically when the second positional ends with ``.json`` and the first does not.
    """
    first = str(args.path or "").strip()
    opt_pid = str(getattr(args, "preset_id", None) or "").strip()
    pos_pid = str(getattr(args, "preset_id_pos", None) or "").strip()
    if opt_pid:
        if pos_pid:
            raise StudioClientError("不能同时传位置 preset_id 与 --preset-id", code="CLI_INPUT")
        return first, opt_pid
    if not pos_pid:
        raise StudioClientError("请提供 preset_id（推荐：ccs create presets update/delete <path> --preset-id <id>）", code="CLI_INPUT")
    if pos_pid.lower().endswith(".json") and not first.lower().endswith(".json"):
        return pos_pid, first
    return first, pos_pid


def _cmd_create(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.create_cmd
    if sub == "schema":
        raw = client.native_create_schema(args.path, source=args.source, account_id=args.account_id)
        return summarize_create_schema(raw, full=args.full)
    if sub == "upload-image":
        return client.native_create_upload_image(file_path=args.file, studio_asset_id=args.asset_id)
    if sub == "upload-video":
        return client.native_create_upload_video(file_path=args.file, studio_asset_id=args.asset_id)
    if sub == "interrupt":
        return client.native_create_interrupt()
    if sub == "fixed-prompts":
        fp_obj = None if args.clear else _load_json_arg(args.json)
        return client.native_create_save_fixed_prompts(
            args.path,
            fp_obj,
            source=args.source,
            account_id=args.account_id,
        )
    if sub == "presets":
        p_sub = args.create_presets_cmd
        if p_sub == "create":
            doc = _load_json_arg(args.json)
            if not isinstance(doc, dict):
                raise StudioClientError("--json 必须为 JSON 对象", code="CLI_INPUT")
            return client.native_create_preset_create(args.path, doc, source=args.source, account_id=args.account_id)
        if p_sub == "update":
            doc = _load_json_arg(args.json)
            if not isinstance(doc, dict):
                raise StudioClientError("--json 必须为 JSON 对象", code="CLI_INPUT")
            wf_path, pid = _resolve_create_preset_args(args)
            return client.native_create_preset_update(
                pid, wf_path, doc, source=args.source, account_id=args.account_id
            )
        if p_sub == "delete":
            wf_path, pid = _resolve_create_preset_args(args)
            return client.native_create_preset_delete(
                pid, wf_path, source=args.source, account_id=args.account_id
            )
        raise StudioClientError("未知的 create presets 子命令")
    if sub == "status":
        if not args.wait:
            return client.native_create_status(args.prompt_ids)
        try:
            res = client.native_create_wait(
                args.prompt_ids,
                out_dir=args.out,
                timeout=args.timeout,
                on_progress=_make_native_run_logger("create-wait"),
            )
            failed = isinstance(res, dict) and str(res.get("status") or "").lower() == "error"
            return _ExitResult(res, exit_code=1 if failed else 0)
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                pids = " ".join(args.prompt_ids)
                out_arg = f" --out {args.out}" if args.out else ""
                return _timeout_result(
                    exc,
                    resume_command=f"ccs create status {pids} --wait{out_arg}",
                    extra={"prompt_ids": list(args.prompt_ids)},
                )
            raise
    if sub == "run":
        values: dict[str, Any] = {}
        if args.values_json:
            loaded = _load_json_arg(args.values_json)
            if not isinstance(loaded, dict):
                raise StudioClientError("--values-json 必须为 JSON 对象", code="CLI_INPUT")
            values.update(loaded)
        if args.overrides:
            values.update(parse_key_value_overrides(args.overrides))
        images: dict[str, str] = {}
        for img_pair in args.images or []:
            if "=" not in img_pair:
                raise StudioClientError(f"--image 必须为 field=path_or_asset 格式（收到 {img_pair!r}）", code="CLI_INPUT")
            fk, fv = img_pair.split("=", 1)
            images[fk.strip()] = fv.strip()
        videos: dict[str, str] = {}
        for vid_pair in args.videos or []:
            if "=" not in vid_pair:
                raise StudioClientError(f"--video 必须为 field=path_or_asset 格式（收到 {vid_pair!r}）", code="CLI_INPUT")
            fk, fv = vid_pair.split("=", 1)
            videos[fk.strip()] = fv.strip()
        try:
            sub_res = prepare_and_submit_native_create(
                client,
                path=args.path,
                source=args.source,
                values=values,
                images=images or None,
                videos=videos or None,
                batch_count=args.batch,
                randomize_seed=bool(args.randomize_seed),
                account_id=args.account_id,
                prep=bool(args.prep),
                prep_timeout=args.prep_timeout,
                on_prep_progress=_make_native_prep_logger("create"),
            )
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                return _timeout_result(exc, resume_command="ccs native status", extra={"stage": "prep"})
            raise
        prompt_ids = sub_res["prompt_ids"]
        if args.no_wait:
            return sub_res
        try:
            waited = client.native_create_wait(
                prompt_ids,
                out_dir=args.out,
                timeout=args.timeout,
                on_progress=_make_native_run_logger("create-run"),
            )
        except StudioClientError as exc:
            if exc.code == "WAIT_TIMEOUT":
                out_arg = f" --out {args.out}" if args.out else ""
                return _timeout_result(
                    exc,
                    resume_command=f"ccs create status {' '.join(prompt_ids)} --wait{out_arg}",
                    extra={"prompt_ids": prompt_ids, **{k: v for k, v in sub_res.items() if k != "prompt_ids"}},
                )
            raise
        payload = {**waited, **{k: v for k, v in sub_res.items() if k in {"uploaded_images", "uploaded_videos", "prep"}}}
        failed = isinstance(waited, dict) and str(waited.get("status") or "").lower() == "error"
        return _ExitResult(payload, exit_code=1 if failed else 0)
    raise StudioClientError("未知的 create 子命令")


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
        rows = [r for r in client.list_jobs(include_cleared=args.include_cleared) if isinstance(r, dict)]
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


def _cmd_gallery(client: StudioClient, args: argparse.Namespace) -> Any:
    page = client.gallery_page(
        query=args.query,
        source=getattr(args, "source", "auto"),
        limit=args.limit,
        offset=int(getattr(args, "offset", 0) or 0),
        refresh=bool(getattr(args, "refresh", False)),
        media_type=getattr(args, "media_type", None),
        favorite=getattr(args, "favorite", None),
        imgbed=getattr(args, "imgbed", None),
        subfolder=getattr(args, "subfolder", None),
        workflow_key=getattr(args, "workflow_key", None),
        origin=getattr(args, "origin", None),
        start_date=getattr(args, "start_date", None),
        end_date=getattr(args, "end_date", None),
    )
    return summarize_gallery_page(page, full=args.full)


def _cmd_gen(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.gen_cmd
    if sub == "gallery":
        return _cmd_gallery(client, args)
    if sub == "download":
        path = client.download_asset(args.asset_id, args.out)
        return {"asset_id": args.asset_id, "saved_to": path}
    if sub == "workflow":
        res = client.native_output_workflow(args.asset_id)
        if args.out and isinstance(res, dict):
            graph = res.get("api_graph") or res.get("ui_graph") or res.get("workflow")
            if isinstance(graph, dict):
                out_path = Path(args.out)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps(graph, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return {**{k: v for k, v in res.items() if k not in {"api_graph", "ui_graph", "workflow"}}, "saved_to": str(out_path.resolve())}
        return res
    if sub == "favorite":
        return client.native_output_favorite(args.asset_id, favorite=bool(args.favorite))
    if sub == "delete":
        return client.native_output_delete(args.asset_id)
    if sub == "import-reference":
        return client.native_output_import_reference(args.asset_id)
    if sub == "backfill":
        return client.native_outputs_backfill_attribution(
            max_scan=args.max_scan,
            force_rescan=bool(args.force_rescan),
            only_missing_covers=bool(args.only_missing_covers),
            refresh=bool(args.refresh),
        )
    raise StudioClientError("未知的 gen 子命令")


def _cmd_reverse(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.reverse_cmd
    if sub == "catalog":
        return client.reverse_catalog(
            provider=args.provider,
            account_id=getattr(args, "account_id", None),
            account_selection_strategy=getattr(args, "account_selection_strategy", None),
        )
    if sub == "run":
        submitted = submit_image_reverse_job(
            client,
            file_path=args.file,
            asset_id=args.asset_id,
            url=args.url,
            model_key=args.model_key,
            tag_model_key=args.tag_model_key,
            provider=args.provider,
            output_style=args.output_style,
            target_mode=args.target_mode,
            target_instance_id=args.instance_id,
            gpu=args.gpu,
            account_id=args.account_id,
            account_selection_strategy=getattr(args, "account_selection_strategy", None),
            lifecycle=args.lifecycle,
            llm_provider_id=getattr(args, "llm_provider_id", None),
            llm_preset_id=getattr(args, "llm_preset_id", None),
            workflow_id=getattr(args, "workflow_id", None),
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
        total = len(rows)
        off = max(0, int(getattr(args, "offset", 0) or 0))
        lim = getattr(args, "limit", None)
        if lim is not None or off > 0:
            rows = rows[off: off + max(1, int(lim))] if lim is not None else rows[off:]
            return {"total": total, "offset": off, "limit": lim, "instances": rows}
        return {"total": total, "instances": rows}
    if sub == "stop":
        return client.stop_instance(
            args.instance_id,
            idempotency_key=getattr(args, "idempotency_key", None),
        )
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
    p_ml.add_argument("--field", dest="fields", action="append", help="Return only specified model fields (repeatable, e.g. --field filename --field trigger_words --field source_url)")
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
    p_ms = m_sub.add_parser("search", help="Search Hugging Face / Civitai / Civitai.red for candidate models (NSFW included by default)")
    p_ms.add_argument("query", nargs="?", default="", help="Search keyword (optional when --creator is provided)")
    p_ms.add_argument("--creator", help="Filter by Civitai username or Hugging Face author")
    p_ms.add_argument(
        "--source",
        choices=["all", "civitai", "civitai_red", "huggingface"],
        default="all",
        help="Upstream source filter",
    )
    p_ms.add_argument(
        "--include-civitai-red",
        action="store_true",
        help="Also query civitai.red when --source=all",
    )
    p_ms.add_argument(
        "--type",
        dest="model_type",
        help="Optional Civitai model_type filter (checkpoints, controlnet, embeddings, loras, upscale_models, vae)",
    )
    p_ms.add_argument(
        "--base-model",
        dest="base_model",
        help="Optional base model filter (e.g. 'SDXL 1.0', 'Illustrious', 'Pony', 'Flux.1 D')",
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
    p_mhf.add_argument("--full", action="store_true", help="Return raw uncompacted match records including duplicated repo_id/revision/source_url")
    p_ma = m_sub.add_parser("add", help="Register, enqueue (/prepare), and optionally wait for one or more models in Model Library")
    p_ma.add_argument("--url", dest="urls", action="append", help="Model URL (repeatable for batch ingestion)")
    p_ma.add_argument("--type", dest="model_type", help="Model type (required for --url; optional default for --from-json)")
    p_ma.add_argument("--from-json", help="Batch JSON file containing list of {url, type/model_type, filename?, sha256?}")
    p_ma.add_argument("--filename")
    p_ma.add_argument("--sha256")
    p_ma.add_argument("--no-prepare", action="store_true", help="Only create metadata record without calling /prepare")
    p_ma.add_argument("--remote-only", action="store_true", help="Bind model to its download URL as a virtual model without downloading to Drive")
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
    m_sub.add_parser("drive-usage", help="Inspect Google Drive model library storage usage")
    p_mchk = m_sub.add_parser("check", help="Check remote file status/availability for a model library entry")
    p_mchk.add_argument("model_id")
    p_mupd = m_sub.add_parser("update", help="Update metadata (display_name, architecture, tags, trigger_words, source URL) of a library model")
    p_mupd.add_argument("model_id")
    p_mupd.add_argument("--display-name")
    p_mupd.add_argument("--architecture")
    p_mupd.add_argument("--tag", dest="tags", action="append", help="Tag value (repeatable)")
    p_mupd.add_argument("--trigger-word", dest="trigger_words", action="append", help="LoRA trigger word (repeatable)")
    p_mupd.add_argument("--external-source-url", help="Bind external HuggingFace/Civitai source URL")
    p_mdel = m_sub.add_parser("delete", help="Delete a model library index record (optionally deleting the Drive file)")
    p_mdel.add_argument("model_id")
    p_mdel.add_argument("--confirm-references", action="store_true", help="Confirm deletion even if referenced")
    p_mdel.add_argument("--delete-file", action="store_true", help="Also delete the physical file on Google Drive")

    # native
    p_n = sub.add_parser("native", help="Native ComfyUI lifecycle, model prep, and direct execution")
    n_sub = p_n.add_subparsers(dest="native_cmd", required=True)
    p_nst = n_sub.add_parser("status", help="Get native ComfyUI session status (compact by default; pass --wait, --events, or --full)")
    p_nst.add_argument("--events", action="store_true", help="Include full recent lifecycle events list")
    p_nst.add_argument("--full", action="store_true", help="Return full raw status payload including events and full allocation_retry history")
    p_nst.add_argument("--wait", "--wait-until-ready", dest="wait", action="store_true", help="Block until an in-progress Native ComfyUI startup becomes ready (returns immediately if idle)")
    p_nst.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)
    p_nt = n_sub.add_parser("telemetry", help="Get native ComfyUI VRAM/RAM/queue telemetry")
    p_nt.add_argument("--refresh", action="store_true")
    p_nq = n_sub.add_parser("quota", help="Inspect official Colab REST API quota, 4h/24h counts, and 429 cooldowns")
    p_nq.add_argument("--full", action="store_true", help="Return raw REST quota payload")
    p_ns = n_sub.add_parser("start", help="Start native ComfyUI session")
    p_ns.add_argument(
        "--channel",
        choices=["cli", "rest"],
        default="cli",
        help="Allocation channel: cli (Colab CLI tunnel, default) or rest (official Colab REST API, locks GPU spec)",
    )
    p_ns.add_argument("--gpu")
    p_ns.add_argument("--account-id")
    p_ns.add_argument(
        "--account-selection-strategy",
        choices=["smart", "round_robin", "max_balance", "idle_first"],
        default=None,
        help="Multi-account allocation strategy",
    )
    p_ns.add_argument("--instance-id", help="Optional standby instance ID to reuse")
    p_ns.add_argument(
        "--storage",
        choices=["local", "drive_mount"],
        default="local",
        help="Model storage mode (defaults to local; legacy drive_mount is automatically mapped to local)",
    )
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

    p_nw = n_sub.add_parser("workflows", aliases=["workflow"], help="List, pull, push, import, bind API, and manage Drive/ComfyUI workflows (online & offline)")
    nw_sub = p_nw.add_subparsers(dest="native_workflows_cmd", required=True)
    p_nwl = nw_sub.add_parser("list", help="List saved native ComfyUI workflows (auto-falls back to offline Drive workspace)")
    p_nwl.add_argument("--refresh", action="store_true", help="Refresh workflow cache before listing")
    p_nwl.add_argument("--offline", action="store_true", help="Read directly from offline Drive workspace overview")
    p_nwl.add_argument("--account-id", help="Optional Drive account ID")
    p_nwl.add_argument("--q", dest="query", help="Filter workflows by path/display_name/category substring")
    p_nwl.add_argument("--limit", type=int, default=None, help="Page size limit")
    p_nwl.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
    p_nwfp = nw_sub.add_parser("fingerprint", help="List or compare lightweight model/LoRA recipe fingerprints across saved Native ComfyUI workflows")
    p_nwfp.add_argument("--refresh", action="store_true", help="Refresh workflow cache before listing")
    p_nwfp.add_argument("--compare", help="Compare a local workflow JSON against saved Native ComfyUI workflows to detect duplicates/overlaps")
    p_nwfp.add_argument("--q", dest="query", help="Filter listed workflow fingerprints by path/model/LoRA substring")
    p_nwfp.add_argument("--limit", type=int, default=None, help="Page size limit when listing fingerprints")
    p_nwfp.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
    p_nwfp.add_argument("--full", action="store_true", help="Include full saved workflows list even when --compare is set")
    p_nwpull = nw_sub.add_parser("pull", help="Pull a workflow JSON from ComfyUI or offline Drive cache")
    p_nwpull.add_argument("name", help="Workflow relative path (e.g. demo.json or folder/demo.json)")
    p_nwpull.add_argument("--source", choices=["comfy", "warmup"], default="comfy")
    p_nwpull.add_argument("--account-id")
    p_nwpull.add_argument("-o", "--out", help="Write raw workflow bytes to local file")
    p_nwpush = nw_sub.add_parser("push", help="Push a local workflow JSON to ComfyUI/Drive (online or offline) and verify readback")
    p_nwpush.add_argument("file", help="Path to local workflow JSON file")
    p_nwpush.add_argument("--name", help="Remote workflow name/path (default: local filename)")
    p_nwpush.add_argument("--overwrite", action="store_true", help="Overwrite if target workflow already exists")
    p_nwpush.add_argument("--no-refresh", action="store_true", help="Skip post-push workflow list refresh")
    p_nwpush.add_argument("--userdata", action="store_true", help="Write directly to /comfy/native/userdata")
    p_nwpush.add_argument("--sync-local", action="store_true", help="Write canonicalized readback bytes back to local file when json_equal")
    p_nwpush.add_argument("--target", choices=["comfy", "warmup"], default="comfy")
    p_nwpush.add_argument("--convert-canvas", action="store_true", help="Convert API graph to canvas via /workflows/import")
    p_nwpush.add_argument("--bind-api", action="store_true", help="Also bind companion API graph (auto-enabled when --api-file is provided)")
    p_nwpush.add_argument("--api-file", help="Optional companion API JSON file to bind")
    p_nwpush.add_argument("--category", help="Optional workflow architecture category to set in the same call")
    p_nwpush.add_argument("--cover-asset-id", help="Optional workflow cover asset ID (e.g. native:<file_id>) to set in the same call")
    p_nwpush.add_argument("--display-name", help="Optional display name to set in the same call")
    p_nwpush.add_argument("--account-id")
    p_nwfurl = nw_sub.add_parser("fetch-url", help="Fetch and parse a ComfyUI workflow JSON or PNG from an HTTPS URL")
    p_nwfurl.add_argument("url")
    p_nwfurl.add_argument("-o", "--out", help="Save parsed workflow JSON to file")
    p_nwimp = nw_sub.add_parser("import", help="Import a local JSON or remote HTTPS workflow URL into Native ComfyUI / Drive (online or offline)")
    p_nwimp.add_argument("source", help="Local workflow JSON file path or HTTPS URL")
    p_nwimp.add_argument("--name", help="Target workflow relative path (e.g. demo.json)")
    p_nwimp.add_argument("--api-file", help="Optional companion API workflow JSON file to bind")
    p_nwimp.add_argument("--bind-api", action="store_true", help="Bind executable API graph (auto-enabled when --api-file is provided)")
    p_nwimp.add_argument("--no-convert-canvas", action="store_true", help="Keep raw API format without converting to LiteGraph canvas")
    p_nwimp.add_argument("--overwrite", action="store_true")
    p_nwimp.add_argument("--target", choices=["comfy", "warmup"], default="comfy")
    p_nwimp.add_argument("--display-name")
    p_nwimp.add_argument("--category")
    p_nwimp.add_argument("--description")
    p_nwimp.add_argument("--account-id")
    p_nwbind = nw_sub.add_parser("bind-api", help="Bind an executable API workflow to a canvas workflow (from JSON file, warmup path, captured run, or Drive PNG output)")
    p_nwbind.add_argument("canvas_path", help="Canvas workflow relative path (e.g. demo.json)")
    p_nwbind.add_argument("--api-file", help="Local ComfyUI API Prompt JSON file")
    p_nwbind.add_argument("--warmup-path", help="Existing warmup API workflow path on Drive")
    p_nwbind.add_argument("--use-captured", action="store_true", help="Bind from most recent captured canvas run")
    p_nwbind.add_argument("--from-output", help="Extract & bind API graph from a Drive PNG output ID (e.g. native:<file_id>)")
    p_nwbind.add_argument("--api-path", help="Optional custom warmup API storage path")
    p_nwbind.add_argument("--cover-asset-id", help="Optional cover asset ID when --set-cover-if-empty is set")
    p_nwbind.add_argument("--set-cover-if-empty", action="store_true", help="Set workflow cover if currently empty")
    p_nwbind.add_argument("--account-id")
    p_nwunbind = nw_sub.add_parser("unbind-api", help="Unbind the API workflow from a canvas workflow")
    p_nwunbind.add_argument("canvas_path")
    p_nwunbind.add_argument("--delete-warmup", action="store_true", help="Also trash the Drive warmup file when offline")
    p_nwunbind.add_argument("--account-id")
    p_nwtav = nw_sub.add_parser("export-tavern", help="Export a saved workflow as a SillyTavern placeholder template JSON")
    p_nwtav.add_argument("path")
    p_nwtav.add_argument("--source", choices=["comfy", "warmup"], default="comfy")
    p_nwtav.add_argument("--no-fixed-prompts", action="store_true")
    p_nwtav.add_argument("--include-nl", action="store_true", help="Emit dual-channel %%prompt%%\\n%%nl%% placeholder")
    p_nwtav.add_argument("--prompt-placeholder", help="Custom positive prompt placeholder (overrides --include-nl)")
    p_nwtav.add_argument("--account-id")
    p_nwtav.add_argument("-o", "--out", help="Write exported template JSON to local file")
    p_nwpref = nw_sub.add_parser("prefs", help="Get or patch Native workflow preferences (display_name, category, favorite, cover, etc.)")
    nwpref_sub = p_nwpref.add_subparsers(dest="prefs_cmd", required=True)
    p_nwpref_g = nwpref_sub.add_parser("get", help="Get workflow preferences (compact by default; pass --full for raw items)")
    p_nwpref_g.add_argument("--path", help="Filter by workflow path (e.g. demo.json or comfy:demo.json)")
    p_nwpref_g.add_argument("--q", dest="query", help="Filter by substring across path/display_name/category")
    p_nwpref_g.add_argument("--full", action="store_true", help="Return full raw workflow prefs including empty default fields")
    p_nwpref_g.add_argument("--account-id")
    p_nwpref_p = nwpref_sub.add_parser("patch", help="Patch workflow preferences with --json or single-item shortcut flags")
    p_nwpref_p.add_argument("--json", help="JSON string or local JSON file path")
    p_nwpref_p.add_argument("--path", help="Shortcut: workflow relative path (e.g. demo.json)")
    p_nwpref_p.add_argument("--source", choices=["comfy", "warmup"], default="comfy", help="Shortcut workflow source (default: comfy)")
    p_nwpref_p.add_argument("--category", help="Shortcut: set category")
    p_nwpref_p.add_argument("--cover-asset-id", help="Shortcut: set cover_asset_id (e.g. native:<file_id>)")
    p_nwpref_p.add_argument("--display-name", help="Shortcut: set display_name")
    p_nwpref_p.add_argument("--favorite", action="store_true", default=None, help="Shortcut: mark workflow favorite")
    p_nwpref_p.add_argument("--full", action="store_true", help="Return full raw workflow prefs instead of updated_items only")
    p_nwpref_p.add_argument("--account-id")
    p_nwdel = nw_sub.add_parser("delete", help="Delete an online warmup API workflow")
    p_nwdel.add_argument("path")
    p_nwdel.add_argument("--source", choices=["warmup"], default="warmup")
    p_nwact = nw_sub.add_parser("action", help="Apply offline workspace workflow actions (archive, restore, trash)")
    p_nwact.add_argument("action", choices=["archive", "restore", "trash"])
    p_nwact.add_argument("--item", dest="items", action="append", required=True, help="Workflow reference (e.g. comfy:demo.json, archived:demo.json, or warmup:demo.json; repeatable)")
    p_nwact.add_argument("--overwrite", action="store_true")
    p_nwact.add_argument("--account-id")

    p_npre = n_sub.add_parser("presets", aliases=["preset"], help="List or one-click import built-in zero-plugin Native ComfyUI preset workflows")
    npre_sub = p_npre.add_subparsers(dest="native_presets_cmd", required=True)
    p_npre_l = npre_sub.add_parser("list", help="List built-in Native presets with installed state")
    p_npre_l.add_argument("--account-id")
    p_npre_l.add_argument("--full", action="store_true")
    p_npre_i = npre_sub.add_parser("import", help="One-click import a built-in preset into Drive / ComfyUI")
    p_npre_i.add_argument("preset_id")
    p_npre_i.add_argument("--path", help="Custom relative path")
    p_npre_i.add_argument("--overwrite", action="store_true")
    p_npre_i.add_argument("--target", choices=["comfy", "warmup"], default="comfy")
    p_npre_i.add_argument("--category")
    p_npre_i.add_argument("--account-id")

    p_nstor = n_sub.add_parser("storage", help="Inspect or clean up local SSD storage on active Native ComfyUI instance")
    nstor_sub = p_nstor.add_subparsers(dest="native_storage_cmd", required=True)
    nstor_sub.add_parser("status", help="Inspect local SSD model & cache storage usage")
    p_nstor_c = nstor_sub.add_parser("cleanup", help="Clean up local SSD models/caches on active Native ComfyUI")
    p_nstor_c.add_argument("--model", dest="models", action="append", help="Specific model relative path to evict (repeatable)")
    p_nstor_c.add_argument("--allow-wild", action="store_true")
    p_nstor_c.add_argument("--evict-lru", action="store_true")
    p_nstor_c.add_argument("--clean-partials", action="store_true")
    p_nstor_c.add_argument("--clean-temp", action="store_true")
    p_nstor_c.add_argument("--clean-hf-cache", action="store_true")
    p_nstor_c.add_argument("--unload-after", action="store_true")

    p_nws = n_sub.add_parser("workspace", help="Offline Drive workspace overview, plugin management, env-cache & orphan cleanup")
    nws_sub = p_nws.add_subparsers(dest="native_workspace_cmd", required=True)
    p_nws_ov = nws_sub.add_parser("overview", help="Get offline Drive workspace overview (workflows, plugins, env caches)")
    p_nws_ov.add_argument("--refresh", action="store_true")
    p_nws_ov.add_argument("--keep-history", type=int, default=None)
    p_nws_ov.add_argument("--account-id")
    p_nws_ov.add_argument("--full", action="store_true")
    p_nws_pl = nws_sub.add_parser("plugins", help="Apply offline workspace plugin action (disable, enable, remove, purge_disabled)")
    p_nws_pl.add_argument("action", choices=["disable", "enable", "remove", "purge_disabled"])
    p_nws_pl.add_argument("paths", nargs="+")
    p_nws_pl.add_argument("--force-in-use", action="store_true")
    p_nws_pl.add_argument("--account-id")
    p_nws_rb = nws_sub.add_parser("plugins-rollback", help="Rollback persisted plugins manifest to a previous generation")
    p_nws_rb.add_argument("generation")
    p_nws_rb.add_argument("--account-id")
    p_nws_ec = nws_sub.add_parser("clean-env-cache", help="Delete Drive env-cache entries")
    p_nws_ec.add_argument("--key", dest="keys", action="append", help="Specific env-cache key (repeatable)")
    p_nws_ec.add_argument("--all", dest="all_caches", action="store_true", help="Delete all env-cache entries")
    p_nws_ec.add_argument("--account-id")
    p_nws_or = nws_sub.add_parser("clean-orphans", help="Preview (default) or clean up orphan Drive objects")
    p_nws_or.add_argument("--keep-history", type=int, default=None)
    p_nws_or.add_argument("--apply", action="store_true", help="Actually delete orphan objects (default is dry-run)")
    p_nws_or.add_argument("--account-id")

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
    p_npl = n_sub.add_parser("plugins", help="List persisted Studio plugins and live ComfyUI-Manager extensions (compact by default; pass --full for full history)")
    p_npl.add_argument("--no-live", action="store_true", help="Skip live /v2/customnode/installed query")
    p_npl.add_argument("--full", action="store_true", help="Include full persisted plugin history snapshots")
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
    p_nres.add_argument("--wait", action="store_true", help="Poll until restart completes (succeeded/failed)")
    p_nres.add_argument("--wait-plugins-durable", action="store_true", help="Wait for plugin archive durable=true and retry 409 busy before restarting")
    p_nres.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=300.0)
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
    p_nat.add_argument("--include-nl", action="store_true", help="Emit dual-channel %%prompt%%\\n%%nl%% placeholder")
    p_nat.add_argument("--prompt-placeholder", help="Custom positive prompt placeholder (overrides --include-nl)")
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
    p_natest.add_argument("--seed", default="42", help="Integer or numeric string seed (supports lossless 53-bit+ seeds)")
    p_natest.add_argument("--width", type=int, default=1024)
    p_natest.add_argument("--height", type=int, default=1024)
    p_natest.add_argument("--out")
    p_natest.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)
    p_nak = na_sub.add_parser("keys", help="Create, update, or revoke Native Relay API keys")
    nak_sub = p_nak.add_subparsers(dest="native_api_keys_cmd", required=True)
    p_nak_c = nak_sub.add_parser("create", help="Create a new Native Relay API key")
    p_nak_c.add_argument("--name", required=True, help="Display name for the API key")
    p_nak_c.add_argument("--mode", choices=["approved", "trusted"], default="approved")
    p_nak_c.add_argument("--auto-start", action="store_true", help="Allow this key to auto-start Native ComfyUI")
    p_nak_c.add_argument("--workflow", help="Approved ComfyUI API JSON file (required when --mode approved)")
    p_nak_u = nak_sub.add_parser("update", help="Update auto_start permission of an active API key")
    p_nak_u.add_argument("key_id")
    p_nak_u_grp = p_nak_u.add_mutually_exclusive_group(required=True)
    p_nak_u_grp.add_argument("--auto-start", dest="auto_start", action="store_true")
    p_nak_u_grp.add_argument("--no-auto-start", dest="auto_start", action="store_false")
    p_nak_r = nak_sub.add_parser("revoke", help="Revoke an API key by ID")
    p_nak_r.add_argument("key_id")

    # create (Native Quick-Create Form API)
    p_cr = sub.add_parser("create", help="Native Quick-Create workbench: inspect workflow form schema, upload reference images, run & wait")
    cr_sub = p_cr.add_subparsers(dest="create_cmd", required=True)
    p_crs = cr_sub.add_parser("schema", help="Inspect structured Quick-Create form schema for a saved workflow")
    p_crs.add_argument("path", help="Saved workflow relative path (e.g. demo.json)")
    p_crs.add_argument("--source", choices=["comfy", "warmup"], default="comfy")
    p_crs.add_argument("--account-id")
    p_crs.add_argument("--full", action="store_true", help="Include raw available_inputs and uncompacted schema")
    p_cru = cr_sub.add_parser("upload-image", help="Upload a reference/mask image (local file or Studio/native asset ID) to live Native ComfyUI")
    p_cru.add_argument("--file", help="Local image file path")
    p_cru.add_argument("--asset-id", help="Studio asset ID or native:<file_id>")
    p_crv = cr_sub.add_parser("upload-video", help="Upload a source video (local file or Studio/native asset ID) to live Native ComfyUI")
    p_crv.add_argument("--file", help="Local video file path")
    p_crv.add_argument("--asset-id", help="Studio asset ID or native:<file_id>")
    p_crr = cr_sub.add_parser("run", help="Submit a Native Quick-Create form job (with optional image/video upload & model prep) and wait for outputs")
    p_crr.add_argument("path", help="Saved workflow relative path (e.g. demo.json)")
    p_crr.add_argument("--source", choices=["comfy", "warmup"], default="comfy")
    p_crr.add_argument("--set", dest="overrides", action="append", help="Form field override key=value (repeatable; JSON-parsed for numbers/bools/objects)")
    p_crr.add_argument("--values-json", help="JSON object string or local JSON file of form field values")
    p_crr.add_argument("--image", dest="images", action="append", help="Upload & bind image field: field_key=local_path_or_asset_id (repeatable)")
    p_crr.add_argument("--video", dest="videos", action="append", help="Upload & bind video field: field_key=local_path_or_asset_id (repeatable)")
    p_crr.add_argument("--batch", type=int, default=1, help="Batch count (1-20, default: 1)")
    p_crr.add_argument("--randomize-seed", action="store_true")
    p_crr.add_argument("--account-id")
    p_crr.add_argument("--prep", action="store_true", help="Prepare required models on local SSD before submitting")
    p_crr.add_argument("--prep-timeout", type=float, default=900.0)
    p_crr.add_argument("--no-wait", action="store_true", help="Submit and return prompt_ids without waiting")
    p_crr.add_argument("--out", help="Directory to download outputs")
    p_crr.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)
    p_crst = cr_sub.add_parser("status", help="Inspect or resume waiting on Quick-Create prompt_id(s)")
    p_crst.add_argument("prompt_ids", nargs="+")
    p_crst.add_argument("--wait", action="store_true")
    p_crst.add_argument("--out")
    p_crst.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=600.0)
    cr_sub.add_parser("interrupt", help="Interrupt the currently executing Quick-Create prompt")
    p_crfp = cr_sub.add_parser("fixed-prompts", help="Save or clear per-workflow fixed prompts")
    p_crfp.add_argument("path")
    p_crfp.add_argument("--source", choices=["comfy", "warmup"], default="comfy")
    p_crfp.add_argument("--account-id")
    p_crfp_grp = p_crfp.add_mutually_exclusive_group(required=True)
    p_crfp_grp.add_argument("--json", help="Fixed prompts JSON object string or file path")
    p_crfp_grp.add_argument("--clear", action="store_true")
    p_crpr = cr_sub.add_parser("presets", help="Create, update, or delete per-workflow Quick-Create parameter presets")
    crpr_sub = p_crpr.add_subparsers(dest="create_presets_cmd", required=True)
    p_crpr_c = crpr_sub.add_parser("create", help="Create a parameter preset")
    p_crpr_c.add_argument("path")
    p_crpr_c.add_argument("--json", required=True)
    p_crpr_c.add_argument("--source", choices=["comfy", "warmup"], default="comfy")
    p_crpr_c.add_argument("--account-id")
    p_crpr_u = crpr_sub.add_parser("update", help="Update a parameter preset (<path> --preset-id <id> or <path> <preset_id>)")
    p_crpr_u.add_argument("path", help="Workflow relative path (consistent with 'create')")
    p_crpr_u.add_argument("preset_id_pos", nargs="?", help="Preset ID (positional, optional if --preset-id is given)")
    p_crpr_u.add_argument("--preset-id", dest="preset_id", help="Preset ID to update")
    p_crpr_u.add_argument("--json", required=True)
    p_crpr_u.add_argument("--source", choices=["comfy", "warmup"], default="comfy")
    p_crpr_u.add_argument("--account-id")
    p_crpr_d = crpr_sub.add_parser("delete", help="Delete a parameter preset (<path> --preset-id <id> or <path> <preset_id>)")
    p_crpr_d.add_argument("path", help="Workflow relative path (consistent with 'create')")
    p_crpr_d.add_argument("preset_id_pos", nargs="?", help="Preset ID (positional, optional if --preset-id is given)")
    p_crpr_d.add_argument("--preset-id", dest="preset_id", help="Preset ID to delete")
    p_crpr_d.add_argument("--source", choices=["comfy", "warmup"], default="comfy")
    p_crpr_d.add_argument("--account-id")

    # accounts
    p_acc = sub.add_parser("accounts", aliases=["account"], help="Inspect sanitized Google Colab/Drive accounts and active instance counts")
    acc_sub = p_acc.add_subparsers(dest="accounts_cmd", required=True)
    p_accl = acc_sub.add_parser("list", help="List accounts (sanitized summary by default)")
    p_accl.add_argument("--idle-only", action="store_true", help="Only show accounts with 0 active instances")
    p_accl.add_argument("--include-archived", action="store_true", help="Include archived accounts")
    p_accl.add_argument("--full", action="store_true", help="Return full public account records")

    # jobs
    p_j = sub.add_parser("jobs", aliases=["job"], help="List, inspect/wait, or cancel Studio jobs")
    j_sub = p_j.add_subparsers(dest="jobs_cmd", required=True)
    p_jl = j_sub.add_parser("list", help="List jobs (compact summary by default)")
    p_jl.add_argument("--active", action="store_true", help="Only show active/in-progress jobs")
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

    # gallery (top-level shortcut)
    p_gal = sub.add_parser("gallery", help="List/search generated gallery works (compact & paginated by default)")
    for _gp in (p_gal,):
        _gp.add_argument("--q", dest="query")
        _gp.add_argument("--limit", type=int, default=20, help="Max items to return (default: 20)")
        _gp.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
        _gp.add_argument("--source", choices=["auto", "native", "legacy"], default="auto", help="Gallery source (default: auto = Native Drive outputs with legacy fallback)")
        _gp.add_argument("--media-type", choices=["all", "image", "video"], default=None)
        _gp.add_argument("--favorite", choices=["all", "only", "unfavorited"], default=None)
        _gp.add_argument("--imgbed", choices=["all", "only", "not_uploaded"], default=None)
        _gp.add_argument("--subfolder", default=None)
        _gp.add_argument("--workflow-key", default=None)
        _gp.add_argument("--origin", default=None, help="Origin filter (e.g. create, comfy, relay, or comma-separated)")
        _gp.add_argument("--start-date", default=None, help="Start date YYYY-MM-DD (Studio timezone)")
        _gp.add_argument("--end-date", default=None, help="End date YYYY-MM-DD (Studio timezone)")
        _gp.add_argument("--refresh", action="store_true", help="Force incremental Drive sync before listing")
        _gp.add_argument("--full", action="store_true", help="Return full gallery asset records")

    # gen (Gallery & native output operations)
    p_g = sub.add_parser("gen", help="Gallery listing, download, workflow extraction, favorite/delete & attribution backfill")
    g_sub = p_g.add_subparsers(dest="gen_cmd", required=True)
    p_gg = g_sub.add_parser("gallery", help="List/search generated gallery works (compact & paginated by default)")
    p_gg.add_argument("--q", dest="query")
    p_gg.add_argument("--limit", type=int, default=20, help="Max items to return (default: 20)")
    p_gg.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
    p_gg.add_argument("--source", choices=["auto", "native", "legacy"], default="auto", help="Gallery source (default: auto = Native Drive outputs with legacy fallback)")
    p_gg.add_argument("--media-type", choices=["all", "image", "video"], default=None)
    p_gg.add_argument("--favorite", choices=["all", "only", "unfavorited"], default=None)
    p_gg.add_argument("--imgbed", choices=["all", "only", "not_uploaded"], default=None)
    p_gg.add_argument("--subfolder", default=None)
    p_gg.add_argument("--workflow-key", default=None)
    p_gg.add_argument("--origin", default=None)
    p_gg.add_argument("--start-date", default=None)
    p_gg.add_argument("--end-date", default=None)
    p_gg.add_argument("--refresh", action="store_true")
    p_gg.add_argument("--full", action="store_true", help="Return full gallery asset records")
    p_gd = g_sub.add_parser("download", help="Download a Studio asset or native:<file_id> output by ID")
    p_gd.add_argument("asset_id")
    p_gd.add_argument("-o", "--out", required=True)
    p_gwf = g_sub.add_parser("workflow", help="Extract embedded ComfyUI API / UI workflow JSON from a native:<file_id> Drive PNG")
    p_gwf.add_argument("asset_id")
    p_gwf.add_argument("-o", "--out", help="Write extracted workflow JSON to local file")
    p_gfav = g_sub.add_parser("favorite", help="Favorite or unfavorite a native:<file_id> Drive output")
    p_gfav.add_argument("asset_id")
    p_gfav_grp = p_gfav.add_mutually_exclusive_group(required=True)
    p_gfav_grp.add_argument("--on", dest="favorite", action="store_true")
    p_gfav_grp.add_argument("--off", dest="favorite", action="store_false")
    p_gdel = g_sub.add_parser("delete", help="Move a native:<file_id> Drive output to trash")
    p_gdel.add_argument("asset_id")
    p_gref = g_sub.add_parser("import-reference", help="Import a native:<file_id> Drive output as a Studio reference asset")
    p_gref.add_argument("asset_id")
    p_gbf = g_sub.add_parser("backfill", help="Backfill workflow attributions & missing covers for historical Drive PNG outputs")
    p_gbf.add_argument("--max-scan", type=int, default=300)
    p_gbf.add_argument("--force-rescan", action="store_true")
    p_gbf.add_argument("--only-missing-covers", action="store_true")
    p_gbf.add_argument("--refresh", action="store_true")

    # reverse (Image Prompt Reverse)
    p_rev = sub.add_parser("reverse", help="Reverse-engineer prompts/tags from an image (HF Space WD14, LLM Vision API, Colab VLM, or mock)")
    rev_sub = p_rev.add_subparsers(dest="reverse_cmd", required=True)
    p_rcat = rev_sub.add_parser("catalog", help="List available image reverse models")
    p_rcat.add_argument("--provider", choices=["hf_space", "llm_api", "colab", "mock"], default="hf_space")
    p_rcat.add_argument("--account-id")
    p_rcat.add_argument("--account-selection-strategy", choices=["smart", "round_robin", "max_balance", "idle_first"])
    p_rrun = rev_sub.add_parser("run", help="Run an image prompt reverse job")
    p_rrun.add_argument("--file", help="Local image file path")
    p_rrun.add_argument("--asset-id", help="Existing Studio asset ID or native:<file_id>")
    p_rrun.add_argument("--url", help="Remote image URL")
    p_rrun.add_argument("--provider", choices=["hf_space", "llm_api", "colab", "mock"], default="hf_space")
    p_rrun.add_argument("--model-key", default=None, help="Reverse model key (auto: llm-api-vision for llm_api, wd14-eva02-large-v3 otherwise)")
    p_rrun.add_argument("--tag-model-key")
    p_rrun.add_argument("--output-style", default="danbooru_tags")
    p_rrun.add_argument("--target-mode", choices=["hf_space", "llm_api", "create_new", "reuse_instance"])
    p_rrun.add_argument("--instance-id")
    p_rrun.add_argument("--gpu")
    p_rrun.add_argument("--account-id")
    p_rrun.add_argument("--account-selection-strategy", choices=["smart", "round_robin", "max_balance", "idle_first"])
    p_rrun.add_argument("--llm-provider-id", help="Optional LLM vision provider ID (for provider=llm_api)")
    p_rrun.add_argument("--llm-preset-id", help="Optional LLM reverse preset ID (for provider=llm_api)")
    p_rrun.add_argument("--lifecycle", choices=["save", "smart", "retain"], default="smart")
    p_rrun.add_argument("--workflow-id", help=argparse.SUPPRESS)
    p_rrun.add_argument("--extra-instruction", default="")
    p_rrun.add_argument("--wait", action="store_true")
    p_rrun.add_argument("--timeout", "--wait-seconds", dest="timeout", type=float, default=300.0)
    p_rrun.add_argument("--full", action="store_true", help="Return full raw job payload")

    # instances
    p_i = sub.add_parser("instances", aliases=["instance"], help="Inspect or stop GPU instances")
    i_sub = p_i.add_subparsers(dest="instances_cmd", required=True)
    p_il = i_sub.add_parser("list", help="List active GPU instances (pass --all for deleted history)")
    p_il.add_argument("--all", dest="include_all", action="store_true", help="Include deleted historical instances")
    p_il.add_argument("--limit", type=int, default=None, help="Page size limit")
    p_il.add_argument("--offset", type=int, default=0, help="Pagination offset (default: 0)")
    p_is = i_sub.add_parser("stop", help="Stop an instance")
    p_is.add_argument("instance_id")
    p_is.add_argument("--idempotency-key", default=None, help="Optional fixed Idempotency-Key for safe stop retries")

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
                "create": _cmd_create,
                "accounts": _cmd_accounts,
                "account": _cmd_accounts,
                "jobs": _cmd_jobs,
                "job": _cmd_jobs,
                "gallery": _cmd_gallery,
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
    except BrokenPipeError:
        _silence_broken_pipe()
        return 0
    except StudioClientError as exc:
        try:
            _emit({"ok": False, **exc.to_dict()}, compact=args.compact, json_out=json_out)
        except BrokenPipeError:
            _silence_broken_pipe()
            return 0
        return 1
    except Exception as exc:
        try:
            _emit({"ok": False, "error": str(exc), "code": "CLI_ERROR"}, compact=args.compact, json_out=json_out)
        except BrokenPipeError:
            _silence_broken_pipe()
            return 0
        return 1
    finally:
        _QUIET_PROGRESS = prev_quiet


if __name__ == "__main__":
    raise SystemExit(main())
