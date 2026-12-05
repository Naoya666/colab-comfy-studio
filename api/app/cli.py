"""Agent-friendly CLI (`ccs` / `studio-cli`) for Colab GPU Studio.

Outputs structured JSON to stdout and lightweight progress messages to stderr so
Coding Agents (T3 Code, Codex CLI, AGY CLI) and humans can drive model onboarding,
Native ComfyUI, Native/Creation SillyTavern APIs, and image generation without SSH.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from .agent_client import (
    StudioClient,
    StudioClientError,
    load_json_file,
    parse_workflow_ref,
    substitute_st_placeholders,
)

CONFIG_PATH = Path.home() / ".config" / "colab-comfy-studio" / "cli.json"
_STEM_CLEAN_RE = re.compile(r"[^a-z0-9]+")


def _stderr(msg: str) -> None:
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


def _emit(data: Any, *, compact: bool = False) -> None:
    if compact:
        print(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    else:
        print(json.dumps(data, ensure_ascii=False, indent=2))


def _read_config() -> dict[str, Any]:
    if not CONFIG_PATH.is_file():
        return {}
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _write_config(data: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(CONFIG_PATH, 0o600)
    except OSError:
        pass


def _resolve_connection(args: argparse.Namespace) -> tuple[str, str]:
    cfg = _read_config()
    base_url = (
        getattr(args, "base_url", None)
        or os.getenv("STUDIO_BASE_URL")
        or cfg.get("base_url")
        or "http://127.0.0.1:8788"
    )
    token = (
        getattr(args, "token", None)
        or os.getenv("STUDIO_API_TOKEN")
        or cfg.get("token")
        or ""
    )
    return str(base_url).rstrip("/"), str(token).strip()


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
    if not gpu:
        return None
    norm = gpu.strip().upper()
    if norm in {"CPU", "NONE"}:
        return {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}
    if norm in {"T4_HIGHMEM", "T4-HIGHMEM", "T4 HIGHMEM"}:
        return {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_HIGHMEM"}
    return {"variant": "VARIANT_GPU", "accelerator": norm, "shape": "SHAPE_STANDARD"}


def _fuzzy_stem(name: str) -> list[str]:
    stem = Path(name).stem.lower()
    tokens = [t for t in _STEM_CLEAN_RE.split(stem) if len(t) >= 2 and t not in {"fp8", "fp16", "bf16", "safetensors", "ckpt", "pt", "gguf", "comfy", "v1", "v2"}]
    return tokens


def _find_near_duplicates(dep: dict[str, Any], library_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ref = str(dep.get("reference") or "")
    ref_tokens = set(_fuzzy_stem(ref))
    if not ref_tokens:
        return []
    dep_type = dep.get("model_type")
    matches: list[tuple[float, dict[str, Any]]] = []
    for item in library_items:
        if item.get("state") != "ready":
            continue
        if dep_type and item.get("model_type") and item.get("model_type") != dep_type:
            continue
        cand_tokens = set(_fuzzy_stem(str(item.get("filename") or "")))
        if not cand_tokens:
            continue
        overlap = ref_tokens & cand_tokens
        if not overlap:
            continue
        score = len(overlap) / max(len(ref_tokens), len(cand_tokens))
        if score >= 0.45 or len(overlap) >= 2:
            matches.append(
                (
                    score,
                    {
                        "id": item.get("id"),
                        "filename": item.get("filename"),
                        "model_type": item.get("model_type"),
                        "size": item.get("size"),
                        "similarity": round(score, 2),
                    },
                )
            )
    matches.sort(key=lambda pair: pair[0], reverse=True)
    return [entry for _, entry in matches[:5]]


def _resolve_workflow_row(client: StudioClient, ident: str, version: str | None = None) -> dict[str, Any]:
    rows = client.list_workflows()
    exact_id = next((r for r in rows if r.get("id") == ident), None)
    if exact_id:
        return exact_id
    by_key = [r for r in rows if r.get("workflow_key") == ident]
    if version is not None:
        by_ver = [r for r in by_key if str(r.get("workflow_version")) == str(version)]
        if by_ver:
            return by_ver[0]
    published_active = [r for r in by_key if r.get("state") == "published" and r.get("active")]
    if published_active:
        return published_active[0]
    published = [r for r in by_key if r.get("state") == "published"]
    if published:
        return published[0]
    if by_key:
        return by_key[0]
    raise StudioClientError(f"找不到工作流：{ident}", code="WORKFLOW_NOT_FOUND")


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
    health = client.health()
    settings_data = client.settings()
    usage_data = client.usage()
    instances = client.list_instances()
    active_instances = [
        {
            "id": inst.get("id"),
            "instance_pool": inst.get("instance_pool"),
            "state": inst.get("state"),
            "gpu_reported": inst.get("gpu_reported"),
            "account_alias_snapshot": inst.get("account_alias_snapshot"),
            "retention_mode": inst.get("retention_mode"),
            "current_job_id": inst.get("current_job_id"),
            "idle_deadline_at": inst.get("idle_deadline_at"),
            "hard_deadline_at": inst.get("hard_deadline_at"),
        }
        for inst in instances
        if isinstance(inst, dict) and not inst.get("runtime_deleted") and inst.get("state") != "deleted"
    ]
    native_st = client.native_status()
    usage_summary = {
        k: usage_data.get(k)
        for k in (
            "timezone",
            "local_date",
            "today_actual_cu",
            "history_actual_cu",
            "daily_cap_cu",
            "balance_floor_cu",
            "active_sessions",
            "fuse",
            "cu_guard",
        )
        if isinstance(usage_data, dict) and k in usage_data
    }
    return {
        "health": health,
        "real_enabled": settings_data.get("real_enabled"),
        "storage": settings_data.get("storage"),
        "usage": usage_summary,
        "native": {
            "active": bool(
                native_st.get("instance_id")
                or native_st.get("ready")
                or native_st.get("state") not in {None, "stopped", "deleted"}
            ),
            "state": native_st.get("state"),
            "stage": native_st.get("stage"),
            "ready": native_st.get("ready"),
            "instance_id": native_st.get("instance_id"),
            "gpu_reported": native_st.get("gpu_reported"),
        },
        "active_instances": active_instances,
        "total_instance_records": len(instances),
    }


def _cmd_models(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.models_cmd
    if sub == "list":
        return client.list_model_library(model_type=args.model_type, query=args.query)
    if sub == "inspect":
        src = args.source
        if src.startswith(("http://", "https://")):
            payload = {"url": src}
        else:
            raw = load_json_file(src)
            payload = raw if isinstance(raw, dict) else {"workflow": raw}
        result = client.inspect_workflow_models(payload)
        lib = client.list_model_library()
        lib_items = lib.get("items") or []
        by_id = {item.get("id"): item for item in lib_items if isinstance(item, dict) and item.get("id")}
        exact_ready, suspected_duplicates, missing_with_hint, missing_no_source = [], [], [], []
        for dep in result.get("dependencies") or []:
            if dep.get("status") == "matched":
                exact_ready.append({**dep, "match_kind": "identity"})
                continue
            if dep.get("status") == "needs_confirmation" and dep.get("candidates"):
                ready_cands = [
                    {
                        "id": by_id[cid].get("id"),
                        "filename": by_id[cid].get("filename"),
                        "model_type": by_id[cid].get("model_type"),
                        "size": by_id[cid].get("size"),
                    }
                    for cid in dep["candidates"]
                    if cid in by_id and by_id[cid].get("state") == "ready"
                ]
                if ready_cands:
                    exact_ready.append({**dep, "match_kind": "filename", "matched_library_models": ready_cands})
                    continue
            near = _find_near_duplicates(dep, lib_items)
            enriched = {**dep, "near_duplicates": near}
            if near:
                suspected_duplicates.append(enriched)
            if dep.get("source_hint"):
                missing_with_hint.append(enriched)
            else:
                missing_no_source.append(enriched)
        return {
            **result,
            "dedupe_report": {
                "ready_exact": exact_ready,
                "suspected_duplicates": suspected_duplicates,
                "missing_with_hint": missing_with_hint,
                "missing_no_source": missing_no_source,
            },
        }
    if sub == "search":
        return client.search_models(args.query)
    if sub == "resolve":
        return client.resolve_model_url(args.url, model_type=args.model_type)
    if sub == "tasks":
        return {"tasks": client.list_model_tasks()}
    if sub == "add":
        resolved = client.resolve_model_url(args.url, model_type=args.model_type)
        files = resolved.get("files") or []
        chosen = None
        if args.filename:
            chosen = next((f for f in files if f.get("filename") == args.filename or Path(str(f.get("filename") or "")).name == args.filename), None)
        if chosen is None and len(files) == 1:
            chosen = files[0]
        if chosen is None and files and not args.filename:
            return {
                "requires_selection": True,
                "message": "该链接包含多个文件，请使用 --filename 指定要入库的文件",
                "files": files,
            }
        payload: dict[str, Any] = {
            "model_type": args.model_type or (chosen or {}).get("model_type") or "checkpoints",
            "download_url": (chosen or {}).get("download_url") or args.url,
            "source_url": (chosen or {}).get("source_url") or args.url,
            "filename": args.filename or (chosen or {}).get("filename") or Path(args.url.split("?")[0]).name,
        }
        if chosen:
            for field in ("source", "source_identity", "expected_sha256", "expected_size", "display_name"):
                if chosen.get(field) is not None:
                    payload[field] = chosen[field]
        if args.sha256:
            payload["expected_sha256"] = args.sha256
        created = client.add_library_model(payload)
        model_id = created.get("id") or (created.get("model") or {}).get("id")
        if args.wait and model_id:
            def _log(m: dict[str, Any]) -> None:
                _stderr(f"[model {model_id[:8]}] state={m.get('state')} progress={m.get('progress')}")
            final_model = client.wait_library_model(model_id, timeout=args.timeout, on_progress=_log)
            return {"created": created, "final": final_model}
        return created
    raise StudioClientError("未知的 models 子命令")


def _build_native_prep_payload(workflow_path: str | None, ref: str | None) -> dict[str, Any]:
    if bool(workflow_path) == bool(ref):
        raise StudioClientError("请提供本地工作流文件路径，或使用 --ref comfy:<name>.json（二选一）", code="CLI_INPUT")
    if ref:
        return {"workflow_ref": parse_workflow_ref(ref)}
    raw = load_json_file(str(workflow_path))
    if (
        isinstance(raw, dict)
        and set(raw).issubset({"workflow", "workflow_ref", "dependencies"})
        and ("workflow" in raw) != ("workflow_ref" in raw)
    ):
        return raw
    return {"workflow": raw}


def _cmd_native(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.native_cmd
    if sub == "status":
        return client.native_status()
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
        started = client.native_start(payload)
        if args.wait:
            ready = client.wait_native_ready(timeout=args.timeout, on_progress=_make_native_start_logger())
            return {"started": started, "status": ready}
        return started
    if sub == "prep":
        payload = _build_native_prep_payload(args.workflow, args.ref)
        started = client.native_prep_models(payload)
        ident = started.get("id") or started.get("job_id")
        if args.wait and ident:
            final = client.wait_native_prep(
                str(ident),
                timeout=args.timeout,
                on_progress=_make_native_prep_logger(str(ident)),
            )
            return {"started": started, "final": final}
        return started
    if sub == "workflows":
        wf_sub = args.native_workflows_cmd
        if wf_sub == "list":
            return client.native_workflows_list(refresh=args.refresh)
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
            )
        raise StudioClientError("未知的 native workflows 子命令")
    if sub == "object-info":
        data = client.native_object_info(node=args.node)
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
        q = client.native_queue()
        running = q.get("queue_running") if isinstance(q, dict) and isinstance(q.get("queue_running"), list) else []
        pending = q.get("queue_pending") if isinstance(q, dict) and isinstance(q.get("queue_pending"), list) else []
        return {
            "running_count": len(running),
            "pending_count": len(pending),
            "running_prompt_ids": [item[1] for item in running if isinstance(item, list) and len(item) >= 2],
            "pending_prompt_ids": [item[1] for item in pending if isinstance(item, list) and len(item) >= 2],
            "raw": q,
        }
    if sub == "interrupt":
        return client.native_interrupt(prompt_id=args.prompt_id)
    if sub == "history":
        return client.native_history(args.prompt_id, max_items=args.max_items)
    if sub == "wait":
        return client.native_wait(
            args.prompt_id,
            out_dir=args.out,
            timeout=args.timeout,
            on_progress=_make_native_run_logger("native-wait"),
        )
    if sub == "free-memory":
        return client.native_free_memory()
    if sub == "restart":
        return client.native_restart(instance_id=args.instance_id)
    if sub == "run":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        prep_result: dict[str, Any] | None = None
        if args.prep:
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
                else:
                    raise
        run_res = client.native_run(
            graph,
            out_dir=args.out,
            timeout=args.timeout,
            on_progress=_make_native_run_logger("native-run"),
        )
        if prep_result is not None:
            return {**run_res, "prep": prep_result}
        return run_res
    raise StudioClientError("未知的 native 子命令")


def _cmd_native_api(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.native_api_cmd
    if sub == "settings":
        return client.native_api_settings()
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
        if args.out and isinstance(result.get("template"), dict):
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result["template"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            result = {**result, "saved_to": str(out_path.resolve())}
        return result
    if sub == "check":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        key_id = "__weak__" if args.weak else args.key_id
        return client.native_api_check(
            graph,
            key_id=key_id,
            check_live_nodes=not args.no_live_check,
            generate_template=False,
        )
    if sub == "test":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        return client.native_api_test(
            graph,
            prompt=args.prompt,
            negative=args.negative,
            seed=args.seed,
            width=args.width,
            height=args.height,
            out_dir=args.out,
            timeout=args.timeout,
            on_progress=_make_native_run_logger("native-api-test"),
        )
    raise StudioClientError("未知的 native-api 子命令")


def _cmd_workflow(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.workflow_cmd
    if sub == "list":
        return {"workflows": client.list_workflows(model_id=args.model_id)}
    if sub == "schema":
        row = _resolve_workflow_row(client, args.workflow)
        return client.workflow_schema(row["id"])
    if sub == "scaffold":
        raw_graph = load_json_file(args.api_graph)
        payload: dict[str, Any] = {
            "api_graph": raw_graph,
            "from_native": args.from_native,
            "version": args.version,
        }
        if args.object_info:
            payload["object_info"] = load_json_file(args.object_info)
        if args.key:
            payload["workflow_key"] = args.key
        if args.model_id:
            payload["model_id"] = args.model_id
        if args.title:
            payload["title"] = args.title
        if args.gpu:
            payload["compute_spec"] = _gpu_spec(args.gpu)
        result = client.scaffold_workflow(payload)
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(result["draft"], ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return {"saved_to": str(out_path.resolve()), "report": result["report"]}
        return result
    if sub == "upsert":
        bundle = load_json_file(args.draft)
        return client.upsert_workflow_draft(
            bundle,
            workflow_id=args.workflow_id,
            auto_validate=not args.no_validate,
        )
    if sub == "validate":
        return client.validate_workflow(args.workflow_id)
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
        return {"model_review": model_review, "workflow_review": wf_review}
    if sub == "smoke":
        wf = _resolve_workflow_row(client, args.workflow_id)
        project_id = client.ensure_project(args.project_id)
        params = _parse_kv(args.param)
        asset_ids: list[str] = []
        for param_key, file_path in _parse_refs(args.ref):
            uploaded = client.upload_asset(project_id, file_path)
            aid = uploaded["id"]
            params[param_key] = aid
            asset_ids.append(aid)
        spec = {"key": _gpu_spec(args.gpu)} if args.gpu else None
        job = client.real_smoke(
            wf["id"],
            project_id=project_id,
            params=params,
            asset_ids=asset_ids,
            spec=spec,
            account_id=args.account_id,
        )
        if not args.wait:
            return {"job": job}
        def _log(j: dict[str, Any]) -> None:
            _stderr(f"[smoke {j['id'][:8]}] state={j.get('state')} stage={j.get('stage')}")
        final_job = client.wait_job(
            job["id"],
            timeout=args.timeout,
            wait_lease_deleted=True,
            on_progress=_log,
        )
        saved = []
        if args.out and final_job.get("state") == "completed":
            saved = client.download_job_outputs(final_job["id"], args.out)
        return {"job": final_job, "outputs": saved}
    if sub == "publish":
        wf = _resolve_workflow_row(client, args.workflow_id)
        accepted = None
        if args.smoke_job:
            accepted = client.accept_smoke(wf["id"], args.smoke_job, confirmed=True)
        published = client.publish_workflow(wf["id"], confirmed=True)
        return {"accepted_smoke": accepted, "published": published}
    if sub == "delete":
        return client.delete_workflow(args.workflow_id)
    raise StudioClientError("未知的 workflow 子命令")


def _cmd_creation_api(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.creation_api_cmd
    if sub == "status":
        return client.creation_api_status()
    if sub == "export":
        wf = _resolve_workflow_row(client, args.workflow)
        tpl = client.creation_api_template(wf["id"])
        api_template = tpl["api_template"]
        saved_to = None
        if args.out:
            out_path = Path(args.out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(api_template, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            saved_to = str(out_path.resolve())
        sample_graph = substitute_st_placeholders(api_template, prompt="sample verification prompt", negative="", seed=42)
        check_res = client.creation_api_check(sample_graph, key_id=args.key_id)
        return {
            "workflow": tpl["workflow"],
            "json_params": tpl.get("json_params") or [],
            "saved_to": saved_to,
            "api_template": None if saved_to else api_template,
            "check": check_res,
        }
    if sub == "check":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        if args.substitute:
            graph = substitute_st_placeholders(graph, prompt="sample verification prompt", negative="", seed=42)
        return client.creation_api_check(graph, key_id=args.key_id)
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
            def _log(j: dict[str, Any]) -> None:
                _stderr(f"[warmup {j['id'][:8]}] state={j.get('state')} stage={j.get('stage')}")
            client.wait_job(started["id"], timeout=args.timeout, on_progress=_log)
            return client.creation_api_warmup_status(started["id"])
        return started
    if sub == "test":
        raw = load_json_file(args.workflow)
        graph = raw["prompt"] if isinstance(raw, dict) and isinstance(raw.get("prompt"), dict) else raw
        wf_id = _resolve_workflow_row(client, args.workflow_id)["id"] if args.workflow_id else None
        return client.creation_api_test(
            graph,
            prompt=args.prompt,
            negative=args.negative,
            seed=args.seed,
            workflow_id=wf_id,
            key_id=args.key_id,
            out_dir=args.out,
            timeout=args.timeout,
        )
    raise StudioClientError("未知的 creation-api 子命令")


def _cmd_gen(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.gen_cmd
    if sub == "run":
        wf = _resolve_workflow_row(client, args.workflow, version=args.version)
        project_id = client.ensure_project(args.project_id)
        params = _parse_kv(args.param)
        if args.prompt is not None:
            params["prompt"] = args.prompt
        if args.negative is not None:
            params["negative"] = args.negative
        if args.seed is not None:
            params["seed"] = args.seed
        asset_ids: list[str] = []
        for param_key, file_path in _parse_refs(args.ref):
            uploaded = client.upload_asset(project_id, file_path)
            aid = uploaded["id"]
            params[param_key] = aid
            asset_ids.append(aid)
        policy: dict[str, Any] = {"provider": args.provider}
        if args.gpu:
            policy["compute_spec"] = _gpu_spec(args.gpu)
        if args.lifecycle:
            policy["lifecycle"] = args.lifecycle
        if args.account_id:
            policy["account_id"] = args.account_id
        if args.instance_id:
            policy["instance_id"] = args.instance_id
        payload: dict[str, Any] = {
            "project_id": project_id,
            "model_id": wf["model_id"],
            "workflow_key": wf["workflow_key"],
            "workflow_version": wf["workflow_version"],
            "params": params,
            "asset_ids": asset_ids,
            "execution_policy": policy,
        }
        job = client.submit_job(payload)
        if not args.wait:
            return {"job": job}
        def _log(j: dict[str, Any]) -> None:
            _stderr(f"[gen {j['id'][:8]}] state={j.get('state')} stage={j.get('stage')}")
        final_job = client.wait_job(job["id"], timeout=args.timeout, on_progress=_log)
        saved = []
        if args.out and final_job.get("state") == "completed":
            saved = client.download_job_outputs(final_job["id"], args.out)
        return {"job": final_job, "outputs": saved}
    if sub == "job":
        if args.wait:
            job = client.wait_job(args.job_id, timeout=args.timeout)
        else:
            job = client.get_job(args.job_id)
        saved = []
        if args.out and job.get("state") == "completed":
            saved = client.download_job_outputs(job["id"], args.out)
        return {"job": job, "outputs": saved}
    if sub == "cancel":
        return client.cancel_job(args.job_id)
    if sub == "gallery":
        return {"items": client.gallery(project_id=args.project_id, query=args.query)}
    if sub == "download":
        path = client.download_asset(args.asset_id, args.out)
        return {"asset_id": args.asset_id, "saved_to": path}
    raise StudioClientError("未知的 gen 子命令")


def _cmd_instances(client: StudioClient, args: argparse.Namespace) -> Any:
    sub = args.instances_cmd
    if sub == "list":
        rows = client.list_instances()
        if not getattr(args, "include_all", False):
            rows = [r for r in rows if isinstance(r, dict) and not r.get("runtime_deleted") and r.get("state") != "deleted"]
        return {"instances": rows}
    if sub == "stop":
        return client.stop_instance(args.instance_id)
    if sub == "transfer":
        if args.preview:
            return client.transfer_instance_preview(args.instance_id, args.target)
        return client.transfer_instance(args.instance_id, {"target_pool": args.target, "confirmed": True})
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
    p_m = sub.add_parser("models", help="Model Library inspection, dedupe, search, resolve, and ingestion")
    m_sub = p_m.add_subparsers(dest="models_cmd", required=True)
    p_ml = m_sub.add_parser("list", help="List models in Studio Model Library")
    p_ml.add_argument("--type", dest="model_type")
    p_ml.add_argument("--q", dest="query")
    p_mi = m_sub.add_parser("inspect", help="Inspect workflow JSON/URL models & near-duplicates in library")
    p_mi.add_argument("source", help="Path to workflow JSON or remote URL")
    p_ms = m_sub.add_parser("search", help="Search Hugging Face / Civitai for candidate models")
    p_ms.add_argument("query")
    p_mr = m_sub.add_parser("resolve", help="Resolve a model URL into downloadable files")
    p_mr.add_argument("url")
    p_mr.add_argument("--type", dest="model_type")
    p_ma = m_sub.add_parser("add", help="Download and ingest a model into Model Library")
    p_ma.add_argument("--url", required=True)
    p_ma.add_argument("--type", dest="model_type", required=True)
    p_ma.add_argument("--filename")
    p_ma.add_argument("--sha256")
    p_ma.add_argument("--wait", action="store_true")
    p_ma.add_argument("--timeout", type=float, default=1800.0)
    m_sub.add_parser("tasks", help="List model download/upload tasks")

    # native
    p_n = sub.add_parser("native", help="Native ComfyUI lifecycle, model prep, and direct execution")
    n_sub = p_n.add_subparsers(dest="native_cmd", required=True)
    n_sub.add_parser("status", help="Get native ComfyUI session status")
    p_nt = n_sub.add_parser("telemetry", help="Get native ComfyUI VRAM/RAM/queue telemetry")
    p_nt.add_argument("--refresh", action="store_true")
    p_ns = n_sub.add_parser("start", help="Start native ComfyUI session")
    p_ns.add_argument("--gpu")
    p_ns.add_argument("--account-id")
    p_ns.add_argument("--storage", choices=["local", "drive_mount"])
    p_ns.add_argument("--idle-minutes", type=int)
    p_ns.add_argument("--max-minutes", type=int)
    p_ns.add_argument("--wait", action="store_true")
    p_ns.add_argument("--timeout", type=float, default=600.0)
    p_np = n_sub.add_parser("prep", help="Prepare workflow models onto native local SSD")
    p_np.add_argument("workflow", nargs="?", help="Path to local workflow JSON (canvas or API)")
    p_np.add_argument("--ref", help="Drive workflow reference (e.g. comfy:demo.json or warmup:demo.json)")
    p_np.add_argument("--wait", action="store_true")
    p_np.add_argument("--timeout", type=float, default=900.0)

    p_nw = n_sub.add_parser("workflows", help="List, pull, and push ComfyUI userdata/Drive workflows")
    nw_sub = p_nw.add_subparsers(dest="native_workflows_cmd", required=True)
    p_nwl = nw_sub.add_parser("list", help="List saved native ComfyUI workflows")
    p_nwl.add_argument("--refresh", action="store_true", help="Refresh rclone VFS cache before listing")
    p_nwpull = nw_sub.add_parser("pull", help="Pull a workflow JSON from ComfyUI userdata/workflows")
    p_nwpull.add_argument("name", help="Workflow relative path (e.g. demo.json or folder/demo.json)")
    p_nwpull.add_argument("-o", "--out", help="Write raw workflow bytes to local file")
    p_nwpush = nw_sub.add_parser("push", help="Push a local workflow JSON to ComfyUI workflows and verify SHA-256")
    p_nwpush.add_argument("file", help="Path to local workflow JSON file")
    p_nwpush.add_argument("--name", help="Remote workflow name/path (default: local filename)")
    p_nwpush.add_argument("--overwrite", action="store_true", help="Overwrite if target workflow already exists")
    p_nwpush.add_argument("--no-refresh", action="store_true", help="Skip post-push workflow list refresh")
    p_nwpush.add_argument("--userdata", action="store_true", help="Write directly to /comfy/native/userdata")

    p_noi = n_sub.add_parser("object-info", help="Fetch live /object_info from native ComfyUI")
    p_noi.add_argument("--node")
    p_noi.add_argument("-o", "--out")
    p_npl = n_sub.add_parser("plugins", help="List persisted Studio plugins and live ComfyUI-Manager extensions")
    p_npl.add_argument("--no-live", action="store_true", help="Skip live /v2/customnode/installed query")
    p_nlog = n_sub.add_parser("logs", help="Tail recent ComfyUI runtime logs via /internal/logs/raw")
    p_nlog.add_argument("--tail", type=int, default=200, help="Number of trailing lines to return (default: 200)")
    p_nlog.add_argument("--raw", action="store_true", help="Include raw structured log entries")
    p_nq = n_sub.add_parser("queue", help="Inspect, delete items from, or clear the native ComfyUI queue")
    p_nq.add_argument("--clear", action="store_true", help="Clear pending queue items")
    p_nq.add_argument("--delete", nargs="+", help="Delete specific prompt IDs from pending queue")
    p_nint = n_sub.add_parser("interrupt", help="Interrupt the currently executing native ComfyUI prompt")
    p_nint.add_argument("--prompt-id", help="Optional specific prompt_id to interrupt")
    p_nhist = n_sub.add_parser("history", help="Inspect native ComfyUI execution history")
    p_nhist.add_argument("prompt_id", nargs="?", help="Optional specific prompt_id")
    p_nhist.add_argument("--max-items", type=int, help="Max history items when listing all")
    p_nwait = n_sub.add_parser("wait", help="Resume waiting on an existing prompt_id and download outputs")
    p_nwait.add_argument("prompt_id")
    p_nwait.add_argument("--out")
    p_nwait.add_argument("--timeout", type=float, default=600.0)
    n_sub.add_parser("free-memory", help="Free VRAM and node cache on native ComfyUI")
    p_nres = n_sub.add_parser("restart", help="Restart ComfyUI process on active native instance")
    p_nres.add_argument("--instance-id", help="Optional instance ID (auto-detected from native status if omitted)")
    p_nr = n_sub.add_parser("run", help="Run an API graph on native ComfyUI and download outputs")
    p_nr.add_argument("workflow")
    p_nr.add_argument("--prep", action="store_true", help="Prepare models on local SSD before submitting prompt")
    p_nr.add_argument("--prep-timeout", type=float, default=900.0, help="Timeout for --prep stage (default: 900s)")
    p_nr.add_argument("--out")
    p_nr.add_argument("--timeout", type=float, default=600.0)

    # native-api (SillyTavern Native Relay)
    p_na = sub.add_parser("native-api", help="SillyTavern Native Relay API template, validation, and testing")
    na_sub = p_na.add_subparsers(dest="native_api_cmd", required=True)
    na_sub.add_parser("settings", help="Inspect native API access URLs, keys, and settings")
    p_nat = na_sub.add_parser("template", help="Generate SillyTavern placeholder JSON from a native API graph")
    p_nat.add_argument("workflow")
    p_nat.add_argument("-o", "--out")
    p_nat.add_argument("--no-prompt", action="store_true")
    p_nat.add_argument("--no-negative", action="store_true")
    p_nat.add_argument("--no-seed", action="store_true")
    p_nat.add_argument("--no-width", action="store_true")
    p_nat.add_argument("--no-height", action="store_true")
    p_nat.add_argument("--no-live-check", action="store_true")
    p_nac = na_sub.add_parser("check", help="Validate a SillyTavern native template against placeholders & live nodes")
    p_nac.add_argument("workflow")
    p_nac.add_argument("--key-id")
    p_nac.add_argument("--weak", action="store_true", help="Check against weak_workflow approved template")
    p_nac.add_argument("--no-live-check", action="store_true")
    p_natest = na_sub.add_parser("test", help="Substitute placeholders and run end-to-end on /comfy/native")
    p_natest.add_argument("workflow")
    p_natest.add_argument("--prompt", default="a quiet studio test scene")
    p_natest.add_argument("--negative", default="")
    p_natest.add_argument("--seed", type=int, default=42)
    p_natest.add_argument("--width", type=int, default=1024)
    p_natest.add_argument("--height", type=int, default=1024)
    p_natest.add_argument("--out")
    p_natest.add_argument("--timeout", type=float, default=600.0)

    # workflow (Creation Mode)
    p_w = sub.add_parser("workflow", help="Creation-mode workflow scaffold, upsert, review, smoke, and publish")
    w_sub = p_w.add_subparsers(dest="workflow_cmd", required=True)
    p_wl = w_sub.add_parser("list", help="List workflows")
    p_wl.add_argument("--model-id")
    p_wsc = w_sub.add_parser("schema", help="Get parameter schema for a workflow")
    p_wsc.add_argument("workflow")
    p_ws = w_sub.add_parser("scaffold", help="Generate creation-mode draft + compliance report from API graph")
    p_ws.add_argument("api_graph")
    p_ws.add_argument("--from-native", action="store_true", help="Require live native /object_info fetch")
    p_ws.add_argument("--object-info", help="Local object_info JSON file")
    p_ws.add_argument("--key", help="workflow_key override")
    p_ws.add_argument("--model-id", help="model_id override")
    p_ws.add_argument("--version", default="1.0.0")
    p_ws.add_argument("--title")
    p_ws.add_argument("--gpu", default="L4")
    p_ws.add_argument("-o", "--out", help="Write generated draft JSON to file")
    p_wu = w_sub.add_parser("upsert", help="Import new draft or update existing unpublished draft + validate")
    p_wu.add_argument("draft")
    p_wu.add_argument("--workflow-id")
    p_wu.add_argument("--no-validate", action="store_true")
    p_wv = w_sub.add_parser("validate", help="Validate workflow draft")
    p_wv.add_argument("workflow_id")
    p_wd = w_sub.add_parser("deps", help="Inspect workflow model dependencies")
    p_wd.add_argument("workflow_id")
    p_wr = w_sub.add_parser("review", help="Review model (if needed) and workflow")
    p_wr.add_argument("workflow_id")
    p_wr.add_argument("--skip-model", action="store_true")
    p_wsm = w_sub.add_parser("smoke", help="Run real GPU smoke test and wait for completion + lease release")
    p_wsm.add_argument("workflow_id")
    p_wsm.add_argument("--project-id")
    p_wsm.add_argument("--gpu")
    p_wsm.add_argument("--account-id")
    p_wsm.add_argument("--param", action="append", help="key=value parameter override")
    p_wsm.add_argument("--ref", action="append", help="param_key=./local_image.png")
    p_wsm.add_argument("--wait", action="store_true")
    p_wsm.add_argument("--out")
    p_wsm.add_argument("--timeout", type=float, default=900.0)
    p_wp = w_sub.add_parser("publish", help="Accept smoke (optional) and publish workflow")
    p_wp.add_argument("workflow_id")
    p_wp.add_argument("--smoke-job")
    p_wdel = w_sub.add_parser("delete", help="Delete a workflow draft")
    p_wdel.add_argument("workflow_id")

    # creation-api (SillyTavern Creation Relay)
    p_ca = sub.add_parser("creation-api", help="SillyTavern Creation Relay API export, check, authorize, and test")
    ca_sub = p_ca.add_subparsers(dest="creation_api_cmd", required=True)
    ca_sub.add_parser("status", help="Inspect creation API status, keys, and URLs")
    p_cae = ca_sub.add_parser("export", help="Export SillyTavern template from a published workflow and check match")
    p_cae.add_argument("workflow")
    p_cae.add_argument("-o", "--out")
    p_cae.add_argument("--key-id")
    p_cac = ca_sub.add_parser("check", help="Check SillyTavern JSON matching against published creation workflows")
    p_cac.add_argument("workflow")
    p_cac.add_argument("--key-id")
    p_cac.add_argument("--substitute", action="store_true", help="Substitute %prompt%/%negative_prompt%/%seed% before checking")
    p_caa = ca_sub.add_parser("authorize", help="Add/remove authorized workflow IDs on a creation API key")
    p_caa.add_argument("--key-id", required=True)
    p_caa.add_argument("--add", action="append")
    p_caa.add_argument("--remove", action="append")
    p_caw = ca_sub.add_parser("warmup", help="Warm up a published workflow on creation pool")
    p_caw.add_argument("workflow")
    p_caw.add_argument("--wait", action="store_true")
    p_caw.add_argument("--timeout", type=float, default=600.0)
    p_cat = ca_sub.add_parser("test", help="Run end-to-end test through /comfy/creation")
    p_cat.add_argument("workflow")
    p_cat.add_argument("--workflow-id")
    p_cat.add_argument("--key-id")
    p_cat.add_argument("--prompt", default="a quiet studio test scene")
    p_cat.add_argument("--negative", default="")
    p_cat.add_argument("--seed", type=int, default=42)
    p_cat.add_argument("--out")
    p_cat.add_argument("--timeout", type=float, default=600.0)

    # gen (Daily generation)
    p_g = sub.add_parser("gen", help="Creation-mode image/video generation and gallery management")
    g_sub = p_g.add_subparsers(dest="gen_cmd", required=True)
    p_gr = g_sub.add_parser("run", help="Submit a creation-mode generation job")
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
    p_gr.add_argument("--out")
    p_gr.add_argument("--timeout", type=float, default=900.0)
    p_gj = g_sub.add_parser("job", help="Inspect or wait on an existing job")
    p_gj.add_argument("job_id")
    p_gj.add_argument("--wait", action="store_true")
    p_gj.add_argument("--out")
    p_gj.add_argument("--timeout", type=float, default=900.0)
    p_gc = g_sub.add_parser("cancel", help="Cancel a job")
    p_gc.add_argument("job_id")
    p_gg = g_sub.add_parser("gallery", help="List/search generated gallery works")
    p_gg.add_argument("--project-id")
    p_gg.add_argument("--q", dest="query")
    p_gd = g_sub.add_parser("download", help="Download a Studio asset by ID")
    p_gd.add_argument("asset_id")
    p_gd.add_argument("-o", "--out", required=True)

    # instances
    p_i = sub.add_parser("instances", help="Inspect, stop, or domain-transfer GPU instances")
    i_sub = p_i.add_subparsers(dest="instances_cmd", required=True)
    p_il = i_sub.add_parser("list", help="List active GPU instances (pass --all for deleted history)")
    p_il.add_argument("--all", dest="include_all", action="store_true", help="Include deleted historical instances")
    p_is = i_sub.add_parser("stop", help="Stop an instance")
    p_is.add_argument("instance_id")
    p_it = i_sub.add_parser("transfer", help="Domain-transfer an instance between native and creation")
    p_it.add_argument("instance_id")
    p_it.add_argument("--target", choices=["creation", "native"], required=True)
    p_it.add_argument("--preview", action="store_true")

    return parser


def main(argv: list[str] | None = None, *, client: StudioClient | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "config":
            _emit(_cmd_config(args), compact=args.compact)
            return 0
        owns_client = client is None
        if owns_client:
            base_url, token = _resolve_connection(args)
            client = StudioClient(base_url, token)
        try:
            dispatch = {
                "status": _cmd_status,
                "models": _cmd_models,
                "native": _cmd_native,
                "native-api": _cmd_native_api,
                "workflow": _cmd_workflow,
                "creation-api": _cmd_creation_api,
                "gen": _cmd_gen,
                "instances": _cmd_instances,
            }
            result = dispatch[args.command](client, args)
            _emit(result, compact=args.compact)
            return 0
        finally:
            if owns_client and client is not None:
                client.close()
    except StudioClientError as exc:
        _emit({"ok": False, **exc.to_dict()}, compact=args.compact)
        return 1
    except Exception as exc:
        _emit({"ok": False, "error": str(exc), "code": "CLI_ERROR"}, compact=args.compact)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
