"""Universal response-size budget guardrail and automatic spill-to-file for MCP tools.

Prevents MCP hosts from blindly byte-truncating large JSON payloads (which breaks JSON
syntax and chops off critical tail keys like `outputs`, `timed_out`, or `resume_hint`).

When a tool response exceeds the configured byte budget:
1. Writes the complete, untruncated JSON to a private local spill file (`0o600`) with
   automatic LRU pruning (keeps the newest N files).
2. Structurally trims list containers / verbose fields so the returned payload stays
   strictly within budget while remaining 100% valid JSON and preserving priority keys.
3. Prepends a `_payload_guard` header with `original_bytes`, `returned_bytes`,
   `budget_bytes`, `full_output_path`, and an actionable pagination/filter hint.
"""

from __future__ import annotations

import copy
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

DEFAULT_MAX_RESPONSE_BYTES = 12_000
MIN_RESPONSE_BYTES = 2_048
MAX_SPILL_FILES = 50

# High-signal keys preserved at the very top of guarded payloads so they are never lost.
_PRIORITY_KEYS: tuple[str, ...] = (
    "_payload_guard",
    "ok",
    "error",
    "code",
    "status",
    "state",
    "stage",
    "id",
    "job_id",
    "prompt_id",
    "prep_id",
    "timed_out",
    "still_running",
    "effective_wait_seconds",
    "resume_hint",
    "models_ready",
    "models_ready_strict",
    "models_ready_by_filename",
    "readiness_note",
    "all_ready",
    "ready",
    "ready_for_review",
    "saved_to",
    "total",
    "matched_count",
    "count",
    "returned",
    "offset",
    "limit",
    "has_more",
    "next_offset",
    "summary",
    "statistics",
    "outputs",
    "blockers",
    "warnings",
    "compatibility_warnings",
)

# Primary paginated collection keys (at most one per payload updates top-level total/returned/has_more/next_offset).
_PRIMARY_PAGINATED_LIST_KEYS: tuple[str, ...] = (
    "workflows",
    "items",
    "models",
    "jobs",
    "instances",
    "candidates",
    "results",
    "matches",
    "files",
    "accounts",
)

# List fields ordered from most common collection payload to nested/secondary lists.
_TRIMMABLE_LIST_KEYS: tuple[str, ...] = (
    *_PRIMARY_PAGINATED_LIST_KEYS,
    "dependencies",
    "missing_no_source",
    "suspected_duplicates",
    "missing_with_hint",
    "ready_exact",
    "events",
    "logs",
    "nodes",
    "tasks",
    "differences",
    "active",
    "studio_db",
    "warmup",
    "archived",
)


def default_spill_dir() -> Path:
    env_dir = os.getenv("STUDIO_MCP_SPILL_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    xdg_cache = os.getenv("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache) if xdg_cache else (Path.home() / ".cache")
    return base / "colab-comfy-studio" / "mcp-outputs"


def resolve_max_response_bytes(max_response_bytes: int | None = None) -> int:
    """Resolve effective MCP response byte budget (0 disables guarding)."""
    raw = max_response_bytes
    if raw is None:
        env_raw = os.getenv("STUDIO_MCP_MAX_RESPONSE_BYTES", "").strip()
        if env_raw:
            try:
                raw = int(env_raw)
            except ValueError:
                raw = DEFAULT_MAX_RESPONSE_BYTES
        else:
            raw = DEFAULT_MAX_RESPONSE_BYTES
    val = int(raw)
    if val <= 0:
        return 0
    return max(MIN_RESPONSE_BYTES, val)


def dumps_compact(data: Any, *, pretty: bool = False) -> str:
    if pretty:
        return json.dumps(data, ensure_ascii=False, indent=2)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def serialized_size_bytes(data: Any, *, pretty: bool = False) -> int:
    return len(dumps_compact(data, pretty=pretty).encode("utf-8"))


def _safe_tool_slug(tool_name: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in (tool_name or "tool"))
    return cleaned.strip("_")[:48] or "tool"


def _write_spill_file(data: Any, *, tool_name: str, spill_dir: Path | None = None) -> str | None:
    target_dir = spill_dir or default_spill_dir()
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(target_dir, 0o700)
        except OSError:
            pass
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        slug = _safe_tool_slug(tool_name)
        filename = f"{slug}-{stamp}-{secrets.token_hex(3)}.json"
        dest = target_dir / filename
        rendered = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
        dest.write_text(rendered, encoding="utf-8")
        try:
            os.chmod(dest, 0o600)
        except OSError:
            pass
        _prune_spill_dir(target_dir, keep=MAX_SPILL_FILES)
        return str(dest.resolve())
    except OSError:
        return None


def _prune_spill_dir(target_dir: Path, *, keep: int = MAX_SPILL_FILES) -> None:
    try:
        files = sorted(
            (p for p in target_dir.glob("*.json") if p.is_file()),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for stale in files[keep:]:
            try:
                stale.unlink(missing_ok=True)
            except OSError:
                pass
    except OSError:
        pass


def _truncate_str(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    extra = len(value) - limit
    head = max(32, limit - 24)
    return f"{value[:head]}... (+{extra} chars)"


def _shrink_value(obj: Any, *, max_str: int, max_list: int, max_dict_keys: int, depth: int = 0) -> Any:
    if isinstance(obj, str):
        return _truncate_str(obj, max_str)
    if isinstance(obj, list):
        if depth >= 4 and len(obj) > max_list:
            return [_shrink_value(x, max_str=max_str, max_list=max_list, max_dict_keys=max_dict_keys, depth=depth + 1) for x in obj[:max_list]] + [
                f"... (+{len(obj) - max_list} more items)"
            ]
        if len(obj) > max_list:
            trimmed = [
                _shrink_value(x, max_str=max_str, max_list=max_list, max_dict_keys=max_dict_keys, depth=depth + 1)
                for x in obj[:max_list]
            ]
            trimmed.append({"_truncated_items": len(obj) - max_list})
            return trimmed
        return [_shrink_value(x, max_str=max_str, max_list=max_list, max_dict_keys=max_dict_keys, depth=depth + 1) for x in obj]
    if isinstance(obj, dict):
        items = list(obj.items())
        if len(items) > max_dict_keys:
            kept: dict[str, Any] = {}
            for k, v in items[:max_dict_keys]:
                kept[k] = _shrink_value(v, max_str=max_str, max_list=max_list, max_dict_keys=max_dict_keys, depth=depth + 1)
            kept["_truncated_keys"] = len(items) - max_dict_keys
            return kept
        return {
            k: _shrink_value(v, max_str=max_str, max_list=max_list, max_dict_keys=max_dict_keys, depth=depth + 1)
            for k, v in items
        }
    return obj


def _reorder_priority_first(payload: dict[str, Any]) -> dict[str, Any]:
    ordered: dict[str, Any] = {}
    for k in _PRIORITY_KEYS:
        if k in payload:
            ordered[k] = payload[k]
    for k, v in payload.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


def _trim_primary_list_to_fit(
    candidate: dict[str, Any],
    *,
    list_key: str,
    budget: int,
    pretty: bool,
) -> bool:
    """Binary-search largest prefix of candidate[list_key] that fits within budget."""
    raw_list = candidate.get(list_key)
    if not isinstance(raw_list, list) or not raw_list:
        return False
    orig_len = len(raw_list)
    existing_total = candidate.get("total")
    base_offset = candidate.get("offset") if isinstance(candidate.get("offset"), int) and candidate.get("offset") >= 0 else 0
    total_count = existing_total if isinstance(existing_total, int) and existing_total >= orig_len else orig_len

    def _with_count(n: int) -> dict[str, Any]:
        trial = dict(candidate)
        trial[list_key] = raw_list[:n]
        trial["total"] = total_count
        trial["returned"] = n
        if n < orig_len or (base_offset + n) < total_count:
            trial["has_more"] = True
            trial["next_offset"] = base_offset + n
        return trial

    # Quick check: even 0 items must fit to succeed via this list alone.
    if serialized_size_bytes(_with_count(0), pretty=pretty) > budget:
        candidate[list_key] = []
        candidate["total"] = total_count
        candidate["returned"] = 0
        candidate["has_more"] = True
        candidate["next_offset"] = base_offset
        return False

    lo, hi = 0, orig_len
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if serialized_size_bytes(_with_count(mid), pretty=pretty) <= budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    updated = _with_count(best)
    candidate.clear()
    candidate.update(updated)
    return True


def _trim_secondary_list_to_fit(
    candidate: dict[str, Any],
    *,
    list_key: str,
    budget: int,
    pretty: bool,
) -> bool:
    """Binary-search largest prefix of a secondary list without corrupting top-level pagination."""
    raw_list = candidate.get(list_key)
    if not isinstance(raw_list, list) or not raw_list:
        return False
    orig_len = len(raw_list)
    trunc_key = f"_{list_key}_truncated"

    def _with_count(n: int) -> dict[str, Any]:
        trial = dict(candidate)
        trial[list_key] = raw_list[:n]
        if n < orig_len:
            trial[trunc_key] = {"total": orig_len, "returned": n}
        else:
            trial.pop(trunc_key, None)
        return trial

    if serialized_size_bytes(_with_count(0), pretty=pretty) > budget:
        candidate[list_key] = []
        candidate[trunc_key] = {"total": orig_len, "returned": 0}
        return False

    lo, hi = 0, orig_len
    best = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        if serialized_size_bytes(_with_count(mid), pretty=pretty) <= budget:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1

    updated = _with_count(best)
    candidate.clear()
    candidate.update(updated)
    return True


def _build_hint(tool_name: str, trimmed_lists: list[str], spill_path: str | None) -> str:
    parts: list[str] = []
    if trimmed_lists:
        parts.append("Narrow results with query/filters or paginate with limit & offset (see next_offset).")
    elif tool_name == "native_diagnose":
        parts.append("Pass nodes=[...] or keys_only=True (for object_info) or smaller tail (for logs).")
    else:
        parts.append("Pass out_path to save large payloads directly to disk, or narrow the request.")
    if spill_path:
        parts.append(f"Full untruncated JSON saved to: {spill_path}")
    return " ".join(parts)


def enforce_response_budget(
    data: dict[str, Any],
    *,
    max_bytes: int | None = None,
    tool_name: str = "tool",
    pretty: bool = False,
    spill_dir: Path | None = None,
) -> dict[str, Any]:
    """Ensure an MCP tool result dict stays under `max_bytes` while remaining valid JSON.

    Returns `data` unmodified when already within budget (or when `max_bytes <= 0`).
    """
    budget = resolve_max_response_bytes(max_bytes)
    if budget <= 0 or not isinstance(data, dict):
        return data

    original_bytes = serialized_size_bytes(data, pretty=pretty)
    if original_bytes <= budget:
        return data

    spill_path = _write_spill_file(data, tool_name=tool_name, spill_dir=spill_dir)
    # Reserve space for the _payload_guard header we'll prepend at the end, including
    # worst-case hint / trimmed_fields overhead (especially when pretty=True).
    worst_hint = max(
        (_build_hint(tool_name, [], spill_path), _build_hint(tool_name, ["items"], spill_path)),
        key=len,
    )
    header_stub: dict[str, Any] = {
        "truncated": True,
        "original_bytes": original_bytes,
        "returned_bytes": budget,
        "budget_bytes": budget,
        "trimmed_fields": ["workflows", "tasks"],
        **({"full_output_path": spill_path} if spill_path else {}),
        "hint": worst_hint,
    }
    header_reserve = serialized_size_bytes({"_payload_guard": header_stub}, pretty=pretty) + (160 if pretty else 96)
    inner_budget = max(64, budget - header_reserve)

    work = copy.deepcopy(data)
    work.pop("_payload_guard", None)
    trimmed_lists: list[str] = []

    # Step 1: Trim secondary lists BEFORE the single primary paginated list so secondary arrays
    # (e.g. `tasks` alongside `items`) never zero out the primary list or corrupt top-level pagination.
    primary_list_key = next(
        (k for k in _PRIMARY_PAGINATED_LIST_KEYS if isinstance(work.get(k), list) and work[k]),
        None,
    )
    secondary_candidates = [
        (serialized_size_bytes(work[k], pretty=pretty), k)
        for k in _TRIMMABLE_LIST_KEYS
        if k != primary_list_key and isinstance(work.get(k), list) and work[k]
    ]
    secondary_candidates.sort(reverse=True)
    for _, list_key in secondary_candidates:
        if serialized_size_bytes(work, pretty=pretty) <= inner_budget:
            break
        before_len = len(work[list_key])
        _trim_secondary_list_to_fit(work, list_key=list_key, budget=inner_budget, pretty=pretty)
        if len(work.get(list_key) or []) < before_len:
            trimmed_lists.append(list_key)

    if primary_list_key is not None and serialized_size_bytes(work, pretty=pretty) > inner_budget:
        before_len = len(work[primary_list_key])
        _trim_primary_list_to_fit(work, list_key=primary_list_key, budget=inner_budget, pretty=pretty)
        if len(work.get(primary_list_key) or []) < before_len:
            trimmed_lists.append(primary_list_key)

    # Step 2: Progressive recursive shrinking of bulky strings, lists, and huge nested dicts.
    # Track incremental byte deltas to avoid O(N^2) full-dict json.dumps on every key.
    shrink_passes = (
        (400, 12, 40),
        (200, 6, 20),
        (100, 3, 10),
    )
    current_size = serialized_size_bytes(work, pretty=pretty)
    for max_str, max_list, max_dict_keys in shrink_passes:
        if current_size <= inner_budget:
            break
        # Preserve priority scalar fields intact while shrinking heavy non-priority fields first.
        heavy_keys = sorted(
            (
                (serialized_size_bytes(v, pretty=pretty), k)
                for k, v in work.items()
                if k not in {"total", "returned", "offset", "limit", "has_more", "next_offset", "timed_out", "still_running", "resume_hint", "saved_to"}
                and not (k.startswith("_") and k.endswith("_truncated"))
            ),
            reverse=True,
        )
        est_size = current_size
        for old_val_size, k in heavy_keys:
            if est_size <= inner_budget:
                current_size = serialized_size_bytes(work, pretty=pretty)
                est_size = current_size
                if current_size <= inner_budget:
                    break
            shrunk = _shrink_value(
                work[k],
                max_str=max_str,
                max_list=max_list,
                max_dict_keys=max_dict_keys,
            )
            if shrunk != work[k]:
                new_val_size = serialized_size_bytes(shrunk, pretty=pretty)
                work[k] = shrunk
                est_size -= max(0, old_val_size - new_val_size)
        current_size = serialized_size_bytes(work, pretty=pretty)

    # Step 3: Ultimate hard-cap fallback (e.g. raw 500-key object_info) — preserve priority keys + overview.
    if current_size > inner_budget:
        compact_overview: dict[str, Any] = {}
        priority_cap = max(64, inner_budget - 192)
        for k in _PRIORITY_KEYS:
            if k in data and k != "_payload_guard":
                val = _shrink_value(data[k], max_str=160, max_list=4, max_dict_keys=12)
                trial = {**compact_overview, k: val}
                if serialized_size_bytes(trial, pretty=pretty) <= priority_cap:
                    compact_overview[k] = val
        omitted_keys = [str(k) for k in data.keys() if k not in compact_overview and k != "_payload_guard"]
        compact_overview["omitted_top_level_key_count"] = len(omitted_keys)
        sample: list[str] = []
        for raw_key in omitted_keys[:20]:
            short_key = _truncate_str(raw_key, 64)
            trial = {**compact_overview, "omitted_top_level_keys_sample": [*sample, short_key]}
            if serialized_size_bytes(trial, pretty=pretty) <= inner_budget:
                sample.append(short_key)
            else:
                break
        if sample:
            compact_overview["omitted_top_level_keys_sample"] = sample
        work = compact_overview

    guard_meta: dict[str, Any] = {
        "truncated": True,
        "original_bytes": original_bytes,
        "returned_bytes": budget,
        "budget_bytes": budget,
        **({"trimmed_fields": trimmed_lists} if trimmed_lists else {}),
        **({"full_output_path": spill_path} if spill_path else {}),
        "hint": _build_hint(tool_name, trimmed_lists, spill_path),
    }
    ordered = _reorder_priority_first({**work, "_payload_guard": guard_meta})

    # Final hard-cap safety: guarantee total serialized size (including guard_meta & pretty indent) <= budget.
    if serialized_size_bytes(ordered, pretty=pretty) > budget and isinstance(
        ordered.get("omitted_top_level_keys_sample"), list
    ):
        sample_list = ordered["omitted_top_level_keys_sample"]
        while sample_list and serialized_size_bytes(ordered, pretty=pretty) > budget:
            sample_list.pop()
        if not sample_list:
            ordered.pop("omitted_top_level_keys_sample", None)

    if (
        serialized_size_bytes(ordered, pretty=pretty) > budget
        and primary_list_key is not None
        and isinstance(ordered.get(primary_list_key), list)
        and ordered[primary_list_key]
    ):
        before_len = len(ordered[primary_list_key])
        _trim_primary_list_to_fit(ordered, list_key=primary_list_key, budget=budget, pretty=pretty)
        if len(ordered.get(primary_list_key) or []) < before_len and primary_list_key not in trimmed_lists:
            trimmed_lists.append(primary_list_key)
            guard_meta["trimmed_fields"] = trimmed_lists

    if serialized_size_bytes(ordered, pretty=pretty) > budget:
        priority_set = set(_PRIORITY_KEYS)
        non_priority = sorted(
            (
                (serialized_size_bytes(v, pretty=pretty), k)
                for k, v in ordered.items()
                if k not in priority_set and k != "omitted_top_level_key_count"
            ),
            reverse=True,
        )
        dropped_extra = 0
        for _, k in non_priority:
            if serialized_size_bytes(ordered, pretty=pretty) <= budget:
                break
            ordered.pop(k, None)
            dropped_extra += 1
        if dropped_extra:
            prev_omitted = int(ordered.get("omitted_top_level_key_count") or 0)
            ordered["omitted_top_level_key_count"] = prev_omitted + dropped_extra

    if serialized_size_bytes(ordered, pretty=pretty) > budget:
        # Drop remaining bulky non-guard keys if still above budget (e.g. small budget + pretty=True).
        essential = {"_payload_guard", "ok", "error", "code", "status", "state", "timed_out", "still_running"}
        other_keys = sorted(
            ((serialized_size_bytes(v, pretty=pretty), k) for k, v in ordered.items() if k not in essential),
            reverse=True,
        )
        for _, k in other_keys:
            if serialized_size_bytes(ordered, pretty=pretty) <= budget:
                break
            ordered.pop(k, None)

    if serialized_size_bytes(ordered, pretty=pretty) > budget:
        # Last resort for extreme small budgets + long spill paths: compact hint / metadata.
        hint_val = str(guard_meta.get("hint") or "")
        if hint_val:
            guard_meta["hint"] = _truncate_str(hint_val, 80)
        if serialized_size_bytes(ordered, pretty=pretty) > budget:
            guard_meta.pop("hint", None)
        if serialized_size_bytes(ordered, pretty=pretty) > budget:
            guard_meta.pop("trimmed_fields", None)

    # Recompute exact returned_bytes digit length (two passes settle width transitions).
    guard_meta["returned_bytes"] = serialized_size_bytes(ordered, pretty=pretty)
    guard_meta["returned_bytes"] = serialized_size_bytes(ordered, pretty=pretty)
    return ordered
