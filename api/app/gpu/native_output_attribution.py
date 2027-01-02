"""Source workflow attribution & auto-cover tracking for Native ComfyUI Drive outputs.

Supports 3 complementary attribution layers persisted in VPS SQLite (`settings` table):
1. Exact attribution recorded at Studio Quick-Create submission + completion (`/create/submit`, `/create/status`).
2. Transparent proxy attribution for Native ComfyUI canvas runs and external API clients (e.g. SillyTavern)
   via canvas `workflow.id` UUID and `workflow_switch_fingerprint` matching.
3. Zero-extra-download lazy backfill from PNG `tEXt`/`iTXt` metadata (`studio_meta`, `workflow`, `prompt`)
   when thumbnails or original PNGs are read.

Auto-cover policy:
- Only triggers when a workflow currently has NO cover (`cover_asset_id is None`).
- Only triggers for `origin` in `{"create", "canvas"}`; external/SillyTavern outputs NEVER auto-assign covers.
"""
from __future__ import annotations

import hashlib
import json
import logging
import struct
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import quote

import httpx

log = logging.getLogger(__name__)

ATTRIBUTION_SCHEMA = 1
ATTRIBUTION_KIND = "native_output_attribution"
PENDING_KIND = "native_output_pending_prompts"

VALID_ORIGINS = frozenset({"create", "canvas", "external"})
AUTO_COVER_ORIGINS = frozenset({"create", "canvas"})
ATTRIBUTION_TEXT_KEYS = frozenset({"studio_meta", "workflow", "prompt"})

MAX_FILE_ATTRIBUTIONS = 5000
MAX_RELPATH_ATTRIBUTIONS = 2000
MAX_PENDING_PROMPTS = 400
_MAX_TEXT_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_TOTAL_TEXT_BYTES = 8 * 1024 * 1024
_RANGE_HEAD_BYTES = 256 * 1024
_RANGE_EXPAND_MAX_BYTES = 2 * 1024 * 1024
_RANGE_TAIL_BYTES = 256 * 1024
_PNG_SIG = b"\x89PNG\r\n\x1a\n"

_LOCK = threading.Lock()
_BACKFILL_LOCKS_GUARD = threading.Lock()
_BACKFILL_LOCKS: dict[str, threading.Lock] = {}


def _backfill_lock_for(owner_id: str) -> threading.Lock:
    with _BACKFILL_LOCKS_GUARD:
        lock = _BACKFILL_LOCKS.get(owner_id)
        if lock is None:
            lock = threading.Lock()
            _BACKFILL_LOCKS[owner_id] = lock
        return lock


def _attr_key(owner_id: str) -> str:
    return "native-output-attribution:" + hashlib.sha256(owner_id.encode()).hexdigest()[:32]


def _pending_key(owner_id: str) -> str:
    return "native-output-pending-prompts:" + hashlib.sha256(owner_id.encode()).hexdigest()[:32]


def normalize_output_relpath(subfolder: Any, filename: Any) -> str:
    fname = str(filename or "").strip().replace("\\", "/").lstrip("/")
    if not fname:
        return ""
    sub = str(subfolder or "").strip().replace("\\", "/").strip("/")
    return f"{sub}/{fname}" if sub else fname


def normalize_short_lease_id(lease_id: Any) -> str:
    """Match native_drive_client.build_output_app_properties `st_l` encoding."""
    raw = str(lease_id or "").strip()
    if not raw:
        return ""
    if len(raw.encode("utf-8")) > 36:
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
    return raw


def output_relpath_hash(output_relpath: str) -> str:
    """Match native_drive_client.build_output_app_properties `st_rh` encoding for `output/<rel>`."""
    norm = str(output_relpath or "").strip().replace("\\", "/").lstrip("/")
    if not norm:
        return ""
    full = norm if norm.startswith("output/") else f"output/{norm}"
    return hashlib.sha256(full.encode("utf-8")).hexdigest()[:24]


def _lease_relhash_key(short_lease: str, rel_hash: str) -> str:
    return f"{short_lease}::{rel_hash}"


def _scoped_relpath_key(relpath: str, drive_account_id: str | None) -> str:
    acc = str(drive_account_id or "").strip()
    return f"{acc}::{relpath}" if acc else relpath


def _clean_origin(raw: Any, default: str = "canvas") -> str:
    val = str(raw or "").strip().lower()
    return val if val in VALID_ORIGINS else default


def _clean_workflow_key(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip()
    if not s or ":" not in s:
        return None
    src, path = s.split(":", 1)
    if src not in {"comfy", "warmup"} or not path.strip():
        return None
    try:
        from . import native_workflow_prefs

        norm_src, norm_path = native_workflow_prefs.validate_workflow_ref(src, path)
        return native_workflow_prefs.workflow_key(norm_src, norm_path)
    except Exception:
        return None


def _clean_text(raw: Any, max_len: int = 120) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    return cleaned[:max_len] if cleaned else None


def _load_attr_doc(store, owner_id: str) -> dict[str, Any]:
    row = store.get("settings", _attr_key(owner_id), owner_id) or {}
    by_file_id = row.get("by_file_id") if isinstance(row.get("by_file_id"), dict) else {}
    by_relpath = row.get("by_relpath") if isinstance(row.get("by_relpath"), dict) else {}
    by_lease_relhash = row.get("by_lease_relhash") if isinstance(row.get("by_lease_relhash"), dict) else {}
    return {
        "schema": ATTRIBUTION_SCHEMA,
        "kind": ATTRIBUTION_KIND,
        "by_file_id": dict(by_file_id),
        "by_relpath": dict(by_relpath),
        "by_lease_relhash": dict(by_lease_relhash),
    }


def _save_attr_doc(store, owner_id: str, doc: dict[str, Any]) -> None:
    by_fid = doc.get("by_file_id") or {}
    if len(by_fid) > MAX_FILE_ATTRIBUTIONS:
        ordered = sorted(
            by_fid.items(),
            key=lambda kv: float((kv[1] or {}).get("recorded_at") or 0.0),
            reverse=True,
        )
        by_fid = dict(ordered[:MAX_FILE_ATTRIBUTIONS])
    by_rel = doc.get("by_relpath") or {}
    if len(by_rel) > MAX_RELPATH_ATTRIBUTIONS:
        ordered_r = sorted(
            by_rel.items(),
            key=lambda kv: float((kv[1] or {}).get("recorded_at") or 0.0),
            reverse=True,
        )
        by_rel = dict(ordered_r[:MAX_RELPATH_ATTRIBUTIONS])
    by_lrh = doc.get("by_lease_relhash") or {}
    if len(by_lrh) > MAX_RELPATH_ATTRIBUTIONS:
        ordered_l = sorted(
            by_lrh.items(),
            key=lambda kv: float((kv[1] or {}).get("recorded_at") or 0.0),
            reverse=True,
        )
        by_lrh = dict(ordered_l[:MAX_RELPATH_ATTRIBUTIONS])
    payload = {
        "schema": ATTRIBUTION_SCHEMA,
        "kind": ATTRIBUTION_KIND,
        "updated_at": round(time.time(), 3),
        "by_file_id": by_fid,
        "by_relpath": by_rel,
        "by_lease_relhash": by_lrh,
    }
    key = _attr_key(owner_id)
    existing = store.get("settings", key, owner_id)
    if existing:
        store.update("settings", key, payload, owner_id)
    else:
        store.create("settings", owner_id, payload, record_id=key)


def _load_pending_doc(store, owner_id: str) -> dict[str, dict[str, Any]]:
    row = store.get("settings", _pending_key(owner_id), owner_id) or {}
    prompts = row.get("prompts")
    return dict(prompts) if isinstance(prompts, dict) else {}


def _save_pending_doc(store, owner_id: str, prompts: dict[str, dict[str, Any]]) -> None:
    if len(prompts) > MAX_PENDING_PROMPTS:
        ordered = sorted(
            prompts.items(),
            key=lambda kv: float((kv[1] or {}).get("recorded_at") or 0.0),
            reverse=True,
        )
        prompts = dict(ordered[:MAX_PENDING_PROMPTS])
    payload = {
        "schema": ATTRIBUTION_SCHEMA,
        "kind": PENDING_KIND,
        "updated_at": round(time.time(), 3),
        "prompts": prompts,
    }
    key = _pending_key(owner_id)
    existing = store.get("settings", key, owner_id)
    if existing:
        store.update("settings", key, payload, owner_id)
    else:
        store.create("settings", owner_id, payload, record_id=key)


def record_prompt_attribution(
    store,
    owner_id: str,
    prompt_id: str,
    *,
    workflow_key: str | None = None,
    workflow_title: str | None = None,
    origin: str = "create",
    api_key_name: str | None = None,
    drive_account_id: str | None = None,
    lease_id: str | None = None,
) -> None:
    """Record pending attribution for a submitted ComfyUI `prompt_id`."""
    pid = str(prompt_id or "").strip()
    if not pid:
        return
    acc = _clean_text(drive_account_id, 80)
    short_lease = normalize_short_lease_id(lease_id) or None
    rec = {
        "workflow_key": _clean_workflow_key(workflow_key),
        "workflow_title": _clean_text(workflow_title, 120),
        "origin": _clean_origin(origin, "create"),
        "api_key_name": _clean_text(api_key_name, 80),
        "drive_account_id": acc,
        **({"lease_id": short_lease} if short_lease else {}),
        "recorded_at": round(time.time(), 3),
    }
    try:
        with _LOCK:
            prompts = _load_pending_doc(store, owner_id)
            prompts[pid] = rec
            _save_pending_doc(store, owner_id, prompts)
    except Exception:
        log.debug("Failed recording prompt attribution pid=%s", pid, exc_info=True)


def record_prompt_outputs(
    store,
    owner_id: str,
    prompt_id: str,
    outputs: list[tuple[str, str]],
    *,
    drive_account_id: str | None = None,
    lease_id: str | None = None,
) -> int:
    """Bind output `(subfolder, filename)` tuples from ComfyUI `/history/{prompt_id}` to recorded prompt attribution."""
    pid = str(prompt_id or "").strip()
    if not pid or not outputs:
        return 0
    relpaths = [normalize_output_relpath(sub, fname) for sub, fname in outputs]
    relpaths = [r for r in relpaths if r]
    if not relpaths:
        return 0
    try:
        with _LOCK:
            prompts = _load_pending_doc(store, owner_id)
            pending = prompts.get(pid)
            if not isinstance(pending, dict):
                return 0
            doc = _load_attr_doc(store, owner_id)
            by_rel = doc["by_relpath"]
            by_lrh = doc["by_lease_relhash"]
            now = round(time.time(), 3)
            acc = _clean_text(drive_account_id or pending.get("drive_account_id"), 80)
            short_lease = normalize_short_lease_id(lease_id or pending.get("lease_id")) or None
            count = 0
            for rel in relpaths:
                key = _scoped_relpath_key(rel, acc)
                entry = {
                    "workflow_key": _clean_workflow_key(pending.get("workflow_key")),
                    "workflow_title": _clean_text(pending.get("workflow_title"), 120),
                    "origin": _clean_origin(pending.get("origin"), "create"),
                    "api_key_name": _clean_text(pending.get("api_key_name"), 80),
                    "drive_account_id": acc,
                    "prompt_id": pid,
                    **({"lease_id": short_lease} if short_lease else {}),
                    "recorded_at": now,
                }
                by_rel[key] = entry
                if short_lease:
                    rh = output_relpath_hash(rel)
                    if rh:
                        by_lrh[_lease_relhash_key(short_lease, rh)] = dict(entry)
                count += 1
            _save_attr_doc(store, owner_id, doc)
            return count
    except Exception:
        log.debug("Failed recording prompt outputs for pid=%s", pid, exc_info=True)
        return 0


def record_relpath_attribution(
    store,
    owner_id: str,
    relpath: str,
    *,
    workflow_key: str | None = None,
    workflow_title: str | None = None,
    origin: str = "create",
    api_key_name: str | None = None,
    drive_account_id: str | None = None,
) -> None:
    norm = str(relpath or "").strip().replace("\\", "/").lstrip("/")
    if not norm:
        return
    acc = _clean_text(drive_account_id, 80)
    try:
        with _LOCK:
            doc = _load_attr_doc(store, owner_id)
            doc["by_relpath"][_scoped_relpath_key(norm, acc)] = {
                "workflow_key": _clean_workflow_key(workflow_key),
                "workflow_title": _clean_text(workflow_title, 120),
                "origin": _clean_origin(origin, "create"),
                "api_key_name": _clean_text(api_key_name, 80),
                "drive_account_id": acc,
                "recorded_at": round(time.time(), 3),
            }
            _save_attr_doc(store, owner_id, doc)
    except Exception:
        log.debug("Failed recording relpath attribution rel=%s", norm, exc_info=True)


def extract_history_output_pairs(history_item: Any) -> list[tuple[str, str]]:
    """Extract `(subfolder, filename)` tuples from a ComfyUI `/history/{prompt_id}` entry."""
    if not isinstance(history_item, dict):
        return []
    raw_outputs = history_item.get("outputs")
    if not isinstance(raw_outputs, dict):
        return []
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for node_out in raw_outputs.values():
        if not isinstance(node_out, dict):
            continue
        for bucket in ("images", "gifs", "videos", "audio"):
            entries = node_out.get(bucket)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, dict):
                    continue
                ftype = str(entry.get("type") or "output").strip()
                if ftype != "output":
                    continue
                fname = str(entry.get("filename") or "").strip()
                sub = str(entry.get("subfolder") or "").strip()
                if fname and (sub, fname) not in seen:
                    seen.add((sub, fname))
                    pairs.append((sub, fname))
    return pairs


def load_attribution_map(store, owner_id: str) -> dict[str, dict[str, Any]]:
    with _LOCK:
        doc = _load_attr_doc(store, owner_id)
    return dict(doc["by_file_id"])


def get_recent_native_workflow(
    repo,
    owner_id: str,
    *,
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    """Return the most recently used Native ComfyUI / Quick-Create / Relay workflow.

    Reads live submission history (`pending_prompts`) first, falling back to live-recorded
    `by_relpath` attributions (never historical `png_scanned` backfill entries whose
    `recorded_at` reflects scan time rather than execution time).
    """
    if not owner_id:
        return None
    try:
        with _LOCK:
            prompts = _load_pending_doc(repo.store, owner_id)
            candidates: list[dict[str, Any]] = [
                rec for rec in prompts.values() if isinstance(rec, dict)
            ]
            if not candidates:
                doc = _load_attr_doc(repo.store, owner_id)
                candidates = [
                    rec for rec in (doc.get("by_relpath") or {}).values() if isinstance(rec, dict)
                ]
    except Exception:
        log.debug("Failed reading recent native workflow for owner=%s", owner_id, exc_info=True)
        return None

    best: dict[str, Any] | None = None
    best_ts = -1.0
    for rec in candidates:
        wkey = _clean_workflow_key(rec.get("workflow_key"))
        wtitle = _clean_text(rec.get("workflow_title"), 120)
        raw_origin = str(rec.get("origin") or "").strip().lower()
        api_key = _clean_text(rec.get("api_key_name"), 80)
        if not wkey and not wtitle and raw_origin not in VALID_ORIGINS and not api_key:
            continue
        try:
            ts = float(rec.get("recorded_at") or 0.0)
        except (TypeError, ValueError):
            ts = 0.0
        if best is None or ts >= best_ts:
            best = rec
            best_ts = ts

    if best is None:
        return None

    wkey = _clean_workflow_key(best.get("workflow_key"))
    wtitle = _clean_text(best.get("workflow_title"), 120)
    origin = _clean_origin(best.get("origin"), "canvas")
    api_key_name = _clean_text(best.get("api_key_name"), 80)
    recorded_at = round(best_ts, 3) if best_ts > 0 else None

    if wkey and ":" in wkey:
        try:
            from . import native_workflow_prefs

            resolved_acc = drive_account_id
            if not resolved_acc:
                resolved_acc = native_workflow_prefs.resolve_drive_account_id(repo, owner_id)
            prefs = native_workflow_prefs.load_prefs(repo, owner_id, resolved_acc)
            pref = (prefs.get("items") or {}).get(wkey) or {}
            dn = pref.get("display_name")
            if isinstance(dn, str) and dn.strip():
                wtitle = dn.strip()[:120]
            elif not wtitle:
                _, wpath = wkey.split(":", 1)
                wtitle = native_workflow_prefs.default_workflow_title(wpath)[:120]
        except Exception:
            if not wtitle:
                _, wpath = wkey.split(":", 1)
                wtitle = wpath.rsplit("/", 1)[-1]

    return {
        "workflow_key": wkey,
        "workflow_title": wtitle,
        "origin": origin,
        "api_key_name": api_key_name,
        "recorded_at": recorded_at,
    }


def needs_png_backfill(store, owner_id: str, file_id: str) -> bool:
    """Fast O(1) check whether a PNG output still needs metadata attribution backfill."""
    if not file_id:
        return False
    try:
        with _LOCK:
            doc = _load_attr_doc(store, owner_id)
        existing = doc["by_file_id"].get(file_id)
        if isinstance(existing, dict) and (existing.get("workflow_key") or existing.get("png_scanned")):
            return False
        return True
    except Exception:
        return False


def delete_file_attributions(store, owner_id: str, file_ids: list[str]) -> None:
    if not file_ids:
        return
    id_set = set(file_ids)
    try:
        with _LOCK:
            doc = _load_attr_doc(store, owner_id)
            by_fid = doc["by_file_id"]
            changed = False
            for fid in id_set:
                if fid in by_fid:
                    by_fid.pop(fid, None)
                    changed = True
            if changed:
                _save_attr_doc(store, owner_id, doc)
    except Exception:
        log.debug("Failed cleaning deleted output attributions", exc_info=True)


def _maybe_auto_assign_cover(
    repo,
    owner_id: str,
    *,
    file_id: str,
    mime: str,
    attr: dict[str, Any],
    drive_account_id: str | None = None,
) -> bool:
    """Auto-assign cover_asset_id ONLY for eligible origins (`create`/`canvas`) and ONLY when workflow has no cover."""
    if not str(mime or "").startswith("image/"):
        return False
    origin = str(attr.get("origin") or "")
    if origin not in AUTO_COVER_ORIGINS:
        return False
    wf_key = _clean_workflow_key(attr.get("workflow_key"))
    if not wf_key:
        return False
    src, path = wf_key.split(":", 1)
    from . import native_workflow_prefs

    return native_workflow_prefs.set_cover_if_empty(
        repo,
        owner_id,
        src,
        path,
        f"native:{file_id}",
        drive_account_id=drive_account_id,
    )


def _infer_mime_from_relpath(relpath: str) -> str:
    lower = str(relpath or "").lower()
    if lower.endswith(".png"):
        return "image/png"
    if lower.endswith((".jpg", ".jpeg")):
        return "image/jpeg"
    if lower.endswith(".webp"):
        return "image/webp"
    if lower.endswith(".gif"):
        return "image/gif"
    if lower.endswith(".mp4"):
        return "video/mp4"
    if lower.endswith(".webm"):
        return "video/webm"
    return ""


def bind_sync_completions(
    repo,
    owner_id: str,
    completions: list[dict[str, Any]],
    *,
    lease_id: str | None = None,
    drive_account_id: str | None = None,
) -> int:
    """Primary attribution track: persist VM Drive sync completion records directly into `by_file_id`."""
    if not completions or not owner_id:
        return 0
    promoted_for_cover: list[tuple[str, str, dict[str, Any]]] = []
    bound_count = 0
    default_short_lease = normalize_short_lease_id(lease_id)

    with _LOCK:
        doc = _load_attr_doc(repo.store, owner_id)
        prompts = _load_pending_doc(repo.store, owner_id)
        by_fid = doc["by_file_id"]
        by_rel = doc["by_relpath"]
        by_lrh = doc["by_lease_relhash"]
        dirty = False
        now = round(time.time(), 3)

        for rec in completions:
            if not isinstance(rec, dict):
                continue
            fid = str(rec.get("drive_file_id") or "").strip()
            rel_full = str(rec.get("relpath") or "").strip().replace("\\", "/").lstrip("/")
            cat = str(rec.get("category") or "").strip().lower()
            if not fid or (cat and cat != "output") or (not cat and not rel_full.startswith("output/")):
                continue
            existing = by_fid.get(fid)
            if isinstance(existing, dict) and (existing.get("workflow_key") or existing.get("origin")):
                continue

            out_rel = rel_full[len("output/") :] if rel_full.startswith("output/") else rel_full
            rec_lease = normalize_short_lease_id(rec.get("lease_id") or default_short_lease)
            rec_rh = str(rec.get("relpath_hash") or "").strip() or output_relpath_hash(out_rel)
            rec_pid = str(rec.get("prompt_id") or "").strip()

            matched: dict[str, Any] | None = None
            bound_via = "sync_completion"

            # 1. Exact prompt_id match
            if rec_pid and isinstance(prompts.get(rec_pid), dict):
                matched = prompts[rec_pid]
                bound_via = "sync_completion_prompt"

            # 2. Exact (lease_id, relpath_hash) match
            if matched is None and rec_lease and rec_rh:
                cand = by_lrh.get(_lease_relhash_key(rec_lease, rec_rh))
                if isinstance(cand, dict):
                    matched = cand
                    bound_via = "sync_completion_lease"

            # 3. Lease-safe relpath fallback (never cross-bind from a different lease!)
            if matched is None and out_rel:
                rel_hit = None
                if drive_account_id:
                    rel_hit = by_rel.get(_scoped_relpath_key(out_rel, drive_account_id))
                if not isinstance(rel_hit, dict):
                    bare_hit = by_rel.get(out_rel)
                    if isinstance(bare_hit, dict):
                        rec_acc = bare_hit.get("drive_account_id")
                        if not rec_acc or not drive_account_id or rec_acc == drive_account_id:
                            rel_hit = bare_hit
                if isinstance(rel_hit, dict):
                    hit_lease = normalize_short_lease_id(rel_hit.get("lease_id"))
                    if not rec_lease or not hit_lease or hit_lease == rec_lease:
                        matched = rel_hit
                        bound_via = "sync_completion_relpath"

            if not isinstance(matched, dict):
                continue

            bound_rec = {
                "workflow_key": _clean_workflow_key(matched.get("workflow_key")),
                "workflow_title": _clean_text(matched.get("workflow_title"), 120),
                "origin": _clean_origin(matched.get("origin"), "canvas"),
                "api_key_name": _clean_text(matched.get("api_key_name"), 80),
                "drive_account_id": _clean_text(drive_account_id or matched.get("drive_account_id"), 80),
                **({"lease_id": rec_lease} if rec_lease else {}),
                **({"prompt_id": rec_pid or matched.get("prompt_id")} if (rec_pid or matched.get("prompt_id")) else {}),
                "bound_via": bound_via,
                "recorded_at": matched.get("recorded_at") or now,
            }
            by_fid[fid] = bound_rec
            dirty = True
            bound_count += 1
            promoted_for_cover.append((fid, _infer_mime_from_relpath(out_rel), bound_rec))

        if dirty:
            try:
                _save_attr_doc(repo.store, owner_id, doc)
            except Exception:
                log.debug("Failed saving sync completion attributions", exc_info=True)

    auto_covered_keys: set[str] = set()
    for fid, mime, rec in promoted_for_cover:
        wkey = rec.get("workflow_key")
        if not wkey or wkey in auto_covered_keys:
            continue
        if _maybe_auto_assign_cover(
            repo, owner_id, file_id=fid, mime=mime, attr=rec, drive_account_id=drive_account_id
        ):
            auto_covered_keys.add(wkey)

    return bound_count


def bind_and_resolve_attributions(
    repo,
    owner_id: str,
    items: list[dict[str, Any]],
    *,
    drive_account_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve output attributions for Drive items via `by_file_id`, `appProperties` compensation, and relpath fallback."""
    from . import native_workflow_prefs

    promoted_for_cover: list[tuple[str, str, dict[str, Any]]] = []
    resolved: dict[str, dict[str, Any]] = {}

    with _LOCK:
        doc = _load_attr_doc(repo.store, owner_id)
        prompts = _load_pending_doc(repo.store, owner_id)
        by_fid = doc["by_file_id"]
        by_rel = doc["by_relpath"]
        by_lrh = doc["by_lease_relhash"]
        dirty = False
        now = round(time.time(), 3)
        for item in items:
            fid = str(item.get("id") or "")
            if not fid:
                continue
            existing = by_fid.get(fid)
            if isinstance(existing, dict) and (existing.get("workflow_key") or existing.get("origin")):
                resolved[fid] = dict(existing)
                continue

            is_encrypted = bool(item.get("encrypted"))
            if is_encrypted and not item.get("readable", True):
                continue

            matched: dict[str, Any] | None = None
            bound_via: str | None = None
            prop_prompt = ""
            prop_lease = ""

            if is_encrypted:
                # Encrypted objects NEVER rely on legacy Drive `st_*` appProperties compensation (§7).
                # Prefer sync-completion `by_file_id` (checked above), then authenticated embedded `attribution`.
                emb = item.get("embedded_attribution")
                if isinstance(emb, dict):
                    emb_wkey = _clean_workflow_key(emb.get("workflow_key"))
                    emb_orig = str(emb.get("origin") or "").strip().lower()
                    emb_api_key = _clean_text(emb.get("api_key_name"), 80)
                    emb_prompt = _clean_text(emb.get("prompt_id"), 120)
                    if emb_wkey or emb_orig in VALID_ORIGINS or emb_api_key:
                        matched = {
                            "workflow_key": emb_wkey,
                            "workflow_title": _clean_text(emb.get("workflow_title"), 120),
                            "origin": _clean_origin(emb_orig, "canvas"),
                            "api_key_name": emb_api_key,
                            "drive_account_id": _clean_text(drive_account_id, 80),
                            **({"prompt_id": emb_prompt} if emb_prompt else {}),
                            "recorded_at": now,
                        }
                        bound_via = "encrypted_embedded"
            else:
                # Compensating track for plaintext objects: match Drive appProperties (`st_p`, or `st_l` + `st_rh`).
                raw_props = item.get("app_properties") or item.get("appProperties")
                app_props = raw_props if isinstance(raw_props, dict) else {}
                prop_prompt = str(app_props.get("st_p") or "").strip()
                prop_lease = normalize_short_lease_id(app_props.get("st_l"))
                prop_rh = str(app_props.get("st_rh") or "").strip()

                if prop_prompt and isinstance(prompts.get(prop_prompt), dict):
                    matched = prompts[prop_prompt]
                    bound_via = "app_properties_prompt"
                elif prop_lease and prop_rh:
                    cand = by_lrh.get(_lease_relhash_key(prop_lease, prop_rh))
                    if isinstance(cand, dict):
                        matched = cand
                        bound_via = "app_properties_lease"

            # Relpath fallback (strictly lease-safe when `st_l` is present on Drive item!).
            if matched is None:
                rel = normalize_output_relpath(item.get("subfolder"), item.get("filename"))
                rel_hit = None
                if rel:
                    if drive_account_id:
                        rel_hit = by_rel.get(_scoped_relpath_key(rel, drive_account_id))
                    if not isinstance(rel_hit, dict):
                        bare_hit = by_rel.get(rel)
                        if isinstance(bare_hit, dict):
                            rec_acc = bare_hit.get("drive_account_id")
                            if not rec_acc or not drive_account_id or rec_acc == drive_account_id:
                                rel_hit = bare_hit
                if isinstance(rel_hit, dict):
                    hit_lease = normalize_short_lease_id(rel_hit.get("lease_id"))
                    if not prop_lease or not hit_lease or hit_lease == prop_lease:
                        matched = rel_hit
                        bound_via = "relpath"

            if isinstance(matched, dict):
                bound_rec = {
                    **matched,
                    **({"lease_id": prop_lease} if prop_lease and not matched.get("lease_id") else {}),
                    **({"prompt_id": prop_prompt} if prop_prompt and not matched.get("prompt_id") else {}),
                    **({"bound_via": bound_via} if bound_via else {}),
                    "recorded_at": matched.get("recorded_at") or now,
                }
                by_fid[fid] = bound_rec
                resolved[fid] = dict(bound_rec)
                dirty = True
                promoted_for_cover.append((fid, str(item.get("mime") or ""), bound_rec))
            elif isinstance(existing, dict):
                resolved[fid] = dict(existing)
        if dirty:
            try:
                _save_attr_doc(repo.store, owner_id, doc)
            except Exception:
                log.debug("Failed saving promoted file_id attributions", exc_info=True)

    # Refresh display titles from current workflow prefs (so renamed workflows reflect immediately)
    try:
        prefs = native_workflow_prefs.load_prefs(repo, owner_id, drive_account_id)
        pref_items = prefs.get("items") or {}
        for fid, rec in resolved.items():
            wkey = rec.get("workflow_key")
            if isinstance(wkey, str) and ":" in wkey:
                pref = pref_items.get(wkey) or {}
                dn = pref.get("display_name")
                if isinstance(dn, str) and dn.strip():
                    rec["workflow_title"] = dn.strip()
                elif not rec.get("workflow_title"):
                    _, wpath = wkey.split(":", 1)
                    rec["workflow_title"] = native_workflow_prefs.default_workflow_title(wpath)
    except Exception:
        pass

    # Auto-assign empty workflow covers for newly promoted create/canvas images (newest first in items)
    auto_covered_keys: set[str] = set()
    for fid, mime, rec in promoted_for_cover:
        wkey = rec.get("workflow_key")
        if not wkey or wkey in auto_covered_keys:
            continue
        if _maybe_auto_assign_cover(
            repo, owner_id, file_id=fid, mime=mime, attr=rec, drive_account_id=drive_account_id
        ):
            auto_covered_keys.add(wkey)

    return resolved


# ──────────────────── PNG Chunk Metadata Extraction & Lazy Backfill ────────────────────


def _zlib_decompress_bounded(raw: bytes, max_bytes: int) -> bytes | None:
    if max_bytes <= 0:
        return None
    dec = zlib.decompressobj()
    out = dec.decompress(raw, max_bytes + 1)
    if len(out) > max_bytes or dec.unconsumed_tail:
        return None
    tail = dec.flush(max_bytes - len(out) + 1)
    if len(out) + len(tail) > max_bytes:
        return None
    return out + tail


def _decode_png_text_chunk(ctype: bytes, data: bytes, *, max_bytes: int = _MAX_TEXT_CHUNK_BYTES) -> tuple[str, str] | None:
    try:
        if ctype == b"tEXt":
            sep = data.find(b"\x00")
            if sep > 0:
                if len(data) - (sep + 1) > max_bytes:
                    return None
                k = data[:sep].decode("latin-1", errors="ignore")
                v = data[sep + 1 :].decode("utf-8", errors="replace")
                return k, v
        elif ctype == b"zTXt":
            sep = data.find(b"\x00")
            if sep > 0 and sep + 2 <= len(data) and data[sep + 1] == 0:
                k = data[:sep].decode("latin-1", errors="ignore")
                decompressed = _zlib_decompress_bounded(data[sep + 2 :], max_bytes)
                if decompressed is None:
                    return None
                v = decompressed.decode("utf-8", errors="replace")
                return k, v
        elif ctype == b"iTXt":
            sep = data.find(b"\x00")
            if sep > 0 and sep + 3 <= len(data):
                k = data[:sep].decode("latin-1", errors="ignore")
                comp_flag = data[sep + 1]
                comp_method = data[sep + 2]
                rest = data[sep + 3 :]
                # language_tag \0 translated_keyword \0 text
                s1 = rest.find(b"\x00")
                if s1 >= 0:
                    s2 = rest.find(b"\x00", s1 + 1)
                    if s2 >= 0:
                        text_bytes = rest[s2 + 1 :]
                        if comp_flag == 1 and comp_method == 0:
                            decompressed = _zlib_decompress_bounded(text_bytes, max_bytes)
                            if decompressed is None:
                                return None
                            text_bytes = decompressed
                        elif len(text_bytes) > max_bytes:
                            return None
                        return k, text_bytes.decode("utf-8", errors="replace")
    except Exception:
        return None
    return None


class StreamingPngTextSniffer:
    """Zero-IDAT-buffering incremental PNG tEXt/zTXt/iTXt parser for streamed downloads & Range probes."""

    def __init__(self) -> None:
        self.chunks: dict[str, str] = {}
        self.saw_signature: bool = False
        self.saw_idat: bool = False
        self.done: bool = False
        self.invalid: bool = False
        self.bytes_fed: int = 0
        self.pending_text_end: int | None = None
        self._state: str = "sig"
        self._buf = bytearray()
        self._capture_type: bytes = b""
        self._capture_buf = bytearray()
        self._remaining: int = 0
        self._captured_total: int = 0
        self._decoded_total: int = 0

    @property
    def has_attribution_chunks(self) -> bool:
        return any(k in self.chunks for k in ATTRIBUTION_TEXT_KEYS)

    @property
    def in_text_chunk(self) -> bool:
        return self._state == "capture"

    def feed(self, data: bytes | bytearray | memoryview) -> None:
        if self.done or not data:
            return
        mv = memoryview(data)
        pos = 0
        n = len(mv)
        while pos < n and not self.done:
            if self._state == "sig":
                need = 8 - len(self._buf)
                take = min(need, n - pos)
                self._buf.extend(mv[pos : pos + take])
                pos += take
                self.bytes_fed += take
                if len(self._buf) < 8:
                    return
                if bytes(self._buf) != _PNG_SIG:
                    self.invalid = True
                    self.done = True
                    return
                self.saw_signature = True
                self._buf.clear()
                self._state = "header"
            elif self._state == "header":
                need = 8 - len(self._buf)
                take = min(need, n - pos)
                self._buf.extend(mv[pos : pos + take])
                pos += take
                self.bytes_fed += take
                if len(self._buf) < 8:
                    return
                length = struct.unpack(">I", self._buf[:4])[0]
                ctype = bytes(self._buf[4:8])
                self._buf.clear()
                if ctype == b"IEND":
                    self.done = True
                    return
                if ctype == b"IDAT":
                    self.saw_idat = True
                if (
                    ctype in (b"tEXt", b"zTXt", b"iTXt")
                    and length <= _MAX_TEXT_CHUNK_BYTES
                    and self._captured_total + length <= _MAX_TOTAL_TEXT_BYTES
                ):
                    self._state = "capture"
                    self._capture_type = ctype
                    self._capture_buf = bytearray()
                    self._remaining = length
                    self.pending_text_end = self.bytes_fed + length + 4
                    if length == 0:
                        self._state = "skip"
                        self._remaining = 4
                        self.pending_text_end = None
                else:
                    self._state = "skip"
                    self._remaining = length + 4
            elif self._state == "capture":
                take = min(self._remaining, n - pos)
                self._capture_buf.extend(mv[pos : pos + take])
                pos += take
                self.bytes_fed += take
                self._remaining -= take
                self._captured_total += take
                if self._remaining == 0:
                    budget = min(_MAX_TEXT_CHUNK_BYTES, max(0, _MAX_TOTAL_TEXT_BYTES - self._decoded_total))
                    decoded = _decode_png_text_chunk(self._capture_type, bytes(self._capture_buf), max_bytes=budget) if budget > 0 else None
                    if decoded is not None:
                        self._decoded_total += len(decoded[1].encode("utf-8", errors="ignore"))
                        self.chunks[decoded[0]] = decoded[1]
                    self._capture_buf = bytearray()
                    self._capture_type = b""
                    self.pending_text_end = None
                    self._state = "skip"
                    self._remaining = 4
            elif self._state == "skip":
                take = min(self._remaining, n - pos)
                pos += take
                self.bytes_fed += take
                self._remaining -= take
                if self._remaining == 0:
                    self._state = "header"


def extract_png_text_chunks(raw_bytes: bytes) -> dict[str, str]:
    """Read PNG tEXt / zTXt / iTXt metadata chunks without full image decoding."""
    if not raw_bytes or len(raw_bytes) < 24 or not raw_bytes.startswith(_PNG_SIG):
        return {}
    sniffer = StreamingPngTextSniffer()
    sniffer.feed(raw_bytes)
    return sniffer.chunks


def extract_trailing_png_text_chunks(tail_bytes: bytes) -> dict[str, str]:
    """Scan a PNG file tail slice for post-IDAT tEXt/zTXt/iTXt chunks verified by CRC32."""
    if not tail_bytes or len(tail_bytes) < 16:
        return {}
    chunks: dict[str, str] = {}
    decoded_total = 0
    total = len(tail_bytes)
    for ctype in (b"tEXt", b"zTXt", b"iTXt"):
        start = 4
        while start < total - 8 and decoded_total < _MAX_TOTAL_TEXT_BYTES:
            idx = tail_bytes.find(ctype, start)
            if idx < 4:
                break
            length = struct.unpack(">I", tail_bytes[idx - 4 : idx])[0]
            data_start = idx + 4
            data_end = data_start + length
            if length <= _MAX_TEXT_CHUNK_BYTES and data_end + 4 <= total:
                expected_crc = struct.unpack(">I", tail_bytes[data_end : data_end + 4])[0]
                actual_crc = zlib.crc32(tail_bytes[idx:data_end]) & 0xFFFFFFFF
                if actual_crc == expected_crc:
                    budget = min(_MAX_TEXT_CHUNK_BYTES, max(0, _MAX_TOTAL_TEXT_BYTES - decoded_total))
                    decoded = _decode_png_text_chunk(ctype, tail_bytes[data_start:data_end], max_bytes=budget)
                    if decoded is not None:
                        decoded_total += len(decoded[1].encode("utf-8", errors="ignore"))
                        chunks[decoded[0]] = decoded[1]
                    start = data_end + 4
                    continue
            start = idx + 4
    return chunks


def _refresh_drive_token_after_401(storage: Any, failed_token: str) -> str | None:
    """Ask GoogleService to force-refresh a rejected Drive access token."""
    try:
        refreshed = storage.google.access_token(
            "drive",
            refresh_mode="recover_401",
            failed_token=failed_token,
        )
    except TypeError:
        try:
            refreshed = storage.google.access_token("drive", failed_token=failed_token)
        except Exception:
            return None
    except Exception:
        return None
    if isinstance(refreshed, str) and refreshed and refreshed != failed_token:
        return refreshed
    return None


def _stream_drive_range_bytes(
    storage: Any,
    url: str,
    *,
    range_header: str,
    token_state: list[str],
    timeout: float,
    max_bytes: int,
    sniffer: StreamingPngTextSniffer | None = None,
    stop_when_idat_or_done: bool = False,
) -> tuple[int, bytes, bool]:
    """Perform a bounded streaming Drive Range GET with 401 token recovery.

    Returns ``(status_code, collected_bytes, reached_eof)``. When ``sniffer`` is
    provided, chunks are fed incrementally so HTTP 200 full-file responses can stop early
    once pre-IDAT metadata is read and can never exhaust process memory.
    """
    cap = max(1, int(max_bytes))

    def _run_once(current_token: str) -> tuple[int, bytes, bool]:
        headers = {
            "Authorization": "Bearer " + current_token,
            "Accept-Encoding": "identity",
            "Range": range_header,
        }
        stream_fn = getattr(storage.client, "stream", None)
        if callable(stream_fn):
            with stream_fn("GET", url, headers=headers, timeout=timeout) as resp:
                status = int(resp.status_code)
                if status not in (200, 206):
                    return status, b"", False
                buf = bytearray()
                reached_eof = True
                for chunk in resp.iter_bytes(65536):
                    if not chunk:
                        continue
                    remaining = cap - len(buf)
                    if remaining <= 0:
                        reached_eof = False
                        break
                    if len(chunk) > remaining:
                        piece = chunk[:remaining]
                        buf.extend(piece)
                        if sniffer is not None:
                            sniffer.feed(piece)
                        reached_eof = False
                        break
                    buf.extend(chunk)
                    if sniffer is not None:
                        sniffer.feed(chunk)
                        if sniffer.invalid or sniffer.done:
                            break
                        if stop_when_idat_or_done and sniffer.saw_idat and not sniffer.in_text_chunk:
                            reached_eof = False
                            break
                return status, bytes(buf), reached_eof
        resp = storage.client.get(url, headers=headers, timeout=timeout)
        status = int(resp.status_code)
        if status not in (200, 206):
            return status, b"", False
        raw = resp.content or b""
        reached_eof = len(raw) <= cap
        raw = raw[:cap]
        if sniffer is not None and raw:
            sniffer.feed(raw)
        return status, raw, reached_eof

    status, raw, reached_eof = _run_once(token_state[0])
    if status == 401:
        refreshed = _refresh_drive_token_after_401(storage, token_state[0])
        if refreshed:
            token_state[0] = refreshed
            if sniffer is not None:
                sniffer.__init__()
            status, raw, reached_eof = _run_once(token_state[0])
    return status, raw, reached_eof


def fetch_png_metadata_chunks_via_range(
    storage,
    file_id: str,
    *,
    file_size: int = 0,
    token: str | None = None,
    require_workflow: bool = False,
) -> dict[str, str]:
    """Read ComfyUI/Studio PNG metadata chunks from Google Drive via minimal HTTP Range requests.

    Typical ComfyUI PNGs place tEXt/iTXt chunks right after IHDR (before IDAT), so a single
    256 KB Range request extracts all workflow/prompt metadata without downloading multi-MB pixels.
    """
    access_token = token or storage.google.access_token("drive")
    token_state = [access_token]
    url = f"{storage.base_url}/files/{quote(file_id, safe='')}?alt=media"

    head_end = _RANGE_HEAD_BYTES - 1
    if file_size > 0 and file_size <= _RANGE_HEAD_BYTES:
        head_end = file_size - 1

    sniffer = StreamingPngTextSniffer()
    head_status, raw_head, head_eof = _stream_drive_range_bytes(
        storage,
        url,
        range_header=f"bytes=0-{head_end}",
        token_state=token_state,
        timeout=20.0,
        max_bytes=_RANGE_EXPAND_MAX_BYTES,
        sniffer=sniffer,
        stop_when_idat_or_done=True,
    )
    if head_status not in (200, 206):
        raise RuntimeError(f"Drive range read failed (HTTP {head_status})")

    if not raw_head:
        return {}
    if sniffer.invalid:
        return {}

    def _has_target_chunks() -> bool:
        if require_workflow:
            return "prompt" in sniffer.chunks or "workflow" in sniffer.chunks
        return sniffer.has_attribution_chunks

    # Only skip Range expansion if no text chunk was truncated AND we either have target chunks
    # after all pre-IDAT text chunks (saw_idat) or (for attribution-only reads) captured Layer 1 studio_meta.
    if (
        (head_status == 200 and head_eof)
        or sniffer.done
        or (
            _has_target_chunks()
            and not sniffer.in_text_chunk
            and (sniffer.saw_idat or (not require_workflow and "studio_meta" in sniffer.chunks))
        )
    ):
        return sniffer.chunks

    # If a large workflow tEXt/iTXt chunk started in the first 256 KB and was truncated,
    # or (for workflow extraction) pre-IDAT non-text chunks pushed prompt/workflow past 256 KB, expand once.
    expand_target: int | None = None
    if sniffer.in_text_chunk and sniffer.pending_text_end is not None:
        expand_target = min(sniffer.pending_text_end + 4096, _RANGE_EXPAND_MAX_BYTES)
    elif require_workflow and not sniffer.saw_idat and not _has_target_chunks():
        expand_target = _RANGE_EXPAND_MAX_BYTES

    if expand_target is not None:
        target_end = expand_target
        if file_size > 0:
            target_end = min(target_end, file_size)
        if target_end > len(raw_head):
            exp_status, exp_bytes, _ = _stream_drive_range_bytes(
                storage,
                url,
                range_header=f"bytes={len(raw_head)}-{target_end - 1}",
                token_state=token_state,
                timeout=25.0,
                max_bytes=max(1, target_end - len(raw_head)),
            )
            if exp_status == 206 and exp_bytes:
                sniffer.feed(exp_bytes)
            elif exp_status == 200 and exp_bytes:
                return extract_png_text_chunks(exp_bytes)
        if _has_target_chunks() or sniffer.done:
            return sniffer.chunks

    # Fallback: some custom save nodes write tEXt/iTXt chunks after IDAT (near EOF).
    if sniffer.saw_idat and not _has_target_chunks() and file_size > _RANGE_HEAD_BYTES:
        tail_start = max(_RANGE_HEAD_BYTES, file_size - _RANGE_TAIL_BYTES)
        tail_status, tail_bytes, _ = _stream_drive_range_bytes(
            storage,
            url,
            range_header=f"bytes={tail_start}-{file_size - 1}",
            token_state=token_state,
            timeout=20.0,
            max_bytes=_RANGE_TAIL_BYTES,
        )
        if tail_status == 206 and tail_bytes:
            trailing = extract_trailing_png_text_chunks(tail_bytes)
            if trailing:
                sniffer.chunks.update(trailing)
        elif tail_status == 200 and tail_bytes:
            return extract_png_text_chunks(tail_bytes)

    return sniffer.chunks


def match_attribution_from_png_chunks(
    chunks: dict[str, str],
    lookup_index: dict[str, Any],
) -> dict[str, Any] | None:
    """Infer source workflow attribution from already-extracted PNG text chunks."""
    if not chunks:
        return None

    # Layer 1: Exact `studio_meta` written by Studio Quick-Create or Native Proxy
    raw_studio = chunks.get("studio_meta")
    if isinstance(raw_studio, str) and raw_studio.strip():
        try:
            meta = json.loads(raw_studio)
            if isinstance(meta, dict):
                wkey = _clean_workflow_key(meta.get("workflow_key"))
                origin = _clean_origin(meta.get("origin"), "create")
                wtitle = _clean_text(meta.get("workflow_title"), 120)
                if wkey and not wtitle:
                    wtitle = (lookup_index.get("titles_by_key") or {}).get(wkey)
                if wkey or meta.get("origin"):
                    return {
                        "workflow_key": wkey,
                        "workflow_title": wtitle,
                        "origin": origin,
                        "api_key_name": _clean_text(meta.get("api_key_name"), 80),
                    }
        except Exception:
            pass

    # Layer 2: ComfyUI canvas `workflow` chunk UUID match
    wf_doc: dict[str, Any] | None = None
    raw_wf = chunks.get("workflow")
    if isinstance(raw_wf, str) and raw_wf.strip():
        try:
            parsed = json.loads(raw_wf)
            if isinstance(parsed, dict):
                wf_doc = parsed
                wf_id = parsed.get("id")
                if isinstance(wf_id, str) and wf_id.strip():
                    hit = (lookup_index.get("by_canvas_uuid") or {}).get(wf_id.strip().lower())
                    if isinstance(hit, dict) and hit.get("workflow_key"):
                        return {
                            "workflow_key": hit["workflow_key"],
                            "workflow_title": hit.get("workflow_title"),
                            "origin": "canvas",
                            "api_key_name": None,
                        }
        except Exception:
            pass

    # Layer 3: ComfyUI API `prompt` chunk structural + model fingerprint match
    prompt_doc: dict[str, Any] | None = None
    raw_prompt = chunks.get("prompt")
    if isinstance(raw_prompt, str) and raw_prompt.strip():
        try:
            parsed = json.loads(raw_prompt)
            if isinstance(parsed, dict):
                prompt_doc = parsed
                from app import native_api

                api_fp = native_api.workflow_switch_fingerprint(parsed)
                if api_fp:
                    hit = (lookup_index.get("by_api_fingerprint") or {}).get(api_fp)
                    if isinstance(hit, dict) and hit.get("workflow_key"):
                        return {
                            "workflow_key": hit["workflow_key"],
                            "workflow_title": hit.get("workflow_title"),
                            "origin": "canvas" if wf_doc is not None else "create",
                            "api_key_name": None,
                        }
        except Exception:
            pass

    # Layer 4: Unique recipe digest fallback
    candidate = prompt_doc or wf_doc
    if candidate is not None:
        try:
            from .workflow_lint import extract_workflow_fingerprint

            recipe = extract_workflow_fingerprint(candidate)
            rd = recipe.get("digest") if isinstance(recipe, dict) else None
            if isinstance(rd, str) and rd:
                hit = (lookup_index.get("by_recipe_digest") or {}).get(rd)
                if isinstance(hit, dict) and hit.get("workflow_key"):
                    return {
                        "workflow_key": hit["workflow_key"],
                        "workflow_title": hit.get("workflow_title"),
                        "origin": "canvas" if wf_doc is not None else "create",
                        "api_key_name": None,
                    }
        except Exception:
            pass

    return None


def match_attribution_from_png_bytes(
    raw_bytes: bytes,
    lookup_index: dict[str, Any],
) -> dict[str, Any] | None:
    """Infer source workflow attribution from a PNG file's ComfyUI / Studio metadata chunks."""
    chunks = extract_png_text_chunks(raw_bytes)
    return match_attribution_from_png_chunks(chunks, lookup_index)


def backfill_attribution_from_png_chunks(
    repo,
    owner_id: str,
    file_id: str,
    chunks: dict[str, str],
    *,
    mime: str = "image/png",
    drive_account_id: str | None = None,
    lookup: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Persist attribution inferred from already-extracted PNG metadata chunks and auto-assign cover."""
    if not file_id:
        return None
    with _LOCK:
        doc = _load_attr_doc(repo.store, owner_id)
        existing = doc["by_file_id"].get(file_id)
        if isinstance(existing, dict) and (existing.get("workflow_key") or existing.get("png_scanned")):
            return existing

    from . import native_workflow_prefs

    resolved_lookup = lookup or native_workflow_prefs.build_workflow_lookup_index(repo, owner_id, drive_account_id)
    matched = match_attribution_from_png_chunks(chunks, resolved_lookup)
    now = round(time.time(), 3)
    record: dict[str, Any]
    if matched:
        record = {
            **matched,
            "recorded_at": now,
            "png_scanned": True,
        }
    else:
        record = {
            "workflow_key": None,
            "workflow_title": None,
            "origin": None,
            "api_key_name": None,
            "recorded_at": now,
            "png_scanned": True,
        }

    try:
        with _LOCK:
            doc = _load_attr_doc(repo.store, owner_id)
            cur = doc["by_file_id"].get(file_id)
            if isinstance(cur, dict) and cur.get("workflow_key"):
                return cur
            doc["by_file_id"][file_id] = record
            _save_attr_doc(repo.store, owner_id, doc)
    except Exception:
        log.debug("Failed saving PNG backfilled attribution file_id=%s", file_id, exc_info=True)
        return matched

    if matched:
        _maybe_auto_assign_cover(
            repo,
            owner_id,
            file_id=file_id,
            mime=mime,
            attr=record,
            drive_account_id=resolved_lookup.get("drive_account_id") or drive_account_id,
        )
    return record


def backfill_attribution_from_png_bytes(
    repo,
    owner_id: str,
    file_id: str,
    raw_bytes: bytes,
    *,
    mime: str = "image/png",
    drive_account_id: str | None = None,
) -> dict[str, Any] | None:
    """Lazily inspect PNG metadata on first read/thumbnail generation and persist matched attribution."""
    if not file_id or not raw_bytes or not raw_bytes.startswith(_PNG_SIG):
        return None
    if not needs_png_backfill(repo.store, owner_id, file_id):
        with _LOCK:
            return _load_attr_doc(repo.store, owner_id)["by_file_id"].get(file_id)
    chunks = extract_png_text_chunks(raw_bytes)
    return backfill_attribution_from_png_chunks(
        repo,
        owner_id,
        file_id,
        chunks,
        mime=mime,
        drive_account_id=drive_account_id,
    )


def backfill_attributions_batch(
    repo,
    owner_id: str,
    items: list[dict[str, Any]],
    storage,
    *,
    max_scan: int = 300,
    force_rescan: bool = False,
    only_missing_covers: bool = False,
    drive_account_id: str | None = None,
    max_workers: int = 6,
) -> dict[str, Any]:
    """Scan historical Drive PNG outputs via HTTP Range requests to backfill attributions & empty workflow covers.

    `items` must be ordered newest-first so auto-assigned covers always pick each workflow's latest output.
    """
    from . import native_workflow_prefs

    bounded_max = max(1, min(int(max_scan), 1000))
    workers = max(1, min(int(max_workers), 8))

    with _backfill_lock_for(owner_id):
        lookup = native_workflow_prefs.build_workflow_lookup_index(repo, owner_id, drive_account_id)
        resolved_acc = lookup.get("drive_account_id") or drive_account_id
        missing_covers = native_workflow_prefs.list_active_workflows_without_cover(repo, owner_id, resolved_acc)

        with _LOCK:
            doc = _load_attr_doc(repo.store, owner_id)
            existing_by_fid = dict(doc["by_file_id"])

        png_items = [
            it
            for it in items
            if str(it.get("mime") or "").lower() == "image/png"
            and it.get("id")
            and bool(it.get("readable", True))
        ]

        # First pass: let any ALREADY-attributed newest outputs fill missing workflow covers (zero network).
        assigned_workflows: list[dict[str, str]] = []
        covered_now: set[str] = set()
        for it in png_items:
            fid = str(it["id"])
            rec = existing_by_fid.get(fid)
            if not isinstance(rec, dict):
                continue
            wkey = _clean_workflow_key(rec.get("workflow_key"))
            if not wkey or wkey in covered_now:
                continue
            if _maybe_auto_assign_cover(
                repo, owner_id, file_id=fid, mime="image/png", attr=rec, drive_account_id=resolved_acc
            ):
                covered_now.add(wkey)
                missing_covers.discard(wkey)
                assigned_workflows.append({
                    "workflow_key": wkey,
                    "workflow_title": str(
                        rec.get("workflow_title")
                        or (lookup.get("titles_by_key") or {}).get(wkey)
                        or wkey.split(":", 1)[-1]
                    ),
                    "file_id": fid,
                })

        to_scan: list[dict[str, Any]] = []
        skipped_already_scanned = 0
        for it in png_items:
            fid = str(it["id"])
            rec = existing_by_fid.get(fid)
            already = isinstance(rec, dict) and (bool(rec.get("workflow_key")) or bool(rec.get("png_scanned")))
            if already and not force_rescan:
                skipped_already_scanned += 1
                continue
            to_scan.append(it)

        if only_missing_covers and not missing_covers:
            return {
                "total_outputs": len(items),
                "png_candidates": len(png_items),
                "scanned": 0,
                "skipped_already_scanned": skipped_already_scanned,
                "matched": 0,
                "unmatched": 0,
                "errors": 0,
                "covers_assigned": len(assigned_workflows),
                "assigned_workflows": assigned_workflows,
                "remaining_without_cover": 0,
                "has_more": False,
            }

        batch_items = to_scan[:bounded_max]
        if not batch_items:
            return {
                "total_outputs": len(items),
                "png_candidates": len(png_items),
                "scanned": 0,
                "skipped_already_scanned": skipped_already_scanned,
                "matched": 0,
                "unmatched": 0,
                "errors": 0,
                "covers_assigned": len(assigned_workflows),
                "assigned_workflows": assigned_workflows,
                "remaining_without_cover": len(missing_covers),
                "has_more": False,
            }

        token = storage.google.access_token("drive")
        base_url = storage.base_url

        def _probe_encrypted_png(target_storage, it: dict[str, Any]) -> dict[str, str]:
            from . import native_outputs as _native_outputs

            scope = _native_outputs.scope_for_output(
                owner_id,
                it.get("account_id") or resolved_acc or getattr(target_storage, "account_id", None),
            )
            remote_meta = _native_outputs.remote_meta_from_output_item(it)
            sniffer = StreamingPngTextSniffer()
            with _native_outputs._get_encrypted_reader().open_decrypted_stream(
                target_storage,
                scope,
                remote_meta,
                range_header=None,
                expected_category="output",
                use_cache=True,
                verify_version=True,
            ) as dec_stream:
                for piece in dec_stream.iter_bytes():
                    sniffer.feed(piece)
                    if sniffer.done:
                        break
            return dict(sniffer.chunks) if sniffer.saw_signature else {}

        def _probe_one(it: dict[str, Any]) -> tuple[str, dict[str, str] | None, str | None]:
            fid = str(it["id"])
            fsize = int(it.get("size") or 0)
            try:
                if it.get("encrypted"):
                    chunks = _probe_encrypted_png(storage, it)
                else:
                    chunks = fetch_png_metadata_chunks_via_range(
                        storage, fid, file_size=fsize, token=token,
                    )
                return fid, chunks, None
            except Exception as exc:  # noqa: BLE001
                return fid, None, str(exc)[:160]

        use_shared_storage_client = not isinstance(storage.client, httpx.Client)
        chunk_size = 24 if only_missing_covers else len(batch_items)
        scanned = 0
        matched_count = 0
        unmatched_count = 0
        error_count = 0
        processed_count = 0

        class _WorkerStorageProxy:
            def __init__(self, client: httpx.Client) -> None:
                self.client = client
                self.base_url = base_url
                self.google = storage.google

        pool_client: httpx.Client | None = None
        if not use_shared_storage_client and workers > 1:
            from ..net_proxy import httpx_proxy_kwargs

            limits = httpx.Limits(max_connections=workers + 4, max_keepalive_connections=workers + 2)
            pool_client = httpx.Client(
                timeout=httpx.Timeout(connect=15.0, read=25.0, write=15.0, pool=15.0),
                limits=limits,
                follow_redirects=False,
                **httpx_proxy_kwargs("google", target_url=base_url, trust_env=False),
            )

        try:
            proxy_storage = _WorkerStorageProxy(pool_client) if pool_client is not None else None

            def _probe_pooled(it: dict[str, Any]) -> tuple[str, dict[str, str] | None, str | None]:
                fid = str(it["id"])
                fsize = int(it.get("size") or 0)
                try:
                    if it.get("encrypted"):
                        chunks = _probe_encrypted_png(proxy_storage, it)
                    else:
                        chunks = fetch_png_metadata_chunks_via_range(
                            proxy_storage, fid, file_size=fsize, token=token,
                        )
                    return fid, chunks, None
                except Exception as exc:  # noqa: BLE001
                    return fid, None, str(exc)[:160]

            for offset in range(0, len(batch_items), chunk_size):
                chunk_items = batch_items[offset : offset + chunk_size]
                probe_results: dict[str, tuple[dict[str, str] | None, str | None]] = {}
                if proxy_storage is None:
                    for it in chunk_items:
                        fid, chunks, err = _probe_one(it)
                        probe_results[fid] = (chunks, err)
                else:
                    with ThreadPoolExecutor(max_workers=workers) as executor:
                        futures = [executor.submit(_probe_pooled, it) for it in chunk_items]
                        for fut in as_completed(futures):
                            fid, chunks, err = fut.result()
                            probe_results[fid] = (chunks, err)

                now = round(time.time(), 3)
                new_records: dict[str, dict[str, Any]] = {}
                ordered_matched: list[tuple[str, dict[str, Any]]] = []

                # Process in original newest-first order so newest output wins cover assignment!
                for it in chunk_items:
                    fid = str(it["id"])
                    chunks, err = probe_results.get(fid, (None, "missing"))
                    if err is not None or chunks is None:
                        error_count += 1
                        continue
                    scanned += 1
                    matched = match_attribution_from_png_chunks(chunks, lookup)
                    if matched:
                        rec = {
                            **matched,
                            "recorded_at": now,
                            "png_scanned": True,
                        }
                        matched_count += 1
                        ordered_matched.append((fid, rec))
                    else:
                        rec = {
                            "workflow_key": None,
                            "workflow_title": None,
                            "origin": None,
                            "api_key_name": None,
                            "recorded_at": now,
                            "png_scanned": True,
                        }
                        unmatched_count += 1
                    new_records[fid] = rec

                processed_count += len(chunk_items)

                if new_records:
                    with _LOCK:
                        doc = _load_attr_doc(repo.store, owner_id)
                        by_fid = doc["by_file_id"]
                        for fid, rec in new_records.items():
                            cur = by_fid.get(fid)
                            if not force_rescan and isinstance(cur, dict) and cur.get("workflow_key"):
                                continue
                            by_fid[fid] = rec
                        _save_attr_doc(repo.store, owner_id, doc)

                for fid, rec in ordered_matched:
                    wkey = _clean_workflow_key(rec.get("workflow_key"))
                    if not wkey or wkey in covered_now:
                        continue
                    if _maybe_auto_assign_cover(
                        repo, owner_id, file_id=fid, mime="image/png", attr=rec, drive_account_id=resolved_acc
                    ):
                        covered_now.add(wkey)
                        missing_covers.discard(wkey)
                        assigned_workflows.append({
                            "workflow_key": wkey,
                            "workflow_title": str(
                                rec.get("workflow_title")
                                or (lookup.get("titles_by_key") or {}).get(wkey)
                                or wkey.split(":", 1)[-1]
                            ),
                            "file_id": fid,
                        })

                if only_missing_covers and not missing_covers:
                    break
        finally:
            if pool_client is not None:
                pool_client.close()

        effective_has_more = (
            False
            if (only_missing_covers and not missing_covers)
            else (len(to_scan) > processed_count)
        )

        return {
            "total_outputs": len(items),
            "png_candidates": len(png_items),
            "scanned": scanned,
            "skipped_already_scanned": skipped_already_scanned,
            "matched": matched_count,
            "unmatched": unmatched_count,
            "errors": error_count,
            "covers_assigned": len(assigned_workflows),
            "assigned_workflows": assigned_workflows,
            "remaining_without_cover": len(missing_covers),
            "has_more": effective_has_more,
        }
