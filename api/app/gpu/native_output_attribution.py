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
from typing import Any

log = logging.getLogger(__name__)

ATTRIBUTION_SCHEMA = 1
ATTRIBUTION_KIND = "native_output_attribution"
PENDING_KIND = "native_output_pending_prompts"

VALID_ORIGINS = frozenset({"create", "canvas", "external"})
AUTO_COVER_ORIGINS = frozenset({"create", "canvas"})

MAX_FILE_ATTRIBUTIONS = 5000
MAX_RELPATH_ATTRIBUTIONS = 2000
MAX_PENDING_PROMPTS = 400
_PNG_SIG = b"\x89PNG\r\n\x1a\n"

_LOCK = threading.Lock()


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
    return f"{src}:{path.strip()}"


def _clean_text(raw: Any, max_len: int = 120) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    return cleaned[:max_len] if cleaned else None


def _load_attr_doc(store, owner_id: str) -> dict[str, Any]:
    row = store.get("settings", _attr_key(owner_id), owner_id) or {}
    by_file_id = row.get("by_file_id") if isinstance(row.get("by_file_id"), dict) else {}
    by_relpath = row.get("by_relpath") if isinstance(row.get("by_relpath"), dict) else {}
    return {
        "schema": ATTRIBUTION_SCHEMA,
        "kind": ATTRIBUTION_KIND,
        "by_file_id": dict(by_file_id),
        "by_relpath": dict(by_relpath),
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
    payload = {
        "schema": ATTRIBUTION_SCHEMA,
        "kind": ATTRIBUTION_KIND,
        "updated_at": round(time.time(), 3),
        "by_file_id": by_fid,
        "by_relpath": by_rel,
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
) -> None:
    """Record pending attribution for a submitted ComfyUI `prompt_id`."""
    pid = str(prompt_id or "").strip()
    if not pid:
        return
    rec = {
        "workflow_key": _clean_workflow_key(workflow_key),
        "workflow_title": _clean_text(workflow_title, 120),
        "origin": _clean_origin(origin, "create"),
        "api_key_name": _clean_text(api_key_name, 80),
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
            now = round(time.time(), 3)
            count = 0
            for rel in relpaths:
                by_rel[rel] = {
                    "workflow_key": _clean_workflow_key(pending.get("workflow_key")),
                    "workflow_title": _clean_text(pending.get("workflow_title"), 120),
                    "origin": _clean_origin(pending.get("origin"), "create"),
                    "api_key_name": _clean_text(pending.get("api_key_name"), 80),
                    "recorded_at": now,
                }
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
) -> None:
    norm = str(relpath or "").strip().replace("\\", "/").lstrip("/")
    if not norm:
        return
    try:
        with _LOCK:
            doc = _load_attr_doc(store, owner_id)
            doc["by_relpath"][norm] = {
                "workflow_key": _clean_workflow_key(workflow_key),
                "workflow_title": _clean_text(workflow_title, 120),
                "origin": _clean_origin(origin, "create"),
                "api_key_name": _clean_text(api_key_name, 80),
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


def bind_and_resolve_attributions(
    repo,
    owner_id: str,
    items: list[dict[str, Any]],
    *,
    drive_account_id: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Resolve output attributions for Drive items, promote matched relpaths to file_id, and auto-assign empty covers."""
    from . import native_workflow_prefs

    promoted_for_cover: list[tuple[str, str, dict[str, Any]]] = []
    resolved: dict[str, dict[str, Any]] = {}

    with _LOCK:
        doc = _load_attr_doc(repo.store, owner_id)
        by_fid = doc["by_file_id"]
        by_rel = doc["by_relpath"]
        dirty = False
        for item in items:
            fid = str(item.get("id") or "")
            if not fid:
                continue
            existing = by_fid.get(fid)
            if isinstance(existing, dict) and (existing.get("workflow_key") or existing.get("origin")):
                resolved[fid] = dict(existing)
                continue
            rel = normalize_output_relpath(item.get("subfolder"), item.get("filename"))
            rel_hit = by_rel.get(rel) if rel else None
            if isinstance(rel_hit, dict):
                bound_rec = {**rel_hit, "recorded_at": rel_hit.get("recorded_at") or round(time.time(), 3)}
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


def extract_png_text_chunks(raw_bytes: bytes) -> dict[str, str]:
    """Read PNG tEXt / zTXt / iTXt metadata chunks without full image decoding."""
    if not raw_bytes or len(raw_bytes) < 24 or not raw_bytes.startswith(_PNG_SIG):
        return {}
    chunks: dict[str, str] = {}
    pos = 8
    total = len(raw_bytes)
    while pos + 12 <= total:
        length = struct.unpack(">I", raw_bytes[pos : pos + 4])[0]
        ctype = raw_bytes[pos + 4 : pos + 8]
        data_start = pos + 8
        data_end = data_start + length
        if data_end + 4 > total:
            break
        if ctype == b"IEND":
            break
        if ctype in (b"tEXt", b"zTXt", b"iTXt") and length <= 4 * 1024 * 1024:
            data = raw_bytes[data_start:data_end]
            try:
                if ctype == b"tEXt":
                    sep = data.find(b"\x00")
                    if sep > 0:
                        k = data[:sep].decode("latin-1", errors="ignore")
                        v = data[sep + 1 :].decode("utf-8", errors="replace")
                        chunks[k] = v
                elif ctype == b"zTXt":
                    sep = data.find(b"\x00")
                    if sep > 0 and sep + 2 <= len(data) and data[sep + 1] == 0:
                        k = data[:sep].decode("latin-1", errors="ignore")
                        v = zlib.decompress(data[sep + 2 :]).decode("utf-8", errors="replace")
                        chunks[k] = v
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
                                    text_bytes = zlib.decompress(text_bytes)
                                chunks[k] = text_bytes.decode("utf-8", errors="replace")
            except Exception:
                pass
        pos = data_end + 4
    return chunks


def match_attribution_from_png_bytes(
    raw_bytes: bytes,
    lookup_index: dict[str, Any],
) -> dict[str, Any] | None:
    """Infer source workflow attribution from a PNG file's ComfyUI / Studio metadata chunks."""
    chunks = extract_png_text_chunks(raw_bytes)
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
    with _LOCK:
        doc = _load_attr_doc(repo.store, owner_id)
        existing = doc["by_file_id"].get(file_id)
        if isinstance(existing, dict) and (existing.get("workflow_key") or existing.get("png_scanned")):
            return existing

    from . import native_workflow_prefs

    lookup = native_workflow_prefs.build_workflow_lookup_index(repo, owner_id, drive_account_id)
    matched = match_attribution_from_png_bytes(raw_bytes, lookup)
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
            drive_account_id=lookup.get("drive_account_id") or drive_account_id,
        )
    return record
