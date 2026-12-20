"""Pure path validation, plugin matching, manifest parsing, and dependency extraction
for Native ComfyUI offline workspace management.

No Google Drive, database, lock, or FastAPI dependencies: relies only on the Python
standard library, lightweight ``app.errors.APIError``, ``drive_crypto`` relpath checks,
and ``node_persistence.digest``.
"""
from __future__ import annotations

import posixpath
import re
import unicodedata
from datetime import datetime
from typing import Any

from app.errors import APIError

from . import drive_crypto
from .node_persistence import digest

DEFAULT_KEEP_HISTORY = 5
MAX_HISTORY_ENTRIES = 20
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

BUILTIN_VIRTUAL_NODES = frozenset(
    {
        "Note",
        "MarkdownNote",
        "Reroute",
        "PrimitiveNode",
        "PrimitiveString",
        "PrimitiveInt",
        "PrimitiveFloat",
        "PrimitiveBoolean",
        "GraphInput",
        "GraphOutput",
    }
)
BUILTIN_CNR_IDS = frozenset({"comfy-core"})

SOURCE_TO_CATEGORY: dict[str, str] = {
    "comfy": "workflow",
    "archived": "archived",
    "warmup": "warmup",
}
RESERVED_WORKFLOW_ROOT_SEGMENTS = frozenset({"_enc", "_enc_workflows", "_migration_staging"})


def int_or_zero(value: Any) -> int:
    if value is None or isinstance(value, bool):
        return 0
    try:
        parsed = int(value)
        return parsed if parsed >= 0 else 0
    except (TypeError, ValueError):
        return 0


def iso_to_epoch(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        return datetime.fromisoformat(raw).timestamp()
    except ValueError:
        return None


def validate_workflow_relpath(raw: Any, *, source: str | None = None) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise APIError("WORKSPACE_INVALID_PATH", "工作流路径无效", 422)
    cleaned = raw.strip()
    if (
        cleaned.startswith("/")
        or cleaned.endswith("/")
        or "\\" in cleaned
        or ":" in cleaned
        or any(ord(c) < 32 or ord(c) == 127 or unicodedata.category(c) == "Cc" for c in cleaned)
    ):
        raise APIError("WORKSPACE_INVALID_PATH", "工作流路径无效", 422)
    norm = posixpath.normpath(cleaned)
    parts = norm.split("/")
    if (
        len(norm) > 255
        or norm in {".", ".."}
        or norm.startswith("../")
        or any(
            not p
            or p in {".", ".."}
            or p.startswith(".")
            or len(p) > 200
            or len(p.encode("utf-8")) > 255
            for p in parts
        )
    ):
        raise APIError("WORKSPACE_INVALID_PATH", "工作流路径无效", 422)
    if parts[0] in RESERVED_WORKFLOW_ROOT_SEGMENTS:
        raise APIError(
            "WORKSPACE_RESERVED_PATH",
            f"工作流路径不得占用受管加密保留目录：{parts[0]}",
            422,
        )
    if not norm.lower().endswith(".json"):
        raise APIError("WORKSPACE_INVALID_PATH", "仅支持 .json 工作流文件", 422)
    if source is not None and source in SOURCE_TO_CATEGORY:
        try:
            drive_crypto.validate_relpath(SOURCE_TO_CATEGORY[source], norm)
        except drive_crypto.FormatError as exc:
            raise APIError("WORKSPACE_INVALID_PATH", f"工作流路径无效：{exc}", 422) from exc
    return norm


def validate_plugin_path(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise APIError("WORKSPACE_INVALID_PLUGIN", "插件名称无效", 422)
    cleaned = raw.strip()
    if (
        cleaned.startswith("/")
        or "\\" in cleaned
        or ":" in cleaned
        or any(ord(c) < 32 or ord(c) == 127 for c in cleaned)
    ):
        raise APIError("WORKSPACE_INVALID_PLUGIN", "插件名称无效", 422)
    norm = posixpath.normpath(cleaned)
    parts = norm.split("/")
    if (
        len(norm) > 255
        or norm in {".", ".."}
        or norm.startswith("../")
        or len(parts) > 2
        or any(not p or p in {".", ".."} or len(p) > 200 for p in parts)
    ):
        raise APIError("WORKSPACE_INVALID_PLUGIN", "插件名称无效", 422)
    return norm


def normalize_alnum(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def strip_plugin_decorators(path: str) -> str:
    base = path
    if base.startswith(".disabled/"):
        base = base[len(".disabled/") :]
    elif base.startswith("disabled/"):
        base = base[len("disabled/") :]
    if base.endswith(".disabled"):
        base = base[: -len(".disabled")]
    if base.endswith(".py"):
        base = base[:-3]
    return base


def build_plugin_lookup(plugin_paths: list[str]) -> dict[str, str]:
    """Map normalized cnr_id/aux_id variants to exact installed/disabled plugin paths."""
    lookup: dict[str, str] = {}
    for p in plugin_paths:
        core = strip_plugin_decorators(p)
        variants = {
            p.lower(),
            core.lower(),
            normalize_alnum(core),
        }
        compact = normalize_alnum(core)
        if compact.startswith("comfyui") and len(compact) > 7:
            variants.add(compact[7:])
        for v in variants:
            if v and v not in lookup:
                lookup[v] = p
    return lookup


def match_plugin_by_meta(cnr_id: Any, aux_id: Any, lookup: dict[str, str]) -> str | None:
    candidates: list[str] = []
    if isinstance(cnr_id, str) and cnr_id.strip() and cnr_id.strip() not in BUILTIN_CNR_IDS:
        candidates.append(cnr_id.strip())
    if isinstance(aux_id, str) and aux_id.strip():
        raw = aux_id.strip()
        candidates.append(raw)
        if "/" in raw:
            candidates.append(raw.rsplit("/", 1)[-1])
    for cand in candidates:
        low = cand.lower()
        if low in lookup:
            return lookup[low]
        compact = normalize_alnum(cand)
        if compact in lookup:
            return lookup[compact]
        if compact.startswith("comfyui") and compact[7:] in lookup:
            return lookup[compact[7:]]
    return None


def extract_workflow_dependencies(
    workflow: Any,
    *,
    telemetry_node_map: dict[str, str],
    plugin_lookup: dict[str, str],
    known_plugins: set[str],
) -> dict[str, Any]:
    """Extract custom node plugin dependencies from UI graph JSON (incl. subgraphs) or API prompt JSON."""
    if not isinstance(workflow, dict):
        return {"node_count": 0, "plugins": [], "plugin_nodes": {}, "unresolved_nodes": []}

    raw_nodes: list[tuple[str, int, Any, Any]] = []
    subgraph_ids: set[str] = set()

    def _collect_graph(graph: dict[str, Any], depth: int = 0) -> None:
        if depth > 64:
            return
        defs = graph.get("definitions")
        if isinstance(defs, dict):
            subgraphs = defs.get("subgraphs")
            if isinstance(subgraphs, list):
                for sg in subgraphs:
                    if isinstance(sg, dict):
                        sg_id = sg.get("id")
                        if isinstance(sg_id, str) and sg_id:
                            subgraph_ids.add(sg_id)
                        _collect_graph(sg, depth + 1)
        nodes = graph.get("nodes")
        if isinstance(nodes, list):
            for node in nodes:
                if not isinstance(node, dict):
                    continue
                ntype = node.get("type")
                if not isinstance(ntype, str) or not ntype:
                    continue
                props = node.get("properties") if isinstance(node.get("properties"), dict) else {}
                mode = node.get("mode", 0)
                mode_int = mode if isinstance(mode, int) and not isinstance(mode, bool) else 0
                raw_nodes.append((ntype, mode_int, props.get("cnr_id"), props.get("aux_id")))

    if isinstance(workflow.get("nodes"), list):
        _collect_graph(workflow)
    else:
        for item in workflow.values():
            if isinstance(item, dict) and isinstance(item.get("class_type"), str) and item["class_type"]:
                raw_nodes.append((item["class_type"], 0, None, None))

    plugin_nodes: dict[str, set[str]] = {}
    unresolved_seen: set[tuple[str, str, str]] = set()
    unresolved_nodes: list[dict[str, Any]] = []
    counted_nodes = 0

    for ntype, _mode, cnr_id, aux_id in raw_nodes:
        if ntype in subgraph_ids:
            continue
        counted_nodes += 1
        if ntype in BUILTIN_VIRTUAL_NODES:
            continue

        # Tier 1: exact runtime node_map from telemetry
        mapped = telemetry_node_map.get(ntype)
        if mapped:
            target = mapped if mapped in known_plugins else plugin_lookup.get(normalize_alnum(strip_plugin_decorators(mapped)))
            if target:
                plugin_nodes.setdefault(target, set()).add(ntype)
                continue

        # Tier 2: static properties cnr_id / aux_id (catches frontend virtual nodes like KJNodes GetNode/SetNode & day-1 fallback)
        meta_match = match_plugin_by_meta(cnr_id, aux_id, plugin_lookup)
        if meta_match:
            plugin_nodes.setdefault(meta_match, set()).add(ntype)
            continue

        # Ignore explicit built-in core nodes
        if isinstance(cnr_id, str) and cnr_id in BUILTIN_CNR_IDS and not aux_id:
            continue

        # Tier 3: explicitly tagged third-party node not matched to any installed/disabled plugin
        has_third_party_hint = bool(
            (isinstance(cnr_id, str) and cnr_id.strip() and cnr_id.strip() not in BUILTIN_CNR_IDS)
            or (isinstance(aux_id, str) and aux_id.strip())
        )
        if has_third_party_hint:
            key = (ntype, str(cnr_id or ""), str(aux_id or ""))
            if key not in unresolved_seen:
                unresolved_seen.add(key)
                unresolved_nodes.append(
                    {
                        "type": ntype,
                        "cnr_id": cnr_id if isinstance(cnr_id, str) else None,
                        "aux_id": aux_id if isinstance(aux_id, str) else None,
                    }
                )

    unresolved_nodes.sort(key=lambda item: item["type"])
    return {
        "node_count": counted_nodes,
        "plugins": sorted(plugin_nodes),
        "plugin_nodes": {k: sorted(v) for k, v in sorted(plugin_nodes.items())},
        "unresolved_nodes": unresolved_nodes,
    }


def strip_manifest_plugin_entry(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep only canonical node_persistence manifest plugin fields."""
    entry = dict(raw)
    for extra_key in ("disabled_at", "disabled_reason", "source_generation", "origin"):
        entry.pop(extra_key, None)
    return entry


def validate_manifest_doc(doc: Any, *, label: str = "manifest") -> dict[str, Any]:
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("plugins"), list):
        raise APIError("WORKSPACE_MANIFEST_INVALID", f"Drive 插件清单（{label}）格式无效", 502)
    expected = digest(doc["plugins"])
    if doc.get("generation") != expected:
        raise APIError("WORKSPACE_MANIFEST_INVALID", f"Drive 插件清单（{label}）校验和不一致", 502)
    return doc


def parse_disabled_doc(doc: Any) -> list[dict[str, Any]]:
    if not isinstance(doc, dict) or doc.get("schema") != 1 or not isinstance(doc.get("plugins"), list):
        return []
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in doc["plugins"]:
        if not isinstance(item, dict):
            continue
        entry = item.get("entry")
        if not isinstance(entry, dict):
            continue
        path = entry.get("path")
        archive = entry.get("archive")
        if not isinstance(path, str) or not path or not isinstance(archive, str) or not HEX64_RE.fullmatch(archive):
            continue
        if path in seen:
            continue
        seen.add(path)
        out.append(
            {
                "entry": strip_manifest_plugin_entry(entry),
                "disabled_at": iso_to_epoch(item.get("disabled_at")),
                "source_generation": item.get("source_generation") if isinstance(item.get("source_generation"), str) else None,
                "origin": item.get("origin") if isinstance(item.get("origin"), str) else "studio_offline",
            }
        )
    out.sort(key=lambda row: row["entry"]["path"])
    return out


def disabled_entries_digest(entries: list[dict[str, Any]]) -> str:
    canonical = sorted(entries, key=lambda row: str((row.get("entry") or {}).get("path") or ""))
    return digest(canonical)


def compute_orphan_objects(
    bundle: dict[str, Any],
    *,
    keep_history: int = DEFAULT_KEEP_HISTORY,
) -> dict[str, Any]:
    keep = max(1, min(int(keep_history), MAX_HISTORY_ENTRIES))
    protected: set[str] = set()
    for manifest in (bundle.get("head"), bundle.get("pending"), bundle.get("effective")):
        if isinstance(manifest, dict):
            for p in manifest.get("plugins") or []:
                if isinstance(p, dict) and isinstance(p.get("archive"), str):
                    protected.add(p["archive"])
    for d in bundle.get("disabled") or []:
        arch = (d.get("entry") or {}).get("archive")
        if isinstance(arch, str):
            protected.add(arch)
    for h in (bundle.get("history") or [])[:keep]:
        for p in h.get("plugins") or []:
            if isinstance(p, dict) and isinstance(p.get("archive"), str):
                protected.add(p["archive"])

    objects_map: dict[str, dict[str, Any]] = bundle.get("objects") or {}
    orphan_items = []
    protected_bytes = 0
    for sha, meta in sorted(objects_map.items()):
        if sha in protected:
            protected_bytes += meta["size_bytes"]
        else:
            orphan_items.append(
                {
                    "id": meta["id"],
                    "sha256": sha,
                    "name": meta["name"],
                    "size_bytes": meta["size_bytes"],
                    "modified_at": meta["modified_at"],
                    "duplicate_ids": meta.get("duplicate_ids") or [],
                }
            )
    orphan_items.sort(key=lambda item: item["size_bytes"], reverse=True)
    return {
        "keep_history": keep,
        "total_objects_count": len(objects_map),
        "total_objects_bytes": sum(m["size_bytes"] for m in objects_map.values()),
        "protected_count": len(objects_map) - len(orphan_items),
        "protected_bytes": protected_bytes,
        "orphan_count": len(orphan_items),
        "orphan_bytes": sum(item["size_bytes"] for item in orphan_items),
        "items": orphan_items,
    }
