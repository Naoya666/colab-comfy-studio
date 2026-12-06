"""Reference images: a parameter of type "image" carries an asset id; the file ships inside the job snapshot."""

from __future__ import annotations

import base64
import hashlib
import io
from contextlib import ExitStack, contextmanager

from PIL import Image

from ..common import APIError

# Inline files travel base64-twice inside the one execute_code string; a 0.9 MB PNG made Colab answer
# "service unavailable", a 100 KB JPEG worked. Compressed reference images stay under 400 KB inline,
# while lossless original images above that threshold are chunk-staged before worker bootstrap.
MAX_TOTAL_BYTES = 400 * 1024
MAX_ORIGINAL_BYTES = 20 * 1024 * 1024
MAX_TOTAL_ORIGINAL_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_EDGE = 1088

_MIME_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}


def should_preserve_original(spec: dict, override: bool | None = None) -> bool:
    """Resolve whether an image parameter should preserve lossless original bytes."""
    if override is not None:
        return bool(override)
    if "preserve_original" in spec:
        return bool(spec["preserve_original"])
    return False


def staged_input_files(snapshot):
    files = snapshot.get("input_files") if isinstance(snapshot, dict) else None
    if isinstance(files, list):
        yield from (item for item in files if isinstance(item, dict) and item.get("transport") == "staged")


@contextmanager
def lock_staged_input_assets(store, owner_id, snapshots):
    """Keep staged sources available from the final validation through job insertion."""
    from ..storage import asset_mutation_lock, asset_path

    expected = {}
    for snapshot in snapshots:
        for item in staged_input_files(snapshot):
            identity = (item["size"], item["sha256"])
            if expected.setdefault(item["asset_id"], identity) != identity:
                raise APIError("IMAGE_INPUT_UNAVAILABLE", "原图在提交期间发生变化，请重新选择", 409)

    with ExitStack() as locks:
        for asset_id in sorted(expected):
            locks.enter_context(asset_mutation_lock(owner_id, asset_id))
            asset = store.get("assets", asset_id, owner_id)
            try:
                if asset and not asset.get("local_offloaded"):
                    path = asset_path(asset)
                    size, sha256 = expected[asset_id]
                    if path.stat().st_size == size:
                        with path.open("rb") as source:
                            if hashlib.file_digest(source, "sha256").hexdigest() == sha256:
                                continue
            except OSError:
                pass
            raise APIError("IMAGE_INPUT_UNAVAILABLE", "原图已删除、清理或发生变化，请重新选择", 409)
        yield


def active_staged_input_assets(repo, owner_id, asset_ids):
    """Find requested assets still needed by jobs that may start or retry an upload."""
    from .scheduler_watchdog import TERMINAL_STATES

    candidates = set(asset_ids)
    return {
        item["asset_id"]
        for job in repo.list_by_states("jobs", TERMINAL_STATES, owner_id, exclude=True)
        for item in staged_input_files(job.get("snapshot"))
        if item.get("asset_id") in candidates
    }


def _jpeg(data: bytes, max_edge: int) -> bytes:
    image = Image.open(io.BytesIO(data)).convert("RGB")
    image.thumbnail((max_edge, max_edge), Image.LANCZOS)
    out = io.BytesIO()
    image.save(out, "JPEG", quality=85, optimize=True)
    return out.getvalue()


def resolve_input_images(
    own_asset,
    project_id: str,
    manifest: dict,
    params: dict,
    *,
    preserve_original: bool | None = None,
) -> tuple[dict, list[dict]]:
    """Swap asset ids for the file names ComfyUI will see; return (params, files to ship)."""
    from ..storage import asset_path

    resolved = dict(params)
    compressed_entries: list[dict] = []
    original_entries: list[dict] = []

    for name, spec in (manifest.get("parameters") or {}).items():
        if not isinstance(spec, dict) or spec.get("type") != "image" or params.get(name) in (None, ""):
            continue
        asset = own_asset(params[name])
        mime = asset.get("mime")
        if mime not in _MIME_EXT:
            raise APIError("VALIDATION_ERROR", f"参数 {name} 只接受 PNG/JPEG/WebP 图片")
        try:
            raw = asset_path(asset).read_bytes()
        except FileNotFoundError as exc:
            raise APIError("IMAGE_INPUT_UNAVAILABLE", f"参数 {name} 的原图已删除或清理，请重新选择", 409) from exc
        if should_preserve_original(spec, preserve_original):
            if not raw or len(raw) > MAX_ORIGINAL_BYTES:
                raise APIError(
                    "VALIDATION_ERROR",
                    f"参数 {name} 原图为空或超过 20MB 上限，请关闭「原图直传」或先缩小图片",
                )
            ext = _MIME_EXT[mime]
            filename = f"input_{name}{ext}"
            resolved[name] = filename
            original_entries.append({
                "filename": filename,
                "raw": raw,
                "asset_id": asset["id"],
                "size": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "mime": mime,
            })
        else:
            filename = f"input_{name}.jpg"
            resolved[name] = filename
            compressed_entries.append({
                "filename": filename,
                "content": _jpeg(raw, spec.get("max_edge", DEFAULT_MAX_EDGE)),
            })

    compressed_total = sum(len(item["content"]) for item in compressed_entries)
    if compressed_total > MAX_TOTAL_BYTES:
        raise APIError("VALIDATION_ERROR", "参考图压缩后仍超过 400KB（随启动代码发送的上限），请少选几张或换小图")

    original_total = sum(item["size"] for item in original_entries)
    if original_total > MAX_TOTAL_ORIGINAL_BYTES:
        raise APIError("VALIDATION_ERROR", "原图总大小超过 64MB 上限，请减少图片数量或关闭「原图直传」")

    files: list[dict] = []
    inline_budget = MAX_TOTAL_BYTES - compressed_total
    for item in compressed_entries:
        files.append({
            "filename": item["filename"],
            "content_b64": base64.b64encode(item["content"]).decode("ascii"),
        })

    stage_originals = original_total > inline_budget
    for item in original_entries:
        if stage_originals:
            files.append({
                "filename": item["filename"],
                "transport": "staged",
                "asset_id": item["asset_id"],
                "size": item["size"],
                "sha256": item["sha256"],
                "mime": item["mime"],
                "original": True,
            })
        else:
            files.append({
                "filename": item["filename"],
                "content_b64": base64.b64encode(item["raw"]).decode("ascii"),
                "size": item["size"],
                "sha256": item["sha256"],
                "mime": item["mime"],
                "original": True,
            })

    return resolved, files
