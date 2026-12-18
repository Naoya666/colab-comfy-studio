"""Local model preparation in the ComfyUI process. All file and network I/O runs off its event loop."""
from __future__ import annotations

import asyncio
import errno
import fcntl
import hashlib
import hmac
import json
import logging
import math
import os
import re
import shutil
import sys
import threading
import time
import unicodedata
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import parse_qsl, quote, urlencode, urlsplit

import httpx

try:
    from . import model_dependencies as deps
    from . import runtime_worker as studio_worker
    from .model_sources import (
        SHA,
        ModelError,
        SourceHTTP,
        filename,
        https_url,
        is_controlled_upscale_extension,
        relative_path,
        validate_controlled_upscale_source,
        validate_weight_file,
    )
    from .native_drive_scope import DEFAULT_NATIVE_DRIVE_SUBDIR
    from .native_drive_scope import is_models_readonly as _scope_is_models_readonly
    from .native_drive_scope import native_drive_subdir as _scope_native_drive_subdir
except ImportError:  # The bootstrap ships standalone modules to Colab.
    import model_dependencies as deps
    import runtime_worker as studio_worker
    from model_sources import (
        SHA,
        ModelError,
        SourceHTTP,
        filename,
        https_url,
        is_controlled_upscale_extension,
        relative_path,
        validate_controlled_upscale_source,
        validate_weight_file,
    )
    DEFAULT_NATIVE_DRIVE_SUBDIR = "native-comfy"
    _NATIVE_SUBDIR_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
    _RESERVED_SUBDIRS = frozenset({"models", "datasets", "training-runs"})

    def _scope_native_drive_subdir(override: str | None = None) -> str:
        raw = os.environ.get("NATIVE_DRIVE_SUBDIR") if override is None else override
        if raw is None or (isinstance(raw, str) and not raw.strip()):
            return DEFAULT_NATIVE_DRIVE_SUBDIR
        cleaned = str(raw).strip()
        if not _NATIVE_SUBDIR_RE.fullmatch(cleaned) or ".." in cleaned or cleaned.lower() in _RESERVED_SUBDIRS:
            raise ValueError(f"Invalid NATIVE_DRIVE_SUBDIR: {raw!r}")
        return cleaned

    def _scope_is_models_readonly(subdir: str | None = None) -> bool:
        return _scope_native_drive_subdir(subdir) != DEFAULT_NATIVE_DRIVE_SUBDIR

RESERVE = 5 * 1024**3
DEFAULT_LOCAL_AUTO_CLEANUP = True
DEFAULT_LOCAL_MIN_FREE_GB = 20
MIN_LOCAL_FREE_GB = 5
MAX_LOCAL_FREE_GB = 500
CHUNK = 1024**2
RANGE_CHUNK = 2 * 1024**2
HASH_CHUNK = 8 * 1024**2
DOWNLOAD_MODE_RANGE6 = "range6"
DOWNLOAD_MODE_SINGLE = "single"
DEFAULT_DOWNLOAD_MODE = DOWNLOAD_MODE_RANGE6
DEFAULT_DOWNLOAD_CONCURRENCY = 6
MIN_DOWNLOAD_CONCURRENCY = 1
MAX_DOWNLOAD_CONCURRENCY = 8
DEFAULT_DOWNLOAD_SEGMENT_MB = 32
MIN_DOWNLOAD_SEGMENT_MB = 4
MAX_DOWNLOAD_SEGMENT_MB = 128
DEFAULT_DOWNLOAD_MIN_PARALLEL_MB = 32
MIN_DOWNLOAD_MIN_PARALLEL_MB = 1
MAX_DOWNLOAD_MIN_PARALLEL_MB = 1024
_RETRYABLE_RANGE_STATUSES = frozenset({429, 500, 502, 503, 504})
_RANGE_UNSUPPORTED_STATUSES = frozenset({200, 405, 416, 501})
_HF_SAFE_CACHE_SUBDIRS = ("hub", "xet", "assets", "diffusers", "transformers")
MAX_WORKFLOW_FILE_BYTES = 16 * 1024**2
MAX_WORKFLOW_LIST_ITEMS = 500
WORKFLOW_SOURCES = {
    "comfy": ("workspace", "native-comfy", "user", "default", "workflows"),
    "warmup": ("workspace", "native-comfy", "warmup"),
}
_RESERVED_WORKFLOW_ROOT_SEGMENTS = frozenset({"_enc", "_enc_workflows"})
MD5 = re.compile(r"[0-9a-fA-F]{32}")
FILE_ID = re.compile(r"[A-Za-z0-9_-]{1,200}")
RANGE = re.compile(r"bytes (\d+)-(\d+)/(\d+)")
ALIASES = {"unet": "diffusion_models", "clip": "text_encoders", "t2i_adapter": "controlnet"}
_SEEDVR2_EXTENSIONS = frozenset({".safetensors", ".gguf"})
DOWNLOAD_PRIORITY_DRIVE_FIRST = "drive_first"
DOWNLOAD_PRIORITY_EXTERNAL_FIRST = "external_first"
_VALID_DOWNLOAD_PRIORITIES = frozenset({DOWNLOAD_PRIORITY_DRIVE_FIRST, DOWNLOAD_PRIORITY_EXTERNAL_FIRST})
LOG = logging.getLogger("studio-native.models")


def _normalize_download_priority(value):
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in _VALID_DOWNLOAD_PRIORITIES:
            return cleaned
    return DOWNLOAD_PRIORITY_DRIVE_FIRST


def _parse_bool(value, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    return default


def _parse_min_free_gb(value, default: int = DEFAULT_LOCAL_MIN_FREE_GB) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(MIN_LOCAL_FREE_GB, min(MAX_LOCAL_FREE_GB, parsed))


def _normalize_download_mode(value, default: str = DEFAULT_DOWNLOAD_MODE) -> str:
    if isinstance(value, bool):
        return DOWNLOAD_MODE_RANGE6 if value else DOWNLOAD_MODE_SINGLE
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in {"range6", "range", "multi", "segmented", "parallel", "6", "1", "true", "yes", "on"}:
            return DOWNLOAD_MODE_RANGE6
        if cleaned in {"single", "legacy", "serial", "0", "false", "no", "off"}:
            return DOWNLOAD_MODE_SINGLE
    return default


def _parse_clamped_int(value, default: int, minimum: int, maximum: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


class _RangeFallback(Exception):
    """Signal that segmented Range 206 download should fall back cleanly to single-stream."""


class WorkflowConflictError(ModelError):
    pass


class WorkflowNotFoundError(ModelError):
    pass


def _is_api_node_map(data):
    return isinstance(data, dict) and bool(data) and all(
        isinstance(node, dict) and isinstance(node.get("class_type"), str) and isinstance(node.get("inputs"), dict)
        for node in data.values()
    )


def wrap_visual_workflow(workflow):
    if not isinstance(workflow, dict) or not workflow:
        raise ModelError("请提供有效的 ComfyUI 工作流 JSON 对象")
    if "prompt" in workflow or "workflow" in workflow:
        if "prompt" in workflow and not _is_api_node_map(workflow.get("prompt")):
            raise ModelError("工作流中的 prompt 字段必须是有效的 API 节点字典")
        if "workflow" in workflow and not isinstance(workflow.get("workflow"), dict):
            raise ModelError("工作流中的 workflow 字段必须是有效的 JSON 对象")
        return workflow
    if isinstance(workflow.get("nodes"), list):
        return {"workflow": workflow}
    if _is_api_node_map(workflow):
        return {"prompt": workflow}
    raise ModelError("无法识别的工作流 JSON：需包含原生 nodes 数组或 API 节点图")


def _canonical_workflow_collision_key(relpath: str) -> str:
    return unicodedata.normalize("NFC", relpath).casefold()


def workflow_relpath(value, *, ensure_json_ext=False, source=None):
    _ = source
    if not isinstance(value, str):
        raise ModelError("工作流路径无效")
    cleaned = value.strip()
    if any(ord(ch) < 32 or ord(ch) == 127 or unicodedata.category(ch) == "Cc" for ch in cleaned):
        raise ModelError("工作流路径包含非法控制字符")
    if cleaned.lower().endswith(".cgsenc"):
        raise ModelError("工作流文件名不得使用受管加密后缀 .cgsenc")
    if ensure_json_ext and cleaned and not cleaned.lower().endswith(".json"):
        cleaned += ".json"
    try:
        normalized = relative_path(cleaned)
    except ModelError:
        raise ModelError("工作流路径无效，不能包含绝对路径、特殊字符或目录穿越") from None
    parts = normalized.split("/")
    if parts[0] in _RESERVED_WORKFLOW_ROOT_SEGMENTS:
        raise ModelError(f"工作流路径不得占用受管加密保留目录：{parts[0]}")
    if (len(normalized) > 255 or any(part.startswith(".") or len(part) > 120 for part in parts)
            or not parts[-1].lower().endswith(".json") or len(parts[-1]) <= 5):
        raise ModelError("工作流文件名需以 .json 结尾且不能为隐藏文件")
    return normalized


def category_for(category):
    return ALIASES.get(category, category)


def _split_model_relpath(rel_posix):
    split = deps.split_target_path(rel_posix)
    if split:
        return category_for(split[0]), split[1]
    parts = [p for p in str(rel_posix).split("/") if p]
    if len(parts) >= 2:
        return category_for(parts[0]), "/".join(parts[1:])
    return None


def _studio_reference(target):
    normalized = relative_path(target)
    dmap = deps.directories()
    split = deps.split_target_path(normalized, dmap)
    if split and "/" in dmap.get(split[0], ""):
        return split
    return tuple(normalized.split("/", 1))


def registered_paths(row):
    category = category_for(row["model_type"])
    name = relative_path(row.get("relative_path") or row["filename"])
    legacy = row.get("legacy_target")
    if legacy:
        split = _split_model_relpath(relative_path(legacy))
        if split and split[0] == category and split[1]:
            return category, {split[1], name} if not row.get("relative_path") else {name}
    return category, {name}


def runnable_graph(graph, targets, node_types):
    if node_types is None:
        return graph
    roots = []
    for ident, node in graph.items():
        if not isinstance(node, dict) or not isinstance(node.get("class_type"), str):
            return {}  # Let ComfyUI return its own graph validation errors.
        node_type = node_types.get(node["class_type"])
        if node_type is None:
            return {}
        if getattr(node_type, "OUTPUT_NODE", False) is True and (targets is None or ident in targets):
            roots.append(ident)
    reachable = {}
    while roots:
        ident = roots.pop()
        if ident in reachable:
            continue
        node = graph[ident]
        reachable[ident] = node
        inputs = node.get("inputs")
        if isinstance(inputs, dict):
            roots.extend(value[0] for value in inputs.values() if (
                isinstance(value, list) and len(value) == 2 and isinstance(value[0], str) and value[0] in graph
            ))
    return {ident: node for ident, node in reachable.items()
            if not getattr(node_types[node["class_type"]], "API_NODE", False)}


def dependencies(body, explicit, *, visual=False, trusted=False, node_types=None):
    graph = body.get("prompt", {})
    extra = body.get("extra_data") or {}
    extra_png = extra.get("extra_pnginfo") or {} if isinstance(extra, dict) else {}
    workflow = extra_png.get("workflow") if isinstance(extra_png, dict) else None
    if visual:
        workflow = body.get("workflow") or workflow
    if not isinstance(graph, dict) or ("prompt" not in body and not isinstance(workflow, dict)):
        raise ModelError("请提供原生 ComfyUI API 工作流或工作流 JSON")
    if not isinstance(workflow, dict):
        workflow = {}
    # Only known file selectors and admin-configured rules. Unknown and linked
    # inputs are handled through explicit declarations or the native validator.
    selected = graph if visual else runnable_graph(graph, body.get("partial_execution_targets"), node_types)
    # Empty reachable API graphs should not fall through to the visual widget scanner.
    visual_metadata = workflow if selected or not graph else {}
    for dep in deps.scan({"api_graph": selected, "editable_graph": visual_metadata}, node_types=node_types):
        if dep.get("bypassed") or dep["status"] == "manual_review":
            continue
        if (dep.get("enabled_field") or dep.get("disabled_by_switch")) and not dep.get("required", True):
            continue
        if dep["node_type"] == "VAELoader" and dep["reference"] in {
            "pixel_space", "taesd", "taesdxl", "taesd3", "taef1", "taef2", "taeqi2_1",
        }:
            continue
        yield {"category": category_for(dep["model_type"]), "name": dep["reference"],
               "url": dep.get("source_hint"), "sha256": dep.get("expected_sha256"), "size": dep.get("expected_size"),
               "conflict": dep.get("source_conflict") or dep.get("source_error"),
               "embedding": dep.get("embedding", False), "match_stem": dep.get("match_stem", False)}
    if not isinstance(explicit, list) or len(explicit) > 256:
        raise ModelError("显式依赖必须为至多 256 项的数组")
    for item in explicit:
        if not isinstance(item, dict) or item.get("category") not in deps.directories():
            raise ModelError("显式依赖的模型类别无效")
        name = relative_path(item.get("name"))
        url = https_url(item["url"]) if item.get("url") else None
        digest, size = item.get("sha256"), item.get("size")
        if digest is not None and (not isinstance(digest, str) or not SHA.fullmatch(digest)):
            raise ModelError("显式依赖的 SHA-256 无效")
        if size is not None and (type(size) is not int or size <= 0):
            raise ModelError("显式依赖大小必须为正整数字节")
        drive_id = item.get("drive_file_id") if trusted else None
        md5 = item.get("md5") if trusted else None
        if drive_id and (not isinstance(drive_id, str) or not FILE_ID.fullmatch(drive_id)):
            raise ModelError("Drive 文件 ID 无效")
        if md5 and (not isinstance(md5, str) or not MD5.fullmatch(md5)):
            raise ModelError("Drive 文件 MD5 无效")
        yield {"category": category_for(item["category"]), "name": name, "url": url,
               "sha256": digest.lower() if digest else None, "size": size, "md5": md5.lower() if md5 else None, "drive_file_id": drive_id}


def model_problem(message, *, code="model_preparation_failed"):
    return {"error": {"type": code, "code": code, "message": message, "details": message,
                      "extra_info": {}}, "node_errors": {}}


class DiskSpaceError(ModelError):
    def __init__(self):
        super().__init__("Colab 本地磁盘空间不足（需额外保留 5 GiB）；请释放闲置文件或使用 Drive 挂载模式")


class LocalModels:
    def __init__(
        self,
        root,
        model_dir,
        config,
        *,
        http=None,
        node_types=None,
        queue_provider=None,
        unload_fn=None,
        temp_dir=None,
        hf_cache_dir=None,
    ):
        self.root, self.model_dir = root, model_dir
        self.config = config
        self.node_types = node_types
        self.catalog = config.get("catalog", [])
        self.tokens = config.get("tokens", {})
        self.drive_auth = config.get("drive_auth", {})
        self.download_priority = _normalize_download_priority(config.get("download_priority"))
        raw_mode = config.get("download_mode")
        if raw_mode is None or (isinstance(raw_mode, str) and not raw_mode.strip()):
            raw_mode = os.getenv("NATIVE_COMFY_DOWNLOAD_MODE")
        self.download_mode = _normalize_download_mode(raw_mode, DEFAULT_DOWNLOAD_MODE)
        raw_concurrency = config.get("download_concurrency")
        if raw_concurrency is None:
            raw_concurrency = os.getenv("NATIVE_COMFY_DOWNLOAD_CONCURRENCY")
        self.download_concurrency = _parse_clamped_int(
            raw_concurrency,
            DEFAULT_DOWNLOAD_CONCURRENCY,
            MIN_DOWNLOAD_CONCURRENCY,
            MAX_DOWNLOAD_CONCURRENCY,
        )
        raw_segment_bytes = config.get("download_segment_bytes")
        if isinstance(raw_segment_bytes, int) and not isinstance(raw_segment_bytes, bool) and raw_segment_bytes > 0:
            self.download_segment_bytes = raw_segment_bytes
        else:
            raw_segment_mb = config.get("download_segment_mb")
            if raw_segment_mb is None:
                raw_segment_mb = os.getenv("NATIVE_COMFY_DOWNLOAD_SEGMENT_MB")
            self.download_segment_bytes = (
                _parse_clamped_int(
                    raw_segment_mb,
                    DEFAULT_DOWNLOAD_SEGMENT_MB,
                    MIN_DOWNLOAD_SEGMENT_MB,
                    MAX_DOWNLOAD_SEGMENT_MB,
                )
                * 1024**2
            )
        raw_min_parallel_bytes = config.get("download_min_parallel_bytes")
        if isinstance(raw_min_parallel_bytes, int) and not isinstance(raw_min_parallel_bytes, bool) and raw_min_parallel_bytes > 0:
            self.download_min_parallel_bytes = raw_min_parallel_bytes
        else:
            raw_min_parallel_mb = config.get("download_min_parallel_mb")
            if raw_min_parallel_mb is None:
                raw_min_parallel_mb = os.getenv("NATIVE_COMFY_DOWNLOAD_MIN_PARALLEL_MB")
            self.download_min_parallel_bytes = (
                _parse_clamped_int(
                    raw_min_parallel_mb,
                    DEFAULT_DOWNLOAD_MIN_PARALLEL_MB,
                    MIN_DOWNLOAD_MIN_PARALLEL_MB,
                    MAX_DOWNLOAD_MIN_PARALLEL_MB,
                )
                * 1024**2
            )
        self.auto_cleanup_enabled = _parse_bool(config.get("local_auto_cleanup"), DEFAULT_LOCAL_AUTO_CLEANUP)
        self.min_free_gb = _parse_min_free_gb(config.get("local_min_free_gb"), DEFAULT_LOCAL_MIN_FREE_GB)
        raw_min_free_bytes = config.get("local_min_free_bytes")
        if isinstance(raw_min_free_bytes, int) and not isinstance(raw_min_free_bytes, bool) and raw_min_free_bytes >= 0:
            self.min_free_bytes = raw_min_free_bytes
        else:
            self.min_free_bytes = self.min_free_gb * 1024**3
        self.client = http or httpx.Client(
            timeout=httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=60.0),
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=24),
            trust_env=False,
            follow_redirects=False,
        )
        self._range_sem = threading.Semaphore(max(6, self.download_concurrency * 2))
        self._state_lock = threading.Lock()
        self._evict_lock = threading.Lock()
        self.drive_tokens = {}
        self.partials = root / "model-transfers"
        self.partials.mkdir(mode=0o700, exist_ok=True)
        self.inventory_path = root / "local-models-inventory.json"
        self.usage_records = self._load_usage_records()
        self.hashes = self._load_hash_cache()
        self.executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="studio-models")
        self.jobs = {}
        self.current_rows = {}
        self.inflight = {}
        self._reserved_bytes: dict[Path, int] = {}
        self._protected_batches: dict[int, set[Path]] = {}
        self._handoff_paths: dict[str, set[Path]] = {}
        self._handoff_ready_at: dict[str, float] = {}
        self._prompt_protected_paths: dict[str, set[Path]] = {}
        self._protection_epoch = 0
        self._handoff_ready_ttl = 300.0
        self._job_evictions: dict[int, list[dict]] = {}
        self._queue_provider = queue_provider
        self._unload_fn = unload_fn
        self._temp_dir = Path(temp_dir) if temp_dir is not None else (self.model_dir.parent / "temp")
        self._hf_cache_dir = Path(hf_cache_dir) if hf_cache_dir is not None else None
        self._refresh_fn = None
        self._rw_loop = None
        self._rw_state = None
        self.handoffs = 0
        self.lora_generation = 0

    def _rw_lock_state(self):
        loop = asyncio.get_running_loop()
        if self._rw_loop is not loop or self._rw_state is None:
            self._rw_loop = loop
            self._rw_state = {
                "readers": 0,
                "writer": False,
                "writers_waiting": 0,
                "waiters": [],
            }
        return self._rw_state

    @staticmethod
    def _notify_rw_waiters(state):
        waiters = state["waiters"]
        if waiters:
            state["waiters"] = []
            for waiter in waiters:
                if not waiter.done():
                    waiter.set_result(None)

    @asynccontextmanager
    async def _activity_lock(self, *, exclusive: bool = False):
        """Serialize studio vs native prepares asynchronously without blocking the event loop,
        while holding models-active.lock for cross-process probe visibility.

        Yields a refcounted lock handle whose ``track(future)`` method extends both the
        in-process rw-lock and cross-process flock until tracked background executor futures
        finish, even if the awaiting coroutine is cancelled mid-download.
        """
        loop = asyncio.get_running_loop()
        state = self._rw_lock_state()
        if exclusive:
            state["writers_waiting"] += 1
            try:
                while state["writer"] or state["readers"] > 0:
                    waiter = loop.create_future()
                    state["waiters"].append(waiter)
                    try:
                        await waiter
                    finally:
                        try:
                            state["waiters"].remove(waiter)
                        except ValueError:
                            pass
                state["writer"] = True
            except BaseException:
                state["writers_waiting"] -= 1
                self._notify_rw_waiters(state)
                raise
            else:
                state["writers_waiting"] -= 1
        else:
            while state["writer"] or state["writers_waiting"] > 0:
                waiter = loop.create_future()
                state["waiters"].append(waiter)
                try:
                    await waiter
                finally:
                    try:
                        state["waiters"].remove(waiter)
                    except ValueError:
                        pass
            state["readers"] += 1

        lock_file = None
        try:
            lock_file = (self.root / "models-active.lock").open("a")
            mode = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
            while True:
                try:
                    fcntl.flock(lock_file, mode | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    await asyncio.sleep(0.05)
        except BaseException:
            if lock_file is not None:
                try:
                    lock_file.close()
                except OSError:
                    pass
            if exclusive:
                state["writer"] = False
            else:
                state["readers"] -= 1
            self._notify_rw_waiters(state)
            raise

        notify = self._notify_rw_waiters

        class _ActivityLockHold:
            def __init__(self):
                self._refs = 1
                self._released = False

            def track(self, fut: asyncio.Future) -> None:
                if self._released or fut.done():
                    return
                self._refs += 1
                fut.add_done_callback(self._on_done)

            def _on_done(self, fut) -> None:
                if not fut.cancelled():
                    try:
                        fut.exception()
                    except Exception:
                        pass
                self.release()

            def release(self) -> None:
                if self._released:
                    return
                self._refs -= 1
                if self._refs > 0:
                    return
                self._released = True
                try:
                    lock_file.close()
                except OSError:
                    pass
                if exclusive:
                    state["writer"] = False
                else:
                    state["readers"] -= 1
                notify(state)

        hold = _ActivityLockHold()
        try:
            yield hold
        finally:
            hold.release()

    _SENSITIVE_QUERY_KEYS = frozenset({
        "token", "access_token", "auth", "key", "api_key", "apikey",
        "sig", "signature", "x-amz-signature", "x-amz-credential",
        "x-amz-security-token", "x-goog-signature", "x-goog-credential",
        "expires", "policy", "key-pair-id", "password", "secret",
    })

    @classmethod
    def _sanitize_source(cls, url, source_kind=None):
        if not isinstance(url, str) or not url.strip():
            return None
        parsed = urlsplit(url.strip())
        if parsed.scheme.lower() != "https" or not parsed.hostname:
            return None
        host = parsed.hostname.lower()
        if host.endswith("googleapis.com") or host.endswith("googleusercontent.com"):
            return None
        port = f":{parsed.port}" if parsed.port else ""
        safe_params = [
            (k, v)
            for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in cls._SENSITIVE_QUERY_KEYS
            and not any(tok in k.lower() for tok in ("token", "secret", "sig", "auth", "key"))
        ]
        query = ("?" + urlencode(safe_params)) if safe_params else ""
        clean = f"https://{host}{port}{parsed.path}{query}"
        out = {"download_url": clean}
        if isinstance(source_kind, str) and source_kind:
            out["kind"] = source_kind
        return out

    def _load_usage_records(self) -> dict:
        try:
            if not self.inventory_path.is_file():
                return {}
            raw = json.loads(self.inventory_path.read_text())
            if not isinstance(raw, dict) or not isinstance(raw.get("usage"), dict):
                return {}
            return {str(k): dict(v) for k, v in raw["usage"].items() if isinstance(k, str) and isinstance(v, dict)}
        except (OSError, ValueError, TypeError):
            return {}

    def _write_inventory_doc(self, doc: dict) -> None:
        tmp = self.inventory_path.with_name(f".local-models-inventory.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(doc, ensure_ascii=False, separators=(",", ":")))
            tmp.replace(self.inventory_path)
        except OSError:
            tmp.unlink(missing_ok=True)

    def _record_model_used(self, target: Path, plan: dict) -> None:
        try:
            rel_posix = target.relative_to(self.model_dir).as_posix()
            split = _split_model_relpath(rel_posix)
            if not split:
                return
            category, name = split
            rel_key = f"{category}/{name}"
            drive = plan.get("drive") if isinstance(plan.get("drive"), dict) else {}
            sanitized = self._sanitize_source(plan.get("url"), plan.get("source_kind"))
            size = plan.get("size")
            if not size:
                try:
                    size = target.stat().st_size
                except OSError:
                    size = None
            now = round(time.time(), 3)
            record = {
                "category": category,
                "name": name,
                "last_used_at": now,
                "sha256": plan.get("sha256") or drive.get("sha256"),
                "md5": plan.get("md5") or drive.get("md5"),
                "size": size,
                "drive_file_id": drive.get("drive_file_id"),
                "account": drive.get("account") or (self.config.get("drive_account") if drive.get("drive_file_id") else None),
                "source": sanitized,
            }
            with self._state_lock:
                prev = self.usage_records.get(rel_key) or {}
                merged = {**prev, **{k: v for k, v in record.items() if v is not None}}
                merged["last_used_at"] = now
                self.usage_records[rel_key] = merged
                usage_copy = dict(self.usage_records)
            try:
                existing = json.loads(self.inventory_path.read_text()) if self.inventory_path.is_file() else {}
                if not isinstance(existing, dict):
                    existing = {}
            except (OSError, ValueError):
                existing = {}
            existing["usage"] = usage_copy
            existing["updated_at"] = now
            self._write_inventory_doc(existing)
        except Exception:
            pass

    def _check_url_provenance(self, fpath: Path, stamp: tuple, expected_url: str | None) -> bool:
        if not isinstance(expected_url, str) or not expected_url:
            return False
        with self._state_lock:
            known = self.hashes.get(fpath)
        if known and known[0] == stamp and known[2]:
            if known[2] == expected_url:
                return True
            known_san = self._sanitize_source(known[2])
            exp_san = self._sanitize_source(expected_url)
            if known_san and exp_san and known_san.get("download_url") == exp_san.get("download_url"):
                return True
        key = hashlib.sha256(str(fpath).encode()).hexdigest()
        try:
            record = json.loads((self.partials / (key + ".json")).read_text())
            if record.get("stamp") == list(stamp) and record.get("digest") == hashlib.sha256(expected_url.encode()).hexdigest():
                return True
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return False

    def _local_matches_record(
        self,
        fpath: Path,
        stamp: tuple,
        *,
        expected_size,
        expected_sha256,
        expected_md5,
        expected_url: str | None,
        has_drive: bool,
        allow_unhashed_drive: bool,
    ) -> tuple[bool, bool, bool]:
        """Verify local file content matches a catalog/usage record.

        Returns ``(matched, strongly_verified, hash_cache_dirty)``.
        """
        actual_size = stamp[2]
        if isinstance(expected_size, int) and not isinstance(expected_size, bool) and expected_size > 0:
            if actual_size != expected_size:
                return False, False, False

        exp_sha = expected_sha256.lower() if isinstance(expected_sha256, str) and expected_sha256.strip() else None
        exp_md5 = expected_md5.lower() if isinstance(expected_md5, str) and expected_md5.strip() else None
        cache_dirty = False

        if exp_sha or exp_md5:
            with self._state_lock:
                known = self.hashes.get(fpath)
            need_compute = (
                not known
                or known[0] != stamp
                or (exp_sha is not None and not known[1])
                or (exp_md5 is not None and not known[3])
            )
            if need_compute:
                prev_sha = known[1] if (known and known[0] == stamp) else None
                prev_url = known[2] if (known and known[0] == stamp) else None
                prev_md5 = known[3] if (known and known[0] == stamp) else None
                want_sha = (exp_sha is not None) and not prev_sha
                want_md5 = (exp_md5 is not None) and not prev_md5
                try:
                    sha, md5 = self.file_hashes(fpath, need_sha256=want_sha, need_md5=want_md5)
                    if self.stamp(fpath) != stamp:
                        return False, False, False
                except OSError:
                    return False, False, False
                known = (stamp, sha or prev_sha, prev_url, md5 or prev_md5)
                with self._state_lock:
                    self.hashes[fpath] = known
                cache_dirty = True
            if exp_sha is not None and (known[1] or "").lower() != exp_sha:
                return False, False, cache_dirty
            if exp_md5 is not None and (known[3] or "").lower() != exp_md5:
                return False, False, cache_dirty
            return True, True, cache_dirty

        if expected_url and self._check_url_provenance(fpath, stamp, expected_url):
            return True, True, False

        if has_drive and allow_unhashed_drive:
            return True, False, False

        return False, False, False

    def scan_inventory(self, *, require_verified: bool = False, include_paths: bool = False) -> dict:
        """Scan local SSD models into catalog/source-backed recoverable_models vs wild_models.

        When ``require_verified=True``, only files whose bytes match a recorded SHA-256,
        MD5, or URL provenance are classified as recoverable; legacy Drive entries lacking
        content hashes are treated as wild so destructive cleanup never deletes an
        unverified local copy without explicit confirmation.
        """
        catalog_index: dict[tuple[str, str], list[dict]] = defaultdict(list)
        for row in self.catalog:
            if not isinstance(row, dict):
                continue
            try:
                row_cat, paths = registered_paths(row)
            except (KeyError, ModelError, TypeError):
                continue
            for p in paths:
                catalog_index[(row_cat, p)].append(row)
            if row.get("drive_file_id") and row.get("filename"):
                catalog_index[(row_cat, f"{row['drive_file_id']}-{row['filename']}")].append(row)

        with self._state_lock:
            usage_copy = dict(self.usage_records)

        recoverable: list[dict] = []
        recoverable_entries: list[tuple[dict, Path, str]] = []
        verified_paths: set[Path] = set()
        wild: list[str] = []
        wild_entries: list[tuple[str, str, Path, str]] = []
        hash_cache_dirty = False
        valid_categories = set(deps.directories().keys())
        if self.model_dir.is_dir() and not self.model_dir.is_symlink():
            for dirpath, dirnames, filenames in os.walk(self.model_dir, followlinks=False):
                cur_dir = Path(dirpath)
                dirnames[:] = sorted(
                    d for d in dirnames
                    if not d.startswith(".") and not (cur_dir / d).is_symlink()
                )
                for fname in sorted(filenames):
                    if fname.startswith(".") or fname.endswith((".partial", ".tmp")):
                        continue
                    fpath = cur_dir / fname
                    if fpath.is_symlink():
                        continue
                    try:
                        rel_posix = fpath.relative_to(self.model_dir).as_posix()
                        split = _split_model_relpath(rel_posix)
                        if not split:
                            continue
                        category, name = split
                        if category not in valid_categories:
                            continue
                        stat = fpath.stat()
                    except (OSError, ValueError):
                        continue
                    if stat.st_size <= 0:
                        continue
                    stamp = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                    rel_key = f"{category}/{name}"
                    cat_rows = catalog_index.get((category, name)) or []
                    usage = usage_copy.get(rel_key)
                    drive_file_id = None
                    account = None
                    sanitized_source = None
                    sha256 = None
                    md5 = None
                    size = stat.st_size
                    matched_record = False

                    for cat_row in cat_rows:
                        c_drive = cat_row.get("drive_file_id")
                        c_account = cat_row.get("account")
                        src = cat_row.get("source") if isinstance(cat_row.get("source"), dict) else None
                        raw_url = src.get("download_url") if src else None
                        c_sanitized = self._sanitize_source(raw_url, src.get("kind")) if src else None
                        if not c_drive and not c_sanitized:
                            continue
                        c_sha = cat_row.get("sha256")
                        c_md5 = cat_row.get("md5")
                        c_size = cat_row.get("size")
                        ok, _, dirty = self._local_matches_record(
                            fpath,
                            stamp,
                            expected_size=c_size,
                            expected_sha256=c_sha,
                            expected_md5=c_md5,
                            expected_url=raw_url,
                            has_drive=bool(c_drive),
                            allow_unhashed_drive=not require_verified,
                        )
                        hash_cache_dirty = hash_cache_dirty or dirty
                        if ok:
                            drive_file_id = c_drive
                            account = c_account
                            sanitized_source = c_sanitized
                            sha256 = c_sha
                            md5 = c_md5
                            size = c_size or stat.st_size
                            matched_record = True
                            break

                    if not matched_record and usage is not None:
                        u_drive = usage.get("drive_file_id")
                        u_account = usage.get("account")
                        usrc = usage.get("source") if isinstance(usage.get("source"), dict) else None
                        u_raw_url = usrc.get("download_url") if usrc else None
                        u_sanitized = self._sanitize_source(u_raw_url, usrc.get("kind")) if usrc else None
                        if u_drive or u_sanitized:
                            u_sha = usage.get("sha256")
                            u_md5 = usage.get("md5")
                            u_size = usage.get("size")
                            ok, _, dirty = self._local_matches_record(
                                fpath,
                                stamp,
                                expected_size=u_size,
                                expected_sha256=u_sha,
                                expected_md5=u_md5,
                                expected_url=u_raw_url,
                                has_drive=bool(u_drive),
                                allow_unhashed_drive=not require_verified,
                            )
                            hash_cache_dirty = hash_cache_dirty or dirty
                            if ok:
                                drive_file_id = u_drive
                                account = u_account
                                sanitized_source = u_sanitized
                                sha256 = u_sha
                                md5 = u_md5
                                size = u_size or stat.st_size
                                matched_record = True

                    if not matched_record:
                        wild.append(rel_key)
                        wild_entries.append((category, name, fpath, rel_posix))
                        continue
                    last_used = float((usage or {}).get("last_used_at") or round(stat.st_mtime, 3))
                    entry = {
                        "category": category,
                        "name": name,
                        "last_used_at": round(last_used, 3),
                        "size": int(size),
                    }
                    if sha256:
                        entry["sha256"] = sha256
                    if md5:
                        entry["md5"] = md5
                    if drive_file_id:
                        entry["drive_file_id"] = drive_file_id
                    if account:
                        entry["account"] = account
                    if sanitized_source:
                        entry["source"] = sanitized_source
                    recoverable.append(entry)
                    recoverable_entries.append((entry, fpath, rel_posix))
                    try:
                        verified_paths.add(fpath.resolve())
                    except OSError:
                        pass

        if hash_cache_dirty:
            self._save_hash_cache()

        recoverable.sort(key=lambda item: (-float(item.get("last_used_at") or 0.0), item["category"], item["name"]))
        wild = sorted(set(wild))
        canonical = json.dumps(
            {"recoverable_models": recoverable, "wild_models": wild},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        inv_digest = hashlib.sha256(canonical).hexdigest()
        now = round(time.time(), 3)
        if not require_verified:
            with self._state_lock:
                latest_usage = dict(self.usage_records)
            self._write_inventory_doc({
                "digest": inv_digest,
                "recoverable_models": recoverable,
                "wild_models": wild,
                "usage": latest_usage,
                "updated_at": now,
            })
        result = {
            "digest": inv_digest,
            "recoverable_models": recoverable,
            "wild_models": wild,
            "updated_at": now,
        }
        if include_paths:
            result["verified_paths"] = verified_paths
            result["recoverable_entries"] = recoverable_entries
            result["wild_entries"] = wild_entries
        return result

    def inventory_digest(self) -> str:
        return self.scan_inventory()["digest"]

    def _hash_cache_file(self) -> Path:
        return self.root / ".model-hash-cache.json"

    def _load_hash_cache(self) -> dict:
        path = self._hash_cache_file()
        try:
            if not path.is_file():
                return {}
            raw = json.loads(path.read_text())
            if not isinstance(raw, dict):
                return {}
            loaded = {}
            for key, value in raw.items():
                if (
                    isinstance(key, str)
                    and isinstance(value, dict)
                    and isinstance(value.get("stamp"), list)
                    and len(value["stamp"]) == 5
                ):
                    loaded[Path(key)] = (
                        tuple(value["stamp"]),
                        value.get("sha256"),
                        None,
                        value.get("md5"),
                    )
            return loaded
        except (OSError, ValueError, TypeError):
            return {}

    def _save_hash_cache(self) -> None:
        # Never persist external download URLs in plaintext; URL provenance is
        # stored separately as an HMAC digest in model-transfers/*.json.
        with self._state_lock:
            payload = {
                str(path): {"stamp": list(entry[0]), "sha256": entry[1], "md5": entry[3]}
                for path, entry in self.hashes.items()
            }
        cache_file = self._hash_cache_file()
        tmp = cache_file.with_name(f".model-hash-cache.{uuid.uuid4().hex}.tmp")
        try:
            tmp.write_text(json.dumps(payload, separators=(",", ":")))
            tmp.replace(cache_file)
        except OSError:
            tmp.unlink(missing_ok=True)

    def signed(self, request):
        return hmac.compare_digest(request.headers.get("X-Studio-Model-Channel", ""), self.config["channel"])

    def get_download_priority(self) -> str:
        with self._state_lock:
            return _normalize_download_priority(getattr(self, "download_priority", None))

    def set_download_priority(self, value) -> str:
        normalized = _normalize_download_priority(value)
        with self._state_lock:
            self.download_priority = normalized
        return normalized

    def target(self, category, name, *, directory=None):
        if category not in deps.directories():
            raise ModelError("模型目录未登记，请补充节点映射")
        path = self.model_dir / relative_path(directory or deps.directories()[category]) / relative_path(name)
        if path.resolve() != path or not path.is_relative_to(self.model_dir) or self.model_dir.is_symlink():
            raise ModelError("本地模型路径含软链接或越界，请整理模型目录")
        return path

    def drive_token(self, account):
        with self._state_lock:
            if account not in self.drive_auth:
                raise ModelError("Drive 副本所属账号未授权，请检查模型库存储账号")
            auth = dict(self.drive_auth[account])
            identity = graph_key(auth)
            current = self.drive_tokens.get(account)
            if current and current[1] > time.monotonic() and current[2] == identity:
                return current[0]
        try:
            response = self.client.post("https://oauth2.googleapis.com/token", data={
                "grant_type": "refresh_token", **auth,
            })
        except httpx.HTTPError:
            raise ModelError("Drive 授权刷新连接失败，请检查网络或重试") from None
        if not response.is_success:
            raise ModelError(f"Drive 授权刷新失败（HTTP {response.status_code}）")
        try:
            data = response.json()
        except ValueError:
            raise ModelError("Drive 授权响应格式无效") from None
        if not isinstance(data, dict):
            raise ModelError("Drive 未返回有效授权")
        token = data.get("access_token")
        if not isinstance(token, str) or not token:
            raise ModelError("Drive 未返回有效授权")
        with self._state_lock:
            self.drive_tokens[account] = token, time.monotonic() + max(0, int(data.get("expires_in", 0)) - 60), identity
        return token

    @staticmethod
    def drive_identity(item):
        if item.get("trashed") or item.get("mimeType", "").startswith("application/vnd.google-apps."):
            return None
        size = int(item.get("size") or 0)
        sha256 = item.get("sha256Checksum") or (item.get("appProperties") or {}).get("sha256")
        md5 = item.get("md5Checksum")
        sha256 = sha256.lower() if isinstance(sha256, str) and SHA.fullmatch(sha256) else None
        md5 = md5.lower() if isinstance(md5, str) and MD5.fullmatch(md5) else None
        if size > 0 and (sha256 or md5):
            return {"drive_file_id": item["id"], "size": size, "sha256": sha256, "md5": md5}
        return None

    def drive_metadata(self, file_id, token):
        params = urlencode({"fields": "id,trashed,mimeType,size,sha256Checksum,md5Checksum,appProperties"})
        url = f"https://www.googleapis.com/drive/v3/files/{quote(file_id)}?{params}"
        try:
            response = self.client.get(url, headers={"Authorization": "Bearer " + token})
        except httpx.HTTPError:
            raise ModelError("Drive 模型元数据请求连接失败，请检查网络或重试") from None
        if not response.is_success:
            raise ModelError(f"Drive 模型元数据读取失败（HTTP {response.status_code}）")
        try:
            payload = response.json()
        except ValueError:
            raise ModelError("Drive 模型元数据响应格式无效") from None
        if not isinstance(payload, dict):
            raise ModelError("Drive 副本缺少完整性校验信息")
        item = self.drive_identity(payload)
        if not item or item["drive_file_id"] != file_id:
            raise ModelError("Drive 副本缺少完整性校验信息")
        return item

    def legacy_copy(self, target, plan, *, token):
        folder_id = self.config.get("models_folder")
        if not folder_id:
            return None
        if not FILE_ID.fullmatch(folder_id):
            raise ModelError("Drive 模型根目录 ID 无效")
        parts = target.relative_to(self.model_dir).parts
        folder_mime = "application/vnd.google-apps.folder"

        def exact(name, parent, folder):
            name = name.replace("\\", "\\\\").replace("'", "\\'")
            op = "=" if folder else "!="
            query = f"name = '{name}' and '{parent}' in parents and trashed = false and mimeType {op} '{folder_mime}'"
            params = urlencode({"q": query, "pageSize": 100,
                                "fields": "nextPageToken,files(id,mimeType,size,sha256Checksum,md5Checksum,appProperties)"})
            url = "https://www.googleapis.com/drive/v3/files?" + params
            try:
                response = self.client.get(url, headers={"Authorization": "Bearer " + token})
            except httpx.HTTPError:
                raise ModelError("读取 Drive 模型目录连接失败，请检查网络或重试") from None
            if not response.is_success:
                raise ModelError(f"读取 Drive 模型目录失败（HTTP {response.status_code}）")
            try:
                data = response.json()
            except ValueError:
                raise ModelError("Drive 模型目录响应格式无效") from None
            if not isinstance(data, dict):
                raise ModelError("Drive 模型目录响应格式无效")
            if data.get("nextPageToken"):
                raise ModelError("Drive 上存在过多同路径条目，请在模型库绑定具体文件")
            return data.get("files", [])

        dirs = [(parts[0], *parts[1:-1])]
        dirs.extend((alias, *parts[1:-1]) for alias, canonical in ALIASES.items() if canonical == parts[0])
        matches = {}
        for directory in dirs:
            parent = folder_id
            for component in directory:
                folders = exact(component, parent, True)
                if len(folders) > 1:
                    raise ModelError("Drive 上存在同名目录，请在模型库指定文件 ID")
                if not folders:
                    break
                parent = folders[0]["id"]
                if not FILE_ID.fullmatch(parent):
                    raise ModelError("Drive 父目录 ID 无效")
            else:
                for item in exact(parts[-1], parent, False):
                    identity = self.drive_identity(item)
                    if not identity or (plan["size"] and identity["size"] != plan["size"]):
                        continue
                    if plan["sha256"] and identity["sha256"] != plan["sha256"]:
                        continue
                    matches[identity["drive_file_id"]] = identity
        if len(matches) > 1:
            raise ModelError("Drive 中同类别和相对路径有多个文件，请在模型库绑定具体文件 ID")
        return next(iter(matches.values()), None)

    def plan(self, entries, catalog):
        dep = entries[0]
        category, name = dep["category"], relative_path(dep["name"])
        hashes = {item["sha256"] for item in entries if item.get("sha256")}
        sizes = {item["size"] for item in entries if item.get("size")}
        urls = {item["url"] for item in entries if item.get("url")}
        drive_ids = {item["drive_file_id"] for item in entries if item.get("drive_file_id")}
        md5s = {item["md5"] for item in entries if item.get("md5")}
        if len(hashes) > 1 or len(sizes) > 1 or len(drive_ids) > 1 or len(md5s) > 1:
            raise ModelError("同一路径声明了不同模型身份，请指定唯一版本")
        digest, size = next(iter(hashes), None), next(iter(sizes), None)
        stem_match = any(item.get("embedding") or item.get("match_stem") for item in entries)
        match_stem_only = any(item.get("match_stem") for item in entries)
        name_stem = deps._strip_weight_ext(name) if stem_match else None
        matches = []
        for row in catalog:
            row_category, paths = registered_paths(row)
            if row_category != category:
                continue
            alias = row.get("drive_file_id") and row["drive_file_id"] + "-" + row["filename"]
            if (
                name in paths
                or (alias and name == alias)
                or (
                    stem_match
                    and any(
                        deps._strip_weight_ext(p) == name_stem
                        or (match_stem_only and "/" not in name_stem and deps._strip_weight_ext(Path(p).name) == name_stem)
                        for p in paths
                    )
                )
            ):
                matches.append(row)
        candidates = [row for row in matches if (not digest or row.get("sha256") in {digest, None})
                      and (not size or row.get("size") in {size, None})]
        if matches and not candidates and not drive_ids and not (digest and urls):
            raise ModelError("工作流声明的身份与已登记版本冲突，请核对 SHA-256、大小和路径")
        verified = [row for row in candidates if (row.get("source") or {}).get("status") == "verified"]
        if len(candidates) > 1 and digest:
            exact = [row for row in candidates if row.get("sha256") == digest]
            if exact:
                candidates = exact
                verified = [row for row in exact if (row.get("source") or {}).get("status") == "verified"]
        if len(candidates) > 1:
            identities = {row.get("sha256") for row in candidates}
            if len(identities) != 1 or None in identities:
                raise ModelError("同类别和路径存在多个版本，请补充 SHA-256 或使用不同相对路径")
        bindings = [row["source"] for row in verified or candidates if row.get("source")]
        sources = {binding.get("download_url") for binding in bindings} - {None}
        if len(sources) > 1 or (not verified and (len(urls | sources) > 1 or any(e.get("conflict") for e in entries))):
            raise ModelError("工作流与模型库的来源冲突，请核对并绑定已验证的来源")
        url = next(iter(sources or urls), None)
        source_kind = next((binding.get("kind") for binding in bindings
                            if url and binding.get("download_url") == url and binding.get("kind")), None)
        drive = next((r for r in candidates if r.get("drive_file_id") and r.get("account") in self.drive_auth), None)
        if not drive:
            drive = next((r for r in candidates if r.get("drive_file_id")), None)
        if drive_ids:
            fid = next(iter(drive_ids))
            matched_drive = next((r for r in candidates if r.get("drive_file_id") == fid), None)
            entry_account = next((e.get("account") for e in entries if e.get("account")), None)
            drive = {
                "drive_file_id": fid,
                "sha256": digest,
                "account": (matched_drive or {}).get("account") or entry_account or self.config.get("drive_account"),
            }
        row = next(iter(verified or candidates), {})
        digest = digest or row.get("sha256") or (drive or {}).get("sha256")
        size = size or row.get("size") or (drive or {}).get("size")
        if stem_match and row:
            _, row_paths = registered_paths(row)
            if name not in row_paths:
                exact_stem = next((p for p in sorted(row_paths) if deps._strip_weight_ext(p) == name_stem), None)
                if exact_stem is None and match_stem_only and "/" not in name_stem:
                    exact_stem = next(
                        (p for p in sorted(row_paths) if deps._strip_weight_ext(Path(p).name) == name_stem),
                        None,
                    )
                if exact_stem is not None:
                    name = exact_stem
                elif not name.lower().endswith(deps._STEM_WEIGHT_EXTS):
                    name += Path(row["filename"]).suffix
        target = self.target(category, name)
        directories = [deps.directories()[category], *(alias for alias, canonical in ALIASES.items() if canonical == category)]
        names = [name]
        if stem_match and not name.lower().endswith(deps._STEM_WEIGHT_EXTS):
            names += [name + suffix for suffix in (".safetensors", ".pt", ".bin", ".ckpt")]
        available = {self.target(category, candidate, directory=directory)
                     for directory in directories for candidate in names
                     if (self.model_dir / directory / candidate).is_file()}
        if len(available) > 1:
            raise ModelError("本地有多个模型匹配该引用，请核对目录别名和版本")
        target = next(iter(available), target)
        md5 = next(iter(md5s), None) or (drive or {}).get("md5")
        return target, {"url": url, "source_kind": source_kind, "drive": drive, "sha256": digest, "size": size, "md5": md5}

    def stamp(self, target):
        stat = target.stat()
        return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)

    def local_hit(self, target, plan):
        if not target.exists():
            return False
        if not target.is_file():
            raise ModelError("本地目标不是常规模型文件")
        stamp = self.stamp(target)
        size = stamp[2]
        with self._state_lock:
            known = self.hashes.get(target)
        need_sha = bool(plan["sha256"]) and (not known or known[0] != stamp or not known[1])
        need_md5 = bool(plan["md5"]) and (not known or known[0] != stamp or not known[3])
        if not known or known[0] != stamp or need_sha or need_md5:
            if plan["sha256"] or plan["md5"]:
                prev_sha = known[1] if (known and known[0] == stamp) else None
                prev_url = known[2] if (known and known[0] == stamp) else None
                prev_md5 = known[3] if (known and known[0] == stamp) else None
                want_sha = bool(plan["sha256"]) and not prev_sha
                want_md5 = bool(plan["md5"]) and not prev_md5
                sha, md5 = self.file_hashes(target, need_sha256=want_sha, need_md5=want_md5)
                if self.stamp(target) != stamp:
                    raise ModelError("本地文件仍在写入，请完成后重试")
                known = stamp, sha or prev_sha, prev_url, md5 or prev_md5
                with self._state_lock:
                    self.hashes[target] = known
                self._save_hash_cache()
            else:
                known = stamp, None, None, None
        provenance_matches = known[2] == plan["url"]
        if plan["url"] and not plan["sha256"] and not provenance_matches:
            key = hashlib.sha256(str(target).encode()).hexdigest()
            try:
                record = json.loads((self.partials / (key + ".json")).read_text())
                provenance_matches = (record["stamp"] == list(stamp)
                                      and record["digest"] == hashlib.sha256(plan["url"].encode()).hexdigest())
            except (OSError, ValueError, KeyError, TypeError):
                pass
        if (size <= 0 or (plan["size"] and size != plan["size"])
                or (plan["sha256"] and known[1] != plan["sha256"])
                or (plan["md5"] and known[3] != plan["md5"])
                or (plan["url"] and not plan["sha256"] and not provenance_matches)):
            raise ModelError("本地同路径文件身份无法匹配，请核对版本或为所需模型使用不同路径")
        if not known[1] and target.suffix.lower() == ".safetensors":
            self.check_unpinned_format(target, ".safetensors", size)
            if self.stamp(target) != stamp:
                raise ModelError("本地文件仍在写入，请完成后重试")
        return True

    @staticmethod
    def file_hashes(path, *, need_sha256: bool = True, need_md5: bool = True):
        if not need_sha256 and not need_md5:
            return None, None
        sha = hashlib.sha256() if need_sha256 else None
        md5 = hashlib.md5(usedforsecurity=False) if need_md5 else None
        with path.open("rb") as source:
            for block in iter(lambda: source.read(HASH_CHUNK), b""):
                if sha is not None:
                    sha.update(block)
                if md5 is not None:
                    md5.update(block)
        return (sha.hexdigest() if sha is not None else None), (md5.hexdigest() if md5 is not None else None)

    def _resolve_model_candidates(self, category: str, name: str) -> list[Path]:
        """Return candidate paths (canonical + legacy alias directories) for a category/name."""
        cat = category_for(category)
        dmap = deps.directories()
        if cat not in dmap:
            return []
        directories = [dmap[cat], *(alias for alias, canonical in ALIASES.items() if canonical == cat)]
        out: list[Path] = []
        seen: set[Path] = set()
        for directory in directories:
            try:
                candidate = self.target(cat, name, directory=directory)
            except ModelError:
                continue
            if candidate not in seen:
                seen.add(candidate)
                out.append(candidate)
        return out

    def _existing_model_path(self, category: str, name: str) -> Path | None:
        for candidate in self._resolve_model_candidates(category, name):
            try:
                if candidate.is_file() and not candidate.is_symlink():
                    return candidate
            except OSError:
                continue
        return None

    def _query_comfy_queue(self) -> tuple[list, list, bool]:
        """Return (queue_running, queue_pending, known)."""
        if self._queue_provider is None:
            return [], [], True
        try:
            raw = self._queue_provider()
        except Exception:
            return [], [], False
        if isinstance(raw, tuple) and len(raw) == 2:
            running, pending = raw
            return (list(running) if isinstance(running, (list, tuple)) else [],
                    list(pending) if isinstance(pending, (list, tuple)) else [], True)
        if isinstance(raw, dict):
            running = raw.get("queue_running")
            pending = raw.get("queue_pending")
            return (list(running) if isinstance(running, (list, tuple)) else [],
                    list(pending) if isinstance(pending, (list, tuple)) else [], True)
        return [], [], False

    def _resolve_dep_protected_paths(self, dep: dict) -> set[Path]:
        """Resolve all local file paths that a runtime dependency may load (including stem/subdir matches)."""
        category = category_for(dep["category"])
        raw_name = dep["name"]
        protected = set(self._resolve_model_candidates(category, raw_name))
        stem_match = bool(dep.get("embedding") or dep.get("match_stem"))
        match_stem_only = bool(dep.get("match_stem"))
        if not stem_match:
            return protected

        try:
            rel_name = relative_path(raw_name)
        except ModelError:
            return protected
        name_stem = deps._strip_weight_ext(rel_name)
        if not rel_name.lower().endswith(deps._STEM_WEIGHT_EXTS):
            for suffix in (".safetensors", ".pt", ".bin", ".ckpt"):
                protected.update(self._resolve_model_candidates(category, rel_name + suffix))

        for row in self.catalog:
            if not isinstance(row, dict):
                continue
            try:
                row_cat, row_paths = registered_paths(row)
            except (KeyError, ModelError, TypeError):
                continue
            if row_cat != category:
                continue
            for p in row_paths:
                if (
                    p == rel_name
                    or deps._strip_weight_ext(p) == name_stem
                    or (match_stem_only and "/" not in name_stem and deps._strip_weight_ext(Path(p).name) == name_stem)
                ):
                    protected.update(self._resolve_model_candidates(category, p))

        dmap = deps.directories()
        if category in dmap and self.model_dir.is_dir() and not self.model_dir.is_symlink():
            directories = [dmap[category], *(alias for alias, canonical in ALIASES.items() if canonical == category)]
            for directory in directories:
                base_dir = self.model_dir / directory
                if not base_dir.is_dir() or base_dir.is_symlink():
                    continue
                try:
                    for dirpath, dirnames, filenames in os.walk(base_dir, followlinks=False):
                        cur = Path(dirpath)
                        dirnames[:] = [
                            d for d in dirnames
                            if not d.startswith(".") and not (cur / d).is_symlink()
                        ]
                        for fname in filenames:
                            if fname.startswith(".") or fname.endswith((".partial", ".tmp")):
                                continue
                            fpath = cur / fname
                            if fpath.is_symlink():
                                continue
                            try:
                                rel_p = fpath.relative_to(base_dir).as_posix()
                            except ValueError:
                                continue
                            if (
                                rel_p == rel_name
                                or deps._strip_weight_ext(rel_p) == name_stem
                                or (match_stem_only and "/" not in name_stem and deps._strip_weight_ext(fname) == name_stem)
                            ):
                                try:
                                    protected.add(self.target(category, rel_p, directory=directory))
                                except ModelError:
                                    continue
                except OSError:
                    continue
        return protected

    @staticmethod
    def _queue_entry_prompt_id(entry) -> str | None:
        if isinstance(entry, (list, tuple)) and len(entry) >= 2 and isinstance(entry[1], str) and entry[1]:
            return entry[1]
        if isinstance(entry, dict) and isinstance(entry.get("prompt_id"), str) and entry["prompt_id"]:
            return entry["prompt_id"]
        return None

    def _prune_stale_handoffs_locked(self) -> None:
        if not self._handoff_paths:
            return
        now = time.monotonic()
        stale: list[str] = []
        for hid in list(self._handoff_paths.keys()):
            if hid.startswith("prompt-"):
                continue
            job_entry = self.jobs.get(hid)
            if not job_entry:
                # Manually seeded handoffs without a tracked job only expire if a ready timestamp elapsed.
                ready_at = self._handoff_ready_at.get(hid)
                if ready_at is not None and now - ready_at > self._handoff_ready_ttl:
                    stale.append(hid)
                continue
            task, _ = job_entry
            if not task.done():
                continue
            is_ready = False
            try:
                if not task.cancelled() and task.exception() is None:
                    rows = task.result()
                    is_ready = isinstance(rows, list) and all(
                        isinstance(row, dict) and row.get("state") == "ready" for row in rows
                    )
            except Exception:
                is_ready = False
            if not is_ready:
                stale.append(hid)
                continue
            ready_at = self._handoff_ready_at.setdefault(hid, now)
            if now - ready_at > self._handoff_ready_ttl:
                stale.append(hid)
        for hid in stale:
            self._handoff_paths.pop(hid, None)
            self._handoff_ready_at.pop(hid, None)

    def _active_model_paths(self, extra_protected: set[Path] | None = None) -> tuple[set[Path], int, int, bool]:
        """Return (protected_paths, queue_running_count, queue_pending_count, queue_known)."""
        protected: set[Path] = set(extra_protected or ())
        with self._state_lock:
            self._prune_stale_handoffs_locked()
            for batch in self._protected_batches.values():
                protected.update(batch)
            protected.update(self.inflight.keys())
            for paths in self._handoff_paths.values():
                protected.update(paths)
        running, pending, queue_known = self._query_comfy_queue()
        active_prompt_ids: set[str] = set()
        for entry in (*running, *pending):
            pid = self._queue_entry_prompt_id(entry)
            if pid:
                active_prompt_ids.add(pid)
            prompt_graph = None
            if isinstance(entry, (list, tuple)) and len(entry) >= 3 and isinstance(entry[2], dict):
                prompt_graph = entry[2]
            elif isinstance(entry, dict) and isinstance(entry.get("prompt"), dict):
                prompt_graph = entry["prompt"]
            if not prompt_graph:
                continue
            try:
                for dep in dependencies({"prompt": prompt_graph}, [], node_types=self.node_types):
                    protected.update(self._resolve_dep_protected_paths(dep))
            except Exception:
                continue
        with self._state_lock:
            if queue_known:
                for pid in list(self._prompt_protected_paths.keys()):
                    if pid not in active_prompt_ids:
                        self._prompt_protected_paths.pop(pid, None)
                for pid in active_prompt_ids:
                    paths = self._prompt_protected_paths.get(pid)
                    if paths:
                        protected.update(paths)
            else:
                for paths in self._prompt_protected_paths.values():
                    protected.update(paths)
        return protected, len(running), len(pending), queue_known

    def _inflight_partial_names_locked(self) -> set[str]:
        names = {hashlib.sha256(str(path).encode()).hexdigest() + ".partial" for path in self.inflight.keys()}
        for scratch in self._reserved_bytes.keys():
            names.add(scratch.name)
        return names

    def _inflight_partial_names(self) -> set[str]:
        with self._state_lock:
            return self._inflight_partial_names_locked()

    def _list_orphan_partials(self) -> list[tuple[Path, int]]:
        active_names = self._inflight_partial_names()
        items: list[tuple[Path, int]] = []
        if not self.partials.is_dir() or self.partials.is_symlink():
            return items
        try:
            for entry in sorted(self.partials.iterdir(), key=lambda p: p.name):
                if not entry.name.endswith(".partial") or entry.name in active_names or entry.is_symlink():
                    continue
                try:
                    stat = entry.stat()
                    if entry.is_file():
                        items.append((entry, stat.st_size))
                except OSError:
                    continue
        except OSError:
            pass
        return items

    def _clean_orphan_partials(self) -> tuple[int, int]:
        deleted = 0
        freed = 0
        for path, _ in self._list_orphan_partials():
            with self._state_lock:
                if path.name in self._inflight_partial_names_locked():
                    continue
                try:
                    if path.is_symlink() or not path.is_file():
                        continue
                    cur_size = path.stat().st_size
                    path.unlink()
                    deleted += 1
                    freed += cur_size
                except FileNotFoundError:
                    continue
                except OSError:
                    continue
        return deleted, freed

    def _is_memory_protected_locked(self, target: Path, extra_protected: set[Path] | None = None) -> bool:
        self._prune_stale_handoffs_locked()
        if extra_protected and target in extra_protected:
            return True
        if target in self.inflight:
            return True
        for batch in self._protected_batches.values():
            if target in batch:
                return True
        for paths in self._handoff_paths.values():
            if target in paths:
                return True
        return False

    def _delete_model_if_unprotected(
        self,
        target: Path,
        *,
        category: str | None = None,
        name: str | None = None,
        extra_protected: set[Path] | None = None,
    ) -> tuple[int, str | None]:
        """Re-check live queue & in-memory protection and atomically unlink under _state_lock."""
        if self.model_dir.is_symlink() or target.is_symlink():
            raise ModelError("目标模型路径含软链接，拒绝删除")
        resolved = target.resolve()
        if resolved != target or not resolved.is_relative_to(self.model_dir):
            raise ModelError("目标模型路径越界，拒绝删除")
        rel_key = None
        if category and name:
            rel_key = f"{category_for(category)}/{name}"
        else:
            try:
                split = _split_model_relpath(target.relative_to(self.model_dir).as_posix())
                if split:
                    rel_key = f"{split[0]}/{split[1]}"
                    category = split[0]
            except ValueError:
                pass

        for _ in range(8):
            with self._state_lock:
                epoch_before = self._protection_epoch
                if self._is_memory_protected_locked(target, extra_protected):
                    return 0, "active"
            fresh_protected, _, _, fresh_queue_known = self._active_model_paths(extra_protected)
            if not fresh_queue_known:
                return 0, "queue_unknown"
            if target in fresh_protected:
                return 0, "active"
            with self._state_lock:
                if self._is_memory_protected_locked(target, extra_protected):
                    return 0, "active"
                if self._protection_epoch != epoch_before:
                    continue
                if not target.is_file():
                    return 0, None
                size = target.stat().st_size
                target.unlink()
                self.hashes.pop(target, None)
                if rel_key:
                    self.usage_records.pop(rel_key, None)
                if category and category_for(category) == "loras":
                    self.lora_generation += 1
            key = hashlib.sha256(str(target).encode()).hexdigest()
            (self.partials / (key + ".json")).unlink(missing_ok=True)
            self._save_hash_cache()
            if self._refresh_fn is not None:
                try:
                    self._refresh_fn()
                except Exception:
                    pass
            return size, None
        return 0, "active"

    def _delete_model_file(self, target: Path, *, category: str | None = None, name: str | None = None) -> int:
        if self.model_dir.is_symlink() or target.is_symlink():
            raise ModelError("目标模型路径含软链接，拒绝删除")
        resolved = target.resolve()
        if resolved != target or not resolved.is_relative_to(self.model_dir):
            raise ModelError("目标模型路径越界，拒绝删除")
        if not target.is_file():
            return 0
        size = target.stat().st_size
        rel_key = None
        if category and name:
            rel_key = f"{category_for(category)}/{name}"
        else:
            try:
                split = _split_model_relpath(target.relative_to(self.model_dir).as_posix())
                if split:
                    rel_key = f"{split[0]}/{split[1]}"
                    category = split[0]
            except ValueError:
                pass
        target.unlink()
        key = hashlib.sha256(str(target).encode()).hexdigest()
        (self.partials / (key + ".json")).unlink(missing_ok=True)
        with self._state_lock:
            self.hashes.pop(target, None)
            if rel_key:
                self.usage_records.pop(rel_key, None)
            if category and category_for(category) == "loras":
                self.lora_generation += 1
        self._save_hash_cache()
        if self._refresh_fn is not None:
            try:
                self._refresh_fn()
            except Exception:
                pass
        return size

    def _resolve_hf_cache_root(self) -> Path | None:
        if self._hf_cache_dir is not None:
            return self._hf_cache_dir
        hf_home = (os.environ.get("HF_HOME") or "").strip()
        if hf_home:
            return Path(hf_home)
        hub_cache = (os.environ.get("HUGGINGFACE_HUB_CACHE") or "").strip()
        if hub_cache:
            p = Path(hub_cache)
            return p.parent if p.name == "hub" else p
        try:
            return Path.home() / ".cache" / "huggingface"
        except RuntimeError:
            return None

    def _hf_safe_cache_dirs(self) -> list[Path]:
        root = self._resolve_hf_cache_root()
        if root is None or not root.is_dir() or root.is_symlink():
            return []
        try:
            resolved_root = root.resolve()
        except OSError:
            return []
        dirs: list[Path] = []
        for sub in _HF_SAFE_CACHE_SUBDIRS:
            candidate = root / sub
            try:
                if candidate.is_dir() and not candidate.is_symlink() and candidate.resolve().is_relative_to(resolved_root):
                    dirs.append(candidate)
            except OSError:
                continue
        return dirs

    @staticmethod
    def _dir_stats(directory: Path) -> tuple[int, int]:
        if not directory.is_dir() or directory.is_symlink():
            return 0, 0
        total_bytes = 0
        file_count = 0
        try:
            for dirpath, dirnames, filenames in os.walk(directory, followlinks=False):
                cur = Path(dirpath)
                dirnames[:] = [d for d in dirnames if not (cur / d).is_symlink()]
                for fname in filenames:
                    fpath = cur / fname
                    if fpath.is_symlink():
                        continue
                    try:
                        st = fpath.stat()
                        total_bytes += st.st_size
                        file_count += 1
                    except OSError:
                        continue
        except OSError:
            pass
        return total_bytes, file_count

    @staticmethod
    def _clear_directory_contents(directory: Path) -> tuple[int, int]:
        """Remove regular files and subdirectories inside directory while keeping directory itself."""
        if not directory.is_dir() or directory.is_symlink():
            return 0, 0
        try:
            resolved_root = directory.resolve()
        except OSError:
            return 0, 0
        deleted_files = 0
        freed_bytes = 0
        try:
            for dirpath, dirnames, filenames in os.walk(directory, topdown=False, followlinks=False):
                cur = Path(dirpath)
                try:
                    if cur.is_symlink() or not cur.resolve().is_relative_to(resolved_root):
                        continue
                except OSError:
                    continue
                for fname in filenames:
                    fpath = cur / fname
                    try:
                        if fpath.is_symlink():
                            # Unlink the symlink entry itself without touching its target.
                            fpath.unlink()
                            deleted_files += 1
                            continue
                        size = fpath.stat().st_size
                        fpath.unlink()
                        deleted_files += 1
                        freed_bytes += size
                    except OSError:
                        continue
                for dname in dirnames:
                    dpath = cur / dname
                    if dpath.is_symlink():
                        continue
                    try:
                        dpath.rmdir()
                    except OSError:
                        continue
        except OSError:
            pass
        return deleted_files, freed_bytes

    def _evict_recoverable_lru_locked(
        self,
        *,
        deficit: int | None,
        target_free: int | None,
        other_reserved: int,
        protected: set[Path],
        evict_all: bool = False,
    ) -> tuple[list[dict], int]:
        inv = self.scan_inventory(require_verified=True, include_paths=True)
        verified_paths: set[Path] = set(inv.get("verified_paths") or ())
        candidates = []
        raw_entries = inv.get("recoverable_entries")
        if raw_entries is not None:
            for item, path, _ in raw_entries:
                if path is None or path in protected:
                    continue
                try:
                    if path.resolve() not in verified_paths:
                        continue
                except OSError:
                    continue
                candidates.append((item, path))
        else:
            for item in inv.get("recoverable_models") or []:
                path = self._existing_model_path(item["category"], item["name"])
                if path is None or path in protected:
                    continue
                try:
                    if path.resolve() not in verified_paths:
                        continue
                except OSError:
                    continue
                candidates.append((item, path))
        candidates.sort(
            key=lambda pair: (
                float(pair[0].get("last_used_at") or 0.0),
                -int(pair[0].get("size") or 0),
                pair[0]["category"],
                pair[0]["name"],
            )
        )
        evicted: list[dict] = []
        freed_estimated = 0
        for item, path in candidates:
            if not evict_all:
                if deficit is not None and freed_estimated >= deficit:
                    break
                if target_free is not None:
                    try:
                        if shutil.disk_usage(self.partials).free - other_reserved >= target_free:
                            break
                    except OSError:
                        pass
            try:
                if self.model_dir.is_symlink() or path.is_symlink() or not path.is_file():
                    continue
                cur_stamp = self.stamp(path)
            except OSError:
                continue
            src = item.get("source") if isinstance(item.get("source"), dict) else None
            matched, strongly_verified, dirty = self._local_matches_record(
                path,
                cur_stamp,
                expected_size=item.get("size"),
                expected_sha256=item.get("sha256"),
                expected_md5=item.get("md5"),
                expected_url=src.get("download_url") if src else None,
                has_drive=bool(item.get("drive_file_id")),
                allow_unhashed_drive=False,
            )
            if dirty:
                self._save_hash_cache()
            if not matched or not strongly_verified:
                continue
            try:
                removed_bytes, skip_reason = self._delete_model_if_unprotected(
                    path,
                    category=item["category"],
                    name=item["name"],
                    extra_protected=protected,
                )
            except (ModelError, OSError):
                continue
            if skip_reason == "queue_unknown":
                break
            if skip_reason is not None or removed_bytes <= 0:
                continue
            freed_estimated += removed_bytes
            evicted.append({
                "category": item["category"],
                "name": item["name"],
                "size": removed_bytes,
                "last_used_at": item.get("last_used_at"),
            })
        if evicted:
            try:
                self.scan_inventory()
            except Exception:
                pass
        return evicted, freed_estimated

    def evict_for_space(
        self,
        needed: int,
        *,
        protected: set[Path] | None = None,
        scratch: Path | None = None,
        allow_evict: bool = True,
    ) -> dict:
        needed = max(0, int(needed))
        hard_required = RESERVE + needed
        target_free = max(RESERVE, self.min_free_bytes) + needed
        with self._state_lock:
            other_reserved = sum(
                amount for path, amount in self._reserved_bytes.items() if path != scratch
            )
        free = shutil.disk_usage(self.partials).free
        if not allow_evict or not self.auto_cleanup_enabled:
            if free - other_reserved < hard_required:
                raise DiskSpaceError()
            return {"evicted": [], "freed_bytes": 0, "partials_deleted": 0, "unloaded_models": False}
        if free - other_reserved >= target_free:
            return {"evicted": [], "freed_bytes": 0, "partials_deleted": 0, "unloaded_models": False}

        with self._evict_lock:
            with self._state_lock:
                other_reserved = sum(
                    amount for path, amount in self._reserved_bytes.items() if path != scratch
                )
            free = shutil.disk_usage(self.partials).free
            if free - other_reserved >= target_free:
                return {"evicted": [], "freed_bytes": 0, "partials_deleted": 0, "unloaded_models": False}
            deficit = target_free - (free - other_reserved)
            partials_deleted, partials_freed = self._clean_orphan_partials()
            freed_estimated = partials_freed
            free_after = shutil.disk_usage(self.partials).free
            evicted: list[dict] = []
            unloaded = False
            if freed_estimated < deficit and free_after - other_reserved < target_free:
                active_protected, running_count, _, queue_known = self._active_model_paths(protected)
                if not queue_known:
                    LOG.warning("Skipping local auto-eviction because ComfyUI queue state could not be verified")
                else:
                    remaining_deficit = max(0, deficit - freed_estimated)
                    evicted, models_freed = self._evict_recoverable_lru_locked(
                        deficit=remaining_deficit,
                        target_free=target_free,
                        other_reserved=other_reserved,
                        protected=active_protected,
                    )
                    freed_estimated += models_freed
                    free_after = shutil.disk_usage(self.partials).free
                    if (
                        evicted
                        and free_after - other_reserved < hard_required
                        and self._unload_fn is not None
                    ):
                        live_running, _, live_queue_known = self._query_comfy_queue()
                        if len(live_running) == 0 and live_queue_known:
                            try:
                                self._unload_fn()
                                unloaded = True
                                time.sleep(0.2)
                                free_after = shutil.disk_usage(self.partials).free
                            except Exception:
                                LOG.warning("Failed to unload ComfyUI models after auto-eviction", exc_info=True)
            if evicted or partials_deleted:
                LOG.info(
                    "local auto-cleanup evicted=%d partials=%d freed_estimated=%d free_after=%d target_free=%d unloaded=%s",
                    len(evicted),
                    partials_deleted,
                    freed_estimated,
                    free_after,
                    target_free,
                    unloaded,
                )
            if free_after - other_reserved < hard_required:
                raise DiskSpaceError()
            return {
                "evicted": evicted,
                "freed_bytes": freed_estimated,
                "partials_deleted": partials_deleted,
                "unloaded_models": unloaded,
            }

    def storage_overview(self) -> dict:
        inv = self.scan_inventory(require_verified=True, include_paths=True)
        active_protected, running_count, pending_count, queue_known = self._active_model_paths()
        du = shutil.disk_usage(self.partials)
        recoverable_rows = []
        recoverable_bytes = 0
        rec_entries = inv.get("recoverable_entries")
        if rec_entries is not None:
            rec_iter = rec_entries
        else:
            rec_iter = [
                (item, self._existing_model_path(item["category"], item["name"]), None)
                for item in (inv.get("recoverable_models") or [])
            ]
        for item, path, rel_posix in rec_iter:
            if path is None:
                continue
            try:
                size = path.stat().st_size
            except OSError:
                continue
            if rel_posix is None:
                try:
                    rel_posix = path.relative_to(self.model_dir).as_posix()
                except ValueError:
                    rel_posix = f"{item['category']}/{item['name']}"
            recoverable_bytes += size
            recoverable_rows.append({
                "category": item["category"],
                "name": item["name"],
                "rel_path": rel_posix,
                "size": size,
                "last_used_at": item.get("last_used_at"),
                "active": path in active_protected,
                "drive_backed": bool(item.get("drive_file_id")),
                "source_backed": bool(item.get("source")),
            })
        recoverable_rows.sort(
            key=lambda row: (-float(row.get("last_used_at") or 0.0), row["category"], row["name"], row.get("rel_path") or "")
        )

        wild_rows = []
        wild_bytes = 0
        w_entries = inv.get("wild_entries")
        if w_entries is not None:
            wild_iter = w_entries
        else:
            wild_iter = []
            for rel_key in inv.get("wild_models") or []:
                split = _split_model_relpath(rel_key)
                if not split:
                    continue
                cat, name = split
                wild_iter.append((cat, name, self._existing_model_path(cat, name), None))
        for cat, name, path, rel_posix in wild_iter:
            if path is None:
                continue
            try:
                st = path.stat()
            except OSError:
                continue
            if rel_posix is None:
                try:
                    rel_posix = path.relative_to(self.model_dir).as_posix()
                except ValueError:
                    rel_posix = f"{cat}/{name}"
            wild_bytes += st.st_size
            wild_rows.append({
                "category": cat,
                "name": name,
                "rel_path": rel_posix,
                "size": st.st_size,
                "last_used_at": round(st.st_mtime, 3),
                "active": path in active_protected,
            })
        wild_rows.sort(key=lambda row: (row["category"], row["name"], row.get("rel_path") or ""))

        partials = self._list_orphan_partials()
        partials_bytes = sum(size for _, size in partials)
        temp_bytes, temp_count = self._dir_stats(self._temp_dir)
        hf_bytes = 0
        hf_count = 0
        for hf_dir in self._hf_safe_cache_dirs():
            b, c = self._dir_stats(hf_dir)
            hf_bytes += b
            hf_count += c

        return {
            "disk": {
                "total_bytes": int(du.total),
                "used_bytes": int(du.used),
                "free_bytes": int(du.free),
                "reserve_bytes": RESERVE,
                "auto_cleanup_enabled": self.auto_cleanup_enabled,
                "min_free_gb": self.min_free_gb,
                "min_free_bytes": self.min_free_bytes,
            },
            "summary": {
                "recoverable_models_bytes": recoverable_bytes,
                "recoverable_models_count": len(recoverable_rows),
                "wild_models_bytes": wild_bytes,
                "wild_models_count": len(wild_rows),
                "partial_transfers_bytes": partials_bytes,
                "partial_transfers_count": len(partials),
                "comfy_temp_bytes": temp_bytes,
                "comfy_temp_count": temp_count,
                "hf_cache_bytes": hf_bytes,
                "hf_cache_count": hf_count,
            },
            "recoverable_models": recoverable_rows,
            "wild_models": wild_rows,
            "comfy_queue_busy": running_count > 0 or pending_count > 0,
            "comfy_queue_running": running_count,
            "comfy_queue_pending": pending_count,
            "comfy_queue_known": queue_known,
        }

    def cleanup_storage(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ModelError("清理请求必须是有效的 JSON 对象")
        raw_models = payload.get("models")
        if raw_models is not None and (not isinstance(raw_models, list) or len(raw_models) > 256):
            raise ModelError("models 必须是至多 256 项的数组")
        allow_wild = payload.get("allow_wild") is True
        clean_partials = payload.get("clean_partials") is True
        clean_comfy_temp = payload.get("clean_comfy_temp") is True
        clean_hf_cache = payload.get("clean_hf_cache") is True
        unload_after = payload.get("unload_models_after") is True
        evict_lru = payload.get("evict_recoverable_lru")
        if evict_lru is not None and not isinstance(evict_lru, dict):
            raise ModelError("evict_recoverable_lru 必须是 JSON 对象")
        if not any((raw_models, evict_lru is not None, clean_partials, clean_comfy_temp, clean_hf_cache)):
            raise ModelError("请至少选择一项需要清理的内容")

        parsed_models: list[tuple[str, str, str | None, bool | None]] = []
        if raw_models:
            for entry in raw_models:
                if not isinstance(entry, dict) or not entry.get("category") or not entry.get("name"):
                    raise ModelError("每个待删除模型必须提供 category 与 name")
                rel_opt = entry.get("rel_path")
                parsed_rel = relative_path(str(rel_opt)) if isinstance(rel_opt, str) and rel_opt.strip() else None
                wild_hint = entry.get("wild") if isinstance(entry.get("wild"), bool) else None
                parsed_models.append((category_for(str(entry["category"])), relative_path(str(entry["name"])), parsed_rel, wild_hint))

        evict_all = False
        evict_target_free: int | None = None
        if evict_lru is not None:
            evict_all = evict_lru.get("all") is True
            if not evict_all:
                raw_gb = evict_lru.get("target_free_gb")
                if raw_gb is None:
                    target_gb = float(self.min_free_gb)
                else:
                    if isinstance(raw_gb, bool):
                        raise ModelError("target_free_gb 必须是数字")
                    try:
                        target_gb = float(raw_gb)
                    except (TypeError, ValueError):
                        raise ModelError("target_free_gb 必须是数字") from None
                    if not math.isfinite(target_gb) or target_gb <= 0 or target_gb > 1000:
                        raise ModelError("target_free_gb 必须在 (0, 1000] 之间")
                evict_target_free = int(target_gb * 1024**3)

        with self._evict_lock:
            disk_free_before = int(shutil.disk_usage(self.partials).free)
            with self._state_lock:
                other_reserved = sum(self._reserved_bytes.values())
            active_protected, running_count, _, queue_known = self._active_model_paths()
            deleted_models: list[dict] = []
            skipped_active: list[dict] = []
            warnings: list[str] = []
            freed_estimated = 0
            partials_deleted = 0
            temp_deleted = 0
            hf_deleted = 0

            requested: list[tuple[str, str, Path, bool]] = []
            if parsed_models:
                inv = self.scan_inventory(require_verified=True, include_paths=True)
                verified_paths: set[Path] = set(inv.get("verified_paths") or ())
                seen_paths: set[Path] = set()
                for cat, name, parsed_rel, wild_hint in parsed_models:
                    candidates = self._resolve_model_candidates(cat, name)
                    existing_candidates: list[Path] = []
                    for cand in candidates:
                        try:
                            if cand.is_file() and not cand.is_symlink():
                                existing_candidates.append(cand)
                        except OSError:
                            continue
                    path: Path | None = None
                    if parsed_rel is not None:
                        for cand in existing_candidates:
                            try:
                                if cand.relative_to(self.model_dir).as_posix() == parsed_rel:
                                    path = cand
                                    break
                            except ValueError:
                                continue
                    elif existing_candidates:
                        def _is_verified(p: Path) -> bool:
                            try:
                                return p.resolve() in verified_paths
                            except OSError:
                                return False

                        if not allow_wild or wild_hint is False:
                            path = next((p for p in existing_candidates if _is_verified(p)), existing_candidates[0])
                        elif wild_hint is True:
                            path = next((p for p in existing_candidates if not _is_verified(p)), existing_candidates[0])
                        else:
                            path = existing_candidates[0]
                    if path is None or path in seen_paths:
                        continue
                    seen_paths.add(path)
                    try:
                        resolved_path = path.resolve()
                    except OSError:
                        resolved_path = None
                    is_wild = resolved_path is None or resolved_path not in verified_paths
                    if is_wild and not allow_wild:
                        raise ModelError(f"模型 {cat}/{name} 未登记在模型库（野模型），删除后无法自动恢复，请勾选确认后重试")
                    requested.append((cat, name, path, is_wild))

            queue_unknown_warned = False
            if requested:
                if not queue_known:
                    warnings.append("ComfyUI 队列状态未知，为避免误删运行或排队中的模型已跳过模型删除")
                    queue_unknown_warned = True
                    for cat, name, _, _ in requested:
                        skipped_active.append({"category": cat, "name": name, "reason": "ComfyUI 队列状态未知，已跳过删除"})
                else:
                    for cat, name, path, is_wild in requested:
                        if path in active_protected:
                            skipped_active.append({"category": cat, "name": name, "reason": "正在下载或被当前任务占用"})
                            continue
                        try:
                            removed, skip_reason = self._delete_model_if_unprotected(path, category=cat, name=name)
                        except OSError:
                            continue
                        if skip_reason == "queue_unknown":
                            if not queue_unknown_warned:
                                warnings.append("ComfyUI 队列状态未知，为避免误删运行或排队中的模型已跳过模型删除")
                                queue_unknown_warned = True
                            skipped_active.append({"category": cat, "name": name, "reason": "ComfyUI 队列状态未知，已跳过删除"})
                            continue
                        if skip_reason is not None:
                            skipped_active.append({"category": cat, "name": name, "reason": "正在下载或被当前任务占用"})
                            continue
                        if removed > 0:
                            freed_estimated += removed
                            deleted_models.append({"category": cat, "name": name, "size": removed, "wild": is_wild})

            if clean_partials:
                partials_deleted, p_freed = self._clean_orphan_partials()
                freed_estimated += p_freed

            if clean_comfy_temp:
                live_running, _, live_queue_known = self._query_comfy_queue()
                if len(live_running) > 0 or not live_queue_known:
                    warnings.append("ComfyUI 存在运行中任务（或队列状态未知），已跳过 temp 临时目录清理")
                else:
                    temp_deleted, t_freed = self._clear_directory_contents(self._temp_dir)
                    freed_estimated += t_freed

            if clean_hf_cache:
                for hf_dir in self._hf_safe_cache_dirs():
                    cnt, h_freed = self._clear_directory_contents(hf_dir)
                    hf_deleted += cnt
                    freed_estimated += h_freed

            if evict_lru is not None:
                fresh_protected, _, _, live_queue_known = self._active_model_paths()
                if not live_queue_known:
                    if not queue_unknown_warned:
                        warnings.append("ComfyUI 队列状态未知，为避免误删运行或排队中的模型已跳过模型清理")
                else:
                    deficit = None
                    if not evict_all and evict_target_free is not None:
                        cur_free = int(shutil.disk_usage(self.partials).free)
                        deficit = max(0, evict_target_free - (cur_free - other_reserved))
                    if evict_all or (deficit is not None and deficit > 0):
                        evicted_rows, lru_freed = self._evict_recoverable_lru_locked(
                            deficit=deficit,
                            target_free=evict_target_free,
                            other_reserved=other_reserved,
                            protected=fresh_protected,
                            evict_all=evict_all,
                        )
                        for row in evicted_rows:
                            deleted_models.append({**row, "wild": False})
                        freed_estimated += lru_freed

            unloaded_models = False
            if unload_after and deleted_models and self._unload_fn is not None:
                live_running, _, live_queue_known = self._query_comfy_queue()
                if len(live_running) > 0 or not live_queue_known:
                    warnings.append("ComfyUI 存在运行中任务（或队列状态未知），已跳过显存卸载；若空间未立即释放请待任务结束后点击「释放显存与节点缓存」")
                else:
                    try:
                        self._unload_fn()
                        unloaded_models = True
                        time.sleep(0.2)
                    except Exception:
                        warnings.append("释放 ComfyUI 显存缓存失败，若空间未立即回收请手动释放显存缓存")

            if deleted_models:
                try:
                    self.scan_inventory()
                except Exception:
                    pass

            disk_free_after = int(shutil.disk_usage(self.partials).free)
            overview = self.storage_overview()
            return {
                "deleted_models": deleted_models,
                "deleted_models_count": len(deleted_models),
                "partials_deleted": partials_deleted,
                "temp_files_deleted": temp_deleted,
                "hf_cache_files_deleted": hf_deleted,
                "freed_bytes_estimated": freed_estimated,
                "disk_free_before": disk_free_before,
                "disk_free_after": disk_free_after,
                "skipped_active": skipped_active,
                "unloaded_models": unloaded_models,
                "warnings": warnings,
                "storage": overview,
            }

    def ensure_space(
        self,
        needed,
        *,
        scratch: Path | None = None,
        allow_evict: bool = True,
        protected: set[Path] | None = None,
        evictions_out: list[dict] | None = None,
    ):
        needed = max(0, int(needed))
        hard_required = RESERVE + needed
        soft_required = max(RESERVE, self.min_free_bytes) + needed if (allow_evict and self.auto_cleanup_enabled) else hard_required
        with self._state_lock:
            other_reserved = sum(
                amount for path, amount in self._reserved_bytes.items() if path != scratch
            )
            free = shutil.disk_usage(self.partials).free
            if free - other_reserved >= soft_required:
                if scratch is not None:
                    self._reserved_bytes[scratch] = needed
                return
            if not allow_evict or not self.auto_cleanup_enabled:
                raise DiskSpaceError()

        evict_result = self.evict_for_space(
            needed,
            protected=protected,
            scratch=scratch,
            allow_evict=True,
        )
        if evictions_out is not None and evict_result["evicted"]:
            evictions_out.extend(evict_result["evicted"])
        with self._state_lock:
            other_reserved = sum(
                amount for path, amount in self._reserved_bytes.items() if path != scratch
            )
            free = shutil.disk_usage(self.partials).free
            if free - other_reserved < hard_required:
                raise DiskSpaceError()
            if scratch is not None:
                self._reserved_bytes[scratch] = needed

    def _release_reserved(self, scratch: Path) -> None:
        with self._state_lock:
            self._reserved_bytes.pop(scratch, None)

    def _consume_single_response(
        self,
        response,
        scratch: Path,
        plan,
        update,
        state: dict,
        *,
        offset: int,
        need_sha256: bool,
        need_md5: bool,
        attempt: int,
        deadline: float,
        allow_evict: bool = True,
        protected: set[Path] | None = None,
        evictions_out: list[dict] | None = None,
    ) -> None:
        if response.headers.get("content-type", "").split(";")[0] in {"text/html", "application/json", "text/plain"}:
            raise ModelError("来源未返回模型文件，请填写具体文件下载地址")
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            raise ModelError("来源返回了不受支持的压缩传输")
        current_etag = response.headers.get("etag")
        current_resource = response.extensions.get("studio_source_resource")
        if response.status_code == 206:
            bounds = RANGE.fullmatch(response.headers.get("content-range", ""))
            if (not bounds or int(bounds[1]) != offset or int(bounds[2]) + 1 != int(bounds[3])
                    or current_etag != state["etag"] or current_resource != state["resource"]):
                state["etag"] = None
                raise ModelError("来源续传身份已变化，重新下载")
            declared = int(bounds[3])
        elif response.status_code == 200:
            offset = state["written"] = 0
            state["sha"] = hashlib.sha256() if need_sha256 else None
            state["md5"] = hashlib.md5(usedforsecurity=False) if need_md5 else None
            state["aligned"] = True
            declared = int(response.headers.get("content-length") or 0)
        else:
            state["etag"] = None
            raise ModelError("来源不接受续传，重新下载")
        expected = plan["size"]
        if expected and declared and expected != declared:
            raise ModelError("下载文件大小与登记值不符")
        total = expected or declared
        if not total or offset >= total:
            raise ModelError("来源未提供可校验的完整文件大小")
        state["total"] = total
        state["etag"] = current_etag if current_etag and current_etag.startswith('"') else None
        state["resource"] = current_resource
        if offset == 0:
            scratch.unlink(missing_ok=True)
        self.ensure_space(
            total - offset,
            scratch=scratch,
            allow_evict=allow_evict,
            protected=protected,
            evictions_out=evictions_out,
        )
        next_space_check = state["written"] + 32 * CHUNK
        with scratch.open("ab" if offset else "wb") as output:
            for chunk in response.iter_raw(CHUNK):
                if time.monotonic() >= deadline:
                    raise ModelError("单个模型下载超过 60 分钟，请检查来源或改用 Drive 挂载")
                if state["written"] + len(chunk) > total:
                    raise ModelError("下载内容超过声明的文件大小")
                if state["written"] >= next_space_check:
                    self.ensure_space(
                        max(len(chunk), total - state["written"]),
                        scratch=scratch,
                        allow_evict=allow_evict,
                        protected=protected,
                        evictions_out=evictions_out,
                    )
                    next_space_check = state["written"] + 32 * CHUNK
                output.write(chunk)
                if state["aligned"]:
                    if state["sha"] is not None:
                        state["sha"].update(chunk)
                    if state["md5"] is not None:
                        state["md5"].update(chunk)
                state["written"] += len(chunk)
                update(bytes=state["written"], total=total, attempt=attempt + 1)
            output.flush()
            os.fsync(output.fileno())

    def _transfer_single(
        self,
        source: SourceHTTP,
        url,
        scratch: Path,
        plan,
        update,
        *,
        drive_token=None,
        deadline: float,
        allow_evict: bool = True,
        protected: set[Path] | None = None,
        evictions_out: list[dict] | None = None,
        initial_response=None,
    ) -> tuple[int, str | None, str | None]:
        need_sha256 = bool(plan["sha256"])
        need_md5 = bool(plan["md5"])
        state = {
            "etag": None,
            "resource": None,
            "written": 0,
            "total": plan["size"],
            "sha": hashlib.sha256() if need_sha256 else None,
            "md5": hashlib.md5(usedforsecurity=False) if need_md5 else None,
            "aligned": True,
        }
        update(download_mode=DOWNLOAD_MODE_SINGLE, streams=1)
        for attempt in range(3):
            offset = state["written"] if state["etag"] else 0
            if offset == 0:
                state["sha"] = hashlib.sha256() if need_sha256 else None
                state["md5"] = hashlib.md5(usedforsecurity=False) if need_md5 else None
                state["aligned"] = True
            try:
                if initial_response is not None and attempt == 0:
                    resp = initial_response
                    initial_response = None
                    try:
                        self._consume_single_response(
                            resp,
                            scratch,
                            plan,
                            update,
                            state,
                            offset=offset,
                            need_sha256=need_sha256,
                            need_md5=need_md5,
                            attempt=attempt,
                            deadline=deadline,
                            allow_evict=allow_evict,
                            protected=protected,
                            evictions_out=evictions_out,
                        )
                    finally:
                        try:
                            resp.close()
                        except Exception:
                            pass
                else:
                    with source.stream(url, offset=offset, validator=state["etag"], drive_token=drive_token) as response:
                        self._consume_single_response(
                            response,
                            scratch,
                            plan,
                            update,
                            state,
                            offset=offset,
                            need_sha256=need_sha256,
                            need_md5=need_md5,
                            attempt=attempt,
                            deadline=deadline,
                            allow_evict=allow_evict,
                            protected=protected,
                            evictions_out=evictions_out,
                        )
                if state["written"] == state["total"]:
                    break
                raise ModelError("模型下载中断")
            except DiskSpaceError:
                raise
            except (ModelError, httpx.HTTPError, ValueError) as exc:
                if isinstance(exc, ModelError):
                    msg = str(exc)
                    non_retryable = any(
                        token in msg
                        for token in (
                            "访问被拒绝",
                            "未找到",
                            "无效或已过期",
                            "未返回模型文件",
                            "大小与登记值不符",
                            "压缩传输",
                            "下载内容超过声明",
                            "内部、保留或本地网络",
                            "HTTP 401",
                            "HTTP 403",
                            "HTTP 404",
                        )
                    )
                    if non_retryable:
                        raise
                if attempt == 2:
                    raise ModelError(str(exc) if isinstance(exc, ModelError) else "模型下载连接中断") from None
                if state["written"] == state["total"]:
                    state["etag"] = None
                time.sleep(1 + attempt)
        if state["aligned"] and state["written"] == state["total"]:
            digest = state["sha"].hexdigest() if state["sha"] is not None else None
            md5 = state["md5"].hexdigest() if state["md5"] is not None else None
        else:
            digest, md5 = self.file_hashes(scratch, need_sha256=need_sha256, need_md5=need_md5)
        return state["written"], digest, md5

    def _transfer_segmented(
        self,
        source: SourceHTTP,
        url,
        scratch: Path,
        plan,
        update,
        *,
        drive_token=None,
        deadline: float,
        allow_evict: bool = True,
        protected: set[Path] | None = None,
        evictions_out: list[dict] | None = None,
    ) -> tuple[int, str | None, str | None]:
        """6-way concurrent HTTP Range (206) segmented download with one-shot redirect
        resolution (e.g. Civitai -> R2 CDN), pipelined sequential hashing, and clean fallback."""
        if not hasattr(os, "pwrite"):
            raise _RangeFallback("os.pwrite unavailable")

        with source.stream(
            url,
            offset=0,
            end=0,
            drive_token=drive_token,
            keep_alive=False,
            allow_statuses={200, 206, 405, 416, 501},
        ) as probe_resp:
            if probe_resp.status_code == 200:
                LOG.info("Upstream ignored Range probe (HTTP 200); streaming directly on single-stream path")
                return self._transfer_single(
                    source,
                    url,
                    scratch,
                    plan,
                    update,
                    drive_token=drive_token,
                    deadline=deadline,
                    allow_evict=allow_evict,
                    protected=protected,
                    evictions_out=evictions_out,
                    initial_response=probe_resp,
                )
            probe = {
                "status_code": probe_resp.status_code,
                "content_range": probe_resp.headers.get("content-range", ""),
                "content_length": probe_resp.headers.get("content-length", ""),
                "content_type": probe_resp.headers.get("content-type", ""),
                "content_encoding": probe_resp.headers.get("content-encoding", "identity"),
                "etag": probe_resp.headers.get("etag"),
                "resource": probe_resp.extensions.get("studio_source_resource"),
                "final_url": probe_resp.extensions.get("studio_source_final_url") or url,
                "final_host": probe_resp.extensions.get("studio_source_final_host") or "",
                "initial_host": probe_resp.extensions.get("studio_source_initial_host") or "",
            }
            if probe_resp.status_code == 206 and (probe_resp.headers.get("content-length") or "").strip() == "1":
                try:
                    probe_resp.read()
                except httpx.HTTPError:
                    pass
        status_code = probe["status_code"]
        if status_code in _RANGE_UNSUPPORTED_STATUSES:
            raise _RangeFallback(f"probe returned HTTP {status_code}")
        ctype = (probe.get("content_type") or "").split(";")[0].strip().lower()
        if ctype in {"text/html", "application/json", "text/plain"}:
            raise ModelError("来源未返回模型文件，请填写具体文件下载地址")
        if (probe.get("content_encoding") or "identity").strip().lower() != "identity":
            raise ModelError("来源返回了不受支持的压缩传输")
        if status_code != 206:
            raise _RangeFallback(f"probe returned unexpected HTTP {status_code}")
        bounds = RANGE.fullmatch((probe.get("content_range") or "").strip())
        if not bounds or int(bounds[1]) != 0 or int(bounds[2]) != 0:
            raise _RangeFallback("probe returned invalid Content-Range")
        declared = int(bounds[3])
        expected = plan["size"]
        if expected and declared and expected != declared:
            raise ModelError("下载文件大小与登记值不符")
        total = expected or declared
        if not total or total < self.download_min_parallel_bytes:
            raise _RangeFallback("file size below parallel threshold")

        self.ensure_space(
            total,
            scratch=scratch,
            allow_evict=allow_evict,
            protected=protected,
            evictions_out=evictions_out,
        )

        raw_etag = probe.get("etag")
        etag = raw_etag if isinstance(raw_etag, str) and raw_etag.startswith('"') else None
        redirected = bool(probe.get("final_host") and probe.get("final_host") != probe.get("initial_host"))
        worker_url_box = [probe.get("final_url") or url]
        worker_drive_token = None if redirected else drive_token

        concurrency = max(2, min(self.download_concurrency, MAX_DOWNLOAD_CONCURRENCY))
        seg_size = self.download_segment_bytes
        if total < seg_size * concurrency:
            seg_size = max(1, math.ceil(total / concurrency))
        segments = [
            (idx, idx * seg_size, min(total, (idx + 1) * seg_size) - 1)
            for idx in range((total + seg_size - 1) // seg_size)
        ]
        effective_workers = min(concurrency, len(segments))
        update(download_mode=DOWNLOAD_MODE_RANGE6, streams=effective_workers, bytes=0, total=total, attempt=1)

        need_sha256 = bool(plan["sha256"])
        need_md5 = bool(plan["md5"])
        use_pipelined_verify = (need_sha256 or need_md5) and hasattr(os, "pread")

        scratch.unlink(missing_ok=True)
        try:
            fd = os.open(str(scratch), os.O_CREAT | os.O_TRUNC | os.O_RDWR, 0o600)
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                raise DiskSpaceError() from None
            raise

        progress_lock = threading.Lock()
        refresh_lock = threading.Lock()
        verify_cond = threading.Condition()
        completed_segs: set[int] = set()
        download_done = [False]
        abort_event = threading.Event()
        fallback_event = threading.Event()
        done_bytes = [0]
        verify_result: list[tuple[str | None, str | None, int]] = []
        verify_err: list[BaseException | None] = [None]
        verifier_thread: threading.Thread | None = None
        seg_client: httpx.Client | None = None
        if isinstance(getattr(source.client, "_transport", None), httpx.HTTPTransport):
            seg_client = httpx.Client(
                timeout=source.client.timeout,
                follow_redirects=False,
                trust_env=False,
                limits=httpx.Limits(max_connections=effective_workers + 4, max_keepalive_connections=effective_workers + 4),
            )
            seg_source = SourceHTTP(source.tokens, client=seg_client, resolver=source.resolver)
        else:
            seg_source = source

        try:
            try:
                os.ftruncate(fd, total)
            except OSError as exc:
                if exc.errno == errno.ENOSPC:
                    raise DiskSpaceError() from None
                raise

            if use_pipelined_verify:
                def _verify_worker() -> None:
                    sha = hashlib.sha256() if need_sha256 else None
                    md5 = hashlib.md5(usedforsecurity=False) if need_md5 else None
                    next_idx = 0
                    hashed_bytes = 0
                    try:
                        while next_idx < len(segments):
                            with verify_cond:
                                while next_idx not in completed_segs and not abort_event.is_set() and not download_done[0]:
                                    verify_cond.wait(timeout=0.5)
                                if abort_event.is_set():
                                    return
                                if next_idx not in completed_segs:
                                    if download_done[0]:
                                        return
                                    continue
                                completed_segs.discard(next_idx)
                            _, seg_start, seg_end = segments[next_idx]
                            offset = seg_start
                            remaining = seg_end - seg_start + 1
                            while remaining > 0:
                                if abort_event.is_set():
                                    return
                                block = os.pread(fd, min(HASH_CHUNK, remaining), offset)
                                if not block:
                                    raise OSError("unexpected EOF while verifying segment")
                                if sha is not None:
                                    sha.update(block)
                                if md5 is not None:
                                    md5.update(block)
                                offset += len(block)
                                remaining -= len(block)
                                hashed_bytes += len(block)
                            next_idx += 1
                        verify_result.append((
                            sha.hexdigest() if sha is not None else None,
                            md5.hexdigest() if md5 is not None else None,
                            hashed_bytes,
                        ))
                    except BaseException as exc:  # noqa: BLE001
                        verify_err[0] = exc

                verifier_thread = threading.Thread(
                    target=_verify_worker,
                    name="studio-range-verify",
                    daemon=True,
                )
                verifier_thread.start()

            def _write_at(pos: int, data: bytes) -> None:
                view = memoryview(data)
                written_local = 0
                while written_local < len(view):
                    try:
                        n = os.pwrite(fd, view[written_local:], pos + written_local)
                    except OSError as exc:
                        if exc.errno == errno.ENOSPC:
                            raise DiskSpaceError() from None
                        raise
                    if n <= 0:
                        raise OSError("short pwrite while writing model segment")
                    written_local += n

            def _refresh_redirect_url(stale_url: str) -> None:
                with refresh_lock:
                    if worker_url_box[0] != stale_url:
                        return
                    refreshed = source.probe_range(url, drive_token=drive_token)
                    if refreshed["status_code"] != 206:
                        raise _RangeFallback(f"refreshed probe returned HTTP {refreshed['status_code']}")
                    ref_bounds = RANGE.fullmatch((refreshed.get("content_range") or "").strip())
                    if not ref_bounds or int(ref_bounds[3]) != total:
                        fallback_event.set()
                        raise _RangeFallback("来源续传身份已变化，回退重下")
                    ref_etag = refreshed.get("etag")
                    if etag and ref_etag and ref_etag != etag:
                        fallback_event.set()
                        raise _RangeFallback("来源续传身份已变化，回退重下")
                    worker_url_box[0] = refreshed.get("final_url") or url

            def _fetch_segment(seg: tuple[int, int, int]) -> None:
                idx, seg_start, seg_end = seg
                pos = seg_start
                for attempt in range(4):
                    if pos > seg_end:
                        break
                    if abort_event.is_set() or fallback_event.is_set():
                        return
                    if time.monotonic() >= deadline:
                        raise ModelError("单个模型下载超过 60 分钟，请检查来源或改用 Drive 挂载")
                    cur_url = worker_url_box[0]
                    try:
                        with self._range_sem:
                            with seg_source.stream(
                                cur_url,
                                offset=pos,
                                end=seg_end,
                                validator=etag,
                                drive_token=worker_drive_token,
                                keep_alive=True,
                                allow_statuses={200, 206, 400, 401, 403, 405, 416, 429, 500, 501, 502, 503, 504},
                            ) as response:
                                code = response.status_code
                                if code in _RANGE_UNSUPPORTED_STATUSES:
                                    fallback_event.set()
                                    raise _RangeFallback(f"segment {idx} returned HTTP {code}")
                                if code in {400, 401, 403}:
                                    if redirected and attempt < 3:
                                        _refresh_redirect_url(cur_url)
                                        continue
                                    source.check(response)
                                if code in _RETRYABLE_RANGE_STATUSES:
                                    if attempt == 3:
                                        raise _RangeFallback(f"segment {idx} hit retryable HTTP {code}")
                                    time.sleep(0.5 * (attempt + 1))
                                    continue
                                if code != 206:
                                    source.check(response)
                                    raise _RangeFallback(f"segment {idx} returned HTTP {code}")
                                if (response.headers.get("content-encoding") or "identity").strip().lower() != "identity":
                                    raise ModelError("来源返回了不受支持的压缩传输")
                                seg_etag = response.headers.get("etag")
                                if etag and seg_etag and seg_etag != etag:
                                    fallback_event.set()
                                    raise _RangeFallback("来源续传身份已变化，回退重下")
                                seg_bounds = RANGE.fullmatch((response.headers.get("content-range") or "").strip())
                                if (
                                    not seg_bounds
                                    or int(seg_bounds[1]) != pos
                                    or int(seg_bounds[2]) != seg_end
                                    or int(seg_bounds[3]) != total
                                ):
                                    fallback_event.set()
                                    raise _RangeFallback(f"segment {idx} returned unexpected Content-Range")
                                for chunk in response.iter_raw(RANGE_CHUNK):
                                    if not chunk:
                                        continue
                                    if abort_event.is_set() or fallback_event.is_set():
                                        return
                                    if time.monotonic() >= deadline:
                                        raise ModelError("单个模型下载超过 60 分钟，请检查来源或改用 Drive 挂载")
                                    rem = (seg_end + 1) - pos
                                    if rem <= 0:
                                        break
                                    if len(chunk) > rem:
                                        raise ModelError("下载内容超过声明的文件大小")
                                    _write_at(pos, chunk)
                                    pos += len(chunk)
                                    with progress_lock:
                                        done_bytes[0] = min(total, done_bytes[0] + len(chunk))
                                        cur_done = done_bytes[0]
                                        update(bytes=cur_done, total=total, attempt=1)
                                    with self._state_lock:
                                        if scratch in self._reserved_bytes:
                                            self._reserved_bytes[scratch] = max(0, total - cur_done)
                        if pos > seg_end:
                            with verify_cond:
                                completed_segs.add(idx)
                                verify_cond.notify()
                            return
                        if attempt == 3:
                            raise _RangeFallback(f"segment {idx} ended early")
                        time.sleep(0.5 * (attempt + 1))
                    except (DiskSpaceError, _RangeFallback):
                        raise
                    except ModelError as exc:
                        # Retry transient connection drops wrapped by SourceHTTP; propagate hard errors.
                        if "网络连接中断" in str(exc) and attempt < 3:
                            time.sleep(0.5 * (attempt + 1))
                            continue
                        if "网络连接中断" in str(exc):
                            raise _RangeFallback("transient segment connection drop") from None
                        raise
                    except (httpx.HTTPError, OSError) as exc:
                        if isinstance(exc, OSError) and exc.errno == errno.ENOSPC:
                            raise DiskSpaceError() from None
                        if attempt == 3:
                            raise _RangeFallback(f"segment {idx} failed with {type(exc).__name__}") from None
                        time.sleep(0.5 * (attempt + 1))
                if pos <= seg_end:
                    raise _RangeFallback(f"segment {idx} incomplete after retries")

            first_exc: BaseException | None = None
            with ThreadPoolExecutor(max_workers=effective_workers, thread_name_prefix="studio-range") as pool:
                futures = [pool.submit(_fetch_segment, seg) for seg in segments]
                for fut in as_completed(futures):
                    try:
                        fut.result()
                    except BaseException as exc:  # noqa: BLE001
                        if first_exc is None:
                            first_exc = exc
                        abort_event.set()
                        with verify_cond:
                            verify_cond.notify_all()
                        for pending in futures:
                            pending.cancel()
            if first_exc is not None:
                raise first_exc
            if fallback_event.is_set():
                raise _RangeFallback("segment requested single-stream fallback")
            try:
                os.fsync(fd)
            except OSError as exc:
                if exc.errno == errno.ENOSPC:
                    raise DiskSpaceError() from None
                raise
            with verify_cond:
                download_done[0] = True
                verify_cond.notify_all()
            if verifier_thread is not None:
                verifier_thread.join()
        except BaseException:
            abort_event.set()
            with verify_cond:
                download_done[0] = True
                verify_cond.notify_all()
            if verifier_thread is not None:
                verifier_thread.join()
            raise
        finally:
            if seg_client is not None:
                try:
                    seg_client.close()
                except Exception:
                    pass
            os.close(fd)

        actual_size = scratch.stat().st_size
        if actual_size != total:
            raise ModelError("下载文件大小与登记值不符")
        if use_pipelined_verify and verify_err[0] is None and verify_result and verify_result[0][2] == total:
            digest, md5, _ = verify_result[0]
        else:
            digest, md5 = self.file_hashes(scratch, need_sha256=need_sha256, need_md5=need_md5)
        return actual_size, digest, md5

    def transfer(
        self,
        url,
        target,
        plan,
        update,
        *,
        drive_token=None,
        persist_provenance=False,
        allow_evict=True,
        protected: set[Path] | None = None,
        evictions_out: list[dict] | None = None,
    ):
        key = hashlib.sha256(str(target).encode()).hexdigest()
        scratch = self.partials / (key + ".partial")
        # Restart only within a transfer unless we can prove the partial's identity.
        scratch.unlink(missing_ok=True)
        source = SourceHTTP(self.tokens, client=self.client)
        total = plan["size"]
        try:
            self.ensure_space(
                total or CHUNK,
                scratch=scratch,
                allow_evict=allow_evict,
                protected=protected,
                evictions_out=evictions_out,
            )
            deadline = time.monotonic() + 3600
            use_segmented = (
                self.download_mode == DOWNLOAD_MODE_RANGE6
                and self.download_concurrency > 1
                and (total is None or total >= self.download_min_parallel_bytes)
            )
            written = 0
            digest = md5 = None
            if use_segmented:
                try:
                    written, digest, md5 = self._transfer_segmented(
                        source,
                        url,
                        scratch,
                        plan,
                        update,
                        drive_token=drive_token,
                        deadline=deadline,
                        allow_evict=allow_evict,
                        protected=protected,
                        evictions_out=evictions_out,
                    )
                except _RangeFallback as reason:
                    LOG.info("Segmented Range 206 download falling back to single-stream (%s)", reason)
                    scratch.unlink(missing_ok=True)
                    update(bytes=0, total=total or 0)
                    written, digest, md5 = self._transfer_single(
                        source,
                        url,
                        scratch,
                        plan,
                        update,
                        drive_token=drive_token,
                        deadline=deadline,
                        allow_evict=allow_evict,
                        protected=protected,
                        evictions_out=evictions_out,
                    )
            else:
                written, digest, md5 = self._transfer_single(
                    source,
                    url,
                    scratch,
                    plan,
                    update,
                    drive_token=drive_token,
                    deadline=deadline,
                    allow_evict=allow_evict,
                    protected=protected,
                    evictions_out=evictions_out,
                )
            if plan["sha256"] and digest != plan["sha256"]:
                raise ModelError("下载文件 SHA-256 不匹配，请核对版本和来源")
            split_target = _split_model_relpath(target.relative_to(self.model_dir).as_posix())
            target_category = split_target[0] if split_target else category_for(target.relative_to(self.model_dir).parts[0])
            if is_controlled_upscale_extension(target.name):
                validate_weight_file(scratch, target.name, written, model_type=target_category)
            elif not plan["sha256"] and not plan["md5"]:
                self.check_unpinned_format(scratch, target.suffix.lower(), written)
            if plan["md5"] and md5 != plan["md5"]:
                if drive_token:
                    raise ModelError("Drive 模型 MD5 不匹配，请检查文件是否已变更")
                raise ModelError("下载文件 MD5 不匹配，请核对版本和来源")
            # Atomic publication with no replacement of imported/loaded weights.
            try:
                self.publish(scratch, target)
            except FileExistsError:
                if not self.local_hit(target, plan):
                    raise ModelError("同路径已被其他写入占用，请核对模型文件") from None
            else:
                scratch.unlink()
                target_stamp = self.stamp(target)
                with self._state_lock:
                    self.hashes[target] = target_stamp, digest, plan["url"], md5
                self._save_hash_cache()
                if plan["url"] and (not plan["sha256"] or persist_provenance):
                    # Only a URL fingerprint is persisted. This lets a ComfyUI process
                    # restart reuse a complete URL-only file on the same instance.
                    provenance = self.partials / (key + ".json")
                    try:
                        with provenance.with_suffix(".tmp").open("w") as record:
                            json.dump({"stamp": target_stamp, "digest": hashlib.sha256(plan["url"].encode()).hexdigest()}, record)
                        provenance.with_suffix(".tmp").replace(provenance)
                    except OSError:
                        LOG.warning("Could not save model provenance for process restart")
        finally:
            self._release_reserved(scratch)
            scratch.unlink(missing_ok=True)

    def publish(self, scratch, target):
        # Dirfds prevent a symlink swap between path validation and publication.
        flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        self.model_dir.mkdir(exist_ok=True)
        parent = os.open(self.model_dir, flags)
        try:
            for component in target.relative_to(self.model_dir).parts[:-1]:
                try:
                    os.mkdir(component, dir_fd=parent)
                except FileExistsError:
                    pass
                child = os.open(component, flags, dir_fd=parent)
                os.close(parent)
                parent = child
            os.link(scratch, target.name, dst_dir_fd=parent, follow_symlinks=False)
        finally:
            os.close(parent)
        try:
            rel_parts = target.relative_to(self.model_dir).parts
            if rel_parts and category_for(rel_parts[0]) == "loras":
                with self._state_lock:
                    self.lora_generation += 1
        except ValueError:
            pass

    @staticmethod
    def check_unpinned_format(path, suffix, size):
        with path.open("rb") as source:
            prefix = source.read(8)
            if suffix == ".gguf" and prefix[:4] == b"GGUF":
                return
            if suffix == ".safetensors":
                try:
                    length = int.from_bytes(prefix, "little")
                    if not 0 < length <= min(size - 8, 100 * 1024**2):
                        raise ValueError
                    header = json.loads(source.read(length))
                    end = max(tensor["data_offsets"][1] for name, tensor in header.items() if name != "__metadata__")
                    if end == size - length - 8:
                        return
                except (ValueError, KeyError, IndexError, AttributeError, TypeError):
                    pass
        raise ModelError("无法校验来源文件格式；请检查下载地址或提供经验证的 SHA-256")

    def prepare_one(self, target, plan, status, *, allow_evict=True, protected=None, evictions_out=None):
        started = time.monotonic()
        update = status.update
        try:
            if self.local_hit(target, plan):
                update(state="ready", source="local", cache_hit=True)
                self._record_model_used(target, plan)
                return
            url, drive = plan["url"], plan["drive"]
            account = self.config.get("drive_account")
            split_target = _split_model_relpath(target.relative_to(self.model_dir).as_posix())
            target_category = split_target[0] if split_target else category_for(target.relative_to(self.model_dir).parts[0])
            if url or drive:
                filename(target.name, model_type=target_category)
            priority = self.get_download_priority()

            def _try_drive() -> bool:
                drive_entry = drive
                token = None
                if not drive_entry and self.config.get("models_folder") and (not url or plan["sha256"]):
                    token = self.drive_token(account)
                    drive_entry = self.legacy_copy(target, plan, token=token)
                if not drive_entry:
                    return False
                filename(target.name, model_type=target_category)
                file_id = drive_entry["drive_file_id"]
                if not isinstance(file_id, str) or not FILE_ID.fullmatch(file_id):
                    raise ModelError("Drive 文件 ID 无效")
                update(state="downloading", source="drive", host=None)
                token = token or self.drive_token(drive_entry.get("account") or account)
                if not (plan["sha256"] or plan["md5"] or drive_entry.get("sha256") or drive_entry.get("md5")):
                    meta = self.drive_metadata(file_id, token)
                    drive_entry = {**drive_entry, **meta}
                    if plan["size"] and drive_entry["size"] != plan["size"]:
                        raise ModelError("Drive 文件大小与记录不符，请重新校验模型库")
                drive_plan = {
                    **plan,
                    "drive": drive_entry,
                    **{key: plan[key] or drive_entry.get(key) for key in ("sha256", "size", "md5")},
                }
                self.transfer(
                    f"https://www.googleapis.com/drive/v3/files/{quote(file_id)}?alt=media",
                    target,
                    drive_plan,
                    update,
                    drive_token=token,
                    persist_provenance=bool(plan["url"] and not plan["sha256"]),
                    allow_evict=allow_evict,
                    protected=protected,
                    evictions_out=evictions_out,
                )
                update(state="ready", integrity="sha256" if drive_plan["sha256"] else "drive_md5")
                self._record_model_used(target, drive_plan)
                return True

            def _try_external() -> bool:
                if not url:
                    return False
                if is_controlled_upscale_extension(target.name):
                    validate_controlled_upscale_source(url, source=plan.get("source_kind"))
                update(state="downloading", source="external", host=urlsplit(url).hostname)
                self.transfer(
                    https_url(url),
                    target,
                    plan,
                    update,
                    allow_evict=allow_evict,
                    protected=protected,
                    evictions_out=evictions_out,
                )
                update(state="ready", integrity="sha256" if plan["sha256"] else ("drive_md5" if plan["md5"] else "transport"))
                self._record_model_used(target, plan)
                return True

            if priority == DOWNLOAD_PRIORITY_EXTERNAL_FIRST:
                can_try_drive = bool(drive) or bool(self.config.get("models_folder") and (not url or plan["sha256"]))
                external_error: ModelError | None = None
                if url:
                    try:
                        if _try_external():
                            return
                    except DiskSpaceError:
                        raise
                    except ModelError as exc:
                        if not can_try_drive:
                            raise
                        external_error = exc
                        status.pop("attempt", None)
                        update(fallback=str(exc), bytes=0)
                if _try_drive():
                    return
                if external_error is not None:
                    raise external_error
                raise ModelError("找不到明确来源或 Drive 副本，请在模型库登记准确类别和相对路径")

            # Default: Priority 1 Google Drive, Priority 2 Bound external source URL
            try:
                if _try_drive():
                    return
            except DiskSpaceError:
                raise
            except ModelError as exc:
                if not url:
                    raise
                status.pop("attempt", None)
                update(fallback=str(exc), bytes=0)
            if _try_external():
                return
            raise ModelError("找不到明确来源或 Drive 副本，请在模型库登记准确类别和相对路径")
        except DiskSpaceError as exc:
            update(state="failed", error=str(exc), disk_space_limit=True)
        except ModelError as exc:
            update(state="failed", error=str(exc))
        except OSError as exc:
            if exc.errno == errno.ENOSPC:
                update(state="failed", error=str(DiskSpaceError()), disk_space_limit=True)
            else:
                update(state="failed", error="无法写入 Colab 本地模型目录")
        except Exception:
            # Underlying exceptions can contain signed URLs, tokens or provider responses.
            update(state="failed", error="准备模型失败，请检查网络、Drive 授权和 Colab 本地磁盘")
        finally:
            update(seconds=round(time.monotonic() - started, 2))
            LOG.info("model preparation %s", json.dumps(status, ensure_ascii=False))

    async def prepare(self, body, explicit, catalog, *, visual=False, trusted=False):
        # A separate process can test the lock even when the gateway is disconnected.
        async with self._activity_lock(exclusive=False) as lock_hold:
            rows = {}
            tasks = []
            grouped = defaultdict(list)
            try:
                for dep in dependencies(body, explicit, visual=visual, trusted=trusted, node_types=self.node_types):
                    name = relative_path(dep["name"])
                    grouped[(dep["category"], name)].append(dep)
                    if len(grouped) > 256:
                        raise ModelError("每个工作流最多检查 256 个模型路径")
            except (ModelError, TypeError, ValueError, KeyError, AttributeError):
                raise ModelError("工作流模型声明或文件路径无效") from None
            planned: list[tuple[dict, Path, dict, tuple]] = []
            for (category, name), entries in grouped.items():
                status = rows[(category, name)] = {"category": category, "name": name, "state": "pending"}
                try:
                    target, plan = self.plan(entries, catalog)
                    identity = (plan["sha256"], plan["md5"], plan["size"], None if plan["sha256"] else plan["url"],
                                (plan["drive"] or {}).get("drive_file_id") if not plan["sha256"] else None)
                    planned.append((status, target, plan, identity))
                except ModelError as exc:
                    status.update(state="failed", error=str(exc))
            # Start largest model weights first so multi-GB downloads overlap with smaller CLIP/VAE weights.
            planned.sort(key=lambda item: -(int(item[2].get("size") or 0)))
            batch_targets = {target for _, target, _, _ in planned}
            current_task = asyncio.current_task()
            batch_key = id(current_task)
            evictions: list[dict] = []
            with self._state_lock:
                self._protected_batches[batch_key] = batch_targets
                self._protection_epoch += 1
                self._job_evictions[batch_key] = evictions
            try:
                total_missing_bytes = sum(
                    int(plan.get("size") or 0)
                    for _, target, plan, _ in planned
                    if not target.exists() and target not in self.inflight
                )
                if total_missing_bytes > 0 and self.auto_cleanup_enabled:
                    try:
                        pre = await asyncio.to_thread(
                            self.evict_for_space,
                            total_missing_bytes,
                            protected=batch_targets,
                            allow_evict=True,
                        )
                        if pre["evicted"]:
                            evictions.extend(pre["evicted"])
                    except DiskSpaceError:
                        # Let individual prepare_one calls report DiskSpaceError cleanly per-row
                        # (smaller models may still fit or fail uniformly with disk_space_limit=True).
                        pass
                for status, target, plan, identity in planned:
                    try:
                        current = self.inflight.get(target)
                        if current and current[0] != identity:
                            raise ModelError("该路径正在准备另一版本，请等候并核对模型身份")
                        if not current:
                            task = asyncio.get_running_loop().run_in_executor(
                                self.executor,
                                lambda t=target, p=plan, s=status: self.prepare_one(
                                    t, p, s, allow_evict=True, protected=batch_targets, evictions_out=evictions
                                ),
                            )
                            def _clear_inflight(_, path=target):
                                with self._state_lock:
                                    self.inflight.pop(path, None)
                                    self._protection_epoch += 1

                            with self._state_lock:
                                self.inflight[target] = (identity, task, status)
                                self._protection_epoch += 1
                            task.add_done_callback(_clear_inflight)
                            lock_hold.track(task)
                            current = self.inflight[target]
                        else:
                            lock_hold.track(current[1])
                        tasks.append((current[1], status, current[2]))
                    except ModelError as exc:
                        status.update(state="failed", error=str(exc))
                self.current_rows[current_task] = rows, tasks
                try:
                    await asyncio.gather(*(asyncio.shield(task) for task, _, _ in tasks))
                    return self.progress(rows, tasks)
                finally:
                    self.current_rows.pop(current_task, None)
            finally:
                with self._state_lock:
                    self._protected_batches.pop(batch_key, None)
                    self._protection_epoch += 1


    @staticmethod
    def progress(rows, tasks):
        copied = {}
        for _, status, shared in tasks:
            if status.get("state") == "skipped_disk_limit":
                copied[id(status)] = dict(status)
            else:
                copied[id(status)] = dict(shared, category=status["category"], name=status["name"])
        return [copied.get(id(status), dict(status)) for status in rows.values()]

    async def prepare_studio(self, weights, loras, cache_payload, verify_paths, paths, timeout):
        # Keep the existing native activity fence and serialize with native prepares off the event loop.
        async with self._activity_lock(exclusive=True) as lock_hold:
            rows = {}
            for target in [*(item["target"] for item in weights), *("loras/" + item["target"] for item in loras)]:
                ref = _studio_reference(target)
                category, name = ref if len(ref) == 2 else (target.partition("/")[0], target.partition("/")[2])
                rows[(category, name)] = {"category": category, "name": name, "state": "preparing"}
            task = asyncio.current_task()
            batch_key = id(task)
            evictions: list[dict] = []
            self.current_rows[task] = rows, []

            def restore():
                try:
                    paths.update(verify_paths(rows, require_files=False))
                    batch_targets = set(paths.values())
                    with self._state_lock:
                        self._protected_batches[batch_key] = batch_targets
                        self._protection_epoch += 1
                        self._job_evictions[batch_key] = evictions
                    if self.auto_cleanup_enabled:
                        missing_bytes = 0
                        for item in weights:
                            target_path = paths.get(item["target"])
                            if target_path is None or not target_path.is_file():
                                missing_bytes += int(item.get("size") or 0)
                        for item in loras:
                            target_path = paths.get("loras/" + item["target"])
                            if target_path is None or not target_path.is_file():
                                missing_bytes += int(item.get("size") or 0)
                        if missing_bytes > 0:
                            try:
                                pre = self.evict_for_space(
                                    missing_bytes,
                                    protected=batch_targets,
                                    allow_evict=True,
                                )
                                if pre["evicted"]:
                                    evictions.extend(pre["evicted"])
                            except DiskSpaceError as exc:
                                raise ModelError(str(exc)) from exc
                    cache = studio_worker._drive_cache(cache_payload)
                    lora_cache = studio_worker._lora_drive_cache(cache_payload)
                    if self.models_drive_readonly():
                        cache = self._readonly_drive_cache_proxy(cache)
                        lora_cache = self._readonly_drive_cache_proxy(lora_cache)
                    models = studio_worker._restore_weights(
                        self.model_dir.parent, {"weight_files": weights}, timeout, cache, prep=False,
                        preserve_existing=True, use_drive_cache=cache_payload["use_drive_cache"], paths=paths,
                        download_priority=cache_payload.get("download_priority", self.get_download_priority()),
                        external_sources=cache_payload.get("weight_external_sources"),
                        source_tokens=cache_payload.get("source_tokens") or self.tokens,
                    )
                    models.extend(studio_worker._restore_user_loras(
                        self.model_dir.parent, loras, lora_cache,
                        preserve_existing=True, paths=paths,
                    ))
                    if verify_paths(rows, require_files=True) != paths:
                        raise ModelError("原生 ComfyUI 的模型搜索路径在准备期间发生变化")
                except studio_worker.WorkerError as exc:
                    raise ModelError(str(exc)) from exc
                finally:
                    with self._state_lock:
                        self._protected_batches.pop(batch_key, None)
                        self._protection_epoch += 1
                weight_meta = {item["target"]: item for item in weights if isinstance(item, dict) and item.get("target")}
                lora_meta = {"loras/" + item["target"]: item for item in loras if isinstance(item, dict) and item.get("target")}
                ext_sources = cache_payload.get("weight_external_sources") or {}
                for record in models:
                    ref = _studio_reference(record["target"])
                    category, name = ref if len(ref) == 2 else (record["target"].partition("/")[0], record["target"].partition("/")[2])
                    status = {**record, "category": category, "name": name, "state": "ready"}
                    rows[(category, name)] = status
                    target_path = paths.get(record["target"])
                    if target_path is not None and target_path.is_file():
                        meta = weight_meta.get(record["target"]) or lora_meta.get(record["target"]) or {}
                        ext_entry = ext_sources.get(record["target"]) if isinstance(ext_sources, dict) else None
                        drive_fid = meta.get("drive_file_id") or meta.get("id")
                        plan_meta = {
                            "url": (ext_entry.get("download_url") if isinstance(ext_entry, dict) else None) or meta.get("url"),
                            "source_kind": ext_entry.get("kind") if isinstance(ext_entry, dict) else None,
                            "sha256": meta.get("sha256") or record.get("sha256"),
                            "md5": meta.get("md5") or meta.get("md5Checksum"),
                            "size": meta.get("size"),
                            "drive": {"drive_file_id": drive_fid, "account": meta.get("drive_account_id")} if drive_fid else None,
                        }
                        self._record_model_used(target_path, plan_meta)
                    LOG.info("Studio model preparation %s", json.dumps(status, ensure_ascii=False))
                return list(rows.values())

            try:
                future = asyncio.get_running_loop().run_in_executor(self.executor, restore)
                lock_hold.track(future)
                return await asyncio.shield(future)
            finally:
                self.current_rows.pop(task, None)

    async def restore(self, models_list, catalog, *, refresh_fn=None):
        """Background full restore for native local mode in last_used_at desc order (§6.1(4))."""
        if not isinstance(models_list, list) or len(models_list) > 256:
            raise ModelError("模型恢复列表必须是至多 256 项的数组")
        ordered = sorted(
            [m for m in models_list if isinstance(m, dict) and m.get("category") and m.get("name")],
            key=lambda item: (
                -float(item.get("last_used_at") or 0.0),
                str(item.get("category") or ""),
                str(item.get("name") or ""),
            ),
        )
        async with self._activity_lock(exclusive=False) as lock_hold:
            rows = {}
            tasks = []
            items: list[tuple[str, str, dict, dict]] = []
            for item in ordered:
                try:
                    cat = category_for(str(item["category"]))
                    name = relative_path(str(item["name"]))
                except (ModelError, TypeError, ValueError):
                    continue
                if (cat, name) in rows:
                    continue
                status = rows[(cat, name)] = {"category": cat, "name": name, "state": "pending"}
                items.append((cat, name, item, status))
            self.current_rows[asyncio.current_task()] = rows, tasks
            disk_limit_hit = False
            try:
                for cat, name, item, status in items:
                    if disk_limit_hit:
                        status.update(state="skipped_disk_limit", error=str(DiskSpaceError()), disk_space_limit=True)
                        continue
                    try:
                        src = item.get("source") if isinstance(item.get("source"), dict) else {}
                        raw_url = src.get("download_url") or item.get("url")
                        has_catalog_source = False
                        for crow in catalog:
                            if not isinstance(crow, dict):
                                continue
                            try:
                                crow_cat, crow_paths = registered_paths(crow)
                            except (KeyError, ModelError, TypeError):
                                continue
                            if crow_cat == cat and name in crow_paths and isinstance(crow.get("source"), dict) and crow["source"].get("download_url"):
                                has_catalog_source = True
                                break
                        entry = {
                            "category": cat,
                            "name": name,
                            "url": https_url(raw_url) if (raw_url and not has_catalog_source) else None,
                            "sha256": item.get("sha256"),
                            "size": item.get("size"),
                            "md5": item.get("md5"),
                            "drive_file_id": item.get("drive_file_id"),
                            "account": item.get("account"),
                        }
                        target, plan = self.plan([entry], catalog)
                        if not plan.get("source_kind") and isinstance(src.get("kind"), str) and src.get("kind"):
                            plan["source_kind"] = src["kind"]
                        if item.get("account") and isinstance(plan.get("drive"), dict) and not plan["drive"].get("account"):
                            plan["drive"] = {**plan["drive"], "account": item["account"]}
                        identity = (
                            plan["sha256"],
                            plan["md5"],
                            plan["size"],
                            None if plan["sha256"] else plan["url"],
                            (plan["drive"] or {}).get("drive_file_id") if not plan["sha256"] else None,
                        )
                        current = self.inflight.get(target)
                        if current and current[0] != identity:
                            raise ModelError("该路径正在准备另一版本，请等候并核对模型身份")
                        if not current:
                            task = asyncio.get_running_loop().run_in_executor(
                                self.executor,
                                lambda t=target, p=plan, s=status: self.prepare_one(t, p, s, allow_evict=False),
                            )
                            def _clear_inflight(_, path=target):
                                with self._state_lock:
                                    self.inflight.pop(path, None)
                                    self._protection_epoch += 1

                            with self._state_lock:
                                self.inflight[target] = (identity, task, status)
                                self._protection_epoch += 1
                            task.add_done_callback(_clear_inflight)
                            lock_hold.track(task)
                            current = self.inflight[target]
                        else:
                            lock_hold.track(current[1])
                        tasks.append((current[1], status, current[2]))
                        await asyncio.shield(current[1])
                        shared = current[2]
                        if shared.get("disk_space_limit") or "5 GiB" in str(shared.get("error") or ""):
                            disk_limit_hit = True
                            status.update(state="skipped_disk_limit", error=shared.get("error") or str(DiskSpaceError()), disk_space_limit=True)
                        elif shared.get("state") == "ready" and refresh_fn is not None:
                            try:
                                refresh_fn()
                            except Exception:
                                pass
                    except DiskSpaceError as exc:
                        disk_limit_hit = True
                        status.update(state="skipped_disk_limit", error=str(exc), disk_space_limit=True)
                    except ModelError as exc:
                        status.update(state="failed", error=str(exc))
                return self.progress(rows, tasks)
            finally:
                self.current_rows.pop(asyncio.current_task(), None)

    def _prune_job_evictions(self):
        active_task_ids = {id(task) for task, _ in self.jobs.values()}
        with self._state_lock:
            for stale in list(self._job_evictions.keys()):
                if stale not in active_task_ids:
                    self._job_evictions.pop(stale, None)

    def submit_restore(self, models_list, *, refresh_fn=None):
        expiry = time.monotonic() - 3600
        self.jobs = {k: v for k, v in self.jobs.items() if not v[0].done() or v[1] > expiry}
        if len(self.jobs) >= 256:
            oldest = next((key for key, (task, _) in self.jobs.items() if task.done()), None)
            if oldest:
                del self.jobs[oldest]
        self._prune_job_evictions()
        if sum(not task.done() for task, _ in self.jobs.values()) >= 16:
            raise ModelError("模型准备请求过多，请等待当前下载完成")
        ident = uuid.uuid4().hex
        task = asyncio.create_task(self.restore(models_list, self.catalog, refresh_fn=refresh_fn))
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        self.jobs[ident] = task, time.monotonic()
        return ident, task

    def submit(self, body, explicit=None, *, visual=False, trusted=False, studio=None):
        expiry = time.monotonic() - 3600
        self.jobs = {k: v for k, v in self.jobs.items() if not v[0].done() or v[1] > expiry}
        if len(self.jobs) >= 256:
            oldest = next((key for key, (task, _) in self.jobs.items() if task.done()), None)
            if oldest:
                del self.jobs[oldest]
        self._prune_job_evictions()
        if sum(not task.done() for task, _ in self.jobs.values()) >= 16:
            raise ModelError("模型准备请求过多，请等待当前下载完成")
        ident = uuid.uuid4().hex
        work = (self.prepare_studio(*studio) if studio is not None else
                self.prepare(body, [] if explicit is None else explicit, self.catalog, visual=visual, trusted=trusted))
        task = asyncio.create_task(work)
        # Retrieve exceptions even if the client disappears.
        task.add_done_callback(lambda done: None if done.cancelled() else done.exception())
        self.jobs[ident] = task, time.monotonic()
        return ident, task

    def status(self, ident):
        existing = self.jobs.get(ident)
        if not existing:
            return None
        task, _ = existing
        with self._state_lock:
            evicted = list(self._job_evictions.get(id(task)) or ())
        if task.done():
            try:
                models = task.result()
                partial_disk = any(
                    m.get("state") == "skipped_disk_limit" or m.get("disk_space_limit")
                    for m in models
                )
                if partial_disk:
                    state = "partial_disk_limit"
                elif any(m["state"] == "failed" for m in models):
                    state = "failed"
                else:
                    state = "ready"
                payload = {"state": state, "partial_disk_limit": partial_disk, "models": models}
                if evicted:
                    payload["evicted"] = evicted
                return payload
            except ModelError as exc:
                payload = {"state": "failed", "partial_disk_limit": False, "message": str(exc), "models": []}
                if evicted:
                    payload["evicted"] = evicted
                return payload
        models = self.progress(*self.current_rows.get(task, ({}, [])))
        partial_disk = any(m.get("state") == "skipped_disk_limit" or m.get("disk_space_limit") for m in models)
        payload = {"state": "preparing", "partial_disk_limit": partial_disk, "models": models}
        if evicted:
            payload["evicted"] = evicted
        return payload

    def names(self, category, extensions=None):
        names = set()
        for row in self.catalog:
            row_category, paths = registered_paths(row)
            if row_category != category_for(category):
                continue
            if row.get("source") or (row.get("drive_file_id") and row.get("account") in self.drive_auth):
                names.update(paths)
                if row.get("drive_file_id"):
                    names.add(row["drive_file_id"] + "-" + row["filename"])
        return sorted(name for name in names if not extensions or Path(name).suffix.lower() in extensions)

    def native_drive_subdir(self) -> str:
        configured = self.config.get("native_drive_subdir") if isinstance(self.config, dict) else None
        return _scope_native_drive_subdir(configured if isinstance(configured, str) and configured.strip() else None)

    def models_drive_readonly(self) -> bool:
        return _scope_is_models_readonly(self.native_drive_subdir())

    def assert_models_drive_writable(self) -> None:
        if self.models_drive_readonly():
            raise ModelError(
                f"Canary 隔离模式（{self.native_drive_subdir()}）下生产 models/ 目录严格只读，禁止模型库写回操作"
            )

    def _readonly_drive_cache_proxy(self, cache):
        if cache is None:
            return None
        owner = self

        class _ReadOnlyDriveCacheProxy:
            def __getattr__(self, name):
                return getattr(cache, name)

            def store(self, *args, **kwargs):
                owner.assert_models_drive_writable()

        return _ReadOnlyDriveCacheProxy()

    def _workflow_sources(self) -> dict[str, tuple[str, ...]]:
        subdir = self.native_drive_subdir()
        return {
            "comfy": (subdir, "user", "default", "workflows"),
            "warmup": (subdir, "warmup"),
        }

    def _workflow_drive_relpath(self, source: str, rel: str) -> str:
        if source == "comfy":
            return f"user/default/workflows/{rel}"
        if source == "warmup":
            return f"warmup/{rel}"
        raise ModelError("工作流来源类型无效")

    def _sync_control_request(
        self,
        method: str,
        endpoint: str,
        payload: dict[str, object],
        *,
        timeout: float = 30.0,
    ) -> tuple[int, dict[str, object]] | None:
        token_path = self.root / "sync-token"
        if token_path.is_symlink() or not token_path.is_file():
            return None
        try:
            token = token_path.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not token:
            return None

        addr = None
        if isinstance(self.config, dict) and isinstance(self.config.get("sync_addr"), str):
            addr = self.config["sync_addr"].strip() or None
        if not addr:
            state_path = self.root / "sync-state.json"
            if state_path.is_file() and not state_path.is_symlink():
                try:
                    state_data = json.loads(state_path.read_text(encoding="utf-8"))
                    if isinstance(state_data, dict) and isinstance(state_data.get("sync_addr"), str):
                        addr = state_data["sync_addr"].strip() or None
                except (OSError, ValueError):
                    pass
        addr = addr or "127.0.0.1:5573"
        parsed = urlsplit(f"http://{addr}" if "://" not in addr else addr)
        host = (parsed.hostname or "").lower()
        if host not in {"127.0.0.1", "localhost"}:
            raise ModelError("同步服务地址无效")
        port = parsed.port or 5573
        clean_ep = endpoint if endpoint.startswith("/") else f"/{endpoint}"

        import http.client

        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
            "Content-Length": str(len(body)),
            "Connection": "close",
        }
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
        try:
            conn.request(method.upper(), clean_ep, body=body, headers=headers)
            resp = conn.getresponse()
            status = int(resp.status)
            raw = resp.read()
        except (http.client.HTTPException, TimeoutError, OSError) as exc:
            raise OSError(f"sync control {endpoint} unreachable: {exc}") from None
        finally:
            try:
                conn.close()
            except Exception:
                pass

        try:
            data = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            data = {}
        return status, data if isinstance(data, dict) else {}

    def _workflow_base(self, source):
        sources = self._workflow_sources()
        if source not in sources:
            raise ModelError("工作流来源类型无效")
        workspace_root = self.root / "workspace"
        current = workspace_root
        if current.is_symlink():
            raise ModelError("工作区根目录异常")
        for segment in sources[source]:
            current = current / segment
            if current.is_symlink():
                raise ModelError("工作流目录含软链接，拒绝访问")
        return current

    def _resolve_workflow_file(self, source, raw_path, *, ensure_json_ext=False, create_parents=False):
        rel = workflow_relpath(raw_path, ensure_json_ext=ensure_json_ext, source=source)
        sources = self._workflow_sources()
        base = self._workflow_base(source)
        expected_base = self.root.resolve() / "workspace" / Path(*sources[source])
        if create_parents:
            base.mkdir(parents=True, exist_ok=True)
        if base.exists() and base.resolve() != expected_base:
            raise ModelError("工作流目录路径校验失败")
        current = base
        parts = rel.split("/")
        for folder in parts[:-1]:
            current = current / folder
            if current.is_symlink():
                raise ModelError("工作流子目录含软链接，拒绝访问")
            if create_parents:
                current.mkdir(exist_ok=True)
        target = current / parts[-1]
        if target.is_symlink():
            raise ModelError("工作流文件为软链接，拒绝访问")
        if base.exists() and not target.resolve().is_relative_to(expected_base):
            raise ModelError("工作流路径越界")
        return rel, target

    def list_workflows(self, *, refresh=False):
        _ = refresh  # Local SSD workspace is always directly readable without VFS refresh.
        sources = self._workflow_sources()
        items = []
        for source in ("comfy", "warmup"):
            base = self._workflow_base(source)
            if not base.is_dir():
                continue
            expected_base = self.root.resolve() / "workspace" / Path(*sources[source])
            if base.resolve() != expected_base:
                continue
            for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
                current_dir = Path(dirpath)
                is_root = current_dir == base
                dirnames[:] = sorted(
                    d for d in dirnames
                    if not d.startswith(".")
                    and not (is_root and d in _RESERVED_WORKFLOW_ROOT_SEGMENTS)
                    and not (current_dir / d).is_symlink()
                )
                for fname in sorted(filenames):
                    if fname.startswith(".") or fname.lower().endswith(".cgsenc") or not fname.lower().endswith(".json"):
                        continue
                    fpath = current_dir / fname
                    if fpath.is_symlink():
                        continue
                    try:
                        stat = fpath.stat()
                        rel = fpath.relative_to(base).as_posix()
                        workflow_relpath(rel, source=source)
                    except (OSError, ValueError, ModelError):
                        continue
                    if not (0 < stat.st_size <= MAX_WORKFLOW_FILE_BYTES):
                        continue
                    items.append({
                        "source": source,
                        "path": rel,
                        "size": stat.st_size,
                        "modified_at": round(stat.st_mtime, 3),
                    })
                    if len(items) >= MAX_WORKFLOW_LIST_ITEMS:
                        break
                if len(items) >= MAX_WORKFLOW_LIST_ITEMS:
                    break
        items.sort(key=lambda item: (-item["modified_at"], item["source"] != "comfy", item["path"]))
        return items

    def read_workflow(self, source, raw_path):
        _, target = self._resolve_workflow_file(source, raw_path)
        if not target.is_file():
            raise WorkflowNotFoundError(f"Drive 中找不到工作流：{raw_path}")
        try:
            size = target.stat().st_size
            if size <= 0 or size > MAX_WORKFLOW_FILE_BYTES:
                raise ModelError("工作流文件大小超出允许范围（最大 16 MiB）")
            parsed = json.loads(target.read_text(encoding="utf-8"))
        except UnicodeDecodeError:
            raise ModelError("工作流文件不是有效的 UTF-8 文本") from None
        except json.JSONDecodeError:
            raise ModelError("工作流文件内容不是有效的 JSON") from None
        except OSError:
            raise ModelError("无法读取 Drive 工作流文件，请稍后重试") from None
        return wrap_visual_workflow(parsed)

    def _find_canonical_workflow_collision(self, source: str, rel: str) -> str | None:
        """Detect case-insensitive or Unicode NFC/NFD path collisions within ``source`` (§3.3)."""
        base = self._workflow_base(source)
        if not base.is_dir():
            return None
        target_key = _canonical_workflow_collision_key(rel)
        for dirpath, dirnames, filenames in os.walk(base, followlinks=False):
            current_dir = Path(dirpath)
            is_root = current_dir == base
            dirnames[:] = sorted(
                d for d in dirnames
                if not d.startswith(".")
                and not (is_root and d in _RESERVED_WORKFLOW_ROOT_SEGMENTS)
                and not (current_dir / d).is_symlink()
            )
            for fname in filenames:
                if fname.startswith(".") or not fname.lower().endswith(".json"):
                    continue
                fpath = current_dir / fname
                if fpath.is_symlink():
                    continue
                try:
                    existing_rel = fpath.relative_to(base).as_posix()
                except ValueError:
                    continue
                if existing_rel != rel and _canonical_workflow_collision_key(existing_rel) == target_key:
                    return existing_rel
        return None

    def save_workflow(self, raw_name, workflow, *, overwrite=False):
        wrapped = wrap_visual_workflow(workflow)
        visual = wrapped.get("workflow")
        if visual is not None and not isinstance(visual.get("nodes"), list):
            raise ModelError("原生工作流必须包含 nodes 数组")
        # The sidebar reads canvas JSON directly. Keep API graphs and mixed
        # bundles intact for warmup, where their prompt can drive model detection.
        source = "comfy" if visual is not None and "prompt" not in wrapped else "warmup"
        document = visual if source == "comfy" else workflow
        try:
            raw = (json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")
        except (ValueError, UnicodeError, RecursionError):
            raise ModelError("工作流包含无法保存的 JSON 值") from None
        if len(raw) > MAX_WORKFLOW_FILE_BYTES:
            raise ModelError("工作流文件不能超过 16 MiB")
        try:
            # Serialize Studio writers on the local SSD workspace before publishing via atomic replace.
            with (self.root / "workflow-save.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                rel, target = self._resolve_workflow_file(source, raw_name, ensure_json_ext=True, create_parents=True)
                colliding = self._find_canonical_workflow_collision(source, rel)
                if colliding is not None:
                    raise WorkflowConflictError(
                        f"工作流路径「{rel}」与已有路径「{colliding}」存在大小写或 Unicode 碰撞，请更换名称"
                    )
                if target.exists() and not overwrite:
                    raise WorkflowConflictError(f"同名工作流「{rel}」已存在，请确认覆盖或更换名称")
                scratch = target.parent / f".studio-workflow-{uuid.uuid4().hex}.tmp"
                try:
                    with scratch.open("xb") as handle:
                        handle.write(raw)
                        handle.flush()
                        os.fsync(handle.fileno())
                    scratch.replace(target)
                    stat = target.stat()
                finally:
                    scratch.unlink(missing_ok=True)
        except OSError:
            raise ModelError("无法写入 Drive 工作流目录，请检查本地工作区与磁盘状态") from None

        # Trigger immediate authenticated sync flush when the local Drive sync daemon is configured.
        drive_relpath = self._workflow_drive_relpath(source, rel)
        try:
            resp = self._sync_control_request(
                "POST",
                "/flush",
                {"relpath": drive_relpath, "timeout": 30.0},
                timeout=35.0,
            )
            if resp is not None and not (200 <= resp[0] < 300):
                LOG.warning("Workflow saved locally (%s) but sync /flush returned HTTP %s", drive_relpath, resp[0])
        except Exception as exc:
            LOG.warning("Workflow saved locally (%s) but sync /flush failed: %s", drive_relpath, exc)

        return {"source": source, "path": rel, "size": stat.st_size, "modified_at": round(stat.st_mtime, 3)}

    def delete_workflow(self, source, raw_path):
        if source != "warmup":
            raise ModelError("仅允许在 Studio 移除自定义保存的 API 预热工作流；原生工作流请在 ComfyUI 中管理")
        rel, target = self._resolve_workflow_file(source, raw_path)
        if not target.is_file():
            raise WorkflowNotFoundError(f"工作流不存在或已移除：{rel}")
        drive_relpath = self._workflow_drive_relpath(source, rel)
        try:
            resp = self._sync_control_request(
                "POST",
                "/delete",
                {"category": "warmup", "relpath": drive_relpath},
                timeout=30.0,
            )
        except OSError:
            raise ModelError("无法连接 Drive 同步服务删除工作流，请稍后重试") from None
        if resp is not None:
            status_code, payload = resp
            if status_code == 409:
                msg = (
                    str(payload.get("error") or payload.get("message") or "").strip()
                    if isinstance(payload, dict)
                    else ""
                )
                raise WorkflowConflictError(
                    msg or f"工作流「{rel}」存在未处置的同路径旧版或冲突，无法删除，请先解决冲突"
                )
            if not (200 <= status_code < 300):
                raise ModelError("无法同步删除 Drive 工作流文件，请稍后重试")
            try:
                target.unlink(missing_ok=True)
            except OSError:
                pass
            return {"deleted": True, "source": source, "path": rel}
        try:
            target.unlink()
        except OSError:
            raise ModelError("无法删除 Drive 工作流文件，请稍后重试") from None
        return {"deleted": True, "source": source, "path": rel}


def graph_key(body):
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _folder_paths_key(folder_paths, category):
    mapped = category_for(category)
    mapped = getattr(folder_paths, "map_legacy", category_for)(mapped)
    if mapped in folder_paths.folder_names_and_paths:
        return mapped
    if mapped == "SEEDVR2" and "seedvr2" in folder_paths.folder_names_and_paths:
        return "seedvr2"
    return mapped


def install(server, root, folder_paths, node_types):
    from aiohttp import web

    config = json.loads((root / "local-model-config.json").read_text())
    for setting, key in (("MODEL_LIBRARY_DIRECTORIES", "directories"), ("MODEL_DEPENDENCY_RULES", "rules")):
        if key in config:
            os.environ[setting] = json.dumps(config[key])

    def _server_queue_provider():
        pq = getattr(server, "prompt_queue", None)
        if pq is not None and callable(getattr(pq, "get_current_queue", None)):
            return pq.get_current_queue()
        return ([], [])

    def _server_unload_models():
        pq = getattr(server, "prompt_queue", None)
        if pq is not None and callable(getattr(pq, "set_flag", None)):
            pq.set_flag("unload_models", True)
            return
        from urllib.request import Request, urlopen

        port = getattr(server, "port", None) or 8188
        req = Request(
            f"http://127.0.0.1:{port}/free",
            data=json.dumps({"unload_models": True, "free_memory": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=8) as resp:
            resp.read()

    temp_getter = getattr(folder_paths, "get_temp_directory", None)
    temp_dir = Path(temp_getter()) if callable(temp_getter) else (Path(folder_paths.models_dir).parent / "temp")
    local = LocalModels(
        root,
        Path(folder_paths.models_dir),
        config,
        node_types=node_types,
        queue_provider=_server_queue_provider,
        unload_fn=_server_unload_models,
        temp_dir=temp_dir,
    )
    for category, directory in deps.directories().items():
        category = category_for(category)
        path = local.model_dir / directory
        if path.resolve() != path:
            raise ModelError("模型目录配置含软链接")
        if category in folder_paths.folder_names_and_paths:
            folder_paths.add_model_folder_path(category, str(path), is_default=True)
        elif category == "SEEDVR2":
            if "seedvr2" in folder_paths.folder_names_and_paths:
                folder_paths.add_model_folder_path("seedvr2", str(path), is_default=True)
            else:
                folder_paths.folder_names_and_paths["SEEDVR2"] = ([str(path)], set(_SEEDVR2_EXTENSIONS))
    completed = {}

    def verify_studio_paths(references, *, require_files):
        models = studio_worker._local_models(local.model_dir.parent)
        if models != local.model_dir:
            raise ModelError("原生 ComfyUI 的模型根目录与创作模式不兼容")
        # ComfyUI adds these output paths for its model-saving nodes. Preserve
        # native I/O and allow them only behind every Studio model's local path.
        output = Path(folder_paths.get_output_directory())
        output_folders = {"checkpoints": "checkpoints", "text_encoders": "clip", "vae": "vae",
                          "diffusion_models": "diffusion_models", "loras": "loras"}
        for category, (paths, _) in folder_paths.folder_names_and_paths.items():
            if category in {"custom_nodes", "datasets"}:
                continue
            for folder in map(Path, paths):
                if category in output_folders and folder == output / output_folders[category]:
                    continue
                if not folder.is_relative_to(models) or folder.resolve() != folder:
                    raise ModelError(f"原生 ComfyUI 的 {category} 搜索路径不在 Colab 本地模型目录内")
        selected = {}
        dmap = deps.directories()
        for category, name in references:
            mapped = _folder_paths_key(folder_paths, category)
            rel_dir = dmap[category] if category in dmap and "/" in dmap[category] else category
            directory = models / rel_dir
            target = directory / name
            paths = folder_paths.folder_names_and_paths.get(mapped, ([], set()))[0]
            if str(directory) not in paths or not name or target.resolve() != target or not target.is_relative_to(directory):
                raise ModelError(f"原生 ComfyUI 的搜索路径与创作模型位置不兼容：{rel_dir}/{name}")
            for folder in map(Path, paths[:paths.index(str(directory))]):
                if not folder.is_relative_to(models):
                    raise ModelError(f"原生 ComfyUI 有优先于创作本地模型的挂载搜索路径：{rel_dir}/{name}")
                if (folder / name).is_file():
                    target = folder / name
                    break
            if require_files and (not target.is_file() or folder_paths.get_full_path(mapped, name) != str(target)):
                raise ModelError(f"原生 ComfyUI 未解析到创作模式的本地文件：{rel_dir}/{name}")
            selected[f"{rel_dir}/{name}"] = target
        if len(set(selected.values())) != len(selected):
            raise ModelError("多个创作模型绑定到了原生 ComfyUI 的同一文件")
        return selected

    synced_lora_generation = 0

    def refresh():
        folder_paths.filename_list_cache.clear()
        helper = getattr(folder_paths, "cache_helper", None)
        if helper:
            helper.clear()

    local._refresh_fn = refresh

    async def refresh_lora_manager():
        nonlocal synced_lora_generation
        target_generation = local.lora_generation
        if target_generation == synced_lora_generation:
            return
        for name, mod in sys.modules.copy().items():
            if mod is None or not name.casefold().endswith("comfyui-lora-manager.py.services.service_registry"):
                continue
            try:
                registry = vars(mod).get("ServiceRegistry")
                getter = getattr(registry, "get_lora_scanner", None)
                if callable(getter):
                    scanner = await getter()
                    if scanner is not None and callable(getattr(scanner, "get_cached_data", None)):
                        await scanner.get_cached_data(force_refresh=True)
                        synced_lora_generation = target_generation
            except Exception:
                LOG.warning("Failed to refresh LoRA Manager cache after model preparation", exc_info=True)
            return
        synced_lora_generation = target_generation

    async def json_body(request):
        try:
            body = await request.json()
            if isinstance(body, dict):
                return body
        except (ValueError, UnicodeError):
            pass
        raise ModelError("工作流请求必须是有效的 JSON 对象")

    def sync(body):
        with local._state_lock:
            if "catalog" in body:
                local.catalog = body["catalog"]
            if "tokens" in body:
                local.tokens = body["tokens"]
            if "drive_auth" in body:
                local.drive_auth = body["drive_auth"]
            if "download_priority" in body:
                local.download_priority = _normalize_download_priority(body["download_priority"])

    @server.routes.post("/studio_native/models/catalog")
    async def model_catalog(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            body = await json_body(request)
            if "catalog" not in body and "download_priority" not in body:
                raise KeyError("catalog")
            sync(body)
        except (ModelError, KeyError, TypeError) as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response({})

    @server.routes.get("/studio_native/models/inventory")
    async def model_inventory(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            inv = await asyncio.to_thread(local.scan_inventory)
        except ModelError as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response(inv)

    @server.routes.get("/studio_native/models/storage")
    async def model_storage(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            overview = await asyncio.to_thread(local.storage_overview)
        except ModelError as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response(overview)

    @server.routes.post("/studio_native/models/cleanup")
    async def model_cleanup(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            data = await json_body(request)
            result = await asyncio.to_thread(local.cleanup_storage, data)
            refresh()
            await refresh_lora_manager()
        except ModelError as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response(result)

    @server.routes.post("/studio_native/models/restore")
    async def start_restore(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            data = await json_body(request)
            if any(k in data for k in ("catalog", "tokens", "drive_auth", "download_priority")):
                sync(data)
            models_list = data.get("models")
            if not isinstance(models_list, list):
                raise ModelError("模型恢复请求缺少有效的 models 数组")
            ident, _ = local.submit_restore(models_list, refresh_fn=refresh)
            await asyncio.sleep(0)
        except ModelError as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response({"id": ident}, status=202)

    @server.routes.get("/studio_native/models/restore/{ident}")
    async def restore_status(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        ident = request.match_info["ident"]
        if ident == "latest":
            ident = next(reversed(local.jobs), None)
        result = local.status(ident)
        if result is None:
            raise web.HTTPNotFound()
        return web.json_response({"id": ident, **result})

    @server.routes.get("/studio_native/models/workflows")
    async def list_drive_workflows(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        query = getattr(request, "query", None) or {}
        refresh_flag = query.get("refresh") in {"1", "true"}
        try:
            workflows = await asyncio.to_thread(local.list_workflows, refresh=refresh_flag)
        except ModelError as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response({"workflows": workflows})

    @server.routes.post("/studio_native/models/workflows")
    async def save_drive_workflow(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            data = await json_body(request)
            saved = await asyncio.to_thread(
                local.save_workflow,
                data.get("name"),
                data.get("workflow"),
                overwrite=data.get("overwrite") is True,
            )
        except WorkflowConflictError as exc:
            return web.json_response(model_problem(str(exc), code="NATIVE_WORKFLOW_EXISTS"), status=409)
        except ModelError as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response({"workflow": saved}, status=201)

    @server.routes.post("/studio_native/models/workflows/delete")
    async def delete_drive_workflow(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            data = await json_body(request)
            result = await asyncio.to_thread(local.delete_workflow, data.get("source"), data.get("path"))
        except WorkflowNotFoundError as exc:
            return web.json_response(model_problem(str(exc), code="NATIVE_WORKFLOW_NOT_FOUND"), status=404)
        except WorkflowConflictError as exc:
            return web.json_response(model_problem(str(exc), code="WORKFLOW_CONFLICT"), status=409)
        except (ModelError, KeyError, TypeError) as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response(result)

    @server.routes.post("/studio_native/models/prepare")
    async def start(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            data = await json_body(request)
            if any(k in data for k in ("catalog", "tokens", "drive_auth", "download_priority")):
                sync(data)
            ref = data.get("workflow_ref")
            if ref is not None:
                if not isinstance(ref, dict):
                    raise ModelError("工作流引用格式无效")
                body = await asyncio.to_thread(local.read_workflow, ref.get("source"), ref.get("path"))
            else:
                body = data["workflow"]
            ident, prep_task = local.submit(body, data.get("dependencies", []), visual=data.get("visual") is True,
                                            trusted=data.get("reviewed") is True)
            await asyncio.sleep(0)  # Acquire the download fence before acknowledging the gateway.
            if not data.get("visual"):
                completed[ident] = (graph_key(body), None)
                handoff_set = set()
                try:
                    for dep in dependencies(body, data.get("dependencies", []), visual=False,
                                            trusted=data.get("reviewed") is True, node_types=node_types):
                        handoff_set.update(local._resolve_dep_protected_paths(dep))
                except Exception:
                    pass
                if handoff_set:
                    with local._state_lock:
                        local._handoff_paths[ident] = handoff_set
                        local._protection_epoch += 1

                    def _on_prepare_done(done_task, _ident=ident):
                        try:
                            st_info = local.status(_ident)
                        except Exception:
                            st_info = None
                        if done_task.cancelled() or (st_info or {}).get("state") != "ready":
                            completed.pop(_ident, None)
                            with local._state_lock:
                                local._handoff_paths.pop(_ident, None)
                                local._handoff_ready_at.pop(_ident, None)
                                local._protection_epoch += 1
                        else:
                            with local._state_lock:
                                if _ident in local._handoff_paths:
                                    local._handoff_ready_at[_ident] = time.monotonic()

                    prep_task.add_done_callback(_on_prepare_done)
            # Bound the handoff map with the same lifetime and count as progress records.
            for old in completed.keys() - local.jobs.keys():
                del completed[old]
                with local._state_lock:
                    local._handoff_paths.pop(old, None)
                    local._handoff_ready_at.pop(old, None)
                    local._protection_epoch += 1
        except WorkflowNotFoundError as exc:
            return web.json_response(model_problem(str(exc), code="NATIVE_WORKFLOW_NOT_FOUND"), status=404)
        except WorkflowConflictError as exc:
            return web.json_response(model_problem(str(exc), code="WORKFLOW_CONFLICT"), status=409)
        except (ModelError, KeyError, TypeError) as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response({"id": ident}, status=202)

    @server.routes.post("/studio_native/models/prepare-studio")
    async def start_studio(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        try:
            data = await json_body(request)
            body, loras = data["workflow"], data["loras"]
            weights = studio_worker._validate_weights({"weight_files": data["weights"]})
            references = [_studio_reference(item["target"]) for item in weights]
            references.extend(("loras", relative_path(item["target"])) for item in loras)
            if any(len(reference) != 2 for reference in references):
                raise ModelError("创作模型需要明确的类别和文件路径")
            cache_payload = {"drive_cache": data.get("drive_cache"), "lora_drive_cache": data.get("lora_drive_cache"),
                             "use_drive_cache": data.get("use_drive_cache", True),
                             "download_priority": _normalize_download_priority(data.get("download_priority", local.get_download_priority())),
                             "weight_external_sources": data.get("weight_external_sources"),
                             "source_tokens": data.get("source_tokens")}
            paths = {}
            ident, studio_task = local.submit(body, studio=(weights, loras, cache_payload, verify_studio_paths, paths, data["timeout"]))
            await asyncio.sleep(0)
            completed[ident] = (graph_key(body), (references, paths))
            handoff_set = set()
            for cat, name in references:
                handoff_set.update(local._resolve_model_candidates(cat, name))
            if handoff_set:
                with local._state_lock:
                    local._handoff_paths[ident] = handoff_set
                    local._protection_epoch += 1

                def _on_studio_prepare_done(done_task, _ident=ident):
                    try:
                        st_info = local.status(_ident)
                    except Exception:
                        st_info = None
                    if done_task.cancelled() or (st_info or {}).get("state") != "ready":
                        completed.pop(_ident, None)
                        with local._state_lock:
                            local._handoff_paths.pop(_ident, None)
                            local._handoff_ready_at.pop(_ident, None)
                            local._protection_epoch += 1
                    else:
                        with local._state_lock:
                            if _ident in local._handoff_paths:
                                local._handoff_ready_at[_ident] = time.monotonic()

                studio_task.add_done_callback(_on_studio_prepare_done)
            for old in completed.keys() - local.jobs.keys():
                del completed[old]
                with local._state_lock:
                    local._handoff_paths.pop(old, None)
                    local._handoff_ready_at.pop(old, None)
                    local._protection_epoch += 1
        except (ModelError, studio_worker.WorkerError, KeyError, TypeError) as exc:
            return web.json_response(model_problem(str(exc)), status=422)
        return web.json_response({"id": ident}, status=202)

    @server.routes.get("/studio_native/models/prepare/{ident}")
    async def status(request):
        if not local.signed(request):
            raise web.HTTPNotFound()
        ident = request.match_info["ident"]
        if ident == "latest":
            ident = next(reversed(local.jobs), None)
        result = local.status(ident)
        if result is None:
            raise web.HTTPNotFound()
        return web.json_response({"id": ident, **result})

    @web.middleware
    async def prepare_prompt(request, handler):
        path = request.path.removeprefix("/api").rstrip("/")
        if request.method == "POST" and path == "/prompt":
            try:
                body = await json_body(request)
            except ModelError as exc:
                return web.json_response(model_problem(str(exc)), status=400)
            if "prompt" not in body:
                return await handler(request)
            signed = local.signed(request)
            if "X-Studio-Model-Channel" in request.headers and not signed:
                return web.json_response(model_problem("原生会话已切换，请重新准备模型"), status=409)
            ident = request.headers.get("X-Studio-Model-Prepared", "") if signed else ""
            handoff_key: str | None = None
            active_handoff_paths: set[Path] = set()
            try:
                if ident:
                    key, studio = completed.get(ident, (None, None))
                    if key != graph_key(body) or (local.status(ident) or {}).get("state") != "ready":
                        completed.pop(ident, None)
                        with local._state_lock:
                            local._handoff_paths.pop(ident, None)
                            local._handoff_ready_at.pop(ident, None)
                            local._protection_epoch += 1
                        return web.json_response(model_problem("模型准备记录已过期或与当前工作流不符，请重新提交"), status=409)
                    # One handoff authorizes one validation of the exact prepared prompt.
                    # Keep _handoff_paths[ident] intact until handler(request) finishes enqueueing.
                    del completed[ident]
                    handoff_key = ident
                    with local._state_lock:
                        active_handoff_paths = set(local._handoff_paths.get(ident) or ())
                    if studio is not None:
                        references, paths = studio
                        try:
                            resolved = await asyncio.to_thread(verify_studio_paths, references, require_files=True)
                            if resolved != paths:
                                raise ModelError("原生 ComfyUI 的模型搜索路径在排队前发生变化")
                        except (ModelError, studio_worker.WorkerError) as exc:
                            return web.json_response(model_problem(str(exc)), status=422)
                else:
                    explicit_deps = body.get("studio_model_dependencies", []) if signed else []
                    handoff_set = set()
                    try:
                        for dep in dependencies(body, explicit_deps, visual=False, trusted=False, node_types=node_types):
                            handoff_set.update(local._resolve_dep_protected_paths(dep))
                    except Exception:
                        pass
                    if handoff_set:
                        handoff_key = f"prompt-{uuid.uuid4().hex}"
                        active_handoff_paths = set(handoff_set)
                        with local._state_lock:
                            local._handoff_paths[handoff_key] = handoff_set
                            local._protection_epoch += 1
                    try:
                        _, task = local.submit(body, explicit_deps)
                        rows = await asyncio.shield(task)
                    except ModelError as exc:
                        return web.json_response(model_problem(str(exc)), status=422)
                    failed = [row for row in rows if row.get("state") != "ready"]
                    if failed:
                        problem = model_problem("、".join(f"{r['category']}/{r['name']} · {r.get('error') or r.get('state')}" for r in failed)[:3000])
                        return web.json_response({**problem, "models": rows}, status=422)
                refresh()
                await refresh_lora_manager()
                local.handoffs += 1
                try:
                    response = await handler(request)
                finally:
                    local.handoffs -= 1
                if getattr(response, "status", 500) < 400 and active_handoff_paths:
                    prompt_id = None
                    try:
                        raw_body = getattr(response, "body", None)
                        if isinstance(raw_body, (bytes, bytearray)):
                            parsed_resp = json.loads(raw_body.decode("utf-8"))
                        else:
                            raw_text = getattr(response, "text", None)
                            parsed_resp = json.loads(raw_text) if isinstance(raw_text, str) else None
                        if isinstance(parsed_resp, dict) and isinstance(parsed_resp.get("prompt_id"), str):
                            prompt_id = parsed_resp["prompt_id"].strip() or None
                    except Exception:
                        prompt_id = None
                    if prompt_id:
                        with local._state_lock:
                            local._prompt_protected_paths[prompt_id] = set(active_handoff_paths)
                            local._protection_epoch += 1
                return response
            finally:
                if handoff_key is not None:
                    with local._state_lock:
                        local._handoff_paths.pop(handoff_key, None)
                        local._handoff_ready_at.pop(handoff_key, None)
                        local._protection_epoch += 1
        response = await handler(request)
        if request.method != "GET" or response.status != 200:
            return response
        if path.startswith("/models/") and response.content_type == "application/json":
            category = path.removeprefix("/models/")
            catalog_category = "SEEDVR2" if category.lower() == "seedvr2" else category
            fp_key = _folder_paths_key(folder_paths, catalog_category)
            extensions = folder_paths.folder_names_and_paths.get(fp_key, ([], set()))[1]
            if catalog_category == "SEEDVR2":
                extensions = set(extensions) | _SEEDVR2_EXTENSIONS
            names = local.names(catalog_category, extensions)
            if names:
                return web.json_response(sorted(set(json.loads(response.body)) | set(names)))
        if (path == "/object_info" or path.startswith("/object_info/")) and response.content_type == "application/json":
            data = json.loads(response.body)
            mapping = deps.rules()
            available = {}
            for node, definition in data.items():
                if definition.get("api_node"):
                    continue
                for section in (definition.get("input") or {}).values():
                    if not isinstance(section, dict):
                        continue
                    for field, category in mapping.get(node, {}).items():
                        item = section.get(field)
                        if isinstance(item, list) and item:
                            options = item[0] if isinstance(item[0], list) else (
                                item[1].get("options") if item[0] == "COMBO" and len(item) > 1 and isinstance(item[1], dict) else None
                            )
                            if isinstance(options, list):
                                if node == "UltralyticsDetectorProvider" and field == "model_name":
                                    key = ("ultralytics_detector", False)
                                    if key not in available:
                                        combined = []
                                        for ultra_cat, prefix in (("ultralytics_bbox", "bbox/"), ("ultralytics_segm", "segm/")):
                                            exts = folder_paths.folder_names_and_paths.get(ultra_cat, ([], set()))[1] or {".pt"}
                                            for name in local.names(ultra_cat, exts):
                                                prefixed = name if name.startswith(prefix) else prefix + name
                                                combined.append(prefixed)
                                        available[key] = sorted(set(combined))
                                else:
                                    gguf = node.endswith("GGUF")
                                    key = category, gguf
                                    if key not in available:
                                        fp_key = _folder_paths_key(folder_paths, category)
                                        extensions = {".gguf"} if gguf else folder_paths.folder_names_and_paths.get(
                                            fp_key, ([], set())
                                        )[1]
                                        if not gguf and category_for(category) == "SEEDVR2":
                                            extensions = set(extensions) | _SEEDVR2_EXTENSIONS
                                        available[key] = local.names(category, extensions)
                                existing = set(options)
                                options.extend(name for name in available[key] if name not in existing)
            return web.json_response(data)
        return response

    server.app.middlewares.append(prepare_prompt)
    return local
