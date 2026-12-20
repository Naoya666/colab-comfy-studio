"""Colab native service bootstrap. Shipped beside the existing trusted worker.

Uses local SSD ComfyUI directories with the pure-Python Google Drive API v3
incremental sync daemon (`native_drive_sync.py`); never installs FUSE/rclone,
never copies the whole Drive, and never preloads VRAM.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from urllib.request import Request, urlopen

# These names are used both by MCP delivery and by the standalone bootstrap below.
DEFAULT_MODEL_STORAGE_MODE = "local"
LOCAL_MODEL_MODULES = ("native_models.py", "model_dependencies.py", "model_sources.py")

ROOT = Path("/content/ai-studio/native")
SYNC_DEFAULT_ADDR = "127.0.0.1:5573"
TUNNEL_METRICS_ADDR = "127.0.0.1:20241"
CATEGORIES = ("checkpoints", "diffusion_models", "unet", "text_encoders", "clip", "vae", "loras", "controlnet",
              "embeddings", "upscale_models", "clip_vision", "style_models", "vae_approx", "diffusers",
              "gligen", "hypernetworks", "model_patches", "audio_encoders",
              "ultralytics_bbox", "ultralytics_segm", "SEEDVR2")
CATEGORY_DIRECTORIES = {
    "ultralytics_bbox": "ultralytics/bbox",
    "ultralytics_segm": "ultralytics/segm",
}

# A small native extension supplies a persistence/busy probe. It is not a UI extension.
EXTENSION = '''import asyncio
import json
from urllib.request import Request, urlopen
from aiohttp import web
from server import PromptServer
import os
from pathlib import Path
import time
import uuid

ROOT = Path("/content/ai-studio/native")
CATEGORY_DIRECTORIES = {
    "ultralytics_bbox": "ultralytics/bbox",
    "ultralytics_segm": "ultralytics/segm",
}
BOOT_ID = uuid.uuid4().hex
LEASE_ID = (ROOT / "restart-lease").read_text() if (ROOT / "restart-lease").is_file() else None
REBOOT_ID = None


def _publish_comfy_runtime():
    try:
        (ROOT / "reboot-active").unlink(missing_ok=True)
    except OSError:
        pass
    try:
        raw = Path("/proc/self/stat").read_text()
        start_id = raw.rsplit(")", 1)[1].split()[19]
        tmp = ROOT / "comfy-runtime.json.tmp"
        tmp.write_text(json.dumps({"pid": os.getpid(), "comfy_start_id": start_id, "at": time.time()}))
        tmp.replace(ROOT / "comfy-runtime.json")
    except (OSError, IndexError, ValueError):
        pass


async def _on_comfy_startup(app):
    _publish_comfy_runtime()


if hasattr(getattr(PromptServer.instance, "app", None), "on_startup"):
    PromptServer.instance.app.on_startup.append(_on_comfy_startup)
else:
    _publish_comfy_runtime()

def open_writes():
    root = Path("/content/ai-studio/native")
    prefix = str(root / "workspace") + "/"
    for process in Path("/proc").glob("[0-9]*"):
        try:
            for fd in (process / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                    if not target.startswith(prefix):
                        continue
                    # Manager holds its diagnostic log open for the entire
                    # session. This is not an outstanding user-data write.
                    if target.endswith(("/user/comfyui.log", "/user/comfyui_8188.log")):
                        continue
                    # SQLite WAL/SHM/journal sidecars are snapshotted safely by native_drive_sync.
                    if target.endswith(("-wal", "-shm", "-journal")):
                        continue
                    info = (process / "fdinfo" / fd.name).read_text()
                    flags = next(line.split()[1] for line in info.splitlines() if line.startswith("flags:"))
                    if int(flags, 8) & 3:
                        return True
                except (OSError, StopIteration):
                    continue
        except OSError:
            continue
    return False

def _sync_control(method, path, payload=None, *, timeout=5.0, root=None):
    base = Path("/content/ai-studio/native") if root is None else Path(root)
    addr = "127.0.0.1:5573"
    state_file = base / "sync-state.json"
    if state_file.is_file():
        try:
            doc = json.loads(state_file.read_text())
            if isinstance(doc, dict) and isinstance(doc.get("sync_addr"), str) and doc["sync_addr"].strip():
                addr = doc["sync_addr"].strip()
        except Exception:
            pass
    token_file = base / "sync-token"
    token = token_file.read_text().strip() if token_file.is_file() else ""
    if not token and (base / "drive-auth.json").is_file():
        raise RuntimeError("missing_sync_token")
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(f"http://{addr}{path}", data=data, headers=headers, method=method)
    with urlopen(req, timeout=timeout) as resp:
        return json.load(resp)

_SYNC_STATUS_SAFE_KEYS = (
    "ok", "draining", "drained", "open_writes", "uploads_queued",
    "uploads_in_progress", "errored_files", "completed_count",
    "conflict_copies", "last_sync_at", "last_scan_at", "last_error",
    "input_hydrate", "recent_uploads",
)

def _sanitize_drive_sync(raw):
    if not isinstance(raw, dict):
        return {"ok": False, "last_error": "invalid_sync_status"}
    return {k: raw[k] for k in _SYNC_STATUS_SAFE_KEYS if k in raw}

def manager_busy():
    from urllib.error import HTTPError
    for path in ("/manager/queue/status", "/v2/manager/queue/status"):
        try:
            with urlopen("http://127.0.0.1:8188" + path, timeout=5) as response:
                state = json.load(response)
            if not isinstance(state.get("is_processing"), bool):
                return True
            return bool(state["is_processing"] or state.get("in_progress_count", 0) or state.get("pending_count", 0) or state.get("total_count", 0) > state.get("done_count", 0))
        except HTTPError as exc:
            if exc.code != 404:
                raise
    return True

def probe(check_plugins=True):
    try:
        import fcntl
        import shutil

        root = Path("/content/ai-studio/native")
        if root.is_dir():
            du = shutil.disk_usage(root)
            metrics = {
                "disk_free_bytes": du.free,
                "disk_total_bytes": du.total,
                "disk_used_bytes": du.used,
            }
        else:
            metrics = {}
        active = root / "models-active.lock"
        if active.is_file():
            with active.open("rb") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return {**metrics, "busy": True, "busy_reason": "model_preparation"}
        if manager_busy():
            return {**metrics, "busy": True, "busy_reason": "manager"}
        config = Path("/content/ai-studio/native/plugins-config.json")
        if check_plugins and config.exists():
            import sys
            sys.path.insert(0, "/content/ai-studio/native")
            from node_persistence import inventory, digest, read
            root = config.parent
            pending = read(root / "plugins-pending.json", {})
            status = read(root / "plugins-status.json", {})
            nodes = Path(read(config)["comfy"]) / "custom_nodes"
            if status.get("durable") is False or status.get("backup_failed") or pending.get("source") != digest(inventory(nodes)):
                return {**metrics, "busy": True, "busy_reason": "plugins"}
        if (root / "sync-keys-lost.json").is_file():
            return {
                **metrics,
                "drive_sync": {"ok": False, "last_error": "drive_encryption_keys_lost", "keys_lost": True},
                "busy": True,
                "busy_reason": "drive_keys_lost",
            }
        try:
            sync_raw = _sync_control("GET", "/status", timeout=5.0, root=root)
        except Exception:
            return {
                **metrics,
                "drive_sync": {"ok": False, "last_error": "sync_daemon_unreachable"},
                "busy": True,
                "busy_reason": "drive",
            }
        ds = _sanitize_drive_sync(sync_raw)
        has_open_writes = bool(open_writes())
        busy = bool(
            has_open_writes
            or ds.get("ok") is False
            or int(ds.get("open_writes") or 0) > 0
            or int(ds.get("uploads_queued") or 0) > 0
            or int(ds.get("uploads_in_progress") or 0) > 0
            or int(ds.get("errored_files") or 0) > 0
        )
        return {**metrics, "drive_sync": ds, "busy": busy, "busy_reason": "drive" if busy else None}
    except Exception:
        return {"busy": True, "busy_reason": "unknown"}


@PromptServer.instance.routes.get("/studio_native/state")
async def state(request):
    Path("/content/ai-studio/native/heartbeat").write_text(str(time.time()))
    status_file = Path("/content/ai-studio/native/plugins-status.json")
    has_status = status_file.exists()
    boot_done = getattr(PERSISTENCE, "boot_scan_done", None) if PERSISTENCE is not None else None
    boot_scanning = bool(boot_done is not None and not boot_done.is_set())
    result = await asyncio.to_thread(probe, (not has_status) and (not boot_scanning))
    if LOCAL_MODELS and LOCAL_MODELS.handoffs:
        result.update(busy=True, busy_reason="model_preparation")
    if boot_scanning:
        if not result.get("busy"):
            result.update(busy=True, busy_reason="plugins")
    elif has_status:
        query = getattr(request, "query", None) or {}
        fresh = str(query.get("fresh") or "").lower() in {"1", "true"}
        def _plugin_status():
            try:
                return PERSISTENCE.status(use_cache=not fresh)
            except TypeError:
                return PERSISTENCE.status()
        result["plugins"] = await asyncio.to_thread(_plugin_status)
        if not result["busy"] and (not result["plugins"].get("durable") or result["plugins"].get("backup_failed")):
            result.update(busy=True, busy_reason="plugins")
    result.update(boot_id=BOOT_ID, lease_id=LEASE_ID, reboot_id=REBOOT_ID)
    heal_file = ROOT / "self-heal-status.json"
    if heal_file.is_file():
        try:
            heal_data = json.loads(heal_file.read_text())
            if isinstance(heal_data, dict):
                result["self_heal"] = {
                    "comfy_restarts": int(heal_data.get("comfy_restarts") or 0),
                    "sync_restarts": int(heal_data.get("sync_restarts") or 0),
                    "tunnel_restarts": int(heal_data.get("tunnel_restarts") or 0),
                    "last_event_at": heal_data.get("last_event_at"),
                    "last_component": heal_data.get("last_component"),
                    "in_progress": bool(heal_data.get("in_progress")),
                    "unrecoverable": bool(heal_data.get("unrecoverable")),
                    "key_loss_blocked": bool(heal_data.get("key_loss_blocked") or (ROOT / "sync-keys-lost.json").is_file()),
                    "slow_warnings": heal_data.get("slow_warnings") or {},
                }
        except Exception:
            pass
    if LOCAL_MODELS is not None and hasattr(LOCAL_MODELS, "inventory_digest"):
        try:
            result["local_models_digest"] = await asyncio.to_thread(LOCAL_MODELS.inventory_digest)
        except Exception:
            pass
    return web.json_response(result)


@PromptServer.instance.routes.get("/studio_native/plugin-telemetry")
async def plugin_telemetry(request):
    path = ROOT / "plugins-telemetry.json"
    if not path.is_file():
        return web.json_response({"available": False}, status=404)
    try:
        return web.json_response(json.loads(path.read_text()))
    except Exception:
        return web.json_response({"available": False}, status=500)


@PromptServer.instance.routes.post("/studio_native/sync/drain")
async def sync_drain(request):
    from urllib.error import HTTPError

    try:
        body = await request.json()
        if not isinstance(body, dict):
            body = {}
    except Exception:
        return web.json_response({"drained": False, "reason": "invalid_json"}, status=400)

    req_lease = body.get("lease_id")
    req_boot = body.get("boot_id")
    if not LEASE_ID or req_lease != LEASE_ID:
        return web.json_response({"drained": False, "reason": "lease_mismatch"}, status=409)
    if req_boot and req_boot != BOOT_ID:
        return web.json_response({"drained": False, "reason": "boot_mismatch"}, status=409)

    fast_mode = bool(body.get("fast_mode"))
    try:
        timeout = max(1.0, min(float(body.get("timeout", 30.0)), 180.0))
        wait_open_writes_sec = max(0.0, min(float(body.get("wait_open_writes_sec", 10.0)), 60.0))
        since_seq = max(0, int(body.get("since_seq") or 0))
    except (TypeError, ValueError):
        return web.json_response({"drained": False, "reason": "invalid_parameters"}, status=400)

    if not fast_mode:
        # 1. Verify ComfyUI queue is idle before draining Drive sync.
        def _check_queue():
            with urlopen("http://127.0.0.1:8188/queue", timeout=5) as resp:
                return json.load(resp)

        try:
            qdata = await asyncio.to_thread(_check_queue)
        except Exception:
            return web.json_response({"drained": False, "reason": "queue_probe_failed"}, status=503)
        running = qdata.get("queue_running") if isinstance(qdata, dict) else None
        pending = qdata.get("queue_pending") if isinstance(qdata, dict) else None
        if not isinstance(running, list) or not isinstance(pending, list):
            return web.json_response({"drained": False, "reason": "queue_malformed"}, status=503)
        if running or pending:
            return web.json_response(
                {
                    "drained": False,
                    "reason": "queue_busy",
                    "queue_running": len(running),
                    "queue_pending": len(pending),
                },
                status=409,
            )
        if LOCAL_MODELS and LOCAL_MODELS.handoffs:
            return web.json_response({"drained": False, "reason": "model_preparation"}, status=409)
        if await asyncio.to_thread(manager_busy):
            return web.json_response({"drained": False, "reason": "manager_busy"}, status=409)
        if PERSISTENCE is not None:
            def _fresh_plugin_status():
                try:
                    return PERSISTENCE.status(use_cache=False)
                except TypeError:
                    return PERSISTENCE.status()

            plugins = await asyncio.to_thread(_fresh_plugin_status)
            if isinstance(plugins, dict) and (plugins.get("durable") is False or plugins.get("backup_failed")):
                return web.json_response(
                    {"drained": False, "reason": "plugins_unsynced", "plugins": plugins},
                    status=409,
                )

    def _call_daemon_drain():
        return _sync_control(
            "POST",
            "/drain",
            {"timeout": timeout, "wait_open_writes_sec": wait_open_writes_sec},
            timeout=timeout + 10.0,
            root=ROOT,
        )

    try:
        drain_res = await asyncio.to_thread(_call_daemon_drain)
    except HTTPError as exc:
        err_payload = {"drained": False, "reason": f"sync_http_{exc.code}"}
        try:
            parsed = json.loads(exc.read().decode("utf-8"))
            if isinstance(parsed, dict):
                err_payload = {
                    "drained": bool(parsed.get("drained")),
                    "reason": parsed.get("reason") or err_payload["reason"],
                    "status": _sanitize_drive_sync(parsed.get("status")) if isinstance(parsed.get("status"), dict) else None,
                }
        except Exception:
            pass
        return web.json_response(err_payload, status=503)
    except Exception:
        return web.json_response({"drained": False, "reason": "sync_daemon_unreachable"}, status=503)

    if not isinstance(drain_res, dict) or not drain_res.get("drained"):
        return web.json_response(
            {
                "drained": False,
                "reason": (drain_res.get("reason") if isinstance(drain_res, dict) else None) or "drain_incomplete",
                "status": _sanitize_drive_sync(drain_res.get("status")) if isinstance(drain_res, dict) and isinstance(drain_res.get("status"), dict) else None,
            },
            status=503,
        )

    completions = []
    try:
        comp_res = await asyncio.to_thread(
            _sync_control, "GET", f"/completions?since_seq={since_seq}&limit=500", None, timeout=5.0, root=ROOT
        )
        if isinstance(comp_res, dict) and isinstance(comp_res.get("completions"), list):
            completions = comp_res["completions"]
    except Exception:
        completions = []

    return web.json_response(
        {
            "drained": True,
            "lease_id": LEASE_ID,
            "boot_id": BOOT_ID,
            "status": _sanitize_drive_sync(drain_res.get("status")),
            "completions": completions,
        }
    )


@PromptServer.instance.routes.get("/studio_native/sync/completions")
async def sync_completions(request):
    query = getattr(request, "query", None) or {}
    req_lease = query.get("lease_id")
    if req_lease and (not LEASE_ID or req_lease != LEASE_ID):
        return web.json_response({"error": "lease_mismatch"}, status=409)
    try:
        since_seq = max(0, int(query.get("since_seq") or 0))
        limit = max(1, min(int(query.get("limit") or 200), 1000))
    except (TypeError, ValueError):
        return web.json_response({"error": "invalid_query_parameters"}, status=400)
    try:
        res = await asyncio.to_thread(
            _sync_control, "GET", f"/completions?since_seq={since_seq}&limit={limit}", None, timeout=5.0, root=ROOT
        )
    except Exception:
        return web.json_response({"error": "sync_daemon_unreachable"}, status=503)
    items = res.get("completions") if isinstance(res, dict) and isinstance(res.get("completions"), list) else []
    return web.json_response({"completions": items, "lease_id": LEASE_ID})


@web.middleware
async def bind_restart(request, handler):
    global REBOOT_ID
    restart_id = request.headers.get("X-Studio-Restart-Id")
    if request.path.removeprefix("/api") != "/v2/manager/reboot" or not restart_id:
        return await handler(request)
    if (not LEASE_ID or request.headers.get("X-Studio-Restart-Lease") != LEASE_ID
            or request.headers.get("X-Studio-Restart-Boot") != BOOT_ID or REBOOT_ID):
        return web.json_response({"error": "会话或进程已切换，或已受理重启"}, status=409)
    if PERSISTENCE is not None:
        def _reboot_status():
            try:
                return PERSISTENCE.status(use_cache=True)
            except TypeError:
                return PERSISTENCE.status()
        plugins = await asyncio.to_thread(_reboot_status)
        if not plugins.get("durable") or plugins.get("backup_failed"):
            return web.json_response({"error": "Manager 插件归档尚未同步至 Drive"}, status=423)
    if REBOOT_ID:
        return web.json_response({"error": "Manager 已受理重启"}, status=409)
    REBOOT_ID = restart_id
    reboot_marker = ROOT / "reboot-active"
    try:
        tmp = ROOT / "reboot-active.tmp"
        tmp.write_text(json.dumps({"reboot_id": restart_id, "at": time.time()}))
        tmp.replace(reboot_marker)
    except OSError:
        pass
    try:
        response = await handler(request)
    except web.HTTPClientError:
        REBOOT_ID = None
        try:
            reboot_marker.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    if 400 <= response.status < 500:
        REBOOT_ID = None
        try:
            reboot_marker.unlink(missing_ok=True)
        except OSError:
            pass
    return response


PromptServer.instance.app.middlewares.append(bind_restart)

import sys
sys.path.insert(0, "/content/ai-studio/native")
from node_persistence import install
PERSISTENCE = install(PromptServer.instance, Path("/content/ai-studio/native"), manager_busy)
LOCAL_MODELS = None
if (ROOT / "local-model-config.json").exists():
    import folder_paths
    from nodes import NODE_CLASS_MAPPINGS
    from native_models import install as install_models
    LOCAL_MODELS = install_models(PromptServer.instance, ROOT, folder_paths, NODE_CLASS_MAPPINGS)
NODE_CLASS_MAPPINGS = {}
'''


WATCHDOG = r"""import base64
import contextlib
import ctypes
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path("/content/ai-studio/native")
REBOOT_GRACE_SECONDS = 2100.0
WINDOW_SECONDS = 600.0
TUNNEL_MAX_RESTARTS = 5
SYNC_MAX_RESTARTS = 3
COMFY_MAX_RESTARTS = 3
BACKOFF_STEPS = (5.0, 15.0, 30.0)
DRIVE_ENCRYPTION_PROTOCOL_VERSION = 1
_KEY_BUNDLE_FORMAT = "CGS-SESSION-KEYS-V1"
_KEY_ID_PREFIX = b"CGSENC/v1/key-id"
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")


def harden_key_holding_process() -> dict:
    info = {"platform": sys.platform}
    if sys.platform.startswith("linux"):
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        rc = int(libc.prctl(4, 0, 0, 0, 0))
        if rc != 0:
            raise RuntimeError(f"prctl(PR_SET_DUMPABLE, 0) failed errno={ctypes.get_errno()}")
        after = int(libc.prctl(3, 0, 0, 0, 0))
        if after != 0:
            raise RuntimeError(f"PR_GET_DUMPABLE remained {after}")
        info["dumpable"] = after
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        soft, hard = resource.getrlimit(resource.RLIMIT_CORE)
        if soft != 0 or hard != 0:
            raise RuntimeError(f"RLIMIT_CORE remained {(soft, hard)}")
        info["rlimit_core"] = [soft, hard]
    except ImportError:
        pass
    return info


class _WatchdogKeyStore:
    '''Lease-bounded in-memory encryption key store for watchdog sync restarts (§4.2).'''

    def __init__(self, metadata: dict, keys: dict, *, lease_id: str | None = None, deadline_epoch: float | None = None):
        self.metadata = dict(metadata)
        self._keys = dict(keys)
        self.lease_id = str(lease_id or metadata.get("lease_id") or "").strip()
        self.deadline_epoch = float(deadline_epoch) if deadline_epoch is not None else None
        self._cleared = False

    def __repr__(self) -> str:
        return (
            f"_WatchdogKeyStore(lease_id={self.lease_id!r}, key_count={len(self._keys)}, "
            f"cleared={self._cleared!r}, keys='<redacted>')"
        )

    __str__ = __repr__

    def is_valid_for_lease(self, root: Path, now: float) -> tuple[bool, str | None]:
        if self._cleared or not self._keys:
            return False, "keys_empty"
        if self.deadline_epoch is not None and now >= self.deadline_epoch:
            return False, "lease_expired"
        lease_file = root / "restart-lease"
        if lease_file.is_file():
            try:
                active_lease = lease_file.read_text(encoding="utf-8").strip()
            except OSError:
                active_lease = ""
            if active_lease and self.lease_id and active_lease != self.lease_id:
                return False, "lease_changed"
        return True, None

    def to_pipe_bytes(self) -> bytes:
        if self._cleared or not self._keys:
            raise RuntimeError("watchdog key store is empty")
        encoded = {
            kid: base64.urlsafe_b64encode(self._keys[kid]).decode("ascii").rstrip("=")
            for kid in sorted(self._keys.keys())
        }
        payload = {
            **self.metadata,
            "format": _KEY_BUNDLE_FORMAT,
            "protocol_version": DRIVE_ENCRYPTION_PROTOCOL_VERSION,
            "keys": encoded,
        }
        return json.dumps(payload, separators=(",", ":"), sort_keys=True, ensure_ascii=True).encode("utf-8")

    def clear(self) -> None:
        self._keys.clear()
        self._cleared = True
        gc.collect()


def load_watchdog_key_store_from_fd(
    fd: int,
    *,
    lease_id: str | None = None,
    deadline_epoch: float | None = None,
) -> _WatchdogKeyStore:
    harden_key_holding_process()
    with os.fdopen(fd, "rb") as kf:
        raw = kf.read()
    bundle = json.loads(raw.decode("utf-8"))
    del raw
    if not isinstance(bundle, dict) or bundle.get("format") != _KEY_BUNDLE_FORMAT:
        raise RuntimeError("invalid watchdog key bundle format")
    if bundle.get("protocol_version") != DRIVE_ENCRYPTION_PROTOCOL_VERSION:
        raise RuntimeError("unsupported watchdog key bundle protocol_version")
    raw_keys = bundle.get("keys")
    if not isinstance(raw_keys, dict) or not raw_keys:
        raise RuntimeError("watchdog key bundle has no keys")
    parsed: dict[str, bytes] = {}
    for kid, enc in raw_keys.items():
        if not isinstance(kid, str) or not _HEX32_RE.fullmatch(kid) or not isinstance(enc, str) or "=" in enc:
            raise RuntimeError("invalid key entry in watchdog bundle")
        padded = enc + ("=" * ((4 - len(enc) % 4) % 4))
        mk = base64.urlsafe_b64decode(padded.encode("ascii"))
        if len(mk) != 32 or hashlib.sha256(_KEY_ID_PREFIX + mk).digest()[:16].hex() != kid:
            raise RuntimeError("key fingerprint mismatch in watchdog bundle")
        parsed[kid] = mk
    meta = {k: v for k, v in bundle.items() if k != "keys"}
    return _WatchdogKeyStore(meta, parsed, lease_id=lease_id, deadline_epoch=deadline_epoch)


def _spawn_sync_with_keys(sync_args: list, key_store: _WatchdogKeyStore, output, popen_fn):
    wire = key_store.to_pipe_bytes()
    kr, kw = os.pipe()
    try:
        args = [*sync_args, "--drive-keys-fd", str(kr)]
        proc = popen_fn(
            args,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            pass_fds=(kr,),
            close_fds=True,
            start_new_session=True,
        )
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(kr)
        with contextlib.suppress(OSError):
            os.close(kw)
        del wire
        gc.collect()
        raise
    os.close(kr)
    try:
        with os.fdopen(kw, "wb") as kf:
            kf.write(wire)
    except BaseException:
        with contextlib.suppress(Exception):
            proc.terminate()
        raise
    finally:
        del wire
        gc.collect()
    return proc


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def _read_json(path: Path, default=None):
    try:
        if path.is_file():
            data = json.loads(path.read_text())
            if isinstance(data, dict):
                return data
    except (OSError, ValueError):
        pass
    return {} if default is None else default


def proc_start_id(pid: int, proc_root: Path = Path("/proc")) -> str | None:
    try:
        raw = (proc_root / str(pid) / "stat").read_text()
        rest = raw.rsplit(")", 1)[1].split()
        return rest[19]
    except (OSError, IndexError, ValueError):
        return None


def proc_alive(pid, start_id, proc_root: Path = Path("/proc")) -> bool:
    if not pid or not start_id:
        return False
    try:
        raw = (proc_root / str(pid) / "stat").read_text()
        rest = raw.rsplit(")", 1)[1].split()
        proc_state = rest[0]
        actual = rest[19]
        if proc_state == "Z":
            return False
        return actual == str(start_id)
    except (OSError, IndexError, ValueError):
        return False


def is_reboot_active(root: Path, now: float) -> bool:
    marker = root / "reboot-active"
    if not marker.is_file():
        return False
    data = _read_json(marker)
    ts = data.get("at")
    if isinstance(ts, (int, float)) and now - float(ts) < REBOOT_GRACE_SECONDS:
        return True
    try:
        if now - marker.stat().st_mtime < REBOOT_GRACE_SECONDS:
            return True
    except OSError:
        return False
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass
    return False


def _http_ok(url: str, *, data: bytes | None = None, headers: dict | None = None, timeout: float = 3.0) -> bool:
    try:
        req_headers = dict(headers or {})
        if data is not None and "Content-Type" not in req_headers:
            req_headers["Content-Type"] = "application/json"
        req = Request(url, data=data, headers=req_headers) if (data is not None or req_headers) else url
        with urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False


def _sync_status_ok(root: Path, sync_addr: str, http_ok_fn, *, timeout: float = 3.0) -> bool:
    url = f"http://{sync_addr}/status"
    token_file = root / "sync-token"
    token = ""
    try:
        if token_file.is_file():
            token = token_file.read_text().strip()
    except OSError:
        token = ""
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    try:
        return bool(http_ok_fn(url, headers=headers, timeout=timeout))
    except TypeError:
        return bool(http_ok_fn(url, timeout=timeout))


def _load_status(root: Path) -> dict:
    base = {
        "comfy_restarts": 0,
        "sync_restarts": 0,
        "tunnel_restarts": 0,
        "last_event_at": None,
        "last_component": None,
        "in_progress": False,
        "unrecoverable": False,
        "key_loss_blocked": False,
        "slow_warnings": {},
        "history": {"comfy": [], "sync": [], "tunnel": []},
    }
    saved = _read_json(root / "self-heal-status.json")
    base.update(saved)
    history = base.get("history")
    if not isinstance(history, dict):
        history = {}
    base["history"] = {
        "comfy": list(history.get("comfy") or []),
        "sync": list(history.get("sync") or []),
        "tunnel": list(history.get("tunnel") or []),
    }
    if not isinstance(base.get("slow_warnings"), dict):
        base["slow_warnings"] = {}
    return base


def _prune(stamps: list, now: float) -> list[float]:
    return [float(t) for t in stamps if isinstance(t, (int, float)) and now - float(t) < WINDOW_SECONDS]


def _save_status(root: Path, status: dict) -> None:
    try:
        _atomic_json(root / "self-heal-status.json", status)
    except OSError:
        pass


def heal_cycle(
    root: Path = ROOT,
    *,
    clock=time.time,
    sleep_fn=time.sleep,
    proc_root: Path = Path("/proc"),
    popen_fn=subprocess.Popen,
    run_fn=subprocess.run,
    http_ok_fn=_http_ok,
    key_store: _WatchdogKeyStore | None = None,
) -> dict:
    now = float(clock())
    state_path = root / "state.json"
    state = _read_json(state_path)
    status = _load_status(root)
    if key_store is not None and not key_store._cleared:
        valid_lease, invalid_reason = key_store.is_valid_for_lease(root, now)
        if not valid_lease:
            key_store.clear()
            status["keys_cleared_reason"] = invalid_reason
            status["last_event_at"] = now
            _save_status(root, status)
    if not state:
        return status

    self_heal_enabled = state.get("self_heal_enabled", True) is not False
    state_dirty = False
    status_dirty = False

    # 1. cloudflared tunnel supervision (L1)
    tunnel_pid = state.get("tunnel_pid")
    tunnel_start_id = state.get("tunnel_start_id")
    if state.get("connection_mode") != "native_ssh" and not proc_alive(tunnel_pid, tunnel_start_id, proc_root=proc_root):
        recent = _prune(status["history"]["tunnel"], now)
        status["history"]["tunnel"] = recent
        if len(recent) < TUNNEL_MAX_RESTARTS and state.get("tunnel_binary"):
            binary = state["tunnel_binary"]
            with (root / "tunnel.log").open("ab") as log:
                tunnel = popen_fn(
                    [binary, "tunnel", "--no-autoupdate", "--protocol", "http2",
                     "--metrics", "127.0.0.1:20241", "run", "--token-file", str(root / "tunnel.token")],
                    stdout=log, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True,
                )
            state["tunnel_pid"] = tunnel.pid
            new_sid = proc_start_id(tunnel.pid, proc_root=proc_root)
            if new_sid is not None:
                state["tunnel_start_id"] = new_sid
            recent.append(now)
            status["tunnel_restarts"] = int(status.get("tunnel_restarts") or 0) + 1
            status["last_event_at"] = now
            status["last_component"] = "cloudflared"
            state_dirty = True
            status_dirty = True

    # 2. Drive API sync daemon supervision (L1, anti-false-kill: only when PID dead or Z)
    sync_doc = _read_json(root / "sync-state.json")
    sync_pid = sync_doc.get("sync_pid") or state.get("sync_pid")
    sync_start_id = sync_doc.get("sync_start_id") or state.get("sync_start_id")
    sync_args = state.get("sync_args") or sync_doc.get("sync_args")
    if isinstance(sync_args, list) and sync_args and str(sync_args[0]).endswith(".py") and sys.executable:
        sync_args = [sys.executable, *sync_args]
    sync_addr = str(sync_doc.get("sync_addr") or state.get("sync_addr") or "127.0.0.1:5573")
    if self_heal_enabled and sync_pid and sync_start_id and isinstance(sync_args, list) and sync_args:
        if proc_alive(sync_pid, sync_start_id, proc_root=proc_root):
            # Process is alive: NEVER kill; only record slow /status warning.
            if not _sync_status_ok(root, sync_addr, http_ok_fn, timeout=3.0):
                status["slow_warnings"]["sync"] = {"at": now, "reason": "status_timeout"}
                status_dirty = True
            elif "sync" in status["slow_warnings"]:
                status["slow_warnings"].pop("sync", None)
                status_dirty = True
        else:
            enc_policy = _read_json(root / "drive-encryption-policy.json")
            requires_keys = bool(enc_policy.get("requires_key_delivery"))
            if requires_keys:
                valid_keys = False
                loss_reason = "all_key_holders_lost"
                if key_store is not None:
                    valid_keys, bad_reason = key_store.is_valid_for_lease(root, now)
                    if not valid_keys:
                        key_store.clear()
                        loss_reason = bad_reason or "all_key_holders_lost"
                if not valid_keys:
                    # Fail-closed (§4.2): NEVER restart encrypted sync in plaintext when keys are lost!
                    _atomic_json(
                        root / "sync-keys-lost.json",
                        {
                            "lease_id": enc_policy.get("lease_id"),
                            "scope_digest": enc_policy.get("scope_digest"),
                            "policy_version": enc_policy.get("policy_version"),
                            "at": now,
                            "reason": loss_reason,
                        },
                    )
                    status["key_loss_blocked"] = True
                    status["unrecoverable"] = True
                    status["last_event_at"] = now
                    status["last_component"] = "drive_sync_keys_lost"
                    status_dirty = True
                    recent = None
                else:
                    recent = _prune(status["history"]["sync"], now)
            else:
                recent = _prune(status["history"]["sync"], now)
            if recent is not None:
                status["history"]["sync"] = recent
                if len(recent) >= SYNC_MAX_RESTARTS:
                    if not status.get("unrecoverable"):
                        status["unrecoverable"] = True
                        status["last_event_at"] = now
                        status["last_component"] = "drive_sync"
                        status_dirty = True
                else:
                    delay = BACKOFF_STEPS[min(len(recent), len(BACKOFF_STEPS) - 1)]
                    status["in_progress"] = True
                    _save_status(root, status)
                    try:
                        sleep_fn(delay)
                        with (root / "sync.log").open("ab") as output:
                            if requires_keys and key_store is not None:
                                proc = _spawn_sync_with_keys(sync_args, key_store, output, popen_fn)
                            else:
                                proc = popen_fn(
                                    sync_args, stdin=subprocess.DEVNULL, stdout=output,
                                    stderr=subprocess.STDOUT, close_fds=True, start_new_session=True,
                                )
                        deadline = time.monotonic() + 30.0
                        ready = False
                        while time.monotonic() < deadline:
                            if callable(getattr(proc, "poll", None)) and proc.poll() is not None:
                                break
                            if _sync_status_ok(root, sync_addr, http_ok_fn, timeout=2.0):
                                ready = True
                                break
                            sleep_fn(0.2)
                        recent.append(float(clock()))
                        status["last_event_at"] = float(clock())
                        status["last_component"] = "drive_sync"
                        if ready:
                            state["sync_pid"] = proc.pid
                            new_sid = proc_start_id(proc.pid, proc_root=proc_root)
                            if new_sid is not None:
                                state["sync_start_id"] = new_sid
                            status["sync_restarts"] = int(status.get("sync_restarts") or 0) + 1
                            status["key_loss_blocked"] = False
                            status["slow_warnings"].pop("sync", None)
                            with contextlib.suppress(OSError):
                                (root / "sync-keys-lost.json").unlink(missing_ok=True)
                            state_dirty = True
                        elif callable(getattr(proc, "poll", None)) and proc.poll() is None:
                            try:
                                proc.terminate()
                            except Exception:
                                pass
                        status_dirty = True
                    finally:
                        status["in_progress"] = False
                        _save_status(root, status)

    # 3. ComfyUI supervision (L2, anti-false-kill: only when PID dead/Z & not planned reboot)
    def _adopt_comfy_runtime() -> bool:
        info = _read_json(root / "comfy-runtime.json")
        npid = info.get("pid")
        nsid = info.get("comfy_start_id")
        if npid and nsid and proc_alive(npid, nsid, proc_root=proc_root):
            if state.get("pid") != npid or state.get("comfy_start_id") != nsid:
                state["pid"] = npid
                state["comfy_start_id"] = nsid
                return True
        return False

    comfy_pid = state.get("pid")
    comfy_start_id = state.get("comfy_start_id")
    comfy_args = state.get("comfy_args")
    comfy_cwd = state.get("comfy_cwd") or state.get("comfy")
    if self_heal_enabled and comfy_pid and comfy_start_id and isinstance(comfy_args, list) and comfy_args:
        if not proc_alive(comfy_pid, comfy_start_id, proc_root=proc_root) and _adopt_comfy_runtime():
            comfy_pid = state["pid"]
            comfy_start_id = state["comfy_start_id"]
            state_dirty = True
        if proc_alive(comfy_pid, comfy_start_id, proc_root=proc_root):
            # Process is alive: NEVER kill! Only record slow /system_stats warning.
            if not http_ok_fn("http://127.0.0.1:8188/system_stats", timeout=3.0):
                status["slow_warnings"]["comfy"] = {"at": now, "reason": "stats_timeout"}
                status_dirty = True
            elif "comfy" in status["slow_warnings"]:
                status["slow_warnings"].pop("comfy", None)
                status_dirty = True
        elif is_reboot_active(root, now):
            # Planned ComfyUI-Manager reboot in progress: do not interfere.
            pass
        elif http_ok_fn("http://127.0.0.1:8188/system_stats", timeout=3.0):
            # A new ComfyUI process is already serving port 8188 (e.g. after Manager reboot).
            if _adopt_comfy_runtime():
                state_dirty = True
        else:
            recent = _prune(status["history"]["comfy"], now)
            status["history"]["comfy"] = recent
            if len(recent) >= COMFY_MAX_RESTARTS:
                if not status.get("unrecoverable"):
                    status["unrecoverable"] = True
                    status["last_event_at"] = now
                    status["last_component"] = "comfyui"
                    status_dirty = True
            else:
                delay = BACKOFF_STEPS[min(len(recent), len(BACKOFF_STEPS) - 1)]
                status["in_progress"] = True
                _save_status(root, status)
                try:
                    sleep_fn(delay)
                    if is_reboot_active(root, float(clock())) or http_ok_fn("http://127.0.0.1:8188/system_stats", timeout=3.0):
                        if _adopt_comfy_runtime():
                            state_dirty = True
                    else:
                        comfy_log = Path(state.get("comfy_log") or str(root / "comfy.log"))
                        comfy_log.parent.mkdir(parents=True, exist_ok=True)
                        comfy_env = dict(os.environ)
                        comfy_env["PYTHONNOUSERSITE"] = "1"
                        comfy_env["UV_SYSTEM_PYTHON"] = "false"
                        comfy_env.pop("PYTHONPATH", None)
                        venv_dir = state.get("venv_dir")
                        if isinstance(venv_dir, str) and venv_dir:
                            comfy_env["VIRTUAL_ENV"] = venv_dir
                            comfy_env["PIP_REQUIRE_VIRTUALENV"] = "true"
                            vbin = str(Path(venv_dir) / "bin")
                            parts = [p for p in comfy_env.get("PATH", "").split(os.pathsep) if p and p != vbin]
                            comfy_env["PATH"] = os.pathsep.join([vbin, *parts])
                        with comfy_log.open("ab") as log:
                            log_offset = log.tell()
                            proc = popen_fn(
                                comfy_args, cwd=comfy_cwd, env=comfy_env, stdout=log,
                                stderr=subprocess.STDOUT, close_fds=True, start_new_session=True,
                            )
                        deadline = time.monotonic() + 300.0
                        ready = False
                        while time.monotonic() < deadline:
                            if http_ok_fn("http://127.0.0.1:8188/system_stats", timeout=3.0):
                                ready = True
                                break
                            if callable(getattr(proc, "poll", None)) and proc.poll() is not None:
                                break
                            sleep_fn(0.5)
                        recent.append(float(clock()))
                        status["last_event_at"] = float(clock())
                        status["last_component"] = "comfyui"
                        if ready:
                            state["pid"] = proc.pid
                            new_sid = proc_start_id(proc.pid, proc_root=proc_root)
                            if new_sid is not None:
                                state["comfy_start_id"] = new_sid
                            state["comfy_log_offset"] = log_offset
                            status["comfy_restarts"] = int(status.get("comfy_restarts") or 0) + 1
                            status["slow_warnings"].pop("comfy", None)
                            state_dirty = True
                        elif callable(getattr(proc, "poll", None)) and proc.poll() is None:
                            try:
                                proc.terminate()
                            except Exception:
                                pass
                        status_dirty = True
                finally:
                    status["in_progress"] = False
                    _save_status(root, status)

    if state_dirty:
        _atomic_json(state_path, state)
    if status_dirty:
        _save_status(root, status)
    return status


def check_idle_unassign(root: Path, namespace: dict, *, clock=time.time, sleep_fn=time.sleep, unassign_fn=None) -> bool:
    status = _load_status(root)
    if status.get("in_progress") or status.get("key_loss_blocked") or (root / "sync-keys-lost.json").is_file() or is_reboot_active(root, float(clock())):
        return False
    heartbeat = float((root / "heartbeat").read_text())
    if float(clock()) - heartbeat < 1200:
        return False
    with urlopen("http://127.0.0.1:8188/queue", timeout=8) as response:
        queue = json.load(response)
    if queue.get("queue_running") or queue.get("queue_pending") or namespace["probe"]()["busy"]:
        return False
    # Two clear probes avoid releasing during the handoff from queued work to persistence.
    sleep_fn(10)
    if _load_status(root).get("in_progress") or is_reboot_active(root, float(clock())):
        return False
    with urlopen("http://127.0.0.1:8188/queue", timeout=8) as response:
        queue = json.load(response)
    if float(clock()) - float((root / "heartbeat").read_text()) < 1200:
        return False
    if queue.get("queue_running") or queue.get("queue_pending") or namespace["probe"]()["busy"]:
        return False
    if unassign_fn is not None:
        unassign_fn()
    else:
        from google.colab import runtime
        runtime.unassign()
    return True


def main_loop(argv: list | None = None):
    args = list(sys.argv[1:] if argv is None else argv)
    root = ROOT
    keys_fd: int | None = None
    lease_id: str | None = None
    lease_deadline: float | None = None
    i = 0
    while i < len(args):
        flag = args[i]
        if flag == "--drive-keys-fd" and i + 1 < len(args):
            keys_fd = int(args[i + 1])
            i += 2
        elif flag == "--lease-id" and i + 1 < len(args):
            lease_id = args[i + 1]
            i += 2
        elif flag == "--lease-deadline" and i + 1 < len(args):
            lease_deadline = float(args[i + 1])
            i += 2
        elif flag == "--root" and i + 1 < len(args):
            root = Path(args[i + 1])
            i += 2
        else:
            i += 1
    key_store = None
    if keys_fd is not None:
        key_store = load_watchdog_key_store_from_fd(keys_fd, lease_id=lease_id, deadline_epoch=lease_deadline)
        keys_fd = None
    source = (root / "probe.py").read_text()
    namespace = {}
    exec(compile(source, "native_probe", "exec"), namespace)
    try:
        while True:
            time.sleep(15)
            try:
                heal_cycle(root, key_store=key_store)
            except Exception:
                pass
            try:
                if check_idle_unassign(root, namespace):
                    break
            except Exception:
                # Unknown state must not interrupt generation or lose pending Drive writes.
                continue
    finally:
        if key_store is not None:
            key_store.clear()


if __name__ == "__main__":
    main_loop()
"""


def _flag(name: str, default: bool = True) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "off", "no"}


def model_paths(mount):
    # JSON is valid YAML and accepted by ComfyUI's official extra-model-paths loader.
    paths = {"base_path": str(mount), "is_default": True}
    for category in CATEGORIES:
        rel_dir = CATEGORY_DIRECTORIES.get(category, category)
        paths[category] = f"models/{rel_dir}\nmodels/native-index/{rel_dir}"
    paths["diffusion_models"] += "\nmodels/unet\nmodels/native-index/unet"
    paths["text_encoders"] += "\nmodels/clip\nmodels/native-index/clip"
    paths["seedvr2"] = paths["SEEDVR2"]
    return {"studio_drive": paths}


def _write_secret(path, content):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as output:
        output.write(content)
    path.chmod(0o600)


def install_cloudflared(root, worker):
    existing = shutil.which("cloudflared")
    if existing:
        return existing
    binary = root / "cloudflared"
    if binary.is_file():
        return str(binary)
    pinned_version = os.getenv("CLOUDFLARED_VERSION", "").strip()
    expected_sha256 = os.getenv("CLOUDFLARED_SHA256", "").strip().lower()
    if pinned_version:
        if not re.fullmatch(r"[0-9A-Za-z._-]{1,64}", pinned_version):
            raise RuntimeError("invalid CLOUDFLARED_VERSION format")
        url = f"https://github.com/cloudflare/cloudflared/releases/download/{pinned_version}/cloudflared-linux-amd64"
    else:
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"
    if expected_sha256 and not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise RuntimeError("invalid CLOUDFLARED_SHA256 format")
    partial = root / "cloudflared.partial"
    try:
        with urlopen(url, timeout=60) as response:
            worker._stream_output(response, partial, 100 * 1024**2)
        if expected_sha256:
            with partial.open("rb") as source:
                actual = hashlib.file_digest(source, "sha256").hexdigest()
            if actual != expected_sha256:
                raise RuntimeError("cloudflared release checksum mismatch")
        partial.chmod(0o700)
        partial.replace(binary)
        return str(binary)
    finally:
        partial.unlink(missing_ok=True)


def _sync_log_error(log: Path, secret: dict) -> str:
    if not log.is_file():
        return "Drive 同步守护未提供错误详情"
    text = log.read_text(errors="replace")[-8000:]
    for value in secret.values():
        if isinstance(value, str) and value:
            text = text.replace(value, "[redacted]")
    text = re.sub(
        r'(?i)(authorization|(?:access|refresh)[_-]?token|client[_-]?secret|password|api[_-]?key)["\s]*[:=]["\s]*[^\s,}"]+',
        r"\1=[redacted]",
        text,
    )
    return text.strip()[-1200:] or "Drive 同步守护未提供错误详情"


def drive_module_paths(*, require_client: bool):
    """MCP requires the client. Older execution directories can lack the Drive helpers."""
    yield Path(__file__).with_name("node_persistence.py")
    client = Path(__file__).with_name("native_drive_client.py")
    if require_client or client.is_file():
        yield client
    for name in ("native_drive_sync.py", "drive_crypto.py"):
        source = Path(__file__).with_name(name)
        if source.is_file():
            yield source


def _write_drive_auth(root, secret) -> Path | None:
    required = ("refresh_token", "client_id", "client_secret", "owner_folder_id")
    if not all(secret.get(k) for k in required):
        return None
    auth_path = root / "drive-auth.json"
    payload = {
        "client_id": secret["client_id"],
        "client_secret": secret["client_secret"],
        "refresh_token": secret["refresh_token"],
        "access_token": secret.get("access_token") or "",
        "expires_at": secret.get("expires_at") or secret.get("access_token_expires_at") or 0,
        "owner_folder_id": secret["owner_folder_id"],
        "native_drive_subdir": secret.get("native_drive_subdir") or "native-comfy",
        "lease_id": secret.get("lease_id") or "",
    }
    _write_secret(auth_path, json.dumps(payload, ensure_ascii=False, indent=2))
    return auth_path


def ensure_sync_token(root: Path) -> str:
    """Create or reuse the 256-bit Bearer token (0600) for 127.0.0.1:5573."""
    token_path = root / "sync-token"
    if token_path.is_file():
        existing = token_path.read_text(encoding="utf-8").strip()
        if len(existing) >= 32:
            token_path.chmod(0o600)
            return existing
    token = secrets.token_hex(32)
    _write_secret(token_path, token + "\n")
    return token


_NON_SECRET_ENC_POLICY_FIELDS = (
    "protocol_version",
    "scope_digest",
    "owner_id",
    "drive_account_id",
    "native_drive_subdir",
    "owner_folder_id",
    "lease_id",
    "enabled",
    "ever_enabled",
    "input_sync_policy",
    "policy_version",
    "active_key_id",
    "required_key_ids",
    "delivered_key_ids",
    "requires_key_delivery",
)


def _write_drive_encryption_policy(
    root: Path,
    enc_policy: dict | None,
    *,
    lease_deadline_epoch: float | None = None,
) -> Path | None:
    """Persist strictly non-secret Drive encryption policy metadata (mode 0600) for sync/watchdog/teardown."""
    policy_path = root / "drive-encryption-policy.json"
    if not isinstance(enc_policy, dict):
        policy_path.unlink(missing_ok=True)
        return None
    sanitized = {k: enc_policy[k] for k in _NON_SECRET_ENC_POLICY_FIELDS if k in enc_policy}
    if lease_deadline_epoch is not None:
        sanitized["lease_deadline_epoch"] = float(lease_deadline_epoch)
    _write_secret(policy_path, json.dumps(sanitized, sort_keys=True, separators=(",", ":")))
    return policy_path


def hydrate_workspace(
    root: Path,
    worker,
    *,
    local_min_free_gb: int = 20,
    key_holder=None,
) -> None:
    """Run boot-time hydration (user/, warmup/, bounded input/) via native_drive_sync.py."""
    auth_path = root / "drive-auth.json"
    sync_script = root / "native_drive_sync.py"
    if not auth_path.is_file() or not sync_script.is_file():
        return
    base_args = [
        sys.executable,
        str(sync_script),
        "hydrate",
        "--root",
        str(root),
        "--local-min-free-gb",
        str(int(local_min_free_gb)),
    ]
    if key_holder is not None:
        key_holder.run_with_keys_pipe(
            lambda kr: [*base_args, "--drive-keys-fd", str(kr)],
            timeout=180,
        )
        return
    worker._run(base_args, timeout=180)


def start_drive_sync(
    root: Path,
    worker,
    secret: dict,
    *,
    local_min_free_gb: int = 20,
    startup_timeout: float = 30.0,
    key_holder=None,
) -> tuple[subprocess.Popen | None, dict]:
    """Start the local 127.0.0.1:5573 Google Drive API v3 incremental sync daemon."""
    auth_path = root / "drive-auth.json"
    sync_script = root / "native_drive_sync.py"
    if not auth_path.is_file() or not sync_script.is_file():
        return None, {}
    token = ensure_sync_token(root)
    log_path = root / "sync.log"
    if not log_path.exists():
        _write_secret(log_path, "")
    else:
        log_path.chmod(0o600)
    sync_args = [
        sys.executable,
        str(sync_script),
        "serve",
        "--root",
        str(root),
        "--local-min-free-gb",
        str(int(local_min_free_gb)),
    ]
    with log_path.open("ab") as output:
        if key_holder is not None:
            proc = key_holder.spawn_with_keys_pipe(
                lambda kr: [*sync_args, "--drive-keys-fd", str(kr)],
                popen_kwargs={
                    "stdin": subprocess.DEVNULL,
                    "stdout": output,
                    "stderr": subprocess.STDOUT,
                    "start_new_session": True,
                },
            )
        else:
            proc = subprocess.Popen(
                sync_args,
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                close_fds=True,
                start_new_session=True,
            )
    try:
        deadline = time.monotonic() + max(1.0, float(startup_timeout))
        sync_addr = SYNC_DEFAULT_ADDR
        ready = False
        while True:
            if callable(getattr(proc, "poll", None)) and proc.poll() is not None:
                raise RuntimeError("Drive 增量同步守护启动失败：" + _sync_log_error(log_path, secret))
            state_file = root / "sync-state.json"
            if state_file.is_file():
                try:
                    parsed = json.loads(state_file.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict) and isinstance(parsed.get("sync_addr"), str) and parsed["sync_addr"].strip():
                        sync_addr = parsed["sync_addr"].strip()
                except (OSError, ValueError):
                    pass
            try:
                req = Request(
                    f"http://{sync_addr}/status",
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
                )
                with urlopen(req, timeout=2.0) as resp:
                    if 200 <= getattr(resp, "status", 200) < 300:
                        ready = True
                        break
            except Exception:
                pass
            if time.monotonic() >= deadline:
                raise RuntimeError("Drive 增量同步守护就绪超时：" + _sync_log_error(log_path, secret))
            time.sleep(0.15)
        if not ready:
            raise RuntimeError("Drive 增量同步守护未就绪")
        try:
            sync_start_id = worker._process_metadata(proc.pid)["start_id"]
        except Exception:
            sync_start_id = None
        sync_meta = {
            "sync_pid": proc.pid,
            "sync_start_id": sync_start_id,
            "sync_args": sync_args,
            "sync_addr": sync_addr,
        }
        state_file = root / "sync-state.json"
        if state_file.is_file():
            try:
                parsed = json.loads(state_file.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    for key in ("sync_pid", "sync_start_id", "sync_addr"):
                        if parsed.get(key) is not None:
                            sync_meta[key] = parsed[key]
            except (OSError, ValueError):
                pass
        return proc, sync_meta
    except BaseException:
        _stop_startup_process(proc)
        raise


_SUBDIR_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}$")
_RESERVED_SUBDIRS = frozenset({"models", "datasets", "training-runs"})


def _validate_subdir(value) -> str:
    cleaned = str(value or "native-comfy").strip() or "native-comfy"
    if not _SUBDIR_RE.fullmatch(cleaned) or ".." in cleaned or cleaned.lower() in _RESERVED_SUBDIRS:
        raise RuntimeError(f"Invalid native_drive_subdir: {value!r}")
    return cleaned


def prepare_local_workspace(comfy, root, subdir="native-comfy"):
    """Prepare a local SSD workspace without any FUSE / rclone Drive mount."""
    resolved_subdir = _validate_subdir(subdir)
    data = root / "workspace" / resolved_subdir
    for name in ("user", "input", "output", "warmup"):
        (data / name).mkdir(parents=True, exist_ok=True)
    models = comfy / "models"
    if models.is_symlink():
        raise RuntimeError("Local model directories must not be symlinks")
    for category in CATEGORIES:
        path = models / CATEGORY_DIRECTORIES.get(category, category)
        if path.resolve() != path or any(p.is_symlink() for p in path.rglob("*")):
            raise RuntimeError("Local model directories must not contain symlinks")
        path.mkdir(parents=True, exist_ok=True)
    link = comfy / "input"
    target = data / "input"
    if link.is_symlink():
        if link.resolve() != target.resolve():
            raise RuntimeError("Existing native directory points elsewhere")
    else:
        if link.exists():
            backup = comfy / "input.checkout"
            if backup.exists():
                raise RuntimeError("Existing native directory must be inspected")
            link.rename(backup)
        link.symlink_to(target, target_is_directory=True)
    nodes = comfy / "custom_nodes"
    if nodes.is_symlink():
        raise RuntimeError("Unexpected custom_nodes symlink")
    nodes.mkdir(exist_ok=True)
    return data


def prepare_paths(comfy, mount, *, local=False):
    data = mount / "native-comfy"
    for name in ("user", "input", "output", "custom_nodes"):
        (data / name).mkdir(parents=True, exist_ok=True)
    models = comfy / "models"
    if local and models.is_symlink():
        if models.resolve() != (mount / "models").resolve():
            raise RuntimeError("Unexpected native models symlink")
        models.unlink()
        backup = comfy / "models.checkout"
        if backup.is_dir() and not backup.is_symlink():
            backup.rename(models)
    model_root = models if local else mount / "models"
    for category in CATEGORIES:
        path = model_root / CATEGORY_DIRECTORIES.get(category, category)
        if local and (path.resolve() != path or any(p.is_symlink() for p in path.rglob("*"))):
            raise RuntimeError("Local model directories must not contain symlinks")
        path.mkdir(parents=True, exist_ok=True)
    links = [("input", data / "input")]
    if not local:
        links.append(("models", model_root))
    for name, target in links:
        link = comfy / name
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise RuntimeError("Existing native directory points elsewhere")
            continue
        if link.exists():
            # A fresh official checkout has examples; preserve them locally, never remove user data.
            backup = comfy / (name + ".checkout")
            if backup.exists():
                raise RuntimeError("Existing native directory must be inspected")
            link.rename(backup)
        link.symlink_to(target, target_is_directory=True)
    # Plugins execute from local SSD; Drive holds archives rather than live code.
    nodes = comfy / "custom_nodes"
    if nodes.is_symlink():
        if nodes.resolve() != (data / "custom_nodes").resolve():
            raise RuntimeError("Unexpected custom_nodes symlink")
        nodes.unlink()
    nodes.mkdir(exist_ok=True)
    # One-time import of the old Drive layout. Preserve the original as a backup.
    legacy = data / "custom_nodes"
    if (
        legacy.exists()
        and not (comfy.parent / "plugins-legacy-imported").exists()
        and not (comfy.parent / "plugins-restored.json").exists()
    ):
        shutil.copytree(legacy, nodes, dirs_exist_ok=True, symlinks=True)
        (comfy.parent / "plugins-legacy-imported").touch()
    return data


def verify_manager(worker, log_path, log_offset=0):
    """Require this process's startup log and a live Manager API, not just Comfy health."""
    try:
        with log_path.open("rb") as log:
            log.seek(log_offset)
            loaded = any(b"[START] ComfyUI-Manager" in line for line in log)
    except OSError as exc:
        raise RuntimeError("Cannot verify native Manager startup; inspect comfy.log") from exc
    if not loaded:
        raise RuntimeError("Native Manager startup marker missing; inspect comfy.log")
    for path in ("/v2/manager/queue/status", "/manager/queue/status"):
        try:
            state = worker._http_json("http://127.0.0.1:8188" + path, timeout=5)
        except worker.WorkerError:
            continue
        if isinstance(state.get("is_processing"), bool):
            print(f"[studio-native] Manager loaded: {path}; startup log: {log_path}", flush=True)
            return
    raise RuntimeError("Native Manager API unavailable; inspect comfy.log")


def wait_for_comfy(worker, process, timeout=2100):
    """Allow the 30-minute dependency restore plus imports during prestartup."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            worker._http_json("http://127.0.0.1:8188/system_stats", timeout=3)
            return
        except worker.WorkerError:
            if process.poll() is not None:
                raise RuntimeError("Native ComfyUI exited during startup; inspect comfy.log") from None
            if time.monotonic() >= deadline:
                raise RuntimeError("Native ComfyUI health check timed out; inspect comfy.log") from None
            time.sleep(0.25)


def wait_for_tunnel(tunnel, timeout=10.0):
    """Wait briefly for cloudflared's local readiness probe so the VPS sees a live edge tunnel."""
    if not _flag("NATIVE_FAST_CONTROL_PLANE", True):
        return
    if os.getenv("STUDIO_OFFLINE_TEST") == "1" or not callable(getattr(tunnel, "poll", None)):
        return
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if tunnel.poll() is not None:
            raise RuntimeError("Native cloudflared tunnel exited during startup; inspect tunnel.log")
        try:
            with urlopen(f"http://{TUNNEL_METRICS_ADDR}/ready", timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.25)


def _base_python_packages(*, local: bool) -> tuple[str, ...]:
    return ("jedi>=0.16,<0.20", "httpx>=0.27,<1") if local else ("jedi>=0.16,<0.20",)


def _install_base_python(worker, root: Path, comfy: Path, manager: Path, *, local: bool, venv_dir: Path | None = None) -> None:
    target_venv = Path(venv_dir) if venv_dir is not None else (root / "venv")
    ensure_venv_fn = getattr(worker, "ensure_domain_venv", None)
    env_fn = getattr(worker, "domain_python_env", None)
    if ensure_venv_fn is None or env_fn is None:
        try:
            import runtime_worker as _rw
        except ImportError:
            from . import runtime_worker as _rw
        ensure_venv_fn = ensure_venv_fn or _rw.ensure_domain_venv
        env_fn = env_fn or _rw.domain_python_env
    venv_python = ensure_venv_fn(target_venv)
    print(f"[studio-native] Installing Manager requirements: {manager}; Python: {venv_python}", flush=True)
    constraints = root / "gpu-constraints.txt"
    packages = _base_python_packages(local=local)
    req_args = ["-r", str(comfy / "requirements.txt"), "-r", str(manager)]
    venv_env = env_fn(
        target_venv,
        extra={"PIP_CONSTRAINT": str(constraints), "UV_CONSTRAINT": str(constraints)},
    )
    uv_bin = shutil.which("uv") if _flag("NATIVE_USE_UV", True) else None
    run_kwargs: dict[str, object] = {"timeout": 900}
    try:
        import inspect

        sig = inspect.signature(worker._run)
        if "env" in sig.parameters or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
            run_kwargs["env"] = venv_env
    except (TypeError, ValueError):
        run_kwargs["env"] = venv_env
    if uv_bin:
        cmd = [
            uv_bin, "pip", "install", "--no-system", "--python", str(venv_python),
            "--constraint", str(constraints), "-q", *packages, *req_args,
        ]
        try:
            worker._run(cmd, **run_kwargs)
            return
        except worker.WorkerError as exc:
            print(f"[studio-native] uv pip install failed ({exc}); falling back to pip", flush=True)
    worker._run(
        [str(venv_python), "-m", "pip", "install", "--disable-pip-version-check", "-q", "-c", str(constraints), *packages, *req_args],
        **run_kwargs,
    )


def _install_system_apt(worker) -> None:
    worker._run(["apt-get", "update", "-qq"], timeout=180)
    worker._run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", "mesa-vulkan-drivers"], timeout=300)


def _ensure_comfy_checkout(comfy: Path, commit: str, worker) -> None:
    if not comfy.exists():
        comfy.mkdir()
        worker._checkout_comfy(comfy, commit, 180)
    worker._verify_checkout(comfy, commit)


def _stop_startup_process(process):
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5)


def ssh_host_public_keys(directory=Path("/etc/ssh")):
    supported = {"ssh-ed25519", "ssh-rsa", "ecdsa-sha2-nistp256", "ecdsa-sha2-nistp384", "ecdsa-sha2-nistp521"}
    keys = []
    size = 0
    for path in sorted(directory.glob("ssh_host_*_key.pub")):
        try:
            with path.open("rb") as handle:
                fields = handle.read(4097).decode("ascii").split()
        except (OSError, UnicodeError):
            continue
        if len(fields) < 2 or fields[0] not in supported:
            continue
        key = " ".join(fields[:2])
        if size + len(key) <= 4096:
            keys.append(key)
            size += len(key)
            if len(keys) == 4:
                break
    return keys


def run(root, payload, stages):
    import runtime_worker as worker
    try:
        from node_persistence import (
            NATIVE_FLAG_NAMES,
            Persistence,
            compute_env_cache_key,
            inventory,
            mark_prestartup_verified,
            prepare_env_cache_plan,
            protect_environment,
            site_snapshot,
            try_restore_env_cache,
        )
    except ImportError:
        from .node_persistence import (
            NATIVE_FLAG_NAMES,
            Persistence,
            compute_env_cache_key,
            inventory,
            mark_prestartup_verified,
            prepare_env_cache_plan,
            protect_environment,
            site_snapshot,
            try_restore_env_cache,
        )

    applied_flags = {}
    for flag_name, flag_val in (payload.get("native_flags") or {}).items():
        if flag_name in NATIVE_FLAG_NAMES:
            os.environ[flag_name] = str(flag_val)
    for flag_name in NATIVE_FLAG_NAMES:
        if flag_name in os.environ:
            applied_flags[flag_name] = os.environ[flag_name]

    secret = payload["native_secrets"]
    enc_policy = payload.get("drive_encryption")
    key_holder = payload.get("_drive_encryption_keys_runtime")
    if isinstance(enc_policy, dict) and enc_policy.get("requires_key_delivery") is True and key_holder is None:
        raise RuntimeError("Drive client-side encryption requires confidential key delivery; refusing plaintext fallback")
    lease_deadline_epoch = payload.get("deadline_epoch")
    connection_mode = secret.get("connection_mode", "cloudflare_tunnel")
    use_cloudflare = connection_mode == "cloudflare_tunnel"
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    def _cleanup_runtime_keys() -> None:
        payload.pop("_drive_encryption_keys_runtime", None)
        if key_holder is not None and hasattr(key_holder, "clear"):
            key_holder.clear()

    with worker._file_lock(ROOT / ".bootstrap.lock"), ExitStack() as _key_guard:
        _key_guard.callback(_cleanup_runtime_keys)
        mode = secret.get("model_storage_mode", DEFAULT_MODEL_STORAGE_MODE)
        local = mode == "local"
        subdir = _validate_subdir(secret.get("native_drive_subdir") or "native-comfy")
        local_min_free_gb = int(secret.get("local_min_free_gb", 20))
        commit = payload["snapshot"]["manifest"]["comfy_commit"]
        marker = ROOT / "state.json"
        if marker.exists():
            state = json.loads(marker.read_text())
            if state.get("connection_mode", "cloudflare_tunnel") != connection_mode:
                raise RuntimeError("Native ComfyUI connection mode differs; stop the old service first")
            if state.get("model_storage_mode", DEFAULT_MODEL_STORAGE_MODE) != mode:
                raise RuntimeError("Native model storage differs; stop the old instance first")
            if state.get("commit") != commit:
                raise RuntimeError("Native ComfyUI version differs; stop the old session first")
            worker._http_json("http://127.0.0.1:8188/system_stats", timeout=5)
            if not state.get("comfy_log"):
                raise RuntimeError("Native Manager verification metadata missing; stop the old session first")
            verify_manager(worker, Path(state["comfy_log"]), state.get("comfy_log_offset", 0))
        else:
            if not local:
                raise RuntimeError("Native Drive API sync requires local model storage mode")
            comfy = ROOT / "ComfyUI"
            parallel_boot = _flag("NATIVE_PARALLEL_BOOTSTRAP", True)
            boot_pool = ThreadPoolExecutor(max_workers=6) if parallel_boot else None
            cloudflared_future = None
            comfy_future = None
            apt_future = None
            hydrate_future = None
            try:
                stages.start("native_system")
                if boot_pool is not None:
                    apt_future = boot_pool.submit(_install_system_apt, worker)
                    if use_cloudflare:
                        cloudflared_future = boot_pool.submit(install_cloudflared, ROOT, worker)
                    comfy_future = boot_pool.submit(_ensure_comfy_checkout, comfy, commit, worker)
                else:
                    _install_system_apt(worker)
                    if use_cloudflare:
                        install_cloudflared(ROOT, worker)

                stages.start("native_drive")
                for source in drive_module_paths(require_client=False):
                    shutil.copyfile(source, ROOT / source.name)
                auth_path = _write_drive_auth(ROOT, secret)
                _write_drive_encryption_policy(
                    ROOT,
                    enc_policy if isinstance(enc_policy, dict) else None,
                    lease_deadline_epoch=float(lease_deadline_epoch) if lease_deadline_epoch is not None else None,
                )
                ensure_sync_token(ROOT)

                stages.start("native_models")
                if comfy_future is not None:
                    comfy_future.result()
                else:
                    _ensure_comfy_checkout(comfy, commit, worker)
                manager = comfy / "manager_requirements.txt"
                if not manager.is_file():
                    raise RuntimeError("Pinned ComfyUI must support the official Manager (--enable-manager)")
                (comfy / "custom_nodes").mkdir(exist_ok=True)
                data = prepare_local_workspace(comfy, ROOT, subdir)
                if auth_path is not None:
                    hydrate_kwargs = {"local_min_free_gb": local_min_free_gb}
                    if key_holder is not None:
                        hydrate_kwargs["key_holder"] = key_holder
                    if boot_pool is not None:
                        hydrate_future = boot_pool.submit(
                            hydrate_workspace, ROOT, worker, **hydrate_kwargs
                        )
                    else:
                        hydrate_workspace(ROOT, worker, **hydrate_kwargs)
                extra = ROOT / "extra_model_paths.yaml"
                local_config = ROOT / "local-model-config.json"
                extra.unlink(missing_ok=True)
                # Comfy auto-loads the checkout-local file independently of CLI flags.
                if (comfy / "extra_model_paths.yaml").exists() or (comfy / "extra_model_paths.yaml").is_symlink():
                    raise RuntimeError("Remove the ComfyUI checkout extra_model_paths.yaml before starting local mode")
                for module in LOCAL_MODEL_MODULES:
                    shutil.copyfile(Path(__file__).with_name(module), ROOT / module)
                shutil.copyfile(Path(__file__).with_name("runtime_worker.py"), ROOT / "runtime_worker.py")
                _write_secret(local_config, json.dumps({"catalog": secret["catalog"], "channel": secret["model_channel"],
                                                        "drive_auth": secret["drive_auth"], "tokens": secret.get("source_tokens", {}),
                                                        "drive_account": secret["drive_account"],
                                                        "models_folder": secret["models_folder_id"],
                                                        "native_drive_subdir": subdir,
                                                        "download_priority": secret.get("download_priority", "drive_first"),
                                                        "local_auto_cleanup": bool(secret.get("local_auto_cleanup", True)),
                                                        "local_min_free_gb": local_min_free_gb,
                                                        "download_mode": str(secret.get("download_mode", "range6")),
                                                        "download_concurrency": int(secret.get("download_concurrency", 6)),
                                                        "download_segment_mb": int(secret.get("download_segment_mb", 32)),
                                                        "download_min_parallel_mb": int(secret.get("download_min_parallel_mb", 32)),
                                                        "directories": secret["directories"], "rules": secret["rules"]}))

                venv_dir = ROOT / "venv"
                venv_python = worker.ensure_domain_venv(venv_dir)
                venv_env = worker.domain_python_env(venv_dir)
                vm_baseline = worker.ensure_vm_baseline(studio_root=ROOT.parent)
                persistence = Persistence(
                    ROOT,
                    comfy,
                    data / "user",
                    venv_dir=venv_dir,
                )
                baseline_protected = protect_environment(ROOT)
                site = worker.venv_site_dir(venv_dir)
                use_env_cache = _flag("NATIVE_ENV_CACHE", True) and site.is_dir() and persistence.remote.available()

                stages.start("native_plugins_restore")
                base_python_future = None
                if boot_pool is not None:
                    def _run_base_python() -> float:
                        t_py = time.monotonic()
                        _install_base_python(worker, ROOT, comfy, manager, local=True, venv_dir=venv_dir)
                        return time.monotonic() - t_py
                    base_python_future = boot_pool.submit(_run_base_python)
                restored_plugins = persistence.restore(payload.get("native_plugin_generation"))
                if base_python_future is not None:
                    if not base_python_future.done():
                        stages.start("native_python")
                    base_py_s = base_python_future.result()
                    print(
                        f"[studio-native] Base Python dependencies ready in {base_py_s:.1f}s (parallel with plugin restore)",
                        flush=True,
                    )
                else:
                    stages.start("native_python")
                    _install_base_python(worker, ROOT, comfy, manager, local=True, venv_dir=venv_dir)
                importlib.invalidate_caches()
                after_base = protect_environment(ROOT)
                if after_base != baseline_protected:
                    raise RuntimeError("Base dependency install changed protected PyTorch/CUDA packages; recreate runtime")

                key_info = None
                before_site = {}
                env_cache_hit = False
                env_cache_plan = None
                current_plugins = restored_plugins if restored_plugins is not None else inventory(comfy / "custom_nodes")

                if use_env_cache and current_plugins:
                    key_info = compute_env_cache_key(
                        comfy, commit, worker._gpu_cache_tag(), comfy / "custom_nodes", current_plugins,
                        base_packages=_base_python_packages(local=True),
                        base_pkg_sha=vm_baseline.get("digest"),
                    )
                    stages.start("native_env_cache")
                    env_cache_hit = try_restore_env_cache(
                        ROOT, site, key_info, baseline_protected, persistence.remote, venv_dir=venv_dir,
                    )
                    if env_cache_hit:
                        dep_key = persistence.stamp_cached_dependencies(current_plugins)
                        if dep_key:
                            mark_prestartup_verified(ROOT, comfy / "custom_nodes", dep_key)

                # Ensure apt-get and boot hydration completed before dependencies or ComfyUI startup.
                if apt_future is not None:
                    apt_future.result()
                if hydrate_future is not None:
                    hydrate_future.result()

                if not env_cache_hit:
                    if use_env_cache and key_info is not None:
                        before_site = site_snapshot(site)
                    stages.start("native_plugins_deps")
                    dep_key = persistence.dependencies(plugins=restored_plugins)
                    if dep_key:
                        mark_prestartup_verified(ROOT, comfy / "custom_nodes", dep_key)
                    if use_env_cache and key_info is not None:
                        env_cache_plan = prepare_env_cache_plan(ROOT, site, before_site, key_info)

                _write_secret(ROOT / "restart-lease", secret.get("lease_id") or "")
                (comfy / "custom_nodes" / "studio_native_state.py").write_text(EXTENSION)
                guard = comfy / "custom_nodes" / "studio_native_guard"
                guard.mkdir(exist_ok=True)
                (guard / "__init__.py").write_text("NODE_CLASS_MAPPINGS = {}\n")
                (guard / "prestartup_script.py").write_text(
                    "import sys\nfrom pathlib import Path\n"
                    "sys.path.insert(0, '/content/ai-studio/native')\n"
                    "from node_persistence import prestartup\n"
                    "prestartup(Path('/content/ai-studio/native'))\n")
                probe = EXTENSION[
                    EXTENSION.index("def open_writes():") : EXTENSION.index('@PromptServer.instance.routes.get("/studio_native/state")')
                ]
                (ROOT / "probe.py").write_text("import os, json\nfrom pathlib import Path\nfrom urllib.request import Request, urlopen\n" + probe)
                stages.start("comfy_start")
                args = [str(venv_python), "main.py", "--listen", "127.0.0.1", "--port", "8188", "--enable-manager",
                        "--user-directory", str(data / "user"), "--input-directory", str(data / "input"),
                        "--output-directory", str(data / "output"), "--temp-directory", str(ROOT / "temp"),
                        "--max-upload-size", str(secret["max_upload_mb"]),
                        "--preview-method", "auto", "--disable-auto-launch"]
                comfy_log = root / "comfy.log"
                uploader_pid = None
                sync_meta: dict = {}
                with ExitStack() as startup:
                    startup.callback(lambda: shutil.rmtree(ROOT / "enc-staging", ignore_errors=True))
                    sync_kwargs = {"local_min_free_gb": local_min_free_gb}
                    if key_holder is not None:
                        sync_kwargs["key_holder"] = key_holder
                    sync_proc, sync_meta = start_drive_sync(
                        ROOT, worker, secret, **sync_kwargs
                    )
                    if sync_proc is not None:
                        startup.callback(_stop_startup_process, sync_proc)
                    with comfy_log.open("ab") as log:
                        log_offset = log.tell()
                        worker._atomic_json(ROOT / "plugins-config.json", {"comfy": str(comfy), "user": str(data / "user"),
                                                                          "log": str(comfy_log), "log_offset": log_offset,
                                                                          "venv_dir": str(venv_dir),
                                                                          "flags": applied_flags})
                        process = subprocess.Popen(
                            args, cwd=comfy, env=venv_env, stdout=log, stderr=subprocess.STDOUT,
                            close_fds=True, start_new_session=True,
                        )
                        startup.callback(_stop_startup_process, process)
                    wait_for_comfy(worker, process)
                    verify_manager(worker, comfy_log, log_offset)
                    with comfy_log.open("rb") as source:
                        source.seek(log_offset)
                        failed = [line.decode(errors="replace").strip() for line in source
                                  if b"(IMPORT FAILED)" in line or b"Cannot import " in line]
                    if failed:
                        raise RuntimeError("Custom node load failed: " + "; ".join(failed)[-2000:])
                    stages.start("native_tunnel")
                    tunnel = binary = None
                    if use_cloudflare:
                        if cloudflared_future is not None:
                            binary = cloudflared_future.result()
                        else:
                            binary = shutil.which("cloudflared") or str(ROOT / "cloudflared")
                        tunnel_file = ROOT / "tunnel.token"
                        _write_secret(tunnel_file, secret["tunnel_token"])
                        with (ROOT / "tunnel.log").open("ab") as log:
                            tunnel = subprocess.Popen(
                                [binary, "tunnel", "--no-autoupdate", "--protocol", "http2", "--metrics", TUNNEL_METRICS_ADDR, "run", "--token-file", str(tunnel_file)],
                                stdout=log, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True,
                            )
                            startup.callback(_stop_startup_process, tunnel)
                        wait_for_tunnel(tunnel)
                    (ROOT / "heartbeat").write_text(str(time.time()))
                    (ROOT / "watchdog.py").write_text(WATCHDOG)
                    watchdog_base_args = [sys.executable, str(ROOT / "watchdog.py")]
                    if secret.get("lease_id"):
                        watchdog_base_args.extend(["--lease-id", str(secret["lease_id"])])
                    if lease_deadline_epoch is not None:
                        watchdog_base_args.extend(["--lease-deadline", str(float(lease_deadline_epoch))])
                    with (ROOT / "watchdog.log").open("ab") as log:
                        if key_holder is not None:
                            watchdog = key_holder.spawn_with_keys_pipe(
                                lambda kr: [*watchdog_base_args, "--drive-keys-fd", str(kr)],
                                popen_kwargs={"stdout": log, "stderr": subprocess.STDOUT, "start_new_session": True},
                            )
                        else:
                            watchdog = subprocess.Popen(
                                watchdog_base_args, stdout=log, stderr=subprocess.STDOUT,
                                close_fds=True, start_new_session=True,
                            )
                        startup.callback(_stop_startup_process, watchdog)
                    if env_cache_plan is not None and persistence.remote.available():
                        with (ROOT / "env-cache.log").open("ab") as log:
                            uploader = subprocess.Popen(
                                [str(venv_python), str(ROOT / "node_persistence.py"), "upload-env-cache", str(env_cache_plan)],
                                env=venv_env, stdout=log, stderr=subprocess.STDOUT, close_fds=True, start_new_session=True,
                            )
                            uploader_pid = uploader.pid
                            startup.callback(_stop_startup_process, uploader)
                    tunnel_start_id = worker._process_metadata(tunnel.pid)["start_id"] if tunnel else None
                    comfy_start_id = worker._process_metadata(process.pid)["start_id"]
                    try:
                        watchdog_start_id = worker._process_metadata(watchdog.pid)["start_id"]
                    except Exception:
                        watchdog_start_id = None
                    worker._atomic_json(marker, {
                        "commit": commit,
                        "pid": process.pid,
                        "comfy_start_id": comfy_start_id,
                        "comfy_args": args,
                        "comfy_cwd": str(comfy),
                        "venv_dir": str(venv_dir),
                        "venv_isolated": True,
                        "tunnel_pid": tunnel.pid if tunnel else None,
                        "tunnel_start_id": tunnel_start_id,
                        "tunnel_binary": binary,
                        "connection_mode": connection_mode,
                        "watchdog_pid": watchdog.pid,
                        "watchdog_start_id": watchdog_start_id,
                        "env_cache_uploader_pid": uploader_pid,
                        "comfy": str(comfy),
                        "comfy_log": str(comfy_log),
                        "model_storage_mode": mode,
                        "drive_sync_mode": "drive_api_v3",
                        "native_drive_subdir": subdir,
                        "workspace_dir": str(data),
                        "comfy_log_offset": log_offset,
                        "self_heal_enabled": _flag("GPU_IN_VM_SELF_HEAL", True),
                        **sync_meta,
                        "started": time.time(),
                    })
                    startup.pop_all()
            finally:
                if boot_pool is not None:
                    boot_pool.shutdown(wait=True, cancel_futures=True)
        stages.end()
        report = root / "outputs" / "native-ready.json"
        report.parent.mkdir(exist_ok=True)
        evidence = {"native_comfy": True, "commit": commit, "stage_seconds": stages.timings,
                    "connection_mode": connection_mode, "drive_sync_mode": "drive_api_v3",
                    "native_drive_subdir": subdir}
        if not use_cloudflare:
            evidence["ssh_host_pubkeys"] = ssh_host_public_keys()
        report.write_text(json.dumps(evidence))
        return [{"filename": report.name, "path": str(report.relative_to(root)), "mime": "application/json", "size": report.stat().st_size}]
