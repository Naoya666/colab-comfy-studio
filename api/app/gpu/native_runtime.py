"""Colab native service bootstrap. Shipped beside the existing trusted worker.

Uses native ComfyUI directories and rclone's bounded on-demand VFS cache; it
never copies the whole Drive or preloads VRAM.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

ROOT = Path("/content/ai-studio/native")
RCLONE_VERSION = "v1.70.3"
RCLONE_SHA256 = "7d69057e69385f6514a9684c7eaa424d972096b130284bb34dd967c4ed4f9dad"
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
    mountless = (root / "mountless-mode.json").is_file()
    prefix = str(root / "workspace") + "/" if mountless else "/content/ai-studio/native/drive/"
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
                    if mountless and target.endswith(("-wal", "-shm", "-journal")):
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
        if (root / "mountless-mode.json").is_file():
            busy = bool(open_writes())
            return {**metrics, "mountless_mode": True, "busy": busy, "busy_reason": "drive" if busy else None}
        def rpc(path):
            with urlopen(Request("http://127.0.0.1:5572/" + path, data=b"{}", headers={"Content-Type":"application/json"}), timeout=5) as r:
                return json.load(r)
        v = rpc("vfs/stats")
        d = v.get("diskCache", {})
        io = rpc("core/stats")
        # core/stats.errors is cumulative, including recovered reads and renamed
        # temporary files. Current VFS errors and pending writes still fence shutdown.
        busy = bool(open_writes() or d.get("uploadsQueued", 0) or d.get("uploadsInProgress", 0)
                    or d.get("erroredFiles", 0) or d.get("outOfSpace", False) or io.get("transferring"))
        return {**metrics, "vfs_cache_bytes": d.get("bytesUsed"), "busy": busy, "busy_reason": "drive" if busy else None}
    except Exception:
        return {"busy": True, "busy_reason": "unknown"}


def index_status(models, refresh):
    from folder_paths import get_filename_list

    if refresh:
        for path, recursive in (("models", "false"), ("models/native-index", "true")):
            with urlopen(Request("http://127.0.0.1:5572/vfs/refresh",
                                 data=json.dumps({"dir": path, "recursive": recursive}).encode(),
                                 headers={"Content-Type": "application/json"}), timeout=20) as response:
                if json.load(response).get("result", {}).get(path) != "OK":
                    raise RuntimeError("无法刷新 Drive 挂载的模型目录")
    available = {}
    missing = []
    for model in models:
        category, alias = model["category"], model["alias"]
        rel_dir = CATEGORY_DIRECTORIES.get(category, category)
        if refresh:
            if not (ROOT / "drive" / "models" / "native-index" / rel_dir / alias).is_file():
                missing.append(alias)
            continue
        loader = {"unet": "diffusion_models", "clip": "text_encoders"}.get(category, category)
        if loader not in available:
            names = set()
            for candidate_loader in ((loader, "seedvr2") if loader == "SEEDVR2" else (loader,)):
                try:
                    names.update(get_filename_list(candidate_loader))
                except KeyError:
                    pass
            if not names and (loader == "SEEDVR2" or category in CATEGORY_DIRECTORIES):
                idx_dir = ROOT / "drive" / "models" / "native-index" / rel_dir
                if idx_dir.is_dir():
                    names.update(p.name for p in idx_dir.iterdir() if p.is_file())
            available[loader] = names
        if alias not in available[loader]:
            missing.append(alias)
    return missing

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
                    "rclone_restarts": int(heal_data.get("rclone_restarts") or 0),
                    "tunnel_restarts": int(heal_data.get("tunnel_restarts") or 0),
                    "last_event_at": heal_data.get("last_event_at"),
                    "last_component": heal_data.get("last_component"),
                    "in_progress": bool(heal_data.get("in_progress")),
                    "unrecoverable": bool(heal_data.get("unrecoverable")),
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


@PromptServer.instance.routes.post("/studio_native/index")
async def index(request):
    body = await request.json()
    if not LEASE_ID or body.get("lease_id") != LEASE_ID or body.get("boot_id") != BOOT_ID:
        return web.json_response({"error": "会话或进程已切换"}, status=409)
    models = body.get("models", [])
    for model in models:
        if any(not value or Path(value).name != value or value in {".", ".."}
               for value in (model["category"], model["alias"])):
            return web.json_response({"error": "模型索引路径无效"}, status=422)
    try:
        missing = await asyncio.to_thread(index_status, models, body.get("refresh") is True)
    except Exception:
        return web.json_response({"error": "无法读取 Drive 挂载或刷新模型目录"}, status=503)
    return web.json_response({"missing": missing})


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


WATCHDOG = r"""import json
import os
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
RCLONE_MAX_RESTARTS = 3
COMFY_MAX_RESTARTS = 3
BACKOFF_STEPS = (5.0, 15.0, 30.0)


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


def _http_ok(url: str, *, data: bytes | None = None, timeout: float = 3.0) -> bool:
    try:
        req = Request(url, data=data, headers={"Content-Type": "application/json"}) if data is not None else url
        with urlopen(req, timeout=timeout) as resp:
            return 200 <= getattr(resp, "status", 200) < 300
    except Exception:
        return False


def _load_status(root: Path) -> dict:
    base = {
        "comfy_restarts": 0,
        "rclone_restarts": 0,
        "tunnel_restarts": 0,
        "last_event_at": None,
        "last_component": None,
        "in_progress": False,
        "unrecoverable": False,
        "slow_warnings": {},
        "history": {"comfy": [], "rclone": [], "tunnel": []},
    }
    saved = _read_json(root / "self-heal-status.json")
    base.update(saved)
    history = base.get("history")
    if not isinstance(history, dict):
        history = {}
    base["history"] = {
        "comfy": list(history.get("comfy") or []),
        "rclone": list(history.get("rclone") or []),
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
    ismount_fn=os.path.ismount,
    http_ok_fn=_http_ok,
) -> dict:
    now = float(clock())
    state_path = root / "state.json"
    state = _read_json(state_path)
    status = _load_status(root)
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
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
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

    # 2. rclone mount supervision (L1, anti-false-kill: only when PID dead or Z)
    rclone_pid = state.get("rclone_pid")
    rclone_start_id = state.get("rclone_start_id")
    rclone_args = state.get("rclone_args")
    mount_path = state.get("mount_path") or str(root / "drive")
    if self_heal_enabled and rclone_pid and rclone_start_id and isinstance(rclone_args, list) and rclone_args:
        if proc_alive(rclone_pid, rclone_start_id, proc_root=proc_root):
            # Process is alive: NEVER kill or unmount; only record slow RC warning.
            if not http_ok_fn("http://127.0.0.1:5572/vfs/stats", data=b"{}", timeout=3.0):
                status["slow_warnings"]["rclone"] = {"at": now, "reason": "rc_timeout"}
                status_dirty = True
            elif "rclone" in status["slow_warnings"]:
                status["slow_warnings"].pop("rclone", None)
                status_dirty = True
        else:
            recent = _prune(status["history"]["rclone"], now)
            status["history"]["rclone"] = recent
            if len(recent) >= RCLONE_MAX_RESTARTS:
                if not status.get("unrecoverable"):
                    status["unrecoverable"] = True
                    status["last_event_at"] = now
                    status["last_component"] = "rclone"
                    status_dirty = True
            else:
                delay = BACKOFF_STEPS[min(len(recent), len(BACKOFF_STEPS) - 1)]
                status["in_progress"] = True
                _save_status(root, status)
                try:
                    sleep_fn(delay)
                    unmounter = shutil.which("fusermount3") or shutil.which("fusermount") or "fusermount3"
                    try:
                        run_fn([unmounter, "-uz", mount_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=15)
                    except Exception:
                        pass
                    with (root / "rclone.log").open("ab") as output:
                        proc = popen_fn(
                            rclone_args, stdin=subprocess.DEVNULL, stdout=output,
                            stderr=subprocess.STDOUT, start_new_session=True,
                        )
                    deadline = time.monotonic() + 60.0
                    mounted = False
                    while time.monotonic() < deadline:
                        if callable(getattr(proc, "poll", None)) and proc.poll() is not None:
                            break
                        if ismount_fn(mount_path):
                            mounted = True
                            break
                        sleep_fn(0.2)
                    recent.append(float(clock()))
                    status["last_event_at"] = float(clock())
                    status["last_component"] = "rclone"
                    if mounted:
                        state["rclone_pid"] = proc.pid
                        new_sid = proc_start_id(proc.pid, proc_root=proc_root)
                        if new_sid is not None:
                            state["rclone_start_id"] = new_sid
                        status["rclone_restarts"] = int(status.get("rclone_restarts") or 0) + 1
                        status["slow_warnings"].pop("rclone", None)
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
                                stderr=subprocess.STDOUT, start_new_session=True,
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
    if status.get("in_progress") or is_reboot_active(root, float(clock())):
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


def main_loop():
    root = ROOT
    source = (root / "probe.py").read_text()
    namespace = {}
    exec(compile(source, "native_probe", "exec"), namespace)
    while True:
        time.sleep(15)
        try:
            heal_cycle(root)
        except Exception:
            pass
        try:
            if check_idle_unassign(root, namespace):
                break
        except Exception:
            # Unknown state must not interrupt generation or lose pending Drive writes.
            continue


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


def install_rclone(root, worker):
    # Ubuntu's apt package can predate --vfs-cache-min-free-space. Pin a release
    # with that feature, verified against the upstream release SHA256SUMS.
    binary = root / "rclone"
    if binary.is_file():
        return binary
    archive = root / "rclone.zip"
    release = f"rclone-{RCLONE_VERSION}-linux-amd64"
    url = f"https://github.com/rclone/rclone/releases/download/{RCLONE_VERSION}/{release}.zip"
    try:
        with urlopen(url, timeout=60) as response:
            worker._stream_output(response, archive, 128 * 1024**2)
        with archive.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        if actual != RCLONE_SHA256:
            raise RuntimeError("rclone release checksum mismatch")
        with zipfile.ZipFile(archive) as source, (root / "rclone.partial").open("wb") as output:
            with source.open(release + "/rclone") as executable:
                shutil.copyfileobj(executable, output)
        (root / "rclone.partial").chmod(0o700)
        (root / "rclone.partial").replace(binary)
        return binary
    finally:
        archive.unlink(missing_ok=True)
        (root / "rclone.partial").unlink(missing_ok=True)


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


def _mount_error(log, secret):
    text = log.read_text(errors="replace")[-8000:]
    for value in secret.values():
        if isinstance(value, str) and value:
            text = text.replace(value, "[redacted]")
    text = re.sub(r'(?i)(authorization|(?:access|refresh)[_-]?token|client[_-]?secret|password|api[_-]?key)["\s]*[:=]["\s]*[^\s,}"]+', r'\1=[redacted]', text)
    return text.strip()[-1200:] or "rclone 未提供错误详情"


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


def _write_rclone_config(root, secret) -> Path | None:
    required = ("access_token", "refresh_token", "client_id", "client_secret", "owner_folder_id")
    if not all(secret.get(k) for k in required):
        return None
    config = root / "rclone.conf"
    token = json.dumps({"access_token": secret["access_token"], "refresh_token": secret["refresh_token"],
                        "token_type": "Bearer", "expiry": "2000-01-01T00:00:00Z"})
    # The root is the existing AI-Studio/<owner> folder, including models and its existing cache layout.
    _write_secret(config, "[studio]\ntype = drive\nscope = drive.file\n" +
                  f"client_id = {secret['client_id']}\nclient_secret = {secret['client_secret']}\n" +
                  f"root_folder_id = {secret['owner_folder_id']}\ntoken = {token}\n")
    return config


def mount_drive(root, secret):
    mount = root / "drive"
    mount.mkdir(exist_ok=True)
    cache = [int(secret.get("cache_gb", 20)), int(secret.get("cache_max_age_minutes", 60))]
    applied = root / "mount-cache.json"
    if os.path.ismount(mount):
        if applied.is_file() and json.loads(applied.read_text()) != cache:
            raise RuntimeError("已挂载的 Drive 使用其他 VFS 配置，请停止并重新分配实例")
        return mount
    config = _write_rclone_config(root, secret) or (root / "rclone.conf")
    args = [str(root / "rclone"), "mount", "studio:", str(mount), "--config", str(config),
         "--vfs-cache-mode", "full", "--vfs-write-back", "5s",
         "--vfs-cache-max-size", f"{cache[0]}G", "--vfs-cache-min-free-space", "5G",
         "--vfs-cache-max-age", f"{cache[1]}m",
         "--cache-dir", str(root / "vfs-cache"), "--dir-cache-time", "30s", "--poll-interval", "15s",
         "--rc", "--rc-addr", "127.0.0.1:5572", "--rc-no-auth", "--log-level", "ERROR"]
    # rclone 1.70.3 starts RC in both the --daemon parent and child. The parent
    # holds 5572 while waiting, so the child cannot bind and the mount fails.
    # Launch one foreground rclone in its own session and supervise readiness.
    log = root / "rclone.log"
    _write_secret(log, "")
    with log.open("ab") as output:
        process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    try:
        deadline = time.monotonic() + 60
        while True:
            if process.poll() is not None:
                raise RuntimeError("Google Drive 挂载进程退出：" + _mount_error(log, secret))
            if os.path.ismount(mount):
                applied.write_text(json.dumps(cache))
                rclone_pid = getattr(process, "pid", None)
                rclone_start_id = None
                if isinstance(rclone_pid, int):
                    try:
                        stat_raw = (Path("/proc") / str(rclone_pid) / "stat").read_text()
                        rclone_start_id = stat_raw.rsplit(")", 1)[1].split()[19]
                    except (OSError, IndexError, ValueError):
                        rclone_start_id = None
                try:
                    tmp = root / "rclone-state.json.tmp"
                    tmp.write_text(json.dumps({
                        "rclone_pid": rclone_pid,
                        "rclone_start_id": rclone_start_id,
                        "rclone_args": args,
                        "mount_path": str(mount),
                    }))
                    tmp.replace(root / "rclone-state.json")
                except OSError:
                    pass
                return mount
            if time.monotonic() >= deadline:
                raise RuntimeError("Google Drive 挂载就绪超时：" + _mount_error(log, secret))
            time.sleep(0.2)
    except BaseException:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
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


def _index_models(secret, worker):
    cache = worker.DriveCache(secret["access_token"], secret["models_folder_id"])
    if not secret.get("models"):
        return []
    index = cache._folder("native-index", cache.folder_id, True)
    aliases = []
    shortcut_mime = "application/vnd.google-apps.shortcut"
    # Group models by category so we list each category folder once instead of 1 API call per model.
    by_category: dict[str, list[dict]] = {}
    for model in secret.get("models", []):
        category, name = model.get("category"), model.get("filename")
        if category not in CATEGORIES or not name or Path(name).name != name:
            continue
        by_category.setdefault(category, []).append(model)
    for category, cat_models in by_category.items():
        parent = index
        for segment in CATEGORY_DIRECTORIES.get(category, category).split("/"):
            parent = cache._folder(segment, parent, True)
        existing_by_name: dict[str, list[dict]] = {}
        query = f"'{cache._q(parent)}' in parents and trashed = false"
        params = {"q": query, "pageSize": "1000", "fields": "nextPageToken,files(name,mimeType,shortcutDetails(targetId))"}
        while True:
            page = cache._json("GET", worker.DRIVE_API + "/files?" + urlencode(params))
            for item in page.get("files") or []:
                if isinstance(item, dict) and item.get("name"):
                    existing_by_name.setdefault(item["name"], []).append(item)
            if not page.get("nextPageToken"):
                break
            params["pageToken"] = page["nextPageToken"]
        for model in cat_models:
            alias = model["file_id"] + "-" + model["filename"]
            matches = existing_by_name.get(alias, [])
            if any(
                item.get("mimeType") != shortcut_mime
                or (item.get("shortcutDetails") or {}).get("targetId") != model["file_id"]
                for item in matches
            ):
                raise ValueError(f"Drive 模型快捷方式目标冲突：{alias}")
            if not matches:
                cache._json("POST", worker.DRIVE_API + "/files", {
                    "name": alias, "mimeType": shortcut_mime, "parents": [parent],
                    "shortcutDetails": {"targetId": model["file_id"]}})
                existing_by_name.setdefault(alias, []).append(
                    {"name": alias, "mimeType": shortcut_mime, "shortcutDetails": {"targetId": model["file_id"]}}
                )
            item = {"category": category, "alias": alias}
            if item not in aliases:
                aliases.append(item)
    return aliases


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


def _install_system_apt(worker, *, include_fuse: bool = True) -> None:
    worker._run(["apt-get", "update", "-qq"], timeout=180)
    packages = ["fuse3", "mesa-vulkan-drivers"] if include_fuse else ["mesa-vulkan-drivers"]
    worker._run(["apt-get", "install", "-y", "-qq", "--no-install-recommends", *packages], timeout=300)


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
    connection_mode = secret.get("connection_mode", "cloudflare_tunnel")
    use_cloudflare = connection_mode == "cloudflare_tunnel"
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with worker._file_lock(ROOT / ".bootstrap.lock"):
        mode = secret.get("model_storage_mode", "drive_mount")
        local = mode == "local"
        mountless = _flag("NATIVE_DISABLE_RCLONE_MOUNT", False)
        subdir = _validate_subdir(secret.get("native_drive_subdir") or "native-comfy")
        commit = payload["snapshot"]["manifest"]["comfy_commit"]
        marker = ROOT / "state.json"
        if marker.exists():
            state = json.loads(marker.read_text())
            if state.get("connection_mode", "cloudflare_tunnel") != connection_mode:
                raise RuntimeError("Native ComfyUI connection mode differs; stop the old service first")
            if state.get("model_storage_mode", "drive_mount") != mode:
                raise RuntimeError("Native model storage differs; stop the old instance first")
            if bool(state.get("mountless_mode", False)) != mountless:
                raise RuntimeError("Native Drive mount mode differs; stop the old instance first")
            if state.get("commit") != commit:
                raise RuntimeError("Native ComfyUI version differs; stop the old session first")
            worker._http_json("http://127.0.0.1:8188/system_stats", timeout=5)
            if not state.get("comfy_log"):
                raise RuntimeError("Native Manager verification metadata missing; stop the old session first")
            verify_manager(worker, Path(state["comfy_log"]), state.get("comfy_log_offset", 0))
        else:
            if mountless and not local:
                raise RuntimeError("NATIVE_DISABLE_RCLONE_MOUNT requires local model storage mode")
            comfy = ROOT / "ComfyUI"
            parallel_boot = _flag("NATIVE_PARALLEL_BOOTSTRAP", True)
            boot_pool = ThreadPoolExecutor(max_workers=6) if parallel_boot else None
            cloudflared_future = None
            comfy_future = None
            mount_future = None
            apt_future = None
            mount = None
            try:
                stages.start("native_system")
                if mountless:
                    worker._atomic_json(ROOT / "mountless-mode.json", {
                        "enabled": True,
                        "native_drive_subdir": subdir,
                    })
                    if boot_pool is not None:
                        apt_future = boot_pool.submit(_install_system_apt, worker, include_fuse=False)
                        if use_cloudflare:
                            cloudflared_future = boot_pool.submit(install_cloudflared, ROOT, worker)
                        comfy_future = boot_pool.submit(_ensure_comfy_checkout, comfy, commit, worker)
                    else:
                        _install_system_apt(worker, include_fuse=False)
                        if use_cloudflare:
                            install_cloudflared(ROOT, worker)
                    stages.start("native_drive")
                    _write_drive_auth(ROOT, secret)
                else:
                    (ROOT / "mountless-mode.json").unlink(missing_ok=True)
                    if boot_pool is not None:
                        apt_future = boot_pool.submit(_install_system_apt, worker)
                        rclone_future = boot_pool.submit(install_rclone, ROOT, worker)
                        if use_cloudflare:
                            cloudflared_future = boot_pool.submit(install_cloudflared, ROOT, worker)
                        comfy_future = boot_pool.submit(_ensure_comfy_checkout, comfy, commit, worker)
                        index_future = boot_pool.submit(_index_models, secret, worker) if not local else None
                        # rclone + rclone.conf are enough for plugins_restore and env-cache; hide apt-get + FUSE mount
                        # behind plugins_restore, base Python install, and env-cache restore.
                        rclone_future.result()
                        if index_future is not None:
                            index_future.result()
                        stages.start("native_drive")
                        _write_drive_auth(ROOT, secret)
                        _write_rclone_config(ROOT, secret)

                        def _finish_apt_and_mount():
                            apt_future.result()
                            return mount_drive(ROOT, secret)

                        mount_future = boot_pool.submit(_finish_apt_and_mount)
                        mount = None
                    else:
                        _install_system_apt(worker)
                        install_rclone(ROOT, worker)
                        if use_cloudflare:
                            install_cloudflared(ROOT, worker)
                        stages.start("native_drive")
                        _write_drive_auth(ROOT, secret)
                        if not local:
                            _index_models(secret, worker)
                        mount = mount_drive(ROOT, secret)

                stages.start("native_models")
                if comfy_future is not None:
                    comfy_future.result()
                else:
                    _ensure_comfy_checkout(comfy, commit, worker)
                manager = comfy / "manager_requirements.txt"
                if not manager.is_file():
                    raise RuntimeError("Pinned ComfyUI must support the official Manager (--enable-manager)")
                (comfy / "custom_nodes").mkdir(exist_ok=True)
                data = None
                if mountless:
                    data = prepare_local_workspace(comfy, ROOT, subdir)
                elif mount is not None:
                    data = prepare_paths(comfy, mount, local=True) if local else prepare_paths(comfy, mount)
                extra = ROOT / "extra_model_paths.yaml"
                local_config = ROOT / "local-model-config.json"
                if local:
                    extra.unlink(missing_ok=True)
                    # Comfy auto-loads the checkout-local file independently of CLI flags.
                    if (comfy / "extra_model_paths.yaml").exists() or (comfy / "extra_model_paths.yaml").is_symlink():
                        raise RuntimeError("Remove the ComfyUI checkout extra_model_paths.yaml before starting local mode")
                    for module in ("native_models.py", "model_dependencies.py", "model_sources.py"):
                        shutil.copyfile(Path(__file__).with_name(module), ROOT / module)
                    shutil.copyfile(Path(__file__).with_name("runtime_worker.py"), ROOT / "runtime_worker.py")
                    _write_secret(local_config, json.dumps({"catalog": secret["catalog"], "channel": secret["model_channel"],
                                                            "drive_auth": secret["drive_auth"], "tokens": secret.get("source_tokens", {}),
                                                            "drive_account": secret["drive_account"],
                                                            "models_folder": secret["models_folder_id"],
                                                            "native_drive_subdir": subdir,
                                                            "download_priority": secret.get("download_priority", "drive_first"),
                                                            "local_auto_cleanup": bool(secret.get("local_auto_cleanup", True)),
                                                            "local_min_free_gb": int(secret.get("local_min_free_gb", 20)),
                                                            "download_mode": str(secret.get("download_mode", "range6")),
                                                            "download_concurrency": int(secret.get("download_concurrency", 6)),
                                                            "download_segment_mb": int(secret.get("download_segment_mb", 32)),
                                                            "download_min_parallel_mb": int(secret.get("download_min_parallel_mb", 32)),
                                                            "directories": secret["directories"], "rules": secret["rules"]}))
                else:
                    local_config.unlink(missing_ok=True)
                    if mount is not None:
                        extra.write_text(json.dumps(model_paths(mount)))

                shutil.copyfile(Path(__file__).with_name("node_persistence.py"), ROOT / "node_persistence.py")
                drive_client_src = Path(__file__).with_name("native_drive_client.py")
                if drive_client_src.is_file():
                    shutil.copyfile(drive_client_src, ROOT / "native_drive_client.py")
                drive_sync_src = Path(__file__).with_name("native_drive_sync.py")
                if drive_sync_src.is_file():
                    shutil.copyfile(drive_sync_src, ROOT / "native_drive_sync.py")
                venv_dir = ROOT / "venv"
                venv_python = worker.ensure_domain_venv(venv_dir)
                venv_env = worker.domain_python_env(venv_dir)
                vm_baseline = worker.ensure_vm_baseline(studio_root=ROOT.parent)
                persistence = Persistence(
                    ROOT,
                    comfy,
                    (data / "user") if data is not None else (ROOT / "drive" / "native-comfy" / "user"),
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
                        _install_base_python(worker, ROOT, comfy, manager, local=local, venv_dir=venv_dir)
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
                    _install_base_python(worker, ROOT, comfy, manager, local=local, venv_dir=venv_dir)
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
                        base_packages=_base_python_packages(local=local),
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

                # Ensure apt-get (+ FUSE Drive mount when enabled) completed before Manager/dependencies or ComfyUI startup.
                if mount_future is not None:
                    mount = mount_future.result()
                    data = prepare_paths(comfy, mount, local=True) if local else prepare_paths(comfy, mount)
                    persistence.user = data / "user"
                    if not local:
                        extra.write_text(json.dumps(model_paths(mount)))
                elif mountless and apt_future is not None:
                    apt_future.result()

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
                probe = EXTENSION[EXTENSION.index("def open_writes():"):EXTENSION.index("def index_status(")]
                (ROOT / "probe.py").write_text("import os, json\nfrom pathlib import Path\nfrom urllib.request import Request, urlopen\n" + probe)
                stages.start("comfy_start")
                args = [str(venv_python), "main.py", "--listen", "127.0.0.1", "--port", "8188", "--enable-manager",
                        "--user-directory", str(data / "user"), "--input-directory", str(data / "input"),
                        "--output-directory", str(data / "output"), "--temp-directory", str(ROOT / "temp"),
                        "--max-upload-size", str(secret["max_upload_mb"]),
                        "--extra-model-paths-config", str(extra), "--preview-method", "auto", "--disable-auto-launch"]
                if local:
                    del args[args.index("--extra-model-paths-config"):args.index("--extra-model-paths-config") + 2]
                comfy_log = root / "comfy.log"
                uploader_pid = None
                with ExitStack() as startup:
                    with comfy_log.open("ab") as log:
                        log_offset = log.tell()
                        worker._atomic_json(ROOT / "plugins-config.json", {"comfy": str(comfy), "user": str(data / "user"),
                                                                          "log": str(comfy_log), "log_offset": log_offset,
                                                                          "venv_dir": str(venv_dir),
                                                                          "flags": applied_flags})
                        process = subprocess.Popen(
                            args, cwd=comfy, env=venv_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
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
                                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            )
                            startup.callback(_stop_startup_process, tunnel)
                        wait_for_tunnel(tunnel)
                    (ROOT / "heartbeat").write_text(str(time.time()))
                    (ROOT / "watchdog.py").write_text(WATCHDOG)
                    with (ROOT / "watchdog.log").open("ab") as log:
                        watchdog = subprocess.Popen([sys.executable, str(ROOT / "watchdog.py")], stdout=log,
                                                    stderr=subprocess.STDOUT, start_new_session=True)
                        startup.callback(_stop_startup_process, watchdog)
                    if env_cache_plan is not None and persistence.remote.available():
                        with (ROOT / "env-cache.log").open("ab") as log:
                            uploader = subprocess.Popen(
                                [str(venv_python), str(ROOT / "node_persistence.py"), "upload-env-cache", str(env_cache_plan)],
                                env=venv_env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                            )
                            uploader_pid = uploader.pid
                            startup.callback(_stop_startup_process, uploader)
                    rclone_meta = {}
                    rclone_state_file = ROOT / "rclone-state.json"
                    if not mountless and rclone_state_file.is_file():
                        try:
                            parsed_rc = json.loads(rclone_state_file.read_text())
                            if isinstance(parsed_rc, dict):
                                rclone_meta = {
                                    k: parsed_rc[k]
                                    for k in ("rclone_pid", "rclone_start_id", "rclone_args", "mount_path")
                                    if k in parsed_rc
                                }
                        except (OSError, ValueError):
                            pass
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
                        "mountless_mode": mountless,
                        "native_drive_subdir": subdir,
                        **({"workspace_dir": str(data)} if mountless else {}),
                        "comfy_log_offset": log_offset,
                        "self_heal_enabled": _flag("GPU_IN_VM_SELF_HEAL", True),
                        **rclone_meta,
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
                    "connection_mode": connection_mode, "mountless_mode": mountless,
                    "native_drive_subdir": subdir}
        if not use_cloudflare:
            evidence["ssh_host_pubkeys"] = ssh_host_public_keys()
        report.write_text(json.dumps(evidence))
        return [{"filename": report.name, "path": str(report.relative_to(root)), "mime": "application/json", "size": report.stat().st_size}]
