"""Trusted Colab worker for LoRA Training Studio (Fizgig Headless CLI + Native WebUI + Output Sync Sidecar).

Executed inside the remote Colab VM under `/content/ai-studio/fizgig/` (or isolated test root).
Enforces:
- Pinned 40-char Git SHA for shootthesound/Fizgig + constrained `uv` install (PoC-1 OOM guard)
- Dynamic SSD free-space precheck (>= 10 GiB default)
- Incremental single-file base model prefetch (`external_first` + Drive fallback)
- Dual-channel credential separation:
  * Output Sync Sidecar uploads strictly via control-plane-signed Drive Resumable Upload Session URLs
  * Native WebUI mode purges all Drive access tokens before spawning `fizgig.py --web 127.0.0.1:8081`
- L1/L2 in-VM self-heal watchdog for Native WebUI & Sidecar
- Local old `-state/` pruning after control-plane verification acks
- Zero shell injection (`shell=False` argv arrays) and sanitized `tail_log`
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import queue
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

FIZGIG_ROOT_DEFAULT = Path("/content/ai-studio/fizgig")
MIN_SSD_FREE_BYTES = 10 * 1024 * 1024 * 1024  # 10 GiB per Spec §6.2.3
ALLOWED_GOOGLE_UPLOAD_HOSTS = frozenset({"www.googleapis.com", "content.googleapis.com"})
RETRYABLE_UPLOAD_STATUSES = frozenset({408, 429, 500, 502, 503, 504})
EXPIRED_GRANT_STATUSES = frozenset({401, 404, 410})
UPLOAD_CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB (multiple of 256 KiB)
CONTROL_DISCONNECT_TIMEOUT_SECONDS = 20 * 60  # 20 min self-protection per Spec §6.3
MAX_TAIL_LOG_LINES = 200
MAX_TAIL_LOG_LINE_BYTES = 512
L1_MAX_WEBUI_RESTARTS = 3

# PoC-1 frozen pruned desktop/redundant packages
PRUNED_FIZGIG_PACKAGES = frozenset({
    "pywebview",
    "triton-windows",
    "soundfile",
    "imageio-ffmpeg",
    "ai-edge-litert",
    "insightface",
    "onnxruntime",
    "timm",
})

_SENSITIVE_RE = re.compile(
    r"(?:(?:[?&](?:access_token|token|key|sig|signature|upload_id|X-Goog-Signature|auth)=[^&\s]+)"
    r"|(?:Bearer\s+[A-Za-z0-9._\-+/=]+)"
    r"|(?:hf_[A-Za-z0-9]{10,})"
    r"|(?:FIZGIG_PASSWORD=\S+))",
    re.IGNORECASE,
)
_SHA40_RE = re.compile(r"^[0-9a-fA-F]{40}$")
_STEP_LOSS_RE = re.compile(
    r"(?:epoch\s*[:=]?\s*(?P<epoch>\d+)(?:/(?P<total_epochs>\d+))?)?"
    r".*?(?:step\s*[:=]?\s*(?P<step>\d+)(?:/(?P<total_steps>\d+))?)"
    r".*?(?:(?:avr_)?loss\s*[:=]?\s*(?P<loss>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?))",
    re.IGNORECASE,
)
_LOSS_STEP_RE = re.compile(
    r"(?:epoch\s*[:=]?\s*(?P<epoch>\d+)(?:/(?P<total_epochs>\d+))?)?"
    r".*?(?:(?:avr_)?loss\s*[:=]?\s*(?P<loss>[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?))"
    r".*?(?:step\s*[:=]?\s*(?P<step>\d+)(?:/(?P<total_steps>\d+))?)",
    re.IGNORECASE,
)
_LR_RE = re.compile(r"\blr\s*[:=]\s*([0-9]+(?:\.[0-9]+)?(?:[eE][+-]?\d+)?)", re.IGNORECASE)
_IT_S_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*(it/s|s/it|s/step)", re.IGNORECASE)
_EPOCH_STATE_DIR_RE = re.compile(r".*?-(\d{3,8})-state$")
_RANGE_END_RE = re.compile(r"bytes\s*=\s*\d+-(\d+)", re.IGNORECASE)


def sanitize_log_line(raw: str) -> str:
    line = _SENSITIVE_RE.sub("[REDACTED]", str(raw or "")).replace("\r", "").strip()
    if not line:
        return ""
    enc = line.encode("utf-8", errors="ignore")
    if len(enc) > MAX_TAIL_LOG_LINE_BYTES:
        line = enc[:MAX_TAIL_LOG_LINE_BYTES].decode("utf-8", errors="ignore")
    return line


def is_allowed_google_upload_url(url: str) -> bool:
    try:
        parsed = urlsplit(str(url or ""))
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.hostname in ALLOWED_GOOGLE_UPLOAD_HOSTS
        and parsed.port is None
        and not parsed.username
        and not parsed.password
        and parsed.path.startswith("/upload/drive/v3/")
    )


def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def check_ssd_headroom(root: Path, *, min_free_bytes: int | None = None) -> dict[str, int]:
    """Verify local SSD free space >= 10 GiB before model/dataset staging."""
    threshold = MIN_SSD_FREE_BYTES if min_free_bytes is None else int(min_free_bytes)
    target = root
    while not target.exists() and target != target.parent:
        target = target.parent
    usage = shutil.disk_usage(target)
    if usage.free < threshold:
        free_gb = usage.free / (1024**3)
        req_gb = threshold / (1024**3)
        raise RuntimeError(f"train_disk_insufficient: SSD 可用空间仅 {free_gb:.1f} GiB，低于安全门槛 {req_gb:.1f} GiB")
    return {"total_bytes": int(usage.total), "used_bytes": int(usage.used), "free_bytes": int(usage.free)}


def collect_ssh_host_pubkeys() -> list[str]:
    keys: list[str] = []
    ssh_dir = Path("/etc/ssh")
    if not ssh_dir.is_dir():
        return keys
    for path in sorted(ssh_dir.glob("ssh_host_*_key.pub")):
        try:
            parts = path.read_text(encoding="utf-8", errors="ignore").strip().split()
            if len(parts) >= 2:
                keys.append(f"{parts[0]} {parts[1]}")
        except OSError:
            continue
    return keys[:4]


def purge_drive_credentials(work_dir: Path, secrets_dict: dict[str, Any] | None = None) -> None:
    """Strictly wipe all Drive access tokens from disk and memory before spawning Native WebUI."""
    for name in ("drive_token.secret", "drive_token.secret.tmp", "secrets.json"):
        p = work_dir / name
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
    if isinstance(secrets_dict, dict):
        secrets_dict.pop("drive_token", None)
        secrets_dict.pop("drive_access_token", None)
        secrets_dict.pop("hf_token", None)
        secrets_dict.pop("civitai_token", None)


def build_sanitized_webui_env(
    base_env: dict[str, str],
    *,
    fizgig_password: str,
    user_data_dir: Path,
    venv_dir: Path,
) -> dict[str, str]:
    """Construct environment for `fizgig.py --web` with ZERO Drive/HF tokens exposed."""
    env = dict(base_env)
    for key in list(env.keys()):
        upper = key.upper()
        if any(
            marker in upper
            for marker in (
                "DRIVE_TOKEN",
                "DRIVE_ACCESS",
                "ACCESS_TOKEN",
                "GOOGLE_TOKEN",
                "OAUTH",
                "REFRESH_TOKEN",
                "HF_TOKEN",
                "HUGGING_FACE",
                "CIVITAI",
            )
        ):
            env.pop(key, None)
    env["PYTHONNOUSERSITE"] = "1"
    env["UV_SYSTEM_PYTHON"] = "false"
    env["VIRTUAL_ENV"] = str(venv_dir)
    vbin = str(venv_dir / "bin")
    env["PATH"] = f"{vbin}{os.pathsep}{env.get('PATH', '')}"
    env["FIZGIG_PASSWORD"] = str(fizgig_password)
    env["FIZGIG_USER_DATA"] = str(user_data_dir)
    return env


def _filter_requirements_lines(lines: list[str]) -> list[str]:
    kept: list[str] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        pkg = re.split(r"[<>=!~;\[\s@]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
        if pkg in PRUNED_FIZGIG_PACKAGES:
            continue
        kept.append(line)
    return kept


def ensure_fizgig_environment(
    fizgig_root: Path,
    *,
    repo_url: str,
    pinned_commit: str,
    log_cb=None,
) -> tuple[Path, Path]:
    """Clone/checkout pinned 40-char Fizgig SHA and create isolated uv venv with PoC-1 OOM guards."""
    if not _SHA40_RE.fullmatch(pinned_commit):
        raise RuntimeError(f"invalid pinned_commit: {pinned_commit}")
    repo_dir = fizgig_root / "repo"
    venv_dir = fizgig_root / "venv"
    venv_python = venv_dir / "bin" / "python"
    marker = fizgig_root / ".env_ready.json"

    if marker.is_file() and venv_python.is_file() and (repo_dir / ".git").exists():
        try:
            meta = json.loads(marker.read_text(encoding="utf-8"))
            if meta.get("commit") == pinned_commit.lower():
                if log_cb:
                    log_cb(f"[env] warm reuse Fizgig @ {pinned_commit[:12]}")
                return repo_dir, venv_python
        except (OSError, ValueError):
            pass

    fizgig_root.mkdir(parents=True, exist_ok=True)
    if not (repo_dir / ".git").exists():
        if repo_dir.exists():
            shutil.rmtree(repo_dir, ignore_errors=True)
        if log_cb:
            log_cb(f"[env] cloning Fizgig @ {pinned_commit[:12]}")
        subprocess.run(
            ["git", "clone", "--no-checkout", repo_url, str(repo_dir)],
            check=True,
            capture_output=True,
            text=True,
            timeout=180,
        )
    subprocess.run(
        ["git", "-C", str(repo_dir), "fetch", "--depth", "1", "origin", pinned_commit],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    subprocess.run(
        ["git", "-C", str(repo_dir), "checkout", "--force", pinned_commit],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    head = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"], text=True, timeout=15
    ).strip().lower()
    if head != pinned_commit.lower():
        raise RuntimeError(f"Fizgig commit mismatch: expected {pinned_commit}, got {head}")

    # Create isolated venv using uv with PoC-1 OOM guard env vars
    uv_bin = shutil.which("uv")
    install_env = dict(os.environ)
    install_env.update({
        "UV_SYSTEM_PYTHON": "false",
        "UV_CONCURRENT_DOWNLOADS": "2",
        "UV_CONCURRENT_INSTALLS": "1",
        "UV_NO_CACHE": "1",
        "DISABLE_CUDA": "1",
        "PYTHONNOUSERSITE": "1",
    })
    if not venv_python.is_file():
        if uv_bin:
            subprocess.run(
                [uv_bin, "venv", "--python", sys.executable, str(venv_dir)],
                check=True,
                env=install_env,
                capture_output=True,
                text=True,
                timeout=120,
            )
        else:
            subprocess.run(
                [sys.executable, "-m", "venv", str(venv_dir)],
                check=True,
                env=install_env,
                capture_output=True,
                text=True,
                timeout=120,
            )

    req_file = repo_dir / "requirements.txt"
    if req_file.is_file():
        filtered = _filter_requirements_lines(req_file.read_text(encoding="utf-8", errors="ignore").splitlines())
        extra_index_urls: list[str] = []
        torch_lines: list[str] = []
        rest_lines: list[str] = []
        for line in filtered:
            if line.startswith("--extra-index-url") or line.startswith("--index-url"):
                parts = line.split(None, 1)
                if len(parts) == 2 and parts[1].strip():
                    extra_index_urls.append(parts[1].strip())
                continue
            pkg_name = re.split(r"[<>=!~;\[\s@]", line, maxsplit=1)[0].strip().lower().replace("_", "-")
            if pkg_name in {"torch", "torchvision", "torchaudio"}:
                torch_lines.append(line)
            else:
                rest_lines.append(line)

        def _run_install(cmd: list[str], step_label: str) -> None:
            if log_cb:
                log_cb(f"[env] {step_label}")
            proc = subprocess.run(
                cmd,
                env=install_env,
                capture_output=True,
                text=True,
                timeout=600,
            )
            if proc.returncode != 0:
                tail_err = ((proc.stderr or "") + "\n" + (proc.stdout or "")).strip().splitlines()[-12:]
                raise RuntimeError(f"{step_label} failed (rc={proc.returncode}): {' | '.join(tail_err)}")

        if torch_lines:
            torch_req = fizgig_root / "requirements.torch.txt"
            torch_req.write_text("\n".join(torch_lines) + "\n", encoding="utf-8")
            if uv_bin:
                cmd = [uv_bin, "pip", "install", "--python", str(venv_python)]
                for idx_url in extra_index_urls:
                    cmd.extend(["--extra-index-url", idx_url])
                if extra_index_urls:
                    cmd.extend(["--index-strategy", "unsafe-best-match"])
                cmd.extend(["-r", str(torch_req)])
                _run_install(cmd, "installing torch/torchvision via uv (CUDA index, OOM-safe)")
            else:
                cmd = [str(venv_python), "-m", "pip", "install", "--no-cache-dir"]
                for idx_url in extra_index_urls:
                    cmd.extend(["--extra-index-url", idx_url])
                cmd.extend(["-r", str(torch_req)])
                _run_install(cmd, "installing torch/torchvision via pip")

        if rest_lines:
            filtered_req = fizgig_root / "requirements.pruned.txt"
            filtered_req.write_text("\n".join(rest_lines) + "\n", encoding="utf-8")
            if uv_bin:
                _run_install(
                    [uv_bin, "pip", "install", "--python", str(venv_python), "-r", str(filtered_req)],
                    "installing pruned Fizgig dependencies via uv (PyPI)",
                )
            else:
                _run_install(
                    [str(venv_python), "-m", "pip", "install", "--no-cache-dir", "-r", str(filtered_req)],
                    "installing pruned Fizgig dependencies via pip",
                )

    _atomic_json(marker, {"commit": pinned_commit.lower(), "installed_at": time.time()})
    return repo_dir, venv_python


def _download_stream_to_file(url: str, dest: Path, headers: dict[str, str] | None = None, timeout: float = 120.0) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    req = Request(url, headers=headers or {}, method="GET")
    written = 0
    with urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            buf = resp.read(1024 * 1024)
            if not buf:
                break
            out.write(buf)
            written += len(buf)
    os.replace(tmp, dest)
    return written


def _download_range_parallel(
    url: str,
    dest: Path,
    total_size: int,
    headers: dict[str, str] | None = None,
    *,
    concurrency: int = 6,
    segment_bytes: int = 32 * 1024 * 1024,
) -> int:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.part")
    with tmp.open("wb") as fh:
        fh.truncate(total_size)

    ranges: list[tuple[int, int]] = []
    pos = 0
    while pos < total_size:
        end = min(pos + segment_bytes - 1, total_size - 1)
        ranges.append((pos, end))
        pos = end + 1

    def _fetch(span: tuple[int, int]) -> None:
        start, end = span
        req_headers = dict(headers or {})
        req_headers["Range"] = f"bytes={start}-{end}"
        req = Request(url, headers=req_headers, method="GET")
        with urlopen(req, timeout=180) as resp:
            # The preallocated file already has the expected size even when
            # one range is truncated. Let the caller retry as a stream.
            if resp.status != 206 or resp.headers.get("Content-Range") != f"bytes {start}-{end}/{total_size}":
                raise RuntimeError("unexpected model download range")
            data = resp.read(end - start + 2)
            if len(data) != end - start + 1:
                raise RuntimeError("incomplete model download range")
        with tmp.open("r+b") as fh:
            fh.seek(start)
            fh.write(data)

    with ThreadPoolExecutor(max_workers=max(1, min(concurrency, len(ranges)))) as pool:
        futs = [pool.submit(_fetch, sp) for sp in ranges]
        for f in futs:
            f.result()
    os.replace(tmp, dest)
    return total_size


def _probe_remote_range_size(url: str, headers: dict[str, str], timeout: float = 20.0) -> int | None:
    """Issue a lightweight HEAD probe to discover Content-Length when Accept-Ranges: bytes is supported."""
    try:
        req = Request(url, headers=dict(headers), method="HEAD")
        with urlopen(req, timeout=timeout) as resp:
            accept = str(resp.headers.get("Accept-Ranges") or "").lower()
            raw_len = resp.headers.get("Content-Length")
            if raw_len and "bytes" in accept:
                size = int(raw_len)
                if size >= 64 * 1024 * 1024:
                    return size
    except Exception:
        return None
    return None


def _model_cache_stamp(spec: dict[str, Any], target: Path) -> dict[str, Any]:
    # Never store URLs or short-lived signatures in the cache metadata.
    source = [spec.get(k) for k in ("model_id", "drive_file_id", "download_url")]
    stat = target.stat()
    return {
        "source": hashlib.sha256(json.dumps(source).encode()).hexdigest(),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _cached_model_matches(target: Path, spec: dict[str, Any], stamp: Path) -> bool:
    if not target.is_file():
        return False
    actual_size = target.stat().st_size
    if not actual_size or (spec.get("size") and actual_size != int(spec["size"])):
        return False
    if spec.get("sha256"):
        return _sha256_file(target) == str(spec["sha256"]).strip().lower()
    try:
        return json.loads(stamp.read_text(encoding="utf-8")) == _model_cache_stamp(spec, target)
    except (OSError, ValueError):
        return False


def prefetch_base_models(
    models_dir: Path,
    model_specs: list[dict[str, Any]],
    *,
    hf_token: str | None = None,
    drive_token_fn=None,
    log_cb=None,
) -> dict[str, str]:
    """Incrementally prefetch single-file base models into local SSD (external_first + Drive fallback)."""
    models_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, str] = {}
    for spec in model_specs:
        role = str(spec.get("role") or "")
        fname = Path(str(spec.get("filename") or "")).name
        if not role or not fname:
            continue
        is_optional = bool(spec.get("optional", False))
        target = models_dir / fname
        expected_sha = str(spec.get("sha256") or "").strip().lower() or None
        expected_size = spec.get("size")

        stamp = models_dir / f".{fname}.cache.json"
        if _cached_model_matches(target, spec, stamp):
            if log_cb:
                log_cb(f"[models] cache hit {fname}")
            resolved[role] = str(target)
            continue

        source_mode = str(spec.get("source_mode") or "external_first")
        ext_url = spec.get("download_url")
        signed_drive_url = spec.get("signed_drive_url")
        drive_file_id = spec.get("drive_file_id")

        order = ["external", "drive"] if source_mode != "drive_first" else ["drive", "external"]
        last_err: Exception | None = None
        downloaded = False
        for source in order:
            try:
                if source == "external" and ext_url:
                    hdrs: dict[str, str] = {"User-Agent": "ColabGPUStudio/3.1"}
                    host = (urlsplit(str(ext_url)).hostname or "").lower()
                    if hf_token and (host == "huggingface.co" or host.endswith(".huggingface.co")):
                        hdrs["Authorization"] = f"Bearer {hf_token}"
                    if log_cb:
                        log_cb(f"[models] downloading {fname} from external")
                    range_size = int(expected_size) if (expected_size and int(expected_size) >= 64 * 1024 * 1024) else None
                    if range_size is None and float(spec.get("approx_gb") or 0.0) >= 0.4:
                        range_size = _probe_remote_range_size(str(ext_url), hdrs)
                    if range_size and range_size >= 64 * 1024 * 1024:
                        try:
                            _download_range_parallel(str(ext_url), target, range_size, hdrs)
                        except Exception:
                            _download_stream_to_file(str(ext_url), target, hdrs)
                    else:
                        _download_stream_to_file(str(ext_url), target, hdrs)
                    downloaded = True
                    break
                if source == "drive":
                    if signed_drive_url:
                        if log_cb:
                            log_cb(f"[models] downloading {fname} from signed Drive proxy")
                        _download_stream_to_file(str(signed_drive_url), target)
                        downloaded = True
                        break
                    if drive_file_id and callable(drive_token_fn):
                        tok = drive_token_fn()
                        if tok:
                            if log_cb:
                                log_cb(f"[models] downloading {fname} from Drive")
                            drv_url = f"https://www.googleapis.com/drive/v3/files/{quote(str(drive_file_id), safe='')}?alt=media"
                            _download_stream_to_file(drv_url, target, {"Authorization": f"Bearer {tok}"})
                            downloaded = True
                            break
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                continue

        if not downloaded:
            if is_optional:
                # WebUI resolves paths directly, even for skipped optional roles.
                target.unlink(missing_ok=True)
                stamp.unlink(missing_ok=True)
                if log_cb:
                    log_cb(f"[models] optional {fname} skipped ({last_err})")
                continue
            raise RuntimeError(f"base_model_download_failed ({fname}): {last_err}")

        actual_size = target.stat().st_size
        if not actual_size or (expected_size and actual_size != int(expected_size)):
            target.unlink(missing_ok=True)
            raise RuntimeError(f"base_model_size_mismatch ({fname}): {actual_size} != {expected_size}")
        if expected_sha:
            actual_sha = _sha256_file(target)
            if actual_sha != expected_sha:
                target.unlink(missing_ok=True)
                raise RuntimeError(f"base_model_checksum_mismatch ({fname}): {actual_sha[:12]} != {expected_sha[:12]}")
        else:
            _atomic_json(stamp, _model_cache_stamp(spec, target))
        resolved[role] = str(target)
    return resolved


def make_webp_thumbnail_b64(image_path: Path, *, max_side: int = 512) -> str | None:
    """Create a 512px EXIF-stripped WebP thumbnail inline (<40 KiB) for control-plane preview."""
    try:
        from PIL import Image, ImageOps

        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            img.thumbnail((max_side, max_side))
            buf = io.BytesIO()
            img.save(buf, format="WEBP", quality=78, method=4)
            data = buf.getvalue()
            if len(data) <= 96 * 1024:
                return base64.b64encode(data).decode("ascii")
    except Exception:
        return None
    return None


class OutputSyncSidecar:
    """Zero-Refresh-Token background uploader using control-plane Resumable Upload Session URLs.

    Features:
    - Anti-half-read guard: requires (size, mtime_ns) stable across 2 scans; ignores .tmp/.partial
    - Enforces `max_sync_file_bytes` (default 4096 MiB)
    - Handles 401/404/410 grant expiry by requesting a fresh session URL from control plane
    - Generates 512px WebP sample/heatmap thumbnails inline
    - Prunes older local `-state/` directories once newer generation is acknowledged in `synced_file_keys`
    """

    def __init__(
        self,
        output_dir: Path,
        work_dir: Path,
        *,
        sync_state_enabled: bool = True,
        max_sync_file_bytes: int = 4096 * 1024 * 1024,
        artifact_origin_default: str = "headless_train",
        http_put_fn=None,
        log_cb=None,
    ):
        self.output_dir = Path(output_dir)
        self.work_dir = Path(work_dir)
        self.sync_state_enabled = bool(sync_state_enabled)
        self.max_sync_file_bytes = int(max_sync_file_bytes)
        self.artifact_origin_default = artifact_origin_default
        self._http_put_fn = http_put_fn
        self._log_cb = log_cb

        self._lock = threading.Lock()
        self._observations: dict[str, tuple[int, int, int]] = {}  # rel_path -> (size, mtime_ns, stable_ticks)
        self._upload_requests: dict[str, dict[str, Any]] = {}  # file_key -> request metadata
        self._in_progress: set[str] = set()
        self._completed: dict[str, dict[str, Any]] = {}  # file_key -> completion receipt
        self._expired_grants: set[str] = set()
        self._acked_keys: set[str] = set()
        self._oversized_warnings: list[str] = []
        self._synced_state_epochs: dict[int, Path] = {}  # epoch -> local state dir path
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="fizgig-output-sync")
        self._thread.start()

    def stop(self, *, wait: bool = True) -> None:
        self._stop_event.set()
        if wait and self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.scan_once()
                self.process_grants_once()
            except Exception:
                pass
            self._stop_event.wait(2.0)

    def _classify_file(self, rel_posix: str) -> tuple[str, int | None, str | None] | None:
        parts = rel_posix.split("/")
        name = parts[-1]
        lower = name.lower()
        if lower.endswith((".tmp", ".partial", ".lock")) or name.startswith("."):
            return None
        if parts[0] == "imported":
            return None  # Pre-mounted LoRAs for Repair Studio are inputs, not new outputs
        if self.artifact_origin_default == "native_train" and len(parts) > 1 and parts[0].startswith("trn_"):
            return None  # Headless run outputs already synced by their own run worker

        # Check if inside a *-state/ directory
        for p in parts[:-1]:
            m = _EPOCH_STATE_DIR_RE.fullmatch(p)
            if m:
                if not self.sync_state_enabled:
                    return None
                return ("state_file", int(m.group(1)), p)

        if lower.endswith(".safetensors"):
            return ("checkpoint", None, None)
        if lower.endswith((".png", ".jpg", ".jpeg", ".webp")):
            if "heatmap" in rel_posix.lower() or "train_map" in rel_posix.lower() or "map" in lower:
                return ("heatmap", None, None)
            return ("sample", None, None)
        return None

    def scan_once(self) -> None:
        if not self.output_dir.is_dir():
            return
        current_rel: set[str] = set()
        for path in sorted(self.output_dir.rglob("*")):
            if not path.is_file() or path.is_symlink():
                continue
            rel = path.relative_to(self.output_dir).as_posix()
            classified = self._classify_file(rel)
            if classified is None:
                continue
            kind, state_epoch, state_dir_name = classified
            if kind == "state_file" and not (path.parent / "training_state.json").is_file():
                continue  # Wait until Fizgig writes the atomic commit marker
            try:
                st = path.stat()
            except OSError:
                continue
            if st.st_size <= 0:
                continue
            current_rel.add(rel)

            if st.st_size > self.max_sync_file_bytes:
                warn = f"文件 {rel} 大小 {st.st_size // (1024 * 1024)} MiB 超过自动同步上限 ({self.max_sync_file_bytes // (1024 * 1024)} MiB)，已跳过"
                with self._lock:
                    if warn not in self._oversized_warnings:
                        self._oversized_warnings.append(warn)
                continue

            prev = self._observations.get(rel)
            if prev is not None and prev[0] == st.st_size and prev[1] == st.st_mtime_ns:
                ticks = prev[2] + 1
            else:
                ticks = 1
            self._observations[rel] = (st.st_size, st.st_mtime_ns, ticks)
            if ticks < 2:
                continue  # Anti-half-read guard: wait for 2 consecutive stable observations

            sha = _sha256_file(path)
            file_key = f"{rel}:{sha}"
            with self._lock:
                if file_key in self._acked_keys or file_key in self._completed or file_key in self._upload_requests:
                    continue
                mime = "application/octet-stream"
                if rel.lower().endswith(".png"):
                    mime = "image/png"
                elif rel.lower().endswith(".webp"):
                    mime = "image/webp"
                elif rel.lower().endswith((".jpg", ".jpeg")):
                    mime = "image/jpeg"
                elif rel.lower().endswith(".json"):
                    mime = "application/json"

                req_doc: dict[str, Any] = {
                    "file_key": file_key,
                    "rel_path": rel,
                    "filename": path.name,
                    "local_path": str(path),
                    "kind": kind,
                    "mime": mime,
                    "size_bytes": int(st.st_size),
                    "sha256": sha,
                    "artifact_origin": self.artifact_origin_default,
                }
                if state_epoch is not None:
                    req_doc["state_epoch"] = state_epoch
                    req_doc["state_dir_name"] = state_dir_name
                if kind in {"sample", "heatmap"}:
                    thumb = make_webp_thumbnail_b64(path)
                    if thumb:
                        req_doc["thumb_b64"] = thumb
                self._upload_requests[file_key] = req_doc

        # Drop stale observations for removed files
        for old_rel in list(self._observations):
            if old_rel not in current_rel:
                self._observations.pop(old_rel, None)

    def _probe_resumable_offset(self, upload_url: str, total_size: int) -> tuple[int | None, dict[str, Any] | None]:
        """Query Google Drive resumable upload session offset (PUT Content-Length: 0, Content-Range: bytes */total)."""
        headers = {
            "Content-Length": "0",
            "Content-Range": f"bytes */{total_size}",
        }
        if self._http_put_fn is not None:
            status_code, resp_headers, resp_body = self._http_put_fn(upload_url, b"", headers)
        else:
            req = Request(upload_url, data=b"", headers=headers, method="PUT")
            try:
                with urlopen(req, timeout=60) as resp:
                    status_code = int(resp.status)
                    resp_headers = dict(resp.headers.items())
                    resp_body = resp.read()
            except HTTPError as err:
                status_code = int(err.code)
                resp_headers = dict(err.headers.items()) if err.headers else {}
                resp_body = err.read() if err.fp else b""
        if status_code in (200, 201):
            payload = json.loads(resp_body.decode("utf-8")) if resp_body else {}
            return total_size, (payload if isinstance(payload, dict) else {})
        if status_code == 308:
            rng = resp_headers.get("Range") or resp_headers.get("range") or ""
            m = _RANGE_END_RE.search(rng)
            return (int(m.group(1)) + 1 if m else 0), None
        if status_code in EXPIRED_GRANT_STATUSES:
            raise PermissionError(f"grant_expired:{status_code}")
        return None, None

    def _upload_file_to_session(self, path: Path, upload_url: str, mime: str, total_size: int) -> dict[str, Any]:
        if not is_allowed_google_upload_url(upload_url):
            raise RuntimeError("untrusted upload URL rejected by sidecar")
        offset = 0
        chunk_retries = 0
        with path.open("rb") as fh:
            while offset < total_size:
                fh.seek(offset)
                chunk = fh.read(min(UPLOAD_CHUNK_BYTES, total_size - offset))
                if not chunk:
                    raise RuntimeError("unexpected EOF during resumable upload")
                end = offset + len(chunk) - 1
                headers = {
                    "Content-Type": mime,
                    "Content-Length": str(len(chunk)),
                    "Content-Range": f"bytes {offset}-{end}/{total_size}",
                }
                try:
                    if self._http_put_fn is not None:
                        status_code, resp_headers, resp_body = self._http_put_fn(upload_url, chunk, headers)
                    else:
                        req = Request(upload_url, data=chunk, headers=headers, method="PUT")
                        try:
                            with urlopen(req, timeout=180) as resp:
                                status_code = int(resp.status)
                                resp_headers = dict(resp.headers.items())
                                resp_body = resp.read()
                        except HTTPError as err:
                            status_code = int(err.code)
                            resp_headers = dict(err.headers.items()) if err.headers else {}
                            resp_body = err.read() if err.fp else b""
                except (URLError, OSError, TimeoutError) as net_err:
                    chunk_retries += 1
                    if chunk_retries > 5:
                        raise RuntimeError(f"upload_network_failed: {net_err}") from net_err
                    time.sleep(min(8.0, 1.5 * chunk_retries))
                    probed_offset, completed_doc = self._probe_resumable_offset(upload_url, total_size)
                    if completed_doc is not None:
                        return completed_doc
                    if probed_offset is not None:
                        offset = probed_offset
                    continue

                if status_code in (200, 201):
                    payload = json.loads(resp_body.decode("utf-8")) if resp_body else {}
                    return payload if isinstance(payload, dict) else {}
                if status_code == 308:
                    chunk_retries = 0
                    rng = resp_headers.get("Range") or resp_headers.get("range") or ""
                    m = _RANGE_END_RE.search(rng)
                    offset = int(m.group(1)) + 1 if m else end + 1
                    continue
                if status_code in EXPIRED_GRANT_STATUSES:
                    raise PermissionError(f"grant_expired:{status_code}")
                if status_code in RETRYABLE_UPLOAD_STATUSES:
                    chunk_retries += 1
                    if chunk_retries > 5:
                        raise RuntimeError(f"upload_failed:HTTP {status_code}")
                    time.sleep(min(8.0, 1.5 * chunk_retries))
                    probed_offset, completed_doc = self._probe_resumable_offset(upload_url, total_size)
                    if completed_doc is not None:
                        return completed_doc
                    if probed_offset is not None:
                        offset = probed_offset
                    continue
                raise RuntimeError(f"upload_failed:HTTP {status_code}")
        raise RuntimeError("upload_incomplete")

    def process_grants_once(self) -> None:
        grants_path = self.work_dir / "upload_grants.json"
        if not grants_path.is_file():
            return
        try:
            grants = json.loads(grants_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(grants, dict):
            return

        with self._lock:
            candidates = [
                (fk, dict(req), grants[fk])
                for fk, req in self._upload_requests.items()
                if fk in grants
                and fk not in self._completed
                and fk not in self._acked_keys
                and fk not in self._in_progress
            ]
        # Upload `training_state.json` last within a state directory so the commit marker arrives after weights/optimizer
        candidates.sort(
            key=lambda item: (
                1 if (item[1].get("kind") == "state_file" and item[1].get("filename") == "training_state.json") else 0,
                str(item[1].get("rel_path") or ""),
            )
        )

        for file_key, req, grant in candidates:
            upload_url = grant.get("upload_url") if isinstance(grant, dict) else None
            if not isinstance(upload_url, str) or not upload_url:
                continue
            local_path = Path(req["local_path"])
            if not local_path.is_file():
                continue
            with self._lock:
                self._in_progress.add(file_key)
                self._expired_grants.discard(file_key)
            try:
                result = self._upload_file_to_session(
                    local_path,
                    upload_url,
                    req["mime"],
                    int(req["size_bytes"]),
                )
                drive_file_id = result.get("id")
                if drive_file_id:
                    receipt = {
                        "file_key": file_key,
                        "rel_path": req["rel_path"],
                        "filename": req["filename"],
                        "kind": req["kind"],
                        "size_bytes": int(req["size_bytes"]),
                        "sha256": req["sha256"],
                        "drive_file_id": str(drive_file_id),
                        "artifact_origin": req.get("artifact_origin"),
                        **({"state_epoch": req["state_epoch"], "state_dir_name": req["state_dir_name"]} if "state_epoch" in req else {}),
                        **({"thumb_b64": req["thumb_b64"]} if "thumb_b64" in req else {}),
                    }
                    with self._lock:
                        self._completed[file_key] = receipt
                        self._upload_requests.pop(file_key, None)
                        if req.get("kind") == "state_file" and req.get("state_epoch") is not None:
                            self._synced_state_epochs[int(req["state_epoch"])] = local_path.parent
            except PermissionError:
                with self._lock:
                    self._expired_grants.add(file_key)
                if self._log_cb:
                    self._log_cb(f"[sidecar] grant expired for {req['rel_path']}, requesting fresh grant")
            except Exception as exc:
                if self._log_cb:
                    self._log_cb(f"[sidecar] upload error for {req['rel_path']}: {exc}")
            finally:
                with self._lock:
                    self._in_progress.discard(file_key)

    def apply_sync_acks(self, synced_keys: list[str], *, verified_latest_state_epoch: int | None = None) -> int:
        """Apply control-plane verification acks and prune local older `-state/` directories."""
        pruned_dirs = 0
        with self._lock:
            for fk in synced_keys:
                self._acked_keys.add(str(fk))
                self._completed.pop(str(fk), None)
                self._upload_requests.pop(str(fk), None)
                self._expired_grants.discard(str(fk))

            if verified_latest_state_epoch is not None:
                for ep in list(self._synced_state_epochs):
                    if ep < int(verified_latest_state_epoch):
                        stale_dir = self._synced_state_epochs.pop(ep)
                        if stale_dir.is_dir() and stale_dir.is_relative_to(self.output_dir):
                            shutil.rmtree(stale_dir, ignore_errors=True)
                            pruned_dirs += 1
        return pruned_dirs

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            requests_out = [
                {k: v for k, v in req.items() if k not in {"local_path", "thumb_b64"}}
                for req in self._upload_requests.values()
            ]
            return {
                "upload_requests": requests_out,
                "completed_uploads": list(self._completed.values()),
                "expired_grants": sorted(self._expired_grants),
                "pending_sync_files": len(self._upload_requests) + len(self._in_progress),
                "oversized_warnings": list(self._oversized_warnings[-20:]),
            }


def _kill_process_group(proc: subprocess.Popen | None, *, grace_seconds: float = 5.0) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        try:
            proc.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + grace_seconds
    while proc.poll() is None and time.monotonic() < deadline:
        time.sleep(0.15)
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            try:
                proc.kill()
            except OSError:
                pass


def _detect_fizgig_training_active(webui_proc: subprocess.Popen | None) -> bool:
    """Detect whether Fizgig WebUI currently has an active training/caching child process."""
    if webui_proc is None or webui_proc.poll() is not None:
        return False
    proc_root = Path("/proc")
    if not proc_root.is_dir():
        return False
    target_pgid = webui_proc.pid
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == webui_proc.pid:
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().decode("utf-8", errors="ignore")
            if "families/train.py" in cmdline or "families/cache.py" in cmdline:
                stat_txt = (entry / "stat").read_text(encoding="utf-8", errors="ignore")
                rparen = stat_txt.rfind(")")
                fields = stat_txt[rparen + 2 :].split()
                pgid = int(fields[2]) if len(fields) > 2 else -1
                if pgid == target_pgid or "fizgig" in cmdline:
                    return True
        except (OSError, ValueError):
            continue
    return False


class TrainWorkerRunner:
    """Unified dual-mode runner for Headless CLI (`lora_train`) & Native WebUI (`fizgig_native`)."""

    def __init__(self, work_dir: Path, payload: dict[str, Any], secrets: dict[str, Any]):
        self.work_dir = Path(work_dir)
        self.payload = payload
        self.secrets = dict(secrets or {})
        self.execution_id = str(payload.get("execution_id") or self.work_dir.name)
        self.mode = str(payload.get("mode") or "headless")
        self.fizgig_root = Path(payload.get("fizgig_root") or FIZGIG_ROOT_DEFAULT)
        self.output_dir = Path(payload.get("output_dir") or (self.fizgig_root / "output_loras"))
        self.tail_log: list[str] = []
        self.metrics_seq = 0
        self.loss_points: list[dict[str, Any]] = []
        self.progress: dict[str, Any] = {"stage": "prepare_env"}
        self.ack_command_id: str | None = None
        self.last_control_poll_at = time.time()
        self.ssh_host_pubkeys = collect_ssh_host_pubkeys()
        self.webui_restarts = 0
        self.active_proc: subprocess.Popen | None = None
        self.sidecar: OutputSyncSidecar | None = None
        self._state = "running"
        self._error_code: str | None = None
        self._error_message: str | None = None
        self._last_telemetry_ts: float = 0.0
        self._cached_telemetry: dict[str, Any] = {}

    def _sample_telemetry(self) -> dict[str, Any]:
        now = time.time()
        if self._cached_telemetry and (now - self._last_telemetry_ts) < 10.0:
            return dict(self._cached_telemetry)
        snap: dict[str, Any] = {"sampled_at": now}
        try:
            disk_target = self.fizgig_root if self.fizgig_root.exists() else Path("/")
            usage = shutil.disk_usage(disk_target)
            snap["disk_total_bytes"] = int(usage.total)
            snap["disk_free_bytes"] = int(usage.free)
            snap["disk_used_bytes"] = int(usage.used)
        except Exception:
            pass
        try:
            meminfo: dict[str, int] = {}
            for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    vals = parts[1].strip().split()
                    if vals and vals[0].isdigit():
                        meminfo[key] = int(vals[0]) * 1024
            if "MemTotal" in meminfo and "MemAvailable" in meminfo:
                snap["ram_total_bytes"] = meminfo["MemTotal"]
                snap["ram_free_bytes"] = meminfo["MemAvailable"]
                snap["ram_used_bytes"] = max(0, meminfo["MemTotal"] - meminfo["MemAvailable"])
        except Exception:
            pass
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                parts = [p.strip() for p in out.splitlines()[0].split(",")]
                if len(parts) >= 3:
                    snap["gpu_name"] = parts[0]
                    snap["vram_used_bytes"] = int(float(parts[1]) * 1024 * 1024)
                    snap["vram_total_bytes"] = int(float(parts[2]) * 1024 * 1024)
        except Exception:
            pass
        self._cached_telemetry = snap
        self._last_telemetry_ts = now
        return dict(snap)

    def _log(self, msg: str) -> None:
        cleaned = sanitize_log_line(msg)
        if not cleaned:
            return
        self.tail_log.append(cleaned)
        if len(self.tail_log) > MAX_TAIL_LOG_LINES:
            self.tail_log = self.tail_log[-MAX_TAIL_LOG_LINES:]

    def _read_drive_token(self) -> str | None:
        tok_path = self.work_dir / "drive_token.secret"
        if tok_path.is_file():
            try:
                val = tok_path.read_text(encoding="utf-8").strip()
                if val:
                    return val
            except OSError:
                pass
        val = self.secrets.get("drive_token")
        return str(val).strip() if isinstance(val, str) and val.strip() else None

    def _read_control(self) -> dict[str, Any] | None:
        ctrl_path = self.work_dir / "control.json"
        if not ctrl_path.is_file():
            return None
        try:
            data = json.loads(ctrl_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("polled_at"):
                    self.last_control_poll_at = max(self.last_control_poll_at, float(data["polled_at"]))
                return data
        except (OSError, ValueError, TypeError):
            pass
        return None

    def _process_sync_acks(self) -> None:
        ack_path = self.work_dir / "sync_acks.json"
        if not ack_path.is_file() or self.sidecar is None:
            return
        try:
            data = json.loads(ack_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                keys = data.get("synced_file_keys") or []
                latest_ep = data.get("verified_latest_state_epoch")
                self.sidecar.apply_sync_acks(
                    [str(k) for k in keys],
                    verified_latest_state_epoch=int(latest_ep) if latest_ep is not None else None,
                )
        except (OSError, ValueError, TypeError):
            pass

    def _emit_status(self, *, stage: str | None = None, state: str | None = None, training_active: bool = False) -> None:
        if stage:
            self.progress["stage"] = stage
        if state:
            self._state = state
        sidecar_snap = self.sidecar.snapshot() if self.sidecar else {
            "upload_requests": [],
            "completed_uploads": [],
            "expired_grants": [],
            "pending_sync_files": 0,
            "oversized_warnings": [],
        }
        doc: dict[str, Any] = {
            "execution_id": self.execution_id,
            "mode": self.mode,
            "state": self._state,
            "stage": self.progress.get("stage"),
            "progress": dict(self.progress),
            "telemetry": self._sample_telemetry(),
            "metrics_seq": self.metrics_seq,
            "loss_points": self.loss_points[-100:],
            "tail_log": self.tail_log[-MAX_TAIL_LOG_LINES:],
            "ack_command_id": self.ack_command_id,
            "training_active": bool(training_active),
            "webui_restarts": self.webui_restarts,
            "ssh_host_pubkeys": self.ssh_host_pubkeys,
            "updated_at": time.time(),
            **sidecar_snap,
        }
        if self._error_code:
            doc["error_code"] = self._error_code
        if self._error_message:
            doc["error_message"] = self._error_message
        _atomic_json(self.work_dir / "status.json", doc)

    def _parse_training_line(self, line: str) -> None:
        m = _STEP_LOSS_RE.search(line) or _LOSS_STEP_RE.search(line)
        if not m:
            return
        step = int(m.group("step"))
        loss = float(m.group("loss"))
        self.progress["current_step"] = step
        if m.group("total_steps"):
            self.progress["total_steps"] = int(m.group("total_steps"))
        if m.group("epoch"):
            self.progress["current_epoch"] = int(m.group("epoch"))
        if m.group("total_epochs"):
            self.progress["total_epochs"] = int(m.group("total_epochs"))
        self.progress["loss_ema"] = round(loss, 6)
        lr_m = _LR_RE.search(line)
        if lr_m:
            self.progress["lr"] = float(lr_m.group(1))
        it_m = _IT_S_RE.search(line)
        if it_m:
            val = float(it_m.group(1))
            unit = (it_m.group(2) or "").lower()
            if unit in {"s/it", "s/step"} and val > 0:
                self.progress["it_per_sec"] = round(1.0 / val, 4)
            else:
                self.progress["it_per_sec"] = val
        self.metrics_seq += 1
        self.loss_points.append({"seq": self.metrics_seq, "step": step, "loss": round(loss, 6)})
        if len(self.loss_points) > 500:
            self.loss_points = self.loss_points[-500:]

    def _stage_datasets(self) -> list[Path]:
        staged_dirs: list[Path] = []
        datasets = self.payload.get("datasets") or []
        for ds in datasets:
            slug = str(ds.get("slug") or ds.get("dataset_id") or "dataset")
            ds_root = self.fizgig_root / "datasets" / slug
            img_dir = ds_root / "dataset"
            img_dir.mkdir(parents=True, exist_ok=True)
            for item in ds.get("items") or []:
                fname = Path(str(item.get("filename") or f"{item.get('item_id')}.png")).name
                img_path = img_dir / fname
                expected_sha = str(item.get("sha256") or "").strip().lower() or None
                if not (img_path.is_file() and (not expected_sha or _sha256_file(img_path) == expected_sha)):
                    signed_url = item.get("download_url")
                    file_id = item.get("drive_file_id")
                    if signed_url:
                        _download_stream_to_file(str(signed_url), img_path)
                    elif file_id:
                        tok = self._read_drive_token()
                        if not tok:
                            raise RuntimeError("dataset_download_missing_token")
                        url = f"https://www.googleapis.com/drive/v3/files/{quote(str(file_id), safe='')}?alt=media"
                        _download_stream_to_file(url, img_path, {"Authorization": f"Bearer {tok}"})
                cap_path = img_path.with_suffix(".txt")
                cap_path.write_text(str(item.get("caption") or "").strip(), encoding="utf-8")
            toml_text = ds.get("dataset_toml")
            if isinstance(toml_text, str) and toml_text.strip():
                (ds_root / "dataset.toml").write_text(toml_text, encoding="utf-8")
            staged_dirs.append(ds_root)
        return staged_dirs

    @staticmethod
    def _start_line_reader(proc: subprocess.Popen) -> queue.Queue[str | None]:
        q: queue.Queue[str | None] = queue.Queue()

        def _reader() -> None:
            try:
                if proc.stdout:
                    for raw in iter(proc.stdout.readline, ""):
                        q.put(raw)
            except Exception:
                pass
            finally:
                q.put(None)

        threading.Thread(target=_reader, daemon=True, name="train-stdout-reader").start()
        return q

    def _stage_resume_state(self) -> None:
        resume_dir_raw = self.payload.get("resume_state_dir")
        state_files = self.payload.get("resume_state_files") or []
        if not resume_dir_raw or not state_files:
            return
        resume_dir = Path(str(resume_dir_raw))
        resume_dir.mkdir(parents=True, exist_ok=True)
        for item in state_files:
            fname = Path(str(item.get("filename") or "")).name
            if not fname:
                continue
            dest = resume_dir / fname
            if dest.is_file() and dest.stat().st_size > 0:
                continue
            signed_url = item.get("download_url")
            file_id = item.get("drive_file_id")
            if signed_url:
                _download_stream_to_file(str(signed_url), dest)
            elif file_id:
                tok = self._read_drive_token()
                if not tok:
                    raise RuntimeError("resume_state_download_missing_token")
                url = f"https://www.googleapis.com/drive/v3/files/{quote(str(file_id), safe='')}?alt=media"
                _download_stream_to_file(url, dest, {"Authorization": f"Bearer {tok}"})
        self._log(f"[resume] staged {len(state_files)} state files into {resume_dir}")

    def _record_fizgig_history(self, repo_dir: Path, *, result: str, started_at: float) -> None:
        """Register headless run in Fizgig `user_data/runs.json` for seamless 5s hot-switch Heatmaps & Loss inspection."""
        try:
            user_data_dir = repo_dir / "user_data"
            user_data_dir.mkdir(parents=True, exist_ok=True)
            runs_path = user_data_dir / "runs.json"
            existing: list[dict[str, Any]] = []
            if runs_path.is_file():
                try:
                    loaded = json.loads(runs_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, list):
                        existing = loaded
                except (OSError, ValueError):
                    existing = []
            run_id = str(self.payload.get("run_id") or self.execution_id)
            lora_name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(self.payload.get("run_name") or run_id).strip()).strip("._-")[:80] or "lora_run"
            entry = {
                "id": run_id,
                "source": "headless",
                "family": str(self.payload.get("cli_family") or "anima"),
                "lora": lora_name,
                "output_dir": str(self.output_dir),
                "image_folder": str(self.payload.get("dataset_image_dir") or ""),
                "values": dict(self.payload.get("config") or {}),
                "started_at": started_at,
                "ended_at": time.time(),
                "result": result,
                "progress": dict(self.progress),
            }
            existing = [r for r in existing if not (isinstance(r, dict) and r.get("id") == run_id)]
            existing.append(entry)
            _atomic_json(runs_path, existing[-300:])
        except Exception:
            pass

    def _run_headless(self, repo_dir: Path, venv_python: Path) -> None:
        started_at = time.time()
        # Stage sample prompts file & resume state files before cache/train
        sp_file = self.payload.get("sample_prompts_file")
        sp_list = self.payload.get("sample_prompts") or []
        if sp_file and sp_list:
            sp_path = Path(str(sp_file))
            sp_path.parent.mkdir(parents=True, exist_ok=True)
            sp_path.write_text("\n".join(str(p).strip() for p in sp_list if str(p).strip()) + "\n", encoding="utf-8")
        self._stage_resume_state()

        self._emit_status(stage="cache_features", training_active=True)
        cache_cmds = self.payload.get("cache_commands") or []
        train_cmd = self.payload.get("train_command") or []

        # Non-repo cwd per PoC-1 to prevent fizgig.py shadowing fizgig package
        run_cwd = self.work_dir
        sub_env = dict(os.environ)
        sub_env["PYTHONNOUSERSITE"] = "1"
        sub_env["VIRTUAL_ENV"] = str(self.fizgig_root / "venv")
        sub_env["PYTHONPATH"] = str(repo_dir / "src")

        for step_name, cmd in cache_cmds:
            self._log(f"[cache] starting {step_name}")
            self._emit_status(stage="cache_features", training_active=True)
            proc = subprocess.Popen(
                cmd,
                cwd=str(run_cwd),
                env=sub_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            self.active_proc = proc
            line_q = self._start_line_reader(proc)
            eof = False
            while proc.poll() is None or not eof:
                try:
                    item = line_q.get(timeout=0.5)
                    if item is None:
                        eof = True
                    else:
                        self._log(item)
                except queue.Empty:
                    pass
                ctrl = self._read_control()
                if ctrl and ctrl.get("requested_mode") == "force_abort":
                    self.ack_command_id = ctrl.get("command_id")
                    _kill_process_group(proc)
                    self._emit_status(stage="stopped", state="stopped", training_active=False)
                    return
                self._emit_status(stage="cache_features", training_active=True)
            if proc.returncode != 0:
                raise RuntimeError(f"cache_failed ({step_name}): rc={proc.returncode}")

        # Start Output Sync Sidecar before training loop
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sidecar = OutputSyncSidecar(
            self.output_dir,
            self.work_dir,
            sync_state_enabled=bool(self.payload.get("sync_state_enabled", True)),
            max_sync_file_bytes=int(self.payload.get("max_sync_file_bytes") or 4096 * 1024 * 1024),
            artifact_origin_default="headless_train",
            log_cb=self._log,
        )
        self.sidecar.start()

        self._log("[train] launching Headless Fizgig CLI")
        self._emit_status(stage="train_loop", training_active=True)
        proc = subprocess.Popen(
            train_cmd,
            cwd=str(run_cwd),
            env=sub_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        self.active_proc = proc
        line_q = self._start_line_reader(proc)
        eof = False
        pause_written = False
        while proc.poll() is None or not eof:
            drained = 0
            while drained < 32:
                try:
                    item = line_q.get(timeout=0.5 if drained == 0 else 0.0)
                except queue.Empty:
                    break
                if item is None:
                    eof = True
                    break
                self._log(item)
                self._parse_training_line(item)
                drained += 1
            self._process_sync_acks()
            ctrl = self._read_control()
            if ctrl:
                req_mode = ctrl.get("requested_mode")
                cmd_id = ctrl.get("command_id")
                if req_mode == "force_abort":
                    self.ack_command_id = cmd_id
                    _kill_process_group(proc)
                    self.sidecar.stop()
                    self._emit_status(stage="stopped", state="stopped", training_active=False)
                    return
                if req_mode == "save_and_stop" and not pause_written:
                    self.ack_command_id = cmd_id
                    (self.output_dir / ".pause_requested").write_text("pause\n", encoding="utf-8")
                    pause_written = True
                    self._log("[control] wrote .pause_requested for epoch-boundary save")
            self._emit_status(stage="graceful_stopping" if pause_written else "train_loop", training_active=True)

        # Drain sidecar after training process exits
        self.sidecar.scan_once()
        self.sidecar.scan_once()  # Ensure 2-tick stability after process exit
        self.sidecar.process_grants_once()
        drain_deadline = time.monotonic() + float(self.payload.get("graceful_upload_timeout_seconds") or 360)
        while time.monotonic() < drain_deadline:
            self._process_sync_acks()
            self.sidecar.process_grants_once()
            snap = self.sidecar.snapshot()
            self._emit_status(stage="finalize", training_active=False)
            if snap["pending_sync_files"] == 0 and not snap["completed_uploads"]:
                break
            ctrl = self._read_control()
            if ctrl and ctrl.get("requested_mode") == "force_abort":
                self.ack_command_id = ctrl.get("command_id")
                break
            time.sleep(1.0)
        self.sidecar.stop()

        if proc.returncode != 0 and not pause_written:
            raise RuntimeError(f"train_process_failed: rc={proc.returncode}")
        final_state = "stopped_early" if pause_written else "completed"
        self._record_fizgig_history(
            repo_dir,
            result="paused" if pause_written else "finished",
            started_at=started_at,
        )
        self._emit_status(stage="finalize", state=final_state, training_active=False)

    def _run_native_webui(self, repo_dir: Path, venv_python: Path) -> None:
        # CRITICAL SECURITY INVARIANT: wipe all Drive tokens before spawning interactive WebUI
        purge_drive_credentials(self.work_dir, self.secrets)

        user_data_dir = repo_dir / "user_data"
        user_data_dir.mkdir(parents=True, exist_ok=True)
        prefs_data = self.payload.get("prefs_json") or {}
        _atomic_json(user_data_dir / "prefs.json", prefs_data)

        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.sidecar = OutputSyncSidecar(
            self.output_dir,
            self.work_dir,
            sync_state_enabled=bool(self.payload.get("sync_state_enabled", False)),
            max_sync_file_bytes=int(self.payload.get("max_sync_file_bytes") or 4096 * 1024 * 1024),
            artifact_origin_default="native_train",
            log_cb=self._log,
        )
        self.sidecar.start()

        fizgig_password = str(self.secrets.get("fizgig_password") or "")
        webui_env = build_sanitized_webui_env(
            dict(os.environ),
            fizgig_password=fizgig_password,
            user_data_dir=user_data_dir,
            venv_dir=self.fizgig_root / "venv",
        )
        remote_port = int(self.payload.get("remote_port") or 8081)
        webui_cmd = self.payload.get("webui_command") or [
            str(venv_python),
            str(repo_dir / "fizgig.py"),
            "--web",
            "--host",
            "127.0.0.1",
            "--port",
            str(remote_port),
        ]

        def _spawn_webui() -> subprocess.Popen:
            p = subprocess.Popen(
                webui_cmd,
                cwd=str(repo_dir),
                env=webui_env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                (self.work_dir / "active_child.pid").write_text(f"{p.pid}\n", encoding="utf-8")
            except OSError:
                pass

            def _drain(proc_ref: subprocess.Popen) -> None:
                try:
                    if proc_ref.stdout:
                        for raw in iter(proc_ref.stdout.readline, ""):
                            self._log(raw)
                except Exception:
                    pass

            threading.Thread(target=_drain, args=(p,), daemon=True, name="fizgig-webui-stdout").start()
            return p

        proc = _spawn_webui()
        self.active_proc = proc
        self._log(f"[webui] started fizgig.py --web on 127.0.0.1:{remote_port} (zero Drive tokens in env)")
        # Wait until 127.0.0.1:<port> accepts TCP connections before signalling ready
        ready_deadline = time.monotonic() + 45.0
        while time.monotonic() < ready_deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"fizgig_webui_exited_on_boot: rc={proc.returncode}")
            try:
                with socket.create_connection(("127.0.0.1", remote_port), timeout=1.0):
                    break
            except OSError:
                time.sleep(0.4)
        self._emit_status(stage="native_ready", state="ready", training_active=False)

        while True:
            if getattr(self, "_sigterm_received", False):
                _kill_process_group(proc, grace_seconds=2.0)
                self.sidecar.stop(wait=False)
                self._emit_status(stage="suspended", state="suspended", training_active=False)
                return
            self._process_sync_acks()
            ctrl = self._read_control()
            training_active = _detect_fizgig_training_active(proc)

            # L1/L2 in-VM self-heal watchdog for unexpected WebUI crash (non-OOM)
            if proc.poll() is not None:
                if getattr(self, "_sigterm_received", False):
                    self.sidecar.stop(wait=False)
                    self._emit_status(stage="suspended", state="suspended", training_active=False)
                    return
                rc = proc.returncode
                if rc not in (0, -9, 137) and self.webui_restarts < L1_MAX_WEBUI_RESTARTS:
                    self.webui_restarts += 1
                    self._log(f"[watchdog-L1] fizgig.py --web exited rc={rc}; restarting ({self.webui_restarts}/{L1_MAX_WEBUI_RESTARTS})")
                    time.sleep(min(2 * self.webui_restarts, 6))
                    proc = _spawn_webui()
                    self.active_proc = proc
                else:
                    raise RuntimeError(f"fizgig_webui_exited: rc={rc}")

            # 20-minute control-plane disconnect self-protection
            if (time.time() - self.last_control_poll_at) > CONTROL_DISCONNECT_TIMEOUT_SECONDS:
                self._log("[watchdog] control plane disconnected >20m, triggering graceful shutdown")
                if training_active:
                    (self.output_dir / ".pause_requested").write_text("disconnect\n", encoding="utf-8")
                _kill_process_group(proc, grace_seconds=3.0)
                self.sidecar.stop()
                self._emit_status(stage="closed", state="closed", training_active=False)
                return

            if ctrl:
                req_mode = ctrl.get("requested_mode")
                cmd_id = ctrl.get("command_id")
                if req_mode == "force_abort":
                    self.ack_command_id = cmd_id
                    _kill_process_group(proc, grace_seconds=2.0)
                    self.sidecar.stop()
                    self._emit_status(stage="closed", state="closed", training_active=False)
                    return
                if req_mode == "suspend_webui":
                    self.ack_command_id = cmd_id
                    _kill_process_group(proc, grace_seconds=3.0)
                    self.sidecar.stop()
                    self._emit_status(stage="suspended", state="suspended", training_active=False)
                    return
                if req_mode == "save_and_stop":
                    self.ack_command_id = cmd_id
                    if training_active:
                        (self.output_dir / ".pause_requested").write_text("stop\n", encoding="utf-8")
                        wait_until = time.monotonic() + 180.0
                        while _detect_fizgig_training_active(proc) and time.monotonic() < wait_until:
                            self._emit_status(stage="draining", state="draining", training_active=True)
                            time.sleep(1.5)
                    self.sidecar.scan_once()
                    self.sidecar.scan_once()
                    self.sidecar.process_grants_once()
                    _kill_process_group(proc, grace_seconds=3.0)
                    self.sidecar.stop()
                    self._emit_status(stage="closed", state="closed", training_active=False)
                    return

            self._emit_status(
                stage="training" if training_active else "native_ready",
                state="training" if training_active else "ready",
                training_active=training_active,
            )
            time.sleep(2.0)

    def run(self) -> int:
        self._sigterm_received = False

        def _on_sigterm(_signum: int, _frame: Any) -> None:
            self._sigterm_received = True
            _kill_process_group(self.active_proc, grace_seconds=2.0)

        try:
            signal.signal(signal.SIGTERM, _on_sigterm)
        except (ValueError, OSError):
            pass

        try:
            self._emit_status(stage="prepare_env", state="running", training_active=False)
            min_free = self.payload.get("min_ssd_free_bytes")
            check_ssd_headroom(self.fizgig_root, min_free_bytes=min_free)

            repo_dir, venv_python = ensure_fizgig_environment(
                self.fizgig_root,
                repo_url=str(self.payload.get("repo_url") or "https://github.com/shootthesound/Fizgig.git"),
                pinned_commit=str(self.payload.get("pinned_commit") or ""),
                log_cb=self._log,
            )

            self._emit_status(stage="fetch_models", state="running", training_active=False)
            prefetch_base_models(
                self.fizgig_root / "models",
                list(self.payload.get("base_models") or []),
                hf_token=self.secrets.get("hf_token"),
                drive_token_fn=self._read_drive_token,
                log_cb=self._log,
            )

            self._emit_status(stage="fetch_dataset", state="running", training_active=False)
            self._stage_datasets()

            # Repair inputs use the same signed Drive / local token fallback and
            # integrity checks as base models. Missing inputs must stop startup.
            imported_loras = self.payload.get("imported_loras") or []
            if imported_loras:
                prefetch_base_models(
                    self.output_dir / "imported",
                    [
                        {**lora, "role": f"repair:{lora['id']}", "size": lora.get("size_bytes"),
                         "source_mode": "drive_first", "optional": False}
                        for lora in imported_loras
                    ],
                    hf_token=self.secrets.get("hf_token"),
                    drive_token_fn=self._read_drive_token,
                    log_cb=self._log,
                )

            if self.mode == "native_webui":
                self._run_native_webui(repo_dir, venv_python)
            else:
                self._run_headless(repo_dir, venv_python)
            return 0
        except Exception as exc:  # noqa: BLE001
            self._error_code = "train_worker_failed"
            self._error_message = sanitize_log_line(str(exc)) or type(exc).__name__
            self._log(f"[error] {self._error_message}")
            if self.sidecar:
                self.sidecar.stop(wait=False)
            self._emit_status(stage="failed", state="failed", training_active=False)
            return 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args:
        print("usage: train_worker.py <work_dir>", file=sys.stderr)
        return 2
    work_dir = Path(args[0])
    payload = json.loads((work_dir / "payload.json").read_text(encoding="utf-8"))
    raw_stdin = sys.stdin.read()
    secrets = json.loads(raw_stdin) if raw_stdin.strip() else {}
    runner = TrainWorkerRunner(work_dir, payload, secrets)
    return runner.run()


if __name__ == "__main__":
    raise SystemExit(main())
