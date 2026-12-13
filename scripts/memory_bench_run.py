"""Isolated Docker container benchmark runner for control-plane memory optimization.

Runs an isolated 5-container stack (api, worker, model-worker, watchdog, nginx) matching
docker-compose.example.yml limits with mock compute & local storage backends, drives
deterministic workloads across up to 4 phases (cold, daily, peak, soak), samples cgroup v2
memory/CPU metrics every 5 seconds from the host without perturbing container memory.peak,
and emits redacted JSON + Markdown reports.

Usage:
    # Quick smoke test
    .venv/bin/python scripts/memory_bench_run.py --image colab-gpu-studio:bench-48cbfa2 \\
        --db /tmp/studio-1x.db --output-dir /tmp/bench-out --profile quick --runs 1

    # Standard spec durations (3x cold+daily on 1x dataset)
    .venv/bin/python scripts/memory_bench_run.py --image colab-gpu-studio:bench-48cbfa2 \\
        --db /tmp/studio-1x.db --output-dir /tmp/bench-out --profile standard --runs 3
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import secrets
import shutil
import socket
import statistics
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVICES = ("api", "worker", "model-worker", "watchdog", "nginx")
BYTES_PER_MIB = 1024 * 1024

# Fixed deterministic Danbooru tags for prompt library warmup (no user prompts).
_WARMUP_TRANSLATE_TAGS: tuple[str, ...] = tuple(
    [
        "1girl",
        "solo",
        "long_hair",
        "short_hair",
        "blue_eyes",
        "red_eyes",
        "blonde_hair",
        "black_hair",
        "white_hair",
        "smile",
        "looking_at_viewer",
        "open_mouth",
        "blush",
        "dress",
        "school_uniform",
        "skirt",
        "ribbon",
        "bow",
        "hat",
        "gloves",
        "thighhighs",
        "outdoors",
        "sky",
        "cloud",
        "flower",
        "night",
        "moon",
        "star_(sky)",
        "water",
        "ocean",
        "forest",
        "city",
        "indoors",
        "window",
        "sunlight",
        "sunset",
        "cherry_blossoms",
        "snow",
        "rain",
        "holding",
        "sitting",
        "standing",
        "lying",
        "upper_body",
        "full_body",
        "portrait",
        "cowboy_shot",
        "depth_of_field",
        "masterpiece",
        "best_quality",
    ]
    + [f"synthetic_unmatched_tag_{i:04d}" for i in range(350)]
)

_WARMUP_SUGGEST_QUERIES: tuple[dict[str, Any], ...] = (
    {"keyword": "long_h", "limit": 20, "artists_only": False},
    {"keyword": "blue_e", "limit": 20, "artists_only": False},
    {"keyword": "dress", "limit": 20, "artists_only": False},
    {"keyword": "miku", "limit": 20, "artists_only": False},
    {"keyword": "wlop", "limit": 20, "artists_only": True},
    {"keyword": "zzz_no_match_bench", "limit": 20, "artists_only": False},
)

_WARMUP_ZH_QUERIES: tuple[str, ...] = ("少女", "长发", "蓝眼", "星空")

PROFILES: dict[str, dict[str, int]] = {
    "standard": {
        "cold_seconds": 600,
        "daily_seconds": 1800,
        "steady_window_seconds": 900,
        "peak_seconds": 180,
        "cooldown_seconds": 900,
        "soak_seconds": 21600,
        "sample_interval": 5,
    },
    "calibrated": {
        "cold_seconds": 90,
        "daily_seconds": 240,
        "steady_window_seconds": 120,
        "peak_seconds": 60,
        "cooldown_seconds": 90,
        "soak_seconds": 3600,
        "sample_interval": 5,
    },
    "quick": {
        "cold_seconds": 20,
        "daily_seconds": 45,
        "steady_window_seconds": 25,
        "peak_seconds": 20,
        "cooldown_seconds": 20,
        "soak_seconds": 120,
        "sample_interval": 5,
    },
}


def percentile(values: list[float], p: float) -> float | None:
    """Compute linear-interpolated percentile (0..100) for a non-empty list."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (p / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    frac = rank - low
    return ordered[low] + (ordered[high] - ordered[low]) * frac


def _run_cmd(cmd: list[str], *, check: bool = True, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, check=check, timeout=timeout)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _generate_fernet_key() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode("ascii")


def _make_synthetic_png(width: int = 1600, height: int = 1600) -> bytes:
    """Generate a valid multi-MiB PNG (~7.3 MiB) fast using uncompressed deflate (level=0)."""
    row_bytes = width * 3
    seed_block = hashlib.sha512(b"studio-bench-png-seed").digest()
    row_base = (seed_block * ((row_bytes // len(seed_block)) + 2))[:row_bytes]
    raw = bytearray((row_bytes + 1) * height)
    stride = row_bytes + 1
    for y in range(height):
        offset = y * stride
        raw[offset] = 0  # filter type 0
        raw[offset + 1 : offset + stride] = row_base
        raw[offset + 1] = (y >> 8) & 0xFF
        raw[offset + 2] = y & 0xFF
    # Deflate level=0 creates a valid ~7.3 MiB PNG instantly so upload/Pillow/strip_metadata
    # experience real multi-MiB image buffers.
    compressed = zlib.compress(bytes(raw), level=0)

    def _chunk(tag: bytes, payload: bytes) -> bytes:
        crc = zlib.crc32(tag + payload) & 0xFFFFFFFF
        return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )


def _make_synthetic_mp4(size_bytes: int = 12 * 1024 * 1024) -> bytes:
    """Generate a synthetic MP4-headed binary payload of exact size."""
    header = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom"
    pattern = hashlib.sha256(b"studio-bench-mp4").digest()
    rem = max(0, size_bytes - len(header))
    repeats = (rem // len(pattern)) + 1
    return header + (pattern * repeats)[:rem]


def _parse_kv_file(text: str) -> dict[str, int]:
    result: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.strip().split()
        if len(parts) >= 2:
            try:
                result[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return result


def find_container_cgroup_dir(cid: str) -> Path | None:
    """Locate host cgroup v2 directory for a Docker container ID."""
    candidates = [
        Path(f"/sys/fs/cgroup/system.slice/docker-{cid}.scope"),
        Path(f"/sys/fs/cgroup/docker/{cid}"),
    ]
    for path in candidates:
        if (path / "memory.current").is_file():
            return path
    return None


def sample_container_cgroup(
    cid: str,
    cgroup_dir: Path | None,
    host_pid: int | None,
) -> dict[str, Any] | None:
    """Read cgroup v2 memory/CPU stats and thread count from host filesystem (zero container perturbation)."""
    cdir = cgroup_dir or find_container_cgroup_dir(cid)
    if cdir is None or not (cdir / "memory.current").is_file():
        return None
    try:
        mem_current = int((cdir / "memory.current").read_text().strip())
        mem_stat = _parse_kv_file((cdir / "memory.stat").read_text())
        mem_peak = int((cdir / "memory.peak").read_text().strip()) if (cdir / "memory.peak").is_file() else mem_current
        mem_events = _parse_kv_file((cdir / "memory.events").read_text()) if (cdir / "memory.events").is_file() else {}
        cpu_stat = _parse_kv_file((cdir / "cpu.stat").read_text()) if (cdir / "cpu.stat").is_file() else {}
    except OSError:
        return None

    inactive_file = mem_stat.get("inactive_file", 0)
    working_set = max(0, mem_current - inactive_file)
    threads: int | None = None
    if host_pid and host_pid > 0:
        status_path = Path(f"/proc/{host_pid}/status")
        try:
            for line in status_path.read_text().splitlines():
                if line.startswith("Threads:"):
                    threads = int(line.split(":", 1)[1].strip())
                    break
        except (OSError, ValueError):
            threads = None

    return {
        "working_set_bytes": working_set,
        "working_set_mib": round(working_set / BYTES_PER_MIB, 3),
        "current_bytes": mem_current,
        "anon_bytes": mem_stat.get("anon", 0),
        "anon_mib": round(mem_stat.get("anon", 0) / BYTES_PER_MIB, 3),
        "file_bytes": mem_stat.get("file", 0),
        "file_mib": round(mem_stat.get("file", 0) / BYTES_PER_MIB, 3),
        "inactive_file_bytes": inactive_file,
        "kernel_bytes": mem_stat.get("kernel", 0),
        "kernel_mib": round(mem_stat.get("kernel", 0) / BYTES_PER_MIB, 3),
        "peak_bytes": mem_peak,
        "peak_mib": round(mem_peak / BYTES_PER_MIB, 3),
        "oom": mem_events.get("oom", 0),
        "oom_kill": mem_events.get("oom_kill", 0),
        "oom_group_kill": mem_events.get("oom_group_kill", 0),
        "cpu_usage_usec": cpu_stat.get("usage_usec", 0),
        "threads": threads,
    }


def read_container_smaps_rollup(cid: str) -> dict[str, float] | None:
    """Read /proc/1/smaps_rollup inside container at phase boundary (after peak capture)."""
    proc = _run_cmd(["docker", "exec", cid, "cat", "/proc/1/smaps_rollup"], check=False, timeout=10.0)
    if proc.returncode != 0:
        return None
    parsed: dict[str, float] = {}
    for line in proc.stdout.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        key = key.strip()
        if key in {"Rss", "Pss", "Pss_Anon", "Pss_File", "Anonymous", "Private_Dirty"}:
            parts = rest.strip().split()
            if parts:
                try:
                    # /proc/pid/smaps_rollup reports in kB (KiB)
                    parsed[f"{key.lower()}_mib"] = round(int(parts[0]) / 1024.0, 3)
                except ValueError:
                    pass
    return parsed or None


def inspect_container_meta(cid: str) -> tuple[int | None, int, bool, bool, int]:
    """Return (host_pid, restart_count, running, oom_killed, exit_code) via docker inspect."""
    proc = _run_cmd(
        [
            "docker",
            "inspect",
            "--format",
            "{{.State.Pid}} {{.RestartCount}} {{.State.Running}} {{.State.OOMKilled}} {{.State.ExitCode}}",
            cid,
        ],
        check=False,
        timeout=10.0,
    )
    if proc.returncode != 0:
        return None, 0, False, False, -1
    parts = proc.stdout.strip().split()
    if len(parts) < 5:
        return None, 0, False, False, -1
    try:
        return (
            int(parts[0]),
            int(parts[1]),
            parts[2].lower() == "true",
            parts[3].lower() == "true",
            int(parts[4]),
        )
    except ValueError:
        return None, 0, False, False, -1


@dataclass
class RouteStats:
    latencies_ms: list[float] = field(default_factory=list)
    response_bytes: list[int] = field(default_factory=list)
    decoded_items: list[int] = field(default_factory=list)
    status_counts: dict[int, int] = field(default_factory=lambda: defaultdict(int))
    errors: int = 0

    def record(self, *, status: int, latency_ms: float, resp_bytes: int, decoded_count: int | None = None) -> None:
        self.latencies_ms.append(latency_ms)
        self.response_bytes.append(resp_bytes)
        if decoded_count is not None:
            self.decoded_items.append(decoded_count)
        self.status_counts[status] += 1
        if status >= 400 or status == 0:
            self.errors += 1

    def summarize(self) -> dict[str, Any]:
        return {
            "count": len(self.latencies_ms),
            "errors": self.errors,
            "status_counts": dict(self.status_counts),
            "p50_ms": round(percentile(self.latencies_ms, 50) or 0.0, 2),
            "p95_ms": round(percentile(self.latencies_ms, 95) or 0.0, 2),
            "max_ms": round(max(self.latencies_ms), 2) if self.latencies_ms else 0.0,
            "avg_response_bytes": round(statistics.mean(self.response_bytes), 1) if self.response_bytes else 0.0,
            "avg_decoded_items": round(statistics.mean(self.decoded_items), 2) if self.decoded_items else None,
            "total_decoded_items": sum(self.decoded_items) if self.decoded_items else 0,
        }


class BenchHttpClient:
    """Thread-safe HTTP client recording redacted per-route latency, bytes, and decoded item counts."""

    def __init__(self, base_url: str, *, password: str):
        self.base_url = base_url.rstrip("/")
        self.password = password
        self.token: str = ""
        self._lock = threading.Lock()
        self._stats_by_phase: dict[str, dict[str, RouteStats]] = defaultdict(lambda: defaultdict(RouteStats))
        self.phase: str = "init"

    def set_phase(self, phase: str) -> None:
        with self._lock:
            self.phase = phase

    def _record(
        self,
        route_key: str,
        *,
        status: int,
        latency_ms: float,
        resp_bytes: int,
        decoded_count: int | None = None,
        phase: str | None = None,
    ) -> None:
        with self._lock:
            target_phase = phase or self.phase
            self._stats_by_phase[target_phase][route_key].record(
                status=status,
                latency_ms=latency_ms,
                resp_bytes=resp_bytes,
                decoded_count=decoded_count,
            )

    def request_json(
        self,
        method: str,
        path: str,
        *,
        route_key: str | None = None,
        body: Any = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 30.0,
        count_items: bool = True,
        phase: str | None = None,
    ) -> tuple[int, Any]:
        url = self.base_url + path
        headers: dict[str, str] = {"Accept": "application/json", "Accept-Encoding": "gzip"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if extra_headers:
            headers.update(extra_headers)
        raw_body: bytes | None = None
        if body is not None:
            raw_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=raw_body, headers=headers, method=method)
        t0 = time.perf_counter()
        status = 0
        payload_bytes = b""
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                payload_bytes = resp.read()
                if resp.headers.get("Content-Encoding", "").lower() == "gzip":
                    payload_bytes = zlib.decompress(payload_bytes, 16 + zlib.MAX_WBITS)
        except urllib.error.HTTPError as exc:
            status = exc.code
            payload_bytes = exc.read() if exc.fp else b""
        except Exception:
            status = 0
            payload_bytes = b""
        latency_ms = (time.perf_counter() - t0) * 1000.0

        parsed: Any = None
        decoded_count: int | None = None
        if payload_bytes:
            try:
                parsed = json.loads(payload_bytes.decode("utf-8"))
                if count_items and isinstance(parsed, dict) and "data" in parsed:
                    data_val = parsed["data"]
                    if isinstance(data_val, list):
                        decoded_count = len(data_val)
                    elif isinstance(data_val, dict):
                        if isinstance(data_val.get("items"), list):
                            decoded_count = len(data_val["items"])
                        elif isinstance(data_val.get("translations"), dict):
                            decoded_count = len(data_val["translations"])
            except (UnicodeDecodeError, ValueError):
                parsed = None

        key = route_key or f"{method} {path.split('?', 1)[0]}"
        self._record(
            key,
            status=status,
            latency_ms=latency_ms,
            resp_bytes=len(payload_bytes),
            decoded_count=decoded_count,
            phase=phase,
        )
        return status, parsed

    def request_raw(
        self,
        method: str,
        path: str,
        *,
        route_key: str,
        data: bytes | None = None,
        content_type: str | None = None,
        extra_headers: dict[str, str] | None = None,
        timeout: float = 60.0,
        phase: str | None = None,
    ) -> tuple[int, bytes]:
        url = self.base_url + path
        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if content_type:
            headers["Content-Type"] = content_type
        if extra_headers:
            headers.update(extra_headers)
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        t0 = time.perf_counter()
        status = 0
        payload_bytes = b""
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                status = resp.status
                payload_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            status = exc.code
            payload_bytes = exc.read() if exc.fp else b""
        except Exception:
            status = 0
            payload_bytes = b""
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._record(
            route_key,
            status=status,
            latency_ms=latency_ms,
            resp_bytes=len(payload_bytes),
            decoded_count=None,
            phase=phase,
        )
        return status, payload_bytes

    def upload_multipart(
        self,
        path: str,
        *,
        route_key: str,
        filename: str,
        content: bytes,
        mime: str,
        timeout: float = 60.0,
        phase: str | None = None,
    ) -> tuple[int, Any]:
        boundary = f"----StudioBench{secrets.token_hex(8)}"
        buf = io.BytesIO()
        buf.write(f"--{boundary}\r\n".encode("ascii"))
        buf.write(f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode("utf-8"))
        buf.write(f"Content-Type: {mime}\r\n\r\n".encode("ascii"))
        buf.write(content)
        buf.write(f"\r\n--{boundary}--\r\n".encode("ascii"))
        status, raw = self.request_raw(
            "POST",
            path,
            route_key=route_key,
            data=buf.getvalue(),
            content_type=f"multipart/form-data; boundary={boundary}",
            timeout=timeout,
            phase=phase,
        )
        parsed = None
        if raw:
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                parsed = None
        return status, parsed

    def login(self) -> str:
        status, payload = self.request_json(
            "POST",
            "/api/auth/login",
            route_key="POST /api/auth/login",
            body={"password": self.password},
            count_items=False,
        )
        if status != 200 or not isinstance(payload, dict) or not payload.get("access_token"):
            raise RuntimeError(f"Benchmark login failed (status={status})")
        self.token = str(payload["access_token"])
        return self.token

    def export_phase_stats(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                phase: {route: st.summarize() for route, st in sorted(routes.items())}
                for phase, routes in sorted(self._stats_by_phase.items())
            }


class IsolatedBenchStack:
    """Manages an isolated 5-container Docker benchmark stack and clean teardown."""

    def __init__(
        self,
        *,
        run_tag: str,
        image: str,
        nginx_image: str,
        seed_db: Path,
        api_env: list[str],
        worker_env: list[str],
        cpus: str | None = None,
    ):
        self.run_tag = run_tag
        self.image = image
        self.nginx_image = nginx_image
        self.seed_db = seed_db.resolve()
        self.api_env = api_env
        self.worker_env = worker_env
        self.cpus = cpus
        self.network_name = f"studio-bench-net-{run_tag}"
        self.volume_name = f"studio-bench-vol-{run_tag}"
        self.host_port = _find_free_port()
        self.password = "bench-local-only"
        self.session_secret = secrets.token_urlsafe(48)
        self.encryption_key = _generate_fernet_key()
        self.containers: dict[str, str] = {}
        self.cgroup_dirs: dict[str, Path | None] = {}
        self.host_pids: dict[str, int | None] = {}
        self.tmp_dir = Path(tempfile.mkdtemp(prefix=f"studio-bench-{run_tag}-"))
        self.startup_seconds: float = 0.0

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.host_port}"

    def _base_env_args(self, extra: list[str]) -> list[str]:
        envs = [
            "STUDIO_OFFLINE_TEST=1",
            "GPU_REAL_ENABLED=0",
            "GPU_STORAGE=local",
            "GPU_CCU_SAMPLING=0",
            "DATABASE_URL=sqlite:////data/studio.db",
            "DATA_DIR=/data",
            f"STUDIO_PASSWORD={self.password}",
            f"SESSION_SECRET={self.session_secret}",
            f"ENCRYPTION_KEY={self.encryption_key}",
            "ENVIRONMENT=offline-test",
            f"SITE_URL=http://127.0.0.1:{self.host_port}",
            *extra,
        ]
        args: list[str] = []
        for item in envs:
            args.extend(["-e", item])
        return args

    def start(self) -> None:
        t0 = time.perf_counter()
        _run_cmd(["docker", "network", "create", self.network_name])
        _run_cmd(["docker", "volume", "create", self.volume_name])

        # Copy seed DB into isolated volume and fix ownership to uid 10001 (studio)
        _run_cmd([
            "docker",
            "run",
            "--rm",
            "--user",
            "0:0",
            "-v",
            f"{self.volume_name}:/data",
            "-v",
            f"{self.seed_db}:/seed/studio.db:ro",
            self.image,
            "sh",
            "-c",
            "cp /seed/studio.db /data/studio.db && chown -R 10001:10001 /data && chmod 664 /data/studio.db",
        ])

        # Write isolated nginx config matching docs/deploy/native-comfy.nginx.conf.example
        nginx_conf = self.tmp_dir / "nginx.conf"
        nginx_conf.write_text(
            """
worker_processes 1;
events { worker_connections 512; }
http {
    access_log off;
    error_log /dev/stderr warn;
    sendfile on;
    client_max_body_size 0;
    map $http_upgrade $native_connection_upgrade {
        default upgrade;
        '' close;
    }
    server {
        listen 8080;
        location / {
            proxy_pass http://api:8788;
            proxy_set_header Host $http_host;
            proxy_http_version 1.1;
            proxy_set_header Upgrade $http_upgrade;
            proxy_set_header Connection $native_connection_upgrade;
            proxy_request_buffering off;
            proxy_buffering off;
            proxy_read_timeout 3600s;
            proxy_send_timeout 3600s;
        }
    }
}
""".strip()
            + "\n",
            encoding="utf-8",
        )

        # 1) Start API container
        api_cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            f"studio-bench-{self.run_tag}-api",
            "--network",
            self.network_name,
            "--network-alias",
            "api",
            "--memory",
            "1024m",
            "--pids-limit",
            "128",
            "--security-opt",
            "no-new-privileges:true",
            "--cap-drop",
            "ALL",
            "-v",
            f"{self.volume_name}:/data",
            *([f"--cpus={self.cpus}"] if self.cpus else []),
            *self._base_env_args(self.api_env),
            self.image,
        ]
        self.containers["api"] = _run_cmd(api_cmd).stdout.strip()

        # 2) Start Nginx reverse proxy container (routes host traffic -> api:8788)
        nginx_cmd = [
            "docker",
            "run",
            "-d",
            "--name",
            f"studio-bench-{self.run_tag}-nginx",
            "--network",
            self.network_name,
            "--memory",
            "128m",
            "--pids-limit",
            "64",
            "-p",
            f"127.0.0.1:{self.host_port}:8080",
            "-v",
            f"{nginx_conf}:/etc/nginx/nginx.conf:ro",
            self.nginx_image,
        ]
        self.containers["nginx"] = _run_cmd(nginx_cmd).stdout.strip()

        # Wait until /api/health returns 200 through Nginx (mirrors depends_on: service_healthy)
        deadline = time.monotonic() + 90.0
        healthy = False
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(f"{self.base_url}/api/health", timeout=3.0) as resp:
                    if resp.status == 200:
                        healthy = True
                        break
            except Exception:
                pass
            time.sleep(0.4)
        if not healthy:
            logs = _run_cmd(["docker", "logs", "--tail", "80", self.containers["api"]], check=False).stdout
            raise RuntimeError(f"API container failed to become healthy within 90s.\nLogs:\n{logs}")

        # 3) Start worker, model-worker, watchdog (same commands & limits as docker-compose.example.yml)
        worker_specs = {
            "worker": ["python", "-m", "app.worker", "worker"],
            "model-worker": ["python", "-m", "app.worker", "model-worker"],
            "watchdog": ["python", "-m", "app.worker", "watchdog", "--interval", "5"],
        }
        for svc, cmd_tail in worker_specs.items():
            w_cmd = [
                "docker",
                "run",
                "-d",
                "--name",
                f"studio-bench-{self.run_tag}-{svc}",
                "--network",
                self.network_name,
                "--memory",
                "384m",
                "--pids-limit",
                "128",
                "--security-opt",
                "no-new-privileges:true",
                "--cap-drop",
                "ALL",
                "-v",
                f"{self.volume_name}:/data",
                *([f"--cpus={self.cpus}"] if self.cpus else []),
                *self._base_env_args(self.worker_env),
                self.image,
                *cmd_tail,
            ]
            self.containers[svc] = _run_cmd(w_cmd).stdout.strip()

        self.startup_seconds = round(time.perf_counter() - t0, 2)
        for svc, cid in self.containers.items():
            self.cgroup_dirs[svc] = find_container_cgroup_dir(cid)
            pid, _, _, _, _ = inspect_container_meta(cid)
            self.host_pids[svc] = pid

    def probe_background_ticks(self) -> dict[str, Any]:
        """Run a short one-shot timing probe for each background tick against the isolated volume."""
        script = r"""
import json, time
from app.config import settings
from app.db import Store
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu import ccu, native_restart, model_library

st = Store(settings.database_url)
repo = Repository(st)
sched = Scheduler(repo)
timings = {}
for name, fn in [
    ("scheduler_tick", lambda: sched.tick()),
    ("scheduler_watchdog", lambda: sched.watchdog()),
    ("native_restart_tick", lambda: native_restart.tick(repo)),
    ("ccu_tick", lambda: ccu.tick_ccu(repo, "owner")),
    ("model_transfer_tick", lambda: model_library.transfer_tick(repo)),
]:
    vals = []
    for _ in range(3):
        t0 = time.perf_counter()
        fn()
        vals.append(round((time.perf_counter() - t0) * 1000.0, 2))
    timings[name] = {"samples_ms": vals, "median_ms": round(sorted(vals)[1], 2)}
print(json.dumps(timings))
"""
        proc = _run_cmd(
            [
                "docker",
                "run",
                "--rm",
                "--network",
                "none",
                "-v",
                f"{self.volume_name}:/data",
                *self._base_env_args(self.worker_env),
                self.image,
                "python",
                "-c",
                script,
            ],
            check=False,
            timeout=120.0,
        )
        if proc.returncode != 0:
            return {"error": f"probe_exit_{proc.returncode}"}
        try:
            for line in reversed(proc.stdout.strip().splitlines()):
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    return json.loads(line)
        except ValueError:
            pass
        return {"error": "probe_parse_failed"}

    def snapshot_restarts_and_smaps(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for svc, cid in self.containers.items():
            _, restarts, is_running, oom_killed, exit_code = inspect_container_meta(cid)
            smaps = read_container_smaps_rollup(cid) if is_running else None
            out[svc] = {
                "running": is_running,
                "restart_count": restarts,
                "oom_killed": oom_killed,
                "exit_code": exit_code,
                "smaps_rollup": smaps,
            }
        return out

    def stop_and_cleanup(self) -> None:
        for cid in list(self.containers.values()):
            _run_cmd(["docker", "rm", "-f", cid], check=False, timeout=30.0)
        _run_cmd(["docker", "network", "rm", self.network_name], check=False, timeout=30.0)
        _run_cmd(["docker", "volume", "rm", "-f", self.volume_name], check=False, timeout=30.0)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)


class MetricsSampler:
    """Background 5-second cgroup v2 sampler writing JSONL samples."""

    def __init__(self, stack: IsolatedBenchStack, *, interval: float, jsonl_path: Path):
        self.stack = stack
        self.interval = interval
        self.jsonl_path = jsonl_path
        self._stop = threading.Event()
        self._phase_lock = threading.Lock()
        self._phase = "cold"
        self._subphase = ""
        self._prev_cpu: dict[str, tuple[float, int]] = {}
        self.samples: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self._loop, daemon=True, name="cgroup-sampler")

    def set_phase(self, phase: str, subphase: str = "") -> None:
        with self._phase_lock:
            self._phase = phase
            self._subphase = subphase

    def start(self) -> None:
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=15.0)

    def sample_once_now(self) -> dict[str, Any]:
        now = time.time()
        mono = time.monotonic()
        with self._phase_lock:
            phase = self._phase
            subphase = self._subphase
        svc_data: dict[str, Any] = {}
        total_ws_bytes = 0
        total_anon_bytes = 0
        for svc in SERVICES:
            cid = self.stack.containers.get(svc)
            if not cid:
                continue
            stat = sample_container_cgroup(cid, self.stack.cgroup_dirs.get(svc), self.stack.host_pids.get(svc))
            if stat is None:
                continue
            cpu_pct: float | None = None
            prev = self._prev_cpu.get(svc)
            if prev is not None:
                dt = mono - prev[0]
                if dt > 0.05:
                    du = max(0, stat["cpu_usage_usec"] - prev[1])
                    cpu_pct = round((du / (dt * 1_000_000.0)) * 100.0, 2)
            self._prev_cpu[svc] = (mono, stat["cpu_usage_usec"])
            stat["cpu_pct"] = cpu_pct
            svc_data[svc] = stat
            total_ws_bytes += stat["working_set_bytes"]
            total_anon_bytes += stat["anon_bytes"]
        rec = {
            "ts": round(now, 3),
            "phase": phase,
            "subphase": subphase,
            "total_working_set_mib": round(total_ws_bytes / BYTES_PER_MIB, 3),
            "total_anon_mib": round(total_anon_bytes / BYTES_PER_MIB, 3),
            "services": svc_data,
        }
        return rec

    def _loop(self) -> None:
        with self.jsonl_path.open("w", encoding="utf-8") as fh:
            while not self._stop.is_set():
                t0 = time.monotonic()
                rec = self.sample_once_now()
                self.samples.append(rec)
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                fh.flush()
                wait_s = max(0.2, self.interval - (time.monotonic() - t0))
                self._stop.wait(wait_s)


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate window samples: sum working set per timestamp FIRST, then compute median/P95."""
    if not samples:
        return {"sample_count": 0}
    totals = [s["total_working_set_mib"] for s in samples]
    total_anons = [s["total_anon_mib"] for s in samples]
    per_service: dict[str, Any] = {}
    for svc in SERVICES:
        ws_vals = [s["services"][svc]["working_set_mib"] for s in samples if svc in s["services"]]
        anon_vals = [s["services"][svc]["anon_mib"] for s in samples if svc in s["services"]]
        file_vals = [s["services"][svc]["file_mib"] for s in samples if svc in s["services"]]
        kernel_vals = [s["services"][svc]["kernel_mib"] for s in samples if svc in s["services"]]
        peak_vals = [s["services"][svc]["peak_mib"] for s in samples if svc in s["services"]]
        cpu_vals = [
            s["services"][svc]["cpu_pct"]
            for s in samples
            if svc in s["services"] and s["services"][svc].get("cpu_pct") is not None
        ]
        thread_vals = [
            s["services"][svc]["threads"]
            for s in samples
            if svc in s["services"] and s["services"][svc].get("threads") is not None
        ]
        oom_kills = max((s["services"][svc].get("oom_kill", 0) for s in samples if svc in s["services"]), default=0)
        oom_events = max((s["services"][svc].get("oom", 0) for s in samples if svc in s["services"]), default=0)
        if not ws_vals:
            continue
        per_service[svc] = {
            "working_set_median_mib": round(percentile(ws_vals, 50) or 0.0, 2),
            "working_set_p95_mib": round(percentile(ws_vals, 95) or 0.0, 2),
            "anon_median_mib": round(percentile(anon_vals, 50) or 0.0, 2),
            "anon_p95_mib": round(percentile(anon_vals, 95) or 0.0, 2),
            "file_median_mib": round(percentile(file_vals, 50) or 0.0, 2),
            "kernel_median_mib": round(percentile(kernel_vals, 50) or 0.0, 2),
            "memory_peak_mib": round(max(peak_vals), 2),
            "cpu_mean_pct": round(statistics.mean(cpu_vals), 2) if cpu_vals else None,
            "cpu_p95_pct": round(percentile(cpu_vals, 95) or 0.0, 2) if cpu_vals else None,
            "threads_max": max(thread_vals) if thread_vals else None,
            "oom": oom_events,
            "oom_kill": oom_kills,
        }
    return {
        "sample_count": len(samples),
        "total_working_set_median_mib": round(percentile(totals, 50) or 0.0, 2),
        "total_working_set_p95_mib": round(percentile(totals, 95) or 0.0, 2),
        "total_anon_median_mib": round(percentile(total_anons, 50) or 0.0, 2),
        "services": per_service,
    }


def _detect_overview_mode(client: BenchHttpClient, requested_mode: str) -> str:
    if requested_mode in {"legacy", "overview"}:
        return requested_mode
    status, _ = client.request_json(
        "GET",
        "/api/gpu/overview",
        route_key="GET /api/gpu/overview (probe)",
        count_items=False,
        phase="probe",
    )
    return "overview" if status == 200 else "legacy"


def _run_daily_initial_tour(
    client: BenchHttpClient,
    sampler: MetricsSampler,
    *,
    api_mode: str,
) -> dict[str, Any]:
    """Execute §6.1 fixed daily tour + prompt library 3-path warmup and measure Δanon."""
    client.set_phase("daily_warmup")
    sampler.set_phase("daily", "tour")

    sample_job_id: str | None = None
    sample_inst_id: str | None = None

    # 1) Monitoring page & history page 2
    if api_mode == "overview":
        client.request_json("GET", "/api/gpu/overview")
        client.request_json("GET", "/api/gpu/overview/usage")
        client.request_json("GET", "/api/gpu/accounts")
        client.request_json("GET", "/api/gpu/recovery/status", count_items=False)
        _, jobs_p1 = client.request_json(
            "GET", "/api/gpu/history/jobs?limit=20", route_key="GET /api/gpu/history/jobs"
        )
        if isinstance(jobs_p1, dict) and isinstance(jobs_p1.get("data"), dict):
            items = jobs_p1["data"].get("items") or []
            if items:
                sample_job_id = items[0].get("id") or items[0].get("job_id")
            cur = jobs_p1["data"].get("next_cursor")
            if cur:
                client.request_json(
                    "GET",
                    f"/api/gpu/history/jobs?limit=20&cursor={urllib.parse.quote(str(cur), safe='')}",
                    route_key="GET /api/gpu/history/jobs (page2)",
                )
        _, inst_p1 = client.request_json(
            "GET", "/api/gpu/history/instances?limit=20", route_key="GET /api/gpu/history/instances"
        )
        if isinstance(inst_p1, dict) and isinstance(inst_p1.get("data"), dict):
            items = inst_p1["data"].get("items") or []
            if items:
                sample_inst_id = items[0].get("id") or items[0].get("instance_id")
            cur = inst_p1["data"].get("next_cursor")
            if cur:
                client.request_json(
                    "GET",
                    f"/api/gpu/history/instances?limit=20&cursor={urllib.parse.quote(str(cur), safe='')}",
                    route_key="GET /api/gpu/history/instances (page2)",
                )
    else:
        _, jobs_resp = client.request_json("GET", "/api/gpu/jobs")
        if isinstance(jobs_resp, dict) and isinstance(jobs_resp.get("data"), list) and jobs_resp["data"]:
            idx = min(22, len(jobs_resp["data"]) - 1)
            sample_job_id = jobs_resp["data"][idx].get("id")
        _, inst_resp = client.request_json("GET", "/api/gpu/instances")
        if isinstance(inst_resp, dict) and isinstance(inst_resp.get("data"), list) and inst_resp["data"]:
            idx = min(22, len(inst_resp["data"]) - 1)
            sample_inst_id = inst_resp["data"][idx].get("id") or inst_resp["data"][idx].get("instance_id")
        client.request_json("GET", "/api/gpu/accounts")
        client.request_json("GET", "/api/gpu/usage", count_items=False)
        client.request_json("GET", "/api/gpu/recovery/status", count_items=False)

    # 2) Native ComfyUI status page
    client.request_json("GET", "/api/gpu/native/status", count_items=False)

    # 3) Job & Instance details
    if sample_job_id:
        client.request_json("GET", f"/api/gpu/jobs/{sample_job_id}", route_key="GET /api/gpu/jobs/{id}", count_items=False)
        client.request_json(
            "GET", f"/api/gpu/jobs/{sample_job_id}/events", route_key="GET /api/gpu/jobs/{id}/events"
        )
    if sample_inst_id:
        client.request_json(
            "GET",
            f"/api/gpu/instances/{sample_inst_id}",
            route_key="GET /api/gpu/instances/{id}",
            count_items=False,
        )

    # 4) Prompt library 3-path warmup (capture pre/post API anon memory)
    pre_snap = sampler.sample_once_now()
    pre_api_anon = pre_snap["services"].get("api", {}).get("anon_mib")

    client.request_json(
        "POST",
        "/api/prompt-library/translate",
        route_key="POST /api/prompt-library/translate",
        body={"tags": list(_WARMUP_TRANSLATE_TAGS)},
    )
    for q_obj in _WARMUP_SUGGEST_QUERIES:
        client.request_json(
            "POST",
            "/api/prompt-library/suggest",
            route_key="POST /api/prompt-library/suggest",
            body=q_obj,
        )
    for zh_q in _WARMUP_ZH_QUERIES:
        client.request_json(
            "GET",
            f"/api/prompt-library/danbooru/autocomplete?q={urllib.parse.quote(zh_q)}&limit=10",
            route_key="GET /api/prompt-library/danbooru/autocomplete (zh)",
        )

    time.sleep(1.0)
    post_snap = sampler.sample_once_now()
    post_api_anon = post_snap["services"].get("api", {}).get("anon_mib")
    delta_anon = (
        round(post_api_anon - pre_api_anon, 2)
        if pre_api_anon is not None and post_api_anon is not None
        else None
    )

    return {
        "sample_job_id": sample_job_id,
        "sample_inst_id": sample_inst_id,
        "pre_warmup_api_anon_mib": pre_api_anon,
        "post_warmup_api_anon_mib": post_api_anon,
        "prompt_warmup_delta_anon_mib": delta_anon,
    }


def _poll_loop_for_duration(
    client: BenchHttpClient,
    *,
    duration_seconds: float,
    api_mode: str,
    sample_job_id: str | None,
    sample_inst_id: str | None,
    phase_name: str,
) -> None:
    """Maintain realistic App.tsx polling cadence (4s jobs, 5s resources, 10s usage, 15s native, 30s prompt)."""
    client.set_phase(phase_name)
    start = time.monotonic()
    end = start + duration_seconds
    next_jobs = start
    next_res = start + 1.0
    next_usage = start + 2.0
    next_native = start + 3.0
    next_prompt = start + 10.0
    prompt_idx = 0

    while True:
        now = time.monotonic()
        if now >= end:
            break
        if now >= next_jobs:
            if api_mode == "overview":
                client.request_json("GET", "/api/gpu/overview")
            else:
                client.request_json("GET", "/api/gpu/jobs")
            next_jobs = now + 4.0
        if now >= next_res:
            if api_mode == "overview":
                client.request_json("GET", "/api/gpu/accounts")
                client.request_json("GET", "/api/gpu/recovery/status", count_items=False)
            else:
                client.request_json("GET", "/api/gpu/accounts")
                client.request_json("GET", "/api/gpu/instances")
                client.request_json("GET", "/api/gpu/recovery/status", count_items=False)
            next_res = now + 5.0
        if now >= next_usage:
            if api_mode == "overview":
                client.request_json("GET", "/api/gpu/overview/usage", count_items=False)
            else:
                client.request_json("GET", "/api/gpu/usage", count_items=False)
            next_usage = now + 10.0
        if now >= next_native:
            client.request_json("GET", "/api/gpu/native/status", count_items=False)
            next_native = now + 15.0
        if now >= next_prompt:
            q_obj = _WARMUP_SUGGEST_QUERIES[prompt_idx % len(_WARMUP_SUGGEST_QUERIES)]
            client.request_json("POST", "/api/prompt-library/suggest", body=q_obj)
            client.request_json(
                "POST",
                "/api/prompt-library/translate",
                body={"tags": list(_WARMUP_TRANSLATE_TAGS[:60])},
            )
            if sample_job_id and prompt_idx % 2 == 0:
                client.request_json(
                    "GET",
                    f"/api/gpu/jobs/{sample_job_id}",
                    route_key="GET /api/gpu/jobs/{id}",
                    count_items=False,
                )
            elif sample_inst_id:
                client.request_json(
                    "GET",
                    f"/api/gpu/instances/{sample_inst_id}",
                    route_key="GET /api/gpu/instances/{id}",
                    count_items=False,
                )
            prompt_idx += 1
            next_prompt = now + 30.0
        wake = min(next_jobs, next_res, next_usage, next_native, next_prompt, end)
        sleep_s = wake - time.monotonic()
        if sleep_s > 0.05:
            time.sleep(min(0.5, sleep_s))


def _run_large_file_peak_suite(client: BenchHttpClient, sampler: MetricsSampler) -> dict[str, Any]:
    """Exercise large PNG upload/thumb/strip, large MP4 upload/download, and chunked ZIP transfer+cancel."""
    sampler.set_phase("peak", "large_files")
    client.set_phase("peak_large_files")
    pre = sampler.sample_once_now()
    ops: dict[str, Any] = {}

    # 1) Large PNG upload + thumbnail + metadata strip + delete
    png_bytes = _make_synthetic_png(1600, 1600)
    st_up, resp_up = client.upload_multipart(
        "/api/assets",
        route_key="POST /api/assets (large_png)",
        filename="bench_large.png",
        content=png_bytes,
        mime="image/png",
    )
    png_id = (resp_up or {}).get("data", {}).get("id") if isinstance(resp_up, dict) else None
    ops["large_png_bytes"] = len(png_bytes)
    ops["large_png_upload_status"] = st_up
    if png_id:
        client.request_raw(
            "GET",
            f"/api/assets/{png_id}/thumbnail",
            route_key="GET /api/assets/{id}/thumbnail",
        )
        client.request_raw(
            "GET",
            f"/api/assets/{png_id}/preview?strip_metadata=true",
            route_key="GET /api/assets/{id}/preview?strip_metadata=true",
        )
        client.request_json(
            "DELETE",
            f"/api/assets/{png_id}",
            route_key="DELETE /api/assets/{id}",
            count_items=False,
        )

    # 2) Large MP4 video upload + download + delete
    mp4_bytes = _make_synthetic_mp4(12 * 1024 * 1024)
    st_vid, resp_vid = client.upload_multipart(
        "/api/assets",
        route_key="POST /api/assets (large_mp4)",
        filename="bench_large.mp4",
        content=mp4_bytes,
        mime="video/mp4",
    )
    vid_id = (resp_vid or {}).get("data", {}).get("id") if isinstance(resp_vid, dict) else None
    ops["large_mp4_bytes"] = len(mp4_bytes)
    ops["large_mp4_upload_status"] = st_vid
    if vid_id:
        client.request_raw(
            "GET",
            f"/api/assets/{vid_id}/download",
            route_key="GET /api/assets/{id}/download (mp4)",
        )
        client.request_json(
            "DELETE",
            f"/api/assets/{vid_id}",
            route_key="DELETE /api/assets/{id}",
            count_items=False,
        )

    # 3) Chunked ZIP dataset transfer + cancel (exercises chunked upload & abort cleanup)
    st_ds, resp_ds = client.request_json(
        "POST",
        "/api/gpu/train/datasets",
        route_key="POST /api/gpu/train/datasets",
        body={"name": f"bench-chunk-ds-{secrets.token_hex(4)}", "description": "synthetic benchmark"},
        count_items=False,
    )
    ds_id = (resp_ds or {}).get("data", {}).get("id") if isinstance(resp_ds, dict) else None
    ops["chunked_transfer_dataset_status"] = st_ds
    if ds_id:
        chunk_bytes = b"PK\x03\x04" + (b"\x55" * (4 * 1024 * 1024 - 4))
        chunk_sha = hashlib.sha256(chunk_bytes).hexdigest()
        total_bytes = len(chunk_bytes) * 2
        st_init, resp_init = client.request_json(
            "POST",
            f"/api/gpu/train/datasets/{ds_id}/import/zip/init",
            route_key="POST /api/gpu/train/datasets/{id}/import/zip/init",
            body={
                "filename": "bench_chunks.zip",
                "total_bytes": total_bytes,
                "chunk_size_bytes": len(chunk_bytes),
                "inherit_prompt": False,
            },
            extra_headers={"Idempotency-Key": f"bench-zip-{secrets.token_hex(8)}"},
            count_items=False,
        )
        imp_id = (resp_init or {}).get("data", {}).get("id") if isinstance(resp_init, dict) else None
        ops["chunked_init_status"] = st_init
        if imp_id:
            st_c0, _ = client.request_raw(
                "PUT",
                f"/api/gpu/train/datasets/{ds_id}/import/zip/{imp_id}/chunks/0",
                route_key="PUT /api/gpu/train/datasets/{id}/import/zip/{imp}/chunks/{idx}",
                data=chunk_bytes,
                content_type="application/octet-stream",
                extra_headers={
                    "X-Chunk-Offset": "0",
                    "X-Chunk-Size": str(len(chunk_bytes)),
                    "X-Chunk-Sha256": chunk_sha,
                },
            )
            st_c1, _ = client.request_raw(
                "PUT",
                f"/api/gpu/train/datasets/{ds_id}/import/zip/{imp_id}/chunks/1",
                route_key="PUT /api/gpu/train/datasets/{id}/import/zip/{imp}/chunks/{idx}",
                data=chunk_bytes,
                content_type="application/octet-stream",
                extra_headers={
                    "X-Chunk-Offset": str(len(chunk_bytes)),
                    "X-Chunk-Size": str(len(chunk_bytes)),
                    "X-Chunk-Sha256": chunk_sha,
                },
            )
            st_cancel, _ = client.request_json(
                "DELETE",
                f"/api/gpu/train/datasets/{ds_id}/imports/{imp_id}",
                route_key="DELETE /api/gpu/train/datasets/{id}/imports/{imp} (cancel)",
                count_items=False,
            )
            ops["chunked_chunk_statuses"] = [st_c0, st_c1]
            ops["chunked_cancel_status"] = st_cancel
        client.request_json(
            "DELETE",
            f"/api/gpu/train/datasets/{ds_id}",
            route_key="DELETE /api/gpu/train/datasets/{id}",
            count_items=False,
        )

    post = sampler.sample_once_now()
    ops["api_anon_before_mib"] = pre["services"].get("api", {}).get("anon_mib")
    ops["api_anon_after_mib"] = post["services"].get("api", {}).get("anon_mib")
    ops["api_peak_mib"] = post["services"].get("api", {}).get("peak_mib")
    return ops


def _run_concurrent_peak_phase(
    client: BenchHttpClient,
    sampler: MetricsSampler,
    *,
    peak_seconds: float,
    cooldown_seconds: float,
    api_mode: str,
) -> dict[str, Any]:
    """Phase 3: 6 concurrent clients polling/translating/searching + large file/chunked ops + idle cooldown."""
    sampler.set_phase("peak", "concurrent_6")
    client.set_phase("peak_concurrent")
    stop_at = time.monotonic() + peak_seconds

    def _worker(worker_id: int) -> None:
        step = 0
        while time.monotonic() < stop_at:
            if api_mode == "overview":
                client.request_json("GET", "/api/gpu/overview")
                if step % 2 == 0:
                    client.request_json("GET", "/api/gpu/overview/usage", count_items=False)
            else:
                client.request_json("GET", "/api/gpu/jobs")
                if step % 2 == 0:
                    client.request_json("GET", "/api/gpu/instances")
                if step % 3 == 0:
                    client.request_json("GET", "/api/gpu/usage", count_items=False)
            q_obj = _WARMUP_SUGGEST_QUERIES[(worker_id + step) % len(_WARMUP_SUGGEST_QUERIES)]
            client.request_json("POST", "/api/prompt-library/suggest", body=q_obj)
            client.request_json(
                "POST",
                "/api/prompt-library/translate",
                body={"tags": list(_WARMUP_TRANSLATE_TAGS[:100])},
            )
            zh_q = _WARMUP_ZH_QUERIES[(worker_id + step) % len(_WARMUP_ZH_QUERIES)]
            client.request_json(
                "GET",
                f"/api/prompt-library/danbooru/autocomplete?q={urllib.parse.quote(zh_q)}&limit=10",
                route_key="GET /api/prompt-library/danbooru/autocomplete (zh)",
            )
            if step % 2 == 0:
                client.request_json("GET", "/api/gpu/gallery?q=syn_tok", route_key="GET /api/gpu/gallery")
            step += 1
            time.sleep(0.25)

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_worker, idx) for idx in range(6)]
        for fut in futs:
            fut.result()

    large_ops = _run_large_file_peak_suite(client, sampler)

    sampler.set_phase("peak_cooldown", "idle")
    client.set_phase("peak_cooldown")
    time.sleep(max(1.0, cooldown_seconds))
    return large_ops


def _run_soak_phase(
    client: BenchHttpClient,
    sampler: MetricsSampler,
    *,
    soak_seconds: float,
    api_mode: str,
    sample_job_id: str | None,
    sample_inst_id: str | None,
) -> dict[str, Any]:
    """Phase 4: Long steady-state run in fixed active/idle cycles comparing first vs last full hour."""
    cycle_total = min(3600.0, max(60.0, soak_seconds / 2.0))
    idle_portion = min(900.0, cycle_total * 0.25)
    active_portion = max(10.0, cycle_total - idle_portion)
    deadline = time.monotonic() + soak_seconds
    cycle_idx = 0
    idle_windows: list[dict[str, Any]] = []

    while time.monotonic() < deadline:
        cycle_idx += 1
        rem = deadline - time.monotonic()
        act_s = min(active_portion, rem)
        if act_s > 1.0:
            sampler.set_phase("soak", f"cycle_{cycle_idx}_active")
            _poll_loop_for_duration(
                client,
                duration_seconds=act_s,
                api_mode=api_mode,
                sample_job_id=sample_job_id,
                sample_inst_id=sample_inst_id,
                phase_name="soak",
            )
        rem = deadline - time.monotonic()
        idle_s = min(idle_portion, rem)
        if idle_s > 1.0:
            sub = f"cycle_{cycle_idx}_idle"
            sampler.set_phase("soak", sub)
            t_start = time.time()
            time.sleep(idle_s)
            t_end = time.time()
            win_samples = [
                s for s in sampler.samples if s["phase"] == "soak" and s["subphase"] == sub and t_start <= s["ts"] <= t_end
            ]
            win_sum = summarize_samples(win_samples)
            idle_windows.append({
                "cycle": cycle_idx,
                "total_working_set_median_mib": win_sum.get("total_working_set_median_mib"),
                "sample_count": win_sum.get("sample_count", 0),
            })

    growth_pct: float | None = None
    if len(idle_windows) >= 2:
        first_ws = idle_windows[0].get("total_working_set_median_mib")
        last_ws = idle_windows[-1].get("total_working_set_median_mib")
        if first_ws and last_ws:
            growth_pct = round(((last_ws - first_ws) / first_ws) * 100.0, 2)
    return {"cycles": cycle_idx, "idle_windows": idle_windows, "idle_growth_pct": growth_pct}


def execute_single_run(
    *,
    run_index: int,
    image: str,
    nginx_image: str,
    seed_db: Path,
    output_dir: Path,
    phases: list[str],
    durations: dict[str, int],
    api_mode_req: str,
    api_env: list[str],
    worker_env: list[str],
    cpus: str | None,
) -> dict[str, Any]:
    run_tag = f"r{run_index}-{secrets.token_hex(4)}"
    jsonl_path = output_dir / f"run-{run_index}-samples.jsonl"
    stack = IsolatedBenchStack(
        run_tag=run_tag,
        image=image,
        nginx_image=nginx_image,
        seed_db=seed_db,
        api_env=api_env,
        worker_env=worker_env,
        cpus=cpus,
    )
    sampler: MetricsSampler | None = None
    run_result: dict[str, Any] = {
        "run_index": run_index,
        "run_tag": run_tag,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "image": image,
        "seed_db": str(seed_db),
        "phases": phases,
        "durations": durations,
        "api_env": api_env,
        "worker_env": worker_env,
    }
    try:
        print(f"[run {run_index}] Starting isolated 5-container stack ({run_tag})...", flush=True)
        stack.start()
        run_result["startup_seconds"] = stack.startup_seconds
        print(f"[run {run_index}] Stack healthy in {stack.startup_seconds}s on {stack.base_url}", flush=True)

        sampler = MetricsSampler(stack, interval=float(durations["sample_interval"]), jsonl_path=jsonl_path)
        sampler.start()
        client = BenchHttpClient(stack.base_url, password=stack.password)

        # Phase 1: Cold Start
        if "cold" in phases:
            sampler.set_phase("cold", "idle")
            print(f"[run {run_index}] Phase 1 (cold): waiting {durations['cold_seconds']}s...", flush=True)
            time.sleep(float(durations["cold_seconds"]))
            cold_samples = [s for s in sampler.samples if s["phase"] == "cold"]
            run_result["cold"] = summarize_samples(cold_samples)

        # Login before interactive phases
        api_mode = api_mode_req
        warmup_info: dict[str, Any] = {}
        if any(p in phases for p in ("daily", "peak", "soak")):
            client.login()
            api_mode = _detect_overview_mode(client, api_mode_req)
            run_result["effective_api_mode"] = api_mode

        # Phase 2: Daily Usage
        if "daily" in phases:
            print(
                f"[run {run_index}] Phase 2 (daily, mode={api_mode}): "
                f"{durations['daily_seconds']}s (steady last {durations['steady_window_seconds']}s)...",
                flush=True,
            )
            daily_start_ts = time.time()
            warmup_info = _run_daily_initial_tour(client, sampler, api_mode=api_mode)
            run_result["prompt_warmup"] = warmup_info
            sampler.set_phase("daily", "polling")
            elapsed_tour = time.time() - daily_start_ts
            rem_daily = max(10.0, float(durations["daily_seconds"]) - elapsed_tour)
            _poll_loop_for_duration(
                client,
                duration_seconds=rem_daily,
                api_mode=api_mode,
                sample_job_id=warmup_info.get("sample_job_id"),
                sample_inst_id=warmup_info.get("sample_inst_id"),
                phase_name="daily_steady",
            )
            daily_end_ts = time.time()
            steady_cutoff = daily_end_ts - float(durations["steady_window_seconds"])
            daily_all = [s for s in sampler.samples if s["phase"] == "daily"]
            daily_steady = [s for s in daily_all if s["ts"] >= steady_cutoff]
            run_result["daily_full"] = summarize_samples(daily_all)
            run_result["daily_steady"] = summarize_samples(daily_steady)

        # Phase 3: Concurrent & Peak
        if "peak" in phases:
            print(
                f"[run {run_index}] Phase 3 (peak): {durations['peak_seconds']}s concurrent + "
                f"large files + {durations['cooldown_seconds']}s cooldown...",
                flush=True,
            )
            large_ops = _run_concurrent_peak_phase(
                client,
                sampler,
                peak_seconds=float(durations["peak_seconds"]),
                cooldown_seconds=float(durations["cooldown_seconds"]),
                api_mode=api_mode,
            )
            peak_samples = [s for s in sampler.samples if s["phase"] == "peak"]
            cooldown_samples = [s for s in sampler.samples if s["phase"] == "peak_cooldown"]
            run_result["peak"] = summarize_samples(peak_samples)
            run_result["peak_large_files"] = large_ops
            run_result["peak_cooldown"] = summarize_samples(cooldown_samples)

        # Phase 4: Long Soak
        if "soak" in phases:
            print(f"[run {run_index}] Phase 4 (soak): {durations['soak_seconds']}s...", flush=True)
            soak_info = _run_soak_phase(
                client,
                sampler,
                soak_seconds=float(durations["soak_seconds"]),
                api_mode=api_mode,
                sample_job_id=warmup_info.get("sample_job_id"),
                sample_inst_id=warmup_info.get("sample_inst_id"),
            )
            soak_samples = [s for s in sampler.samples if s["phase"] == "soak"]
            run_result["soak"] = {**summarize_samples(soak_samples), **soak_info}

        # Stop sampling BEFORE running smaps_rollup docker exec & tick probe so peaks stay clean
        sampler.stop()
        run_result["routes"] = client.export_phase_stats()
        run_result["container_health"] = stack.snapshot_restarts_and_smaps()
        run_result["background_ticks"] = stack.probe_background_ticks()
        run_result["finished_at"] = datetime.now(timezone.utc).isoformat()
        print(
            f"[run {run_index}] Completed. Daily steady total working set median="
            f"{run_result.get('daily_steady', {}).get('total_working_set_median_mib')} MiB",
            flush=True,
        )
        return run_result
    finally:
        if sampler is not None:
            sampler.stop()
        stack.stop_and_cleanup()


def aggregate_runs(runs: list[dict[str, Any]], *, label: str) -> dict[str, Any]:
    """Aggregate multiple runs into median-of-runs summary matching §4.2 table semantics."""
    def _med(vals: list[float | None]) -> float | None:
        clean = [v for v in vals if v is not None]
        return round(statistics.median(clean), 2) if clean else None

    steady_totals = [r.get("daily_steady", {}).get("total_working_set_median_mib") for r in runs]
    cold_totals = [r.get("cold", {}).get("total_working_set_median_mib") for r in runs]
    warmup_deltas = [r.get("prompt_warmup", {}).get("prompt_warmup_delta_anon_mib") for r in runs]

    svc_summary: dict[str, Any] = {}
    for svc in SERVICES:
        steady_ws = [
            r.get("daily_steady", {}).get("services", {}).get(svc, {}).get("working_set_median_mib")
            for r in runs
        ]
        steady_anon = [
            r.get("daily_steady", {}).get("services", {}).get(svc, {}).get("anon_median_mib")
            for r in runs
        ]
        peaks = [
            r.get("daily_steady", {}).get("services", {}).get(svc, {}).get("memory_peak_mib")
            for r in runs
        ]
        cold_ws = [
            r.get("cold", {}).get("services", {}).get(svc, {}).get("working_set_median_mib")
            for r in runs
        ]
        oom_kills = sum(
            max(
                int(r.get("daily_steady", {}).get("services", {}).get(svc, {}).get("oom_kill", 0)),
                1 if r.get("container_health", {}).get(svc, {}).get("oom_killed") else 0,
            )
            for r in runs
        )
        exited_runs = sum(
            1
            for r in runs
            if r.get("container_health", {}).get(svc, {}).get("running") is False
        )
        restarts = sum(
            int(r.get("container_health", {}).get(svc, {}).get("restart_count", 0))
            for r in runs
        )
        svc_summary[svc] = {
            "cold_ws_median_mib": _med(cold_ws),
            "steady_ws_median_mib": _med(steady_ws),
            "steady_anon_median_mib": _med(steady_anon),
            "peak_median_mib": _med(peaks),
            "peak_max_mib": round(max(p for p in peaks if p is not None), 2) if any(p is not None for p in peaks) else None,
            "oom_kills_total": oom_kills,
            "exited_runs_total": exited_runs,
            "restarts_total": restarts,
        }

    # Aggregate core API route P95s across runs (from daily_steady phase)
    route_p95s: dict[str, list[float]] = defaultdict(list)
    route_decoded: dict[str, list[float]] = defaultdict(list)
    route_bytes: dict[str, list[float]] = defaultdict(list)
    route_errors = 0
    for r in runs:
        steady_routes = r.get("routes", {}).get("daily_steady", {})
        for route_name, info in steady_routes.items():
            route_p95s[route_name].append(float(info.get("p95_ms", 0.0)))
            if info.get("avg_decoded_items") is not None:
                route_decoded[route_name].append(float(info["avg_decoded_items"]))
            route_bytes[route_name].append(float(info.get("avg_response_bytes", 0.0)))
            route_errors += int(info.get("errors", 0))

    routes_agg = {
        route: {
            "p95_ms_median": round(statistics.median(p95s), 2),
            "avg_response_bytes_median": round(statistics.median(route_bytes[route]), 1),
            "avg_decoded_items_median": round(statistics.median(route_decoded[route]), 1)
            if route_decoded.get(route)
            else None,
        }
        for route, p95s in sorted(route_p95s.items())
    }

    # Spread (max - min) across runs for reproducibility check
    clean_totals = [v for v in steady_totals if v is not None]
    spread_mib = round(max(clean_totals) - min(clean_totals), 2) if len(clean_totals) >= 2 else 0.0
    spread_pct = (
        round((spread_mib / statistics.median(clean_totals)) * 100.0, 2)
        if len(clean_totals) >= 2 and statistics.median(clean_totals) > 0
        else 0.0
    )

    return {
        "label": label,
        "run_count": len(runs),
        "cold_total_working_set_median_mib": _med(cold_totals),
        "steady_total_working_set_median_mib": _med(steady_totals),
        "steady_total_working_set_runs_mib": clean_totals,
        "steady_spread_mib": spread_mib,
        "steady_spread_pct": spread_pct,
        "prompt_warmup_delta_anon_median_mib": _med(warmup_deltas),
        "services": svc_summary,
        "daily_steady_routes": routes_agg,
        "daily_steady_route_errors_total": route_errors,
    }


def render_markdown_report(summary: dict[str, Any]) -> str:
    agg = summary["aggregate"]
    svcs = agg["services"]

    def _fmt_svc(name: str, with_peak: bool = True) -> str:
        s = svcs.get(name, {})
        if s.get("oom_kills_total", 0) > 0:
            return "OOM"
        if s.get("exited_runs_total", 0) > 0 and s.get("steady_ws_median_mib") is None:
            return "EXITED"
        ws = s.get("steady_ws_median_mib")
        pk = s.get("peak_median_mib")
        if ws is None:
            return "—"
        if with_peak and pk is not None:
            return f"{ws:.1f} ({pk:.1f})"
        return f"{ws:.1f}"

    # Pick representative core API P95 (GET /api/gpu/jobs or GET /api/gpu/overview)
    routes = agg.get("daily_steady_routes", {})
    core_p95_parts = []
    for key, short in (
        ("GET /api/gpu/jobs", "jobs"),
        ("GET /api/gpu/overview", "overview"),
        ("GET /api/gpu/instances", "inst"),
        ("GET /api/gpu/usage", "usage"),
        ("GET /api/gpu/overview/usage", "ov-usage"),
        ("POST /api/prompt-library/suggest", "suggest"),
    ):
        if key in routes:
            core_p95_parts.append(f"{short} {routes[key]['p95_ms_median']:.1f}ms")
    core_p95_str = " / ".join(core_p95_parts[:3]) if core_p95_parts else "—"

    delta_anon = agg.get("prompt_warmup_delta_anon_median_mib")
    delta_anon_str = f"+{delta_anon:.1f}" if delta_anon is not None else "—"
    any_oom = any(svcs.get(svc, {}).get("oom_kills_total", 0) > 0 for svc in SERVICES)
    total_ws = agg.get("steady_total_working_set_median_mib")
    if any_oom:
        total_ws_str = "**OOM**"
    else:
        total_ws_str = f"**{total_ws:.1f}**" if total_ws is not None else "—"

    lines = [
        f"# Control-Plane Memory Benchmark Report — {agg['label']}",
        "",
        f"- Generated: {summary['generated_at']}",
        f"- Image: `{summary['image']}`",
        f"- Dataset: `{summary['seed_db']}`",
        f"- Runs: {agg['run_count']} (steady working set per run: {agg['steady_total_working_set_runs_mib']} MiB; "
        f"spread: {agg['steady_spread_mib']} MiB / {agg['steady_spread_pct']}%)",
        f"- Phases & Durations: `{summary['phases']}` / `{summary['durations']}`",
        "",
        "## Section 4.2 Summary Row",
        "",
        "| 批次 / 版本 | `api` 稳态 (peak) | `worker` 稳态 (peak) | `model-worker` 稳态 (peak) | `watchdog` 稳态 (peak) | `nginx` 稳态 | **全项目稳态中位数** | 词库预热 Δanon | 核心接口 P95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **{agg['label']}** | {_fmt_svc('api')} | {_fmt_svc('worker')} | {_fmt_svc('model-worker')} | "
        f"{_fmt_svc('watchdog')} | {_fmt_svc('nginx', with_peak=False)} | {total_ws_str} | {delta_anon_str} | {core_p95_str} |",
        "",
        "## Route Latency & Payload Summary (daily_steady)",
        "",
        "| Route | P95 (ms) | Avg Response Bytes | Avg Decoded Items |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for route, info in routes.items():
        dec = str(info["avg_decoded_items_median"]) if info["avg_decoded_items_median"] is not None else "—"
        lines.append(f"| `{route}` | {info['p95_ms_median']:.2f} | {info['avg_response_bytes_median']:.0f} | {dec} |")

    if summary["runs"] and summary["runs"][0].get("background_ticks"):
        lines.extend([
            "",
            "## Background Tick Probe (Run 1 median ms)",
            "",
            "| Tick | Median (ms) |",
            "| :--- | ---: |",
        ])
        for name, tinfo in summary["runs"][0]["background_ticks"].items():
            if isinstance(tinfo, dict) and "median_ms" in tinfo:
                lines.append(f"| `{name}` | {tinfo['median_ms']:.2f} |")
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run isolated Docker control-plane memory benchmark.")
    parser.add_argument("--image", required=True, help="Studio Docker image tag to benchmark.")
    parser.add_argument("--nginx-image", default="nginx:1.27-alpine", help="Nginx proxy image (default: nginx:1.27-alpine).")
    parser.add_argument("--db", type=Path, required=True, help="Path to seeded SQLite database (e.g. studio-1x.db).")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for JSON/Markdown reports and JSONL samples.")
    parser.add_argument("--label", default="Batch 0 (baseline)", help="Human-readable label for reports.")
    parser.add_argument("--runs", type=int, default=3, help="Number of fresh-container runs (default: 3).")
    parser.add_argument(
        "--phases",
        default="cold,daily",
        help="Comma-separated phases to run: cold,daily,peak,soak (default: cold,daily).",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(PROFILES.keys()),
        default="standard",
        help="Duration preset: standard (spec 10m/30m), calibrated (90s/240s), quick (20s/45s).",
    )
    parser.add_argument("--cold-seconds", type=int, default=None)
    parser.add_argument("--daily-seconds", type=int, default=None)
    parser.add_argument("--steady-window-seconds", type=int, default=None)
    parser.add_argument("--peak-seconds", type=int, default=None)
    parser.add_argument("--cooldown-seconds", type=int, default=None)
    parser.add_argument("--soak-seconds", type=int, default=None)
    parser.add_argument("--sample-interval", type=int, default=None)
    parser.add_argument(
        "--api-mode",
        choices=("auto", "legacy", "overview"),
        default="auto",
        help="Polling API mode (auto detects /api/gpu/overview).",
    )
    parser.add_argument("--api-env", action="append", default=[], help="Extra KEY=VAL env for api container (repeatable).")
    parser.add_argument("--worker-env", action="append", default=[], help="Extra KEY=VAL env for worker containers (repeatable).")
    parser.add_argument("--cpus", default=None, help="Optional Docker --cpus limit per Python container.")
    args = parser.parse_args(argv)

    if not args.db.is_file():
        parser.error(f"Seed DB not found: {args.db}")
    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    valid_phases = {"cold", "daily", "peak", "soak"}
    invalid = set(phases) - valid_phases
    if invalid:
        parser.error(f"Invalid phases: {sorted(invalid)}")

    durations = dict(PROFILES[args.profile])
    for key in (
        "cold_seconds",
        "daily_seconds",
        "steady_window_seconds",
        "peak_seconds",
        "cooldown_seconds",
        "soak_seconds",
        "sample_interval",
    ):
        override = getattr(args, key)
        if override is not None:
            durations[key] = override

    args.output_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    for idx in range(1, args.runs + 1):
        runs.append(
            execute_single_run(
                run_index=idx,
                image=args.image,
                nginx_image=args.nginx_image,
                seed_db=args.db,
                output_dir=args.output_dir,
                phases=phases,
                durations=durations,
                api_mode_req=args.api_mode,
                api_env=args.api_env,
                worker_env=args.worker_env,
                cpus=args.cpus,
            )
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "label": args.label,
        "image": args.image,
        "nginx_image": args.nginx_image,
        "seed_db": str(args.db.resolve()),
        "phases": phases,
        "durations": durations,
        "api_env": args.api_env,
        "worker_env": args.worker_env,
        "aggregate": aggregate_runs(runs, label=args.label),
        "runs": runs,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md = render_markdown_report(summary)
    report_path = args.output_dir / "report.md"
    report_path.write_text(report_md, encoding="utf-8")
    print(f"\nWrote {summary_path} and {report_path}\n", flush=True)
    print(report_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
