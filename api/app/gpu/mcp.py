"""Recoverable executor for the official Google Colab MCP endpoint.

The adapter has no in-memory execution registry.  Colab's execution directory
(status.json, meta.json and output files) is the source of truth, so a process
restart or a lost JSON-RPC response cannot cause a second worker launch.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import socket
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

import httpx

from app.security import decrypt_secret

from .google import GoogleService
from .inputs import staged_input_files
from .node_persistence import env_flag
from .runtime_worker import (
    COMFY_SERVICE_ROOT,
    MAX_OUTPUT_BYTES,
    _instance_service_name,
    _service_api_url,
    creation_optimization_flags,
)

log = logging.getLogger("studio.mcp")
MCP_ENDPOINT = "https://colaboratory.googleapis.com/mcp"
_RUNTIME = re.compile(r"^runtimes/[a-zA-Z0-9][a-zA-Z0-9._~-]{0,127}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")


_NETWORK_ATTEMPTS = 3
_INLINE_ARTIFACT_MAX_BYTES = 64 * 1024
_INLINE_ARTIFACT_TOTAL_MAX_BYTES = 256 * 1024
_INPUT_STAGE_CHUNK_BYTES = 180 * 1024
_INPUT_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,79}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_DEFAULT_CHUNK_BYTES = 1024 * 1024
_TUNNEL_CHUNK_BYTES = 4 * 1024 * 1024
_MAX_CHUNK_BYTES = 8 * 1024 * 1024


def _prefer_ipv4_direct() -> bool:
    """Use IPv4 directly for Colab endpoints when no outbound proxy is configured.

    Avoids dual-stack read/open stalls observed on IPv4-only Docker bridges.
    """
    if os.getenv("COLAB_TUNNEL_FORCE_IPV4", "1").strip().lower() in {"0", "false", "off", "no"}:
        return False
    return not any(
        os.getenv(k) for k in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy")
    )


def _make_colab_http_client(timeout: float) -> httpx.Client:
    http_timeout = httpx.Timeout(timeout, connect=min(8.0, timeout))
    if _prefer_ipv4_direct():
        try:
            return httpx.Client(
                timeout=http_timeout,
                follow_redirects=False,
                transport=httpx.HTTPTransport(local_address="0.0.0.0"),
            )
        except OSError:
            pass
    return httpx.Client(timeout=http_timeout, follow_redirects=False)


def _connect_ipv4_socket(ws_url: str, timeout: float) -> socket.socket | None:
    if not _prefer_ipv4_direct():
        return None
    parsed = urlsplit(ws_url)
    host = parsed.hostname
    if not host:
        return None
    port = parsed.port or (443 if parsed.scheme == "wss" else 80)
    try:
        infos = socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return None
    last_err: OSError | None = None
    for af, socktype, proto, _, sa in infos:
        sock = socket.socket(af, socktype, proto)
        try:
            sock.settimeout(timeout)
            sock.connect(sa)
            return sock
        except OSError as exc:
            last_err = exc
            sock.close()
    if last_err is not None:
        raise last_err
    return None


class MCPError(RuntimeError):
    """Safe Colab MCP adapter failure; upstream bodies are never exposed."""


class MCPTransient(MCPError):
    """Colab answered "unavailable"; every call made here is idempotent, so it is retried."""


class MCPStartAborted(MCPError):
    """The scheduler withdrew permission to upload input or start the worker."""


_TRANSIENT = re.compile(r"unavailable|\b503\b|deadline|timed? ?out|temporar", re.I)
_SECRET = re.compile(r"(ya29\.[\w.-]+|Bearer\s+\S+|[A-Za-z0-9_-]{40,})")


def _error_detail(result: dict) -> str:
    """Secret-redacted, truncated reason from a failed tool result; goes to the backend log only."""
    parts = [result.get("executionError")]
    parts += [c.get("text") for c in result.get("content", []) if isinstance(c, dict)]
    text = " ".join(p if isinstance(p, str) else json.dumps(p) for p in parts if p)
    return _SECRET.sub("***", text).strip()[:300]


def _uuid4(value: str) -> str:
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError, TypeError) as exc:
        raise MCPError("execution_id必须是UUID4") from exc
    if parsed.version != 4:
        raise MCPError("execution_id必须是UUID4")
    return str(parsed)


def _b64_json(value: Any) -> str:
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return base64.b64encode(raw).decode("ascii")


def build_stage_input_chunk_code(
    execution_id: str,
    filename: str,
    offset: int,
    total_size: int,
    expected_sha256: str,
    chunk_b64: str,
    *,
    is_final: bool,
) -> str:
    """Return fixed trusted code that writes one chunk of a staged input image on Colab."""
    execution_id = _uuid4(execution_id)
    if not isinstance(filename, str) or not _INPUT_NAME.fullmatch(filename):
        raise MCPError("待上传输入文件名无效")
    if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
        raise MCPError("输入分块偏移无效")
    if isinstance(total_size, bool) or not isinstance(total_size, int) or total_size <= 0:
        raise MCPError("输入文件大小无效")
    sha_norm = str(expected_sha256 or "").lower()
    if not _SHA256_RE.fullmatch(sha_norm):
        raise MCPError("输入文件校验和无效")
    return f"""# Colab GPU Studio fixed trusted input chunk writer.
import base64 as _b64, hashlib as _hl, json as _json, os as _os
from pathlib import Path as _Path
_root = _Path("/content/ai-studio") / {execution_id!r} / "staged_inputs"
_root.mkdir(mode=0o700, parents=True, exist_ok=True)
_final = _root / {filename!r}
_part = _root / ({filename!r} + ".partial")
_expected_size = {total_size!r}
_expected_sha = {sha_norm!r}
_offset = {offset!r}
_already = False
if _final.is_file() and not _final.is_symlink() and _final.stat().st_size == _expected_size:
    with _final.open("rb") as _fh:
        if _hl.file_digest(_fh, "sha256").hexdigest() == _expected_sha:
            _already = True
if _already:
    print(_json.dumps({{"ok": True, "already_staged": True}}))
else:
    _chunk = _b64.b64decode({chunk_b64!r})
    if _offset == 0:
        _mode = "wb"
    else:
        if not _part.is_file() or _part.is_symlink():
            raise RuntimeError("staged input partial missing")
        _mode = "r+b"
    with _part.open(_mode) as _fh:
        _fh.seek(_offset)
        _fh.write(_chunk)
    _written = _offset + len(_chunk)
    if {bool(is_final)!r}:
        if _part.stat().st_size != _expected_size:
            raise RuntimeError("staged input size mismatch")
        with _part.open("rb") as _fh:
            _actual_sha = _hl.file_digest(_fh, "sha256").hexdigest()
        if _actual_sha != _expected_sha:
            _part.unlink(missing_ok=True)
            raise RuntimeError("staged input sha256 mismatch")
        _os.replace(_part, _final)
        print(_json.dumps({{"ok": True, "done": True, "size": _expected_size}}))
    else:
        print(_json.dumps({{"ok": True, "written": _written}}))
"""


def build_bootstrap_code(execution_id: str, payload: dict, worker_source: str | None = None) -> str:
    """Return the one trusted code string accepted by ``execute_code``.

    Caller data is transported as base64 JSON, never interpolated as Python.
    The worker source is the checked-in runtime_worker.py, not user supplied
    code.  The O_EXCL lock and marker make repeated starts harmless.
    """
    execution_id = _uuid4(execution_id)
    if not isinstance(payload, dict):
        raise MCPError("worker payload必须是对象")
    if worker_source is None:
        worker_source = Path(__file__).with_name("runtime_worker.py").read_text(encoding="utf-8")
    if not isinstance(worker_source, str) or not worker_source:
        raise MCPError("trusted worker source is unavailable")
    is_native = bool((payload.get("snapshot") or {}).get("native_comfy"))
    lean_bootstrap = env_flag("CREATION_FAST_CONTROL_PLANE", True)
    extra_modules: dict[str, str] = {
        "reverse_vm.py": base64.b64encode(Path(__file__).with_name("reverse_vm.py").read_bytes()).decode("ascii"),
    }
    if is_native or not lean_bootstrap:
        extra_modules["node_persistence.py"] = base64.b64encode(
            Path(__file__).with_name("node_persistence.py").read_bytes()
        ).decode("ascii")
        extra_modules["native_runtime.py"] = base64.b64encode(
            Path(__file__).with_name("native_runtime.py").read_bytes()
        ).decode("ascii")
    if (payload.get("native_secrets") or {}).get("model_storage_mode") == "local":
        for name in ("native_models.py", "model_dependencies.py", "model_sources.py"):
            extra_modules[name] = base64.b64encode(
                Path(__file__).with_name(name).read_bytes()
            ).decode("ascii")
    _secret_fields = ("drive_cache", "lora_drive_cache", "native_secrets", "source_tokens")
    disk_payload = {k: v for k, v in payload.items() if k not in _secret_fields}
    secrets_payload = {k: payload[k] for k in _secret_fields if k in payload}
    source_b64 = base64.b64encode(worker_source.encode("utf-8")).decode("ascii")
    payload_b64 = _b64_json(disk_payload)
    secrets_b64 = _b64_json(secrets_payload)
    execution_literal = repr(execution_id)
    return f"""# Colab GPU Studio fixed trusted bootstrap; no caller Python is executed.
import base64 as _base64
import json as _json
import os as _os
from pathlib import Path as _Path
import subprocess as _subprocess
import sys as _sys

_execution_id = {execution_literal}
_root = _Path("/content/ai-studio")
_dir = _root / _execution_id
_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
_lock = _dir / ".worker.lock"
_marker = _dir / "marker.json"
_status = _dir / "status.json"
_worker = _dir / "runtime_worker.py"
_payload = _dir / "payload.json"
_log = _dir / "worker.log"
_result = {{"execution_id": _execution_id, "directory": str(_dir), "started": False, "existing": False}}
if _marker.exists():
    _result["existing"] = True
elif _status.exists() or _lock.exists():
    _result["existing"] = True
else:
    try:
        # mode=x maps to an O_EXCL|O_CREAT exclusive lock.
        _lock.open("x").close()
    except FileExistsError:
        _result["existing"] = True
    else:
        for _filename, _content in {extra_modules!r}.items():
            (_dir / _filename).write_bytes(_base64.b64decode(_content))
        _worker.write_bytes(_base64.b64decode({source_b64!r}))
        _payload.touch(mode=0o600)
        _payload.chmod(0o600)
        _payload.write_bytes(_base64.b64decode({payload_b64!r}))
        _marker.write_text(_json.dumps({{"execution_id": _execution_id, "state": "reserved"}}, sort_keys=True), encoding="utf-8")
        _log_handle = _log.open("ab")
        _proc = _subprocess.Popen([_sys.executable, str(_worker), "--secrets-stdin", str(_payload)], cwd=str(_dir),
                                  stdin=_subprocess.PIPE, stdout=_log_handle, stderr=_subprocess.STDOUT,
                                  shell=False, start_new_session=True)
        _log_handle.close()
        _marker.write_text(_json.dumps({{"execution_id": _execution_id, "state": "launched", "pid": _proc.pid}}, sort_keys=True), encoding="utf-8")
        with _proc.stdin:
            _proc.stdin.write(_base64.b64decode({secrets_b64!r}))
        _result.update({{"started": True, "pid": _proc.pid}})
print(_json.dumps(_result, separators=(",", ":")))
"""


def build_teardown_code(execution_id: str, payload: dict, worker_source: str | None = None) -> str:
    """Return fixed trusted teardown code using the same O_EXCL lock + status.json protocol."""
    execution_id = _uuid4(execution_id)
    if not isinstance(payload, dict):
        raise MCPError("teardown payload必须是对象")
    if worker_source is None:
        worker_source = Path(__file__).with_name("runtime_worker.py").read_text(encoding="utf-8")
    if not isinstance(worker_source, str) or not worker_source:
        raise MCPError("trusted worker source is unavailable")
    allowed_fields = (
        "execution_id",
        "execution_dir",
        "from_pool",
        "to_pool",
        "native_bootstrap_failed",
        "clean_native_only",
        "expected_baseline_digest",
        "service_instance_id",
        "allow_mock_gpu",
    )
    clean_payload = {k: payload[k] for k in allowed_fields if k in payload}
    clean_payload["execution_id"] = execution_id
    clean_payload["execution_dir"] = f"/content/ai-studio/{execution_id}"
    source_b64 = base64.b64encode(worker_source.encode("utf-8")).decode("ascii")
    payload_b64 = _b64_json(clean_payload)
    execution_literal = repr(execution_id)
    return f"""# Colab GPU Studio fixed trusted teardown; no caller Python is executed.
import base64 as _base64
import json as _json
from pathlib import Path as _Path
import subprocess as _subprocess
import sys as _sys

_execution_id = {execution_literal}
_root = _Path("/content/ai-studio")
_dir = _root / _execution_id
_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
_lock = _dir / ".worker.lock"
_marker = _dir / "marker.json"
_status = _dir / "status.json"
_worker = _dir / "runtime_worker.py"
_payload = _dir / "payload.json"
_log = _dir / "worker.log"
_result = {{"execution_id": _execution_id, "directory": str(_dir), "started": False, "existing": False}}
if _marker.exists() or _status.exists() or _lock.exists():
    _result["existing"] = True
else:
    try:
        _lock.open("x").close()
    except FileExistsError:
        _result["existing"] = True
    else:
        _worker.write_bytes(_base64.b64decode({source_b64!r}))
        _payload.touch(mode=0o600)
        _payload.chmod(0o600)
        _payload.write_bytes(_base64.b64decode({payload_b64!r}))
        _marker.write_text(_json.dumps({{"execution_id": _execution_id, "state": "reserved", "kind": "teardown"}}, sort_keys=True), encoding="utf-8")
        _log_handle = _log.open("ab")
        _proc = _subprocess.Popen([_sys.executable, str(_worker), "teardown", str(_payload)], cwd=str(_dir),
                                  stdin=_subprocess.DEVNULL, stdout=_log_handle, stderr=_subprocess.STDOUT,
                                  shell=False, start_new_session=True)
        _log_handle.close()
        _marker.write_text(_json.dumps({{"execution_id": _execution_id, "state": "launched", "kind": "teardown", "pid": _proc.pid}}, sort_keys=True), encoding="utf-8")
        _result.update({{"started": True, "pid": _proc.pid}})
print(_json.dumps(_result, separators=(",", ":")))
"""


def _reverse_vm_code(execution_id, expression):
    execution_id = _uuid4(execution_id)
    source = Path(__file__).with_name("reverse_vm.py").read_text(encoding="utf-8")
    return (source + f"\n_root = Path('/content/ai-studio') / {execution_id!r}\n"
            + expression + "\nprint(json.dumps(_result, separators=(',', ':')), flush=True)\n")


def build_reverse_launch_code(execution_id, payload, image_bytes, *, drive_cache=None):
    if not isinstance(image_bytes, bytes) or not 0 < len(image_bytes) <= 20 * 1024 * 1024:
        raise MCPError("反推输入图片无效")
    execution_id = _uuid4(execution_id)
    clean = {key: payload[key] for key in (
        "model_key", "tag_model_key", "output_style", "extra_instruction", "schema_spec", "wd14_params",
        "effective_spec", "borrowed_native", "download_priority",
    ) if key in payload}
    if "download_priority" in clean:
        raw_prio = str(clean["download_priority"] or "").strip().lower()
        clean["download_priority"] = raw_prio if raw_prio in {"drive_first", "external_first"} else "drive_first"
    clean.update(mode="image_reverse", input_path=f"/content/ai-studio/{execution_id}/input.bin")
    files = {
        name: base64.b64encode(Path(__file__).with_name(name).read_bytes()).decode()
        for name in ("reverse_worker.py", "reverse_models.py", "runtime_worker.py")
    }
    return _reverse_vm_code(execution_id, f"""
import base64
try:
    sweep_reverse_inputs(_root.parent)
    _result = reverse_launch(_root, {{k: base64.b64decode(v) for k, v in {files!r}.items()}},
        json.loads(base64.b64decode({_b64_json(clean)!r})),
        base64.b64decode({base64.b64encode(image_bytes).decode()!r}),
        json.loads(base64.b64decode({_b64_json(drive_cache)!r})))
except Exception:
    _result = {{"execution_id": _root.name, "error": "reverse_launch_failed"}}
""")


def build_reverse_cancel_code(execution_id):
    return _reverse_vm_code(execution_id, "_result = reverse_cancel(_root)")


def build_reverse_poll_code(execution_id):
    return _reverse_vm_code(execution_id, """
_status = reverse_probe(_root)
_result = {key: _status[key] for key in (
    "state", "execution_id", "error_code", "error_message", "stage", "timings",
    "stage_started", "process_exited", "marker",
) if key in _status}
_prog = _status.get("stage_progress")
if isinstance(_prog, (int, float)) and not isinstance(_prog, bool) and 0 <= float(_prog) <= 100:
    _result["stage_progress"] = round(float(_prog), 1)
_detail = _status.get("stage_detail")
if isinstance(_detail, str) and _detail.strip():
    _result["stage_detail"] = _detail.strip()[:200]
_reverse = _status.get("reverse_result")
if _reverse is not None:
    if len(json.dumps(_reverse)) > 262144:
        _result.update(state="failed", error_code="reverse_result_oversized")
    elif isinstance(_reverse, dict):
        _result["reverse_result"] = _reverse
_cached = _status.get("cached_reverse_models")
if isinstance(_cached, list):
    _result["cached_reverse_models"] = [v for v in _cached[:64] if isinstance(v, str) and len(v) <= 128]
""")


def build_poll_code(execution_id: str, *, inline_small_artifacts: bool = False, image_reverse: bool = False) -> str:
    """Read execution status and enforce result size bounds."""
    if image_reverse:
        return build_reverse_poll_code(execution_id)
    execution_id = _uuid4(execution_id)
    encoded = base64.b64encode(execution_id.encode()).decode("ascii")
    inline_max = _INLINE_ARTIFACT_MAX_BYTES if inline_small_artifacts else 0
    inline_total_max = _INLINE_ARTIFACT_TOTAL_MAX_BYTES if inline_small_artifacts else 0
    return f"""# Colab GPU Studio fixed read-only recovery probe.
import base64 as _base64
import json as _json
from pathlib import Path as _Path

_execution_id = _base64.b64decode({encoded!r}).decode("ascii")
_dir = _Path("/content/ai-studio") / _execution_id
_status_path = _dir / "status.json"
_meta_path = _dir / "meta.json"
_limit = 100 * 1024 * 1024
_inline_max = {inline_max}
_inline_total_max = {inline_total_max}
_result = {{"execution_id": _execution_id, "state": "running", "outputs": []}}
if not _status_path.exists():
    _result["marker"] = (_dir / "marker.json").exists()
else:
    _status = _json.loads(_status_path.read_text(encoding="utf-8"))
    if isinstance(_status, dict):
        _result.update({{key: _status.get(key) for key in ("state", "error_code", "error_message", "stage", "timings", "stage_started", "updated_at", "gpu_diagnostics", "creation_runtime", "venv_isolated", "vm_baseline_digest", "clean_after_smoke", "cleaned", "teardown_report", "ssh_host_pubkeys") if key in _status}})
        if "ssh_host_pubkeys" in _status and _status.get("execution_id") != _execution_id:
            _result["execution_id"] = _status.get("execution_id") or "unverified"
    if _result.get("state") == "completed" and _meta_path.exists():
        _meta = _json.loads(_meta_path.read_text(encoding="utf-8"))
        _artifacts = _meta.get("artifacts") if isinstance(_meta, dict) else None
        if isinstance(_artifacts, list):
            if len(_artifacts) > 100 or len(_json.dumps(_artifacts)) > 1048576:
                raise ValueError("artifact metadata exceeds limit")
            _result["artifacts"] = _artifacts
            if _inline_max > 0:
                _inline = {{}}
                _inline_total = 0
                _root_res = _dir.resolve()
                for _idx, _a in enumerate(_artifacts):
                    if not isinstance(_a, dict) or "storage" in _a:
                        continue
                    _rel = _a.get("path")
                    _e2ee = _a.get("e2ee") if isinstance(_a.get("e2ee"), dict) else None
                    _sz = _e2ee.get("ciphertext_size") if _e2ee is not None else _a.get("size_bytes")
                    if not isinstance(_rel, str) or type(_sz) is not int or not (0 < _sz <= _inline_max):
                        continue
                    if _inline_total + _sz > _inline_total_max:
                        continue
                    _fp = (_dir / _rel).resolve()
                    if _root_res not in _fp.parents or not _fp.is_file():
                        continue
                    if _fp.stat().st_size != _sz:
                        continue
                    _raw = _fp.read_bytes()
                    if len(_raw) == _sz:
                        _inline[str(_idx)] = _base64.b64encode(_raw).decode("ascii")
                        _inline_total += _sz
                if _inline:
                    _result["inline_artifacts"] = _inline
        _total = 0
        for _item in (_meta.get("outputs", []) if isinstance(_meta, dict) and _artifacts is None else []):
            if not isinstance(_item, dict):
                continue
            _relative = _item.get("path")
            if not isinstance(_relative, str):
                continue
            _file = (_dir / _relative).resolve()
            if _dir.resolve() not in _file.parents or not _file.is_file():
                continue
            _size = _file.stat().st_size
            if _size > _limit or _total + _size > _limit:
                _result = {{"execution_id": _execution_id, "state": "failed", "error_code": "gpu_output_too_large", "error_message": "output exceeds 100MB"}}
                break
            _content = _file.read_bytes()
            _total += len(_content)
            _result.setdefault("outputs", []).append({{**_item, "content": _base64.b64encode(_content).decode("ascii"), "content_encoding": "base64"}})
# A terminal status wins. For older markers without PID retain timeout recovery.
if _result.get('state') in ('running', 'starting', 'reserved'):
    _marker_path = _dir / 'marker.json'
    if _marker_path.is_file():
        _marker_data = _json.loads(_marker_path.read_text())
        _pid = _marker_data.get('pid')
        if type(_pid) is int and _pid > 0:
            import os as _os
            try:
                _os.kill(_pid, 0)
                _proc_stat = _Path('/proc') / str(_pid) / 'stat'
                _dead = _proc_stat.is_file() and _proc_stat.read_text().rsplit(')', 1)[1].split()[0] == 'Z'
            except ProcessLookupError:
                _dead = True
            except PermissionError:
                _dead = False
            if _dead:
                _result.update({{'state':'failed', 'error_code':'gpu_worker_exited',
                    'error_message':'Worker process exited before completion'}})
print(_json.dumps(_result, separators=(",", ":")))
"""


def build_chunk_code(execution_id: str, index: int, offset: int, chunk_bytes: int = _DEFAULT_CHUNK_BYTES) -> str:
    execution_id = _uuid4(execution_id)
    if (
        type(index) is not int
        or not 0 <= index < 100
        or type(offset) is not int
        or not 0 <= offset <= 2 * 1024**3
        or type(chunk_bytes) is not int
        or not 1 <= chunk_bytes <= _MAX_CHUNK_BYTES
    ):
        raise MCPError('invalid chunk request')
    return f"""# Trusted bounded artifact reader; no caller paths.
import base64 as _b
import json as _j
from pathlib import Path as _P
_e = {execution_id!r}
_root = _P('/content/ai-studio') / _e
_meta = _j.loads((_root / 'meta.json').read_text())
if _meta.get('execution_id') != _e:
    raise ValueError('execution mismatch')
_item = _meta['artifacts'][{index}]
_path = (_root / _item['path']).resolve()
if _root.resolve() not in _path.parents or not _path.is_file():
    raise ValueError('artifact path escaped')
with _path.open('rb') as _f:
    _f.seek({offset})
    _chunk = _f.read({chunk_bytes})
print(_j.dumps({{'execution_id': _e, 'offset': {offset}, 'content': _b.b64encode(_chunk).decode()}}))
"""


def build_model_transfer_bootstrap_code(execution_id: str, payload: dict) -> str:
    """Return fixed trusted bootstrap code for Colab CPU model library transfer tasks."""
    execution_id = _uuid4(execution_id)
    if not isinstance(payload, dict):
        raise MCPError("model transfer payload必须是对象")
    worker_b64 = base64.b64encode(Path(__file__).with_name("model_transfer_worker.py").read_bytes()).decode("ascii")
    sources_b64 = base64.b64encode(Path(__file__).with_name("model_sources.py").read_bytes()).decode("ascii")
    payload_b64 = _b64_json({**payload, "execution_id": execution_id})
    execution_literal = repr(execution_id)
    return f"""# Colab GPU Studio fixed trusted model transfer bootstrap; no caller Python is executed.
import base64 as _base64
import json as _json
import os as _os
from pathlib import Path as _Path
import subprocess as _subprocess
import sys as _sys

_execution_id = {execution_literal}
_root = _Path("/content/ai-studio/model-transfer")
_dir = _root / _execution_id
_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
_lock = _dir / ".worker.lock"
_marker = _dir / "marker.json"
_status = _dir / "status.json"
_worker = _dir / "model_transfer_worker.py"
_sources = _dir / "model_sources.py"
_payload = _dir / "payload.json"
_log = _dir / "worker.log"
_result = {{"execution_id": _execution_id, "directory": str(_dir), "started": False, "existing": False}}
if _marker.exists() or _status.exists() or _lock.exists():
    _result["existing"] = True
else:
    try:
        _lock.open("x").close()
    except FileExistsError:
        _result["existing"] = True
    else:
        _worker.write_bytes(_base64.b64decode({worker_b64!r}))
        _sources.write_bytes(_base64.b64decode({sources_b64!r}))
        _payload.touch(mode=0o600)
        _payload.chmod(0o600)
        _payload.write_bytes(_base64.b64decode({payload_b64!r}))
        _marker.write_text(_json.dumps({{"execution_id": _execution_id, "state": "reserved", "kind": "model_transfer"}}, sort_keys=True), encoding="utf-8")
        _log_handle = _log.open("ab")
        _proc = _subprocess.Popen(
            [_sys.executable, str(_worker), str(_payload)],
            cwd=str(_dir),
            stdin=_subprocess.DEVNULL,
            stdout=_log_handle,
            stderr=_subprocess.STDOUT,
            shell=False,
            start_new_session=True,
        )
        _log_handle.close()
        _marker.write_text(_json.dumps({{"execution_id": _execution_id, "state": "launched", "kind": "model_transfer", "pid": _proc.pid}}, sort_keys=True), encoding="utf-8")
        _result.update({{"started": True, "pid": _proc.pid}})
print(_json.dumps(_result, separators=(",", ":")))
"""


def build_model_transfer_poll_code(execution_id: str) -> str:
    """Read-only status probe for a Colab CPU model transfer execution."""
    execution_id = _uuid4(execution_id)
    encoded = base64.b64encode(execution_id.encode()).decode("ascii")
    return f"""# Colab GPU Studio fixed read-only model transfer status probe.
import base64 as _base64
import json as _json
import os as _os
from pathlib import Path as _Path

_execution_id = _base64.b64decode({encoded!r}).decode("ascii")
_dir = _Path("/content/ai-studio/model-transfer") / _execution_id
_status_path = _dir / "status.json"
_result = {{"execution_id": _execution_id, "state": "running"}}
if not _status_path.exists():
    _result["marker"] = (_dir / "marker.json").exists()
else:
    _status = _json.loads(_status_path.read_text(encoding="utf-8"))
    if isinstance(_status, dict):
        _result.update({{
            k: _status.get(k)
            for k in ("state", "phase", "bytes", "total", "speed", "sha256", "md5", "size", "upload_result", "error_message", "updated_at")
            if k in _status
        }})
if _result.get("state") in ("running", "starting", "reserved"):
    _marker_path = _dir / "marker.json"
    if _marker_path.is_file():
        _marker_data = _json.loads(_marker_path.read_text(encoding="utf-8"))
        _pid = _marker_data.get("pid")
        if type(_pid) is int and _pid > 0:
            try:
                _os.kill(_pid, 0)
                _proc_stat = _Path("/proc") / str(_pid) / "stat"
                _dead = _proc_stat.is_file() and _proc_stat.read_text().rsplit(")", 1)[1].split()[0] == "Z"
            except ProcessLookupError:
                _dead = True
            except PermissionError:
                _dead = False
            if _dead:
                _result.update({{"state": "failed", "error_message": "Colab CPU 传输进程意外退出"}})
print(_json.dumps(_result, separators=(",", ":")))
"""


def build_model_transfer_cancel_code(execution_id: str) -> str:
    """Signal a Colab CPU model transfer worker to cancel and clean up its temp files."""
    execution_id = _uuid4(execution_id)
    encoded = base64.b64encode(execution_id.encode()).decode("ascii")
    return f"""# Colab GPU Studio fixed model transfer cancel trigger.
import base64 as _base64
import json as _json
import os as _os
import signal as _signal
from pathlib import Path as _Path

_execution_id = _base64.b64decode({encoded!r}).decode("ascii")
_dir = _Path("/content/ai-studio/model-transfer") / _execution_id
_cancelled = False
if _dir.is_dir():
    (_dir / "cancel.flag").write_text("1", encoding="utf-8")
    _cancelled = True
    _marker = _dir / "marker.json"
    if _marker.is_file():
        try:
            _pid = _json.loads(_marker.read_text(encoding="utf-8")).get("pid")
            if type(_pid) is int and _pid > 0:
                _os.kill(_pid, _signal.SIGTERM)
        except Exception:
            pass
print(_json.dumps({{"execution_id": _execution_id, "cancelled": _cancelled}}, separators=(",", ":")))
"""


def build_model_transfer_cleanup_code(execution_id: str) -> str:
    """Remove a UUID4-fenced Colab CPU model transfer scratch directory."""
    execution_id = _uuid4(execution_id)
    encoded = base64.b64encode(execution_id.encode()).decode("ascii")
    return f"""# Colab GPU Studio fixed model transfer scratch cleanup.
import base64 as _base64
import json as _json
import shutil as _shutil
from pathlib import Path as _Path

_execution_id = _base64.b64decode({encoded!r}).decode("ascii")
_root = _Path("/content/ai-studio/model-transfer").resolve()
_dir = (_root / _execution_id).resolve()
_cleaned = False
if _root in _dir.parents and _dir.exists():
    _shutil.rmtree(_dir, ignore_errors=True)
    _cleaned = True
print(_json.dumps({{"execution_id": _execution_id, "cleaned": _cleaned}}, separators=(",", ":")))
"""


def _walk(value: Any):
    yield value
    if isinstance(value, dict):
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


class MCPGPUExecutor:
    is_mock = False

    def __init__(
        self,
        store,
        owner_id: str,
        *,
        account_id: str | None = None,
        google: GoogleService | None = None,
        client: httpx.Client | None = None,
        endpoint: str = MCP_ENDPOINT,
        timeout: float = 30.0,
        artifact_store=None,
    ):
        if store is None or not owner_id:
            raise MCPError("MCPGPUExecutor需要Repository和owner_id")
        self.artifact_store = artifact_store
        self.store = store
        self.owner_id, self.account_id = owner_id, account_id
        self.client = client or _make_colab_http_client(timeout)
        self._owns_client = client is None
        self.google = google or GoogleService(store, owner_id, account_id=account_id, client=self.client)
        self.endpoint = endpoint.rstrip("/")
        self.timeout = timeout
        if self.endpoint != MCP_ENDPOINT:
            # Tests may inject a MockTransport endpoint, but production code must
            # not turn this adapter into an arbitrary outbound proxy.
            parsed = httpx.URL(self.endpoint)
            if parsed.scheme != "https" or not parsed.host:
                raise MCPError("Colab MCP endpoint未验证")

    @classmethod
    def from_environment(cls, store=None, owner_id=None, **kwargs):
        return cls(store, owner_id, **kwargs)

    def _rpc(self, method: str, params: dict) -> Any:
        token = self.google.access_token("colab")
        request_id = str(uuid.uuid4())
        body = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
        headers = {
            "Authorization": "Bearer " + token,
            "Accept": "application/json,text/event-stream",
            "Content-Type": "application/json",
        }
        # Every call made here is safe to repeat (create_session has a fixed session id,
        # execute_code has an execution id, status probes only read), so a dropped or
        # timed-out connection is retried a few times instead of killing a running job.
        for attempt in range(_NETWORK_ATTEMPTS):
            try:
                response = self.client.post(self.endpoint, json=body, headers=headers)
                break
            except httpx.TransportError as exc:
                if attempt == _NETWORK_ATTEMPTS - 1:
                    raise MCPTransient(f"Colab MCP网络请求失败（{type(exc).__name__}，已重试{attempt}次）") from exc
                time.sleep(2 * (attempt + 1))
            except httpx.HTTPError as exc:
                raise MCPError(f"Colab MCP网络请求失败（{type(exc).__name__}）") from exc
        if response.status_code in {408, 429, 500, 502, 503, 504}:
            raise MCPTransient(f'Colab MCP temporarily unavailable (HTTP {response.status_code})')
        if response.status_code < 200 or response.status_code >= 300:
            raise MCPError(f"Colab MCP请求失败（HTTP {response.status_code}）")
        envelope = self._parse_response(response)
        if not isinstance(envelope, dict):
            raise MCPError("Colab MCP响应格式无效")
        if envelope.get("error"):
            error = envelope['error']
            message = error.get('message', '') if isinstance(error, dict) else ''
            code = error.get('code') if isinstance(error, dict) else None
            # Protocol/authorization failures are permanent, even if text happens
            # to contain a transient phrase. Never echo upstream messages.
            if code not in (-32700, -32600, -32601, -32602, 401, 403) and isinstance(message, str):
                permanent = re.search(r'permission|unauthori|forbidden|invalid|denied', message, re.I)
                if not permanent and _TRANSIENT.search(message):
                    raise MCPTransient('Colab MCP temporary RPC failure')
            raise MCPError("Colab MCP工具调用失败")
        return envelope.get("result")

    @staticmethod
    def _parse_response(response: httpx.Response) -> dict:
        content_type = response.headers.get("content-type", "").lower()
        if "text/event-stream" not in content_type:
            try:
                value = response.json()
            except (ValueError, json.JSONDecodeError) as exc:
                raise MCPError("Colab MCP JSON响应无效") from exc
            if isinstance(value, dict):
                return value
            raise MCPError("Colab MCP JSON响应不是对象")
        found = None
        for line in response.text.splitlines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if not data or data == "[DONE]":
                continue
            try:
                candidate = json.loads(data)
            except json.JSONDecodeError as exc:
                raise MCPError("Colab MCP SSE响应无效") from exc
            if isinstance(candidate, dict) and ("result" in candidate or "error" in candidate):
                found = candidate
        if found is None:
            raise MCPError("Colab MCP SSE响应为空")
        return found

    @staticmethod
    def _tool_value(result: Any) -> Any:
        if not isinstance(result, dict):
            raise MCPError("Colab MCP工具返回无效结构")
        if result.get("isError") or result.get("executionError"):
            detail = _error_detail(result)
            log.warning("Colab executor error: %s", detail)  # restricted backend log only
            name = (result.get("executionError") or {}).get("name") if isinstance(result.get("executionError"), dict) else None
            error = MCPTransient if _TRANSIENT.search(detail) else MCPError
            raise error(f"Colab固定执行程序报错（{name or '工具错误'}），详见后台日志")
        if result.get("outputTruncated"):
            raise MCPError("Colab文本传输被截断，结果未保存；请使用受控文件传输或降低产物大小")
        if isinstance(result.get("structuredContent"), dict):
            return MCPGPUExecutor._tool_value(result["structuredContent"])
        if "stdout" in result:
            text = result.get("stdout", "")
            if not isinstance(text, str):
                raise MCPError("Colab stdout结构无效")
            for line in reversed(text.splitlines()):
                try:
                    value = json.loads(line)
                    if isinstance(value, dict):
                        return value
                except json.JSONDecodeError:
                    continue
            raise MCPError("固定执行程序没有返回完整JSON状态")
        if "content" in result:
            for item in result.get("content", []):
                if (
                    isinstance(item, dict)
                    and item.get("type") == "text"
                    and isinstance(item.get("text"), str)
                ):
                    try:
                        return MCPGPUExecutor._tool_value(json.loads(item["text"]))
                    except json.JSONDecodeError:
                        continue
            raise MCPError("MCP工具没有返回可校验的JSON内容")
        return result

    def _tool(self, name: str, arguments: dict, *, check_allowed: Callable[[], None] | None = None) -> Any:
        for attempt in range(_NETWORK_ATTEMPTS):
            if check_allowed is not None:
                check_allowed()
            try:
                return self._tool_value(self._rpc("tools/call", {"name": name, "arguments": arguments}))
            except MCPTransient:
                if attempt == _NETWORK_ATTEMPTS - 1:
                    raise
                time.sleep(3 * (attempt + 1))

    def _tunnel_lease(self, handle: dict) -> dict | None:
        if not isinstance(handle, dict) or handle.get("owner_id") != self.owner_id:
            return None
        runtime_id = handle.get("runtime_id")
        if not runtime_id and isinstance(handle.get("runtime_name"), str) and handle["runtime_name"].startswith("runtimes/"):
            runtime_id = handle["runtime_name"].split("/", 1)[1]
        if not runtime_id or not hasattr(self.store, "list"):
            return None
        req_id = handle.get("request_id")
        job_id = handle.get("owner_job_id") or handle.get("job_id")
        for lease in self.store.list("leases", self.owner_id):
            if lease.get("runtime_id") != runtime_id:
                continue
            if req_id and lease.get("request_id") != req_id:
                continue
            if job_id and lease.get("owner_job_id") != job_id:
                continue
            if lease.get("tunnel_endpoint"):
                return lease
        return None

    @staticmethod
    def _ws_pack_default(msg: dict) -> bytes:
        body = json.dumps(msg, default=str).encode("utf-8")
        # Jupyter's default protocol needs at least two buffers (json + zero-length
        # padding), otherwise strict servers reject the frame before reading it.
        buffers = [body, b""]
        nbufs = len(buffers)
        offsets = [4 * (nbufs + 1)]
        for index in range(nbufs - 1):
            offsets.append(offsets[-1] + len(buffers[index]))
        frame = bytearray(offsets[-1] + len(buffers[-1]))
        frame[0:4] = nbufs.to_bytes(4, "big")
        for index, offset in enumerate(offsets):
            start = 4 * (index + 1)
            frame[start : start + 4] = offset.to_bytes(4, "big")
        for index, buffer in enumerate(buffers):
            start = offsets[index]
            frame[start : start + len(buffer)] = buffer
        return bytes(frame)

    @staticmethod
    def _ws_unpack_default(raw: str | bytes) -> dict:
        if isinstance(raw, str):
            return json.loads(raw)
        nbufs = int.from_bytes(raw[:4], "big")
        if nbufs < 1:
            raise ValueError("invalid jupyter ws frame")
        offsets = [int.from_bytes(raw[4 * (i + 1) : 4 * (i + 2)], "big") for i in range(nbufs)]
        json_stop = offsets[1] if nbufs > 1 else len(raw)
        return json.loads(raw[offsets[0] : json_stop].decode("utf-8"))

    def _refresh_tunnel_proxy(self, lease: dict) -> tuple[str, str]:
        url = lease.get("proxy_url")
        enc_tok = lease.get("encrypted_proxy_token")
        exp = float(lease.get("proxy_token_expires_at") or 0)
        if url and enc_tok and (exp == 0 or exp > time.time() + 120):
            return str(url).rstrip("/"), decrypt_secret(enc_tok)
        from .colab import GoogleColabProvider

        provider = GoogleColabProvider(
            self.store,
            self.owner_id,
            account_id=self.account_id or lease.get("account_id"),
            client=self.client,
            google=self.google,
        )
        matched = provider._sync_tunnel_lease(lease)
        if matched is None:
            raise MCPError("Colab 隧道运行时已释放或不存在")
        fresh = self.store.get("leases", lease["id"], self.owner_id) or lease
        url = fresh.get("proxy_url")
        enc_tok = fresh.get("encrypted_proxy_token")
        if not url or not enc_tok:
            raise MCPError("Colab 隧道代理凭据缺失")
        return str(url).rstrip("/"), decrypt_secret(enc_tok)

    def _execute_tunnel_code(self, lease: dict, code: str, *, exec_timeout: float | None = None) -> dict:
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect as ws_connect

        fast_cp = env_flag("NATIVE_FAST_CONTROL_PLANE", True)
        base_timeout = float(getattr(self, "timeout", 30.0))
        override_timeout = getattr(self, "_exec_timeout_override", None)
        effective_timeout = float(exec_timeout if exec_timeout is not None else (override_timeout if override_timeout is not None else base_timeout))
        ws_open_timeout = min(6.0, effective_timeout) if fast_cp else min(15.0, effective_timeout)
        http_timeout = min(8.0, effective_timeout) if fast_cp else effective_timeout

        t_start = time.monotonic()
        proxy_url, proxy_token = self._refresh_tunnel_proxy(lease)
        refresh_s = time.monotonic() - t_start
        auth_params = {"colab-runtime-proxy-token": proxy_token, "authuser": "0"}
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
            "X-Colab-Runtime-Proxy-Token": proxy_token,
        }

        def _ensure_kernel(current_id: str | None, *, verify_existing: bool) -> str:
            kid = current_id
            try:
                if kid and verify_existing:
                    r = self.client.get(
                        f"{proxy_url}/api/kernels/{kid}",
                        headers=headers,
                        params=auth_params,
                        timeout=http_timeout,
                    )
                    if r.status_code == 404:
                        kid = None
                    elif r.status_code >= 400:
                        raise MCPTransient(f"Colab kernel inspect HTTP {r.status_code}")
                if not kid:
                    rk = self.client.get(
                        f"{proxy_url}/api/kernels",
                        headers=headers,
                        params=auth_params,
                        timeout=http_timeout,
                    )
                    existing = rk.json() if rk.status_code == 200 else None
                    if isinstance(existing, list) and existing:
                        kid = existing[0].get("id")
                    else:
                        rc = self.client.post(
                            f"{proxy_url}/api/kernels",
                            json={"name": "python3"},
                            headers=headers,
                            params=auth_params,
                            timeout=http_timeout,
                        )
                        if rc.status_code >= 400:
                            raise MCPTransient(f"Colab kernel start HTTP {rc.status_code}")
                        kid = rc.json().get("id")
                    if not isinstance(kid, str) or not kid:
                        raise MCPError("Colab 隧道未能创建 Jupyter Kernel")
                    self.store.update("leases", lease["id"], {"kernel_id": kid}, self.owner_id)
                    lease["kernel_id"] = kid
                return kid
            except httpx.HTTPError as exc:
                raise MCPTransient(f"Colab kernel HTTP error ({type(exc).__name__})") from exc

        kernel_id = lease.get("kernel_id")
        skipped_kernel_verify = bool(kernel_id and fast_cp)
        t_kernel = time.monotonic()
        if not skipped_kernel_verify:
            kernel_id = _ensure_kernel(kernel_id, verify_existing=True)
        kernel_http_s = time.monotonic() - t_kernel

        ws_base = re.sub(r"^http", "ws", proxy_url, count=1)
        stdout_parts: list[str] = []
        error_info: dict | None = None
        ws_open_s = 0.0

        for ws_pass in range(2):
            session_id = uuid.uuid4().hex
            msg_id = uuid.uuid4().hex
            query = urlencode({**auth_params, "session_id": session_id})
            ws_url = f"{ws_base}/api/kernels/{kernel_id}/channels?{query}"
            req_msg = {
                "header": {
                    "msg_id": msg_id,
                    "username": "studio",
                    "session": session_id,
                    "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "msg_type": "execute_request",
                    "version": "5.3",
                },
                "parent_header": {},
                "metadata": {},
                "content": {
                    "code": code,
                    "silent": False,
                    "store_history": False,
                    "user_expressions": {},
                    "allow_stdin": False,
                    "stop_on_error": True,
                },
                "channel": "shell",
            }
            stdout_parts = []
            error_info = None
            reply_seen = False
            idle_seen = False
            deadline = time.monotonic() + effective_timeout
            t_ws = time.monotonic()
            ws_open_s = 0.0
            try:
                ws_kwargs: dict[str, Any] = {
                    "additional_headers": {
                        "X-Colab-Client-Agent": "colab-cli",
                        "X-Colab-Runtime-Proxy-Token": proxy_token,
                    },
                    "open_timeout": ws_open_timeout,
                    "close_timeout": 3.0 if fast_cp else 5.0,
                    "max_size": 32 * 1024 * 1024,
                }
                sock = _connect_ipv4_socket(ws_url, ws_open_timeout)
                if sock is not None:
                    ws_kwargs["sock"] = sock
                with ws_connect(ws_url, **ws_kwargs) as ws:
                    ws_open_s = time.monotonic() - t_ws
                    ws.send(self._ws_pack_default(req_msg))
                    while time.monotonic() < deadline:
                        remaining = max(0.5, deadline - time.monotonic())
                        raw = ws.recv(timeout=remaining)
                        msg = self._ws_unpack_default(raw)
                        if (msg.get("parent_header") or {}).get("msg_id") != msg_id:
                            continue
                        mtype = (msg.get("header") or {}).get("msg_type") or msg.get("msg_type")
                        content = msg.get("content") or {}
                        if mtype == "stream":
                            if content.get("name") == "stdout":
                                stdout_parts.append(str(content.get("text") or ""))
                        elif mtype in ("execute_result", "display_data"):
                            plain = (content.get("data") or {}).get("text/plain")
                            if isinstance(plain, str):
                                stdout_parts.append(plain + "\n")
                        elif mtype == "error":
                            error_info = {
                                "name": content.get("ename") or "ExecutionError",
                                "value": content.get("evalue") or "",
                            }
                        elif mtype == "execute_reply":
                            reply_seen = True
                            if content.get("status") == "error" and error_info is None:
                                error_info = {
                                    "name": content.get("ename") or "ExecutionError",
                                    "value": content.get("evalue") or "",
                                }
                        elif mtype == "status" and content.get("execution_state") == "idle":
                            idle_seen = True
                        if reply_seen and idle_seen:
                            break
                break
            except InvalidStatus as exc:
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if status_code in {404, 410} and skipped_kernel_verify and ws_pass == 0:
                    log.info("tunnel_exec kernel_id stale (HTTP %s); recreating kernel", status_code)
                    t_recreate = time.monotonic()
                    kernel_id = _ensure_kernel(None, verify_existing=False)
                    kernel_http_s += time.monotonic() - t_recreate
                    skipped_kernel_verify = False
                    continue
                log.warning(
                    "tunnel_exec ws_status=%s total_s=%.3f refresh_s=%.3f kernel_http_s=%.3f ws_open_s=%.3f",
                    status_code, time.monotonic() - t_start, refresh_s, kernel_http_s, ws_open_s,
                )
                raise MCPTransient(f"Colab 隧道 WebSocket HTTP {status_code or 'error'}") from exc
            except TimeoutError as exc:
                log.warning(
                    "tunnel_exec timeout total_s=%.3f refresh_s=%.3f kernel_http_s=%.3f ws_open_s=%.3f",
                    time.monotonic() - t_start, refresh_s, kernel_http_s, ws_open_s,
                )
                raise MCPTransient("Colab 隧道 Kernel 执行超时") from exc
            except Exception as exc:
                if isinstance(exc, (MCPError, MCPTransient)):
                    raise
                log.warning(
                    "tunnel_exec ws_error=%s total_s=%.3f refresh_s=%.3f kernel_http_s=%.3f ws_open_s=%.3f",
                    type(exc).__name__, time.monotonic() - t_start, refresh_s, kernel_http_s, ws_open_s,
                )
                raise MCPTransient(f"Colab 隧道 WebSocket 异常（{type(exc).__name__}）") from exc
        total_s = time.monotonic() - t_start
        ws_exec_s = max(0.0, total_s - refresh_s - kernel_http_s - ws_open_s)
        if total_s >= 2.0:
            log.info(
                "tunnel_exec slow total_s=%.3f refresh_s=%.3f kernel_http_s=%.3f ws_open_s=%.3f ws_exec_s=%.3f",
                total_s, refresh_s, kernel_http_s, ws_open_s, ws_exec_s,
            )
        if error_info is not None:
            return {"isError": True, "executionError": error_info, "stdout": "".join(stdout_parts)}
        if not stdout_parts:
            raise MCPTransient("Colab 隧道未收到执行结果")
        return {"stdout": "".join(stdout_parts)}

    def _session(self, handle: dict, job_id: str) -> str:
        if not isinstance(handle, dict) or handle.get("owner_id") != self.owner_id:
            raise MCPError("拒绝使用不属于当前owner的Colab租约")
        parent = handle.get("runtime_name")
        if not isinstance(parent, str) or not _RUNTIME.fullmatch(parent):
            raise MCPError("Colab runtime句柄未验证")
        if not isinstance(job_id, str) or not _SAFE_ID.fullmatch(job_id):
            raise MCPError("job id不适合作为稳定MCP sessionId")
        session_id = "studio-" + hashlib.sha256(job_id.encode()).hexdigest()[:32]
        if self._tunnel_lease(handle) is not None:
            return f"{parent}/sessions/{session_id}"
        result = self._tool("create_session", {"parent": parent, "sessionId": session_id})
        session = next(
            (
                value.get("name") or value.get("session")
                for value in _walk(result)
                if isinstance(value, dict)
                and isinstance(value.get("name") or value.get("session"), str)
                and (value.get("name") or value.get("session")).startswith(parent + "/sessions/")
            ),
            None,
        )
        if not session or not re.fullmatch(re.escape(parent) + r"/sessions/[a-z][a-z0-9-]{0,62}", session):
            raise MCPError("Colab MCP create_session未返回合法完整session资源名")
        return session

    @staticmethod
    def _payload(job: dict, execution_id: str, root: str) -> dict:
        snapshot = job.get("snapshot")
        if not isinstance(snapshot, dict):
            raise MCPError("job缺少不可变snapshot")
        raw_inputs = snapshot.get("input_files")
        if isinstance(raw_inputs, list) and any(
            isinstance(item, dict) and item.get("transport") == "staged" for item in raw_inputs
        ):
            clean_inputs = [
                {k: v for k, v in item.items() if k != "asset_id"}
                if isinstance(item, dict) and item.get("transport") == "staged"
                else item
                for item in raw_inputs
            ]
            snapshot = {**snapshot, "input_files": clean_inputs}
        # Explicit allow-list prevents credentials or arbitrary caller fields from
        # crossing into the remote runtime.
        payload = {
            "execution_id": execution_id,
            "owner_id": job.get("owner_id"),
            "output_transport": "mcp-chunks-v1",
            "job_id": job.get("id"),
            "execution_dir": root,
            "max_runtime_minutes": job.get("max_runtime_minutes", 10),
            "download_timeout_seconds": min(float(job.get("download_timeout_seconds", 600)), 600),
            "system_smoke": snapshot.get("system_smoke") is True,
            "snapshot": snapshot,
        }
        cache = job.get("drive_cache")
        if isinstance(cache, dict):
            if job.get("use_drive_cache") is False:
                payload["use_drive_cache"] = False
            payload["drive_cache"] = {
                "folder_id": cache.get("folder_id"),
                "runtime_folder_id": cache.get("runtime_folder_id"),
                "access_token": cache.get("access_token"),
            }
        if job.get("generation_timeouts"):
            payload["generation_timeouts"] = True
        if job.get("generation_timeouts") or snapshot.get("creation_api"):
            deadlines = [job.get("deadline_epoch"), job.get("task_deadline_epoch")]
            payload["deadline_epoch"] = min((float(d) for d in deadlines if d is not None), default=None)
        from .instances import POOL_CREATION, job_pool

        is_creation_pool = job_pool(job) == POOL_CREATION
        if snapshot.get("creation_api") or (is_creation_pool and job.get("instance_id")):
            payload["instance_id"] = job.get("instance_id")
            payload["use_resident_service"] = True
            if job.get("selection_reason") in {"reuse_idle", "requested_instance"}:
                payload["snapshot"] = {**snapshot, "runtime_compute_spec": None}
        if job.get("expected_baseline_digest"):
            payload["expected_baseline_digest"] = job["expected_baseline_digest"]
        if "download_priority" in job:
            raw_priority = str(job.get("download_priority") or "").strip().lower()
            if raw_priority in {"drive_first", "external_first"}:
                payload["download_priority"] = raw_priority
        if job.get("output_e2ee") is not None:
            from .output_transport import OutputE2EEError, validate_output_e2ee_request

            try:
                payload["output_e2ee"] = validate_output_e2ee_request(job["output_e2ee"])
            except OutputE2EEError as exc:
                raise MCPError(str(exc)) from exc
        ext_sources = job.get("weight_external_sources")
        if isinstance(ext_sources, dict) and ext_sources:
            clean_ext = {}
            for target, entry in ext_sources.items():
                if (
                    isinstance(target, str)
                    and target
                    and isinstance(entry, dict)
                    and isinstance(entry.get("url"), str)
                    and entry["url"].startswith("https://")
                ):
                    clean_ext[target] = {
                        "url": entry["url"],
                        **({"kind": str(entry["kind"])} if isinstance(entry.get("kind"), str) and entry["kind"] else {}),
                    }
            if clean_ext:
                payload["weight_external_sources"] = clean_ext
        source_tokens = job.get("source_tokens")
        if isinstance(source_tokens, dict) and source_tokens:
            clean_tokens = {
                k: v
                for k, v in source_tokens.items()
                if k in {"huggingface", "civitai"} and isinstance(v, str) and v
            }
            if clean_tokens:
                payload["source_tokens"] = clean_tokens
        if "lora_drive_cache" in job:
            loras = job["lora_drive_cache"]
            payload["lora_drive_cache"] = (
                {"folder_id": loras.get("folder_id"), "access_token": loras.get("access_token")}
                if isinstance(loras, dict) else None
            )
        return payload

    def _exec_code_on_handle(
        self, handle: dict, session: str, execution_id: str, code: str, *,
        check_allowed: Callable[[], None] | None = None,
    ) -> Any:
        tunnel_lease = self._tunnel_lease(handle)
        if tunnel_lease is not None:
            fast_cp = env_flag("NATIVE_FAST_CONTROL_PLANE", True)
            for attempt in range(_NETWORK_ATTEMPTS):
                if check_allowed is not None:
                    check_allowed()
                try:
                    return self._tool_value(self._execute_tunnel_code(tunnel_lease, code))
                except MCPTransient as exc:
                    if attempt == _NETWORK_ATTEMPTS - 1:
                        raise
                    delay = 0.5 * (attempt + 1) if fast_cp else 2 * (attempt + 1)
                    log.warning("tunnel_exec retry attempt=%d/%d delay_s=%.1f err=%s", attempt + 1, _NETWORK_ATTEMPTS, delay, type(exc).__name__)
                    time.sleep(delay)
        options = {"check_allowed": check_allowed} if check_allowed is not None else {}
        return self._tool("execute_code", {"session": session, "executionId": execution_id, "code": code}, **options)

    def creation_process_health(self, handle: dict, job: dict, runtime: dict) -> bool | None:
        """Read the process identity on an already allocated idle VM."""
        ident = runtime.get("process", "")
        if not isinstance(ident, str) or not re.fullmatch(r"[1-9][0-9]*:[0-9]+", ident):
            return False
        pid, start = ident.split(":")
        name = _instance_service_name(job["instance_id"])
        service_root = str(COMFY_SERVICE_ROOT / name)
        service = str(COMFY_SERVICE_ROOT / name / "ComfyUI")
        venv_bin = str(COMFY_SERVICE_ROOT / name / "venv" / "bin")
        loopback = _service_api_url("/system_stats")
        session = self._session(handle, job["id"])
        code = f"""import json, os, urllib.request
from pathlib import Path
proc = Path("/proc") / {pid!r}
healthy = False
try:
    stat = (proc / "stat").read_text().rsplit(")", 1)[1].split()
    raw_cmd = (proc / "cmdline").read_bytes()
    cmdline = [item.decode("utf-8", "replace") for item in raw_cmd.split(b"\\0") if item]
    venv_dir = Path({service_root!r}) / "venv"
    cmd_ok = bool(cmdline)
    if cmd_ok and venv_dir.is_dir():
        c0 = Path(cmdline[0])
        cmd_ok = c0.parent.resolve() == Path({venv_bin!r}).resolve() and c0.name.startswith("python")
    if stat[19] == {start!r} and os.readlink(proc / "cwd") == {service!r} and cmd_ok:
        with urllib.request.urlopen({loopback!r}, timeout=3) as response:
            healthy = response.status == 200
except (OSError, IndexError):
    pass
print(json.dumps({{"healthy": healthy}}))
"""
        result = self._exec_code_on_handle(handle, session, str(uuid.uuid4()), code)
        return result.get("healthy") if isinstance(result, dict) else None

    def start_teardown(self, handle: dict, job: dict, execution_id: str, teardown_payload: dict) -> dict:
        execution_id = _uuid4(execution_id)
        if not isinstance(job, dict) or not isinstance(job.get("id"), str):
            raise MCPError("job无效")
        session = self._session(handle, job["id"])
        code = build_teardown_code(execution_id, teardown_payload)
        result = self._exec_code_on_handle(handle, session, execution_id, code)
        return {
            "execution_id": execution_id,
            "session": session,
            "idempotent": bool(isinstance(result, dict) and result.get("existing")),
            "remote": result if isinstance(result, dict) else {},
        }

    def restart_kernel(self, handle: dict) -> bool:
        """Optionally restart the Colab Jupyter Kernel after clean teardown to free Kernel RAM."""
        tunnel_lease = self._tunnel_lease(handle)
        if tunnel_lease is None or not tunnel_lease.get("kernel_id"):
            return False
        try:
            proxy_url, proxy_token = self._refresh_tunnel_proxy(tunnel_lease)
            headers = {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "X-Colab-Client-Agent": "colab-cli",
                "X-Colab-Runtime-Proxy-Token": proxy_token,
            }
            resp = self.client.post(
                f"{proxy_url}/api/kernels/{tunnel_lease['kernel_id']}/restart",
                headers=headers,
                params={"colab-runtime-proxy-token": proxy_token, "authuser": "0"},
                timeout=10.0,
            )
            return 200 <= resp.status_code < 300
        except Exception:
            return False

    def interrupt_creation_service(self, handle: dict, job: dict) -> bool:
        """Interrupt a resident prompt and confirm the worker can no longer submit work."""
        if not job.get("execution_id"):
            return False
        execution_id = _uuid4(job["execution_id"])
        interrupt_url = _service_api_url("/interrupt")
        queue_url = _service_api_url("/queue")
        session = self._session(handle, job["id"])
        code = f"""import json, time, urllib.request
from pathlib import Path
status_path = Path("/content/ai-studio") / {execution_id!r} / "status.json"
interrupted = False
try:
    req = urllib.request.Request({interrupt_url!r}, data=b"{{}}", method="POST",
                                 headers={{"Content-Type": "application/json"}})
    with urllib.request.urlopen(req, timeout=3) as resp:
        accepted = 200 <= resp.status < 300
    deadline = time.monotonic() + 4.0
    while accepted and time.monotonic() < deadline:
        has_status = status_path.is_file()
        status = json.loads(status_path.read_text()) if has_status else {{}}
        with urllib.request.urlopen({queue_url!r}, timeout=2) as qresp:
            qdata = json.loads(qresp.read().decode("utf-8"))
        queue_empty = qdata.get("queue_running") == qdata.get("queue_pending") == []
        if queue_empty and (not has_status or status.get("state") in {{"completed", "failed"}}):
            interrupted = True
            break
        time.sleep(0.3)
except Exception:
    pass
print(json.dumps({{"interrupted": interrupted}}))
"""
        result = self._exec_code_on_handle(handle, session, str(uuid.uuid4()), code)
        return bool(isinstance(result, dict) and result.get("interrupted"))

    def start_reverse(self, handle, job, execution_id, image_bytes, drive_cache=None):
        session = self._session(handle, job["id"])
        request = job["reverse_request"]
        payload = {
            **request, "schema_spec": job["snapshot"].get("schema_spec"),
            "download_priority": job.get("download_priority", "drive_first"),
            "wd14_params": {
                "general": request["wd14_general_threshold"], "character": request["wd14_character_threshold"],
                "general_mcut": bool(request.get("wd14_general_mcut", False)),
                "character_mcut": bool(request.get("wd14_character_mcut", False)),
                "keep_rating": request["wd14_keep_rating"], "replace_underscores": request["wd14_replace_underscores"],
            },
        }
        code = build_reverse_launch_code(execution_id, payload, image_bytes, drive_cache=drive_cache)
        result = self._exec_code_on_handle(handle, session, execution_id, code)
        if (not isinstance(result, dict) or result.get("execution_id") != execution_id
                or not (result.get("existing") or result.get("started"))):
            raise MCPError("反推启动状态无效")
        return result

    def cancel_reverse_execution(self, handle, job, execution_id):
        session = self._session(handle, job["id"])
        result = self._exec_code_on_handle(handle, session, str(uuid.uuid4()), build_reverse_cancel_code(execution_id))
        if not isinstance(result, dict) or result.get("execution_id") != execution_id:
            raise MCPError("反推取消状态无效")
        return result

    def _stage_input_files(
        self, handle: dict, session: str, execution_id: str, job: dict, *,
        check_allowed: Callable[[], None] | None = None,
    ) -> None:
        staged_items = list(staged_input_files(job.get("snapshot")))
        if not staged_items:
            return
        if self.store is None:
            raise MCPError("分块上传原图需要本地资产存储句柄")
        from app.storage import asset_path

        owner_id = job.get("owner_id") or self.owner_id
        base_store = getattr(self.store, "store", self.store)
        options = {"check_allowed": check_allowed} if check_allowed is not None else {}
        for item in staged_items:
            filename = item.get("filename")
            asset_id = item.get("asset_id")
            expected_size = item.get("size")
            expected_sha = str(item.get("sha256") or "").lower()
            if (
                not isinstance(filename, str)
                or not _INPUT_NAME.fullmatch(filename)
                or not isinstance(asset_id, str)
                or not asset_id
                or isinstance(expected_size, bool)
                or not isinstance(expected_size, int)
                or expected_size <= 0
                or not _SHA256_RE.fullmatch(expected_sha)
            ):
                raise MCPError("待分块上传的原图元数据无效")
            asset = base_store.get("assets", asset_id, owner_id)
            if not isinstance(asset, dict):
                raise MCPError(f"原图资产不存在或无权访问：{filename}")
            raw = asset_path(asset).read_bytes()
            if len(raw) != expected_size or hashlib.sha256(raw).hexdigest() != expected_sha:
                raise MCPError(f"原图资产内容已变化或校验失败：{filename}")
            offset = 0
            while offset < expected_size:
                end = min(offset + _INPUT_STAGE_CHUNK_BYTES, expected_size)
                chunk_b64 = base64.b64encode(raw[offset:end]).decode("ascii")
                is_final = end == expected_size
                code = build_stage_input_chunk_code(
                    execution_id,
                    filename,
                    offset,
                    expected_size,
                    expected_sha,
                    chunk_b64,
                    is_final=is_final,
                )
                result = self._exec_code_on_handle(handle, session, str(uuid.uuid4()), code, **options)
                if not isinstance(result, dict) or not result.get("ok"):
                    raise MCPError(f"原图分块上传失败：{filename}")
                if result.get("already_staged"):
                    break
                offset = end

    def start(
        self, handle: dict, job: dict, execution_id: str, *, check_allowed: Callable[[], None] | None = None,
    ) -> dict:
        execution_id = _uuid4(execution_id)
        if not isinstance(job, dict) or not isinstance(job.get("id"), str):
            raise MCPError("job无效")
        if check_allowed is not None:
            check_allowed()
        options = {"check_allowed": check_allowed} if check_allowed is not None else {}
        session = self._session(handle, job["id"])
        self._stage_input_files(handle, session, execution_id, job, **options)
        root = "/content/ai-studio/" + execution_id
        payload = self._payload(job, execution_id, root)
        if (job.get("snapshot") or {}).get("native_comfy"):
            from .native import native_optimization_flags, runtime_secrets
            payload["native_secrets"] = runtime_secrets(self.store, job)
            payload["native_plugin_generation"] = job["snapshot"].get("native_plugin_generation")
            payload["native_flags"] = native_optimization_flags()
        else:
            payload["creation_flags"] = creation_optimization_flags()
        code = build_bootstrap_code(execution_id, payload)
        result = self._exec_code_on_handle(handle, session, execution_id, code, **options)
        return {
            "execution_id": execution_id,
            "session": session,
            "idempotent": bool(isinstance(result, dict) and result.get("existing")),
            "remote": result if isinstance(result, dict) else {},
        }

    def _stream_tunnel_artifact_chunks(
        self,
        lease: dict,
        execution_id: str,
        index: int,
        size_bytes: int,
        objects: Any,
        key: str,
        offset: int,
        *,
        chunk_bytes: int = _TUNNEL_CHUNK_BYTES,
    ) -> tuple[int, int]:
        """Stream remaining artifact chunks over a single persistent Jupyter WebSocket."""
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect as ws_connect

        base_timeout = float(getattr(self, "timeout", 30.0))
        ws_open_timeout = min(6.0, base_timeout)
        per_chunk_timeout = max(20.0, base_timeout)
        proxy_url, proxy_token = self._refresh_tunnel_proxy(lease)
        auth_params = {"colab-runtime-proxy-token": proxy_token, "authuser": "0"}
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
            "X-Colab-Runtime-Proxy-Token": proxy_token,
        }
        kernel_id = lease.get("kernel_id")
        if not kernel_id:
            # Ensure a kernel exists before opening the streaming WS.
            self._execute_tunnel_code(lease, "print('{\"ok\":true}')", exec_timeout=10.0)
            kernel_id = lease.get("kernel_id")
            if not kernel_id:
                raise MCPTransient("Colab 隧道 Kernel 尚未就绪")
        ws_base = re.sub(r"^http", "ws", proxy_url, count=1)
        reads = 0

        for ws_pass in range(2):
            session_id = uuid.uuid4().hex
            query = urlencode({**auth_params, "session_id": session_id})
            ws_url = f"{ws_base}/api/kernels/{kernel_id}/channels?{query}"
            ws_kwargs: dict[str, Any] = {
                "additional_headers": {
                    "X-Colab-Client-Agent": headers["X-Colab-Client-Agent"],
                    "X-Colab-Runtime-Proxy-Token": proxy_token,
                },
                "open_timeout": ws_open_timeout,
                "close_timeout": 3.0,
                "max_size": 32 * 1024 * 1024,
            }
            sock = _connect_ipv4_socket(ws_url, ws_open_timeout)
            if sock is not None:
                ws_kwargs["sock"] = sock
            try:
                with ws_connect(ws_url, **ws_kwargs) as ws:
                    while offset < size_bytes:
                        reads += 1
                        code = build_chunk_code(execution_id, index, offset, chunk_bytes=chunk_bytes)
                        msg_id = uuid.uuid4().hex
                        req_msg = {
                            "header": {
                                "msg_id": msg_id,
                                "username": "studio",
                                "session": session_id,
                                "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "msg_type": "execute_request",
                                "version": "5.3",
                            },
                            "parent_header": {},
                            "metadata": {},
                            "content": {
                                "code": code,
                                "silent": False,
                                "store_history": False,
                                "user_expressions": {},
                                "allow_stdin": False,
                                "stop_on_error": True,
                            },
                            "channel": "shell",
                        }
                        ws.send(self._ws_pack_default(req_msg))
                        stdout_parts: list[str] = []
                        error_info: dict | None = None
                        reply_seen = False
                        idle_seen = False
                        deadline = time.monotonic() + per_chunk_timeout
                        while time.monotonic() < deadline:
                            remaining = max(0.5, deadline - time.monotonic())
                            raw = ws.recv(timeout=remaining)
                            msg = self._ws_unpack_default(raw)
                            if (msg.get("parent_header") or {}).get("msg_id") != msg_id:
                                continue
                            mtype = (msg.get("header") or {}).get("msg_type") or msg.get("msg_type")
                            content = msg.get("content") or {}
                            if mtype == "stream":
                                if content.get("name") == "stdout":
                                    stdout_parts.append(str(content.get("text") or ""))
                            elif mtype in ("execute_result", "display_data"):
                                plain = (content.get("data") or {}).get("text/plain")
                                if isinstance(plain, str):
                                    stdout_parts.append(plain + "\n")
                            elif mtype == "error":
                                error_info = {
                                    "name": content.get("ename") or "ExecutionError",
                                    "value": content.get("evalue") or "",
                                }
                            elif mtype == "execute_reply":
                                reply_seen = True
                                if content.get("status") == "error" and error_info is None:
                                    error_info = {
                                        "name": content.get("ename") or "ExecutionError",
                                        "value": content.get("evalue") or "",
                                    }
                            elif mtype == "status" and content.get("execution_state") == "idle":
                                idle_seen = True
                            if reply_seen and idle_seen:
                                break
                        if error_info is not None:
                            reply = self._tool_value(
                                {"isError": True, "executionError": error_info, "stdout": "".join(stdout_parts)}
                            )
                        else:
                            reply = self._tool_value({"stdout": "".join(stdout_parts)})
                        if not isinstance(reply, dict) or reply.get("execution_id") != execution_id or reply.get("offset") != offset:
                            raise MCPError("artifact chunk identity mismatch")
                        try:
                            chunk = base64.b64decode(reply["content"], validate=True)
                        except (KeyError, ValueError, TypeError) as exc:
                            raise MCPError("artifact chunk encoding invalid") from exc
                        if not chunk or len(chunk) > chunk_bytes:
                            raise MCPError("artifact chunk size invalid")
                        try:
                            offset = objects.append(key, self.owner_id, execution_id, offset, chunk)
                        except ValueError as exc:
                            raise MCPError(str(exc)) from exc
                return offset, reads
            except InvalidStatus as exc:
                status_code = getattr(getattr(exc, "response", None), "status_code", None)
                if status_code in {404, 410} and ws_pass == 0:
                    lease["kernel_id"] = None
                    self._execute_tunnel_code(lease, "print('{\"ok\":true}')", exec_timeout=10.0)
                    kernel_id = lease.get("kernel_id")
                    if kernel_id:
                        continue
                raise MCPTransient(f"Colab 隧道产物 WebSocket HTTP {status_code or 'error'}") from exc
            except TimeoutError as exc:
                raise MCPTransient("Colab 隧道产物流式拉取超时") from exc
            except (MCPError, MCPTransient):
                raise
            except Exception as exc:
                raise MCPTransient(f"Colab 隧道产物流式拉取异常（{type(exc).__name__}）") from exc
        return offset, reads

    def poll(self, handle: dict, job: dict) -> dict:
        if not isinstance(job, dict) or not isinstance(job.get("id"), str):
            raise MCPError("job无效")
        fast_cp = env_flag("NATIVE_FAST_CONTROL_PLANE", True)
        base_timeout = float(getattr(self, "timeout", 30.0))
        poll_timeout = min(12.0, base_timeout) if fast_cp else None
        t_poll0 = time.monotonic()
        execution_id = _uuid4(job.get("execution_id"))
        session = self._session(handle, job["id"])
        probe_id = str(uuid.uuid4())
        reverse = job.get("job_kind") == "image_reverse"
        code = build_poll_code(execution_id, inline_small_artifacts=fast_cp, image_reverse=reverse)
        prev_override = getattr(self, "_exec_timeout_override", None)
        self._exec_timeout_override = poll_timeout
        try:
            result = self._exec_code_on_handle(handle, session, probe_id, code)
        finally:
            self._exec_timeout_override = prev_override
        status_poll_s = time.monotonic() - t_poll0
        if not isinstance(result, dict):
            raise MCPError("Colab状态响应无效")
        if result.get("execution_id") not in {None, execution_id}:
            raise MCPError("Colab状态执行标识不匹配")
        if reverse:
            return result
        state = result.get("state", "running")
        # The scheduler cleans gpu_diagnostics before saving it.
        evidence = {
            "execution_id": execution_id,
            "gpu_diagnostics": result.get("gpu_diagnostics"),
            "status_updated_at": result.get("updated_at"),
        }
        for extra_key in ("venv_isolated", "vm_baseline_digest", "clean_after_smoke", "cleaned", "teardown_report", "ssh_host_pubkeys"):
            if extra_key in result:
                evidence[extra_key] = result.get(extra_key)
        if state in {"reserved", "starting", "running", None}:
            stage = result.get("stage")
            stage_started = result.get("stage_started")
            if status_poll_s >= 2.0:
                log.info("mcp_poll job=%s state=running stage=%s status_poll_s=%.3f", job["id"], stage, status_poll_s)
            return {
                **evidence,
                "state": "running",
                "outputs": [],
                "stage": stage if isinstance(stage, str) else None,
                "stage_started": (
                    float(stage_started)
                    if isinstance(stage_started, (int, float)) and not isinstance(stage_started, bool)
                    else None
                ),
                "timings": result.get("timings") if isinstance(result.get("timings"), dict) else {},
            }
        if state == "aborted_unsynced":
            return {
                **evidence,
                "state": "aborted_unsynced",
                "outputs": [],
                "error_code": result.get("error_code", "native_unsynced_data"),
                "message": str(result.get("error_message", "检测到未同步数据，已中止转移并保护实例"))[:1400],
                "timings": result.get("timings") if isinstance(result.get("timings"), dict) else {},
            }
        if state == "failed":
            return {
                **evidence,
                "state": "failed",
                "outputs": [],
                "error_code": result.get("error_code", "gpu_worker_failed"),
                "message": str(result.get("error_message", "GPU worker failed"))[:1400],
                "timings": result.get("timings") if isinstance(result.get("timings"), dict) else {},
            }
        if state != "completed":
            raise MCPError("Colab状态值无效")
        if result.get("creation_runtime") is not None or (job.get("snapshot") or {}).get("creation_api"):
            evidence["creation_runtime"] = result.get("creation_runtime")
            if (job.get("snapshot") or {}).get("creation_warmup"):
                return {**evidence, "state": "completed", "timings": result.get("timings") or {}}
        from .output_transport import (
            CipherStagingStore,
            OutputE2EEError,
            decrypt_ciphertext_file_to_artifact_store,
            execution_expects_e2ee,
            load_execution_e2ee_private_key,
            scrub_execution_e2ee_private_key,
            validate_artifact_e2ee_meta,
        )

        store_ref = getattr(self, "store", None)
        owner_id = getattr(self, "owner_id", None) or job.get("owner_id")
        fallback_privkey_raw = job.get("_e2ee_private_key_raw")
        try:
            expects_e2ee = (
                fallback_privkey_raw is not None
                or execution_expects_e2ee(store_ref, owner_id, execution_id, job)
            )
        except OutputE2EEError as exc:
            raise MCPTransient(str(exc)) from exc
        if 'artifacts' in result:
            artifacts=result['artifacts']
            if (not isinstance(artifacts,list) or not 1 <= len(artifacts) <= 100
                    or result.get('execution_id')!=execution_id
                    or len(json.dumps(artifacts))>1048576):
                raise MCPError('invalid artifact manifest')
            if any(not isinstance(item, dict) for item in artifacts):
                raise MCPError('invalid artifact manifest')
            if expects_e2ee and any('storage' in item for item in artifacts):
                raise MCPError('E2EE execution requires encrypted chunked artifacts; plaintext downgrade rejected')
            if not expects_e2ee and any('e2ee' in item for item in artifacts):
                raise MCPError('unexpected E2EE artifact metadata')
            t_art0 = time.monotonic()
            chunk_reads = 0
            inline_reads = 0
            inline_map = result.get('inline_artifacts') if isinstance(result.get('inline_artifacts'), dict) else {}
            if expects_e2ee or any('storage' not in item for item in artifacts):
                from app.config import settings

                from .artifacts import LocalArtifactStore

                objects = self.artifact_store or LocalArtifactStore(settings.data_dir / 'assets' / 'artifacts')
                e2ee_keypair: tuple[bytes, bytes] | None = None
                staging = CipherStagingStore(objects.root) if expects_e2ee else None
                local = []
                for index, item in enumerate(artifacts):
                    has_e2ee = "e2ee" in item
                    if expects_e2ee and not has_e2ee:
                        raise MCPError("E2EE artifact metadata missing; plaintext downgrade rejected")
                    if not expects_e2ee and has_e2ee:
                        raise MCPError("unexpected E2EE artifact metadata")
                    value = objects.begin(self.owner_id, execution_id, item['filename'], item['mime'],
                        item['size_bytes'], item['sha256'])
                    key = value['artifact_id']
                    offset = objects.offset(key, self.owner_id, execution_id)
                    tunnel_lease = (
                        self._tunnel_lease(handle)
                        if hasattr(self, "store") and env_flag("CREATION_FAST_CONTROL_PLANE", True)
                        else None
                    )
                    if expects_e2ee:
                        assert staging is not None
                        try:
                            validated_e2ee = validate_artifact_e2ee_meta(item.get("e2ee"), item["size_bytes"])
                        except OutputE2EEError as exc:
                            raise MCPError(str(exc)) from exc
                        if offset < item['size_bytes']:
                            cipher_size = validated_e2ee["ciphertext_size"]
                            cipher_sha = validated_e2ee["ciphertext_sha256"]
                            try:
                                cipher_path = staging.begin(key, self.owner_id, execution_id, cipher_size, cipher_sha)
                                cipher_offset = staging.offset(key, self.owner_id, execution_id)
                            except OutputE2EEError as exc:
                                raise MCPError(str(exc)) from exc
                            inline_b64 = inline_map.get(str(index)) if cipher_offset == 0 else None
                            if isinstance(inline_b64, str) and 0 < cipher_size <= _INLINE_ARTIFACT_MAX_BYTES:
                                try:
                                    inline_chunk = base64.b64decode(inline_b64, validate=True)
                                except (ValueError, TypeError):
                                    inline_chunk = b""
                                if len(inline_chunk) == cipher_size:
                                    try:
                                        cipher_offset = staging.append(key, self.owner_id, execution_id, 0, inline_chunk)
                                    except OutputE2EEError as exc:
                                        raise MCPError(str(exc)) from exc
                                    inline_reads += 1
                            if cipher_offset < cipher_size and tunnel_lease is not None:
                                cipher_offset, streamed_reads = self._stream_tunnel_artifact_chunks(
                                    tunnel_lease,
                                    execution_id,
                                    index,
                                    cipher_size,
                                    staging,
                                    key,
                                    cipher_offset,
                                )
                                chunk_reads += streamed_reads
                            while cipher_offset < cipher_size:
                                chunk_reads += 1
                                reply = self._exec_code_on_handle(
                                    handle,
                                    session,
                                    str(uuid.uuid4()),
                                    build_chunk_code(execution_id, index, cipher_offset),
                                )
                                if not isinstance(reply, dict) or reply.get('execution_id') != execution_id or reply.get('offset') != cipher_offset:
                                    raise MCPError('artifact chunk identity mismatch')
                                try:
                                    chunk = base64.b64decode(reply['content'], validate=True)
                                except (KeyError, ValueError, TypeError) as exc:
                                    raise MCPError('artifact chunk encoding invalid') from exc
                                if not chunk or len(chunk) > 1024**2:
                                    raise MCPError('artifact chunk size invalid')
                                try:
                                    cipher_offset = staging.append(key, self.owner_id, execution_id, cipher_offset, chunk)
                                except OutputE2EEError as exc:
                                    raise MCPError(str(exc)) from exc
                            try:
                                if e2ee_keypair is None:
                                    e2ee_keypair = load_execution_e2ee_private_key(
                                        store_ref,
                                        self.owner_id,
                                        execution_id,
                                        fallback_privkey_raw=fallback_privkey_raw,
                                    )
                                decrypt_ciphertext_file_to_artifact_store(
                                    cipher_path=cipher_path,
                                    objects=objects,
                                    key=key,
                                    owner_id=self.owner_id,
                                    execution_id=execution_id,
                                    filename=item["filename"],
                                    plain_size=item["size_bytes"],
                                    e2ee_meta=item["e2ee"],
                                    recipient_priv_raw=e2ee_keypair[0],
                                    recipient_pub_raw=e2ee_keypair[1],
                                )
                            except OutputE2EEError as exc:
                                raise MCPError(str(exc)) from exc
                        verified = objects.verify(key, self.owner_id, execution_id)
                        staging.cleanup(key)
                    else:
                        inline_b64 = inline_map.get(str(index)) if offset == 0 else None
                        if isinstance(inline_b64, str) and 0 < item['size_bytes'] <= _INLINE_ARTIFACT_MAX_BYTES:
                            try:
                                inline_chunk = base64.b64decode(inline_b64, validate=True)
                            except (ValueError, TypeError):
                                inline_chunk = b""
                            if len(inline_chunk) == item['size_bytes']:
                                offset = objects.append(key, self.owner_id, execution_id, 0, inline_chunk)
                                inline_reads += 1
                        if offset < item['size_bytes'] and tunnel_lease is not None:
                            offset, streamed_reads = self._stream_tunnel_artifact_chunks(
                                tunnel_lease,
                                execution_id,
                                index,
                                item['size_bytes'],
                                objects,
                                key,
                                offset,
                            )
                            chunk_reads += streamed_reads
                        while offset < item['size_bytes']:
                            chunk_reads += 1
                            reply = self._exec_code_on_handle(
                                handle,
                                session,
                                str(uuid.uuid4()),
                                build_chunk_code(execution_id, index, offset),
                            )
                            if not isinstance(reply, dict) or reply.get('execution_id') != execution_id or reply.get('offset') != offset:
                                raise MCPError('artifact chunk identity mismatch')
                            try:
                                chunk = base64.b64decode(reply['content'], validate=True)
                            except (KeyError, ValueError, TypeError) as exc:
                                raise MCPError('artifact chunk encoding invalid') from exc
                            if not chunk or len(chunk) > 1024**2:
                                raise MCPError('artifact chunk size invalid')
                            try:
                                offset = objects.append(key, self.owner_id, execution_id, offset, chunk)
                            except ValueError as exc:
                                raise MCPError(str(exc)) from exc
                        verified = objects.verify(key, self.owner_id, execution_id)
                    if (job.get("snapshot") or {}).get("creation_api"):
                        verified.update(comfy_node=item.get("comfy_node"), comfy_category=item.get("comfy_category"))
                    local.append(verified)
                if expects_e2ee:
                    scrub_execution_e2ee_private_key(store_ref, self.owner_id, execution_id)
                artifacts = local
            log.info(
                "mcp_poll job=%s state=completed status_poll_s=%.3f artifact_s=%.3f chunks=%d inlined=%d total_s=%.3f",
                job["id"], status_poll_s, time.monotonic() - t_art0, chunk_reads, inline_reads, time.monotonic() - t_poll0,
            )
            return {**evidence, 'state':'completed','artifacts':artifacts,
                    'timings':result.get('timings') or {}}
        if expects_e2ee:
            raise MCPError('E2EE execution requires encrypted artifacts; legacy plaintext outputs rejected')
        outputs = []
        total = 0
        for item in result.get("outputs", []):
            if not isinstance(item, dict) or not isinstance(item.get("content"), str):
                continue
            try:
                content = base64.b64decode(item["content"], validate=True)
            except (ValueError, TypeError) as exc:
                raise MCPError("Colab输出编码无效") from exc
            total += len(content)
            if total > MAX_OUTPUT_BYTES:
                raise MCPError("Colab输出超过100MB上限")
            outputs.append(
                {
                    "filename": str(item.get("filename", "output.bin")),
                    "content": content,
                    "mime": str(item.get("mime", "application/octet-stream")),
                    "metadata": item.get("metadata") if isinstance(item.get("metadata"), dict) else {},
                }
            )
        timings = result.get("timings") if isinstance(result.get("timings"), dict) else {}
        return {**evidence, "state": "completed", "outputs": outputs, "timings": timings}

    def start_model_transfer(self, handle: dict, job: dict, execution_id: str, payload: dict) -> dict:
        execution_id = _uuid4(execution_id)
        if not isinstance(job, dict) or not isinstance(job.get("id"), str):
            raise MCPError("job无效")
        session = self._session(handle, job["id"])
        code = build_model_transfer_bootstrap_code(execution_id, payload)
        result = self._exec_code_on_handle(handle, session, execution_id, code)
        return {
            "execution_id": execution_id,
            "session": session,
            "idempotent": bool(isinstance(result, dict) and result.get("existing")),
            "remote": result if isinstance(result, dict) else {},
        }

    def poll_model_transfer(self, handle: dict, job: dict, execution_id: str) -> dict:
        execution_id = _uuid4(execution_id)
        if not isinstance(job, dict) or not isinstance(job.get("id"), str):
            raise MCPError("job无效")
        session = self._session(handle, job["id"])
        code = build_model_transfer_poll_code(execution_id)
        result = self._exec_code_on_handle(handle, session, str(uuid.uuid4()), code)
        if not isinstance(result, dict):
            raise MCPError("Colab 模型传输状态响应无效")
        if result.get("execution_id") not in {None, execution_id}:
            raise MCPError("Colab 模型传输执行标识不匹配")
        return result

    def cancel_model_transfer(self, handle: dict, job: dict, execution_id: str) -> bool:
        execution_id = _uuid4(execution_id)
        if not isinstance(job, dict) or not isinstance(job.get("id"), str):
            raise MCPError("job无效")
        session = self._session(handle, job["id"])
        code = build_model_transfer_cancel_code(execution_id)
        result = self._exec_code_on_handle(handle, session, str(uuid.uuid4()), code)
        return bool(isinstance(result, dict) and result.get("cancelled"))

    def cleanup_model_transfer(self, handle: dict, job: dict, execution_id: str) -> bool:
        execution_id = _uuid4(execution_id)
        if not isinstance(job, dict) or not isinstance(job.get("id"), str):
            raise MCPError("job无效")
        session = self._session(handle, job["id"])
        code = build_model_transfer_cleanup_code(execution_id)
        result = self._exec_code_on_handle(handle, session, str(uuid.uuid4()), code)
        return bool(isinstance(result, dict) and result.get("cleaned"))

    def close(self) -> None:
        if self._owns_client:
            self.client.close()


__all__ = [
    "MCP_ENDPOINT",
    "MCPError",
    "MCPGPUExecutor",
    "build_bootstrap_code",
    "build_poll_code",
    "build_teardown_code",
    "build_model_transfer_bootstrap_code",
    "build_model_transfer_poll_code",
    "build_model_transfer_cancel_code",
    "build_model_transfer_cleanup_code",
]
