"""Isolated Colab batch captioning worker for LoRA Training Studio.

This file runs inside a remote Colab runtime and must remain stdlib-only
(optional Pillow/numpy/onnxruntime run inside isolated venv or host image helpers).
Never runs in the control-plane process except for pure formatting helpers.
"""
from __future__ import annotations

import base64
import contextlib
import csv
import fcntl
import io
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

if __package__:
    from . import reverse_models as catalog
    from . import reverse_worker
    from .runtime_worker import DriveCache, _Stages, _status, domain_python_env
else:
    import reverse_models as catalog
    import reverse_worker
    from runtime_worker import DriveCache, _Stages, _status, domain_python_env

_MAX_IMAGE_BYTES = 32 * 1024 * 1024
_MAX_TAIL_LOG_LINES = 100
_MAX_TAIL_LOG_LINE_BYTES = 400
_DRAIN_WAIT_TIMEOUT_SECONDS = 180.0
_LLAMA_STARTUP_TIMEOUT_SECONDS = 240.0
_VLM_MAX_EDGE = 1280
_DRIVE_DOWNLOAD_URL = "https://www.googleapis.com/drive/v3/files/{file_id}?alt=media"
_DRIVE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{10,200}$")
_THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)\?[^\s#]+")
_AUTH_BEARER_RE = re.compile(r"(?i)authorization\s*[:=]\s*bearer\s+\S+")
_SECRET_RE = re.compile(r"(?i)(authorization|bearer|token|secret|password|api[_-]?key|sig)\s*[:= ]\s*\S+")
_GOOGLE_TOK_RE = re.compile(r"ya29\.[A-Za-z0-9._~+/-]+")
_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class CaptionWorkerError(RuntimeError):
    pass


def redact_log_line(line: str) -> str:
    """Strip credentials, tokens, and URL query strings from a worker log line."""
    text = str(line or "").replace("\r", " ").replace("\n", " ").strip()
    text = _URL_QUERY_RE.sub(r"\1?[redacted]", text)
    text = _AUTH_BEARER_RE.sub("Authorization=[redacted]", text)
    text = _SECRET_RE.sub(r"\1=[redacted]", text)
    text = _GOOGLE_TOK_RE.sub("[redacted]", text)
    encoded = text.encode("utf-8", "ignore")
    if len(encoded) > _MAX_TAIL_LOG_LINE_BYTES:
        text = encoded[:_MAX_TAIL_LOG_LINE_BYTES].decode("utf-8", "ignore").rstrip()
    return text


def format_anima_dual_caption(trigger_word: str, wd14_tags: str, vlm_caption: str) -> str:
    """Combine trigger word, WD14 tags, and VLM natural language into canonical anima-dual format.

    Contract: ``<trigger_word>, <wd14_tags_comma_separated>. <vlm_natural_language>``
    (omits ``<trigger_word>`` cleanly if empty; avoids duplicating trigger if already first tag).
    """
    trigger = (trigger_word or "").strip().strip(",. ")
    raw_tags = [seg.strip() for seg in (wd14_tags or "").split(",") if seg.strip()]
    vlm = (vlm_caption or "").strip()

    if trigger:
        norm_trigger = re.sub(r"\s+", " ", trigger).lower()
        deduped_tags = [t for t in raw_tags if re.sub(r"\s+", " ", t).lower() != norm_trigger]
        tag_block = ", ".join([trigger, *deduped_tags]) if deduped_tags else trigger
    else:
        tag_block = ", ".join(raw_tags)

    tag_block = tag_block.rstrip("., ")
    if tag_block and vlm:
        return f"{tag_block}. {vlm}"
    return tag_block or vlm


def format_single_caption(trigger_word: str, text: str, *, prepend_trigger: bool = False) -> str:
    """Format a single-engine caption with optional idempotent trigger word prepending."""
    body = (text or "").strip()
    trigger = (trigger_word or "").strip().strip(",. ")
    if not prepend_trigger or not trigger:
        return body
    if not body:
        return trigger
    norm_trigger = re.sub(r"\s+", " ", trigger).lower()
    first_seg = re.split(r"[,，.\n]+", body, maxsplit=1)[0].strip()
    if re.sub(r"\s+", " ", first_seg).lower() == norm_trigger:
        return body
    return f"{trigger}, {body}"


class _TailLog:
    def __init__(self, max_lines: int = _MAX_TAIL_LOG_LINES) -> None:
        self._max_lines = max_lines
        self._lines: list[str] = []

    def add(self, message: str) -> None:
        cleaned = redact_log_line(message)
        if not cleaned:
            return
        stamp = time.strftime("%H:%M:%S", time.gmtime())
        self._lines.append(f"[{stamp}] {cleaned}")
        if len(self._lines) > self._max_lines:
            self._lines = self._lines[-self._max_lines :]

    def snapshot(self) -> list[str]:
        return list(self._lines)


class _CaptionStages(_Stages):
    def __init__(self, root: Path, tail_log: _TailLog) -> None:
        super().__init__(root)
        self._tail_log = tail_log
        self._processed = 0
        self._total = 0

    def set_counts(self, processed: int, total: int) -> None:
        self._processed = processed
        self._total = total

    def start(self, name: str, *, detail: str | None = None) -> None:
        self.end()
        self._name, self._start = name, time.time()
        if detail:
            self._tail_log.add(detail)
        _status(
            self.root,
            "running",
            stage=name,
            timings=self.timings,
            stage_started=self._start,
            stage_progress=None,
            stage_detail=detail[:200] if detail else None,
            processed_count=self._processed,
            total_count=self._total,
            tail_log=self._tail_log.snapshot(),
        )

    def progress(self, *, progress: float | None = None, detail: str | None = None) -> None:
        if not self._name:
            return
        fields: dict[str, Any] = {
            "stage": self._name,
            "timings": self.timings,
            "stage_started": self._start,
            "processed_count": self._processed,
            "total_count": self._total,
            "tail_log": self._tail_log.snapshot(),
        }
        if progress is not None:
            fields["stage_progress"] = round(max(0.0, min(100.0, float(progress))), 1)
        if detail is not None:
            fields["stage_detail"] = str(detail)[:200]
        _status(self.root, "running", **fields)


def _acquire_root_lock(root: Path):
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    fh = (root / ".reverse.lock").open("a")
    fcntl.flock(fh, fcntl.LOCK_EX)
    return fh


def _append_pending_result(root: Path, record: dict[str, Any]) -> None:
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
    with _acquire_root_lock(root):
        path = root / "pending_results.jsonl"
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            with contextlib.suppress(OSError):
                os.fsync(fh.fileno())


def _read_ack_state(root: Path) -> tuple[int, bool]:
    acked_seq = 0
    ack_path = root / "ack.json"
    if ack_path.is_file():
        with contextlib.suppress(OSError, ValueError, TypeError):
            doc = json.loads(ack_path.read_text(encoding="utf-8"))
            if isinstance(doc, dict):
                acked_seq = max(0, int(doc.get("acked_seq") or 0))
    finished = (root / "finish.flag").exists() or (root / ".caption-cancelled").exists()
    return acked_seq, finished


def _prune_pending_results(root: Path, acked_seq: int) -> None:
    if acked_seq <= 0:
        return
    with _acquire_root_lock(root):
        path = root / "pending_results.jsonl"
        if not path.is_file():
            return
        kept: list[str] = []
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            try:
                obj = json.loads(raw_line)
                if int(obj.get("seq") or 0) > acked_seq:
                    kept.append(raw_line)
            except (ValueError, TypeError):
                continue
        tmp = path.with_name("pending_results.jsonl.tmp")
        tmp.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
        os.replace(tmp, path)


def _is_cancelled(root: Path) -> bool:
    return (root / ".caption-cancelled").exists() or (root / "finish.flag").exists()


class _TokenRefresher:
    """In-memory Drive token holder with hot reload from 0600 drive_token.secret."""

    def __init__(self, root: Path, initial_token: str | None) -> None:
        self._root = root
        self._secret_path = root / "drive_token.secret"
        self._token = (initial_token or "").strip() or None
        self._last_mtime = 0.0

    def current(self) -> str | None:
        self._reload_if_newer()
        return self._token

    def force_reload(self) -> str | None:
        self._last_mtime = 0.0
        self._reload_if_newer()
        return self._token

    def _reload_if_newer(self) -> None:
        try:
            st = self._secret_path.stat()
        except OSError:
            return
        if st.st_mtime <= self._last_mtime:
            return
        try:
            val = self._secret_path.read_text(encoding="utf-8").strip()
            if val:
                self._token = val
                self._last_mtime = st.st_mtime
        except OSError:
            pass

    def cleanup(self) -> None:
        with contextlib.suppress(OSError):
            self._secret_path.unlink(missing_ok=True)
        self._token = None


def _http_get_bytes(url: str, *, headers: dict[str, str] | None = None, timeout: float = 45.0) -> bytes:
    req = urllib.request.Request(url, headers=headers or {}, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        chunks: list[bytes] = []
        total = 0
        while True:
            piece = resp.read(256 * 1024)
            if not piece:
                break
            total += len(piece)
            if total > _MAX_IMAGE_BYTES:
                raise CaptionWorkerError("caption_image_too_large")
            chunks.append(piece)
        return b"".join(chunks)


def _download_item_bytes(item: dict[str, Any], token_holder: _TokenRefresher) -> bytes:
    """Download image via signed public URL (preferred) or short-lived Drive access token."""
    signed_url = str(item.get("download_url") or "").strip()
    if signed_url:
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                return _http_get_bytes(signed_url, timeout=45.0)
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code in {401, 403, 404, 410}:
                    raise CaptionWorkerError(f"download_http_{exc.code}") from exc
                time.sleep(min(4.0, 1.0 * (attempt + 1)))
            except (urllib.error.URLError, OSError, TimeoutError) as exc:
                last_exc = exc
                time.sleep(min(4.0, 1.0 * (attempt + 1)))
        raise CaptionWorkerError(f"download_failed:{type(last_exc).__name__}")

    file_id = str(item.get("drive_file_id") or "").strip()
    if not _DRIVE_ID_RE.match(file_id):
        raise CaptionWorkerError("invalid_drive_file_id")
    url = _DRIVE_DOWNLOAD_URL.format(file_id=file_id)
    last_exc = None
    for attempt in range(4):
        token = token_holder.current()
        if not token:
            raise CaptionWorkerError("drive_token_missing")
        try:
            return _http_get_bytes(url, headers={"Authorization": f"Bearer {token}"}, timeout=60.0)
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if exc.code == 401:
                # Wait briefly for control plane token refresh on next poll cycle
                for _ in range(15):
                    time.sleep(1.0)
                    new_tok = token_holder.force_reload()
                    if new_tok and new_tok != token:
                        break
                continue
            if exc.code in {403, 404}:
                raise CaptionWorkerError(f"drive_http_{exc.code}") from exc
            time.sleep(min(6.0, 1.5 * (attempt + 1)))
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_exc = exc
            time.sleep(min(6.0, 1.5 * (attempt + 1)))
    raise CaptionWorkerError(f"drive_download_failed:{type(last_exc).__name__}")


def _prepare_vlm_image_data_url(raw: bytes, rgba_bg_color: str = "#FFFFFF") -> str:
    """Normalize image (EXIF transpose, RGBA composite, resize <=1280px JPEG) for llama-server."""
    try:
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(raw)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in {"RGBA", "LA"} or (img.mode == "P" and "transparency" in img.info):
                bg_rgb = (0, 0, 0) if (rgba_bg_color or "").strip().upper() == "#000000" else (255, 255, 255)
                rgba = img.convert("RGBA")
                canvas = Image.new("RGB", rgba.size, bg_rgb)
                canvas.paste(rgba, mask=rgba.getchannel("A"))
                rgb = canvas
            else:
                rgb = img.convert("RGB")
            if max(rgb.size) > _VLM_MAX_EDGE:
                rgb.thumbnail((_VLM_MAX_EDGE, _VLM_MAX_EDGE), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=90)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}"
    except Exception:
        mime = "image/png" if raw.startswith(b"\x89PNG") else "image/webp" if raw[:4] == b"RIFF" else "image/jpeg"
        b64 = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{b64}"


# ── Persistent WD14 Batch Daemon (runs inside isolated wd14-venv) ─────────────


def _wd14_batch_daemon(model_path: str, csv_path: str, params_json: str) -> None:
    """Load ONNX WD14 model once and process JSON-line image paths over stdin/stdout."""
    import numpy as np
    import onnxruntime
    from PIL import Image, ImageOps

    params = json.loads(params_json)
    options = onnxruntime.SessionOptions()
    options.intra_op_num_threads = min(4, os.cpu_count() or 1)
    session = onnxruntime.InferenceSession(model_path, sess_options=options, providers=["CPUExecutionProvider"])
    input_spec = session.get_inputs()[0]
    size = int(input_spec.shape[1])
    with open(csv_path, encoding="utf8", newline="") as stream:
        labels = list(csv.DictReader(stream))

    sys.stdout.write(json.dumps({"ready": True}) + "\n")
    sys.stdout.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            img_path = req["image_path"]
            bg_hex = str(req.get("rgba_bg_color") or "#FFFFFF").strip().upper()
            bg_rgb = (0, 0, 0) if bg_hex == "#000000" else (255, 255, 255)
            with Image.open(img_path) as image:
                image = ImageOps.exif_transpose(image)
                if image.mode in {"RGBA", "LA"} or (image.mode == "P" and "transparency" in image.info):
                    rgba = image.convert("RGBA")
                    rgb = Image.new("RGB", rgba.size, bg_rgb)
                    rgb.paste(rgba, mask=rgba.getchannel("A"))
                else:
                    rgb = image.convert("RGB")
                rgb.thumbnail((size, size), Image.Resampling.BICUBIC)
                canvas = Image.new("RGB", (size, size), bg_rgb)
                canvas.paste(rgb, ((size - rgb.width) // 2, (size - rgb.height) // 2))
                pixels = np.ascontiguousarray(np.asarray(canvas, dtype=np.float32)[:, :, ::-1][None, ...])
            probabilities = session.run(None, {input_spec.name: pixels})[0][0]
            if len(probabilities) != len(labels):
                raise RuntimeError("reverse_wd14_tag_mismatch")
            selected = catalog.select_wd14_tags(labels, probabilities, params)
            resp = {"ok": True, "tags_text": selected.get("tags_text", "")}
        except Exception as exc:
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:240]}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


class _PersistentWd14Runner:
    """Manages a single long-lived WD14 ONNX subprocess for batch tagging."""

    def __init__(self, python_bin: Path, model_files: list[Path], wd14_params: dict[str, Any]) -> None:
        self._proc = subprocess.Popen(
            [
                str(python_bin),
                __file__,
                "--wd14-batch-daemon",
                str(model_files[0]),
                str(model_files[1]),
                json.dumps(wd14_params),
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=domain_python_env(python_bin.parent.parent),
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            stderr_txt = self._proc.stderr.read()[:300] if self._proc.stderr else ""
            self.close()
            raise CaptionWorkerError(f"wd14_daemon_start_failed:{redact_log_line(stderr_txt)}")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            self.close()
            raise CaptionWorkerError("wd14_daemon_not_ready")

    def tag_file(self, image_path: Path, rgba_bg_color: str = "#FFFFFF") -> str:
        if self._proc.poll() is not None or self._proc.stdin is None or self._proc.stdout is None:
            raise CaptionWorkerError("wd14_daemon_exited")
        req = json.dumps({"image_path": str(image_path), "rgba_bg_color": rgba_bg_color}) + "\n"
        self._proc.stdin.write(req)
        self._proc.stdin.flush()
        resp_line = self._proc.stdout.readline()
        if not resp_line:
            raise CaptionWorkerError("wd14_daemon_eof")
        resp = json.loads(resp_line)
        if not resp.get("ok"):
            raise CaptionWorkerError(str(resp.get("error") or "wd14_infer_failed"))
        return str(resp.get("tags_text") or "").strip()

    def close(self) -> None:
        if self._proc.poll() is None:
            with contextlib.suppress(OSError):
                if self._proc.stdin:
                    self._proc.stdin.close()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=2.0)


# ── Persistent llama-server Runner (CUDA T4) ──────────────────────────────────


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _find_llama_server(runtime_dir: Path) -> tuple[Path, dict[str, str]]:
    cli_path, env = reverse_worker._llama_runtime(runtime_dir)
    target = runtime_dir / "llama-cpp" / catalog.LLAMA_TAG
    server = next(target.rglob("llama-server"), None)
    if not server:
        # Check sibling of llama-mtmd-cli
        cand = cli_path.with_name("llama-server")
        if cand.is_file():
            server = cand
    if not server:
        raise CaptionWorkerError("llama_server_binary_missing")
    return server, env


class _PersistentLlamaServer:
    """Manages a local 127.0.0.1 llama-server instance loaded once for the entire batch."""

    def __init__(
        self,
        server_bin: Path,
        env: dict[str, str],
        model_files: list[Path],
        log_path: Path,
    ) -> None:
        self._port = _pick_free_port()
        self._base_url = f"http://127.0.0.1:{self._port}"
        self._log_fh = log_path.open("ab")
        cmd = [
            str(server_bin),
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
            "-m",
            str(model_files[0]),
            "--mmproj",
            str(model_files[1]),
            "--device",
            "CUDA0",
            "--n-gpu-layers",
            "99",
            "--ctx-size",
            "4096",
            "--no-warmup",
            "--parallel",
            "1",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
        try:
            self._wait_ready()
        except BaseException:
            self.close()
            raise

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + _LLAMA_STARTUP_TIMEOUT_SECONDS
        health_url = f"{self._base_url}/health"
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise CaptionWorkerError(f"llama_server_exited_{self._proc.returncode}")
            try:
                with _NO_PROXY_OPENER.open(urllib.request.Request(health_url, method="GET"), timeout=3.0) as resp:
                    if resp.status == 200:
                        body = json.loads(resp.read(65536).decode("utf-8", "replace"))
                        if isinstance(body, dict) and body.get("status") in {"ok", "no slot available"}:
                            return
                        if resp.status == 200 and not isinstance(body, dict):
                            return
            except urllib.error.HTTPError as exc:
                # 503 means model is still loading
                if exc.code != 503:
                    pass
            except (urllib.error.URLError, OSError, ValueError):
                pass
            time.sleep(0.5)
        raise CaptionWorkerError("llama_server_start_timeout")

    def caption_image(
        self,
        image_bytes: bytes,
        *,
        system_prompt: str,
        user_prompt: str,
        rgba_bg_color: str = "#FFFFFF",
    ) -> str:
        if self._proc.poll() is not None:
            raise CaptionWorkerError(f"llama_server_crashed_{self._proc.returncode}")
        data_url = _prepare_vlm_image_data_url(image_bytes, rgba_bg_color)
        req_body = {
            "model": "local-vlm",
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_url}},
                        {"type": "text", "text": user_prompt},
                    ],
                },
            ],
            "max_tokens": 512,
            "temperature": 0.4,
            "top_p": 0.9,
            "repeat_penalty": 1.05,
            "stream": False,
        }
        payload_bytes = json.dumps(req_body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self._base_url}/v1/chat/completions",
            data=payload_bytes,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _NO_PROXY_OPENER.open(req, timeout=180.0) as resp:
            doc = json.loads(resp.read(2 * 1024 * 1024).decode("utf-8", "replace"))
        choices = doc.get("choices") if isinstance(doc, dict) else None
        if not isinstance(choices, list) or not choices:
            raise CaptionWorkerError("vlm_empty_choices")
        message = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str):
            raise CaptionWorkerError("vlm_empty_content")
        cleaned = _THINK_TAG_RE.sub("", content).strip()
        if not cleaned:
            raise CaptionWorkerError("vlm_empty_caption")
        return cleaned

    def close(self) -> None:
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait(timeout=3.0)
        finally:
            with contextlib.suppress(OSError):
                self._log_fh.close()


# ── Main Batch Execution Loop ─────────────────────────────────────────────────


def _ensure_models(
    unique_keys: list[str],
    models_root: Path,
    cache: DriveCache | None,
    download_priority: str,
    stages: _CaptionStages,
) -> tuple[dict[str, list[Path]], list[tuple[str, str]]]:
    paths_by_key: dict[str, list[Path]] = {}
    missing: list[tuple[str, dict[str, Any], Path]] = []
    for key in unique_keys:
        target = models_root / key
        target.mkdir(parents=True, exist_ok=True)
        key_paths = [target / item["filename"] for item in catalog.MODELS[key]["artifacts"]]
        paths_by_key[key] = key_paths
        for item, path in zip(catalog.MODELS[key]["artifacts"], key_paths):
            if not reverse_worker._verified(path, item):
                missing.append((key, item, path))
    pending_backfill: list[tuple[str, str]] = []
    stages.start(
        "caption_download_model" if missing else "caption_model_reuse",
        detail="正在下载并校验打标模型…" if missing else "已命中本地打标模型缓存",
    )
    if missing:
        total_missing_bytes = sum(item["expected_bytes"] for _, item, _ in missing)
        reverse_worker._space(models_root, total_missing_bytes)
        completed_bytes = 0
        for key, item, path in missing:
            cache_key = f"{key}/{path.name}"

            def _report(received: int, total: int, filename: str, *, source: str = "http", _done: int = completed_bytes):
                overall = (
                    (_done + min(received, total)) / total_missing_bytes * 100.0
                    if total_missing_bytes > 0
                    else 100.0
                )
                verb = "正在从 Drive 缓存拉取" if source == "drive" else "正在下载"
                stages.progress(
                    progress=overall,
                    detail=f"{verb} {filename}（{reverse_worker._format_bytes_pair(received, total)}）",
                )

            if not reverse_worker._download(
                item,
                path,
                cache,
                cache_key,
                on_progress=_report,
                download_priority=download_priority,
            ):
                pending_backfill.append((cache_key, str(path)))
            completed_bytes += item["expected_bytes"]
    return paths_by_key, pending_backfill


def _wait_for_drain(root: Path, final_seq: int, tail_log: _TailLog, stages: _CaptionStages) -> None:
    """Wait until control plane acknowledges final_seq (or sends finish/cancel) before exiting."""
    tail_log.add(f"全部 {final_seq} 张图片已处理完毕，等待控制面确认落库…")
    _status(
        root,
        "draining",
        stage="caption_draining",
        timings=stages.timings,
        final_seq=final_seq,
        processed_count=final_seq,
        total_count=final_seq,
        stage_progress=100.0,
        stage_detail=f"等待控制面确认全部 {final_seq} 条结果落库…",
        tail_log=tail_log.snapshot(),
    )
    deadline = time.monotonic() + _DRAIN_WAIT_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        acked_seq, finished = _read_ack_state(root)
        if acked_seq >= final_seq or finished:
            if acked_seq > 0:
                _prune_pending_results(root, acked_seq)
            tail_log.add(f"控制面已确认 acked_seq={acked_seq}/{final_seq}，收口退出")
            return
        time.sleep(0.4)
    tail_log.add("等待控制面确认超时，保留 pending_results.jsonl 并安全退出")


def run(payload: dict[str, Any], root: Path, secrets: dict[str, Any] | None = None) -> None:
    tail_log = _TailLog()
    stages = _CaptionStages(root, tail_log)
    secrets = secrets if isinstance(secrets, dict) else {}
    token_holder = _TokenRefresher(root, secrets.get("drive_token"))
    tmp_images_dir = root / "tmp_images"
    wd14_runner: _PersistentWd14Runner | None = None
    llama_server: _PersistentLlamaServer | None = None
    items = list(payload.get("items") or [])
    total = len(items)
    stages.set_counts(0, total)
    processed_seq = 0

    try:
        engine = str(payload.get("engine") or "").strip()
        wd14_model_key = payload.get("wd14_model_key")
        vlm_model_key = payload.get("vlm_model_key")
        unique_keys: list[str] = []
        for k in (wd14_model_key, vlm_model_key):
            if k and k in catalog.MODELS and k not in unique_keys:
                unique_keys.append(k)
        if not unique_keys:
            raise CaptionWorkerError("caption_engine_invalid")
        selected_models = [catalog.MODELS[k] for k in unique_keys]
        need_vlm = any(m["engine"] == "llama_cpp_vlm" for m in selected_models)
        need_wd14 = any(m["engine"] == "onnx_wd14" for m in selected_models)

        runtime = root.parent / "reverse"
        models_dir = root.parent / "reverse-models"
        runtime.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)
        tmp_images_dir.mkdir(mode=0o700, parents=True, exist_ok=True)

        stages.start("caption_prepare_runtime", detail=f"正在准备批量打标运行环境（{engine}）…")
        wd14_python: Path | None = None
        llama_server_bin: Path | None = None
        llama_env: dict[str, str] | None = None
        if need_vlm:
            llama_server_bin, llama_env = _find_llama_server(runtime)
        if need_wd14:
            wd14_python = reverse_worker._wd14_runtime(runtime)

        drive_cache_cfg = secrets.get("drive_cache")
        cache = None
        if isinstance(drive_cache_cfg, dict) and drive_cache_cfg.get("access_token") and drive_cache_cfg.get("folder_id"):
            with contextlib.suppress(RuntimeError, KeyError, TypeError, ValueError):
                cache = DriveCache(drive_cache_cfg["access_token"], drive_cache_cfg["folder_id"])

        download_priority = "external_first" if payload.get("download_priority") == "external_first" else "drive_first"
        paths_by_key, pending_backfill = _ensure_models(unique_keys, models_dir, cache, download_priority, stages)

        stages.start("caption_free_memory", detail="正在核验算力显存与空闲状态…")
        reverse_worker._free_comfy(bool(payload.get("borrowed_native")), need_vlm)
        reverse_worker._hardware(selected_models, payload["effective_spec"])

        stages.start("caption_load_model", detail="正在常驻加载打标模型…")
        wd14_params = dict(payload.get("wd14_params") or catalog.WD14_DEFAULTS)
        if need_wd14 and wd14_python is not None and wd14_model_key:
            tail_log.add(f"启动常驻 WD14 进程：{wd14_model_key}")
            wd14_runner = _PersistentWd14Runner(wd14_python, paths_by_key[wd14_model_key], wd14_params)
        if need_vlm and llama_server_bin is not None and llama_env is not None and vlm_model_key:
            tail_log.add(f"启动常驻 llama-server：{vlm_model_key}")
            llama_server = _PersistentLlamaServer(
                llama_server_bin,
                llama_env,
                paths_by_key[vlm_model_key],
                root / "llama_server.log",
            )

        flush_size = max(1, int(payload.get("flush_size") or 5))
        trigger_word = str(payload.get("trigger_word") or "").strip()
        prepend_trigger = bool(payload.get("prepend_trigger", False))
        rgba_bg_color = str(payload.get("rgba_bg_color") or "#FFFFFF")
        system_prompt = str(
            payload.get("system_prompt")
            or "You are a precise dataset captioner for image generation model training. Describe only clearly visible elements concisely and accurately. Output only the caption text without preamble."
        )
        user_prompt = str(
            payload.get("user_prompt")
            or "Describe the subject, pose, clothing, composition, lighting, colors, and background."
        )

        stages.start("caption_infer", detail=f"开始批量打标（共 {total} 张）…")
        for idx, item in enumerate(items, start=1):
            if _is_cancelled(root):
                tail_log.add(f"收到停止信号，已完成 {processed_seq}/{total} 张，停止后续推理")
                break
            item_id = str(item.get("item_id") or "")
            filename = str(item.get("filename") or item_id)
            seq = idx
            tmp_file = tmp_images_dir / f"{seq}_{re.sub(r'[^A-Za-z0-9._-]', '_', item_id)}.bin"
            try:
                raw_bytes = _download_item_bytes(item, token_holder)
                wd14_tags_text: str | None = None
                vlm_caption_text: str | None = None
                if wd14_runner is not None:
                    tmp_file.write_bytes(raw_bytes)
                    wd14_tags_text = wd14_runner.tag_file(tmp_file, rgba_bg_color=rgba_bg_color)
                if llama_server is not None:
                    vlm_caption_text = llama_server.caption_image(
                        raw_bytes,
                        system_prompt=system_prompt,
                        user_prompt=user_prompt,
                        rgba_bg_color=rgba_bg_color,
                    )
                if engine == "anima-dual":
                    final_caption = format_anima_dual_caption(
                        trigger_word, wd14_tags_text or "", vlm_caption_text or ""
                    )
                elif wd14_runner is not None and llama_server is None:
                    final_caption = format_single_caption(
                        trigger_word, wd14_tags_text or "", prepend_trigger=prepend_trigger
                    )
                else:
                    final_caption = format_single_caption(
                        trigger_word, vlm_caption_text or "", prepend_trigger=prepend_trigger
                    )
                record = {
                    "seq": seq,
                    "item_id": item_id,
                    "caption": final_caption,
                    "wd14_tags": wd14_tags_text,
                    "vlm_caption": vlm_caption_text,
                    "error": None,
                }
                _append_pending_result(root, record)
                processed_seq = seq
                if seq == 1 or seq % flush_size == 0 or seq == total:
                    tail_log.add(f"[{seq}/{total}] 已完成 {filename}")
            except Exception as item_exc:
                err_text = redact_log_line(f"{type(item_exc).__name__}: {item_exc}")
                tail_log.add(f"[{seq}/{total}] 跳过失败项 {filename}（{err_text}）")
                _append_pending_result(
                    root,
                    {
                        "seq": seq,
                        "item_id": item_id,
                        "caption": None,
                        "wd14_tags": None,
                        "vlm_caption": None,
                        "error": err_text[:240],
                    },
                )
                processed_seq = seq
            finally:
                with contextlib.suppress(OSError):
                    tmp_file.unlink(missing_ok=True)

            stages.set_counts(processed_seq, total)
            if processed_seq % flush_size == 0 or processed_seq == total or processed_seq == 1:
                pct = (processed_seq / total * 100.0) if total > 0 else 100.0
                stages.progress(progress=pct, detail=f"批量打标进度：{processed_seq}/{total}")

        # Release inference subprocesses and temp inputs BEFORE drain wait so VRAM/disk are clean immediately
        if llama_server is not None:
            llama_server.close()
            llama_server = None
        if wd14_runner is not None:
            wd14_runner.close()
            wd14_runner = None
        shutil.rmtree(tmp_images_dir, ignore_errors=True)
        token_holder.cleanup()

        if pending_backfill and isinstance(drive_cache_cfg, dict):
            reverse_worker._launch_backfill(root, drive_cache_cfg, pending_backfill)

        stages.end()
        cached_keys = [
            key
            for key, m in catalog.MODELS.items()
            if m.get("artifacts")
            and all(reverse_worker._receipt(models_dir / key / a["filename"]).is_file() for a in m["artifacts"])
        ]
        if _is_cancelled(root):
            _status(
                root,
                "cancelled",
                stage="caption_infer",
                timings=stages.timings,
                final_seq=processed_seq,
                processed_count=processed_seq,
                total_count=total,
                stage_progress=None,
                stage_detail="已停止批量打标",
                tail_log=tail_log.snapshot(),
                cached_reverse_models=cached_keys,
            )
            return

        _wait_for_drain(root, processed_seq, tail_log, stages)
        _status(
            root,
            "completed",
            stage="caption_infer",
            timings=stages.timings,
            final_seq=processed_seq,
            processed_count=processed_seq,
            total_count=total,
            stage_progress=100.0,
            stage_detail=f"批量打标完成（{processed_seq}/{total}）",
            tail_log=tail_log.snapshot(),
            cached_reverse_models=cached_keys,
        )
    except Exception as exc:
        stages.end()
        code = str(exc) if isinstance(exc, (CaptionWorkerError, reverse_worker.ReverseError)) else "caption_worker_failed"
        detail = redact_log_line(f"{type(exc).__name__}: {exc}")
        tail_log.add(f"批量打标异常终止：{code}")
        _status(
            root,
            "failed",
            error_code=code[:120],
            error_message=detail[:300],
            final_seq=processed_seq if processed_seq > 0 else None,
            processed_count=processed_seq,
            total_count=total,
            timings=stages.timings,
            stage_progress=None,
            stage_detail=None,
            tail_log=tail_log.snapshot(),
        )
    finally:
        if llama_server is not None:
            with contextlib.suppress(Exception):
                llama_server.close()
        if wd14_runner is not None:
            with contextlib.suppress(Exception):
                wd14_runner.close()
        with contextlib.suppress(OSError):
            shutil.rmtree(tmp_images_dir, ignore_errors=True)
        token_holder.cleanup()


def _install_sigterm_handler(root: Path) -> None:
    def _handle(_signum, _frame):
        with contextlib.suppress(OSError):
            (root / ".caption-cancelled").touch()

    with contextlib.suppress(ValueError, OSError):
        signal.signal(signal.SIGTERM, _handle)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--wd14-batch-daemon"]:
        _wd14_batch_daemon(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        root_dir = Path(sys.argv[1]).resolve()
        _install_sigterm_handler(root_dir)
        payload_doc = json.loads((root_dir / "payload.json").read_text(encoding="utf-8"))
        secrets_doc: dict[str, Any] = {}
        with contextlib.suppress(ValueError, OSError):
            raw_stdin = sys.stdin.read()
            if raw_stdin.strip():
                secrets_doc = json.loads(raw_stdin)
        run(payload_doc, root_dir, secrets_doc)
