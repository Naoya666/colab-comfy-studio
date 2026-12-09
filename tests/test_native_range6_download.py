"""Tests for 6-way concurrent HTTP Range (206) model downloads, redirect resolution, fallback, and hash optimization."""
from __future__ import annotations

import hashlib
import re
import threading

import httpx
import pytest
from app.config import Settings
from app.gpu import model_sources, native_models

RANGE_REQ_RE = re.compile(r"^bytes=(\d+)-(\d*)$")


class ChunkStream(httpx.SyncByteStream):
    def __init__(self, body: bytes, step: int = 16):
        self.body = body
        self.step = max(1, step)

    def __iter__(self):
        for i in range(0, len(self.body), self.step):
            yield self.body[i : i + self.step]


def _serve_range(req: httpx.Request, body: bytes, *, etag: str = '"v1"') -> httpx.Response:
    rng = req.headers.get("range")
    if rng:
        m = RANGE_REQ_RE.fullmatch(rng)
        assert m, f"unexpected range header: {rng}"
        start = int(m[1])
        end = int(m[2]) if m[2] else len(body) - 1
        end = min(end, len(body) - 1)
        part = body[start : end + 1]
        return httpx.Response(
            206,
            headers={
                "content-length": str(len(part)),
                "content-range": f"bytes {start}-{end}/{len(body)}",
                "content-type": "application/octet-stream",
                "etag": etag,
            },
            stream=ChunkStream(part),
        )
    return httpx.Response(
        200,
        headers={
            "content-length": str(len(body)),
            "content-type": "application/octet-stream",
            "etag": etag,
        },
        stream=ChunkStream(body),
    )


@pytest.fixture
def make_local(tmp_path, monkeypatch):
    monkeypatch.setattr(model_sources, "public_addresses", lambda host: ["8.8.8.8"])
    orig_source = native_models.SourceHTTP
    monkeypatch.setattr(
        native_models,
        "SourceHTTP",
        lambda *args, **kw: orig_source(*args, **kw, resolver=model_sources.public_addresses),
    )
    monkeypatch.setattr(native_models, "RESERVE", 1)
    monkeypatch.setattr(native_models.time, "sleep", lambda _: None)
    instances = []

    def _create(handler, catalog=(), **config):
        lm = native_models.LocalModels(
            tmp_path,
            tmp_path / "models",
            {"catalog": list(catalog), "channel": "internal", **config},
            http=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        instances.append(lm)
        return lm

    yield _create
    for inst in instances:
        inst.executor.shutdown()
        inst.client.close()


def test_settings_and_env_default_to_range6_and_allow_switching(tmp_path, monkeypatch):
    s = Settings(_env_file=None)
    assert s.native_comfy_download_mode == "range6"
    assert s.native_comfy_download_concurrency == 6
    assert s.native_comfy_download_segment_mb == 32
    assert s.native_comfy_download_min_parallel_mb == 32

    monkeypatch.delenv("NATIVE_COMFY_DOWNLOAD_MODE", raising=False)
    monkeypatch.delenv("NATIVE_COMFY_DOWNLOAD_CONCURRENCY", raising=False)
    lm_default = native_models.LocalModels(tmp_path, tmp_path / "m1", {"channel": "c"}, http=httpx.Client())
    try:
        assert lm_default.download_mode == "range6"
        assert lm_default.download_concurrency == 6
        assert lm_default.download_segment_bytes == 32 * 1024**2
        assert lm_default.download_min_parallel_bytes == 32 * 1024**2
    finally:
        lm_default.executor.shutdown()
        lm_default.client.close()

    monkeypatch.setenv("NATIVE_COMFY_DOWNLOAD_MODE", "single")
    monkeypatch.setenv("NATIVE_COMFY_DOWNLOAD_CONCURRENCY", "4")
    monkeypatch.setenv("NATIVE_COMFY_DOWNLOAD_SEGMENT_MB", "16")
    monkeypatch.setenv("NATIVE_COMFY_DOWNLOAD_MIN_PARALLEL_MB", "64")
    lm_env = native_models.LocalModels(tmp_path, tmp_path / "m2", {"channel": "c"}, http=httpx.Client())
    try:
        assert lm_env.download_mode == "single"
        assert lm_env.download_concurrency == 4
        assert lm_env.download_segment_bytes == 16 * 1024**2
        assert lm_env.download_min_parallel_bytes == 64 * 1024**2
    finally:
        lm_env.executor.shutdown()
        lm_env.client.close()


def test_drive_range6_segmented_download_with_pipelined_hash(make_local, tmp_path, monkeypatch):
    payload = bytes((i * 37) % 256 for i in range(4096))
    sha = hashlib.sha256(payload).hexdigest()
    range_headers = []
    lock = threading.Lock()

    def handler(req: httpx.Request) -> httpx.Response:
        assert req.headers["host"] == "www.googleapis.com"
        assert req.headers["authorization"] == "Bearer drive-tok"
        with lock:
            range_headers.append(req.headers.get("range"))
        return _serve_range(req, payload)

    lm = make_local(
        handler,
        download_mode="range6",
        download_concurrency=6,
        download_segment_bytes=512,
        download_min_parallel_bytes=1024,
    )
    # Pipelined verifier should verify every byte in order without needing a post-download file_hashes() re-read.
    monkeypatch.setattr(
        lm,
        "file_hashes",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("pipelined verifier should avoid extra full-file read")),
    )
    target = lm.target("checkpoints", "drive_big.safetensors")
    plan = {"url": None, "sha256": sha, "md5": None, "size": len(payload), "drive": {"drive_file_id": "fid123"}}
    status = {}
    lm.transfer(
        "https://www.googleapis.com/drive/v3/files/fid123?alt=media",
        target,
        plan,
        lambda **kw: status.update(kw),
        drive_token="drive-tok",
    )

    assert target.read_bytes() == payload
    assert status["download_mode"] == "range6"
    assert status["streams"] == 6
    assert range_headers[0] == "bytes=0-0"
    # 4096 / 512 = 8 segments + 1 initial probe = 9 requests
    assert len(range_headers) == 9
    # Hash optimization: md5 was not requested, so cache stores sha256 only (md5=None).
    cached = lm.hashes[target]
    assert cached[1] == sha
    assert cached[3] is None


def test_civitai_resolves_redirect_once_and_refreshes_expired_signed_cdn(make_local, tmp_path):
    payload = bytes((i * 53 + 7) % 256 for i in range(3072))
    sha = hashlib.sha256(payload).hexdigest()
    civitai_hits = []
    cdn_hits = []
    expired_once = [False]
    lock = threading.Lock()

    def handler(req: httpx.Request) -> httpx.Response:
        host = req.headers["host"]
        if host == "civitai.com":
            assert req.headers.get("authorization") == "Bearer civ-secret"
            with lock:
                civitai_hits.append(req.headers.get("range"))
                gen = len(civitai_hits)
            return httpx.Response(
                307,
                headers={"location": f"https://r2.cdn.example/signed/model.bin?sig=gen{gen}"},
            )
        assert host == "r2.cdn.example"
        # Authorization must NEVER leak to redirected CDN host.
        assert "authorization" not in req.headers
        with lock:
            cdn_hits.append((str(req.url), req.headers.get("range")))
            should_expire = (not expired_once[0]) and req.headers.get("range") == "bytes=1024-1535" and "sig=gen1" in str(req.url)
            if should_expire:
                expired_once[0] = True
        if should_expire:
            return httpx.Response(403)
        return _serve_range(req, payload)

    lm = make_local(
        handler,
        tokens={"civitai": "civ-secret"},
        download_mode="range6",
        download_concurrency=6,
        download_segment_bytes=512,
        download_min_parallel_bytes=1024,
    )
    target = lm.target("checkpoints", "civitai_big.safetensors")
    url = "https://civitai.com/api/download/models/999?fileId=123"
    plan = {"url": url, "sha256": sha, "md5": None, "size": len(payload), "drive": None}
    status = {}
    lm.transfer(url, target, plan, lambda **kw: status.update(kw))

    assert target.read_bytes() == payload
    assert status["download_mode"] == "range6"
    # Hit civitai.com only twice total: 1 initial redirect probe + 1 refresh after simulated 403 expiry.
    assert len(civitai_hits) == 2
    assert any("sig=gen2" in u for u, _ in cdn_hits)


def test_range6_fallbacks_cleanly_when_upstream_ignores_or_rejects_range(make_local, tmp_path):
    payload = b"fallback-model-bytes-" * 128
    sha = hashlib.sha256(payload).hexdigest()

    # Case A: upstream ignores Range on probe and returns 200 -> consumes directly in 1 single request.
    calls_200 = []

    def handler_200(req: httpx.Request) -> httpx.Response:
        calls_200.append(req.headers.get("range"))
        return httpx.Response(
            200,
            headers={"content-length": str(len(payload)), "content-type": "application/octet-stream", "etag": '"e1"'},
            stream=ChunkStream(payload),
        )

    lm_a = make_local(
        handler_200,
        download_mode="range6",
        download_concurrency=6,
        download_segment_bytes=512,
        download_min_parallel_bytes=512,
    )
    target_a = lm_a.target("checkpoints", "fallback_200.safetensors")
    status_a = {}
    lm_a.transfer(
        "https://huggingface.co/a/b/resolve/main/a.safetensors",
        target_a,
        {"url": "https://huggingface.co/a/b/resolve/main/a.safetensors", "sha256": sha, "md5": None, "size": len(payload), "drive": None},
        lambda **kw: status_a.update(kw),
    )
    assert target_a.read_bytes() == payload
    assert status_a["download_mode"] == "single"
    assert len(calls_200) == 1

    # Case B: probe returns 501, fallback single-stream succeeds.
    calls_501 = []

    def handler_501(req: httpx.Request) -> httpx.Response:
        calls_501.append(req.headers.get("range"))
        if req.headers.get("range"):
            return httpx.Response(501)
        return _serve_range(req, payload)

    lm_b = make_local(
        handler_501,
        download_mode="range6",
        download_concurrency=6,
        download_segment_bytes=512,
        download_min_parallel_bytes=512,
    )
    target_b = lm_b.target("checkpoints", "fallback_501.safetensors")
    status_b = {}
    lm_b.transfer(
        "https://huggingface.co/a/b/resolve/main/b.safetensors",
        target_b,
        {"url": "https://huggingface.co/a/b/resolve/main/b.safetensors", "sha256": sha, "md5": None, "size": len(payload), "drive": None},
        lambda **kw: status_b.update(kw),
    )
    assert target_b.read_bytes() == payload
    assert status_b["download_mode"] == "single"
    assert calls_501 == ["bytes=0-0", None]


def test_single_mode_env_skips_range_probe(make_local, tmp_path, monkeypatch):
    payload = b"single-mode-bytes-" * 128
    sha = hashlib.sha256(payload).hexdigest()
    seen_ranges = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_ranges.append(req.headers.get("range"))
        return _serve_range(req, payload)

    monkeypatch.setenv("NATIVE_COMFY_DOWNLOAD_MODE", "single")
    lm = make_local(handler, download_min_parallel_bytes=512, download_segment_bytes=512)
    target = lm.target("checkpoints", "single_only.safetensors")
    status = {}
    lm.transfer(
        "https://huggingface.co/a/b/resolve/main/s.safetensors",
        target,
        {"url": "https://huggingface.co/a/b/resolve/main/s.safetensors", "sha256": sha, "md5": None, "size": len(payload), "drive": None},
        lambda **kw: status.update(kw),
    )
    assert target.read_bytes() == payload
    assert status["download_mode"] == "single"
    assert seen_ranges == [None]


def test_range6_rejects_corrupted_bytes_and_optimizes_selective_hashes(make_local, tmp_path):
    payload = b"integrity-check-payload-" * 128
    sha = hashlib.sha256(payload).hexdigest()
    md5 = hashlib.md5(payload).hexdigest()

    # Corrupted payload must fail SHA-256 verification and never publish.
    bad_payload = b"X" + payload[1:]
    lm_bad = make_local(
        lambda req: _serve_range(req, bad_payload),
        download_mode="range6",
        download_concurrency=6,
        download_segment_bytes=512,
        download_min_parallel_bytes=512,
    )
    target_bad = lm_bad.target("checkpoints", "corrupted.safetensors")
    with pytest.raises(native_models.ModelError, match="SHA-256"):
        lm_bad.transfer(
            "https://huggingface.co/a/b/resolve/main/bad.safetensors",
            target_bad,
            {"url": "https://huggingface.co/a/b/resolve/main/bad.safetensors", "sha256": sha, "md5": None, "size": len(payload), "drive": None},
            lambda **_kw: None,
        )
    assert not target_bad.exists()
    assert not list((tmp_path / "model-transfers").glob("*.partial"))

    # MD5-only Drive download skips SHA-256, then on-demand local_hit with SHA-256 computes SHA-256 and keeps MD5.
    lm_md5 = make_local(
        lambda req: _serve_range(req, payload),
        download_mode="range6",
        download_concurrency=6,
        download_segment_bytes=512,
        download_min_parallel_bytes=512,
    )
    target_md5 = lm_md5.target("checkpoints", "md5_only.safetensors")
    lm_md5.transfer(
        "https://www.googleapis.com/drive/v3/files/fid999?alt=media",
        target_md5,
        {"url": None, "sha256": None, "md5": md5, "size": len(payload), "drive": {"drive_file_id": "fid999"}},
        lambda **_kw: None,
        drive_token="drive-tok",
    )
    assert lm_md5.hashes[target_md5][1] is None
    assert lm_md5.hashes[target_md5][3] == md5
    assert lm_md5.local_hit(
        target_md5,
        {"url": None, "sha256": sha, "md5": md5, "size": len(payload), "drive": {"drive_file_id": "fid999"}},
    ) is True
    assert lm_md5.hashes[target_md5][1] == sha
    assert lm_md5.hashes[target_md5][3] == md5
