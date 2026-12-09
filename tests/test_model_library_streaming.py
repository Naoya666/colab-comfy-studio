"""Tests for zero-disk 16 MiB (256 KiB aligned) streaming model downloads into Google Drive."""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import struct
from collections import namedtuple
from contextlib import contextmanager

import httpx
import pytest
from app.config import settings
from app.db import Store
from app.gpu import model_library
from app.gpu.drive import _DriveTransportError
from app.gpu.model_library import (
    CHUNK_ALIGNMENT,
    STREAM_UPLOAD_CHUNK,
    ModelLibrary,
    ModelTransfer,
    stream_upload_chunk_size,
)
from app.gpu.model_sources import ModelError, SourceHTTP
from app.gpu.repository import Repository
from cryptography.fernet import Fernet

_DiskUsage = namedtuple("_DiskUsage", ["total", "used", "free"])


def _make_safetensors_payload(size: int, seed: bytes = b"ST") -> bytes:
    """Create a deterministic safetensors-like binary payload of exact size."""
    header = b'{"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}'
    prefix = struct.pack("<Q", len(header)) + header
    assert size > len(prefix)
    rem = size - len(prefix)
    # Build varied non-repeating blocks so SHA-256 detects any shift/duplication
    body = bytearray()
    idx = 0
    while len(body) < rem:
        block = hashlib.sha256(seed + idx.to_bytes(4, "big")).digest()
        body.extend(block)
        idx += 1
    return prefix + bytes(body[:rem])


class StreamingFakeDrive:
    """Stateful Google Drive Resumable Upload test double enforcing 256 KiB chunk rules."""

    _owns_client = False
    base_url = "https://www.googleapis.com/drive/v3"
    upload_url = "https://www.googleapis.com/upload/drive/v3"

    def __init__(self, *, partial_ack_once: int | None = None, fail_modes: list[str] | None = None):
        self.files: dict[str, dict] = {}
        self.contents: dict[str, bytes] = {}
        self.sessions: dict[str, dict] = {}
        self.sessions_created = 0
        self.aborted_sessions: list[str] = []
        self.trashed_ids: list[str] = []
        self.patched_calls: list[dict] = []
        self.put_ranges: list[str] = []
        self._seq = 0
        self._partial_ack_once = partial_ack_once
        self._fail_modes = list(fail_modes or [])
        self.google = self

    def access_token(self, purpose: str) -> str:
        assert purpose == "drive"
        return "ya29.fake-drive-token"

    def model_cache(self) -> dict:
        return {"folder_id": "folder-models", "access_token": "ya29.fake-drive-token"}

    def _folder(self, name: str, parent: str) -> str:
        return f"{parent}/{name}"

    def _cached_folder(self, key: str, name: str, parent: str) -> str:
        return f"folder-models/{key}"

    @staticmethod
    def _q(val: str) -> str:
        return val

    def _ensure_ok(self, response: httpx.Response, action: str) -> dict:
        if response.status_code >= 300:
            raise ModelError(f"Drive {action}失败（HTTP {response.status_code}）")
        return response.json()

    def seed_existing(self, file_id: str, data: bytes, *, parent: str | None = None, include_sha256: bool = True) -> dict:
        sha = hashlib.sha256(data).hexdigest()
        md5 = hashlib.md5(data, usedforsecurity=False).hexdigest()
        actual_parent = parent or f"folder-models/by-sha256/{sha[:2]}"
        entry = {
            "id": file_id,
            "name": sha,
            "size": str(len(data)),
            "mimeType": "application/octet-stream",
            "trashed": False,
            "md5Checksum": md5,
            "parents": [actual_parent],
            "appProperties": {"sha256": sha, "size": str(len(data))},
        }
        if include_sha256:
            entry["sha256Checksum"] = sha
        self.files[file_id] = entry
        self.contents[file_id] = data
        return entry

    def _commit_session(self, session: dict) -> dict:
        raw = bytes(session["buf"])
        fid = session["file_id"]
        sha = hashlib.sha256(raw).hexdigest()
        md5 = hashlib.md5(raw, usedforsecurity=False).hexdigest()
        entry = {
            "id": fid,
            "name": session["meta"]["name"],
            "size": str(len(raw)),
            "mimeType": "application/octet-stream",
            "trashed": False,
            "md5Checksum": md5,
            "sha256Checksum": sha,
            "parents": list(session["meta"].get("parents") or []),
            "appProperties": dict(session["meta"].get("appProperties") or {}),
        }
        self.files[fid] = entry
        self.contents[fid] = raw
        session["committed"] = entry
        return entry

    def _request(self, method: str, url: str, *, params=None, content=None, headers=None, json_body=None, retryable=True):
        params = params or {}
        headers = headers or {}
        if method == "GET" and url.endswith("/files/generateIds"):
            self._seq += 1
            return httpx.Response(200, json={"ids": [f"drv_{self._seq}"]})

        if method == "GET" and url.endswith("/files"):
            q = params.get("q", "")
            matched = []
            for entry in self.files.values():
                if entry.get("trashed"):
                    continue
                if f"name = '{entry['name']}'" in q:
                    parent_ok = any(f"'{p}' in parents" in q for p in entry.get("parents") or [])
                    if parent_ok or "in parents" not in q:
                        matched.append(entry)
            return httpx.Response(200, json={"files": matched})

        if method == "GET" and "/files/" in url:
            fid = url.rsplit("/files/", 1)[1]
            entry = self.files.get(fid)
            if not entry:
                return httpx.Response(404, json={"error": {"message": "not found"}})
            return httpx.Response(200, json=entry)

        if method == "POST" and url.startswith(self.upload_url + "/files"):
            self.sessions_created += 1
            fid = json_body["id"]
            location = f"https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=sess_{self.sessions_created}"
            self.sessions[location] = {
                "file_id": fid,
                "meta": dict(json_body),
                "buf": bytearray(),
                "committed": None,
                "aborted": False,
                "expired": False,
            }
            return httpx.Response(200, headers={"location": location})

        if method == "DELETE" and url in self.sessions:
            self.sessions[url]["aborted"] = True
            self.aborted_sessions.append(url)
            return httpx.Response(499)

        if method == "PATCH" and "/files/" in url:
            fid = url.rsplit("/files/", 1)[1]
            entry = self.files.get(fid)
            if not entry:
                return httpx.Response(404, json={})
            if json_body and json_body.get("trashed") is True:
                entry["trashed"] = True
                self.trashed_ids.append(fid)
                return httpx.Response(200, json=entry)
            if json_body:
                if "name" in json_body:
                    entry["name"] = json_body["name"]
                if "appProperties" in json_body:
                    entry["appProperties"] = dict(json_body["appProperties"])
            if params.get("removeParents") and params["removeParents"] in entry.get("parents", []):
                entry["parents"].remove(params["removeParents"])
            if params.get("addParents") and params["addParents"] not in entry.get("parents", []):
                entry["parents"].append(params["addParents"])
            self.patched_calls.append({"id": fid, "params": dict(params), "json": dict(json_body or {})})
            return httpx.Response(200, json=entry)

        if method == "PUT" and url in self.sessions:
            session = self.sessions[url]
            if session["aborted"] or session["expired"]:
                return httpx.Response(404)
            cr = headers.get("Content-Range", "")
            self.put_ranges.append(cr)

            # Status query: bytes */...
            if cr.startswith("bytes */"):
                if session["committed"] is not None:
                    return httpx.Response(200, json=session["committed"])
                if len(session["buf"]) == 0:
                    return httpx.Response(308)
                return httpx.Response(308, headers={"Range": f"bytes=0-{len(session['buf']) - 1}"})

            m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+|\*)", cr)
            assert m, f"Invalid Content-Range: {cr}"
            start, end, total_str = int(m.group(1)), int(m.group(2)), m.group(3)
            raw = bytes(content) if isinstance(content, (bytes, bytearray)) else b"".join(content)
            assert len(raw) == end - start + 1
            assert int(headers["Content-Length"]) == len(raw)
            assert start == len(session["buf"]), f"Expected offset {len(session['buf'])}, got {start}"

            is_final = total_str != "*" and (end + 1 == int(total_str))
            if not is_final:
                assert len(raw) % CHUNK_ALIGNMENT == 0, "Non-final chunk must be 256 KiB aligned"

            # Inject fault modes if configured
            if self._fail_modes:
                fault = self._fail_modes.pop(0)
                if fault == "503_before_write":
                    return httpx.Response(503)
                if fault == "404_expired":
                    session["expired"] = True
                    return httpx.Response(404)
                if fault == "transport_after_write":
                    session["buf"].extend(raw)
                    if is_final:
                        self._commit_session(session)
                    raise _DriveTransportError("simulated connection drop after write")

            if not is_final and self._partial_ack_once is not None:
                accept = self._partial_ack_once
                self._partial_ack_once = None
                assert accept % CHUNK_ALIGNMENT == 0 and 0 < accept < len(raw)
                session["buf"].extend(raw[:accept])
                return httpx.Response(308, headers={"Range": f"bytes=0-{len(session['buf']) - 1}"})

            session["buf"].extend(raw)
            if is_final:
                entry = self._commit_session(session)
                return httpx.Response(200, json=entry)
            return httpx.Response(308, headers={"Range": f"bytes=0-{len(session['buf']) - 1}"})

        raise AssertionError(f"Unexpected Drive request: {method} {url}")


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setenv("MODEL_LIBRARY_SCRATCH", str(tmp_path / "scratch"))
    return Repository(Store("sqlite:///:memory:"))


def _source_http(handler, tokens=None, resolver=None):
    return SourceHTTP(
        tokens,
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        resolver=resolver or (lambda _h: ["8.8.8.8"]),
    )


def test_stream_chunk_constants_and_alignment(monkeypatch):
    assert CHUNK_ALIGNMENT == 256 * 1024
    assert STREAM_UPLOAD_CHUNK == 16 * 1024 * 1024
    assert STREAM_UPLOAD_CHUNK % CHUNK_ALIGNMENT == 0
    assert stream_upload_chunk_size() == 16 * 1024 * 1024

    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", 1000)
    with pytest.raises(ValueError, match="256 KiB"):
        stream_upload_chunk_size()

    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", 0)
    with pytest.raises(ValueError, match="256 KiB"):
        stream_upload_chunk_size()


class _ChunkedStream(httpx.SyncByteStream):
    """Stream payload in slices without setting Content-Length."""

    def __init__(self, data: bytes, step: int = 65536):
        self._data = data
        self._step = step

    def __iter__(self):
        for i in range(0, len(self._data), self._step):
            yield self._data[i : i + self._step]


@pytest.mark.parametrize("exact_multiple", [False, True])
@pytest.mark.parametrize("known_length", [True, False])
def test_zero_disk_multi_chunk_streaming_on_low_disk_vps(repo, tmp_path, monkeypatch, exact_multiple, known_length):
    chunk_size = 256 * 1024  # 256 KiB aligned for fast multi-chunk test
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)
    # Simulate low-disk VPS: only 10 MiB free (far less than size + 512 MiB!)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(total=20 * 1024**3, used=20 * 1024**3 - 10 * 1024**2, free=10 * 1024**2))

    payload_size = (3 * chunk_size) if exact_multiple else (3 * chunk_size + 12345)
    payload = _make_safetensors_payload(payload_size)
    expected_sha = hashlib.sha256(payload).hexdigest()

    def handler(request: httpx.Request) -> httpx.Response:
        headers = {"ETag": '"v1"'}
        if known_length:
            headers["Content-Length"] = str(len(payload))
            return httpx.Response(200, content=payload, headers=headers)
        return httpx.Response(200, stream=_ChunkedStream(payload), headers=headers)

    drive = StreamingFakeDrive()
    lib = ModelLibrary(repo, "owner", drive=drive, http=_source_http(handler))
    row = lib.add({
        "filename": "large_flux.safetensors",
        "model_type": "diffusion_models",
        "source": "https",
        "download_url": "https://example.com/large_flux.safetensors",
        "expected_sha256": expected_sha,
        **({"expected_size": len(payload)} if known_length else {}),
    })
    task = lib.enqueue(row["id"])
    ModelTransfer(lib, task, sleep=lambda _s: None).run()

    ready = lib.get(row["id"])
    assert ready["state"] == "ready"
    assert ready["sha256"] == expected_sha
    assert ready["size"] == len(payload)
    assert ready["integrity"] == "expected_hash_verified"
    assert drive.contents[ready["drive_file_id"]] == payload
    assert drive.files[ready["drive_file_id"]]["name"] == expected_sha
    assert drive.files[ready["drive_file_id"]]["parents"] == [f"folder-models/by-sha256/{expected_sha[:2]}"]
    assert drive.files[ready["drive_file_id"]]["appProperties"] == {"sha256": expected_sha, "size": str(len(payload))}
    # Verify multiple chunks were streamed with proper Content-Range
    assert len(drive.put_ranges) == (3 if exact_multiple else 4)
    if known_length:
        assert drive.put_ranges[0] == f"bytes 0-{chunk_size - 1}/{len(payload)}"
    else:
        assert drive.put_ranges[0] == f"bytes 0-{chunk_size - 1}/*"
    assert drive.put_ranges[-1].endswith(f"/{len(payload)}")
    # Zero host disk usage: scratch directory was NEVER even created!
    assert not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("duplicate_exists", [False, True])
def test_stream_unknown_hash_multi_chunk_stages_and_archives_or_dedups(repo, tmp_path, monkeypatch, duplicate_exists):
    chunk_size = 256 * 1024
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(10**9, 10**9 - 1024, 1024))

    payload = _make_safetensors_payload(2 * chunk_size + 7777, seed=b"NOHASH")
    actual_sha = hashlib.sha256(payload).hexdigest()

    drive = StreamingFakeDrive()
    existing_id = None
    if duplicate_exists:
        existing = drive.seed_existing("drv_existing", payload)
        existing_id = existing["id"]

    lib = ModelLibrary(
        repo,
        "owner",
        drive=drive,
        http=_source_http(lambda _r: httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})),
    )
    row = lib.add({
        "filename": "custom_nohash.safetensors",
        "model_type": "checkpoints",
        "source": "https",
        "download_url": "https://example.com/custom_nohash.safetensors",
    })
    ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()

    ready = lib.get(row["id"])
    assert ready["state"] == "ready"
    assert ready["sha256"] == actual_sha
    assert ready["size"] == len(payload)
    assert ready["integrity"] == "computed_hash_only"
    if duplicate_exists:
        assert ready["drive_file_id"] == existing_id
        assert len(drive.trashed_ids) == 1
        assert drive.trashed_ids[0] != existing_id
    else:
        entry = drive.files[ready["drive_file_id"]]
        assert entry["name"] == actual_sha
        assert entry["parents"] == [f"folder-models/by-sha256/{actual_sha[:2]}"]
        assert entry["appProperties"] == {"sha256": actual_sha, "size": str(len(payload))}
        assert len(drive.patched_calls) == 1
        assert drive.contents[ready["drive_file_id"]] == payload
    assert not (tmp_path / "scratch").exists()


@pytest.mark.parametrize("multi_chunk", [False, True])
def test_stream_sha256_mismatch_aborts_before_drive_commit(repo, tmp_path, monkeypatch, multi_chunk):
    chunk_size = 256 * 1024
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)

    payload = _make_safetensors_payload((2 * chunk_size + 4096) if multi_chunk else 4096, seed=b"MISMATCH")
    drive = StreamingFakeDrive()
    lib = ModelLibrary(
        repo,
        "owner",
        drive=drive,
        http=_source_http(lambda _r: httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})),
    )
    row = lib.add({
        "filename": "bad_hash.safetensors",
        "model_type": "checkpoints",
        "source": "https",
        "download_url": "https://example.com/bad_hash.safetensors",
        "expected_sha256": "f" * 64,
        "expected_size": len(payload),
    })
    ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()

    failed = lib.get(row["id"])
    assert failed["state"] == "failed"
    assert "SHA-256" in (failed["error"] or "")
    # Never committed to Drive!
    assert drive.files == {}
    if multi_chunk:
        assert drive.sessions_created == 1
        assert len(drive.aborted_sessions) == 1
    else:
        assert drive.sessions_created == 0
    assert not (tmp_path / "scratch").exists()


def test_stream_partial_308_ack_reconciles_hash_without_double_hashing(repo, monkeypatch):
    chunk_size = 512 * 1024  # 2 x 256 KiB
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)

    payload = _make_safetensors_payload(2 * chunk_size + 9999, seed=b"PARTIAL308")
    expected_sha = hashlib.sha256(payload).hexdigest()

    # Drive only accepts the first 256 KiB of the first 512 KiB chunk
    drive = StreamingFakeDrive(partial_ack_once=256 * 1024)
    lib = ModelLibrary(
        repo,
        "owner",
        drive=drive,
        http=_source_http(lambda _r: httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})),
    )
    row = lib.add({
        "filename": "partial.safetensors",
        "model_type": "loras",
        "source": "https",
        "download_url": "https://example.com/partial.safetensors",
        "expected_sha256": expected_sha,
        "expected_size": len(payload),
    })
    ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()

    ready = lib.get(row["id"])
    assert ready["state"] == "ready"
    assert ready["sha256"] == expected_sha
    assert drive.contents[ready["drive_file_id"]] == payload
    # Second PUT must resume at exact 256 KiB offset
    assert drive.put_ranges[0] == f"bytes 0-{chunk_size - 1}/{len(payload)}"
    assert drive.put_ranges[1].startswith(f"bytes {256 * 1024}-")


def test_stream_drive_transient_error_and_lost_ack_recovery(repo, monkeypatch):
    chunk_size = 256 * 1024
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)

    payload = _make_safetensors_payload(2 * chunk_size + 5000, seed=b"FAULTY")
    expected_sha = hashlib.sha256(payload).hexdigest()

    # Chunk 1 gets 503 before write -> retries; Chunk 2 drops transport AFTER write -> offset query reconciles!
    # Final chunk drops transport AFTER commit -> offset query returns 200 completed metadata!
    drive = StreamingFakeDrive(fail_modes=["503_before_write", "transport_after_write", "transport_after_write"])
    lib = ModelLibrary(
        repo,
        "owner",
        drive=drive,
        http=_source_http(lambda _r: httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})),
    )
    row = lib.add({
        "filename": "resilient.safetensors",
        "model_type": "checkpoints",
        "source": "https",
        "download_url": "https://example.com/resilient.safetensors",
        "expected_sha256": expected_sha,
        "expected_size": len(payload),
    })
    ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()

    ready = lib.get(row["id"])
    assert ready["state"] == "ready"
    assert ready["sha256"] == expected_sha
    assert drive.contents[ready["drive_file_id"]] == payload
    assert drive.sessions_created == 1


class _DroppingStream(httpx.SyncByteStream):
    def __init__(self, first_part: bytes):
        self._first = first_part

    def __iter__(self):
        yield self._first
        raise httpx.ReadError("simulated upstream TCP reset")


@pytest.mark.parametrize("behavior", ["range_206", "ignores_range_200", "session_expired_404"])
def test_stream_upstream_drop_and_session_expiry_recovery(repo, monkeypatch, behavior):
    chunk_size = 256 * 1024
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)

    payload = _make_safetensors_payload(2 * chunk_size + 10000, seed=b"RESUME")
    expected_sha = hashlib.sha256(payload).hexdigest()
    requests_seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests_seen.append(request)
        if behavior == "session_expired_404":
            return httpx.Response(200, content=payload, headers={"ETag": '"etag-1"', "Content-Length": str(len(payload))})
        if len(requests_seen) == 1:
            # Deliver 2 full read chunks (> chunk_size) so chunk 1 flushes to Drive, then drop TCP stream
            return httpx.Response(
                200,
                stream=_DroppingStream(payload[: 2 * chunk_size]),
                headers={"ETag": '"etag-1"', "Content-Length": str(len(payload))},
            )
        if behavior == "ignores_range_200":
            return httpx.Response(200, content=payload, headers={"ETag": '"etag-1"', "Content-Length": str(len(payload))})
        assert request.headers.get("Range") == f"bytes={chunk_size}-"
        assert request.headers.get("If-Range") == '"etag-1"'
        rest = payload[chunk_size:]
        return httpx.Response(
            206,
            content=rest,
            headers={
                "ETag": '"etag-1"',
                "Content-Range": f"bytes {chunk_size}-{len(payload) - 1}/{len(payload)}",
                "Content-Length": str(len(rest)),
            },
        )

    drive = StreamingFakeDrive(fail_modes=["404_expired"] if behavior == "session_expired_404" else [])
    lib = ModelLibrary(repo, "owner", drive=drive, http=_source_http(handler))
    row = lib.add({
        "filename": "resume.safetensors",
        "model_type": "checkpoints",
        "source": "https",
        "download_url": "https://example.com/resume.safetensors",
        "expected_sha256": expected_sha,
        "expected_size": len(payload),
    })
    ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()

    ready = lib.get(row["id"])
    assert ready["state"] == "ready"
    assert ready["sha256"] == expected_sha
    assert drive.contents[ready["drive_file_id"]] == payload
    assert len(requests_seen) == 2
    if behavior == "range_206":
        assert drive.sessions_created == 1
    else:
        assert drive.sessions_created == 2


def test_stream_redirect_ssrf_protection_and_auth_stripping(repo, monkeypatch, caplog):
    chunk_size = 256 * 1024
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)

    payload = _make_safetensors_payload(chunk_size + 4096, seed=b"REDIR")
    expected_sha = hashlib.sha256(payload).hexdigest()
    seen: list[httpx.Request] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        host = request.headers["host"]
        if host == "huggingface.co":
            return httpx.Response(
                302,
                headers={
                    "Location": "https://cdn1.example/hop?signature=super-secret-sig",
                    "Set-Cookie": "sid=secret-cookie",
                },
            )
        if host == "cdn1.example":
            return httpx.Response(307, headers={"Location": "https://cdn2.example/final.safetensors"})
        return httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})

    drive = StreamingFakeDrive()
    lib = ModelLibrary(repo, "owner", drive=drive, http=_source_http(ok_handler, {"huggingface": "hf-tok"}))
    row = lib.add({
        "filename": "redir.safetensors",
        "model_type": "checkpoints",
        "source": "huggingface",
        "download_url": "https://huggingface.co/org/repo/resolve/main/redir.safetensors",
        "expected_sha256": expected_sha,
    })
    with caplog.at_level("DEBUG"):
        ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()

    assert lib.get(row["id"])["state"] == "ready"
    assert len(seen) == 3
    assert seen[0].headers.get("authorization") == "Bearer hf-tok"
    assert "authorization" not in seen[1].headers and "authorization" not in seen[2].headers
    assert "cookie" not in seen[1].headers and "cookie" not in seen[2].headers
    assert all(req.url.host == "8.8.8.8" for req in seen)
    assert [req.extensions["sni_hostname"] for req in seen] == [b"huggingface.co", b"cdn1.example", b"cdn2.example"]
    assert "super-secret-sig" not in caplog.text

    # Redirect to internal metadata IP or non-HTTPS/non-443 MUST fail with 0 Drive uploads
    for bad_target in (
        "https://metadata.internal/latest",
        "http://cdn.example/insecure.safetensors",
        "https://cdn.example:8443/altport.safetensors",
    ):
        bad_drive = StreamingFakeDrive()

        def bad_resolver(host: str) -> list[str]:
            if host == "metadata.internal":
                raise ModelError("下载地址指向内部、保留或本地网络，已拒绝")
            return ["8.8.8.8"]

        bad_lib = ModelLibrary(
            repo,
            "owner",
            drive=bad_drive,
            http=_source_http(
                lambda _r, loc=bad_target: httpx.Response(302, headers={"Location": loc}),
                resolver=bad_resolver,
            ),
        )
        bad_row = bad_lib.add({
            "filename": "ssrf.safetensors",
            "model_type": "checkpoints",
            "source": "https",
            "download_url": "https://example.com/ssrf.safetensors",
        })
        ModelTransfer(bad_lib, bad_lib.enqueue(bad_row["id"]), sleep=lambda _s: None).run()
        assert bad_lib.get(bad_row["id"])["state"] == "failed"
        assert bad_drive.sessions_created == 0


def test_stream_excessive_redirects_rejected(repo):
    drive = StreamingFakeDrive()
    lib = ModelLibrary(
        repo,
        "owner",
        drive=drive,
        http=_source_http(lambda _r: httpx.Response(302, headers={"Location": "https://example.com/loop"})),
    )
    row = lib.add({
        "filename": "loop.safetensors",
        "model_type": "checkpoints",
        "source": "https",
        "download_url": "https://example.com/loop",
    })
    ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()
    failed = lib.get(row["id"])
    assert failed["state"] == "failed"
    assert "重定向次数过多" in (failed["error"] or "")
    assert drive.sessions_created == 0


def test_stream_prefix_spoofing_rejected_before_drive_session_on_large_payload(repo, monkeypatch):
    chunk_size = 256 * 1024
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)

    spoofed = b"<!DOCTYPE html><html>error page</html>" + b"A" * (2 * chunk_size)
    drive = StreamingFakeDrive()
    lib = ModelLibrary(
        repo,
        "owner",
        drive=drive,
        http=_source_http(lambda _r: httpx.Response(200, content=spoofed, headers={"Content-Length": str(len(spoofed))})),
    )
    row = lib.add({
        "filename": "big_spoof.safetensors",
        "model_type": "checkpoints",
        "source": "https",
        "download_url": "https://example.com/big_spoof.safetensors",
    })
    ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()
    failed = lib.get(row["id"])
    assert failed["state"] == "failed"
    assert "扩展名" in (failed["error"] or "")
    assert drive.sessions_created == 0


def test_stream_cancel_aborts_active_drive_session_with_zero_disk(repo, tmp_path, monkeypatch):
    chunk_size = 256 * 1024
    monkeypatch.setattr(model_library, "STREAM_UPLOAD_CHUNK", chunk_size)

    payload = _make_safetensors_payload(3 * chunk_size + 1024, seed=b"CANCEL")
    drive = StreamingFakeDrive()
    lib = ModelLibrary(
        repo,
        "owner",
        drive=drive,
        http=_source_http(lambda _r: httpx.Response(200, content=payload, headers={"Content-Length": str(len(payload))})),
    )
    row = lib.add({
        "filename": "cancel_me.safetensors",
        "model_type": "checkpoints",
        "source": "https",
        "download_url": "https://example.com/cancel_me.safetensors",
    })
    task = lib.enqueue(row["id"])
    transfer = ModelTransfer(lib, task, sleep=lambda _s: None)

    orig_put = drive._request

    def cancel_after_first_put(method, url, **kwargs):
        resp = orig_put(method, url, **kwargs)
        if method == "PUT" and resp.status_code == 308:
            repo.update("model_downloads", task["id"], {"cancel_requested": True}, "owner")
            transfer.last_progress = 0.0  # force progress check immediately
        return resp

    drive._request = cancel_after_first_put
    transfer.run()

    task_state = repo.get("model_downloads", task["id"], "owner")
    assert task_state["state"] == "cancelled"
    assert len(drive.aborted_sessions) == 1
    assert drive.files == {}
    assert not (tmp_path / "scratch").exists()


def test_read_drive_stream_verifies_imported_safe_model_with_zero_disk(repo, tmp_path, monkeypatch):
    # Low disk VPS: only 1 MiB free
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: _DiskUsage(10**9, 10**9 - 1024**2, 1024**2))

    payload = _make_safetensors_payload(512 * 1024, seed=b"VERIFY")
    expected_sha = hashlib.sha256(payload).hexdigest()
    drive = StreamingFakeDrive()
    drive.seed_existing("drv_import_1", payload, include_sha256=False)

    class _FakeResp:
        def __init__(self, raw: bytes):
            self._pos = 0
            self._raw = raw

        def read(self, n: int) -> bytes:
            if self._pos >= len(self._raw):
                return b""
            chunk = self._raw[self._pos : self._pos + n]
            self._pos += len(chunk)
            return chunk

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    from app.gpu import runtime_worker

    class _FakeDriveCache:
        def __init__(self, _token, _folder):
            pass

        @contextmanager
        def _open(self, method: str, url: str):
            assert method == "GET" and "drv_import_1" in url
            yield _FakeResp(payload)

    monkeypatch.setattr(runtime_worker, "DriveCache", _FakeDriveCache)

    lib = ModelLibrary(repo, "owner", drive=drive)
    row = lib.add({
        "source": "drive",
        "drive_file_id": "drv_import_1",
        "filename": "imported_big.safetensors",
        "model_type": "checkpoints",
        "expected_sha256": expected_sha,
    })
    ModelTransfer(lib, lib.enqueue(row["id"]), sleep=lambda _s: None).run()

    ready = lib.get(row["id"])
    assert ready["state"] == "ready"
    assert ready["sha256"] == expected_sha
    assert ready["size"] == len(payload)
    assert not (tmp_path / "scratch").exists()
