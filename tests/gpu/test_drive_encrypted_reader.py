"""Comprehensive unit tests for Commit 2a: api/app/gpu/drive_encrypted_reader.py.

Covers §2.3, §3.4, §7, and initial resource budgets:
- Initial 0-65535 header fetch + exact continuation to D-1 (and early fail-closed on missing key / bad W)
- Scoped versioned disk cache (0700/0600, symlink rejection, LRU trim, zero-key leakage, rebuild)
- Candidate isolation (missing_key, cross-scope, corrupt, legacy_x25519, unsupported_version,
  property_conflict, category_conflict, vault_error)
- Embedded WebP thumbnails & deterministic local placeholder (never calls Drive thumbnailLink)
- Sync & async streaming decryption and HTTP Range (200 / 206 / 416 / multi-range -> 200 / 0-byte tail tag)
- Upstream Range hardening (reject unexpected 200, gzip, Content-Range mismatch, short/over-read,
  ETag / x-goog-generation / x-goog-hash / version drift)
- Cold-start header concurrency cap (4), thumbnail decode concurrency cap (1), 401 refresh & 429 Retry-After
"""

from __future__ import annotations

import asyncio
import base64
import gzip
import hashlib
import io
import os
import re
import stat
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.gpu.drive_crypto import (
    HEADER_SIZE,
    INITIAL_HEADER_READ_BYTES,
    AuthenticationError,
    RangeNotSatisfiableError,
    build_drive_app_properties,
    compute_key_id,
    encrypt_bytes,
    format_key_file,
    generate_master_key,
    parse_header,
)
from app.gpu.drive_encrypted_reader import (
    DEFAULT_HEADER_READ_CONCURRENCY,
    DEFAULT_THUMB_DECODE_CONCURRENCY,
    ENCRYPTED_PLACEHOLDER_MIME,
    ENCRYPTED_PLACEHOLDER_SVG,
    STATUS_CATEGORY_CONFLICT,
    STATUS_CORRUPT,
    STATUS_LEGACY_X25519,
    STATUS_MISSING_KEY,
    STATUS_OK,
    STATUS_PLAINTEXT,
    STATUS_PROPERTY_CONFLICT,
    STATUS_UNSUPPORTED_VERSION,
    STATUS_VAULT_ERROR,
    DriveEncryptedReader,
    EncryptedObjectUnavailableError,
    EncryptedReaderCache,
    EncryptedReaderSecurityError,
    EncryptedReaderVaultError,
    RemoteObjectMeta,
    RemoteVersionChangedError,
    UpstreamRangeError,
    build_plaintext_etag,
    detect_actual_media_mime,
    expected_category_for_parent_relpath,
    generate_bounded_webp_thumbnail,
    is_encrypted_drive_candidate,
    is_inline_preview_mime,
    validate_webp_bytes,
)
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from PIL import Image

_RANGE_REQ_RE = re.compile(r"^bytes=(\d+)-(\d+)$")


# ---------------------------------------------------------------------------
# Test Fixtures & Mock Google Drive Server
# ---------------------------------------------------------------------------


def _make_webp_bytes(width: int = 128, height: int = 96, *, noisy: bool = False) -> bytes:
    img = Image.new("RGB", (width, height), (42, 128, 210))
    if noisy:
        raw = os.urandom(width * height * 3)
        img = Image.frombytes("RGB", (width, height), raw)
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=92, method=4)
    return buf.getvalue()


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    img = Image.new("RGB", (width, height), (200, 50, 90))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _init_vault_with_key(tmp_path: Path, scope: VaultScope) -> tuple[DriveVaultStore, str, bytes]:
    vault = DriveVaultStore(vault_root=tmp_path / "vault")
    mk = generate_master_key()
    key_id = compute_key_id(mk).hex()
    backup_json = format_key_file(mk)
    vault.import_key(scope, backup_json)
    vault.confirm_backup(scope, key_id, backup_json)
    vault.activate_key(scope, key_id)
    return vault, key_id, mk


@dataclass
class MockDriveObject:
    file_id: str
    data: bytes
    name: str
    parent_relpath: str = "output/_enc/2026-12"
    version: str = "1"
    app_properties: dict[str, Any] = field(default_factory=dict)
    etag: str | None = None
    generation: str | None = None
    include_goog_md5: bool = False
    mime_type: str = "application/octet-stream"

    @property
    def md5_hex(self) -> str:
        return hashlib.md5(self.data).hexdigest()

    def to_meta(self) -> RemoteObjectMeta:
        return RemoteObjectMeta(
            file_id=self.file_id,
            name=self.name,
            parent_relpath=self.parent_relpath,
            size=len(self.data),
            version=self.version,
            md5_checksum=self.md5_hex,
            app_properties=dict(self.app_properties),
            mime_type=self.mime_type,
        )

    def to_drive_json(self) -> dict[str, Any]:
        return {
            "id": self.file_id,
            "name": self.name,
            "mimeType": self.mime_type,
            "size": str(len(self.data)),
            "version": self.version,
            "md5Checksum": self.md5_hex,
            "modifiedTime": "2026-12-18T00:00:00Z",
            "parents": ["parent-1"],
            "trashed": False,
            "appProperties": dict(self.app_properties),
        }


class MockDriveBackend:
    """In-memory Drive HTTP transport supporting sync httpx.Client and async httpx.AsyncClient."""

    def __init__(self) -> None:
        self.objects: dict[str, MockDriveObject] = {}
        self.requests: list[dict[str, Any]] = []
        self.token: str = "tok-initial"
        self.refreshed_token: str = "tok-refreshed"
        self.require_token: str | None = None
        self.forced_responses: list[httpx.Response] = []
        self.on_media_request: Any = None  # optional hook(file_id, req, obj) -> httpx.Response | None
        self._lock = threading.Lock()
        self.active_media_requests = 0
        self.max_concurrent_media_requests = 0
        self.media_delay_seconds = 0.0

    def add(self, obj: MockDriveObject) -> MockDriveObject:
        self.objects[obj.file_id] = obj
        return obj

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        query = str(request.url.query)
        range_hdr = request.headers.get("range")
        auth_hdr = request.headers.get("authorization")

        with self._lock:
            self.requests.append(
                {
                    "method": request.method,
                    "path": path,
                    "query": query,
                    "range": range_hdr,
                    "authorization": auth_hdr,
                }
            )
            if self.forced_responses:
                return self.forced_responses.pop(0)

        if self.require_token is not None and auth_hdr != f"Bearer {self.require_token}":
            return httpx.Response(401, json={"error": "unauthorized"})

        # Never allow thumbnailLink requests in encrypted reader tests.
        if "thumbnail" in path.lower() or "thumbnaillink" in query.lower():
            raise AssertionError(f"Encrypted reader must NEVER request Drive thumbnailLink: {request.url}")

        m = re.match(r"^/drive/v3/files/([^/]+)$", path)
        if not m:
            return httpx.Response(404, json={"error": "not_found"})
        file_id = m.group(1)
        obj = self.objects.get(file_id)
        if obj is None:
            return httpx.Response(404, json={"error": "not_found"})

        if "alt=media" not in query:
            return httpx.Response(200, json=obj.to_drive_json())

        with self._lock:
            self.active_media_requests += 1
            if self.active_media_requests > self.max_concurrent_media_requests:
                self.max_concurrent_media_requests = self.active_media_requests
        try:
            if self.media_delay_seconds > 0:
                time.sleep(self.media_delay_seconds)
            if self.on_media_request is not None:
                custom = self.on_media_request(file_id, request, obj)
                if custom is not None:
                    return custom
            if not range_hdr:
                return httpx.Response(200, content=obj.data)
            rm = _RANGE_REQ_RE.fullmatch(range_hdr.strip())
            if not rm:
                return httpx.Response(400, text="bad range")
            start = int(rm.group(1))
            end = int(rm.group(2))
            total = len(obj.data)
            if total == 0 or start >= total or end < start:
                return httpx.Response(416, headers={"Content-Range": f"bytes */{total}"})
            clamped_end = min(end, total - 1)
            body = obj.data[start : clamped_end + 1]
            headers = {
                "Content-Range": f"bytes {start}-{clamped_end}/{total}",
                "Content-Length": str(len(body)),
            }
            if obj.etag is not None:
                headers["ETag"] = obj.etag
            if obj.generation is not None:
                headers["x-goog-generation"] = obj.generation
            if obj.include_goog_md5:
                md5_b64 = base64.b64encode(hashlib.md5(obj.data).digest()).decode("ascii")
                headers["x-goog-hash"] = f"md5={md5_b64}"
            return httpx.Response(206, content=body, headers=headers)
        finally:
            with self._lock:
                self.active_media_requests -= 1


class MockGoogle:
    def __init__(self, backend: MockDriveBackend) -> None:
        self._backend = backend
        self.refresh_calls = 0

    def access_token(self, service: str, *, refresh_mode: str | None = None, failed_token: str | None = None) -> str:
        assert service == "drive"
        if failed_token is not None:
            self.refresh_calls += 1
            self._backend.token = self._backend.refreshed_token
        return self._backend.token


class MockStorage:
    def __init__(self, backend: MockDriveBackend) -> None:
        self.base_url = "https://www.googleapis.com/drive/v3"
        self.client = httpx.Client(transport=httpx.MockTransport(backend.handle))
        self.google = MockGoogle(backend)
        self.sleeps: list[float] = []
        self.sleeper = self.sleeps.append

    def make_async_client(self, backend: MockDriveBackend) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(backend.handle))


# ---------------------------------------------------------------------------
# 1. Header Fetching, Two-Phase Range Read & Early Fail-Closed
# ---------------------------------------------------------------------------


def test_small_header_single_range_fetch_and_metadata(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    thumb = _make_webp_bytes(64, 64)
    plain = _make_png_bytes(64, 64)
    blob = encrypt_bytes(
        plain,
        mk=mk,
        cat="output",
        relpath="2026-12/sample.png",
        mime="image/png",
        thumb_webp=thumb,
        extra_meta={"width": 64, "height": 64},
    )
    backend = MockDriveBackend()
    obj = backend.add(
        MockDriveObject(
            file_id="file-small-1",
            data=blob,
            name="aaaa.cgsenc",
            app_properties=build_drive_app_properties("output", key_id),
            etag='"cipher-etag-1"',
        )
    )
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    res = reader.inspect_header(storage, scope, obj.to_meta())
    assert res.status == STATUS_OK
    assert res.readable is True
    assert res.from_cache is False
    assert res.key_id == key_id
    assert res.metadata is not None
    assert res.metadata.cat == "output"
    assert res.metadata.relpath == "2026-12/sample.png"
    assert res.metadata.plain_size == len(plain)
    assert res.metadata.mime == "image/png"
    assert res.has_thumb is True
    assert res.thumb_webp == thumb
    assert len(backend.requests) == 1
    assert backend.requests[0]["range"] == f"bytes=0-{INITIAL_HEADER_READ_BYTES - 1}"


def test_large_header_exact_continuation_range_fetch_to_d_minus_1(tmp_path):
    """When D > 65536 (large embedded WebP thumbnail), reader fetches 0-65535 then exact 65536..(D-1)."""
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    # Generate a valid WebP > 70 KiB and <= 128 KiB so D > 65536.
    big_thumb = _make_webp_bytes(320, 320, noisy=True)
    assert 66_000 < len(big_thumb) <= 131_072
    plain = b"hello large-header encrypted payload" * 100
    blob = encrypt_bytes(
        plain,
        mk=mk,
        cat="output",
        relpath="2026-12/bigthumb.png",
        mime="image/png",
        thumb_webp=big_thumb,
    )
    hdr = parse_header(blob[:HEADER_SIZE])
    assert hdr.data_offset > INITIAL_HEADER_READ_BYTES

    backend = MockDriveBackend()
    obj = backend.add(
        MockDriveObject(
            file_id="file-big-hdr",
            data=blob,
            name="bbbb.cgsenc",
            app_properties=build_drive_app_properties("output", key_id),
            etag='"etag-big-hdr"',
        )
    )
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    res = reader.inspect_header(storage, scope, obj.to_meta())
    assert res.status == STATUS_OK
    assert res.thumb_webp == big_thumb
    assert res.data_offset == hdr.data_offset
    assert len(backend.requests) == 2
    assert backend.requests[0]["range"] == f"bytes=0-{INITIAL_HEADER_READ_BYTES - 1}"
    assert backend.requests[1]["range"] == f"bytes={INITIAL_HEADER_READ_BYTES}-{hdr.data_offset - 1}"


def test_large_header_missing_key_stops_before_continuation_read(tmp_path):
    """Per §3.4 #1: unwrap W check happens BEFORE fetching bytes 65536..D-1."""
    scope_a = VaultScope("owner-1", "acct-1", "native-comfy")
    scope_b = VaultScope("owner-2", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope_a)
    big_thumb = _make_webp_bytes(320, 320, noisy=True)
    assert len(big_thumb) > 66_000
    blob = encrypt_bytes(
        b"payload",
        mk=mk,
        cat="output",
        relpath="2026-12/secret.png",
        mime="image/png",
        thumb_webp=big_thumb,
    )
    backend = MockDriveBackend()
    obj = backend.add(
        MockDriveObject(
            file_id="file-missing-key-big",
            data=blob,
            name="cccc.cgsenc",
            app_properties=build_drive_app_properties("output", key_id),
        )
    )
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    # Reading under scope_b (cross-scope!) must fail closed with missing_key after ONLY 1 request.
    res = reader.inspect_header(storage, scope_b, obj.to_meta())
    assert res.status == STATUS_MISSING_KEY
    assert res.readable is False
    assert res.isolated is True
    assert res.key_id == key_id
    assert len(backend.requests) == 1


def test_header_detected_even_when_drive_app_properties_and_extension_stripped(tmp_path):
    """Per §2.3: containers remain self-identifying via magic header even if Drive properties are lost."""
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    blob = encrypt_bytes(b"secret", mk=mk, cat="output", relpath="notes.txt", mime="text/plain")
    backend = MockDriveBackend()
    obj = backend.add(
        MockDriveObject(
            file_id="file-no-props",
            data=blob,
            name="mystery.bin",
            parent_relpath="output",
            app_properties={},
        )
    )
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    res = reader.inspect_header(storage, scope, obj.to_meta())
    assert res.status == STATUS_OK
    assert res.is_encrypted is True
    assert res.metadata is not None
    assert res.metadata.relpath == "notes.txt"


# ---------------------------------------------------------------------------
# 2. Candidate Isolation & Fail-Closed Error Classification
# ---------------------------------------------------------------------------


def test_candidate_isolation_legacy_unsupported_corrupt_and_conflicts(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))
    backend = MockDriveBackend()
    storage = MockStorage(backend)

    # 1. Legacy X25519 via appProperties (no Drive media fetch needed!)
    legacy_meta = RemoteObjectMeta(
        file_id="legacy-1",
        name="old.bin",
        parent_relpath="output/_enc/2026-12",
        size=512,
        version="1",
        app_properties={"scheme": "x25519-aes256gcm-v1"},
    )
    res_legacy = reader.inspect_header(storage, scope, legacy_meta)
    assert res_legacy.status == STATUS_LEGACY_X25519
    assert res_legacy.isolated is True
    assert len(backend.requests) == 0

    # 2. Unsupported container version (v2)
    valid_blob = encrypt_bytes(b"hello", mk=mk, cat="output", relpath="a.txt", mime="text/plain")
    v2_blob = bytearray(valid_blob)
    v2_blob[6:8] = (2).to_bytes(2, "big")
    obj_v2 = backend.add(
        MockDriveObject(file_id="v2-obj", data=bytes(v2_blob), name="v2.cgsenc")
    )
    res_v2 = reader.inspect_header(storage, scope, obj_v2.to_meta())
    assert res_v2.status == STATUS_UNSUPPORTED_VERSION
    assert res_v2.isolated is True

    # 3. Corrupted header / W tag
    bad_w = bytearray(valid_blob)
    bad_w[HEADER_SIZE + 5] ^= 0xFF
    obj_bad_w = backend.add(MockDriveObject(file_id="bad-w", data=bytes(bad_w), name="badw.cgsenc"))
    res_bad_w = reader.inspect_header(storage, scope, obj_bad_w.to_meta())
    assert res_bad_w.status == STATUS_CORRUPT
    assert res_bad_w.isolated is True

    # 4. Trailing bytes (size != expected L)
    obj_trail = backend.add(
        MockDriveObject(file_id="trail-1", data=valid_blob + b"\x00", name="trail.cgsenc")
    )
    res_trail = reader.inspect_header(storage, scope, obj_trail.to_meta())
    assert res_trail.status == STATUS_CORRUPT

    # 5. appProperties conflict (cgs_cat mismatch)
    obj_prop = backend.add(
        MockDriveObject(
            file_id="prop-conflict",
            data=valid_blob,
            name="p.cgsenc",
            app_properties={"cgs_enc": "1", "cgs_cat": "workflow", "cgs_kid": key_id},
        )
    )
    res_prop = reader.inspect_header(storage, scope, obj_prop.to_meta())
    assert res_prop.status == STATUS_PROPERTY_CONFLICT

    # 6. Managed directory category conflict (workflow container placed in output/_enc)
    wf_blob = encrypt_bytes(b"{}", mk=mk, cat="workflow", relpath="main.json", mime="application/json")
    obj_cat = backend.add(
        MockDriveObject(
            file_id="cat-conflict",
            data=wf_blob,
            name="wf.cgsenc",
            parent_relpath="output/_enc/2026-12",
            app_properties=build_drive_app_properties("workflow", key_id),
        )
    )
    res_cat = reader.inspect_header(storage, scope, obj_cat.to_meta())
    assert res_cat.status == STATUS_CATEGORY_CONFLICT

    # 7. Plaintext object
    obj_plain = backend.add(
        MockDriveObject(
            file_id="plain-1",
            data=b"ordinary plain text",
            name="notes.txt",
            parent_relpath="output",
            mime_type="text/plain",
        )
    )
    res_plain = reader.inspect_header(storage, scope, obj_plain.to_meta())
    assert res_plain.status == STATUS_PLAINTEXT
    assert res_plain.is_encrypted is False

    # Opening stream on isolated object fails closed (never falls back to ciphertext).
    with pytest.raises(EncryptedObjectUnavailableError) as exc_info:
        reader.open_decrypted_stream(storage, scope, obj_bad_w.to_meta())
    assert exc_info.value.status == STATUS_CORRUPT


def test_corrupt_vault_fails_closed(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    blob = encrypt_bytes(b"hello", mk=mk, cat="output", relpath="a.txt", mime="text/plain")
    # Corrupt the vault JSON on disk.
    vault.vault_path(scope).write_bytes(b"{not-valid-json")

    backend = MockDriveBackend()
    obj = backend.add(MockDriveObject(file_id="vault-err-1", data=blob, name="a.cgsenc"))
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    res = reader.inspect_header(storage, scope, obj.to_meta())
    assert res.status == STATUS_VAULT_ERROR
    assert res.error_code == "VAULT_CORRUPT"

    with pytest.raises(EncryptedReaderVaultError) as exc_info:
        reader.open_decrypted_stream(storage, scope, obj.to_meta())
    assert exc_info.value.code == "VAULT_CORRUPT"


# ---------------------------------------------------------------------------
# 3. Scoped Versioned Disk Cache, Permissions, Symlinks, Zero Key Leak & LRU
# ---------------------------------------------------------------------------


def test_cache_hit_version_invalidation_scope_isolation_and_permissions(tmp_path):
    scope_a = VaultScope("owner-1", "acct-1", "native-comfy")
    scope_canary = VaultScope("owner-1", "acct-1", "native-comfy-canary")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope_a)
    # Also put same key in canary scope to verify cache itself does not leak across scopes.
    canary_backup = format_key_file(mk)
    vault.import_key(scope_canary, canary_backup)
    vault.confirm_backup(scope_canary, key_id, canary_backup)
    vault.activate_key(scope_canary, key_id)

    thumb = _make_webp_bytes(64, 64)
    blob_v1 = encrypt_bytes(b"v1-data", mk=mk, cat="output", relpath="v1.png", mime="image/png", thumb_webp=thumb)
    blob_v2 = encrypt_bytes(b"v2-updated", mk=mk, cat="output", relpath="v2.png", mime="image/png", thumb_webp=thumb)

    backend = MockDriveBackend()
    obj = backend.add(MockDriveObject(file_id="cached-1", data=blob_v1, name="c.cgsenc", version="1"))
    storage = MockStorage(backend)
    cache_root = tmp_path / "enc-cache"
    cache = EncryptedReaderCache(cache_root=cache_root)
    reader = DriveEncryptedReader(vault=vault, cache=cache)

    # First read populates cache.
    r1 = reader.inspect_header(storage, scope_a, obj.to_meta())
    assert r1.status == STATUS_OK and r1.from_cache is False
    assert len(backend.requests) == 1

    # Second read hits cache with ZERO Drive requests.
    r2 = reader.inspect_header(storage, scope_a, obj.to_meta(), load_thumb=True)
    assert r2.status == STATUS_OK and r2.from_cache is True
    assert r2.thumb_webp == thumb
    assert len(backend.requests) == 1

    # Thumbnail call also hits cache with ZERO Drive requests.
    t1 = reader.get_thumbnail(storage, scope_a, obj.to_meta())
    assert t1.is_placeholder is False and t1.from_cache is True and t1.data == thumb
    assert len(backend.requests) == 1

    # Canary scope MUST NOT hit production scope's cache.
    r_canary = reader.inspect_header(storage, scope_canary, obj.to_meta())
    assert r_canary.from_cache is False
    assert len(backend.requests) == 2

    # Remote version bump invalidates cache automatically.
    obj.data = blob_v2
    obj.version = "2"
    r3 = reader.inspect_header(storage, scope_a, obj.to_meta())
    assert r3.from_cache is False
    assert r3.metadata is not None and r3.metadata.relpath == "v2.png"
    assert len(backend.requests) == 3

    # Verify strict 0700 dirs, 0600 files, and ZERO raw key material on disk.
    mk_b64 = base64.urlsafe_b64encode(mk).decode("ascii").rstrip("=")
    for dirpath, _dirs, files in os.walk(cache_root):
        dp = Path(dirpath)
        if os.name != "nt":
            assert stat.S_IMODE(dp.stat().st_mode) == 0o700
        for name in files:
            fp = dp / name
            if os.name != "nt":
                assert stat.S_IMODE(fp.stat().st_mode) == 0o600
            raw = fp.read_bytes()
            assert mk not in raw
            assert mk_b64.encode("ascii") not in raw

    # Deleting the entire cache directory rebuilds cleanly from Drive.
    cache.clear_scope(scope_a)
    r4 = reader.inspect_header(storage, scope_a, obj.to_meta())
    assert r4.status == STATUS_OK and r4.from_cache is False
    assert len(backend.requests) == 4


def test_cache_rejects_symlinks_and_enforces_lru_budget(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)

    # Symlink cache root rejected.
    real_dir = tmp_path / "real-dir"
    real_dir.mkdir(mode=0o700)
    sym_cache = tmp_path / "sym-cache"
    os.symlink(real_dir, sym_cache)
    cache_sym = EncryptedReaderCache(cache_root=sym_cache)
    with pytest.raises(EncryptedReaderSecurityError):
        cache_sym.get(scope, "f1", "v=1")

    # LRU eviction when max_bytes exceeded.
    small_cache = EncryptedReaderCache(cache_root=tmp_path / "lru-cache", max_bytes=1200)
    reader = DriveEncryptedReader(vault=vault, cache=small_cache)
    backend = MockDriveBackend()
    storage = MockStorage(backend)

    for i in range(6):
        blob = encrypt_bytes(f"item-{i}".encode(), mk=mk, cat="output", relpath=f"dir/f{i}.txt", mime="text/plain")
        obj = backend.add(MockDriveObject(file_id=f"lru-{i}", data=blob, name=f"{i}.cgsenc", version="1"))
        reader.inspect_header(storage, scope, obj.to_meta())
        time.sleep(0.01)

    meta_files = list((tmp_path / "lru-cache" / scope.digest / "meta").glob("*.json"))
    total_size = sum(f.stat().st_size for f in meta_files)
    assert total_size <= 1200 or len(meta_files) == 1
    # Most recent entry was preserved.
    assert small_cache.get(scope, "lru-5", backend.objects["lru-5"].to_meta().remote_version) is not None


# ---------------------------------------------------------------------------
# 4. Thumbnails, Placeholder & 1-Concurrency Decode Cap
# ---------------------------------------------------------------------------


def test_no_thumbnail_returns_local_placeholder_and_never_requests_drive_thumb(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    blob = encrypt_bytes(b"video bytes", mk=mk, cat="output", relpath="clip.mp4", mime="video/mp4", thumb_webp=None)

    backend = MockDriveBackend()
    backend.add(MockDriveObject(file_id="vid-no-thumb", data=blob, name="v.cgsenc"))
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    # Fetch metadata via API too to assert thumbnailLink is excluded from fields.
    meta = reader.fetch_remote_meta(storage, "vid-no-thumb")
    assert "thumbnailLink" not in backend.requests[0]["query"]

    thumb_res = reader.get_thumbnail(storage, scope, meta)
    assert thumb_res.is_placeholder is True
    assert thumb_res.media_type == ENCRYPTED_PLACEHOLDER_MIME
    assert thumb_res.data == ENCRYPTED_PLACEHOLDER_SVG


def test_thumbnail_decode_concurrency_is_capped_at_one():
    assert DEFAULT_THUMB_DECODE_CONCURRENCY == 1
    sem = threading.BoundedSemaphore(1)
    png_bytes = _make_png_bytes(120, 90)
    webp = generate_bounded_webp_thumbnail(png_bytes, semaphore=sem)
    assert webp is not None
    assert validate_webp_bytes(webp, verify_decode=True, semaphore=sem) is True

    active = 0
    max_active = 0
    guard = threading.Lock()

    class CountingSem:
        def __enter__(self):
            nonlocal active, max_active
            sem.acquire()
            with guard:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.02)

        def __exit__(self, *args):
            nonlocal active
            with guard:
                active -= 1
            sem.release()

    cs = CountingSem()
    results: list[bool] = []

    def _run():
        results.append(validate_webp_bytes(webp, verify_decode=True, semaphore=cs))  # type: ignore[arg-type]

    threads = [threading.Thread(target=_run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert results == [True, True, True, True]
    assert max_active == 1


# ---------------------------------------------------------------------------
# 5. Streaming Decryption & HTTP Range (200 / 206 / 416 / Multi-Range / 0B)
# ---------------------------------------------------------------------------


def test_streaming_full_200_and_partial_206_416_sync_and_async(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    # 210 KiB payload spanning 4 chunks (65536 * 3 + 18432)
    plain = os.urandom(215_040)
    blob = encrypt_bytes(
        plain,
        mk=mk,
        cat="output",
        relpath="2026-12/movie.mp4",
        mime="video/mp4",
    )
    cipher_etag = '"drive-cipher-etag-999"'
    backend = MockDriveBackend()
    obj = backend.add(
        MockDriveObject(
            file_id="vid-multi",
            data=blob,
            name="m.cgsenc",
            etag=cipher_etag,
            generation="gen-42",
            include_goog_md5=True,
        )
    )
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    # 1. Full 200 download
    with reader.open_decrypted_stream(storage, scope, obj.to_meta()) as s:
        assert s.status_code == 200
        assert s.content_length == len(plain)
        assert s.content_range is None
        assert s.headers["Accept-Ranges"] == "bytes"
        assert s.headers["Content-Length"] == str(len(plain))
        assert s.headers["Content-Length"] != str(len(blob))
        assert s.headers["ETag"] != cipher_etag
        assert s.headers["ETag"] == build_plaintext_etag("vid-multi", s.metadata.plain_sha256)
        out = b"".join(s.iter_bytes())
    assert out == plain

    # 2. Cross-chunk 206 Range (spans chunk 0, 1, 2)
    with reader.open_decrypted_stream(storage, scope, obj.to_meta(), range_header="bytes=65500-131200") as s:
        assert s.status_code == 206
        assert s.content_length == 131200 - 65500 + 1
        assert s.content_range == f"bytes 65500-131200/{len(plain)}"
        assert s.headers["Content-Range"] == f"bytes 65500-131200/{len(plain)}"
        part = b"".join(s.iter_bytes())
    assert part == plain[65500:131201]

    # 3. Suffix Range (last 300 bytes)
    with reader.open_decrypted_stream(storage, scope, obj.to_meta(), range_header="bytes=-300") as s:
        assert s.status_code == 206
        assert s.content_range == f"bytes {len(plain) - 300}-{len(plain) - 1}/{len(plain)}"
        part = b"".join(s.iter_bytes())
    assert part == plain[-300:]

    # 4. Open-ended Range (from 200000 to EOF)
    with reader.open_decrypted_stream(storage, scope, obj.to_meta(), range_header="bytes=200000-") as s:
        assert s.status_code == 206
        part = b"".join(s.iter_bytes())
    assert part == plain[200000:]

    # 5. Multi-range degrades to full 200 per §3.4 #2
    with reader.open_decrypted_stream(storage, scope, obj.to_meta(), range_header="bytes=0-10, 20-30") as s:
        assert s.status_code == 200
        assert s.content_range is None
        assert b"".join(s.iter_bytes()) == plain

    # 6. Unsatisfiable Range -> HTTP 416
    with pytest.raises(RangeNotSatisfiableError) as exc_416:
        reader.open_decrypted_stream(storage, scope, obj.to_meta(), range_header=f"bytes={len(plain)}-")
    assert exc_416.value.content_range == f"bytes */{len(plain)}"

    # 7. Async streaming (200 + 206 + 416)
    async def _run_async():
        async with storage.make_async_client(backend) as aclient:
            async with await reader.open_decrypted_stream_async(
                storage, aclient, scope, obj.to_meta(), range_header="bytes=65500-131200"
            ) as astream:
                assert astream.status_code == 206
                chunks = [c async for c in astream.aiter_bytes()]
                assert b"".join(chunks) == plain[65500:131201]

            async with await reader.open_decrypted_stream_async(
                storage, aclient, scope, obj.to_meta()
            ) as astream_full:
                assert astream_full.status_code == 200
                chunks_full = [c async for c in astream_full.aiter_bytes()]
                assert b"".join(chunks_full) == plain

            with pytest.raises(RangeNotSatisfiableError):
                await reader.open_decrypted_stream_async(
                    storage, aclient, scope, obj.to_meta(), range_header="bytes=999999-"
                )

    asyncio.run(_run_async())


def test_empty_zero_byte_file_authenticates_tail_chunk_and_rejects_range(tmp_path):
    """Per §3.4 #2: 0-byte full download MUST still verify the 16-byte final chunk tag."""
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    blob = encrypt_bytes(b"", mk=mk, cat="output", relpath="empty.txt", mime="text/plain")

    backend = MockDriveBackend()
    obj = backend.add(MockDriveObject(file_id="empty-1", data=blob, name="e.cgsenc"))
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    # Small file fast-path: served in 1 HTTP Range request and verifies 16B tail tag.
    with reader.open_decrypted_stream(storage, scope, obj.to_meta()) as s:
        assert s.status_code == 200
        assert s.content_length == 0
        assert b"".join(s.iter_bytes()) == b""
    assert len(backend.requests) == 1

    # Any single range on 0-byte file -> 416
    with pytest.raises(RangeNotSatisfiableError) as exc_416:
        reader.open_decrypted_stream(storage, scope, obj.to_meta(), range_header="bytes=0-0")
    assert exc_416.value.content_range == "bytes */0"

    # Flip 1 bit in the 16-byte tail chunk tag -> MUST raise AuthenticationError!
    tampered = bytearray(blob)
    tampered[-1] ^= 0x01
    obj_bad = backend.add(MockDriveObject(file_id="empty-bad", data=bytes(tampered), name="eb.cgsenc"))
    with reader.open_decrypted_stream(storage, scope, obj_bad.to_meta()) as s:
        with pytest.raises(AuthenticationError):
            list(s.iter_bytes())


# ---------------------------------------------------------------------------
# 6. Upstream Hardening & Version Drift Protection (§3.4 #3)
# ---------------------------------------------------------------------------


def test_rejects_unexpected_200_gzip_range_mismatch_short_read_and_over_read(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    plain = os.urandom(150_000)
    blob = encrypt_bytes(plain, mk=mk, cat="output", relpath="big.bin", mime="application/octet-stream")
    backend = MockDriveBackend()
    obj = backend.add(MockDriveObject(file_id="hard-1", data=blob, name="h.cgsenc", etag='"e1"'))
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache"))

    # 1. Unexpected 200 OK instead of 206 Partial Content
    backend.forced_responses.append(httpx.Response(200, content=blob))
    with pytest.raises(UpstreamRangeError, match="unexpected 200 OK"):
        reader.inspect_header(storage, scope, obj.to_meta(), use_cache=False)

    # 2. Unexpected Content-Encoding: gzip
    backend.forced_responses.append(
        httpx.Response(
            206,
            content=gzip.compress(blob[:INITIAL_HEADER_READ_BYTES]),
            headers={
                "Content-Range": f"bytes 0-{INITIAL_HEADER_READ_BYTES - 1}/{len(blob)}",
                "Content-Encoding": "gzip",
            },
        )
    )
    with pytest.raises(UpstreamRangeError, match="Content-Encoding"):
        reader.inspect_header(storage, scope, obj.to_meta(), use_cache=False)

    # 3. Content-Range start mismatch
    backend.forced_responses.append(
        httpx.Response(
            206,
            content=blob[10:INITIAL_HEADER_READ_BYTES],
            headers={"Content-Range": f"bytes 10-{INITIAL_HEADER_READ_BYTES - 1}/{len(blob)}"},
        )
    )
    with pytest.raises(UpstreamRangeError, match="start mismatch"):
        reader.inspect_header(storage, scope, obj.to_meta(), use_cache=False)

    # 4a. Content-Length disagrees with Content-Range
    backend.forced_responses.append(
        httpx.Response(
            206,
            content=blob[:100],
            headers={"Content-Range": f"bytes 0-{INITIAL_HEADER_READ_BYTES - 1}/{len(blob)}"},
        )
    )
    with pytest.raises(UpstreamRangeError, match="Content-Length mismatch"):
        reader.inspect_header(storage, scope, obj.to_meta(), use_cache=False)

    # 4b. True streaming short read (no Content-Length header, stream closes early)
    class _ChunkedStream(httpx.SyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __iter__(self):
            yield self._payload

    backend.forced_responses.append(
        httpx.Response(
            206,
            stream=_ChunkedStream(blob[:100]),
            headers={"Content-Range": f"bytes 0-{INITIAL_HEADER_READ_BYTES - 1}/{len(blob)}"},
        )
    )
    with pytest.raises(UpstreamRangeError, match="short read"):
        reader.inspect_header(storage, scope, obj.to_meta(), use_cache=False)

    # 5. True streaming over-read (no Content-Length header, stream yields extra bytes past Content-Range)
    backend.forced_responses.append(
        httpx.Response(
            206,
            stream=_ChunkedStream(blob[: INITIAL_HEADER_READ_BYTES + 10]),
            headers={"Content-Range": f"bytes 0-{INITIAL_HEADER_READ_BYTES - 1}/{len(blob)}"},
        )
    )
    with pytest.raises(UpstreamRangeError, match="over-delivered"):
        reader.inspect_header(storage, scope, obj.to_meta(), use_cache=False)


def test_version_change_between_header_and_body_raises_and_does_not_cache(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    plain_v1 = os.urandom(150_000)
    plain_v2 = os.urandom(150_000)
    blob_v1 = encrypt_bytes(plain_v1, mk=mk, cat="output", relpath="v.mp4", mime="video/mp4")
    blob_v2 = encrypt_bytes(plain_v2, mk=mk, cat="output", relpath="v.mp4", mime="video/mp4")

    # Case A: ETag changes between header read and body slice read.
    backend = MockDriveBackend()
    obj = backend.add(MockDriveObject(file_id="drift-etag", data=blob_v1, name="d.cgsenc", etag='"v1"'))
    calls = {"n": 0}

    def _flip_etag_on_second(fid, req, o):
        calls["n"] += 1
        if calls["n"] == 2:
            o.etag = '"v2"'
            o.data = blob_v2
        return None

    backend.on_media_request = _flip_etag_on_second
    storage = MockStorage(backend)
    cache = EncryptedReaderCache(cache_root=tmp_path / "cache-drift")
    reader = DriveEncryptedReader(vault=vault, cache=cache)

    with pytest.raises(RemoteVersionChangedError):
        reader.open_decrypted_stream(storage, scope, obj.to_meta(), range_header="bytes=70000-80000")
    # Failed read MUST NOT cache a positive result.
    assert cache.get(scope, "drift-etag", obj.to_meta().remote_version) is None

    # Case B: No ETag/generation provided; version drifts mid-stream and is caught by post_verify.
    backend2 = MockDriveBackend()
    obj2 = backend2.add(
        MockDriveObject(file_id="drift-ver", data=blob_v1, name="d2.cgsenc", version="10", etag=None, generation=None)
    )
    meta_before = obj2.to_meta()
    calls2 = {"n": 0}

    def _bump_version_after_body(fid, req, o):
        calls2["n"] += 1
        if calls2["n"] == 2:
            o.version = "11"
        return None

    backend2.on_media_request = _bump_version_after_body
    storage2 = MockStorage(backend2)
    cache2 = EncryptedReaderCache(cache_root=tmp_path / "cache-drift2")
    reader2 = DriveEncryptedReader(vault=vault, cache=cache2)

    with reader2.open_decrypted_stream(storage2, scope, meta_before, range_header="bytes=70000-80000") as s:
        with pytest.raises(RemoteVersionChangedError):
            list(s.iter_bytes())
    assert cache2.get(scope, "drift-ver", meta_before.remote_version) is None


def test_midstream_chunk_tamper_stops_before_yielding_corrupt_chunk(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    plain = os.urandom(150_000)  # 3 chunks
    blob = bytearray(encrypt_bytes(plain, mk=mk, cat="output", relpath="t.bin", mime="application/octet-stream"))
    hdr = parse_header(blob[:HEADER_SIZE])
    # Tamper chunk 1 (leave chunk 0 intact)
    chunk1_offset = hdr.data_offset + 65_552 + 10
    blob[chunk1_offset] ^= 0xAA

    backend = MockDriveBackend()
    obj = backend.add(MockDriveObject(file_id="tamper-mid", data=bytes(blob), name="tm.cgsenc", etag='"e1"'))
    storage = MockStorage(backend)
    cache = EncryptedReaderCache(cache_root=tmp_path / "cache-tamper")
    reader = DriveEncryptedReader(vault=vault, cache=cache)

    yielded: list[bytes] = []
    with reader.open_decrypted_stream(storage, scope, obj.to_meta()) as s:
        with pytest.raises(AuthenticationError):
            for piece in s.iter_bytes():
                yielded.append(piece)

    # Chunk 0 was authenticated and yielded; corrupted chunk 1 was NEVER yielded.
    assert b"".join(yielded) == plain[:65_536]
    # Failed stream did not write cache.
    assert cache.get(scope, "tamper-mid", obj.to_meta().remote_version) is None


# ---------------------------------------------------------------------------
# 7. Cold-Start Header Concurrency Cap (4), 401 Refresh & 429 Retry-After
# ---------------------------------------------------------------------------


def test_cold_start_batch_header_read_respects_concurrency_limit_4(tmp_path):
    assert DEFAULT_HEADER_READ_CONCURRENCY == 4
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    backend = MockDriveBackend()
    backend.media_delay_seconds = 0.03

    metas: list[RemoteObjectMeta] = []
    for i in range(12):
        blob = encrypt_bytes(f"doc-{i}".encode(), mk=mk, cat="output", relpath=f"f{i}.txt", mime="text/plain")
        obj = backend.add(MockDriveObject(file_id=f"batch-{i}", data=blob, name=f"{i}.cgsenc", version="1"))
        metas.append(obj.to_meta())

    storage = MockStorage(backend)
    reader = DriveEncryptedReader(
        vault=vault,
        cache=EncryptedReaderCache(cache_root=tmp_path / "cache-batch"),
        header_concurrency=4,
    )
    results = reader.inspect_headers_batch(storage, scope, metas)
    assert len(results) == 12
    assert [r.metadata.relpath for r in results if r.metadata] == [f"f{i}.txt" for i in range(12)]
    assert 1 < backend.max_concurrent_media_requests <= 4


def test_429_retry_after_and_401_token_refresh(tmp_path):
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_id, mk = _init_vault_with_key(tmp_path, scope)
    blob = encrypt_bytes(b"retry-ok", mk=mk, cat="output", relpath="ok.txt", mime="text/plain")
    backend = MockDriveBackend()
    obj = backend.add(MockDriveObject(file_id="retry-1", data=blob, name="r.cgsenc"))
    backend.require_token = "tok-refreshed"

    # Sequence: 401 (triggers token refresh) -> 429 with Retry-After: 3 -> 206 success.
    backend.forced_responses = [
        httpx.Response(401, json={"error": "expired"}),
        httpx.Response(429, headers={"Retry-After": "3"}),
    ]
    sleeps: list[float] = []
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(
        vault=vault,
        cache=EncryptedReaderCache(cache_root=tmp_path / "cache-retry"),
        sleeper=sleeps.append,
    )

    res = reader.inspect_header(storage, scope, obj.to_meta())
    assert res.status == STATUS_OK
    assert storage.google.refresh_calls == 1
    assert sleeps == [3.0]


# ---------------------------------------------------------------------------
# 8. Pure Helpers: MIME Allowlist, Sniffing & Category Inference
# ---------------------------------------------------------------------------


def test_pure_helpers_mime_and_category_mapping():
    assert expected_category_for_parent_relpath("output/_enc/2026-12") == "output"
    assert expected_category_for_parent_relpath("user/_enc_workflows") == "workflow"
    assert expected_category_for_parent_relpath("user/_enc/sub") == "user"
    assert expected_category_for_parent_relpath("workflows-archived/_enc") == "archived"
    assert expected_category_for_parent_relpath("warmup/_enc") == "warmup"
    assert expected_category_for_parent_relpath("input/_enc") == "input"
    assert expected_category_for_parent_relpath("output/plain") is None

    assert is_inline_preview_mime("image/png") is True
    assert is_inline_preview_mime("video/mp4; codecs=avc1") is True
    assert is_inline_preview_mime("text/html") is False
    assert is_inline_preview_mime("image/svg+xml") is False
    assert is_inline_preview_mime("application/javascript") is False

    assert detect_actual_media_mime(_make_png_bytes(8, 8)) == "image/png"
    assert detect_actual_media_mime(_make_webp_bytes(8, 8)) == "image/webp"
    assert detect_actual_media_mime(b"\xff\xd8\xff\xe0" + b"\x00" * 16) == "image/jpeg"
    assert detect_actual_media_mime(b"GIF89a" + b"\x00" * 10) == "image/gif"
    assert detect_actual_media_mime(b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 8) == "video/mp4"
    assert detect_actual_media_mime(b"\x1a\x45\xdf\xa3" + b"\x00" * 12) == "video/webm"
    assert detect_actual_media_mime(b"<html>bad</html>") is None

    assert is_encrypted_drive_candidate(name="abc.cgsenc") is True
    assert is_encrypted_drive_candidate(parent_relpath="output/_enc/2026-12", name="x") is True
    assert is_encrypted_drive_candidate(name="photo.png", parent_relpath="output") is False


def test_rotated_decrypt_only_key_reads_historical_objects_and_ignores_pending(tmp_path):
    """Historical decrypt_only keys remain readable after rotation; unconfirmed pending keys are excluded."""
    scope = VaultScope("owner-1", "acct-1", "native-comfy")
    vault, key_v1, mk_v1 = _init_vault_with_key(tmp_path, scope)

    # Rotate to v2 (demotes v1 to decrypt_only)
    gen_v2 = vault.generate_key(scope)
    vault.confirm_backup(scope, gen_v2.key_info.key_id, gen_v2.backup_json)
    vault.activate_key(scope, gen_v2.key_info.key_id)
    mk_v2 = vault.get_key_by_id(scope, gen_v2.key_info.key_id)

    # Also generate an unconfirmed pending v3 key (must NOT be used for decryption)
    gen_v3 = vault.generate_key(scope)
    mk_v3 = vault.get_key_by_id(scope, gen_v3.key_info.key_id, allow_pending=True)

    blob_v1 = encrypt_bytes(b"historical-v1", mk=mk_v1, cat="output", relpath="v1.txt", mime="text/plain")
    blob_v2 = encrypt_bytes(b"current-v2", mk=mk_v2, cat="output", relpath="v2.txt", mime="text/plain")
    blob_v3 = encrypt_bytes(b"pending-v3", mk=mk_v3, cat="output", relpath="v3.txt", mime="text/plain")

    backend = MockDriveBackend()
    o1 = backend.add(MockDriveObject(file_id="rot-1", data=blob_v1, name="1.cgsenc"))
    o2 = backend.add(MockDriveObject(file_id="rot-2", data=blob_v2, name="2.cgsenc"))
    o3 = backend.add(MockDriveObject(file_id="rot-3", data=blob_v3, name="3.cgsenc"))
    storage = MockStorage(backend)
    reader = DriveEncryptedReader(vault=vault, cache=EncryptedReaderCache(cache_root=tmp_path / "cache-rot"))

    _opened1, data1 = reader.read_decrypted_bytes(storage, scope, o1.to_meta())
    assert data1 == b"historical-v1"
    _opened2, data2 = reader.read_decrypted_bytes(storage, scope, o2.to_meta())
    assert data2 == b"current-v2"

    res_v3 = reader.inspect_header(storage, scope, o3.to_meta())
    assert res_v3.status == STATUS_MISSING_KEY
    assert res_v3.key_id == gen_v3.key_info.key_id


def test_head_revision_id_stabilizes_remote_version_across_drive_version_bumps():
    """Phase 5a regression: real Drive v3 `version` bumps with unchanged `headRevisionId` keep stable cache/read identity."""
    m1 = RemoteObjectMeta.from_drive_dict(
        {
            "id": "file_rev_1",
            "name": "a.cgsenc",
            "size": "1024",
            "version": "1",
            "headRevisionId": "rev-abc",
            "md5Checksum": "0123456789abcdef0123456789abcdef",
        }
    )
    m2_async_bump = RemoteObjectMeta.from_drive_dict(
        {
            "id": "file_rev_1",
            "name": "a.cgsenc",
            "size": "1024",
            "version": "2",
            "headRevisionId": "rev-abc",
            "md5Checksum": "0123456789abcdef0123456789abcdef",
        }
    )
    m3_real_edit = RemoteObjectMeta.from_drive_dict(
        {
            "id": "file_rev_1",
            "name": "a.cgsenc",
            "size": "1024",
            "version": "2",
            "headRevisionId": "rev-xyz",
            "md5Checksum": "0123456789abcdef0123456789abcdef",
        }
    )
    m_legacy_snap = RemoteObjectMeta.from_drive_dict(
        {
            "id": "file_rev_1",
            "name": "a.cgsenc",
            "size": "1024",
            "version": "1",
            "md5Checksum": "0123456789abcdef0123456789abcdef",
        }
    )
    assert m1.remote_version.startswith("rev=rev-abc|")
    assert m1.remote_version == m2_async_bump.remote_version
    assert m1.remote_version != m3_real_edit.remote_version
    assert DriveEncryptedReader._meta_content_unchanged(m1, m2_async_bump) is True
    assert DriveEncryptedReader._meta_content_unchanged(m1, m3_real_edit) is False
    # Persisted snapshot without headRevisionId upgrades cleanly against live metadata with same md5+size
    assert DriveEncryptedReader._meta_content_unchanged(m_legacy_snap, m2_async_bump) is True


