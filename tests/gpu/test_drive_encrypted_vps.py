"""Integration & unit tests for Commit 2b: VPS encrypted gallery, Range, PNG, attribution, and ZIP.

Covers:
- Full / subtree / Changes incremental scan with plaintext + encrypted + isolated coexistence
- Deleting local DB snapshot + thumbnail/preview caches and rebuilding logical view from Drive
- Authenticated WebP thumbnail & local placeholder (never calls Drive thumbnailLink)
- 1600px HD preview cache separation and actual media MIME verification
- Content streaming: 200 / 206 / 416 / 304, plaintext ETag & Content-Length, MIME spoofing defense,
  strip_metadata=true, and fail-closed on missing_key/corrupt/legacy objects
- Encrypted PNG ComfyUI workflow extraction & attribution (sync completion + embedded attribution,
  never relying on legacy Drive st_* appProperties)
- Mixed plaintext + encrypted batch ZIP (with and without strip_metadata), hard pixel/size/concurrency=1
  strip bounds (never silently skipping), and disconnect on_close cleanup
- Trash parent-chain verification & cache invalidation for encrypted outputs
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import os
import re
import struct
import threading
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest
from app import native_outputs_routes
from app.batch_zip import (
    ZIP_STRIP_MAX_CONCURRENCY,
    open_zip_spool,
    parse_image_dimensions,
    spooled_file_streaming_response,
    strip_image_metadata_bounded,
)
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import native_output_attribution, native_outputs
from app.gpu.drive import FOLDER_MIME, DriveStorage
from app.gpu.drive_crypto import (
    build_drive_app_properties,
    compute_key_id,
    encrypt_bytes,
    format_key_file,
    generate_master_key,
)
from app.gpu.drive_encrypted_reader import (
    ENCRYPTED_PLACEHOLDER_MIME,
    ENCRYPTED_PLACEHOLDER_SVG,
    STATUS_CORRUPT,
    STATUS_LEGACY_X25519,
    STATUS_MISSING_KEY,
    STATUS_OK,
    DriveEncryptedReader,
    EncryptedReaderCache,
)
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.repository import Repository
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient
from PIL import Image

_RANGE_REQ_RE = re.compile(r"^bytes=(\d+)-(\d+)$")


# ---------------------------------------------------------------------------
# Helpers: PNG with ComfyUI tEXt chunks, WebP thumb, Vault & Mock Drive
# ---------------------------------------------------------------------------


def _png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def _make_png_with_comfy_meta(
    width: int = 48,
    height: int = 48,
    *,
    prompt: dict[str, Any] | None = None,
    workflow: dict[str, Any] | None = None,
) -> bytes:
    img = Image.new("RGB", (width, height), (30, 144, 255))
    base_buf = io.BytesIO()
    img.save(base_buf, format="PNG")
    raw = base_buf.getvalue()
    # Inject tEXt chunks right before IEND.
    iend_pos = raw.rfind(b"IEND") - 4
    assert iend_pos > 8
    injected = bytearray(raw[:iend_pos])
    if prompt is not None:
        injected.extend(_png_chunk(b"tEXt", b"prompt\x00" + json.dumps(prompt).encode("utf-8")))
    if workflow is not None:
        injected.extend(_png_chunk(b"tEXt", b"workflow\x00" + json.dumps(workflow).encode("utf-8")))
    injected.extend(raw[iend_pos:])
    return bytes(injected)


def _make_webp_thumb(width: int = 64, height: int = 64) -> bytes:
    img = Image.new("RGB", (width, height), (90, 200, 120))
    buf = io.BytesIO()
    img.save(buf, format="WEBP", quality=80)
    return buf.getvalue()


def _init_scope_vault(tmp_path: Path, scope: VaultScope) -> tuple[DriveVaultStore, str, bytes]:
    vault = DriveVaultStore(vault_root=tmp_path / "vault")
    mk = generate_master_key()
    kid = compute_key_id(mk).hex()
    backup = format_key_file(mk)
    vault.import_key(scope, backup)
    vault.confirm_backup(scope, kid, backup)
    vault.activate_key(scope, kid)
    return vault, kid, mk


@dataclass
class _MockNode:
    id: str
    name: str
    mime_type: str
    parents: list[str]
    data: bytes = b""
    version: str = "1"
    modified_time: str = "2026-12-18T10:00:00Z"
    app_properties: dict[str, str] = field(default_factory=dict)
    trashed: bool = False
    etag: str | None = None
    thumbnail_link: str | None = None

    def to_drive_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "name": self.name,
            "mimeType": self.mime_type,
            "parents": list(self.parents),
            "trashed": self.trashed,
            "modifiedTime": self.modified_time,
            "createdTime": self.modified_time,
            "version": self.version,
        }
        if self.mime_type != FOLDER_MIME:
            out["size"] = str(len(self.data))
            out["md5Checksum"] = hashlib.md5(self.data).hexdigest()
        if self.app_properties:
            out["appProperties"] = dict(self.app_properties)
        if self.thumbnail_link:
            out["thumbnailLink"] = self.thumbnail_link
        return out


class _MockDriveServer:
    """Complete Drive v3 mock supporting folder queries, Changes API, media Range, and PATCH trash."""

    def __init__(self, owner_id: str, subdir: str = "native-comfy") -> None:
        self.nodes: dict[str, _MockNode] = {}
        self.changes: list[dict[str, Any]] = []
        self.change_token = "tok-1"
        self.media_requests: list[tuple[str, str | None]] = []
        self.thumb_requests: list[str] = []

        self.add_folder("root-ai", "AI-Studio", ["root"])
        self.add_folder("owner-dir", owner_id, ["root-ai"])
        self.add_folder("native-dir", subdir, ["owner-dir"])
        self.add_folder("out-dir", "output", ["native-dir"])
        self.add_folder("enc-root", "_enc", ["out-dir"])
        self.add_folder("enc-month", "2026-12", ["enc-root"])

    def add_folder(self, fid: str, name: str, parents: list[str]) -> _MockNode:
        node = _MockNode(id=fid, name=name, mime_type=FOLDER_MIME, parents=parents)
        self.nodes[fid] = node
        return node

    def add_file(
        self,
        fid: str,
        name: str,
        parents: list[str],
        data: bytes,
        *,
        mime_type: str = "application/octet-stream",
        version: str = "1",
        modified_time: str = "2026-12-18T10:00:00Z",
        app_properties: dict[str, str] | None = None,
        etag: str | None = None,
        thumbnail_link: str | None = None,
    ) -> _MockNode:
        node = _MockNode(
            id=fid,
            name=name,
            mime_type=mime_type,
            parents=parents,
            data=data,
            version=version,
            modified_time=modified_time,
            app_properties=dict(app_properties or {}),
            etag=etag or f'"etag-{fid}-v{version}"',
            thumbnail_link=thumbnail_link,
        )
        self.nodes[fid] = node
        return node

    def handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        method = request.method.upper()

        if "googleusercontent" in str(request.url) or "thumbnail" in path.lower():
            self.thumb_requests.append(str(request.url))
            return httpx.Response(200, content=_make_webp_thumb())

        if path == "/drive/v3/changes/startPageToken":
            return httpx.Response(200, json={"startPageToken": self.change_token})

        if path == "/drive/v3/changes":
            batch = list(self.changes)
            self.changes.clear()
            next_tok = f"tok-{int(self.change_token.split('-')[1]) + 1}"
            self.change_token = next_tok
            return httpx.Response(200, json={"changes": batch, "newStartPageToken": next_tok})

        if path == "/drive/v3/files" and method == "GET":
            q = params.get("q", "")
            matched: list[dict[str, Any]] = []
            parent_m = re.search(r"'([^']+)' in parents", q)
            name_m = re.search(r"name = '([^']+)'", q)
            want_folder = FOLDER_MIME in q
            for node in self.nodes.values():
                if "trashed = false" in q and node.trashed:
                    continue
                if parent_m and parent_m.group(1) not in node.parents:
                    continue
                if name_m and node.name != name_m.group(1):
                    continue
                if want_folder and node.mime_type != FOLDER_MIME:
                    continue
                matched.append(node.to_drive_dict())
            return httpx.Response(200, json={"files": matched})

        m = re.match(r"^/drive/v3/files/([^/]+)$", path)
        if m:
            fid = m.group(1)
            node = self.nodes.get(fid)
            if node is None:
                return httpx.Response(404, json={"error": "not_found"})
            if method == "PATCH":
                body = json.loads(request.content.decode("utf-8"))
                if "trashed" in body:
                    node.trashed = bool(body["trashed"])
                return httpx.Response(200, json={"id": node.id, "trashed": node.trashed})
            if params.get("alt") == "media":
                range_hdr = request.headers.get("range")
                self.media_requests.append((fid, range_hdr))
                if not range_hdr:
                    headers = {"Content-Length": str(len(node.data))}
                    if node.etag:
                        headers["ETag"] = node.etag
                    return httpx.Response(200, content=node.data, headers=headers)
                rm = _RANGE_REQ_RE.fullmatch(range_hdr.strip())
                if not rm:
                    return httpx.Response(400, text="bad range")
                start, end = int(rm.group(1)), int(rm.group(2))
                total = len(node.data)
                if total == 0 or start >= total or end < start:
                    return httpx.Response(416, headers={"Content-Range": f"bytes */{total}"})
                clamped = min(end, total - 1)
                body = node.data[start : clamped + 1]
                headers = {
                    "Content-Range": f"bytes {start}-{clamped}/{total}",
                    "Content-Length": str(len(body)),
                }
                if node.etag:
                    headers["ETag"] = node.etag
                return httpx.Response(206, content=body, headers=headers)
            return httpx.Response(200, json=node.to_drive_dict())

        return httpx.Response(404, json={"error": "unhandled"})


class _FakeGoogle:
    def access_token(self, service: str, **_kw) -> str:
        return "mock-drive-token"


def _make_storage(repo: Repository, owner_id: str, account_id: str, server: _MockDriveServer) -> DriveStorage:
    return DriveStorage(
        {"id": "native-outputs", "owner_id": owner_id},
        repo,
        account_id=account_id,
        client=httpx.Client(transport=httpx.MockTransport(server.handle)),
        google=_FakeGoogle(),  # type: ignore[arg-type]
    )


def _build_test_app(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    owner_id: str = "owner-enc",
    account_id: str = "acct-enc",
):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "drive_vault_dir", tmp_path / "vault")
    native_outputs.invalidate_native_outputs_cache()

    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    repo.create(
        "accounts",
        owner_id,
        {
            "provider": "google",
            "alias": "Encrypted Drive",
            "is_default_drive": True,
            "enabled": True,
            "archived": False,
        },
        record_id=account_id,
    )

    scope = VaultScope(owner_id, account_id, "native-comfy")
    vault, key_id, mk = _init_scope_vault(tmp_path, scope)
    cache = EncryptedReaderCache(cache_root=tmp_path / "drive-enc-cache")
    reader = DriveEncryptedReader(vault=vault, cache=cache)
    server = _MockDriveServer(owner_id)

    def _fake_open_drive(r, oid, *, drive=None):
        if drive is not None:
            return drive, drive.account_id, "Encrypted Drive", False
        st = _make_storage(r, oid, account_id, server)
        return st, account_id, "Encrypted Drive", True

    monkeypatch.setattr(native_outputs, "_open_drive", _fake_open_drive)
    monkeypatch.setattr(native_outputs, "_get_encrypted_reader", lambda: reader)
    monkeypatch.setattr(
        native_outputs_routes,
        "_get_stream_client",
        lambda _app: (httpx.AsyncClient(transport=httpx.MockTransport(server.handle)), True),
    )

    app = FastAPI()

    @app.exception_handler(APIError)
    async def _handle_api_error(_request, exc: APIError):
        return JSONResponse(
            status_code=exc.status,
            content={"ok": False, "error": {"code": exc.code, "message": exc.message}},
        )
    app.state.repo = repo
    app.state.store = store
    app.include_router(native_outputs_routes.router)
    app.dependency_overrides[native_outputs_routes.current_user] = lambda: {"id": owner_id, "role": "admin"}
    app.dependency_overrides[native_outputs_routes.get_store] = lambda: store

    return app, TestClient(app), repo, store, server, scope, reader, key_id, mk


# ---------------------------------------------------------------------------
# 1. Gallery Indexing (Subtree + Incremental + Disaster Rebuild) & Isolation
# ---------------------------------------------------------------------------


def test_encrypted_gallery_scan_coexistence_isolation_incremental_and_db_rebuild(tmp_path, monkeypatch):
    app, client, repo, store, server, scope, reader, key_id, mk = _build_test_app(tmp_path, monkeypatch)

    plain_png = _make_png_with_comfy_meta(40, 40)
    enc_png = _make_png_with_comfy_meta(
        64,
        48,
        prompt={"1": {"class_type": "KSampler", "inputs": {"seed": 42}}},
        workflow={"id": "wf-uuid-1", "nodes": [{"id": 1, "type": "KSampler"}]},
    )
    thumb_webp = _make_webp_thumb(64, 48)
    enc_png_blob = encrypt_bytes(
        enc_png,
        mk=mk,
        cat="output",
        relpath="portraits/hero.png",
        mime="image/png",
        thumb_webp=thumb_webp,
        extra_meta={
            "width": 64,
            "height": 48,
            "attribution": {
                "workflow_key": "comfy:portraits/main.json",
                "workflow_title": "Portrait Master",
                "origin": "canvas",
            },
        },
    )

    # Missing key object (encrypted with unknown key)
    other_mk = generate_master_key()
    other_kid = compute_key_id(other_mk).hex()
    missing_key_blob = encrypt_bytes(
        plain_png,
        mk=other_mk,
        cat="output",
        relpath="hidden.png",
        mime="image/png",
    )

    # Corrupt object under _enc
    corrupt_blob = b"CGSENC\x00\x01" + b"\x00" * 200

    # Legacy X25519 object
    legacy_blob = b'{"scheme":"x25519-aes256gcm-v1","body":"..."}'

    # Seed Drive
    server.add_file("plain-1", "plain.png", ["out-dir"], plain_png, mime_type="image/png", modified_time="2026-12-18T09:00:00Z")
    server.add_file(
        "enc-png-1",
        "11111111-1111-1111-1111-111111111111.cgsenc",
        ["enc-month"],
        enc_png_blob,
        app_properties=build_drive_app_properties("output", key_id),
        modified_time="2026-12-18T11:00:00Z",
        thumbnail_link="https://lh3.googleusercontent.com/should-never-be-called=s220",
    )
    server.add_file(
        "enc-missing-1",
        "22222222-2222-2222-2222-222222222222.cgsenc",
        ["enc-month"],
        missing_key_blob,
        app_properties=build_drive_app_properties("output", other_kid),
        modified_time="2026-12-18T10:30:00Z",
    )
    server.add_file(
        "enc-corrupt-1",
        "33333333-3333-3333-3333-333333333333.cgsenc",
        ["enc-month"],
        corrupt_blob,
        app_properties=build_drive_app_properties("output", key_id),
        modified_time="2026-12-18T10:20:00Z",
    )
    server.add_file(
        "enc-legacy-1",
        "legacy.bin",
        ["enc-month"],
        legacy_blob,
        app_properties={"scheme": "x25519-aes256gcm-v1"},
        modified_time="2026-12-18T10:10:00Z",
    )

    resp = client.get("/api/gpu/native/outputs?refresh=true")
    assert resp.status_code == 200
    items = resp.json()["data"]["items"]
    by_id = {it["id"]: it for it in items}
    assert set(by_id.keys()) == {"plain-1", "enc-png-1", "enc-missing-1", "enc-corrupt-1", "enc-legacy-1"}

    # Plaintext item unchanged
    assert by_id["plain-1"]["encrypted"] is False
    assert by_id["plain-1"]["readable"] is True
    assert by_id["plain-1"]["filename"] == "plain.png"

    # Encrypted readable item exposes decrypted logical metadata & authenticated embedded attribution!
    enc_item = by_id["enc-png-1"]
    assert enc_item["encrypted"] is True
    assert enc_item["readable"] is True
    assert enc_item["encrypted_status"] == STATUS_OK
    assert enc_item["key_id"] == key_id
    assert enc_item["filename"] == "hero.png"
    assert enc_item["subfolder"] == "portraits"
    assert enc_item["path"] == "portraits/hero.png"
    assert enc_item["size"] == len(enc_png)
    assert enc_item["width"] == 64 and enc_item["height"] == 48
    assert enc_item["workflow_key"] == "comfy:portraits/main.json"
    assert enc_item["workflow_title"] == "Portrait Master"
    assert enc_item["origin"] == "canvas"

    # Isolated objects are visible with explicit status/key_id and strictly unreadable!
    assert by_id["enc-missing-1"]["readable"] is False
    assert by_id["enc-missing-1"]["encrypted_status"] == STATUS_MISSING_KEY
    assert by_id["enc-missing-1"]["key_id"] == other_kid
    assert by_id["enc-missing-1"]["content_url"] is None

    assert by_id["enc-corrupt-1"]["readable"] is False
    assert by_id["enc-corrupt-1"]["encrypted_status"] == STATUS_CORRUPT
    assert by_id["enc-legacy-1"]["readable"] is False
    assert by_id["enc-legacy-1"]["encrypted_status"] == STATUS_LEGACY_X25519

    # Never requested Drive's thumbnailLink for any encrypted object.
    assert server.thumb_requests == []

    # Attempting to read isolated objects via /content, /thumbnail, /preview, /workflow fails closed!
    for iso_id, expected_status in (("enc-missing-1", 409), ("enc-corrupt-1", 422), ("enc-legacy-1", 422)):
        for ep in ("content", "thumbnail", "preview", "workflow"):
            r = client.get(f"/api/gpu/native/outputs/{iso_id}/{ep}")
            assert r.status_code == expected_status, f"{iso_id}/{ep} returned {r.status_code}: {r.text}"

    # Incremental Changes API adds a new encrypted file without losing existing logical subfolder!
    enc_png2_blob = encrypt_bytes(
        plain_png,
        mk=mk,
        cat="output",
        relpath="landscapes/sunset.png",
        mime="image/png",
        thumb_webp=thumb_webp,
    )
    node_new = server.add_file(
        "enc-png-2",
        "44444444-4444-4444-4444-444444444444.cgsenc",
        ["enc-month"],
        enc_png2_blob,
        app_properties=build_drive_app_properties("output", key_id),
        modified_time="2026-12-18T12:00:00Z",
    )
    server.changes.append({"fileId": "enc-png-2", "removed": False, "file": node_new.to_drive_dict()})
    resp_inc = client.get("/api/gpu/native/outputs?refresh=true")
    assert resp_inc.status_code == 200
    inc_by_id = {it["id"]: it for it in resp_inc.json()["data"]["items"]}
    assert "enc-png-2" in inc_by_id
    assert inc_by_id["enc-png-2"]["subfolder"] == "landscapes"
    assert inc_by_id["enc-png-2"]["filename"] == "sunset.png"
    assert inc_by_id["enc-png-1"]["subfolder"] == "portraits"

    # Disaster recovery: wipe local DB snapshots + encrypted cache + preview cache and rebuild from Drive!
    native_outputs._delete_persisted_snapshots(store, "owner-enc")
    native_outputs.invalidate_native_outputs_cache()
    reader.cache.clear_scope(scope)
    resp_rebuilt = client.get("/api/gpu/native/outputs?refresh=true")
    assert resp_rebuilt.status_code == 200
    rebuilt_by_id = {it["id"]: it for it in resp_rebuilt.json()["data"]["items"]}
    assert rebuilt_by_id["enc-png-1"]["path"] == "portraits/hero.png"
    assert rebuilt_by_id["enc-png-2"]["path"] == "landscapes/sunset.png"
    assert rebuilt_by_id["enc-missing-1"]["encrypted_status"] == STATUS_MISSING_KEY


# ---------------------------------------------------------------------------
# 2. Thumbnail, Preview, Range 200/206/416/304, Strip Metadata, MIME Spoof & PNG Workflow
# ---------------------------------------------------------------------------


def test_encrypted_thumbnail_preview_range_strip_mime_spoof_and_workflow_extract(tmp_path, monkeypatch):
    app, client, repo, store, server, scope, reader, key_id, mk = _build_test_app(tmp_path, monkeypatch)

    prompt_graph = {"3": {"class_type": "KSampler", "inputs": {"seed": 777}}}
    ui_graph = {"id": "ui-wf-enc", "nodes": [{"id": 3, "type": "KSampler"}]}
    enc_png = _make_png_with_comfy_meta(80, 60, prompt=prompt_graph, workflow=ui_graph)
    thumb_webp = _make_webp_thumb(64, 48)
    enc_png_blob = encrypt_bytes(
        enc_png,
        mk=mk,
        cat="output",
        relpath="gallery/我的作品.png",
        mime="image/png",
        thumb_webp=thumb_webp,
    )

    # Multi-chunk MP4 video (> 180 KiB, NO embedded thumbnail)
    mp4_plain = b"\x00\x00\x00\x18ftypmp42" + os.urandom(190_000)
    enc_mp4_blob = encrypt_bytes(
        mp4_plain,
        mk=mk,
        cat="output",
        relpath="clips/demo.mp4",
        mime="video/mp4",
        thumb_webp=None,
    )

    # Spoofed MIME: claims image/png, actually HTML script payload
    spoof_plain = b"<html><script>alert(1)</script></html>"
    enc_spoof_blob = encrypt_bytes(
        spoof_plain,
        mk=mk,
        cat="output",
        relpath="evil/fake.png",
        mime="image/png",
        thumb_webp=None,
    )

    server.add_file(
        "enc-img",
        "img.cgsenc",
        ["enc-month"],
        enc_png_blob,
        app_properties=build_drive_app_properties("output", key_id),
        etag='"cipher-etag-img"',
    )
    server.add_file(
        "enc-vid",
        "vid.cgsenc",
        ["enc-month"],
        enc_mp4_blob,
        app_properties=build_drive_app_properties("output", key_id),
        etag='"cipher-etag-vid"',
    )
    server.add_file(
        "enc-spoof",
        "spoof.cgsenc",
        ["enc-month"],
        enc_spoof_blob,
        app_properties=build_drive_app_properties("output", key_id),
    )

    # 1. Embedded WebP thumbnail & placeholder for no-thumb video (ZERO Drive thumbnailLink calls)
    r_thumb = client.get("/api/gpu/native/outputs/enc-img/thumbnail")
    assert r_thumb.status_code == 200
    assert r_thumb.headers["content-type"].startswith("image/webp")
    assert r_thumb.content == thumb_webp

    r_vid_thumb = client.get("/api/gpu/native/outputs/enc-vid/thumbnail")
    assert r_vid_thumb.status_code == 200
    assert r_vid_thumb.headers["content-type"].startswith(ENCRYPTED_PLACEHOLDER_MIME)
    assert r_vid_thumb.content == ENCRYPTED_PLACEHOLDER_SVG
    assert server.thumb_requests == []

    # 2. HD Preview (caches under enc-preview-* key)
    r_prev = client.get("/api/gpu/native/outputs/enc-img/preview")
    assert r_prev.status_code == 200
    assert r_prev.headers["content-type"].startswith("image/webp")
    assert r_prev.content[:4] == b"RIFF" and r_prev.content[8:12] == b"WEBP"

    # 3. Full 200 download + plaintext Content-Length & ETag + RFC 5987 filename escaping + 304
    r_full = client.get("/api/gpu/native/outputs/enc-img/content")
    assert r_full.status_code == 200
    assert r_full.content == enc_png
    assert r_full.headers["content-length"] == str(len(enc_png))
    assert r_full.headers["content-length"] != str(len(enc_png_blob))
    assert r_full.headers["etag"] != '"cipher-etag-img"'
    assert r_full.headers["accept-ranges"] == "bytes"
    assert r_full.headers["x-content-type-options"] == "nosniff"
    assert "filename*=UTF-8''" in r_full.headers["content-disposition"]
    assert r_full.headers["content-disposition"].startswith("inline;")

    r_304 = client.get("/api/gpu/native/outputs/enc-img/content", headers={"If-None-Match": r_full.headers["etag"]})
    assert r_304.status_code == 304

    # 4. Video HTTP Range 206 (cross-chunk) & 416
    r_206 = client.get("/api/gpu/native/outputs/enc-vid/content", headers={"Range": "bytes=65500-131200"})
    assert r_206.status_code == 206
    assert r_206.content == mp4_plain[65500:131201]
    assert r_206.headers["content-range"] == f"bytes 65500-131200/{len(mp4_plain)}"
    assert r_206.headers["content-length"] == str(131200 - 65500 + 1)
    assert r_206.headers["etag"] != '"cipher-etag-vid"'

    r_416 = client.get("/api/gpu/native/outputs/enc-vid/content", headers={"Range": "bytes=9999999-"})
    assert r_416.status_code == 416
    assert r_416.headers["content-range"] == f"bytes */{len(mp4_plain)}"

    # 5. Strip metadata download (distinct clean ETag, ComfyUI tEXt chunks stripped!)
    r_clean = client.get("/api/gpu/native/outputs/enc-img/content?download=true&strip_metadata=true")
    assert r_clean.status_code == 200
    assert r_clean.headers["etag"] != r_full.headers["etag"]
    assert b"KSampler" not in r_clean.content
    assert r_clean.content.startswith(b"\x89PNG\r\n\x1a\n")
    assert r_clean.headers["content-disposition"].startswith("attachment;")

    # 6. MIME spoofing defense: spoofed HTML claiming image/png is downgraded to attachment + octet-stream!
    r_spoof = client.get("/api/gpu/native/outputs/enc-spoof/content")
    assert r_spoof.status_code == 200
    assert r_spoof.headers["content-disposition"].startswith("attachment;")
    assert r_spoof.headers["content-type"].startswith("application/octet-stream")

    # 7. PNG workflow metadata extraction on encrypted PNG
    r_wf = client.get("/api/gpu/native/outputs/enc-img/workflow")
    assert r_wf.status_code == 200
    wf_data = r_wf.json()["data"]
    assert wf_data["has_api_graph"] is True
    assert wf_data["api_graph"]["3"]["class_type"] == "KSampler"
    assert wf_data["has_ui_graph"] is True
    assert wf_data["ui_graph"]["id"] == "ui-wf-enc"


# ---------------------------------------------------------------------------
# 3. Attribution Rule: Encrypted Items Never Rely on Legacy st_* Properties
# ---------------------------------------------------------------------------


def test_encrypted_attribution_ignores_legacy_st_props_and_prefers_sync_and_embedded(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'attr.db'}")
    repo = Repository(store)
    owner_id = "owner-attr"

    # Record a pending prompt that would match `st_p="prompt-legacy"` for plaintext items.
    native_output_attribution.record_prompt_attribution(
        store,
        owner_id,
        "prompt-legacy",
        workflow_key="comfy:legacy.json",
        workflow_title="Legacy WF",
        origin="create",
        drive_account_id="acct-1",
    )

    items = [
        {
            "id": "enc-no-embed",
            "filename": "a.png",
            "subfolder": "",
            "mime": "image/png",
            "encrypted": True,
            "readable": True,
            # Even if malicious/stale st_p exists, encrypted items MUST NOT use it!
            "app_properties": {"st_p": "prompt-legacy"},
        },
        {
            "id": "enc-with-embed",
            "filename": "b.png",
            "subfolder": "",
            "mime": "image/png",
            "encrypted": True,
            "readable": True,
            "app_properties": {"st_p": "prompt-legacy"},
            "embedded_attribution": {
                "workflow_key": "comfy:encrypted_wf.json",
                "workflow_title": "Encrypted WF",
                "origin": "canvas",
            },
        },
        {
            "id": "plain-with-st",
            "filename": "c.png",
            "subfolder": "",
            "mime": "image/png",
            "encrypted": False,
            "app_properties": {"st_p": "prompt-legacy"},
        },
    ]

    resolved = native_output_attribution.bind_and_resolve_attributions(
        repo, owner_id, items, drive_account_id="acct-1"
    )
    assert "enc-no-embed" not in resolved
    assert resolved["enc-with-embed"]["workflow_key"] == "comfy:encrypted_wf.json"
    assert resolved["enc-with-embed"]["bound_via"] == "encrypted_embedded"
    assert resolved["plain-with-st"]["workflow_key"] == "comfy:legacy.json"
    assert resolved["plain-with-st"]["bound_via"] == "app_properties_prompt"


# ---------------------------------------------------------------------------
# 4. Mixed Plaintext + Encrypted Batch ZIP, Bounded Strip Limits & on_close
# ---------------------------------------------------------------------------


def test_mixed_plaintext_and_encrypted_batch_zip_and_strip_metadata(tmp_path, monkeypatch):
    app, client, repo, store, server, scope, reader, key_id, mk = _build_test_app(tmp_path, monkeypatch)

    plain_png = _make_png_with_comfy_meta(32, 32, prompt={"1": {"class_type": "PlainNode", "inputs": {}}})
    enc_png = _make_png_with_comfy_meta(48, 48, prompt={"2": {"class_type": "SecretNode", "inputs": {}}})
    enc_mp4 = b"\x00\x00\x00\x18ftypmp42" + b"video-body-data" * 500

    enc_png_blob = encrypt_bytes(enc_png, mk=mk, cat="output", relpath="set1/enc.png", mime="image/png")
    enc_mp4_blob = encrypt_bytes(enc_mp4, mk=mk, cat="output", relpath="set1/clip.mp4", mime="video/mp4")

    other_mk = generate_master_key()
    missing_blob = encrypt_bytes(plain_png, mk=other_mk, cat="output", relpath="locked.png", mime="image/png")

    server.add_file("p1", "plain.png", ["out-dir"], plain_png, mime_type="image/png")
    server.add_file(
        "e1",
        "e1.cgsenc",
        ["enc-month"],
        enc_png_blob,
        app_properties=build_drive_app_properties("output", key_id),
    )
    server.add_file(
        "e2",
        "e2.cgsenc",
        ["enc-month"],
        enc_mp4_blob,
        app_properties=build_drive_app_properties("output", key_id),
    )
    server.add_file(
        "e-missing",
        "em.cgsenc",
        ["enc-month"],
        missing_blob,
        app_properties=build_drive_app_properties("output", compute_key_id(other_mk).hex()),
    )

    # Batch including unreadable missing_key item fails closed!
    r_bad = client.post("/api/gpu/native/outputs/batch-download", json={"file_ids": ["p1", "e-missing"], "strip_metadata": False})
    assert r_bad.status_code == 409

    # Mixed plaintext + encrypted ZIP (original)
    r_t1 = client.post("/api/gpu/native/outputs/batch-download", json={"file_ids": ["p1", "e1", "e2"], "strip_metadata": False})
    assert r_t1.status_code == 200
    url1 = r_t1.json()["data"]["download_url"]
    r_zip1 = client.get(url1)
    assert r_zip1.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip1.content), "r") as zf:
        assert sorted(zf.namelist()) == ["plain.png", "set1/clip.mp4", "set1/enc.png"]
        assert zf.read("plain.png") == plain_png
        assert zf.read("set1/enc.png") == enc_png
        assert zf.read("set1/clip.mp4") == enc_mp4

    # Mixed plaintext + encrypted ZIP WITH strip_metadata=True
    r_t2 = client.post("/api/gpu/native/outputs/batch-download", json={"file_ids": ["p1", "e1", "e2"], "strip_metadata": True})
    assert r_t2.status_code == 200
    url2 = r_t2.json()["data"]["download_url"]
    r_zip2 = client.get(url2)
    assert r_zip2.status_code == 200
    with zipfile.ZipFile(io.BytesIO(r_zip2.content), "r") as zf:
        names = sorted(zf.namelist())
        assert names == ["plain_clean.png", "set1/clip.mp4", "set1/enc_clean.png"]
        assert b"PlainNode" not in zf.read("plain_clean.png")
        assert b"SecretNode" not in zf.read("set1/enc_clean.png")
        assert zf.read("set1/clip.mp4") == enc_mp4


def test_zip_strip_hard_pixel_size_concurrency_and_disconnect_on_close():
    assert ZIP_STRIP_MAX_CONCURRENCY == 1

    # Crafted minimal PNG with IHDR declaring 10,000 x 10,000 (100M pixels > 40M limit)
    ihdr_data = struct.pack(">IIBBBBB", 10_000, 10_000, 8, 2, 0, 0, 0)
    huge_dim_png = b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr_data) + _png_chunk(b"IDAT", b"x") + _png_chunk(b"IEND", b"")
    assert parse_image_dimensions(huge_dim_png, "image/png") == (10_000, 10_000)

    # Exceeding pixel limit MUST raise 413 IMAGE_TOO_MANY_PIXELS (never silently bypass!)
    with pytest.raises(APIError) as exc_px:
        strip_image_metadata_bounded(huge_dim_png, "image/png")
    assert exc_px.value.status == 413
    assert exc_px.value.code == "IMAGE_TOO_MANY_PIXELS"

    # Exceeding single-file byte limit MUST raise 413 PAYLOAD_TOO_LARGE
    valid_png = _make_png_with_comfy_meta(32, 32, prompt={"1": {"class_type": "Node", "inputs": {}}})
    with pytest.raises(APIError) as exc_sz:
        strip_image_metadata_bounded(valid_png, "image/png", max_bytes=16)
    assert exc_sz.value.status == 413
    assert exc_sz.value.code == "PAYLOAD_TOO_LARGE"

    # Concurrency limit = 1 for strip semaphore
    sem = threading.BoundedSemaphore(1)
    active = 0
    max_active = 0
    guard = threading.Lock()

    class _CountingSem:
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

    cs = _CountingSem()
    outputs: list[bytes] = []

    def _run():
        outputs.append(strip_image_metadata_bounded(valid_png, "image/png", semaphore=cs))  # type: ignore[arg-type]

    threads = [threading.Thread(target=_run) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(outputs) == 3
    assert max_active == 1

    # Early client disconnect releases spool and runs on_close exactly once.
    spool = open_zip_spool()
    spool.write(b"x" * (200 * 1024))
    closed_calls = {"n": 0}
    resp = spooled_file_streaming_response(
        spool,
        filename="test.zip",
        media_type="application/zip",
        on_close=lambda: closed_calls.__setitem__("n", closed_calls["n"] + 1),
    )
    async def _disconnect_mid_stream():
        gen = resp.body_iterator
        first = await gen.__anext__()
        assert len(first) > 0
        await gen.aclose()  # simulate abrupt client disconnect

    asyncio.run(_disconnect_mid_stream())
    assert spool.closed is True
    assert closed_calls["n"] == 1


# ---------------------------------------------------------------------------
# 5. Trash Encrypted Output Verifies Parent Chain & Invalidates Cache
# ---------------------------------------------------------------------------


def test_trash_encrypted_output_verifies_parent_chain_and_clears_cache(tmp_path, monkeypatch):
    app, client, repo, store, server, scope, reader, key_id, mk = _build_test_app(tmp_path, monkeypatch)

    png = _make_png_with_comfy_meta(32, 32)
    blob = encrypt_bytes(png, mk=mk, cat="output", relpath="trash_me.png", mime="image/png")
    node = server.add_file(
        "enc-trash-1",
        "t.cgsenc",
        ["enc-month"],
        blob,
        app_properties=build_drive_app_properties("output", key_id),
    )

    # Scan populates encrypted reader cache.
    r_list = client.get("/api/gpu/native/outputs?refresh=true")
    assert r_list.status_code == 200
    assert any(it["id"] == "enc-trash-1" for it in r_list.json()["data"]["items"])
    ver_token = f"v={node.version}|md5={hashlib.md5(blob).hexdigest()}|sz={len(blob)}"
    assert reader.cache.get(scope, "enc-trash-1", ver_token) is not None

    # DELETE route trashes Drive object and clears encrypted cache entry.
    r_del = client.delete("/api/gpu/native/outputs/enc-trash-1")
    assert r_del.status_code == 200
    assert node.trashed is True
    assert reader.cache.get(scope, "enc-trash-1", ver_token) is None
