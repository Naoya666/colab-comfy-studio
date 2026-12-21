"""Regression tests for post-v0.4.4..v0.5.0 comprehensive audit P1 + P2 fixes (Backend & GPU)."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib

import httpx
from app.config import settings
from app.db import Base, Store
from app.gpu import (
    model_library,
    native_form,
    native_output_attribution,
    native_outputs,
    native_presets,
    native_workflow_prefs,
)
from app.gpu.model_sources import ModelError
from app.gpu.repository import Repository
from app.main import app
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from sqlalchemy import inspect as sa_inspect


def _png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def _make_png(*, pre_text: list[tuple[str, str]] | None = None, idat_size: int = 16) -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    parts = [b"\x89PNG\r\n\x1a\n", _png_chunk(b"IHDR", ihdr)]
    for k, v in pre_text or []:
        parts.append(_png_chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("utf-8")))
    parts.append(_png_chunk(b"IDAT", b"\x00" * idat_size))
    parts.append(_png_chunk(b"IEND", b""))
    return b"".join(parts)


# ---------------------------------------------------------------------------
# P1-1: upload-video 128 MiB Content-Length allowance in security_context
# ---------------------------------------------------------------------------


def test_upload_video_middleware_allows_128mib_content_length(monkeypatch):
    monkeypatch.setattr(settings, "studio_api_token", "audit-token")
    monkeypatch.setattr(settings, "max_upload_bytes", 100 * 1024 * 1024)
    headers = {
        "Authorization": "Bearer audit-token",
        "Content-Type": "application/json",
    }
    with TestClient(app) as client:
        # 110 MiB Content-Length on /upload-video must pass middleware (and reach route validation -> 409/422, NOT 413)
        r_video_ok = client.post(
            "/api/gpu/native/create/upload-video",
            headers={**headers, "Content-Length": str(110 * 1024 * 1024)},
            content=b"{}",
        )
        assert r_video_ok.status_code != 413

        # 130 MiB Content-Length on /upload-video MUST still be rejected by middleware with 413
        r_video_too_big = client.post(
            "/api/gpu/native/create/upload-video",
            headers={**headers, "Content-Length": str(130 * 1024 * 1024)},
            content=b"{}",
        )
        assert r_video_too_big.status_code == 413

        # Other endpoints remain capped at max_upload_bytes + 1 MiB
        r_other = client.post(
            "/api/gpu/native/create/upload-image",
            headers={**headers, "Content-Length": str(110 * 1024 * 1024)},
            content=b"{}",
        )
        assert r_other.status_code == 413


# ---------------------------------------------------------------------------
# P1-2: submit_native_create falls back to load_cached_object_info for SaveVideo CRF
# ---------------------------------------------------------------------------


def test_submit_native_create_uses_cached_object_info_for_save_video_crf(monkeypatch, tmp_path):
    from app import native_route_helpers
    from app.gpu import native, native_workspace

    monkeypatch.setattr(settings, "studio_api_token", "audit-token")
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())

    preset = native_presets.get_preset("minimax-h3-i2v")
    assert preset is not None
    api_graph = preset["api_graph"]

    captured_prompts: list[dict] = []

    class _FakeAsyncClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, url, **kwargs):
            if "/object_info" in url:
                raise httpx.ReadTimeout("ComfyUI busy")
            raise AssertionError(f"Unexpected GET {url}")

        async def post(self, url, **kwargs):
            if url.endswith("/prompt"):
                captured_prompts.append(kwargs["json"]["prompt"])
                return httpx.Response(200, json={"prompt_id": "pid-crf-1", "number": 1})
            raise AssertionError(f"Unexpected POST {url}")

    with TestClient(app) as client:
        repo = app.state.repo
        # Seed cached object_info with DynamicCombo SaveVideo schema (slim_object_info preserves __supports_h264_crf)
        cached_oi = native_form.slim_object_info({
            "SaveVideo": {
                "input": {
                    "required": {
                        "video": ["VIDEO"],
                        "filename_prefix": ["STRING", {"default": "video/ComfyUI"}],
                        "format": [
                            "COMFY_DYNAMICCOMBO_V3",
                            {
                                "options": [
                                    {
                                        "key": "mp4",
                                        "inputs": {
                                            "required": {
                                                "codec": [
                                                    "COMFY_DYNAMICCOMBO_V3",
                                                    {
                                                        "options": [
                                                            {
                                                                "key": "h264",
                                                                "inputs": {
                                                                    "required": {
                                                                        "encoding": [
                                                                            "COMFY_DYNAMICCOMBO_V3",
                                                                            {
                                                                                "options": [
                                                                                    {
                                                                                        "key": "re-encode",
                                                                                        "inputs": {
                                                                                            "required": {
                                                                                                "crf": ["FLOAT", {"default": 19}],
                                                                                            }
                                                                                        },
                                                                                    }
                                                                                ]
                                                                            },
                                                                        ]
                                                                    }
                                                                },
                                                            }
                                                        ]
                                                    },
                                                ]
                                            }
                                        },
                                    }
                                ]
                            },
                        ],
                    }
                }
            }
        })
        assert cached_oi["SaveVideo"]["__supports_h264_crf"] is True
        native_workflow_prefs.save_cached_object_info(repo, "owner", cached_oi, drive_account_id="acc-1")

        monkeypatch.setattr(
            native_route_helpers,
            "_require_ready_native_lease",
            lambda _repo, _uid: {"id": "lease-1", "owner_id": "owner", "account_id": "acc-1", "drive_account_id": "acc-1", "native_ready": True},
        )
        monkeypatch.setattr(native, "begin_write", lambda *a, **kw: None)
        monkeypatch.setattr(native, "update_write", lambda *a, **kw: None)

        async def _fake_backend(*a, **kw):
            return "http://comfy.test", {}

        monkeypatch.setattr(native, "backend_async", _fake_backend)
        monkeypatch.setattr(native_route_helpers, "_http_client", lambda _app: _FakeAsyncClient())
        monkeypatch.setattr(
            native_workflow_prefs,
            "resolve_drive_account_id",
            lambda _repo, _uid, **kw: "acc-1",
        )
        monkeypatch.setattr(
            native_workspace,
            "resolve_owner_drive_account",
            lambda _repo, _uid, **kw: "acc-1",
        )

        async def _fake_load_api(*a, **kw):
            return (api_graph, "cache", "acc-1", {"title": "H3 I2V", "preset_id": "minimax-h3-i2v"}, None)

        monkeypatch.setattr(native_route_helpers, "_load_executable_api_for_workflow", _fake_load_api)

        resp = client.post(
            "/api/gpu/native/create/submit",
            headers={"Authorization": "Bearer audit-token"},
            json={
                "source": "comfy",
                "path": "h3.json",
                "values": {"video_crf": 23},
            },
        )
        assert resp.status_code == 201, resp.text
        assert len(captured_prompts) == 1
        save_nodes = [n for n in captured_prompts[0].values() if n.get("class_type") == "SaveVideo"]
        assert save_nodes
        assert save_nodes[0]["inputs"].get("format") == "mp4"
        assert save_nodes[0]["inputs"].get("format.codec") == "h264"
        assert save_nodes[0]["inputs"].get("format.codec.encoding") == "re-encode"
        assert save_nodes[0]["inputs"].get("format.codec.encoding.crf") == 23.0


# ---------------------------------------------------------------------------
# P1-3 & P2-3: 401 refresh_mode="recover_401", bounded HTTP 200 streaming, pool_client trust_env=False
# ---------------------------------------------------------------------------


def test_png_range_probe_401_uses_recover_401_and_bounds_http_200_memory():
    png_bytes = _make_png(
        pre_text=[("studio_meta", json.dumps({"workflow_key": "comfy:a.json", "origin": "create"}))],
        idat_size=4 * 1024 * 1024,  # 4 MiB IDAT
    )
    calls: list[tuple[str, str | None, str | None]] = []
    bytes_sent = 0

    class _StrictGoogle:
        """Simulates real GoogleService._stored_token: only refreshes when refresh_mode == 'recover_401'."""

        def access_token(
            self,
            scope: str,
            *,
            refresh_mode: str = "normal",
            failed_token: str | None = None,
        ) -> str:
            calls.append((scope, refresh_mode, failed_token))
            if refresh_mode == "recover_401" and failed_token == "expired-tok":
                return "fresh-tok"
            return "expired-tok"

    class _CountingStream(httpx.SyncByteStream):
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def __iter__(self):
            nonlocal bytes_sent
            step = 65536
            for off in range(0, len(self._payload), step):
                chunk = self._payload[off : off + step]
                bytes_sent += len(chunk)
                yield chunk

    def _transport(req: httpx.Request) -> httpx.Response:
        if req.headers.get("Authorization") == "Bearer expired-tok":
            return httpx.Response(401, json={"error": "expired"})
        assert req.headers.get("Authorization") == "Bearer fresh-tok"
        # Simulate Drive ignoring Range and returning 200 OK full 4 MiB PNG
        return httpx.Response(200, stream=_CountingStream(png_bytes))

    class _FakeStorage:
        base_url = "https://drive.example.test/v3"
        google = _StrictGoogle()
        client = httpx.Client(transport=httpx.MockTransport(_transport))

    chunks = native_output_attribution.fetch_png_metadata_chunks_via_range(
        _FakeStorage(), "fid-401-200", file_size=len(png_bytes)
    )
    assert "studio_meta" in chunks
    assert ("drive", "recover_401", "expired-tok") in calls
    # Streaming stopped right after IDAT header without reading the full 4 MiB payload
    assert bytes_sent < 512 * 1024


def test_backfill_pool_client_disables_trust_env_and_redirects(monkeypatch):
    captured_kwargs: list[dict] = []
    orig_client = httpx.Client

    class _SpyClient(orig_client):
        def __init__(self, *args, **kwargs):
            captured_kwargs.append(dict(kwargs))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(native_output_attribution.httpx, "Client", _SpyClient)
    monkeypatch.setattr(
        native_output_attribution,
        "fetch_png_metadata_chunks_via_range",
        lambda *a, **kw: {},
    )
    store = Store("sqlite:///:memory:")
    repo = Repository(store)

    class _StubGoogle:
        def access_token(self, scope: str, **kw) -> str:
            return "tok"

    class _StubStorage:
        base_url = "https://drive.example.test/v3"
        google = _StubGoogle()
        client = _SpyClient()

    captured_kwargs.clear()

    items = [
        {"id": f"fid-{i}", "mime": "image/png", "filename": f"img-{i}.png", "size": 100}
        for i in range(4)
    ]
    try:
        native_output_attribution.backfill_attributions_batch(
            repo,
            "owner",
            items,
            storage=_StubStorage(),
            max_workers=2,
        )
    finally:
        pass
    assert captured_kwargs, "expected pool_client to be constructed"
    assert captured_kwargs[0].get("trust_env") is False
    assert captured_kwargs[0].get("follow_redirects") is False


def test_download_native_output_item_bytes_recovers_401():
    calls: list[tuple[str, str | None]] = []

    class _StrictGoogle:
        def access_token(self, scope: str, *, refresh_mode: str = "normal", failed_token: str | None = None) -> str:
            calls.append((refresh_mode, failed_token))
            if refresh_mode == "recover_401" and failed_token == "stale":
                return "renewed"
            return "stale"

    def _transport(req: httpx.Request) -> httpx.Response:
        if req.headers.get("Authorization") == "Bearer stale":
            return httpx.Response(401)
        return httpx.Response(200, content=b"ok-bytes")

    class _FakeStorage:
        base_url = "https://drive.example.test/v3"
        google = _StrictGoogle()
        client = httpx.Client(transport=httpx.MockTransport(_transport))

    data = native_outputs.download_native_output_item_bytes(
        {"id": "fid-1", "size": 8},
        _FakeStorage(),  # type: ignore[arg-type]
    )
    assert data == b"ok-bytes"
    assert ("recover_401", "stale") in calls


# ---------------------------------------------------------------------------
# P2-1: Direct upload / Drive import fast-path checks weight magic bytes
# ---------------------------------------------------------------------------


def test_model_library_drive_fast_path_rejects_spoofed_magic_bytes(monkeypatch):
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    repo = Repository(Store("sqlite:///:memory:"))

    spoofed_payload = b"PK\x03\x04fake-zip-pickle-renamed-to-safetensors"
    spoofed_sha = hashlib.sha256(spoofed_payload).hexdigest()
    spoofed_md5 = hashlib.md5(spoofed_payload, usedforsecurity=False).hexdigest()

    valid_payload = b'{"__metadata__":{}}valid-safetensors-bytes'
    valid_sha = hashlib.sha256(valid_payload).hexdigest()
    valid_md5 = hashlib.md5(valid_payload, usedforsecurity=False).hexdigest()

    class _PrefixDrive:
        _owns_client = False
        base_url = "https://www.googleapis.com/drive/v3"
        upload_url = "https://www.googleapis.com/upload/drive/v3"

        def __init__(self):
            self.range_headers: list[str | None] = []
            self.contents = {
                "fid-spoof": spoofed_payload,
                "fid-valid": valid_payload,
            }
            self.files = {
                "fid-spoof": {
                    "id": "fid-spoof",
                    "mimeType": "application/octet-stream",
                    "trashed": False,
                    "size": str(len(spoofed_payload)),
                    "md5Checksum": spoofed_md5,
                    "sha256Checksum": spoofed_sha,
                },
                "fid-valid": {
                    "id": "fid-valid",
                    "mimeType": "application/octet-stream",
                    "trashed": False,
                    "size": str(len(valid_payload)),
                    "md5Checksum": valid_md5,
                    "sha256Checksum": valid_sha,
                },
            }

        def model_cache(self):
            return {"folder_id": "root", "access_token": "t" * 30}

        def _ensure_ok(self, response, action):
            if response.status_code >= 300:
                raise ModelError("Drive " + action + "失败")
            return response.json()

        def _request(self, method, url, *, params=None, headers=None, **kwargs):
            params = params or {}
            headers = headers or {}
            fid = url.rsplit("/", 1)[-1]
            if params.get("alt") == "media":
                self.range_headers.append(headers.get("Range"))
                return httpx.Response(206, content=self.contents[fid][:64])
            return httpx.Response(200, json=self.files[fid])

    drive = _PrefixDrive()
    lib = model_library.ModelLibrary(repo, "owner", drive=drive)

    m_spoof = lib.add({
        "filename": "spoofed.safetensors",
        "model_type": "checkpoints",
        "architecture": "SDXL",
        "source": "upload",
        "drive_file_id": "fid-spoof",
    })
    model_library.ModelTransfer(lib, lib.enqueue(m_spoof["id"])).run()
    spoof_row = lib.get(m_spoof["id"])
    assert spoof_row["state"] == "failed"
    assert "扩展名不匹配" in (spoof_row.get("error") or "")

    m_valid = lib.add({
        "filename": "legit.safetensors",
        "model_type": "checkpoints",
        "architecture": "SDXL",
        "source": "upload",
        "drive_file_id": "fid-valid",
    })
    model_library.ModelTransfer(lib, lib.enqueue(m_valid["id"])).run()
    assert lib.get(m_valid["id"])["state"] == "ready"
    assert "bytes=0-63" in drive.range_headers


# ---------------------------------------------------------------------------
# P2-2 & P2-4: /create/view Content-Encoding + cleanup; upstream HTTPError/ValueError -> 502
# ---------------------------------------------------------------------------


def test_create_view_strips_content_length_when_encoded_and_closes_upstream(monkeypatch):
    from app.gpu import native

    monkeypatch.setattr(settings, "studio_api_token", "audit-token")

    state = {"closed_resp": False, "exited_cm": False, "accept_encoding": None}

    class _FakeResp:
        status_code = 200
        headers = {
            "content-type": "image/png",
            "content-encoding": "gzip",
            "content-length": "10",  # compressed length smaller than yielded bytes
        }

        async def aiter_bytes(self, _size: int):
            yield b"0123456789ABCDEFGH"

        async def aclose(self):
            state["closed_resp"] = True

    class _FakeClient:
        def build_request(self, method, url, *, params=None, headers=None, timeout=None):
            state["accept_encoding"] = (headers or {}).get("Accept-Encoding")
            return httpx.Request(method, url, params=params, headers=headers)

        async def send(self, req, stream=False):
            return _FakeResp()

    class _FakeCM:
        async def __aenter__(self):
            return _FakeClient()

        async def __aexit__(self, *a):
            state["exited_cm"] = True
            return False

    with TestClient(app) as client:
        from app import native_route_helpers

        monkeypatch.setattr(
            native_route_helpers,
            "_require_ready_native_lease",
            lambda _repo, _uid: {"id": "lease-1", "owner_id": "owner", "native_ready": True},
        )

        async def _fake_backend(*a, **kw):
            return "http://comfy.test", {}

        monkeypatch.setattr(native, "backend_async", _fake_backend)
        monkeypatch.setattr(native_route_helpers, "_http_client", lambda _app: _FakeCM())

        r = client.get(
            "/api/gpu/native/create/view",
            params={"filename": "out.png", "type": "output"},
            headers={"Authorization": "Bearer audit-token"},
        )
        assert r.status_code == 200
        assert r.content == b"0123456789ABCDEFGH"
        assert state["accept_encoding"] == "identity"
        assert "content-length" not in r.headers
        assert state["closed_resp"] is True
        assert state["exited_cm"] is True


def test_create_routes_map_upstream_errors_to_502_and_isolate_malformed_history(monkeypatch):
    from app.gpu import native, native_lease_rules

    monkeypatch.setattr(settings, "studio_api_token", "audit-token")

    class _BrokenClient:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def post(self, url, **kwargs):
            if url.endswith("/interrupt"):
                raise httpx.ConnectError("tunnel down")
            if url.endswith("/upload/image"):
                return httpx.Response(200, text="<html>not json</html>")
            raise AssertionError(url)

        async def get(self, url, **kwargs):
            if url.endswith("/queue"):
                return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
            if url.endswith("/history/pid-bad"):
                return httpx.Response(200, text="<html>bad gateway</html>")
            if url.endswith("/history/pid-ok"):
                return httpx.Response(
                    200,
                    json={
                        "pid-ok": {
                            "status": {"status_str": "success", "completed": True},
                            "outputs": {},
                        }
                    },
                )
            raise AssertionError(url)

    with TestClient(app) as client:
        from app import native_route_helpers

        monkeypatch.setattr(
            native_route_helpers,
            "_require_ready_native_lease",
            lambda _repo, _uid: {"id": "lease-1", "owner_id": "owner", "native_ready": True},
        )
        monkeypatch.setattr(
            native,
            "active_lease",
            lambda _repo, _uid: {"id": "lease-1", "owner_id": "owner", "native_ready": True},
        )
        monkeypatch.setattr(native_lease_rules, "restart_active", lambda _lease: False)
        monkeypatch.setattr(native, "begin_write", lambda *a, **kw: None)
        monkeypatch.setattr(native, "update_write", lambda *a, **kw: None)

        async def _fake_backend(*a, **kw):
            return "http://comfy.test", {}

        monkeypatch.setattr(native, "backend_async", _fake_backend)
        monkeypatch.setattr(native_route_helpers, "_http_client", lambda _app: _BrokenClient())

        r_int = client.post("/api/gpu/native/create/interrupt", headers={"Authorization": "Bearer audit-token"})
        assert r_int.status_code == 502

        r_up = client.post(
            "/api/gpu/native/create/upload-image",
            headers={"Authorization": "Bearer audit-token"},
            files={"file": ("a.png", _make_png(), "image/png")},
        )
        assert r_up.status_code == 502

        r_st = client.get(
            "/api/gpu/native/create/status",
            params={"prompt_ids": "pid-bad,pid-ok"},
            headers={"Authorization": "Bearer audit-token"},
        )
        assert r_st.status_code == 200, r_st.text
        items = r_st.json()["data"]["items"]
        assert items["pid-bad"]["state"] == "unknown"
        assert items["pid-ok"]["state"] == "completed"


# ---------------------------------------------------------------------------
# P2-5: minimax-h3-continue does not expose TrimAudioDuration.duration
# ---------------------------------------------------------------------------


def test_minimax_h3_continue_omits_trim_audio_duration_field():
    preset = native_presets.get_preset("minimax-h3-continue")
    assert preset is not None
    schema = native_form.inspect_api_graph_form(preset["api_graph"], preset_id="minimax-h3-continue")
    field_keys = {f["key"] for f in schema["fields"]}
    assert "duration" not in field_keys
    assert "length" in field_keys


# ---------------------------------------------------------------------------
# P2-6: extract_native_output_workflow returns attributed workflow_key & workflow_title
# ---------------------------------------------------------------------------


def test_extract_native_output_workflow_returns_attributed_workflow_meta(monkeypatch):
    store = Store("sqlite:///:memory:")
    repo = Repository(store)
    sample_api = {"1": {"class_type": "KSampler", "inputs": {"seed": 1}}}
    png_bytes = _make_png(
        pre_text=[
            ("prompt", json.dumps(sample_api)),
            ("studio_meta", json.dumps({"workflow_key": "comfy:portrait.json", "workflow_title": "人像精修", "origin": "create"})),
        ]
    )

    class _FakeGoogle:
        def access_token(self, scope: str, **kw) -> str:
            return "tok"

    class _FakeStorage:
        _owns_client = False
        base_url = "https://drive.example.test/v3"
        google = _FakeGoogle()
        client = httpx.Client(
            transport=httpx.MockTransport(lambda req: httpx.Response(206, content=png_bytes))
        )

    item = {
        "id": "fid-attr-wf",
        "filename": "out.png",
        "mime": "image/png",
        "size": len(png_bytes),
        "account_id": "acc-1",
    }
    monkeypatch.setattr(
        native_outputs,
        "resolve_output_item",
        lambda _repo, _owner, _fid, drive=None: (item, _FakeStorage(), False),
    )

    res = native_outputs.extract_native_output_workflow(repo, "owner", "fid-attr-wf")
    assert res["has_api_graph"] is True
    assert res["workflow_key"] == "comfy:portrait.json"
    assert res["workflow_title"] == "人像精修"


# ---------------------------------------------------------------------------
# P2-7: Retired gpu_model_dependencies table is not recreated by ORM metadata
# ---------------------------------------------------------------------------


def test_retired_gpu_model_dependencies_table_not_created_on_boot():
    assert "gpu_model_dependencies" not in Base.metadata.tables
    store = Store("sqlite:///:memory:")
    Repository(store)
    tables = set(sa_inspect(store.engine).get_table_names())
    assert "gpu_model_dependencies" not in tables
