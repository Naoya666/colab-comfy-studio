"""Regression tests for v0.5.1 pre-release audit findings (P0, P1, and key P2 fixes)."""

from __future__ import annotations

import io
import json
import struct
import zlib
from pathlib import Path

import httpx
import pytest
from app.config import settings
from app.db import (
    DriveCleanupJobRow,
    DriveCleanupPreviewRow,
    NativeOffloadedOutputRow,
    NativeOutputRedirectRow,
    Store,
    utc_isoformat,
    utcnow,
)
from app.gpu import (
    ccu,
    drive_outputs_governance,
    drive_usage,
    native_outputs,
    native_workflow_prefs,
    node_persistence,
)
from app.gpu import (
    drive_storage_governance as dsg,
)
from app.gpu.accounts import AccountService
from app.gpu.drive import DriveStorage
from app.gpu.google import GoogleService
from app.gpu.model_library import ModelLibrary
from app.gpu.model_sources import ModelError, Sources
from app.gpu.repository import Repository
from app.storage import native_pinned_thumb_path, write_native_pinned_thumb_from_bytes
from PIL import Image


class _FakeGoogle(GoogleService):
    def __init__(self, account_id: str | None = None):
        self.account_id = account_id

    def access_token(self, purpose: str = "drive", **_kw) -> str:
        return f"fake-token-{self.account_id or 'default'}"

    def status(self, **_kw):
        return {"drive": {"connected": True, "auth_state": "healthy"}, "colab": {"connected": False}}


def _make_store(tmp_path: Path, monkeypatch) -> tuple[Store, Repository]:
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "encryption_key", "")
    drive_usage.invalidate_drive_usage_cache()
    native_outputs.invalidate_native_outputs_cache()
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    return store, Repository(store)


def _seed_account(repo: Repository, account_id: str, alias: str, *, enabled: bool = True, auth_state: str = "healthy"):
    repo.create(
        "accounts",
        "owner",
        {
            "account_id": account_id,
            "alias": alias,
            "enabled": enabled,
            "archived": False,
            "allow_allocation": True,
        },
        record_id=account_id,
    )
    repo.create(
        "credentials",
        "owner",
        {
            "provider": "google",
            "purpose": "drive",
            "account_id": account_id,
            "encrypted_refresh_token": "enc-refresh",
            "scope": "https://www.googleapis.com/auth/drive.file",
            "auth_state": auth_state,
            "revoked": False,
        },
        record_id=f"cred-drive-{account_id}",
    )


def _make_png_bytes(text_chunks: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(buf, format="PNG")
    raw = buf.getvalue()
    if not text_chunks:
        return raw
    # Insert tEXt chunks right before IEND
    iend_pos = raw.rfind(b"IEND") - 4
    extra = bytearray()
    for k, v in text_chunks.items():
        data = k.encode("latin-1") + b"\x00" + v.encode("utf-8")
        crc = zlib.crc32(b"tEXt" + data) & 0xFFFFFFFF
        extra.extend(struct.pack(">I", len(data)) + b"tEXt" + data + struct.pack(">I", crc))
    return raw[:iend_pos] + bytes(extra) + raw[iend_pos:]


# ---------------------------------------------------------------------------
# P0 #2: Offloaded output preserved when stale persisted native_outputs snapshot exists
# ---------------------------------------------------------------------------


def test_p0_offloaded_output_not_deleted_by_stale_persisted_snapshot(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        _seed_account(repo, "acct-a", "Drive A")
        # Persist a stale pre-offload snapshot containing file_id="out-1"
        native_outputs._save_persisted_snapshot(
            store,
            "owner",
            "acct-a",
            "Drive A",
            synced_at=1000.0,
            items=[
                {
                    "id": "out-1",
                    "filename": "img.png",
                    "mime": "image/png",
                    "size": 1024,
                    "subfolder": "",
                    "created_at": "2026-12-01T00:00:00Z",
                    "modified_at": "2026-12-01T00:00:00Z",
                    "account_id": "acct-a",
                    "account_alias": "Drive A",
                }
            ],
            output_folder_id="out-folder-a",
            folders={},
            change_page_token=None,
        )
        # Create an offloaded row + pinned thumb for out-1
        png = _make_png_bytes()
        write_native_pinned_thumb_from_bytes("owner", "out-1", png)
        assert native_pinned_thumb_path("owner", "out-1").is_file()

        now = utcnow()
        with store.db_lock():
            with store.Session.begin() as session:
                session.add(
                    NativeOffloadedOutputRow(
                        id=drive_outputs_governance.offloaded_row_id("owner", "out-1"),
                        owner_id="owner",
                        account_id="acct-a",
                        file_id="out-1",
                        state="offloaded",
                        source_created_at=now,
                        data={
                            "filename": "img.png",
                            "mime": "image/png",
                            "size": 1024,
                            "subfolder": "",
                            "account_alias": "Drive A",
                            "offloaded_at": utc_isoformat(now),
                            "imgbed": {"url": "https://img.example/1.png", "remote_id": "r1"},
                        },
                        version=1,
                        created_at=now,
                        updated_at=now,
                    )
                )

        # Simulate a cached gallery load (stale_cache / cache) — must NOT delete the offloaded row!
        monkeypatch.setattr(native_outputs, "_trigger_background_sync", lambda *a, **kw: False)
        dummy_drive = DriveStorage(
            {"id": "t", "owner_id": "owner"},
            repo,
            google=_FakeGoogle("acct-a"),
            client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"files": []}))),
            account_id="acct-a",
        )
        res = native_outputs.list_native_outputs(repo, "owner", refresh=False, drive=dummy_drive)
        assert any(i["id"] == "out-1" and i.get("storage_state") == "drive_offloaded" for i in res["items"])
        assert drive_outputs_governance.get_offloaded_output(store, "owner", "out-1") is not None
        assert native_pinned_thumb_path("owner", "out-1").is_file()
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P0 #3: Cross-account model offload/delete rejected + preview target binding
# ---------------------------------------------------------------------------


def test_p0_cross_account_model_cleanup_blocked(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        _seed_account(repo, "acct-a", "Drive A")
        _seed_account(repo, "acct-b", "Drive B")
        model = repo.create(
            "model_library",
            "owner",
            {
                "filename": "b_model.safetensors",
                "display_name": "B Model",
                "model_type": "checkpoints",
                "state": "ready",
                "drive_file_id": "drive-file-on-b",
                "drive_account_id": "acct-b",
                "managed_file": True,
                "size": 2048,
                "source": "huggingface",
                "download_url": "https://huggingface.co/org/repo/resolve/main/b_model.safetensors",
            },
        )
        monkeypatch.setattr(
            drive_usage,
            "collect_drive_usage",
            lambda *a, **kw: {"connected": True, "account_id": "acct-a", "account_alias": "Drive A", "owner_folder_id": "root-a"},
        )
        monkeypatch.setattr(dsg, "analyze_model_references", lambda *a, **kw: {"by_model": {}})
        monkeypatch.setattr(dsg, "verify_model_external_source", lambda lib, row: (True, None))

        with pytest.raises(Exception) as blocked_exc:
            dsg.preview_cleanup(
                repo,
                "owner",
                account_id="acct-a",
                action="models_delete",
                delete_mode="trash",
                params={"model_ids": [model["id"]]},
            )
        assert getattr(blocked_exc.value, "code", None) == "CLEANUP_BLOCKED"
        assert "其他 Google Drive 账号" in str(blocked_exc.value)

        # Legacy model (drive_account_id=None -> default account) must reject non-default expected_account_id
        default_acct = AccountService.default_account_id("owner")
        legacy_model = repo.create(
            "model_library",
            "owner",
            {
                "filename": "legacy.safetensors",
                "model_type": "checkpoints",
                "state": "ready",
                "drive_file_id": "drive-legacy",
                "drive_account_id": None,
                "managed_file": True,
                "size": 1024,
                "version": 3,
            },
        )
        other_acct = "acct-b" if default_acct != "acct-b" else "acct-a"
        with pytest.raises(Exception) as exc_info:
            dsg.offload_single_model_to_remote(
                repo,
                "owner",
                legacy_model["id"],
                body={
                    "confirmed": True,
                    "expected_account_id": other_acct,
                    "expected_drive_file_id": "drive-legacy",
                    "expected_version": 3,
                },
                idempotency_key="idem-legacy-mismatch",
            )
        assert getattr(exc_info.value, "code", None) == "FINGERPRINT_MISMATCH"

        # Mismatched preview_id on single-model offload must fail with 409 PREVIEW_TARGET_MISMATCH
        now = utcnow()
        with store.db_lock():
            with store.Session.begin() as session:
                session.add(
                    DriveCleanupPreviewRow(
                        id="dcp_wrong_action",
                        owner_id="owner",
                        account_id="acct-a",
                        state="active",
                        expires_at=now,
                        data={"action": "trash_empty", "candidates": [{"target_id": "x"}]},
                        version=0,
                        created_at=now,
                        updated_at=now,
                    )
                )
        with pytest.raises(Exception) as exc_info2:
            dsg.offload_single_model_to_remote(
                repo,
                "owner",
                model["id"],
                body={"confirmed": True, "preview_id": "dcp_wrong_action"},
                idempotency_key="idem-mismatch-preview",
            )
        assert getattr(exc_info2.value, "code", None) == "PREVIEW_TARGET_MISMATCH"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P0 #4: /reconcile rejects active queued/running/reconciling cleanup jobs
# ---------------------------------------------------------------------------


def test_p0_reconcile_rejects_active_cleanup_job(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        now = utcnow()
        with store.db_lock():
            with store.Session.begin() as session:
                session.add(
                    DriveCleanupJobRow(
                        id="dcj_active_1",
                        owner_id="owner",
                        account_id="acct-a",
                        preview_id="dcp_1",
                        idempotency_key="idem-1",
                        state="running",
                        data={"action": "outputs_offload_imgbed", "delete_mode": "trash"},
                        version=0,
                        created_at=now,
                        updated_at=now,
                    )
                )
        with pytest.raises(Exception) as exc_info:
            dsg.reconcile_cleanup_job(repo, "owner", "dcj_active_1")
        assert getattr(exc_info.value, "code", None) == "CLEANUP_JOB_ACTIVE"
        assert getattr(exc_info.value, "status", None) == 409

        # Startup mark helper transitions crashed running job -> needs_reconcile without network
        assert dsg.mark_interrupted_drive_governance_on_startup(store) is True
        with store.db_lock():
            with store.Session() as session:
                row = session.get(DriveCleanupJobRow, "dcj_active_1")
                assert row is not None and row.state == "needs_reconcile"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P1 #1: restore_offloaded_output_to_drive rolls back 'restoring' on account error
# ---------------------------------------------------------------------------


def test_p1_restore_offloaded_output_rolls_back_on_account_error(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        _seed_account(repo, "acct-disabled", "Disabled Drive", enabled=False)
        now = utcnow()
        row_id = drive_outputs_governance.offloaded_row_id("owner", "off-file-1")
        with store.db_lock():
            with store.Session.begin() as session:
                session.add(
                    NativeOffloadedOutputRow(
                        id=row_id,
                        owner_id="owner",
                        account_id="acct-disabled",
                        file_id="off-file-1",
                        state="offloaded",
                        source_created_at=now,
                        data={"filename": "a.png", "mime": "image/png", "imgbed": {"url": "https://img.example/a.png"}},
                        version=0,
                        created_at=now,
                        updated_at=now,
                    )
                )
        with pytest.raises(Exception):
            drive_outputs_governance.restore_offloaded_output_to_drive(repo, "owner", "off-file-1")

        # Must revert back to 'offloaded', never stay stuck in 'restoring'!
        with store.db_lock():
            with store.Session() as session:
                rec = session.get(NativeOffloadedOutputRow, row_id)
                assert rec is not None
                assert rec.state == "offloaded"
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P1 #2: verify_model_external_source direct-URL checks status, MIME, and size
# ---------------------------------------------------------------------------


def test_p1_verify_model_external_source_direct_url_validation(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        lib = ModelLibrary(repo, "owner")
        base_model = {
            "id": "m1",
            "filename": "w.safetensors",
            "source": "url",
            "download_url": "https://cdn.example.com/weights/w.safetensors",
            "size": 4096,
        }

        # 405 / 416 / 501 must fail closed
        monkeypatch.setattr(lib.http, "probe_range", lambda url: {"status_code": 405, "content_type": "application/octet-stream"})
        ok, reason = dsg.verify_model_external_source(lib, base_model)
        assert not ok and "405" in (reason or "")

        # 200 text/html login page must fail closed
        monkeypatch.setattr(lib.http, "probe_range", lambda url: {"status_code": 200, "content_type": "text/html; charset=utf-8", "content_length": "4096"})
        ok, reason = dsg.verify_model_external_source(lib, base_model)
        assert not ok and "HTML" in (reason or "")

        # 206 with mismatched total size in content-range must fail closed
        monkeypatch.setattr(lib.http, "probe_range", lambda url: {"status_code": 206, "content_type": "application/octet-stream", "content_range": "bytes 0-0/9999"})
        ok, reason = dsg.verify_model_external_source(lib, base_model)
        assert not ok and "大小" in (reason or "")

        # 206 with matching content-range total size passes
        monkeypatch.setattr(lib.http, "probe_range", lambda url: {"status_code": 206, "content_type": "application/octet-stream", "content_range": "bytes 0-0/4096"})
        ok, reason = dsg.verify_model_external_source(lib, base_model)
        assert ok and reason is None
    finally:
        lib.close()
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P1 #3 & P2: drive_usage persisted snapshot invalidation + favorites 'ids' proof
# ---------------------------------------------------------------------------


def test_p1_drive_usage_invalidate_clears_persisted_snapshot_and_favorites_proof(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        drive_usage._save_persisted_snapshot(
            repo,
            "owner",
            "acct-a",
            {"connected": True, "account_id": "acct-a", "scanned_at": "2026-12-10T00:00:00Z"},
        )
        assert drive_usage.load_persisted_drive_usage_snapshot(repo, "owner", "acct-a") is not None
        drive_usage.invalidate_drive_usage_cache("owner", "acct-a", store=store)
        assert drive_usage.load_persisted_drive_usage_snapshot(repo, "owner", "acct-a") is None

        # Favorites stored under 'ids' must be recognized by _collect_historical_studio_ids
        native_outputs._save_favorites(store, "owner", {"fav-file-99"})
        known = drive_usage._collect_historical_studio_ids(repo, "owner", set())
        assert "fav-file-99" in known
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P1 #4 & P2: Redirected file_id propagation, display_name fallback, offloaded bytes
# ---------------------------------------------------------------------------


def test_p1_redirected_extract_workflow_uses_new_id_and_display_name(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        now = utcnow()
        with store.db_lock():
            with store.Session.begin() as session:
                session.add(
                    NativeOutputRedirectRow(
                        id="redir-1",
                        owner_id="owner",
                        old_file_id="old-id-1",
                        new_file_id="new-id-2",
                        state="active",
                        data={},
                        version=0,
                        created_at=now,
                        updated_at=now,
                    )
                )
        api_graph = {"1": {"class_type": "KSampler", "inputs": {"seed": 42}}}
        png = _make_png_bytes({"prompt": json.dumps(api_graph)})
        seen_range_ids: list[str] = []

        def fake_resolve(r, o, fid, drive=None):
            resolved = drive_outputs_governance.resolve_output_redirect(store, o, fid)
            dummy_drive = DriveStorage(
                {"id": "t", "owner_id": o},
                r,
                google=_FakeGoogle("acct-a"),
                client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, content=png))),
                account_id="acct-a",
            )
            return (
                {
                    "id": resolved,
                    "filename": "out.png",
                    "mime": "image/png",
                    "size": len(png),
                    "account_id": "acct-a",
                },
                dummy_drive,
                True,
            )

        from app.gpu import native_output_attribution

        def fake_fetch_chunks(storage, fid, **kw):
            seen_range_ids.append(fid)
            return {"prompt": json.dumps(api_graph)}

        monkeypatch.setattr(native_outputs, "resolve_output_item", fake_resolve)
        monkeypatch.setattr(native_output_attribution, "fetch_png_metadata_chunks_via_range", fake_fetch_chunks)
        monkeypatch.setattr(
            native_output_attribution,
            "load_attribution_map",
            lambda st, o: {"new-id-2": {"workflow_key": "comfy:demo.json"}},
        )
        monkeypatch.setattr(
            native_workflow_prefs,
            "load_prefs",
            lambda r, o, drive_account_id=None: {"items": {"comfy:demo.json": {"display_name": "My Demo WF"}}},
        )

        extracted = native_outputs.extract_native_output_workflow(repo, "owner", "old-id-1")
        assert seen_range_ids == ["new-id-2"]
        assert extracted["file_id"] == "new-id-2"
        assert extracted["workflow_title"] == "My Demo WF"
    finally:
        store.engine.dispose()


def test_p2_download_native_output_bytes_supports_offloaded_imgbed(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        now = utcnow()
        png = _make_png_bytes()
        with store.db_lock():
            with store.Session.begin() as session:
                session.add(
                    NativeOffloadedOutputRow(
                        id=drive_outputs_governance.offloaded_row_id("owner", "off-img-1"),
                        owner_id="owner",
                        account_id="acct-a",
                        file_id="off-img-1",
                        state="offloaded",
                        source_created_at=now,
                        data={
                            "filename": "off.png",
                            "mime": "image/png",
                            "size": len(png),
                            "imgbed": {"url": "https://img.example/off.png", "base_url": "https://img.example"},
                        },
                        version=0,
                        created_at=now,
                        updated_at=now,
                    )
                )

        from contextlib import contextmanager

        from app import imgbed_routes

        class _FakeImgBed:
            def download_file(self, url, *, max_bytes, allow_auth):
                assert url == "https://img.example/off.png"
                return png, "image/png"

        @contextmanager
        def fake_open_client(st, owner):
            yield _FakeImgBed(), {"base_url": "https://img.example"}

        monkeypatch.setattr(imgbed_routes, "_open_client", fake_open_client)
        item, raw = native_outputs.download_native_output_bytes(repo, "owner", "off-img-1")
        assert item["id"] == "off-img-1"
        assert raw == png
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P2: node_persistence clears stale plugin-errors.json on dependency cache hit
# ---------------------------------------------------------------------------


def test_p2_node_persistence_clears_stale_plugin_errors_on_cache_hit(tmp_path):
    root = tmp_path / "persist"
    comfy = tmp_path / "comfy"
    user = tmp_path / "user"
    plugin_dir = comfy / "custom_nodes" / "my-plugin"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "__init__.py").write_text("# ok\n", encoding="utf-8")
    root.mkdir(parents=True)
    user.mkdir(parents=True)

    p = node_persistence.Persistence(root, comfy, user)
    plugins = node_persistence.inventory(p.nodes)
    protected = node_persistence.protect_environment(root)
    dep_key = p._dependency_key(plugins, protected)
    node_persistence.atomic(root / "plugin-dependencies.json", {"key": dep_key})
    node_persistence.atomic(root / "plugin-errors.json", {"error": "stale previous import failed"})

    # Cache hit on restart must clear stale plugin-errors.json so loop() can re-verify new log
    returned_key = p.dependencies(plugins)
    assert returned_key == dep_key
    assert not (root / "plugin-errors.json").exists()


# ---------------------------------------------------------------------------
# P2: Civitai NSFW filename recovery fallback to civitai.red & HF-only search types
# ---------------------------------------------------------------------------


def test_p2_civitai_nsfw_recovery_falls_back_to_civitai_red_when_com_still_obfuscated():
    calls: list[str] = []

    class _FakeHTTP:
        def json(self, url, params=None):
            calls.append(url)
            if "civitai.com/api/v1/models/123" in url:
                # 200 OK but still obfuscated on civitai.com
                return {
                    "id": 123,
                    "modelVersions": [
                        {"id": 456, "files": [{"id": 789, "name": "LoRA.safetensors"}]}
                    ],
                }
            if "civitai.red/api/v1/models/123" in url:
                return {
                    "id": 123,
                    "modelVersions": [
                        {"id": 456, "files": [{"id": 789, "name": "real_nsfw_lora_v2.safetensors"}]}
                    ],
                }
            raise AssertionError(f"Unexpected URL: {url}")

    sources = Sources(_FakeHTTP())
    version = {
        "id": 456,
        "modelId": 123,
        "files": [{"id": 789, "name": "LoRA.safetensors"}],
    }
    recovered = sources._recover_civitai_version_filenames(version, host="civitai.com")
    assert recovered["files"][0]["name"] == "real_nsfw_lora_v2.safetensors"
    assert any("civitai.com" in u for u in calls)
    assert any("civitai.red" in u for u in calls)


def test_p2_search_with_warnings_hf_only_type_consistency():
    class _FakeHTTP:
        def json(self, url, params=None):
            if "huggingface.co" in url:
                return [{"id": "Qwen/Qwen3-TextEncoder", "downloads": 100, "likes": 10}]
            raise AssertionError(f"Unexpected URL: {url}")

    sources = Sources(_FakeHTTP())
    # source="huggingface" + HF-only type works cleanly with warning
    cands, warns = sources.search_with_warnings("qwen3", source="huggingface", model_type="text_encoders")
    assert len(cands) == 1 and cands[0]["source"] == "huggingface"
    assert any("text_encoders" in w for w in warns)

    # source="civitai" + HF-only type raises clear error instead of returning 0-source empty list
    with pytest.raises(ModelError, match="Civitai 不支持"):
        sources.search_with_warnings("qwen3", source="civitai", model_type="text_encoders")


# ---------------------------------------------------------------------------
# P2: remote_only model preserves remote_only state when prepare is cancelled
# ---------------------------------------------------------------------------


def test_p2_remote_only_model_restores_state_on_cancel(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    lib = ModelLibrary(repo, "owner")
    try:
        model = repo.create(
            "model_library",
            "owner",
            {
                "filename": "remote_lora.safetensors",
                "model_type": "loras",
                "state": "remote_only",
                "drive_file_id": None,
                "download_url": "https://huggingface.co/org/repo/resolve/main/remote_lora.safetensors",
            },
        )
        task = lib.enqueue(model["id"], action="prepare")
        assert lib.get(model["id"])["state"] == "pending"
        lib.cancel(task["id"])
        after = lib.get(model["id"])
        assert after["state"] == "remote_only"
        assert after.get("error")
    finally:
        lib.close()
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P2: ccu.reconcile_anomalies re-reads leases after live inspector HTTP probe
# ---------------------------------------------------------------------------


def test_p2_ccu_reconcile_rereads_leases_after_live_probe(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        _seed_account(repo, "acct-1", "Colab 1")

        def inspector_that_sees_new_lease(r, owner, account_id):
            # Simulate a lease being created during the slow HTTP inspection window
            r.create(
                "leases",
                owner,
                {
                    "account_id": account_id,
                    "provider": "colab",
                    "state": "active",
                    "tunnel_endpoint": "m-s-new-endpoint-1",
                    "provider_instance_id": "m-s-new-endpoint-1",
                },
                record_id="lease-created-mid-probe",
            )
            return [{"channel": "tunnel", "endpoint": "m-s-new-endpoint-1", "accelerator": "L4"}]

        values = {"acct-1": {"balance": 50.0, "assignments": 1, "account_id": "acct-1"}}
        ccu.reconcile_anomalies(
            repo,
            "owner",
            values,
            source="manual",
            now=1000.0,
            runtime_inspector=inspector_that_sees_new_lease,
            notify=False,
        )
        assert values["acct-1"]["untracked_count"] == 0
        assert values["acct-1"]["managed_count"] == 1
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# P2: outputs_storage_summary filters offloaded outputs strictly by account_id
# ---------------------------------------------------------------------------


def test_p2_outputs_storage_summary_scopes_offloaded_by_account(tmp_path, monkeypatch):
    store, repo = _make_store(tmp_path, monkeypatch)
    try:
        _seed_account(repo, "acct-a", "Drive A")
        _seed_account(repo, "acct-b", "Drive B")
        now = utcnow()
        with store.db_lock():
            with store.Session.begin() as session:
                session.add(
                    NativeOffloadedOutputRow(
                        id=drive_outputs_governance.offloaded_row_id("owner", "file-on-b"),
                        owner_id="owner",
                        account_id="acct-b",
                        file_id="file-on-b",
                        state="offloaded",
                        source_created_at=now,
                        data={"filename": "b.png", "mime": "image/png", "size": 5000},
                        version=0,
                        created_at=now,
                        updated_at=now,
                    )
                )
        monkeypatch.setattr(
            drive_outputs_governance,
            "_load_drive_outputs_for_account",
            lambda r, o, account_id=None, refresh=False, drive=None: ([], account_id or "acct-a", "Drive A", "root-a", 100.0),
        )
        summary_a = drive_outputs_governance.outputs_storage_summary(repo, "owner", account_id="acct-a")
        summary_b = drive_outputs_governance.outputs_storage_summary(repo, "owner", account_id="acct-b")
        assert summary_a["totals"]["offloaded_count"] == 0
        assert summary_b["totals"]["offloaded_count"] == 1
        assert summary_b["totals"]["offloaded_original_bytes"] == 5000
    finally:
        store.engine.dispose()
