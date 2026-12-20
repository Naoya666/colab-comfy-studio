"""Phase 2d tests: Drive storage/outputs governance, usage bucketing, scope checks, and account protection."""

from __future__ import annotations

import hashlib
import io
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest
from app import imgbed_routes
from app.common import APIError
from app.config import settings
from app.db import DriveEncryptionJobRow, DriveWorkspaceEntryRow, Store, utcnow
from app.gpu import (
    account_lifecycle,
    drive_crypto,
    drive_encryption_config,
    drive_outputs_governance,
    drive_storage_governance,
    drive_usage,
    native_drive_scope,
    native_outputs,
    native_workspace,
    native_workspace_cache,
)
from app.gpu.accounts import AccountService
from app.gpu.drive import FOLDER_MIME, DriveStorage
from app.gpu.drive_encrypted_reader import DriveEncryptedReader
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.model_library import ModelError, ModelLibrary
from app.gpu.repository import Repository
from app.main import app
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient
from PIL import Image

from tests.gpu.mock_drive_v3 import MockDriveV3

OWNER = "owner"
ACCOUNT_ID = "acc-enc-gov"


def _make_png(color=(40, 140, 220), size=(32, 32)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _seed_account(repo: Repository, account_id: str, alias: str = "加密主力盘") -> None:
    if not repo.get("accounts", account_id, OWNER):
        repo.create(
            "accounts",
            OWNER,
            {
                "account_id": account_id,
                "alias": alias,
                "enabled": True,
                "archived": False,
                "allow_allocation": True,
            },
            record_id=account_id,
        )
    repo.create(
        "credentials",
        OWNER,
        {
            "account_id": account_id,
            "provider": "google",
            "purpose": "drive",
            "revoked": False,
            "auth_state": "healthy",
            "encrypted_refresh_token": "enc-refresh",
            "scope": "https://www.googleapis.com/auth/drive.file",
            "expires_at": 9999999999,
        },
        record_id=f"cred-drive-{account_id}",
    )


def _setup_vault_and_enable(
    store: Store,
    tmp_path: Path,
    *,
    account_id: str = ACCOUNT_ID,
    subdir: str = "native-comfy",
    enable: bool = True,
) -> tuple[DriveVaultStore, VaultScope, str, bytes]:
    vault = DriveVaultStore(data_dir=tmp_path)
    scope = VaultScope(OWNER, account_id, subdir)
    gen = vault.generate_key(scope)
    kid = gen.key_info.key_id
    vault.confirm_backup(scope, kid, gen.backup_json)
    vault.activate_key(scope, kid)
    _, mk = vault.get_active_key(scope)
    if enable:
        drive_encryption_config._save_encryption_config(
            store,
            scope,
            {
                "enabled": True,
                "input_sync_policy": "encrypted",
                "policy_version": 1,
                "active_key_id": kid,
                "vault_initialized": True,
                "ever_enabled": True,
            },
        )
    return vault, scope, kid, mk


def _make_drive_storage(repo: Repository, mock_drive: MockDriveV3, account_id: str = ACCOUNT_ID) -> DriveStorage:
    storage = DriveStorage(
        {"id": "test-enc-gov", "owner_id": OWNER},
        repo,
        account_id=account_id,
        client=mock_drive.httpx_client(),
        sleeper=lambda _: None,
    )
    storage.google.access_token = lambda purpose, **kw: f"tok-{account_id}"
    return storage


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "drive_vault_dir", str(tmp_path / "vault"))
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-enc-gov")
    monkeypatch.setattr(settings, "encryption_key", "")
    monkeypatch.setenv("STUDIO_OFFLINE_TEST", "1")
    monkeypatch.delenv("NATIVE_DRIVE_SUBDIR", raising=False)

    drive_usage.invalidate_drive_usage_cache()
    drive_storage_governance.invalidate_model_reference_cache()
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()

    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    _seed_account(repo, ACCOUNT_ID)
    app.state.store = store
    app.state.repo = repo
    token, _ = issue_studio_session(store)
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        yield client, store, repo, headers, tmp_path
    drive_usage.invalidate_drive_usage_cache()
    drive_storage_governance.invalidate_model_reference_cache()
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()
    store.engine.dispose()


# ---------------------------------------------------------------------------
# 1. drive_usage: _enc / _enc_workflows classification & trash ownership proof
# ---------------------------------------------------------------------------


def test_drive_usage_classifies_all_encrypted_managed_dirs_into_business_buckets(env):
    _, store, repo, _, tmp_path = env
    mock_drive = MockDriveV3()
    nc_fid = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy"])
    _ = nc_fid
    out_enc = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "output", "_enc", "2026-12"])
    wf_enc = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "user", "_enc_workflows"])
    user_enc = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "user", "_enc"])
    arch_enc = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "workflows-archived", "_enc"])
    warm_enc = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "warmup", "_enc"])
    inp_enc = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "input", "_enc"])

    kid = "a" * 32
    mock_drive.put_file(
        "out1.cgsenc",
        out_enc,
        b"X" * 1000,
        mime="application/octet-stream",
        app_properties={"cgs_enc": "1", "cgs_cat": "output", "cgs_kid": kid},
    )
    mock_drive.put_file(
        "wf1.cgsenc",
        wf_enc,
        b"X" * 200,
        mime="application/octet-stream",
        app_properties={"cgs_enc": "1", "cgs_cat": "workflow", "cgs_kid": kid},
    )
    mock_drive.put_file(
        "usr1.cgsenc",
        user_enc,
        b"X" * 150,
        mime="application/octet-stream",
        app_properties={"cgs_enc": "1", "cgs_cat": "user", "cgs_kid": kid},
    )
    mock_drive.put_file(
        "arc1.cgsenc",
        arch_enc,
        b"X" * 120,
        mime="application/octet-stream",
        app_properties={"cgs_enc": "1", "cgs_cat": "archived", "cgs_kid": kid},
    )
    mock_drive.put_file(
        "wrm1.cgsenc",
        warm_enc,
        b"X" * 130,
        mime="application/octet-stream",
        app_properties={"cgs_enc": "1", "cgs_cat": "warmup", "cgs_kid": kid},
    )
    inp_fid = mock_drive.put_file(
        "inp1.cgsenc",
        inp_enc,
        b"X" * 500,
        mime="application/octet-stream",
        app_properties={"cgs_enc": "1", "cgs_cat": "input", "cgs_kid": kid},
    )

    # Also add a trashed encrypted workspace file tracked in drive_workspace_entries
    trashed_fid = mock_drive.put_file(
        "old-enc.cgsenc",
        "orphan-parent",
        b"T" * 333,
        mime="application/octet-stream",
        trashed=True,
    )
    mock_drive.files[trashed_fid]["explicitlyTrashed"] = True
    mock_drive.files[trashed_fid]["ownedByMe"] = True
    mock_drive.files[trashed_fid]["capabilities"] = {"canDelete": True, "canUntrash": True}
    with store.db_lock(), store.Session.begin() as session:
        session.add(
            DriveWorkspaceEntryRow(
                id="dwe-trashed-1",
                owner_id=OWNER,
                account_id=ACCOUNT_ID,
                subdir="native-comfy",
                category="workflow",
                relpath="old.json",
                file_id=trashed_fid,
                encrypted=True,
                key_id=kid,
                state="active",
                meta_json={},
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )

    storage = _make_drive_storage(repo, mock_drive)
    report = drive_usage.collect_drive_usage(repo, OWNER, force_refresh=True, drive=storage)
    by_key = {c["key"]: c for c in report["categories"]}

    assert by_key["native_outputs"]["count"] == 1
    assert by_key["native_outputs"]["bytes"] == 1000
    assert by_key["native_workspace"]["count"] == 4
    assert by_key["native_workspace"]["bytes"] == 200 + 150 + 120 + 130
    assert by_key["native_input"]["count"] == 1
    assert by_key["native_input"]["bytes"] == 500
    assert by_key["studio_other"]["count"] == 0
    assert by_key["studio_other"]["bytes"] == 0

    inp_details = report["details"]["native_input"]
    assert len(inp_details) == 1
    assert inp_details[0]["id"] == inp_fid
    assert inp_details[0]["encrypted"] is True
    assert inp_details[0]["key_id"] == kid

    # Trashed encrypted file with DB workspace record is proven cleanable
    cleanable_ids = {item["id"] for item in report["details"]["trash_cleanable"]}
    assert trashed_fid in cleanable_ids


# ---------------------------------------------------------------------------
# 2. drive_storage_governance: encrypted 3-category workflow refs & incomplete blocking
# ---------------------------------------------------------------------------


def test_encrypted_workflow_model_references_and_incomplete_blocking(env, monkeypatch):
    _, store, repo, _, tmp_path = env
    vault, scope, kid, mk = _setup_vault_and_enable(store, tmp_path, enable=True)
    reader = DriveEncryptedReader(vault=vault)

    def _seed_model(mid: str, fname: str, dfid: str) -> None:
        repo.create(
            "model_library",
            OWNER,
            {
                "display_name": fname,
                "filename": fname,
                "relative_path": fname,
                "model_type": "checkpoints",
                "state": "ready",
                "size": 4096,
                "managed_file": True,
                "drive_file_id": dfid,
                "drive_account_id": ACCOUNT_ID,
                "source": "huggingface",
                "source_url": f"https://huggingface.co/org/repo/resolve/main/{fname}",
            },
            record_id=mid,
        )

    _seed_model("ml-canvas", "canvas_ckpt.safetensors", "df-canvas")
    _seed_model("ml-warmup", "warmup_ckpt.safetensors", "df-warmup")
    _seed_model("ml-archived", "archived_ckpt.safetensors", "df-archived")
    _seed_model("ml-unused", "unused_ckpt.safetensors", "df-unused")

    mock_drive = MockDriveV3()
    wf_enc_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "user", "_enc_workflows"])
    warm_enc_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "warmup", "_enc"])
    arch_enc_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "workflows-archived", "_enc"])
    models_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "models"])
    for dfid, fname in [
        ("df-canvas", "canvas_ckpt.safetensors"),
        ("df-warmup", "warmup_ckpt.safetensors"),
        ("df-archived", "archived_ckpt.safetensors"),
        ("df-unused", "unused_ckpt.safetensors"),
    ]:
        mock_drive.put_file(fname, models_dir, b"M" * 64, file_id=dfid)

    def _add_enc_wf(parent_id: str, cat: str, relpath: str, ckpt_name: str, key_bytes: bytes) -> str:
        doc = {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": ckpt_name},
            }
        }
        raw = json.dumps(doc).encode("utf-8")
        ct = drive_crypto.encrypt_bytes(raw, mk=key_bytes, cat=cat, relpath=relpath, mime="application/json")
        key_hex = drive_crypto.key_id_hex(key_bytes)
        return mock_drive.put_file(
            f"{cat}-{relpath.replace('/', '_')}.cgsenc",
            parent_id,
            ct,
            mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
            app_properties=drive_crypto.build_drive_app_properties(cat, key_hex),
        )

    _add_enc_wf(wf_enc_dir, "workflow", "portrait.json", "canvas_ckpt.safetensors", mk)
    _add_enc_wf(warm_enc_dir, "warmup", "api_flow.json", "warmup_ckpt.safetensors", mk)
    _add_enc_wf(arch_enc_dir, "archived", "old_flow.json", "archived_ckpt.safetensors", mk)

    storage = _make_drive_storage(repo, mock_drive)
    models = repo.list("model_library", OWNER)

    # Case A: All 3 encrypted categories readable -> scan complete, refs accurate!
    res_ok = drive_storage_governance.analyze_model_references(
        repo,
        OWNER,
        account_id=ACCOUNT_ID,
        models=models,
        drive=storage,
        force_refresh=True,
        vault=vault,
        reader=reader,
    )
    assert res_ok["scan_complete"] is True
    assert res_ok["reference_analysis_incomplete"] is False
    assert res_ok["scanned_workflow_count"] == 3
    assert res_ok["by_model"]["ml-canvas"]["reference_state"] == "referenced"
    assert res_ok["by_model"]["ml-warmup"]["reference_state"] == "referenced"
    assert res_ok["by_model"]["ml-archived"]["reference_state"] == "unreferenced"
    assert len(res_ok["by_model"]["ml-archived"]["archived_references"]) == 1
    assert res_ok["by_model"]["ml-unused"]["reference_state"] == "unreferenced"

    # Case B: Add an archived workflow encrypted with a MISSING key -> MUST mark incomplete & block unreferenced cleanup!
    other_mk = bytes(range(10, 42))
    other_kid = drive_crypto.key_id_hex(other_mk)
    _add_enc_wf(arch_enc_dir, "archived", "secret_archived.json", "unused_ckpt.safetensors", other_mk)

    res_missing = drive_storage_governance.analyze_model_references(
        repo,
        OWNER,
        account_id=ACCOUNT_ID,
        models=models,
        drive=storage,
        force_refresh=True,
        vault=vault,
        reader=reader,
    )
    assert res_missing["scan_complete"] is False
    assert res_missing["reference_analysis_incomplete"] is True
    assert other_kid in res_missing["missing_key_ids"]
    assert res_missing["by_model"]["ml-canvas"]["reference_state"] == "referenced"
    assert res_missing["by_model"]["ml-unused"]["reference_state"] == "unknown"
    assert res_missing["by_model"]["ml-archived"]["reference_state"] == "unknown"

    # Patch DriveVaultStore and reader so preview_cleanup uses our temp vault
    monkeypatch.setattr(native_workspace, "_get_workspace_encrypted_reader", lambda vault=None: reader)
    monkeypatch.setattr(native_workspace, "DriveVaultStore", lambda *a, **kw: vault)
    monkeypatch.setattr(drive_storage_governance, "DriveStorage", lambda *a, **kw: _make_drive_storage(repo, mock_drive))
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: _make_drive_storage(repo, mock_drive))

    # Automatic unreferenced cleanup MUST be blocked with 409 REFERENCE_ANALYSIS_INCOMPLETE
    with pytest.raises(APIError) as exc_unref:
        drive_storage_governance.preview_cleanup(
            repo,
            OWNER,
            account_id=ACCOUNT_ID,
            action="models_delete",
            delete_mode="trash",
            params={"only_unreferenced": True},
            drive=storage,
        )
    assert exc_unref.value.status == 409
    assert exc_unref.value.code == "REFERENCE_ANALYSIS_INCOMPLETE"

    # Direct models_delete on unknown-ref model without confirm_references MUST also be blocked
    with pytest.raises(APIError) as exc_del:
        drive_storage_governance.preview_cleanup(
            repo,
            OWNER,
            account_id=ACCOUNT_ID,
            action="models_delete",
            delete_mode="trash",
            params={"model_ids": ["ml-unused"]},
            drive=storage,
        )
    assert exc_del.value.status == 409
    assert exc_del.value.code == "CLEANUP_BLOCKED"

    # Case C: Import the missing key -> cache auto-busts via vault signature and scan becomes complete again!
    backup_json = drive_crypto.format_key_file(other_mk)
    vault.import_key(scope, backup_json)
    res_recovered = drive_storage_governance.analyze_model_references(
        repo,
        OWNER,
        account_id=ACCOUNT_ID,
        models=models,
        drive=storage,
        force_refresh=False,
    )
    assert res_recovered["scan_complete"] is True
    assert res_recovered["reference_analysis_incomplete"] is False
    assert res_recovered["missing_key_ids"] == []
    assert len(res_recovered["by_model"]["ml-unused"]["archived_references"]) == 1

    # Case D: Corrupt encrypted workflow marks reference_analysis_incomplete=True
    mock_drive.put_file(
        "broken.cgsenc",
        wf_enc_dir,
        b"CGSENC\x00\x01" + b"\x00" * 80,
        mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
        app_properties={"cgs_enc": "1", "cgs_cat": "workflow", "cgs_kid": kid},
    )
    res_corrupt = drive_storage_governance.analyze_model_references(
        repo,
        OWNER,
        account_id=ACCOUNT_ID,
        models=models,
        drive=storage,
        force_refresh=True,
        vault=vault,
        reader=reader,
    )
    assert res_corrupt["reference_analysis_incomplete"] is True
    assert len(res_corrupt["corrupt_workflows"]) == 1
    assert res_corrupt["by_model"]["ml-unused"]["reference_state"] == "unknown"


# ---------------------------------------------------------------------------
# 3. drive_outputs_governance & routes: offload ban, plaintext export confirm, encrypted restore
# ---------------------------------------------------------------------------


def test_encrypted_output_offload_banned_manual_export_confirm_and_encrypted_restore(env, monkeypatch):
    client, store, repo, headers, tmp_path = env
    vault, scope, kid, mk = _setup_vault_and_enable(store, tmp_path, enable=True)
    reader = DriveEncryptedReader(vault=vault)

    png_plain = _make_png((200, 60, 40), (32, 32))
    png_enc = _make_png((20, 120, 200), (40, 24))
    thumb_webp = drive_crypto.generate_webp_thumbnail(png_enc)
    ct_enc = drive_crypto.encrypt_bytes(
        png_enc,
        mk=mk,
        cat="output",
        relpath="2026-12/secret_art.png",
        mime="image/png",
        thumb_webp=thumb_webp,
        extra_meta={"width": 40, "height": 24, "created_at": "2026-12-18T10:00:00Z"},
    )

    mock_drive = MockDriveV3()
    out_plain_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "output", "2026-12"])
    out_enc_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "output", "_enc", "2026-12"])
    plain_fid = mock_drive.put_file("plain_art.png", out_plain_dir, png_plain, mime="image/png")
    enc_fid = mock_drive.put_file(
        "enc_art.cgsenc",
        out_enc_dir,
        ct_enc,
        mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
        app_properties=drive_crypto.build_drive_app_properties("output", kid),
    )

    monkeypatch.setattr(native_outputs, "_get_encrypted_reader", lambda: reader)
    monkeypatch.setattr(
        native_outputs,
        "_open_drive",
        lambda r, o, drive=None: (_make_drive_storage(repo, mock_drive), ACCOUNT_ID, "加密主力盘", False),
    )
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: _make_drive_storage(repo, mock_drive))
    monkeypatch.setattr(drive_storage_governance, "DriveStorage", lambda *a, **kw: _make_drive_storage(repo, mock_drive))
    monkeypatch.setattr(drive_outputs_governance, "DriveStorage", lambda *a, **kw: _make_drive_storage(repo, mock_drive))
    monkeypatch.setattr(drive_outputs_governance, "DriveVaultStore", lambda *a, **kw: vault)

    uploaded_blobs: dict[str, bytes] = {}

    class _FakeImgBed:
        def upload_file(self, content: bytes, filename: str, mime: str, **kw):
            rid = f"folder/{filename}"
            uploaded_blobs[rid] = content
            return {
                "remote_id": rid,
                "url": f"https://img.example.com/file/{rid}",
                "url_prefix": "https://img.example.com/file",
                "folder": kw.get("upload_folder") or "folder",
            }

        def download_file(self, url: str, *, max_bytes: int, allow_auth: bool = True):
            for rid, blob in uploaded_blobs.items():
                if url.endswith(rid):
                    return blob, "image/png"
            raise AssertionError(f"Unexpected ImgBed URL: {url}")

    @contextmanager
    def _fake_open_client(_store, _owner):
        yield _FakeImgBed(), {"base_url": "https://img.example.com", "default_root_folder": "studio"}

    monkeypatch.setattr(imgbed_routes, "_open_client", _fake_open_client)

    # 1. Manual ImgBed upload of plaintext output succeeds WITHOUT confirm_plaintext_export
    r_plain_up = client.post(
        f"/api/gpu/native/outputs/{plain_fid}/imgbed/upload",
        json={"mode": "original", "sub_folder": "2026-12"},
        headers=headers,
    )
    assert r_plain_up.status_code == 200
    assert r_plain_up.json()["data"]["asset"]["imgbed"]["remote_id"]

    # 2. Manual ImgBed upload of encrypted output WITHOUT confirmation MUST fail 409
    r_enc_no_confirm = client.post(
        f"/api/gpu/native/outputs/{enc_fid}/imgbed/upload",
        json={"mode": "original", "sub_folder": "2026-12"},
        headers=headers,
    )
    assert r_enc_no_confirm.status_code == 409
    assert r_enc_no_confirm.json()["code"] == "PLAINTEXT_EXPORT_CONFIRMATION_REQUIRED"

    # Batch ImgBed upload including encrypted output WITHOUT confirmation MUST also fail 409
    r_batch_no_confirm = client.post(
        "/api/gpu/native/outputs/batch-imgbed-upload",
        json={"file_ids": [enc_fid], "mode": "original", "folder_mode": "by_subfolder"},
        headers=headers,
    )
    assert r_batch_no_confirm.status_code == 409
    assert r_batch_no_confirm.json()["code"] == "PLAINTEXT_EXPORT_CONFIRMATION_REQUIRED"

    # 3. Manual ImgBed upload of encrypted output WITH confirm_plaintext_export=True succeeds and uploads decrypted PNG
    r_enc_confirm = client.post(
        f"/api/gpu/native/outputs/{enc_fid}/imgbed/upload",
        json={"mode": "original", "sub_folder": "2026-12", "confirm_plaintext_export": True},
        headers=headers,
    )
    assert r_enc_confirm.status_code == 200
    assert uploaded_blobs["folder/secret_art.png"] == png_enc

    # 4. Auto batch offload preview MUST exclude the encrypted output and ONLY select the plaintext one!
    r_prev = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": ACCOUNT_ID, "action": "outputs_offload_imgbed", "delete_mode": "trash", "params": {}},
        headers=headers,
    )
    assert r_prev.status_code == 200
    prev = r_prev.json()["data"]
    assert prev["item_count"] == 1
    assert prev["samples"][0]["id"] == plain_fid
    assert prev["encrypted_excluded_count"] == 1
    assert any("加密" in w for w in prev["warnings"])

    # 5. Single offload on encrypted output MUST be rejected with 409 ENCRYPTED_OUTPUT_OFFLOAD_FORBIDDEN
    r_single_ban = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={
            "account_id": ACCOUNT_ID,
            "action": "outputs_offload_single",
            "delete_mode": "trash",
            "params": {"file_id": enc_fid},
        },
        headers=headers,
    )
    assert r_single_ban.status_code == 409
    assert r_single_ban.json()["code"] == "ENCRYPTED_OUTPUT_OFFLOAD_FORBIDDEN"

    # 6. Execute offload on the plaintext item -> transitions plain_fid to drive_offloaded
    r_exec = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": prev["preview_id"], "confirmed": True},
        headers={**headers, "Idempotency-Key": "idem-offload-plain-1"},
    )
    assert r_exec.status_code == 200
    assert r_exec.json()["data"]["succeeded_count"] == 1
    assert mock_drive.files[plain_fid]["trashed"] is True
    assert mock_drive.files[enc_fid]["trashed"] is False

    # 7. Restore the offloaded image back to Drive while encryption is ENABLED ->
    #    MUST seal as .cgsenc v1 in output/_enc/YYYY-MM/ with ONLY spec appProperties!
    restored = drive_outputs_governance.restore_offloaded_output_to_drive(
        repo,
        OWNER,
        plain_fid,
        drive=_make_drive_storage(repo, mock_drive),
        vault=vault,
    )
    assert restored["restored"] is True
    assert restored["encrypted"] is True
    assert restored["key_id"] == kid
    new_fid = restored["new_file_id"]
    assert new_fid in mock_drive.files
    new_meta = mock_drive.files[new_fid]
    assert new_meta["name"].endswith(".cgsenc")
    assert new_meta["mimeType"] == "application/octet-stream"
    assert set((new_meta.get("appProperties") or {}).keys()) == {"cgs_enc", "cgs_cat", "cgs_kid"}
    assert new_meta["appProperties"] == {"cgs_enc": "1", "cgs_cat": "output", "cgs_kid": kid}
    # Verify parent is output/_enc/<UTC YYYY-MM>
    utc_month = datetime.now(timezone.utc).strftime("%Y-%m")
    expected_parent = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "output", "_enc", utc_month])
    assert new_meta["parents"] == [expected_parent]
    # Decrypt and verify exact PNG bytes + SHA-256 + embedded thumbnail!
    opened, dec_bytes = drive_crypto.decrypt_bytes(mock_drive.content[new_fid], {kid: mk})
    assert dec_bytes == png_plain
    assert opened.metadata.cat == "output"
    assert opened.metadata.relpath == "2026-12/plain_art.png"
    assert opened.metadata.plain_sha256 == hashlib.sha256(png_plain).hexdigest()
    assert opened.thumb_webp is not None

    # Redirect old plain_fid -> new encrypted file_id works
    assert drive_outputs_governance.resolve_output_redirect(store, OWNER, plain_fid) == new_fid


def test_encrypted_restore_fails_closed_when_vault_missing(env, monkeypatch):
    _, store, repo, _, tmp_path = env
    vault, scope, kid, _ = _setup_vault_and_enable(store, tmp_path, enable=True)

    # Remove vault file on disk to simulate vault loss while encryption is enabled
    vault_path = vault.vault_path(scope)
    vault_path.unlink()

    # Seed an offloaded output row
    mock_drive = MockDriveV3()
    storage = _make_drive_storage(repo, mock_drive)
    from app.db import NativeOffloadedOutputRow

    row_id = drive_outputs_governance.offloaded_row_id(OWNER, "off-1")
    with store.db_lock(), store.Session.begin() as session:
        session.add(
            NativeOffloadedOutputRow(
                id=row_id,
                owner_id=OWNER,
                account_id=ACCOUNT_ID,
                file_id="off-1",
                state="offloaded",
                source_created_at=utcnow(),
                data={
                    "filename": "x.png",
                    "subfolder": "",
                    "mime": "image/png",
                    "imgbed": {"url": "https://img.example.com/file/x.png", "remote_id": "x.png"},
                },
                version=0,
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )

    with pytest.raises(APIError) as exc:
        drive_outputs_governance.restore_offloaded_output_to_drive(
            repo, OWNER, "off-1", drive=storage, vault=vault
        )
    assert exc.value.status == 409
    assert exc.value.code == "VAULT_MISSING"
    # No plaintext file was written to Drive
    assert len([m for m in mock_drive.files.values() if m.get("mimeType") != FOLDER_MIME]) == 0


# ---------------------------------------------------------------------------
# 4. native_drive_scope: account & parent-chain scope verification
# ---------------------------------------------------------------------------


def test_native_drive_scope_object_and_account_verification(env):
    _, _, repo, _, _ = env
    mock_drive = MockDriveV3()
    owner_fid = mock_drive.ensure_path(["AI-Studio", OWNER])
    out_enc_fid = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "output", "_enc", "2026-12"])
    other_fid = mock_drive.ensure_path(["AI-Studio", "other-owner", "native-comfy", "output"])
    good_file = mock_drive.put_file("ok.cgsenc", out_enc_fid, b"123")
    outside_file = mock_drive.put_file("bad.cgsenc", other_fid, b"123")

    storage = _make_drive_storage(repo, mock_drive, account_id=ACCOUNT_ID)

    # Matching account + ancestor + prefix succeeds
    segs = native_drive_scope.assert_drive_object_in_scope(
        storage,
        item_id=good_file,
        expected_account_id=ACCOUNT_ID,
        expected_ancestor_id=owner_fid,
        expected_prefix=("native-comfy", "output", "_enc"),
    )
    assert segs == ["native-comfy", "output", "_enc", "2026-12", "ok.cgsenc"]

    # Account mismatch fails closed (403 DRIVE_SCOPE_MISMATCH)
    with pytest.raises(APIError) as exc_acct:
        native_drive_scope.assert_drive_object_in_scope(
            storage,
            item_id=good_file,
            expected_account_id="acc-other",
            expected_ancestor_id=owner_fid,
        )
    assert exc_acct.value.status == 403
    assert exc_acct.value.code == "DRIVE_SCOPE_MISMATCH"

    # Outside owner folder fails closed (403 DRIVE_WRITE_BOUNDARY_VIOLATION)
    with pytest.raises(APIError) as exc_out:
        native_drive_scope.assert_drive_object_in_scope(
            storage,
            item_id=outside_file,
            expected_account_id=ACCOUNT_ID,
            expected_ancestor_id=owner_fid,
        )
    assert exc_out.value.status == 403
    assert exc_out.value.code == "DRIVE_WRITE_BOUNDARY_VIOLATION"

    # Prefix mismatch fails closed
    ok, _ = native_drive_scope.verify_drive_object_scope(
        storage,
        item_id=good_file,
        expected_account_id=ACCOUNT_ID,
        expected_ancestor_id=owner_fid,
        expected_prefix=("native-comfy", "input"),
    )
    assert ok is False


# ---------------------------------------------------------------------------
# 5. account_lifecycle: protect encrypted/migrating Drive accounts
# ---------------------------------------------------------------------------


def test_account_lifecycle_protects_active_encryption_and_migration_accounts(env):
    _, store, repo, _, tmp_path = env
    _seed_account(repo, "acc-target", "备用盘")
    _vault, scope, kid, _ = _setup_vault_and_enable(store, tmp_path, account_id=ACCOUNT_ID, enable=True)

    svc = AccountService(repo, OWNER)

    # 1. Bindings inventory reports blocking drive_encryption entry
    inv = account_lifecycle.bindings(svc, ACCOUNT_ID)
    enc_bindings = [b for b in inv["bindings"] if b["kind"] == "drive_encryption"]
    assert len(enc_bindings) == 1
    assert enc_bindings[0]["blocking"] is True
    assert "native-comfy" in enc_bindings[0]["encryption_enabled_subdirs"]

    # 2. Archive blocked with 409 DRIVE_ENCRYPTION_ACCOUNT_IN_USE
    with pytest.raises(APIError) as exc_arch:
        account_lifecycle.change(svc, ACCOUNT_ID, "archive", {"clear_bindings": True})
    assert exc_arch.value.status == 409
    assert exc_arch.value.code == "DRIVE_ENCRYPTION_ACCOUNT_IN_USE"

    # 3. Replace model_library_storage blocked
    with pytest.raises(APIError) as exc_rep:
        account_lifecycle.change(
            svc,
            ACCOUNT_ID,
            "replace",
            {"target_account_id": "acc-target", "migrate_kinds": ["model_library_storage"]},
        )
    assert exc_rep.value.status == 409
    assert exc_rep.value.code == "DRIVE_ENCRYPTION_ACCOUNT_IN_USE"

    # 4. Disabling or delegating the account via AccountService.update blocked
    with pytest.raises(APIError) as exc_dis:
        svc.update(ACCOUNT_ID, {"enabled": False})
    assert exc_dis.value.status == 409
    assert exc_dis.value.code == "DRIVE_ENCRYPTION_ACCOUNT_IN_USE"

    with pytest.raises(APIError) as exc_delg:
        svc.update(ACCOUNT_ID, {"drive_account_id": "acc-target"})
    assert exc_delg.value.status == 409
    assert exc_delg.value.code == "DRIVE_ENCRYPTION_ACCOUNT_IN_USE"

    # 5. ModelLibrary.save_storage switching away from encrypted account blocked
    lib = ModelLibrary(repo, OWNER)
    try:
        # First pin storage to ACCOUNT_ID directly in repo
        ident = hashlib.sha256(f"model-storage:{OWNER}".encode()).hexdigest()
        repo.create("files", OWNER, {"kind": "model_library_storage", "account_id": ACCOUNT_ID}, record_id=ident)
        with pytest.raises(ModelError, match="客户端加密"):
            lib.save_storage("acc-target")
    finally:
        lib.close()

    # 6. Disable encryption config, but add an active migration job -> STILL protected!
    drive_encryption_config._save_encryption_config(
        store,
        scope,
        {
            "enabled": False,
            "input_sync_policy": "encrypted",
            "policy_version": 2,
            "active_key_id": kid,
            "vault_initialized": True,
            "ever_enabled": True,
        },
    )
    with store.db_lock(), store.Session.begin() as session:
        session.add(
            DriveEncryptionJobRow(
                id="dej-active-1",
                owner_id=OWNER,
                account_id=ACCOUNT_ID,
                subdir="native-comfy",
                direction="encrypt",
                preview_id="prev-1",
                idempotency_key="idem-mig-1",
                policy_version=2,
                target_key_id=kid,
                scope_json=scope.to_dict(),
                state="paused",
                progress_json={},
                version=0,
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )

    with pytest.raises(APIError) as exc_mig:
        account_lifecycle.change(svc, ACCOUNT_ID, "archive", {"clear_bindings": True})
    assert exc_mig.value.status == 409
    assert exc_mig.value.code == "DRIVE_ENCRYPTION_ACCOUNT_IN_USE"

    # 7. Once migration job is terminal (completed) and encryption is disabled -> archiving succeeds!
    with store.db_lock(), store.Session.begin() as session:
        row = session.get(DriveEncryptionJobRow, "dej-active-1")
        assert row is not None
        row.state = "completed"

    res_arch = account_lifecycle.change(svc, ACCOUNT_ID, "archive", {"clear_bindings": True})
    assert res_arch["archived"] is True


def test_models_governance_http_incomplete_and_encrypted_restore_idempotent_retry(env, monkeypatch):
    client, store, repo, headers, tmp_path = env
    vault, scope, kid, mk = _setup_vault_and_enable(store, tmp_path, enable=True)
    reader = DriveEncryptedReader(vault=vault)

    repo.create(
        "model_library",
        OWNER,
        {
            "display_name": "Test Model",
            "filename": "test_m.safetensors",
            "relative_path": "test_m.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "size": 1024,
            "managed_file": True,
            "drive_file_id": "df-test-m",
            "drive_account_id": ACCOUNT_ID,
            "source": "huggingface",
            "source_url": "https://huggingface.co/org/repo/resolve/main/test_m.safetensors",
        },
        record_id="ml-test-m",
    )

    mock_drive = MockDriveV3()
    wf_enc_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "user", "_enc_workflows"])
    models_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "models"])
    mock_drive.put_file("test_m.safetensors", models_dir, b"M" * 64, file_id="df-test-m")

    missing_mk = bytes(range(100, 132))
    missing_kid = drive_crypto.key_id_hex(missing_mk)
    ct = drive_crypto.encrypt_bytes(
        b'{"1":{"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"test_m.safetensors"}}}',
        mk=missing_mk,
        cat="workflow",
        relpath="missing.json",
        mime="application/json",
    )
    mock_drive.put_file(
        "missing.cgsenc",
        wf_enc_dir,
        ct,
        mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
        app_properties=drive_crypto.build_drive_app_properties("workflow", missing_kid),
    )

    monkeypatch.setattr(native_workspace, "_get_workspace_encrypted_reader", lambda vault=None: reader)
    monkeypatch.setattr(native_workspace, "DriveVaultStore", lambda *a, **kw: vault)
    monkeypatch.setattr(drive_storage_governance, "DriveStorage", lambda *a, **kw: _make_drive_storage(repo, mock_drive))
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: _make_drive_storage(repo, mock_drive))

    r = client.get(f"/api/gpu/storage/drive/models?account_id={ACCOUNT_ID}&refresh=true", headers=headers)
    assert r.status_code == 200
    data = r.json()["data"]
    assert data["reference_scan"]["scan_complete"] is False
    assert data["reference_scan"]["reference_analysis_incomplete"] is True
    assert missing_kid in data["reference_scan"]["missing_key_ids"]
    assert data["reference_scan"]["missing_key_count"] == 1
    assert data["summary"]["unreferenced_count"] == 0
    assert data["summary"]["unknown_ref_count"] == 1

    # Encrypted restore idempotent retry: if pre-allocated file ID already exists on Drive, reuse without re-uploading
    utc_month = datetime.now(timezone.utc).strftime("%Y-%m")
    enc_month_dir = mock_drive.ensure_path(["AI-Studio", OWNER, "native-comfy", "output", "_enc", utc_month])
    png = _make_png((10, 200, 80), (16, 16))
    ct_out = drive_crypto.encrypt_bytes(png, mk=mk, cat="output", relpath="retry.png", mime="image/png")
    prealloc_fid = mock_drive.put_file(
        "prealloc.cgsenc",
        enc_month_dir,
        ct_out,
        mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
        file_id="prealloc-enc-id-1",
        app_properties=drive_crypto.build_drive_app_properties("output", kid),
    )
    from app.db import NativeOffloadedOutputRow

    row_id = drive_outputs_governance.offloaded_row_id(OWNER, "off-retry-1")
    with store.db_lock(), store.Session.begin() as session:
        session.add(
            NativeOffloadedOutputRow(
                id=row_id,
                owner_id=OWNER,
                account_id=ACCOUNT_ID,
                file_id="off-retry-1",
                state="offloaded",
                source_created_at=utcnow(),
                data={
                    "filename": "retry.png",
                    "subfolder": "",
                    "mime": "image/png",
                    "restore_target_file_id": prealloc_fid,
                    "imgbed": {"url": "https://img.example.com/file/retry.png", "remote_id": "retry.png"},
                },
                version=0,
                created_at=utcnow(),
                updated_at=utcnow(),
            )
        )

    res_retry = drive_outputs_governance.restore_offloaded_output_to_drive(
        repo,
        OWNER,
        "off-retry-1",
        drive=_make_drive_storage(repo, mock_drive),
        vault=vault,
    )
    assert res_retry["restored"] is True
    assert res_retry["reused_existing_upload"] is True
    assert res_retry["encrypted"] is True
    assert res_retry["new_file_id"] == prealloc_fid
    assert drive_outputs_governance.resolve_output_redirect(store, OWNER, "off-retry-1") == prealloc_fid
