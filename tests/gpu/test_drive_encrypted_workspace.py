"""Comprehensive tests for Commit 2c: encrypted offline workspace, coexistence merge,
protected-state edit/rename/archive/restore/delete, supersedes, reserved namespace guards,
and native_models.py workflow protections.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Any

import pytest
from app.common import APIError
from app.config import settings
from app.db import DriveWorkspaceEntryRow, Store
from app.gpu import (
    drive_crypto,
    drive_encryption_config,
    native_models,
    native_workflow_prefs,
    native_workspace,
    native_workspace_cache,
)
from app.gpu.drive import DriveStorage
from app.gpu.drive_vault import DriveVaultStore, VaultScope
from app.gpu.google import GoogleService
from app.gpu.repository import Repository
from sqlalchemy import select

from tests.gpu.mock_drive_v3 import MockDriveV3

SAMPLE_CANVAS_V1: dict[str, Any] = {
    "id": "wf-canvas-001",
    "nodes": [
        {"id": 1, "type": "CheckpointLoaderSimple", "pos": [0, 0], "widgets_values": ["flux.safetensors"]},
        {"id": 2, "type": "SaveImage", "pos": [400, 0], "widgets_values": ["out"]},
    ],
    "links": [],
}

SAMPLE_CANVAS_V2: dict[str, Any] = {
    "id": "wf-canvas-001",
    "nodes": [
        {"id": 1, "type": "CheckpointLoaderSimple", "pos": [0, 0], "widgets_values": ["sdxl.safetensors"]},
        {"id": 2, "type": "CLIPTextEncode", "pos": [200, 0], "widgets_values": ["secret prompt v2"]},
        {"id": 3, "type": "SaveImage", "pos": [400, 0], "widgets_values": ["out"]},
    ],
    "links": [],
}

SAMPLE_API_V1: dict[str, Any] = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "secret api prompt", "clip": ["1", 1]}},
}

SAMPLE_API_V2: dict[str, Any] = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "flux2.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "secret api prompt v2", "clip": ["1", 1]}},
}


class _StubGoogle(GoogleService):
    def __init__(self, repo: Repository, owner_id: str, account_id: str | None = None):
        super().__init__(repo, owner_id, account_id=account_id)

    def access_token(self, scope: str = "drive", *, failed_token: str | None = None) -> str:
        return "test-drive-token"


def _make_storage(
    repo: Repository,
    owner_id: str,
    mock_drive: MockDriveV3,
    *,
    account_id: str = "acc-1",
) -> DriveStorage:
    client = mock_drive.httpx_client()
    return DriveStorage(
        {"id": "native-workspace-test", "owner_id": owner_id},
        repo,
        client=client,
        google=_StubGoogle(repo, owner_id, account_id=account_id),
        account_id=account_id,
    )


def _setup_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    owner_id: str = "owner-1",
    account_id: str = "acc-1",
    subdir: str = "native-comfy",
    enable_encryption: bool = True,
) -> tuple[Repository, Store, MockDriveV3, dict[str, str], DriveStorage, VaultScope, DriveVaultStore, str, bytes]:
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "data_dir", data_dir)
    monkeypatch.setattr(settings, "drive_vault_dir", None)
    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", subdir)
    native_workspace_cache.invalidate_workspace_cache()

    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    mock_drive = MockDriveV3(enforce_auth=False)
    ids = mock_drive.seed_native_layout(owner_id, subdir=subdir)
    storage = _make_storage(repo, owner_id, mock_drive, account_id=account_id)

    scope = VaultScope(owner_id, account_id, subdir)
    vault = DriveVaultStore(data_dir=data_dir)
    gen = vault.generate_key(scope)
    vault.confirm_backup(scope, gen.key_info.key_id, gen.backup_json)
    vault.activate_key(scope, gen.key_info.key_id)
    kid, mk = vault.get_active_key(scope)

    drive_encryption_config._save_encryption_config(
        store,
        scope,
        {
            "enabled": enable_encryption,
            "input_sync_policy": "encrypted",
            "policy_version": 1,
            "active_key_id": kid,
            "vault_initialized": True,
            "ever_enabled": True,
        },
    )
    return repo, store, mock_drive, ids, storage, scope, vault, kid, mk


def _set_encryption_enabled(store: Store, scope: VaultScope, enabled: bool, *, policy_version: int = 2) -> None:
    cfg = drive_encryption_config.load_encryption_config(store, scope)
    drive_encryption_config._save_encryption_config(
        store,
        scope,
        {
            **cfg,
            "enabled": enabled,
            "policy_version": policy_version,
        },
    )


def _seed_encrypted_workflow(
    mock_drive: MockDriveV3,
    parent_fid: str,
    *,
    mk: bytes,
    cat: str,
    relpath: str,
    doc: dict[str, Any],
    supersedes: dict[str, Any] | None = None,
    name_override: str | None = None,
    app_props_override: dict[str, str] | None = None,
) -> tuple[str, bytes]:
    raw_plain = json.dumps(doc, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    extra: dict[str, Any] = {"created_at": "2026-12-18T10:00:00Z"}
    if supersedes is not None:
        extra["supersedes"] = supersedes
    ciphertext = drive_crypto.encrypt_bytes(
        raw_plain,
        mk=mk,
        cat=cat,
        relpath=relpath,
        mime="application/json",
        extra_meta=extra,
    )
    kid = drive_crypto.key_id_hex(mk)
    name = name_override or drive_crypto.generate_encrypted_filename()
    props = app_props_override if app_props_override is not None else drive_crypto.build_drive_app_properties(cat, kid)
    fid = mock_drive.put_file(
        name,
        parent_fid,
        ciphertext,
        mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
        app_properties=props,
    )
    return fid, ciphertext


def _ensure_enc_dirs(mock_drive: MockDriveV3, ids: dict[str, str]) -> dict[str, str]:
    wf_enc = mock_drive.mkdir("_enc_workflows", ids["user"])
    arch_root = ids["archived"]
    arch_enc = mock_drive.mkdir("_enc", arch_root)
    warmup_enc = mock_drive.mkdir("_enc", ids["warmup"])
    return {
        "comfy_enc": wf_enc,
        "archived_plain": arch_root,
        "archived_enc": arch_enc,
        "warmup_enc": warmup_enc,
    }


# ---------------------------------------------------------------------------
# 1. Unified Logical View & Disaster Recovery (DB + cache wipe)
# ---------------------------------------------------------------------------


def test_unified_logical_view_and_disaster_recovery_rebuild(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo, store, mock_drive, ids, storage, scope, _vault, kid, mk = _setup_env(tmp_path, monkeypatch)
    enc_dirs = _ensure_enc_dirs(mock_drive, ids)

    # Seed mixed plaintext + encrypted workflows across comfy, archived, and warmup.
    plain_wf_bytes = json.dumps(SAMPLE_CANVAS_V1, separators=(",", ":")).encode("utf-8")
    mock_drive.put_file("plain_canvas.json", ids["workflows"], plain_wf_bytes, mime="application/json")
    _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["comfy_enc"],
        mk=mk,
        cat="workflow",
        relpath="portraits/enc_canvas.json",
        doc=SAMPLE_CANVAS_V2,
    )
    _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["archived_enc"],
        mk=mk,
        cat="archived",
        relpath="old/enc_archived.json",
        doc=SAMPLE_CANVAS_V1,
    )
    _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["warmup_enc"],
        mk=mk,
        cat="warmup",
        relpath="api/enc_warmup.json",
        doc=SAMPLE_API_V1,
    )
    # Non-JSON encrypted binding image in warmup/_enc must NOT be treated as corrupt JSON workflow.
    non_json_ct = drive_crypto.encrypt_bytes(
        b"\x89PNG\r\n\x1a\nfake",
        mk=mk,
        cat="warmup",
        relpath="api/cover.png",
        mime="image/png",
    )
    mock_drive.put_file(
        drive_crypto.generate_encrypted_filename(),
        enc_dirs["warmup_enc"],
        non_json_ct,
        mime=drive_crypto.DRIVE_ENCRYPTED_MIME,
        app_properties=drive_crypto.build_drive_app_properties("warmup", kid),
    )

    overview = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    wfs = overview["workflows"]
    assert {w["path"] for w in wfs["active"]} == {"plain_canvas.json", "portraits/enc_canvas.json"}
    assert {w["path"] for w in wfs["archived"]} == {"old/enc_archived.json"}
    assert {w["path"] for w in wfs["warmup"]} == {"api/enc_warmup.json"}

    enc_canvas = next(w for w in wfs["active"] if w["path"] == "portraits/enc_canvas.json")
    assert enc_canvas["encrypted"] is True
    assert enc_canvas["key_id"] == kid
    assert enc_canvas["encryption_status"] == "ok"
    assert enc_canvas["readable"] is True
    assert enc_canvas["node_count"] == 3
    assert enc_canvas["size_bytes"] == len(json.dumps(SAMPLE_CANVAS_V2, separators=(",", ":")).encode("utf-8"))

    summary = wfs["encryption_summary"]
    assert summary["encrypted_count"] == 3
    assert summary["plaintext_count"] == 1
    assert summary["analysis_incomplete"] is False
    assert wfs["conflicts"] == []
    assert wfs["reserved_conflicts"] == []
    assert wfs["isolated"] == []

    # Verify drive_workspace_entries synced accurately.
    with store.db_lock(), store.Session() as session:
        rows = session.scalars(select(DriveWorkspaceEntryRow)).all()
    assert {(r.category, r.relpath, r.encrypted, r.state) for r in rows} == {
        ("workflow", "plain_canvas.json", False, "active"),
        ("workflow", "portraits/enc_canvas.json", True, "active"),
        ("archived", "old/enc_archived.json", True, "active"),
        ("warmup", "api/enc_warmup.json", True, "active"),
    }

    # Disaster recovery: completely wipe DB and header disk cache, keeping only Drive + Vault.
    fresh_store = Store(f"sqlite:///{tmp_path / 'fresh-dr.db'}")
    fresh_repo = Repository(fresh_store)
    cache_dir = tmp_path / "data" / "drive-enc-cache"
    if cache_dir.exists():
        import shutil

        shutil.rmtree(cache_dir)
    native_workspace_cache.invalidate_workspace_cache()

    dr_storage = _make_storage(fresh_repo, "owner-1", mock_drive, account_id="acc-1")
    dr_overview = native_workspace.get_workspace_overview(fresh_repo, "owner-1", refresh=True, drive=dr_storage)
    assert {w["path"] for w in dr_overview["workflows"]["active"]} == {"plain_canvas.json", "portraits/enc_canvas.json"}
    assert {w["path"] for w in dr_overview["workflows"]["archived"]} == {"old/enc_archived.json"}
    assert {w["path"] for w in dr_overview["workflows"]["warmup"]} == {"api/enc_warmup.json"}

    read_back = native_workspace.read_workflow_content(
        fresh_repo, "owner-1", source="comfy", path="portraits/enc_canvas.json", drive=dr_storage
    )
    assert read_back["workflow"] == SAMPLE_CANVAS_V2
    assert read_back["encrypted"] is True
    assert read_back["key_id"] == kid


# ---------------------------------------------------------------------------
# 2. Missing Key / Corrupt / Legacy X25519 / Category Conflict Isolation & Recovery
# ---------------------------------------------------------------------------


def test_isolated_unreadable_workflows_and_missing_key_recovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo, store, mock_drive, ids, storage, scope, vault, kid, mk = _setup_env(tmp_path, monkeypatch)
    enc_dirs = _ensure_enc_dirs(mock_drive, ids)

    # 1. Missing key file (encrypted with unknown mk2).
    mk2 = drive_crypto.generate_master_key()
    kid2 = drive_crypto.key_id_hex(mk2)
    _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["comfy_enc"],
        mk=mk2,
        cat="workflow",
        relpath="missing_key_wf.json",
        doc=SAMPLE_CANVAS_V1,
    )
    # 2. Corrupt ciphertext (tampered payload).
    corrupt_fid, corrupt_ct = _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["comfy_enc"],
        mk=mk,
        cat="workflow",
        relpath="corrupt_wf.json",
        doc=SAMPLE_CANVAS_V1,
    )
    tampered = bytearray(corrupt_ct)
    tampered[70] ^= 0xFF
    mock_drive.content[corrupt_fid] = bytes(tampered)
    # 3. Legacy X25519 experimental file.
    legacy_payload = json.dumps(
        {
            "scheme": "x25519-aes256gcm-v1",
            "ephemeral_public_key": "A" * 44,
            "nonce": "B" * 16,
            "ciphertext": "C" * 64,
        }
    ).encode("utf-8")
    mock_drive.put_file(
        "legacy-exp.cgsenc",
        enc_dirs["archived_enc"],
        legacy_payload,
        mime="application/octet-stream",
    )
    # 4. Category mismatch (workflow container placed inside warmup/_enc/).
    _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["warmup_enc"],
        mk=mk,
        cat="workflow",
        relpath="wrong_cat.json",
        doc=SAMPLE_CANVAS_V1,
        app_props_override=drive_crypto.build_drive_app_properties("workflow", kid),
    )

    overview = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    wfs = overview["workflows"]
    assert wfs["active"] == []
    assert wfs["archived"] == []
    assert wfs["warmup"] == []
    iso_statuses = {item["encryption_status"] for item in wfs["isolated"]}
    assert iso_statuses == {"missing_key", "corrupt", "legacy_x25519", "category_conflict"}
    assert wfs["encryption_summary"]["analysis_incomplete"] is True
    assert wfs["encryption_summary"]["missing_key_ids"] == [kid2]

    # drive_encryption_config._missing_key_ids_for_scope picks up missing_key_ids from drive_workspace_entries!
    assert drive_encryption_config._missing_key_ids_for_scope(store, scope) == [kid2]

    # Importing mk2 recovers missing_key_wf.json without needing manual cache clearing.
    vault.import_key(scope, drive_crypto.format_key_file(mk2))
    overview_after = native_workspace.get_workspace_overview(repo, "owner-1", refresh=False, drive=storage)
    assert [w["path"] for w in overview_after["workflows"]["active"]] == ["missing_key_wf.json"]
    assert overview_after["workflows"]["encryption_summary"]["missing_key_ids"] == []
    assert drive_encryption_config._missing_key_ids_for_scope(store, scope) == []


# ---------------------------------------------------------------------------
# 3. Protected-State Write Rules (Enabled & Disabled) + Fresh FK/salt/nonce
# ---------------------------------------------------------------------------


def test_protected_state_edit_rename_archive_restore_and_fresh_key_material(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, store, mock_drive, ids, storage, scope, _vault, kid, _mk = _setup_env(
        tmp_path, monkeypatch, enable_encryption=True
    )

    # Import while encryption ENABLED -> encrypted <uuid>.cgsenc in user/_enc_workflows/.
    imp = native_workspace.import_workflow_offline(
        repo,
        "owner-1",
        path="studio/hero.json",
        workflow=SAMPLE_CANVAS_V1,
        target="comfy",
        drive=storage,
    )
    assert imp["encrypted"] is True
    assert imp["key_id"] == kid
    fid1 = imp["file_id"]
    drive_meta1 = mock_drive.files[fid1]
    assert drive_meta1["name"].endswith(".cgsenc")
    assert "hero" not in drive_meta1["name"]
    assert drive_meta1["mimeType"] == "application/octet-stream"
    assert drive_meta1["appProperties"] == {"cgs_enc": "1", "cgs_cat": "workflow", "cgs_kid": kid}
    raw1 = mock_drive.content[fid1]
    hdr1 = drive_crypto.parse_header(raw1[:64])
    w1 = raw1[64:112]

    # Now DISABLE encryption -> existing encrypted file MUST stay encrypted on edit/rename/archive/restore,
    # while a brand-new independent file writes plaintext!
    _set_encryption_enabled(store, scope, enabled=False, policy_version=2)

    brand_new = native_workspace.import_workflow_offline(
        repo,
        "owner-1",
        path="brand_new_plain.json",
        workflow=SAMPLE_CANVAS_V1,
        target="comfy",
        drive=storage,
    )
    assert brand_new["encrypted"] is False
    assert mock_drive.files[brand_new["file_id"]]["name"] == "brand_new_plain.json"

    # Edit existing encrypted workflow while disabled -> stays encrypted & regenerates FK/salt/wrap_nonce!
    edited = native_workspace.edit_workflow_offline(
        repo,
        "owner-1",
        source="comfy",
        path="studio/hero.json",
        workflow=SAMPLE_CANVAS_V2,
        drive=storage,
    )
    assert edited["encrypted"] is True
    assert edited["file_id"] == fid1
    raw2 = mock_drive.content[fid1]
    hdr2 = drive_crypto.parse_header(raw2[:64])
    w2 = raw2[64:112]
    assert hdr2.salt != hdr1.salt
    assert hdr2.wrap_nonce != hdr1.wrap_nonce
    assert w2 != w1
    assert native_workspace.read_workflow_content(
        repo, "owner-1", source="comfy", path="studio/hero.json", drive=storage
    )["workflow"] == SAMPLE_CANVAS_V2

    # Rename existing encrypted workflow while disabled -> stays encrypted, full re-seal, old trashed!
    renamed = native_workspace.rename_workflow_offline(
        repo,
        "owner-1",
        source="comfy",
        path="studio/hero.json",
        new_path="studio/hero_v2.json",
        drive=storage,
    )
    assert renamed["encrypted"] is True
    fid_renamed = renamed["file_id"]
    assert fid_renamed != fid1
    assert mock_drive.files[fid1]["trashed"] is True
    raw3 = mock_drive.content[fid_renamed]
    hdr3 = drive_crypto.parse_header(raw3[:64])
    assert hdr3.salt != hdr2.salt
    assert hdr3.wrap_nonce != hdr2.wrap_nonce
    assert native_workspace.read_workflow_content(
        repo, "owner-1", source="comfy", path="studio/hero_v2.json", drive=storage
    )["workflow"] == SAMPLE_CANVAS_V2
    with pytest.raises(APIError) as exc_old:
        native_workspace.read_workflow_content(
            repo, "owner-1", source="comfy", path="studio/hero.json", drive=storage
        )
    assert exc_old.value.status == 404

    # Archive while disabled -> stays encrypted, re-sealed with cat="archived" in workflows-archived/_enc/!
    arch_res = native_workspace.apply_workflow_action(
        repo,
        "owner-1",
        action="archive",
        items=[{"source": "comfy", "path": "studio/hero_v2.json"}],
        drive=storage,
    )
    assert arch_res["processed"][0]["encrypted"] is True
    assert mock_drive.files[fid_renamed]["trashed"] is True
    arch_read = native_workspace.read_workflow_content(
        repo, "owner-1", source="archived", path="studio/hero_v2.json", drive=storage
    )
    assert arch_read["encrypted"] is True
    assert arch_read["workflow"] == SAMPLE_CANVAS_V2
    fid_arch = arch_read["file_id"]
    assert mock_drive.files[fid_arch]["appProperties"]["cgs_cat"] == "archived"
    hdr4 = drive_crypto.parse_header(mock_drive.content[fid_arch][:64])
    assert hdr4.salt != hdr3.salt
    assert hdr4.wrap_nonce != hdr3.wrap_nonce

    # Restore while disabled -> stays encrypted, re-sealed with cat="workflow" in user/_enc_workflows/!
    rest_res = native_workspace.apply_workflow_action(
        repo,
        "owner-1",
        action="restore",
        items=[{"source": "archived", "path": "studio/hero_v2.json"}],
        drive=storage,
    )
    assert rest_res["processed"][0]["encrypted"] is True
    assert mock_drive.files[fid_arch]["trashed"] is True
    rest_read = native_workspace.read_workflow_content(
        repo, "owner-1", source="comfy", path="studio/hero_v2.json", drive=storage
    )
    assert rest_read["encrypted"] is True
    assert rest_read["workflow"] == SAMPLE_CANVAS_V2
    assert mock_drive.files[rest_read["file_id"]]["appProperties"]["cgs_cat"] == "workflow"


def test_fail_closed_when_vault_corrupt_never_downgrades_to_plaintext(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, _store, mock_drive, _ids, storage, scope, vault, _kid, _mk = _setup_env(
        tmp_path, monkeypatch, enable_encryption=True
    )
    # Corrupt vault file on disk.
    vault.vault_path(scope).write_bytes(b"{not-valid-json")

    with pytest.raises(APIError) as exc_info:
        native_workspace.import_workflow_offline(
            repo,
            "owner-1",
            path="must_fail.json",
            workflow=SAMPLE_CANVAS_V1,
            target="comfy",
            drive=storage,
        )
    assert exc_info.value.status == 409
    assert exc_info.value.code == "VAULT_CORRUPT"
    # Ensure no plaintext file was silently written.
    assert not any(f["name"] == "must_fail.json" for f in mock_drive.files.values())


# ---------------------------------------------------------------------------
# 4. Coexistence Merge, supersedes Preservation, External-Edit Conflict & Legacy Guards
# ---------------------------------------------------------------------------


def test_supersedes_lifecycle_external_edit_conflict_and_legacy_trash_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, _store, mock_drive, ids, storage, scope, _vault, _kid, mk = _setup_env(
        tmp_path, monkeypatch, enable_encryption=True
    )

    # Seed an existing legacy plaintext workflow.
    plain_bytes = json.dumps(SAMPLE_CANVAS_V1, separators=(",", ":")).encode("utf-8")
    plain_fid = mock_drive.put_file("legacy.json", ids["workflows"], plain_bytes, mime="application/json")
    mock_drive.files[plain_fid]["version"] = "1"
    plain_v1 = mock_drive.files[plain_fid]["version"]

    # First edit while encryption enabled -> creates ciphertext with supersedes; leaves legacy plaintext on Drive.
    ed1 = native_workspace.edit_workflow_offline(
        repo,
        "owner-1",
        source="comfy",
        path="legacy.json",
        workflow=SAMPLE_CANVAS_V2,
        drive=storage,
    )
    assert ed1["encrypted"] is True
    enc_fid = ed1["file_id"]
    assert enc_fid != plain_fid
    assert mock_drive.files[plain_fid]["trashed"] is False
    assert ed1["supersedes"]["file_id"] == plain_fid
    assert ed1["supersedes"]["version"] == plain_v1
    assert ed1["supersedes"]["scope_digest"] == scope.digest

    # Legacy proof predates headRevisionId. A metadata-only version bump must not break it.
    assert ed1["supersedes"]["remote_version"].startswith("v=")
    mock_drive.files[plain_fid].update(headRevisionId="plain-rev-1", version="2")
    # Logical view auto-selects ciphertext via supersedes & reports has_legacy_plaintext=True.
    ov = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    assert len(ov["workflows"]["active"]) == 1
    row = ov["workflows"]["active"][0]
    assert row["id"] == enc_fid
    assert row["encrypted"] is True
    assert row["has_legacy_plaintext"] is True
    assert row["legacy_match_reason"] == "supersedes"
    assert ov["workflows"]["conflicts"] == []

    # Subsequent edit preserves supersedes record!
    v3_doc = {**SAMPLE_CANVAS_V2, "extra": {"rev": 3}}
    ed2 = native_workspace.edit_workflow_offline(
        repo,
        "owner-1",
        source="comfy",
        path="legacy.json",
        workflow=v3_doc,
        drive=storage,
    )
    assert ed2["file_id"] == enc_fid
    assert ed2["supersedes"]["file_id"] == plain_fid
    assert ed2["supersedes"]["version"] == plain_v1

    # §5.4: Delete / rename / archive MUST block when undisposed legacy plaintext exists and trash_legacy=False.
    with pytest.raises(APIError) as exc_del:
        native_workspace.apply_workflow_action(
            repo,
            "owner-1",
            action="trash",
            items=[{"source": "comfy", "path": "legacy.json"}],
            trash_legacy=False,
            drive=storage,
        )
    assert exc_del.value.code == "WORKFLOW_LEGACY_PLAINTEXT_EXISTS"
    assert mock_drive.files[enc_fid]["trashed"] is False
    assert mock_drive.files[plain_fid]["trashed"] is False

    with pytest.raises(APIError) as exc_ren:
        native_workspace.rename_workflow_offline(
            repo,
            "owner-1",
            source="comfy",
            path="legacy.json",
            new_path="renamed_legacy.json",
            trash_legacy=False,
            drive=storage,
        )
    assert exc_ren.value.code == "WORKFLOW_LEGACY_PLAINTEXT_EXISTS"

    with pytest.raises(APIError) as exc_arch:
        native_workspace.apply_workflow_action(
            repo,
            "owner-1",
            action="archive",
            items=[{"source": "comfy", "path": "legacy.json"}],
            trash_legacy=False,
            drive=storage,
        )
    assert exc_arch.value.code == "WORKFLOW_LEGACY_PLAINTEXT_EXISTS"

    # External modification of legacy plaintext -> supersedes breaks -> CONFLICT!
    ext_bytes = json.dumps({"nodes": [{"id": 99, "type": "ExternalEdit"}]}, separators=(",", ":")).encode("utf-8")
    mock_drive.content[plain_fid] = ext_bytes
    mock_drive.files[plain_fid]["size"] = str(len(ext_bytes))
    mock_drive.files[plain_fid]["md5Checksum"] = hashlib.md5(ext_bytes).hexdigest()
    mock_drive.files[plain_fid]["version"] = str(int(plain_v1) + 1)

    ov_conflict = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    assert len(ov_conflict["workflows"]["conflicts"]) == 1
    assert ov_conflict["workflows"]["conflicts"][0]["reason"] == "superseded_source_modified"
    assert ov_conflict["workflows"]["encryption_summary"]["analysis_incomplete"] is True
    assert ov_conflict["workflows"]["active"][0]["conflict"] is True
    assert ov_conflict["workflows"]["active"][0]["readable"] is False

    # Reading or even trash_legacy=True MUST fail closed on externally modified conflict!
    with pytest.raises(APIError) as exc_read:
        native_workspace.read_workflow_content(repo, "owner-1", source="comfy", path="legacy.json", drive=storage)
    assert exc_read.value.code == "WORKFLOW_CONFLICT"
    with pytest.raises(APIError) as exc_trash_mod:
        native_workspace.apply_workflow_action(
            repo,
            "owner-1",
            action="trash",
            items=[{"source": "comfy", "path": "legacy.json"}],
            trash_legacy=True,
            drive=storage,
        )
    assert exc_trash_mod.value.code == "WORKFLOW_CONFLICT"
    assert mock_drive.files[plain_fid]["trashed"] is False

    # Restore plain_fid back to original superseded version -> trash_legacy=True on rename cleanly disposes both
    # and prevents zombie reappearance!
    mock_drive.content[plain_fid] = plain_bytes
    mock_drive.files[plain_fid]["size"] = str(len(plain_bytes))
    mock_drive.files[plain_fid]["md5Checksum"] = hashlib.md5(plain_bytes).hexdigest()
    mock_drive.files[plain_fid]["version"] = plain_v1

    ren_ok = native_workspace.rename_workflow_offline(
        repo,
        "owner-1",
        source="comfy",
        path="legacy.json",
        new_path="renamed_legacy.json",
        trash_legacy=True,
        drive=storage,
    )
    assert ren_ok["trashed_legacy"] is True
    assert mock_drive.files[plain_fid]["trashed"] is True
    assert mock_drive.files[enc_fid]["trashed"] is True
    # Old path does NOT reappear!
    ov_after = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    assert [w["path"] for w in ov_after["workflows"]["active"]] == ["renamed_legacy.json"]
    assert ov_after["workflows"]["active"][0]["has_legacy_plaintext"] is False


def test_identical_content_auto_merge_and_ambiguous_conflict_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, _store, mock_drive, ids, storage, _scope, _vault, _kid, mk = _setup_env(tmp_path, monkeypatch)
    enc_dirs = _ensure_enc_dirs(mock_drive, ids)

    # 1. Identical content without supersedes -> auto-selects ciphertext.
    same_bytes = json.dumps(SAMPLE_CANVAS_V1, separators=(",", ":")).encode("utf-8")
    mock_drive.put_file("same.json", ids["workflows"], same_bytes, mime="application/json")
    same_enc_fid, _ = _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["comfy_enc"],
        mk=mk,
        cat="workflow",
        relpath="same.json",
        doc=SAMPLE_CANVAS_V1,
    )

    # 2. Different content without supersedes -> conflict (plaintext_ciphertext_conflict).
    mock_drive.put_file("diverged.json", ids["workflows"], same_bytes, mime="application/json")
    _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["comfy_enc"],
        mk=mk,
        cat="workflow",
        relpath="diverged.json",
        doc=SAMPLE_CANVAS_V2,
    )

    # 3. Duplicate encrypted candidates for same relpath -> conflict (duplicate_encrypted).
    _seed_encrypted_workflow(
        mock_drive, enc_dirs["comfy_enc"], mk=mk, cat="workflow", relpath="dup_enc.json", doc=SAMPLE_CANVAS_V1
    )
    _seed_encrypted_workflow(
        mock_drive, enc_dirs["comfy_enc"], mk=mk, cat="workflow", relpath="dup_enc.json", doc=SAMPLE_CANVAS_V2
    )

    # 4. Case collision between plaintext "CaseHit.json" and encrypted "casehit.json" -> path_collision.
    mock_drive.put_file("CaseHit.json", ids["workflows"], same_bytes, mime="application/json")
    _seed_encrypted_workflow(
        mock_drive, enc_dirs["comfy_enc"], mk=mk, cat="workflow", relpath="casehit.json", doc=SAMPLE_CANVAS_V1
    )

    # 5. Wrong scope_digest in supersedes -> conflict (superseded_source_modified).
    wrong_plain_fid = mock_drive.put_file("wrong_scope.json", ids["workflows"], same_bytes, mime="application/json")
    mock_drive.files[wrong_plain_fid]["version"] = "1"
    _seed_encrypted_workflow(
        mock_drive,
        enc_dirs["comfy_enc"],
        mk=mk,
        cat="workflow",
        relpath="wrong_scope.json",
        doc=SAMPLE_CANVAS_V2,
        supersedes={
            "scope_digest": "0" * 64,
            "category": "workflow",
            "relpath": "wrong_scope.json",
            "file_id": wrong_plain_fid,
            "version": mock_drive.files[wrong_plain_fid]["version"],
        },
    )

    ov = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    by_path = {w["path"]: w for w in ov["workflows"]["active"]}

    assert by_path["same.json"]["id"] == same_enc_fid
    assert by_path["same.json"]["readable"] is True
    assert by_path["same.json"]["legacy_match_reason"] == "identical_content"

    conflict_reasons = {c["path"]: c["reason"] for c in ov["workflows"]["conflicts"]}
    assert conflict_reasons["diverged.json"] == "plaintext_ciphertext_conflict"
    assert conflict_reasons["dup_enc.json"] == "duplicate_encrypted"
    assert conflict_reasons["casehit.json"] == "path_collision"
    assert conflict_reasons["wrong_scope.json"] == "superseded_source_modified"


# ---------------------------------------------------------------------------
# 5. Reserved Directory Collisions & Namespace Rejection (§2.3)
# ---------------------------------------------------------------------------


def test_reserved_directory_collisions_reported_and_user_paths_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, _store, mock_drive, ids, storage, _scope, _vault, _kid, _mk = _setup_env(tmp_path, monkeypatch)

    # User paths occupying managed reserved namespaces MUST be rejected.
    for bad_path in ("_enc/hack.json", "_enc_workflows/hack.json", "_enc/sub/hack.json"):
        with pytest.raises(APIError) as exc_info:
            native_workspace.import_workflow_offline(
                repo, "owner-1", path=bad_path, workflow=SAMPLE_CANVAS_V1, target="comfy", drive=storage
            )
        assert exc_info.value.status == 422
        assert exc_info.value.code == "WORKSPACE_RESERVED_PATH"

    # Regular non-folder user files colliding with reserved managed folder names.
    mock_drive.put_file("_enc_workflows", ids["user"], b"old user file", mime="text/plain")
    mock_drive.put_file("_enc", ids["warmup"], b"old warmup file", mime="text/plain")

    ov = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    reserved_paths = {r["reserved_path"] for r in ov["workflows"]["reserved_conflicts"]}
    assert reserved_paths == {"user/_enc_workflows", "warmup/_enc"}
    assert ov["workflows"]["encryption_summary"]["analysis_incomplete"] is True

    # Attempting to write an encrypted workflow into warmup fails closed on reserved collision!
    with pytest.raises(APIError) as exc_wr:
        native_workspace.import_workflow_offline(
            repo, "owner-1", path="api_ok.json", workflow=SAMPLE_API_V1, target="warmup", drive=storage
        )
    assert exc_wr.value.status == 409
    assert exc_wr.value.code == "WORKFLOW_RESERVED_NAMESPACE_CONFLICT"


# ---------------------------------------------------------------------------
# 6. API Binding & Companion Warmup Lifecycle With Encrypted Workflows
# ---------------------------------------------------------------------------


def test_encrypted_api_binding_rename_and_companion_trash(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    repo, _store, mock_drive, _ids, storage, _scope, _vault, _kid, _mk = _setup_env(
        tmp_path, monkeypatch, enable_encryption=True
    )

    canvas_res = native_workspace.import_workflow_offline(
        repo, "owner-1", path="portrait.json", workflow=SAMPLE_CANVAS_V1, target="comfy", drive=storage
    )
    warmup_res = native_workspace.import_workflow_offline(
        repo, "owner-1", path="portrait_api.json", workflow=SAMPLE_API_V1, target="warmup", drive=storage
    )
    assert canvas_res["encrypted"] is True
    assert warmup_res["encrypted"] is True

    native_workflow_prefs.set_workflow_api_binding(
        repo,
        "owner-1",
        "portrait.json",
        api_path="portrait_api.json",
        drive_account_id="acc-1",
    )

    # Rename encrypted warmup API workflow -> canvas binding & API cache automatically follow!
    ren = native_workspace.rename_workflow_offline(
        repo,
        "owner-1",
        source="warmup",
        path="portrait_api.json",
        new_path="portrait_api_v2.json",
        drive=storage,
    )
    assert ren["encrypted"] is True
    new_warmup_fid = ren["file_id"]

    prefs = native_workflow_prefs.load_prefs(repo, "owner-1", "acc-1")
    assert prefs["items"]["comfy:portrait.json"]["bound_api_path"] == "portrait_api_v2.json"

    ov = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    canvas_row = next(w for w in ov["workflows"]["active"] if w["path"] == "portrait.json")
    assert canvas_row["bound_api_exists"] is True
    assert canvas_row["api_runnable"] is True

    # Trash encrypted canvas workflow -> exclusively-bound encrypted companion warmup is also trashed!
    trash_res = native_workspace.apply_workflow_action(
        repo,
        "owner-1",
        action="trash",
        items=[{"source": "comfy", "path": "portrait.json"}],
        drive=storage,
    )
    assert mock_drive.files[canvas_res["file_id"]]["trashed"] is True
    assert mock_drive.files[new_warmup_fid]["trashed"] is True
    assert any(p.get("companion") and p["path"] == "portrait_api_v2.json" for p in trash_res["processed"])


# ---------------------------------------------------------------------------
# 7. native_models.py Online Workflow Guards (Reserved Names, Collisions, 409 Delete)
# ---------------------------------------------------------------------------


def test_native_models_reserved_namespaces_collisions_and_delete_conflict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "root"
    root.mkdir()
    models = native_models.LocalModels(
        root,
        tmp_path / "models",
        {"catalog": [], "tokens": {}, "drive_auth": {}},
    )

    # 1. workflow_relpath rejects reserved managed namespaces & .cgsenc & control chars.
    for bad in ("_enc/foo.json", "_enc_workflows/bar.json", "secret.cgsenc", "bad\x01name.json"):
        with pytest.raises(native_models.ModelError):
            native_models.workflow_relpath(bad, ensure_json_ext=True)

    # 2. list_workflows skips reserved `_enc` folder & `.cgsenc` files under warmup/.
    warmup_base = root / "workspace" / "native-comfy" / "warmup"
    enc_dir = warmup_base / "_enc"
    enc_dir.mkdir(parents=True)
    (enc_dir / "uuid-1.cgsenc").write_bytes(b"CGSENC...")
    (enc_dir / "stray.json").write_text("{}", encoding="utf-8")
    (warmup_base / "real_api.json").write_text(json.dumps(SAMPLE_API_V1), encoding="utf-8")

    listed = models.list_workflows()
    assert [(w["source"], w["path"]) for w in listed] == [("warmup", "real_api.json")]

    # 3. save_workflow rejects case-insensitive & Unicode NFC/NFD collisions!
    models.save_workflow("Cafe\u0301", SAMPLE_API_V1)  # NFD
    with pytest.raises(native_models.WorkflowConflictError):
        models.save_workflow(unicodedata.normalize("NFC", "Cafe\u0301"), SAMPLE_API_V2, overwrite=True)
    with pytest.raises(native_models.WorkflowConflictError):
        models.save_workflow("REAL_API", SAMPLE_API_V2, overwrite=True)

    # 4. delete_workflow fails closed with WorkflowConflictError when sync daemon returns 409 (and keeps local file).
    monkeypatch.setattr(
        models,
        "_sync_control_request",
        lambda method, endpoint, payload, **kw: (409, {"error": "legacy plaintext conflict"}),
    )
    with pytest.raises(native_models.WorkflowConflictError, match="legacy plaintext conflict"):
        models.delete_workflow("warmup", "real_api.json")
    assert (warmup_base / "real_api.json").is_file()


# ---------------------------------------------------------------------------
# 8. Key Rotation Re-Seal, Expected Version Drift, Action=Rename & Canary Isolation
# ---------------------------------------------------------------------------


def test_key_rotation_reseals_with_new_key_and_updates_app_properties(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, store, mock_drive, _ids, storage, scope, vault, kid1, _mk1 = _setup_env(
        tmp_path, monkeypatch, enable_encryption=True
    )

    imp = native_workspace.import_workflow_offline(
        repo, "owner-1", path="rotate_me.json", workflow=SAMPLE_CANVAS_V1, target="comfy", drive=storage
    )
    fid = imp["file_id"]
    assert imp["key_id"] == kid1
    assert mock_drive.files[fid]["appProperties"]["cgs_kid"] == kid1

    # Rotate active key from kid1 -> kid2 (kid1 becomes decrypt_only).
    gen2 = vault.generate_key(scope)
    kid2 = gen2.key_info.key_id
    vault.confirm_backup(scope, kid2, gen2.backup_json)
    vault.activate_key(scope, kid2)
    cfg = drive_encryption_config.load_encryption_config(store, scope)
    drive_encryption_config._save_encryption_config(
        store, scope, {**cfg, "active_key_id": kid2, "policy_version": 2}
    )

    # Reading old kid1 workflow still succeeds via decrypt_only key.
    read1 = native_workspace.read_workflow_content(
        repo, "owner-1", source="comfy", path="rotate_me.json", drive=storage
    )
    assert read1["workflow"] == SAMPLE_CANVAS_V1
    assert read1["key_id"] == kid1

    # Wrong expected_version fails closed with 409.
    with pytest.raises(APIError) as exc_ver:
        native_workspace.edit_workflow_offline(
            repo,
            "owner-1",
            source="comfy",
            path="rotate_me.json",
            workflow=SAMPLE_CANVAS_V2,
            expected_version="stale-version-token",
            drive=storage,
        )
    assert exc_ver.value.status == 409

    # Valid edit re-seals with active kid2 and updates appProperties["cgs_kid"]!
    ed = native_workspace.edit_workflow_offline(
        repo,
        "owner-1",
        source="comfy",
        path="rotate_me.json",
        workflow=SAMPLE_CANVAS_V2,
        expected_version=read1["remote_version"],
        drive=storage,
    )
    assert ed["key_id"] == kid2
    assert mock_drive.files[fid]["appProperties"]["cgs_kid"] == kid2
    hdr = drive_crypto.parse_header(mock_drive.content[fid][:64])
    assert hdr.key_id_hex == kid2

    # apply_workflow_action(action="rename") delegates cleanly and keeps encryption.
    act_ren = native_workspace.apply_workflow_action(
        repo,
        "owner-1",
        action="rename",
        items=[{"source": "comfy", "path": "rotate_me.json", "new_path": "rotated_final.json"}],
        drive=storage,
    )
    assert act_ren["action"] == "rename"
    assert act_ren["processed"][0]["path"] == "rotated_final.json"
    assert act_ren["processed"][0]["encrypted"] is True
    assert act_ren["processed"][0]["key_id"] == kid2


def test_stray_encrypted_file_in_plaintext_dir_and_canary_scope_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    repo, _store, mock_drive, ids, storage, _canary_scope, _vault, _kid, mk_canary = _setup_env(
        tmp_path, monkeypatch, subdir="native-comfy-canary", enable_encryption=True
    )

    # Drop a stray .cgsenc encrypted with a foreign key directly inside plaintext user/default/workflows/.
    mk_prod = drive_crypto.generate_master_key()
    kid_prod = drive_crypto.key_id_hex(mk_prod)
    _seed_encrypted_workflow(
        mock_drive,
        ids["workflows"],
        mk=mk_prod,
        cat="workflow",
        relpath="stray_prod.json",
        doc=SAMPLE_CANVAS_V1,
    )

    # Also seed a valid Canary encrypted workflow.
    imp = native_workspace.import_workflow_offline(
        repo, "owner-1", path="canary_ok.json", workflow=SAMPLE_CANVAS_V2, target="comfy", drive=storage
    )
    assert imp["encrypted"] is True

    ov = native_workspace.get_workspace_overview(repo, "owner-1", refresh=True, drive=storage)
    assert [w["path"] for w in ov["workflows"]["active"]] == ["canary_ok.json"]
    # Stray foreign-key .cgsenc MUST be isolated (missing_key), never parsed as plaintext!
    assert len(ov["workflows"]["isolated"]) == 1
    assert ov["workflows"]["isolated"][0]["encryption_status"] == "missing_key"
    assert ov["workflows"]["isolated"][0]["key_id"] == kid_prod
    assert ov["workflows"]["encryption_summary"]["analysis_incomplete"] is True

    # Ensure no files were created outside native-comfy-canary/ (e.g. production native-comfy/).
    owner_children = [m["name"] for m in mock_drive.children(ids["owner"])]
    assert owner_children == ["native-comfy-canary", "models"]
    assert mk_canary != mk_prod


@pytest.mark.parametrize(
    "suffix",
    [b"\r", b"\n", b"\r\n", b"\r\n\r\n", b"\x0d\x0a\x0d"],
)
def test_mock_drive_multipart_preserves_trailing_crlf_binary_bytes(suffix: bytes):
    mock_drive = MockDriveV3(enforce_auth=False)
    ids = mock_drive.seed_native_layout("owner-1")
    client = mock_drive.httpx_client()
    boundary = "test-binary-boundary"

    def _multipart_body(meta: dict[str, Any], payload: bytes) -> bytes:
        return (
            f"--{boundary}\r\nContent-Type: application/json; charset=UTF-8\r\n\r\n"
            + json.dumps(meta)
            + f"\r\n--{boundary}\r\nContent-Type: application/octet-stream\r\n\r\n"
        ).encode("utf-8") + payload + f"\r\n--{boundary}--\r\n".encode("utf-8")

    headers = {"Content-Type": f"multipart/related; boundary={boundary}"}
    initial_payload = b"\x00\x01\x02ciphertext" + suffix
    created = client.post(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart",
        headers=headers,
        content=_multipart_body({"name": "blob.cgsenc", "parents": [ids["workflows"]]}, initial_payload),
    )
    assert created.status_code in {200, 201}
    fid = created.json()["id"]
    assert mock_drive.content[fid] == initial_payload

    updated_payload = b"\xff\xfeupdated" + suffix + suffix
    patched = client.patch(
        f"https://www.googleapis.com/upload/drive/v3/files/{fid}?uploadType=multipart",
        headers=headers,
        content=_multipart_body({"name": "blob.cgsenc"}, updated_payload),
    )
    assert patched.status_code == 200
    assert mock_drive.content[fid] == updated_payload

