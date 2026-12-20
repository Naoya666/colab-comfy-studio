"""Phase 0 tests: NATIVE_DRIVE_SUBDIR isolation, write boundaries, and MockDriveV3 harness."""

from __future__ import annotations

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlencode

import pytest
from app.common import APIError
from app.db import Store
from app.gpu import (
    drive_outputs_governance,
    drive_storage_governance,
    drive_usage,
    native_models,
    native_outputs,
    native_workspace,
    native_workspace_cache,
)
from app.gpu.native_drive_scope import (
    DEFAULT_NATIVE_DRIVE_SUBDIR,
    assert_drive_write_in_native_subdir,
    is_canary_drive_subdir,
    is_models_readonly,
    native_drive_subdir,
    protected_drive_roots,
    validate_native_drive_subdir,
    verify_drive_id_under_folder,
)
from app.gpu.repository import Repository

from tests.gpu.mock_drive_v3 import RESUMABLE_CHUNK_GRANULARITY, MockDriveV3

# Minimal valid 1x1 PNG bytes
_PNG_1X1 = (
    b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"
    b"\x00\x00\x00\x0cIDATx\x9cc\xf8\xcf\xc0\x00\x00\x03\x01\x01\x00\x18\xdd\x8d\xb0\x00\x00\x00\x00IEND\xaeB`\x82"
)


def _make_repo(tmp_path: Path) -> Repository:
    store = Store("sqlite:///" + str(tmp_path / "phase0.db"))
    return Repository(store)


@pytest.fixture(autouse=True)
def _clean_caches(monkeypatch):
    monkeypatch.delenv("NATIVE_DRIVE_SUBDIR", raising=False)
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()
    drive_usage.invalidate_drive_usage_cache()
    drive_storage_governance.invalidate_model_reference_cache()
    yield
    native_outputs.invalidate_native_outputs_cache()
    native_workspace_cache.invalidate_workspace_cache()
    drive_usage.invalidate_drive_usage_cache()
    drive_storage_governance.invalidate_model_reference_cache()


# ---------------------------------------------------------------------------
# 1. native_drive_scope validation & helpers
# ---------------------------------------------------------------------------


def test_native_drive_subdir_defaults_and_validation(monkeypatch):
    assert native_drive_subdir() == DEFAULT_NATIVE_DRIVE_SUBDIR
    assert is_canary_drive_subdir() is False
    assert is_models_readonly() is False

    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", "native-comfy-canary")
    assert native_drive_subdir() == "native-comfy-canary"
    assert is_canary_drive_subdir() is True
    assert is_models_readonly() is True
    assert {"models", "native-comfy", "native-comfy-canary", "datasets", "training-runs"} <= protected_drive_roots()

    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", "   ")
    assert native_drive_subdir() == "native-comfy"

    for bad in [
        "",
        "../native-comfy",
        "-leading",
        ".hidden",
        "native/sub",
        "native..canary",
        "native canary",
        "models",
        "MODELS",
        "datasets",
        "training-runs",
        "a" * 65,
        "中文目录",
    ]:
        with pytest.raises(ValueError):
            validate_native_drive_subdir(bad)
        monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", bad)
        if bad.strip():
            with pytest.raises(ValueError):
                native_drive_subdir()


# ---------------------------------------------------------------------------
# 2. native_outputs Canary isolation & (owner, account, subdir) caches
# ---------------------------------------------------------------------------


def test_native_outputs_isolates_canary_and_cache_keys(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    owner = "owner-canary"
    drive_mock = MockDriveV3()
    prod = drive_mock.seed_native_layout(owner, subdir="native-comfy")
    canary = drive_mock.seed_native_layout(owner, subdir="native-comfy-canary")

    prod_img_id = drive_mock.put_file("prod_0001.png", prod["output"], _PNG_1X1, mime="image/png")
    canary_img_id = drive_mock.put_file("canary_0001.png", canary["output"], _PNG_1X1, mime="image/png")

    storage = drive_mock.make_drive_storage(repo, owner, account_id="acc-1")
    try:
        # Default production subdir sees only prod image
        res_prod = native_outputs.list_native_outputs(repo, owner, drive=storage, refresh=True)
        assert [item["id"] for item in res_prod["items"]] == [prod_img_id]
        assert (owner, "acc-1", "native-comfy") in native_outputs._LIST_CACHE
        assert (owner, "acc-1", "native-comfy") in native_outputs._SNAPSHOT_META

        # Switch to Canary subdir: sees only canary image, separate cache entry & persisted snapshot!
        monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", "native-comfy-canary")
        res_canary = native_outputs.list_native_outputs(repo, owner, drive=storage, refresh=True)
        assert [item["id"] for item in res_canary["items"]] == [canary_img_id]
        assert (owner, "acc-1", "native-comfy-canary") in native_outputs._LIST_CACHE
        assert (owner, "acc-1", "native-comfy") in native_outputs._LIST_CACHE

        # Cross-subdir resolve & trash are strictly blocked (404)
        with pytest.raises(APIError) as exc_info:
            native_outputs.resolve_output_item(repo, owner, prod_img_id, drive=storage)
        assert exc_info.value.status == 404
        assert "native-comfy-canary/output" in exc_info.value.message

        with pytest.raises(APIError) as exc_info2:
            native_outputs._verify_output_parent_chain(storage, owner, prod_img_id)
        assert exc_info2.value.status == 404

        # Incremental Changes API sync in Canary ignores new prod files and picks up new canary files
        prod_img_2 = drive_mock.put_file("prod_0002.png", prod["output"], _PNG_1X1, mime="image/png")
        canary_img_2 = drive_mock.put_file("canary_0002.png", canary["output"], _PNG_1X1, mime="image/png")
        res_canary_inc = native_outputs.list_native_outputs(repo, owner, drive=storage, refresh=True)
        assert {item["id"] for item in res_canary_inc["items"]} == {canary_img_id, canary_img_2}
        assert prod_img_2 not in {item["id"] for item in res_canary_inc["items"]}

        # Trashing canary image works and leaves prod completely untouched
        native_outputs.trash_native_output(repo, owner, canary_img_id, drive=storage)
        assert drive_mock.files[canary_img_id]["trashed"] is True
        assert drive_mock.files[prod_img_id]["trashed"] is False
    finally:
        storage.client.close()


# ---------------------------------------------------------------------------
# 3. native_workspace Canary isolation & write-boundary enforcement
# ---------------------------------------------------------------------------


def test_native_workspace_canary_isolation_and_write_boundary(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    owner = "owner-ws"
    drive_mock = MockDriveV3()
    prod = drive_mock.seed_native_layout(owner, subdir="native-comfy")
    canary = drive_mock.seed_native_layout(owner, subdir="native-comfy-canary")

    prod_wf_id = drive_mock.put_json("prod_only.json", prod["workflows"], {"nodes": [{"id": 1}]})
    canary_env_id = drive_mock.put_file("env-canary.tar.gz", canary["env_cache"], b"tarbytes")
    prod_env_id = drive_mock.put_file("env-prod.tar.gz", prod["env_cache"], b"prodtar")

    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", "native-comfy-canary")
    storage = drive_mock.make_drive_storage(repo, owner, account_id="acc-1")
    try:
        # Offline workflow import writes ONLY to native-comfy-canary
        imported = native_workspace.import_workflow_offline(
            repo,
            owner,
            path="demo/canary_wf.json",
            workflow={"nodes": [{"id": 1, "type": "LoadImage"}]},
            target="comfy",
            drive=storage,
        )
        assert imported["file_id"]
        assert drive_mock.find_path(["AI-Studio", owner, "native-comfy-canary", "user", "default", "workflows", "demo", "canary_wf.json"]) is not None
        assert drive_mock.find_path(["AI-Studio", owner, "native-comfy", "user", "default", "workflows", "demo"]) is None

        # Reading prod-only workflow from Canary fails 404
        with pytest.raises(APIError) as exc_read:
            native_workspace.read_workflow_content(repo, owner, source="comfy", path="prod_only.json", drive=storage)
        assert exc_read.value.status == 404

        # Deleting env caches in Canary touches ONLY canary env-cache, never prod
        del_res = native_workspace.delete_env_caches(repo, owner, delete_all=True, drive=storage)
        assert del_res["deleted_files"] == 1
        assert canary_env_id not in drive_mock.files
        assert prod_env_id in drive_mock.files

        # Direct write-boundary guard rejects cross-subdir mutations via _WorkspaceDrive
        wdrive = native_workspace._WorkspaceDrive(storage, owner)
        wdrive.find_owner_folder(create=False)

        with pytest.raises(APIError) as exc_mkdir:
            wdrive.find_child_folder(prod["owner"], "native-comfy", create=True)
        assert exc_mkdir.value.code == "DRIVE_WRITE_BOUNDARY_VIOLATION"
        assert exc_mkdir.value.status == 403

        with pytest.raises(APIError) as exc_write:
            wdrive.write_json_inplace(prod["workflows"], "evil.json", {"bad": True})
        assert exc_write.value.code == "DRIVE_WRITE_BOUNDARY_VIOLATION"

        with pytest.raises(APIError) as exc_trash:
            wdrive.trash_file(prod_wf_id)
        assert exc_trash.value.code == "DRIVE_WRITE_BOUNDARY_VIOLATION"

        with pytest.raises(APIError) as exc_del:
            wdrive.delete_file_permanent(prod_wf_id)
        assert exc_del.value.code == "DRIVE_WRITE_BOUNDARY_VIOLATION"

        with pytest.raises(APIError) as exc_move:
            wdrive.move_file(imported["file_id"], canary["workflows"], prod["workflows"])
        assert exc_move.value.code == "DRIVE_WRITE_BOUNDARY_VIOLATION"

        # Standalone boundary verifier accepts canary subtree and rejects prod & models
        assert verify_drive_id_under_folder(storage, imported["file_id"], canary["native_subdir"])[0] is True
        assert_drive_write_in_native_subdir(
            storage,
            native_subdir_folder_id=canary["native_subdir"],
            target_id=canary["workflows"],
            owner_folder_id=canary["owner"],
        )
        with pytest.raises(APIError) as exc_b:
            assert_drive_write_in_native_subdir(
                storage,
                native_subdir_folder_id=canary["native_subdir"],
                target_id=prod["workflows"],
                owner_folder_id=canary["owner"],
            )
        assert exc_b.value.code == "DRIVE_WRITE_BOUNDARY_VIOLATION"
        with pytest.raises(APIError):
            assert_drive_write_in_native_subdir(
                storage,
                native_subdir_folder_id=canary["native_subdir"],
                target_id=prod["models"],
                owner_folder_id=canary["owner"],
            )
    finally:
        storage.client.close()


# ---------------------------------------------------------------------------
# 4. drive_usage, drive_storage_governance & drive_outputs_governance Canary guards
# ---------------------------------------------------------------------------


def test_drive_usage_and_governance_canary_isolation(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path)
    owner = "owner-gov"
    drive_mock = MockDriveV3()
    prod = drive_mock.seed_native_layout(owner, subdir="native-comfy")
    canary = drive_mock.seed_native_layout(owner, subdir="native-comfy-canary")

    drive_mock.put_file("model.safetensors", prod["models"], b"m" * 100)
    prod_inp_id = drive_mock.put_file("prod_ref.png", prod["input"], _PNG_1X1, mime="image/png")
    canary_inp_id = drive_mock.put_file("canary_ref.png", canary["input"], _PNG_1X1, mime="image/png")
    prod_trash_id = drive_mock.put_file("prod_old.png", prod["output"], _PNG_1X1, mime="image/png", trashed=True)
    canary_trash_id = drive_mock.put_file("canary_old.png", canary["output"], _PNG_1X1, mime="image/png", trashed=True)
    prod_out_id = drive_mock.put_file("prod_out.png", prod["output"], _PNG_1X1, mime="image/png")

    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", "native-comfy-canary")
    storage = drive_mock.make_drive_storage(repo, owner, account_id="acc-1")
    try:
        # Usage classifies native-comfy-canary/* into native_* categories
        report = drive_usage.collect_drive_usage(repo, owner, drive=storage, account_id="acc-1", strict_account=True)
        by_cat = {c["key"]: c for c in report["categories"]}
        assert by_cat["native_input"]["count"] == 1
        assert "native-comfy-canary/input/" in by_cat["native_input"]["description"]
        assert [i["id"] for i in report["details"]["native_input"]] == [canary_inp_id]

        # Models governance actions are blocked in Canary mode
        for blocked_action, extra_params in [
            ("models_delete", {"model_ids": ["m1"]}),
            ("models_offload_remote", {"model_ids": ["m1"]}),
            ("models_other_cleanup", {}),
        ]:
            with pytest.raises(APIError) as exc_m:
                drive_storage_governance.preview_cleanup(
                    repo,
                    owner,
                    account_id="acc-1",
                    action=blocked_action,
                    delete_mode="trash",
                    params=extra_params,
                    drive=storage,
                )
            assert exc_m.value.code == "CANARY_MODELS_READONLY"
            assert exc_m.value.status == 403

        # studio_other_cleanup is blocked in Canary mode
        with pytest.raises(APIError) as exc_so:
            drive_storage_governance.preview_cleanup(
                repo,
                owner,
                account_id="acc-1",
                action="studio_other_cleanup",
                delete_mode="trash",
                params={},
                drive=storage,
            )
        assert exc_so.value.code == "CANARY_SCOPE_RESTRICTED"
        assert exc_so.value.status == 403

        # trash_empty in Canary ONLY includes trashed files under native-comfy-canary/
        trash_prev = drive_storage_governance.preview_cleanup(
            repo,
            owner,
            account_id="acc-1",
            action="trash_empty",
            delete_mode="permanent",
            params={},
            drive=storage,
        )
        assert [s["id"] for s in trash_prev["samples"]] == [canary_trash_id]
        assert prod_trash_id not in {s["id"] for s in trash_prev["samples"]}

        # native_input_cleanup in Canary ONLY includes canary input files
        inp_prev = drive_storage_governance.preview_cleanup(
            repo,
            owner,
            account_id="acc-1",
            action="native_input_cleanup",
            delete_mode="trash",
            params={"file_ids": [canary_inp_id, prod_inp_id]},
            drive=storage,
        )
        assert [s["id"] for s in inp_prev["samples"]] == [canary_inp_id]

        # drive_outputs_governance._ensure_output_subfolder writes under native-comfy-canary/output/
        restored_sub_fid = drive_outputs_governance._ensure_output_subfolder(storage, owner, "batch/sub")
        ok, rel_parts = verify_drive_id_under_folder(storage, restored_sub_fid, canary["native_subdir"])
        assert ok is True
        assert rel_parts == ["output", "batch", "sub"]
        assert drive_mock.find_path(["AI-Studio", owner, "native-comfy", "output", "batch"]) is None

        # drive_outputs_governance.execute_output_item refuses to delete prod output while in Canary mode
        preview = drive_storage_governance.preview_cleanup(
            repo,
            owner,
            account_id="acc-1",
            action="native_input_cleanup",
            delete_mode="trash",
            params={"file_ids": [canary_inp_id]},
            drive=storage,
        )
        # Create a synthetic job item pointing to prod_out_id to verify execution-time fail-closed guard
        from app.db import DriveCleanupItemRow, DriveCleanupJobRow, utcnow

        now = utcnow()
        with repo.store.Session.begin() as session:
            session.add(
                DriveCleanupJobRow(
                    id="job-canary-guard",
                    owner_id=owner,
                    account_id="acc-1",
                    preview_id=preview["preview_id"],
                    idempotency_key="idem-canary-guard",
                    state="running",
                    data={"action": "outputs_by_selection", "delete_mode": "trash", "owner_folder_id": canary["owner"], "params": {}},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveCleanupItemRow(
                    id="item-prod-out",
                    job_id="job-canary-guard",
                    owner_id=owner,
                    state="pending",
                    data={"drive_file_id": prod_out_id, "target_id": prod_out_id, "remote_op": "trash"},
                    version=0,
                    created_at=now,
                    updated_at=now,
                )
            )
        drive_outputs_governance.execute_output_item(
            repo,
            owner,
            job_id="job-canary-guard",
            account_id="acc-1",
            owner_folder_id=canary["owner"],
            action="outputs_by_selection",
            delete_mode="trash",
            params={},
            item_id="item-prod-out",
            item_data={"drive_file_id": prod_out_id, "target_id": prod_out_id, "remote_op": "trash"},
            storage=storage,
        )
        assert drive_mock.files[prod_out_id]["trashed"] is False
        with repo.store.Session() as session:
            item_row = session.get(DriveCleanupItemRow, "item-prod-out")
            assert item_row is not None
            assert item_row.state == "skipped"
            assert "native-comfy-canary/output/" in str((item_row.data or {}).get("skip_reason") or "")
    finally:
        storage.client.close()


# ---------------------------------------------------------------------------
# 5. native_models.py Canary read-only models/ guard
# ---------------------------------------------------------------------------


def test_native_models_canary_readonly_models_and_dynamic_workflow_subdir(tmp_path, monkeypatch):
    comfy_dir = tmp_path / "ComfyUI"
    (comfy_dir / "models").mkdir(parents=True)
    monkeypatch.setenv("NATIVE_DRIVE_SUBDIR", "native-comfy-canary")

    lm = native_models.LocalModels(tmp_path, comfy_dir / "models", {"native_drive_subdir": "native-comfy-canary"})
    assert lm.native_drive_subdir() == "native-comfy-canary"
    assert lm.models_drive_readonly() is True
    assert lm._workflow_sources() == {
        "comfy": ("native-comfy-canary", "user", "default", "workflows"),
        "warmup": ("native-comfy-canary", "warmup"),
    }

    with pytest.raises(native_models.ModelError, match="只读"):
        lm.assert_models_drive_writable()

    class _FakeCache:
        def __init__(self):
            self.stored = False

        def fetch(self, key):
            return f"read:{key}"

        def store(self, *args, **kwargs):
            self.stored = True

    raw_cache = _FakeCache()
    proxy = lm._readonly_drive_cache_proxy(raw_cache)
    assert proxy.fetch("sdxl.safetensors") == "read:sdxl.safetensors"
    with pytest.raises(native_models.ModelError, match="只读"):
        proxy.store("checkpoints/sdxl.safetensors", tmp_path / "x", "sha", "md5", 10)
    assert raw_cache.stored is False


# ---------------------------------------------------------------------------
# 6. MockDriveV3 protocol self-verification (Phase 1–4 readiness)
# ---------------------------------------------------------------------------


def test_mock_drive_v3_oauth_resumable_pregen_app_props_range_and_urllib(monkeypatch):
    mock = MockDriveV3(enforce_auth=True)
    mock.install_urllib(monkeypatch)
    layout = mock.seed_native_layout("owner-mock", subdir="native-comfy-canary")

    # 1. Expired token -> 401 -> OAuth2 refresh_token exchange succeeds
    mock.expire_access_tokens()
    req_401 = urllib.request.Request(
        "https://www.googleapis.com/drive/v3/files/generateIds?count=2",
        headers={"Authorization": "Bearer stale-token"},
    )
    with pytest.raises(urllib.error.HTTPError) as exc_401:
        urllib.request.urlopen(req_401)
    assert exc_401.value.code == 401

    tok_body = urlencode(
        {
            "grant_type": "refresh_token",
            "client_id": mock.client_id,
            "client_secret": mock.client_secret,
            "refresh_token": mock.refresh_token,
        }
    ).encode("utf-8")
    tok_req = urllib.request.Request("https://oauth2.googleapis.com/token", data=tok_body, method="POST")
    with urllib.request.urlopen(tok_req) as resp:
        token = json.loads(resp.read().decode())["access_token"]
    auth_hdr = {"Authorization": f"Bearer {token}"}

    # 2. files.generateIds
    gid_req = urllib.request.Request(
        "https://www.googleapis.com/drive/v3/files/generateIds?count=2",
        headers=auth_hdr,
    )
    with urllib.request.urlopen(gid_req) as resp:
        gen_ids = json.loads(resp.read().decode())["ids"]
    assert len(gen_ids) == 2

    # 3. appProperties > 124 UTF-8 bytes rejected with 400
    bad_meta = json.dumps(
        {
            "id": gen_ids[0],
            "name": "bad.png",
            "parents": [layout["output"]],
            "appProperties": {"path": "中文路径" * 20},
        }
    ).encode("utf-8")
    bad_req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
        data=bad_meta,
        headers={**auth_hdr, "Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_400:
        urllib.request.urlopen(bad_req)
    assert exc_400.value.code == 400

    # 4. Resumable multi-chunk upload with 256 KiB alignment + 308/Range status probe
    payload = b"A" * RESUMABLE_CHUNK_GRANULARITY + b"B" * 12345
    good_meta = json.dumps(
        {
            "id": gen_ids[0],
            "name": "ComfyUI_00001_.png",
            "parents": [layout["output"]],
            "mimeType": "image/png",
            "appProperties": {"st_l": "lease-123", "st_rh": "0123456789abcdef01234567", "st_u": "1797080000"},
        }
    ).encode("utf-8")
    init_req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
        data=good_meta,
        headers={**auth_hdr, "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(init_req) as resp:
        session_uri = resp.headers["Location"]
    assert "upload_id=" in session_uri

    # Chunk 1 (256 KiB) -> 308 Resume Incomplete with Range: bytes=0-262143
    chunk1 = payload[:RESUMABLE_CHUNK_GRANULARITY]
    c1_req = urllib.request.Request(
        session_uri,
        data=chunk1,
        headers={
            **auth_hdr,
            "Content-Range": f"bytes 0-{RESUMABLE_CHUNK_GRANULARITY - 1}/{len(payload)}",
        },
        method="PUT",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_308:
        urllib.request.urlopen(c1_req)
    assert exc_308.value.code == 308
    assert exc_308.value.headers["Range"] == f"bytes=0-{RESUMABLE_CHUNK_GRANULARITY - 1}"

    # Status probe -> 308 with exact confirmed offset
    probe_req = urllib.request.Request(
        session_uri,
        data=b"",
        headers={**auth_hdr, "Content-Range": f"bytes */{len(payload)}"},
        method="PUT",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_probe:
        urllib.request.urlopen(probe_req)
    assert exc_probe.value.code == 308
    assert exc_probe.value.headers["Range"] == f"bytes=0-{RESUMABLE_CHUNK_GRANULARITY - 1}"

    # Chunk 2 (final tail) -> 200 OK with exact pregen id and md5Checksum
    chunk2 = payload[RESUMABLE_CHUNK_GRANULARITY:]
    c2_req = urllib.request.Request(
        session_uri,
        data=chunk2,
        headers={
            **auth_hdr,
            "Content-Range": f"bytes {RESUMABLE_CHUNK_GRANULARITY}-{len(payload) - 1}/{len(payload)}",
        },
        method="PUT",
    )
    with urllib.request.urlopen(c2_req) as resp:
        created = json.loads(resp.read().decode())
    assert created["id"] == gen_ids[0]
    assert created["md5Checksum"] == hashlib.md5(payload).hexdigest()
    assert int(created["size"]) == len(payload)

    # Duplicate pregen ID rejected with 409 Conflict (crash-idempotency contract!)
    dup_req = urllib.request.Request(
        "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable",
        data=good_meta,
        headers={**auth_hdr, "Content-Type": "application/json"},
        method="POST",
    )
    with pytest.raises(urllib.error.HTTPError) as exc_409:
        urllib.request.urlopen(dup_req)
    assert exc_409.value.code == 409

    # 5. Range 206 partial download
    dl_req = urllib.request.Request(
        f"https://www.googleapis.com/drive/v3/files/{gen_ids[0]}?alt=media",
        headers={**auth_hdr, "Range": f"bytes={RESUMABLE_CHUNK_GRANULARITY}-{RESUMABLE_CHUNK_GRANULARITY + 9}"},
    )
    with urllib.request.urlopen(dl_req) as resp:
        assert resp.status == 206
        assert resp.read() == b"B" * 10

    # 6. Fault injection (429 then succeeds)
    mock.inject_error("/drive/v3/about", 429, method="GET", count=1)
    about_req = urllib.request.Request("https://www.googleapis.com/drive/v3/about", headers=auth_hdr)
    with pytest.raises(urllib.error.HTTPError) as exc_429:
        urllib.request.urlopen(about_req)
    assert exc_429.value.code == 429
    with urllib.request.urlopen(about_req) as resp:
        assert "storageQuota" in json.loads(resp.read().decode())
