"""Phase 2 tests: `node_persistence.Remote` Drive API v3 migration & bootstrap module delivery."""

from __future__ import annotations

import ast
import base64
import json
import os
import re
import stat
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from app.gpu import mcp, native_runtime
from app.gpu import node_persistence as np
from app.gpu.native_drive_client import write_drive_auth_file

from tests.gpu.mock_drive_v3 import MockDriveV3


def _seed_auth(
    vm_root: Path,
    mock_drive: MockDriveV3,
    owner_folder_id: str,
    *,
    subdir: str = "native-comfy",
    access_token: str = "mock-access-token-1",
) -> Path:
    vm_root.mkdir(parents=True, exist_ok=True)
    return write_drive_auth_file(
        vm_root / "drive-auth.json",
        {
            "client_id": mock_drive.client_id,
            "client_secret": mock_drive.client_secret,
            "refresh_token": mock_drive.refresh_token,
            "access_token": access_token,
            "expires_at": 9_999_999_999.0,
            "owner_folder_id": owner_folder_id,
            "native_drive_subdir": subdir,
            "lease_id": "lease-p2-test",
        },
    )


def _add_plugin(pers: np.Persistence, name: str, version: int = 1) -> Path:
    folder = pers.nodes / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "__init__.py").write_text(f"NODE_CLASS_MAPPINGS = {{}}\nVERSION = {version}\n", encoding="utf-8")
    (folder / "pyproject.toml").write_text(f'[project]\nversion = "{version}.0"\n', encoding="utf-8")
    return folder


def _forbid_rclone_subprocess(monkeypatch: pytest.MonkeyPatch) -> None:
    real_run = np.subprocess.run

    def _guarded_run(cmd, *args, **kwargs):
        if isinstance(cmd, (list, tuple)) and any("rclone" in str(part) for part in cmd):
            raise AssertionError(f"rclone must never be invoked in Phase 2+: {cmd}")
        return real_run(cmd, *args, **kwargs)

    monkeypatch.setattr(np.subprocess, "run", _guarded_run)


# ---------------------------------------------------------------------------
# 1. Remote.available() checks drive-auth.json (zero rclone dependency)
# ---------------------------------------------------------------------------


def test_remote_available_requires_valid_drive_auth_not_rclone(tmp_path: Path):
    # Legacy rclone + rclone.conf alone is NOT considered available anymore
    legacy_root = tmp_path / "legacy"
    legacy_root.mkdir()
    (legacy_root / "rclone").write_text("#!/bin/sh\n", encoding="utf-8")
    (legacy_root / "rclone.conf").write_text("[studio]\n", encoding="utf-8")
    assert np.Remote(legacy_root).available() is False

    # Invalid JSON / missing required fields fails closed
    bad_root = tmp_path / "bad"
    bad_root.mkdir()
    (bad_root / "drive-auth.json").write_text('{"client_id": "only"}', encoding="utf-8")
    assert np.Remote(bad_root).available() is False

    # Valid drive-auth.json without any rclone binary works
    mock_drive = MockDriveV3()
    ids = mock_drive.seed_native_layout("owner-1")
    ok_root = tmp_path / "ok"
    _seed_auth(ok_root, mock_drive, ids["owner"])
    assert not (ok_root / "rclone").exists()
    assert not (ok_root / "rclone.conf").exists()
    assert np.Remote(ok_root).available() is True


# ---------------------------------------------------------------------------
# 2. Full Persistence Lifecycle via Drive API v3 (zero rclone, in-place JSON)
# ---------------------------------------------------------------------------


def test_persistence_full_publish_update_restore_and_rollback_zero_rclone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _forbid_rclone_subprocess(monkeypatch)
    monkeypatch.setattr(np.Persistence, "snapshot", lambda self: {"git_custom_nodes": {}})

    mock_drive = MockDriveV3(enforce_auth=True, strict_chunk_alignment=True)
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")

    # VM1: publish v1 (2 plugins)
    vm1_root = tmp_path / "vm1"
    vm1_comfy = vm1_root / "ComfyUI"
    (vm1_comfy / "custom_nodes").mkdir(parents=True)
    _seed_auth(vm1_root, mock_drive, ids["owner"])

    p1 = np.Persistence(vm1_root, vm1_comfy, vm1_root / "user")
    _add_plugin(p1, "alpha", version=1)
    _add_plugin(p1, "beta", version=1)
    p1.boot = np.digest(np.inventory(p1.nodes))
    p1.tick(now=0)
    assert p1.tick(now=31)
    v1_gen = p1.status()["manifest"]["generation"]

    # Record initial Drive file IDs for head.json and pending.json
    plugins_children_v1 = {c["name"]: c["id"] for c in mock_drive.children(ids["plugins"])}
    assert "head.json" in plugins_children_v1
    assert "pending.json" in plugins_children_v1
    head_id_v1 = plugins_children_v1["head.json"]
    pending_id_v1 = plugins_children_v1["pending.json"]

    # Update alpha to v2 and force 401 expiry to verify transparent token refresh on publish
    mock_drive.expire_access_tokens()
    _add_plugin(p1, "alpha", version=2)
    p1.boot = np.digest(np.inventory(p1.nodes))
    p1.tick(now=100)
    assert p1.tick(now=131)
    v2_gen = p1.status()["manifest"]["generation"]
    assert v2_gen != v1_gen

    # head.json and pending.json were updated IN-PLACE (same file IDs, zero duplicates)
    head_files = [c for c in mock_drive.children(ids["plugins"]) if c["name"] == "head.json"]
    pending_files = [c for c in mock_drive.children(ids["plugins"]) if c["name"] == "pending.json"]
    assert len(head_files) == 1 and head_files[0]["id"] == head_id_v1
    assert len(pending_files) == 1 and pending_files[0]["id"] == pending_id_v1

    # VM2: fresh restore gets v2 via single objects folder list + concurrent downloads
    vm2_root = tmp_path / "vm2"
    vm2_comfy = vm2_root / "ComfyUI"
    (vm2_comfy / "custom_nodes").mkdir(parents=True)
    _seed_auth(vm2_root, mock_drive, ids["owner"])
    p2 = np.Persistence(vm2_root, vm2_comfy, vm2_root / "user")
    mock_drive.request_log.clear()
    restored = p2.restore()
    assert [x["path"] for x in restored] == ["alpha", "beta"]
    assert "VERSION = 2" in (vm2_comfy / "custom_nodes" / "alpha" / "__init__.py").read_text(encoding="utf-8")

    objects_listings = [
        r for r in mock_drive.request_log
        if r["method"] == "GET" and r["path"] == "/drive/v3/files" and ids["objects"] in r["url"]
    ]
    assert len(objects_listings) == 1

    # VM3: rollback to v1 generation via history/<v1_gen>.json
    vm3_root = tmp_path / "vm3"
    vm3_comfy = vm3_root / "ComfyUI"
    (vm3_comfy / "custom_nodes").mkdir(parents=True)
    _seed_auth(vm3_root, mock_drive, ids["owner"])
    p3 = np.Persistence(vm3_root, vm3_comfy, vm3_root / "user")
    p3.restore(v1_gen)
    assert "VERSION = 1" in (vm3_comfy / "custom_nodes" / "alpha" / "__init__.py").read_text(encoding="utf-8")


def test_remote_put_archive_md5_dedup_and_mismatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mock_drive = MockDriveV3()
    mock_drive.install_urllib(monkeypatch)
    ids = mock_drive.seed_native_layout("owner-1")
    vm_root = tmp_path / "vm"
    _seed_auth(vm_root, mock_drive, ids["owner"])
    remote = np.Remote(vm_root)

    arc = tmp_path / "pkg.tar.gz"
    arc.write_bytes(b"deterministic-tar-gz-bytes" * 100)

    remote.put(arc, "objects/deadbeef.tar.gz")
    assert len(mock_drive.children(ids["objects"])) == 1

    # Second upload with identical bytes skips upload (MD5 dedup)
    req_before = len(mock_drive.request_log)
    remote.put(arc, "objects/deadbeef.tar.gz")
    assert all(r["method"] == "GET" for r in mock_drive.request_log[req_before:])

    # Server MD5 corruption raises RuntimeError
    arc2 = tmp_path / "pkg2.tar.gz"
    arc2.write_bytes(b"other-archive-bytes")
    mock_drive.corrupt_next_upload_md5(1)
    with pytest.raises(RuntimeError, match="Drive upload failed"):
        remote.put(arc2, "objects/corrupt.tar.gz")


# ---------------------------------------------------------------------------
# 3. env-cache Upload, Download, Paired Prune & Canary Isolation
# ---------------------------------------------------------------------------


def test_env_cache_roundtrip_and_paired_prune_safety(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _forbid_rclone_subprocess(monkeypatch)
    mock_drive = MockDriveV3(enforce_auth=True)
    mock_drive.install_urllib(monkeypatch)
    prod_ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy")
    canary_ids = mock_drive.seed_native_layout("owner-1", subdir="native-comfy-canary")

    # Seed production env-cache entry that Canary MUST NEVER touch
    prod_meta = mock_drive.put_file(
        "native-env-v1-prod.meta.json", prod_ids["env_cache"], b"{}", modified="2026-11-01T00:00:00Z"
    )

    vm_root = tmp_path / "canary-vm"
    _seed_auth(vm_root, mock_drive, canary_ids["owner"], subdir="native-comfy-canary")
    remote = np.Remote(vm_root)

    # Round-trip put_env_cache (tar + verified meta) & get_env_cache
    tar_src = tmp_path / "native-env-v4-live.tar.gz"
    tar_src.write_bytes(b"tar-payload-bytes" * 512)
    meta_src = tmp_path / "native-env-v4-live.meta.json"
    meta_src.write_text('{"schema": 4, "key": "native-env-v4-live"}', encoding="utf-8")

    mock_drive.expire_access_tokens()
    remote.put_env_cache(tar_src, "native-env-v4-live.tar.gz", verify=False)
    remote.put_env_cache(meta_src, "native-env-v4-live.meta.json", verify=True)

    dl_tar = tmp_path / "dl" / "live.tar.gz"
    dl_meta = tmp_path / "dl" / "live.meta.json"
    assert remote.get_env_cache("native-env-v4-live.tar.gz", dl_tar) is True
    assert remote.get_env_cache("native-env-v4-live.meta.json", dl_meta) is True
    assert dl_tar.read_bytes() == tar_src.read_bytes()
    assert dl_meta.read_bytes() == meta_src.read_bytes()
    assert remote.get_env_cache("native-env-v4-missing.meta.json", tmp_path / "miss.json") is False

    # Seed Canary env-cache with:
    # - legacy v1/v2/v3 files
    # - 3 complete v4 pairs (a, b, c) + live = 4 complete pairs
    # - 1 newer broken meta-only v4 entry (missing .tar.gz) -> MUST NOT count toward keep=3!
    # - 1 newer in-flight tar-only v4 entry (missing .meta.json) -> MUST NOT be deleted!
    env_dir = canary_ids["env_cache"]
    leg_v1 = mock_drive.put_file("native-env-v1-old.tar.gz", env_dir, b"v1", modified="2026-11-20T01:00:00Z")
    leg_v3 = mock_drive.put_file("native-env-v3-old.meta.json", env_dir, b"{}", modified="2026-11-20T02:00:00Z")

    a_m = mock_drive.put_file("native-env-v4-a.meta.json", env_dir, b"{}", modified="2026-11-21T10:00:00Z")
    a_t = mock_drive.put_file("native-env-v4-a.tar.gz", env_dir, b"a", modified="2026-11-21T10:00:00Z")
    b_m = mock_drive.put_file("native-env-v4-b.meta.json", env_dir, b"{}", modified="2026-11-22T10:00:00Z")
    b_t = mock_drive.put_file("native-env-v4-b.tar.gz", env_dir, b"b", modified="2026-11-22T10:00:00Z")
    c_m = mock_drive.put_file("native-env-v4-c.meta.json", env_dir, b"{}", modified="2026-11-23T10:00:00Z")
    c_t = mock_drive.put_file("native-env-v4-c.tar.gz", env_dir, b"c", modified="2026-11-23T10:00:00Z")

    # Make `live` the newest complete pair (2026-12-12) so complete pairs sorted newest-first are: live, c, b, a
    broken_meta_only = mock_drive.put_file(
        "native-env-v4-broken.meta.json", env_dir, b"{}", modified="2026-12-30T00:00:00Z"
    )
    inflight_tar_only = mock_drive.put_file(
        "native-env-v4-inflight.tar.gz", env_dir, b"uploading", modified="2026-12-31T00:00:00Z"
    )

    remote.prune_env_cache(keep=3)

    trashed = set(mock_drive.trashed_calls)
    # Legacy + oldest complete pair (a) + broken meta-only trashed
    assert {leg_v1, leg_v3, a_m, a_t, broken_meta_only}.issubset(trashed)
    # 3 newest complete pairs (live, c, b) and in-flight tar-only preserved
    assert {b_m, b_t, c_m, c_t, inflight_tar_only}.isdisjoint(trashed)
    # Soft-trash only, never hard DELETE
    assert mock_drive.deleted_calls == []
    # Production native-comfy/env-cache completely untouched
    assert mock_drive.files[prod_meta]["trashed"] is False


# ---------------------------------------------------------------------------
# 4. mcp.py Bootstrap Delivery & native_runtime._write_drive_auth
# ---------------------------------------------------------------------------


def test_mcp_bootstrap_delivers_native_drive_client_and_standalone_import(tmp_path: Path):
    exec_id = str(uuid.uuid4())
    code = mcp.build_bootstrap_code(
        exec_id,
        {
            "snapshot": {"native_comfy": True, "manifest": {"comfy_commit": "a" * 40}},
            "native_secrets": {"model_storage_mode": "local"},
        },
        worker_source="print('worker')\n",
    )

    # Extract embedded extra_modules dict literal from generated bootstrap script
    match = re.search(r"for _filename, _content in (\{.*?\})\.items\(\):", code, re.DOTALL)
    assert match is not None
    extra_modules = ast.literal_eval(match.group(1))

    assert "native_drive_client.py" in extra_modules
    assert "node_persistence.py" in extra_modules
    assert "native_runtime.py" in extra_modules

    # Write extracted modules to an isolated directory and verify standalone import under `python -S`
    vm_dir = tmp_path / "vm_boot"
    vm_dir.mkdir()
    for fname in ("native_drive_client.py", "node_persistence.py"):
        (vm_dir / fname).write_bytes(base64.b64decode(extra_modules[fname]))

    proc = subprocess.run(
        [
            sys.executable,
            "-S",
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(vm_dir)!r}); "
                "import node_persistence, native_drive_client; "
                "assert hasattr(node_persistence, 'Remote'); "
                "assert hasattr(native_drive_client, 'NativeDriveClient')"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"VM standalone import failed: {proc.stderr}"


def test_native_runtime_write_drive_auth_permissions_and_subdir(tmp_path: Path):
    root = tmp_path / "native"
    root.mkdir()
    secret = {
        "client_id": "cid-1",
        "client_secret": "csec-1",
        "refresh_token": "rtok-1",
        "access_token": "atok-1",
        "access_token_expires_at": 1_800_000_000,
        "owner_folder_id": "fld-owner-123",
        "native_drive_subdir": "native-comfy-canary",
        "lease_id": "lease-xyz",
    }
    auth_path = native_runtime._write_drive_auth(root, secret)
    assert auth_path == root / "drive-auth.json"
    assert stat.S_IMODE(os.stat(auth_path).st_mode) == 0o600

    parsed = json.loads(auth_path.read_text(encoding="utf-8"))
    assert parsed["owner_folder_id"] == "fld-owner-123"
    assert parsed["native_drive_subdir"] == "native-comfy-canary"
    assert parsed["lease_id"] == "lease-xyz"
    assert parsed["expires_at"] == 1_800_000_000
    assert np.Remote(root).available() is True

    # Missing required credentials returns None cleanly
    empty_root = tmp_path / "empty"
    empty_root.mkdir()
    assert native_runtime._write_drive_auth(empty_root, {"owner_folder_id": "x"}) is None
