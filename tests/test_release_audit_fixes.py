"""Regression tests for pre-release audit fixes (deps, backup/restore, server-side logout)."""

from __future__ import annotations

import gzip
import hashlib
import io
import sqlite3
import sys
import tarfile
from pathlib import Path

import pytest
from app.config import settings
from app.db import Store
from app.main import app
from app.security import decrypt_secret, encrypt_secret
from app.storage import create_pinned_thumb_from_path, pinned_thumb_path
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def _parse_version_tuple(raw: str) -> tuple[int, ...]:
    return tuple(int(part) for part in raw.split(".")[:3])


def test_pillow_and_cryptography_versions_meet_security_floor_and_work(monkeypatch, tmp_path):
    import cryptography
    import PIL

    assert _parse_version_tuple(PIL.__version__) >= (13, 0, 0)
    assert _parse_version_tuple(cryptography.__version__) >= (50, 0, 0)

    # Verify requirements.lock matches patched floors so Docker image builds stay clean.
    lock_lines = (ROOT / "requirements.lock").read_text(encoding="utf-8").splitlines()
    pinned = {}
    for line in lock_lines:
        if line.startswith(("pillow==", "cryptography==")):
            name, ver = line.split("==", 1)
            pinned[name] = ver.split(";")[0].strip()
    assert _parse_version_tuple(pinned["pillow"]) >= (13, 0, 0)
    assert _parse_version_tuple(pinned["cryptography"]) >= (50, 0, 0)

    # Functional regression: Fernet credential encryption + Pillow image & pinned WebP thumbnail.
    monkeypatch.setattr(settings, "encryption_key", Fernet.generate_key().decode())
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    secret = "refresh-token-regression-check"
    assert decrypt_secret(encrypt_secret(secret)) == secret

    src = tmp_path / "sample.png"
    buf = io.BytesIO()
    Image.new("RGBA", (640, 480), (40, 120, 200, 255)).save(buf, format="PNG")
    src.write_bytes(buf.getvalue())
    thumb = create_pinned_thumb_from_path({"id": "asset-reg-1"}, src)
    assert thumb.is_file()
    assert thumb == pinned_thumb_path({"id": "asset-reg-1"})
    with Image.open(thumb) as im:
        assert im.format == "WEBP"
        assert max(im.size) <= 480


def test_backup_rejects_missing_or_empty_database(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import backup as backup_mod

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    missing_db = data_dir / "studio.db"
    out_dir = tmp_path / "backups"

    with pytest.raises(SystemExit, match="未找到 SQLite 数据库文件"):
        backup_mod.create_backup(
            out_dir,
            database_url=f"sqlite:///{missing_db}",
            data_dir=data_dir,
        )
    assert not missing_db.exists()
    assert not list(out_dir.glob("*.tgz")) if out_dir.exists() else True

    # A 0-table SQLite file must also be rejected instead of silently producing a broken archive.
    empty_tables_db = data_dir / "empty_tables.db"
    with sqlite3.connect(str(empty_tables_db)) as conn:
        conn.execute("CREATE TABLE _tmp(id INTEGER)")
        conn.execute("DROP TABLE _tmp")
        conn.commit()
    assert empty_tables_db.stat().st_size > 0

    with pytest.raises(SystemExit, match="0 张表"):
        backup_mod.create_backup(
            out_dir,
            database_url=f"sqlite:///{empty_tables_db}",
            data_dir=data_dir,
        )
    assert not list(out_dir.glob("*.tgz")) if out_dir.exists() else True


def test_backup_and_restore_includes_wal_db_and_pinned_thumbs(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import backup as backup_mod

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "studio.db"
    store = Store(f"sqlite:///{db_path}")
    store.create("settings", "owner", {"title": "Backup Setting"}, record_id="setting-bak-1")

    # Populate assets and durable asset-thumbs-pinned directory.
    asset_file = data_dir / "assets" / "owner" / "sample.png"
    asset_file.parent.mkdir(parents=True, exist_ok=True)
    asset_file.write_bytes(b"png-bytes")
    pinned_thumb = data_dir / "asset-thumbs-pinned" / "asset-offloaded-1.webp"
    pinned_thumb.parent.mkdir(parents=True, exist_ok=True)
    pinned_thumb.write_bytes(b"webp-thumb-bytes")

    out_dir = tmp_path / "backups"
    result = backup_mod.create_backup(
        out_dir,
        database_url=f"sqlite:///{db_path}",
        data_dir=data_dir,
    )
    archive_path = Path(result["path"])
    assert archive_path.is_file()
    assert hashlib.sha256(archive_path.read_bytes()).hexdigest() == result["sha256"]
    assert result["tables"] > 0
    assert "asset-thumbs-pinned" in result["included_dirs"]
    assert "assets" in result["included_dirs"]

    # Simulate a clean restore into a brand new data directory.
    restored_dir = tmp_path / "restored"
    restored_dir.mkdir()
    with tarfile.open(archive_path, "r:gz") as tar:
        _tar_kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        tar.extractall(restored_dir, **_tar_kwargs)

    assert (restored_dir / "asset-thumbs-pinned" / "asset-offloaded-1.webp").read_bytes() == b"webp-thumb-bytes"
    assert (restored_dir / "assets" / "owner" / "sample.png").read_bytes() == b"png-bytes"
    restored_store = Store(f"sqlite:///{restored_dir / 'studio.db'}")
    restored_setting = restored_store.get("settings", "setting-bak-1", "owner")
    assert restored_setting is not None
    assert restored_setting["title"] == "Backup Setting"


def test_logout_clears_session_cookie_and_blocks_subsequent_reads(monkeypatch):
    monkeypatch.setattr(settings, "studio_password", "release-audit-pass")
    monkeypatch.setattr(settings, "session_secret", "release-audit-secret-key-32-bytes")
    monkeypatch.setattr(settings, "site_url", "http://127.0.0.1:8788")
    app.state.store = Store("sqlite:///:memory:")
    app.dependency_overrides.clear()

    with TestClient(app) as client:
        login_resp = client.post("/api/auth/login", json={"password": "release-audit-pass"})
        assert login_resp.status_code == 200
        assert client.cookies.get("studio_session")

        # Cookie-only GET requests succeed while logged in.
        assert client.get("/api/me").status_code == 200
        assert client.get("/api/gpu/jobs").status_code == 200

        # Server-side logout clears studio_session cookie.
        logout_resp = client.post("/api/auth/logout")
        assert logout_resp.status_code == 200
        assert logout_resp.json() == {"logged_out": True}
        set_cookie = logout_resp.headers.get("set-cookie", "")
        assert "studio_session=" in set_cookie
        assert "Max-Age=0" in set_cookie or "max-age=0" in set_cookie.lower()

        # Protected reads using the same browser cookie jar now return 401.
        assert client.get("/api/me").status_code == 401
        assert client.get("/api/gpu/jobs").status_code == 401

        # Logout remains idempotent when already logged out.
        assert client.post("/api/auth/logout").status_code == 200


def test_backup_streams_sha256_and_cleans_up_on_hash_failure(monkeypatch, tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import backup as backup_mod

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    db_path = data_dir / "studio.db"
    store = Store(f"sqlite:///{db_path}")
    store.create("settings", "owner", {"title": "Streaming Hash Setting"}, record_id="setting-stream-1")

    def forbid_read_bytes(self):
        raise AssertionError("backup must hash archives via streaming, not Path.read_bytes()")

    monkeypatch.setattr(Path, "read_bytes", forbid_read_bytes)

    out_dir = tmp_path / "backups"
    result = backup_mod.create_backup(
        out_dir,
        database_url=f"sqlite:///{db_path}",
        data_dir=data_dir,
    )
    archive_path = Path(result["path"])
    assert archive_path.is_file()
    with archive_path.open("rb") as fh:
        expected = hashlib.file_digest(fh, "sha256").hexdigest()
    assert result["sha256"] == expected

    # If hashing fails (e.g. MemoryError), no orphaned archive may be left behind.
    def fail_hash(_path):
        raise MemoryError("simulated memory ceiling")

    monkeypatch.setattr(backup_mod, "_sha256_file", fail_hash)
    fail_out_dir = tmp_path / "backups-oom"
    with pytest.raises(MemoryError, match="simulated memory ceiling"):
        backup_mod.create_backup(
            fail_out_dir,
            database_url=f"sqlite:///{db_path}",
            data_dir=data_dir,
        )
    assert list(fail_out_dir.glob("*.tgz")) == []


@pytest.mark.parametrize("legacy_tar", [False, True])
def test_restore_verifies_before_replacing_and_supports_stdin_stream(tmp_path, monkeypatch, legacy_tar):
    sys.path.insert(0, str(ROOT / "scripts"))
    import backup as backup_mod
    import restore as restore_mod

    if legacy_tar:
        monkeypatch.delattr(tarfile, "data_filter", raising=False)

    # 1. Create a valid backup archive from source_dir.
    source_dir = tmp_path / "source-data"
    source_dir.mkdir()
    source_db = source_dir / "studio.db"
    source_store = Store(f"sqlite:///{source_db}")
    source_store.create("settings", "owner", {"title": "Restored Setting"}, record_id="setting-restored-1")
    (source_dir / "asset-thumbs-pinned").mkdir()
    (source_dir / "asset-thumbs-pinned" / "a1.webp").write_bytes(b"restored-thumb")
    (source_dir / "assets").mkdir()
    (source_dir / "assets" / "img.png").write_bytes(b"restored-asset")

    backup_out = tmp_path / "backups"
    backup_result = backup_mod.create_backup(
        backup_out,
        database_url=f"sqlite:///{source_db}",
        data_dir=source_dir,
    )
    archive_path = Path(backup_result["path"])

    # 2. Populate an existing target data directory with live data.
    target_dir = tmp_path / "target-data"
    target_dir.mkdir()
    target_db = target_dir / "studio.db"
    target_store = Store(f"sqlite:///{target_db}")
    target_store.create("settings", "owner", {"title": "Existing Live Setting"}, record_id="setting-live-1")
    target_store.engine.dispose()
    (target_dir / "asset-thumbs-pinned").mkdir()
    (target_dir / "asset-thumbs-pinned" / "live.webp").write_bytes(b"live-thumb")

    def _read_live_title() -> str | None:
        check_store = Store(f"sqlite:///{target_db}")
        try:
            row = check_store.get("settings", "setting-live-1", "owner")
            return row["title"] if row else None
        finally:
            check_store.engine.dispose()

    # 2a. Corrupt archive stream must fail without deleting existing data.
    with pytest.raises(SystemExit, match="现有数据未做任何修改"):
        restore_mod.restore_backup(
            stream=io.BytesIO(b"corrupt-archive-bytes"),
            database_url=f"sqlite:///{target_db}",
            data_dir=target_dir,
        )
    assert _read_live_title() == "Existing Live Setting"
    assert (target_dir / "asset-thumbs-pinned" / "live.webp").read_bytes() == b"live-thumb"

    # 2b. Unreadable/missing archive file path must fail without deleting existing data.
    with pytest.raises(SystemExit, match="现有数据未做任何修改"):
        restore_mod.restore_backup(
            archive=tmp_path / "unreadable.tgz",
            database_url=f"sqlite:///{target_db}",
            data_dir=target_dir,
        )
    assert _read_live_title() == "Existing Live Setting"

    # 2c. Archive with a 0-table SQLite file must fail without deleting existing data.
    empty_db = tmp_path / "empty.db"
    with sqlite3.connect(str(empty_db)) as conn:
        conn.execute("CREATE TABLE _tmp(id INTEGER)")
        conn.execute("DROP TABLE _tmp")
        conn.commit()
    bad_buf = io.BytesIO()
    with tarfile.open(fileobj=bad_buf, mode="w:gz") as tar:
        tar.add(empty_db, arcname="studio.db")
    bad_buf.seek(0)
    with pytest.raises(SystemExit, match="0 张表"):
        restore_mod.restore_backup(
            stream=bad_buf,
            database_url=f"sqlite:///{target_db}",
            data_dir=target_dir,
        )
    assert _read_live_title() == "Existing Live Setting"

    # 2d. Valid backup streamed over stdin replaces DB, removes stale WAL/SHM, and restores durable thumbs.
    Path(f"{target_db}-wal").write_bytes(b"stale-wal")
    Path(f"{target_db}-shm").write_bytes(b"stale-shm")
    with archive_path.open("rb") as fh:
        restore_result = restore_mod.restore_backup(
            stream=fh,
            database_url=f"sqlite:///{target_db}",
            data_dir=target_dir,
        )
    assert restore_result["tables"] > 0
    assert "asset-thumbs-pinned" in restore_result["restored_dirs"]
    assert not Path(f"{target_db}-wal").exists()
    assert not Path(f"{target_db}-shm").exists()
    assert (target_dir / "asset-thumbs-pinned" / "a1.webp").read_bytes() == b"restored-thumb"
    assert not (target_dir / "asset-thumbs-pinned" / "live.webp").exists()
    assert (target_dir / "assets" / "img.png").read_bytes() == b"restored-asset"
    restored_store = Store(f"sqlite:///{target_db}")
    try:
        assert restored_store.get("settings", "setting-restored-1", "owner")["title"] == "Restored Setting"
        assert restored_store.get("settings", "setting-live-1", "owner") is None
    finally:
        restored_store.engine.dispose()
    assert list(target_dir.glob(".restore-stage-*")) == []


@pytest.fixture
def restore_fixture(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import backup as backup_mod

    source, current = tmp_path / "source", tmp_path / "current"
    for directory, title in ((source, "backup"), (current, "current")):
        (directory / "assets").mkdir(parents=True)
        (directory / "assets" / "fixture.txt").write_text(title)
        with sqlite3.connect(directory / "studio.db") as conn:
            conn.execute("CREATE TABLE fixture (title TEXT)")
            conn.execute("INSERT INTO fixture VALUES (?)", (title,))
    result = backup_mod.create_backup(
        tmp_path / "backups", database_url=f"sqlite:///{source}/studio.db", data_dir=source,
    )
    return Path(result["path"]), current


@pytest.mark.parametrize("damage", ["missing_gzip_trailer", "invalid_gzip_checksum", "missing_tar_entries"])
def test_restore_rejects_incomplete_archive_before_data_switch(restore_fixture, damage):
    import restore as restore_mod

    archive_path, current = restore_fixture
    compressed = archive_path.read_bytes()
    if damage == "missing_gzip_trailer":
        compressed = compressed[:-8]
    elif damage == "invalid_gzip_checksum":
        compressed = compressed[:-8] + bytes([compressed[-8] ^ 1]) + compressed[-7:]
    else:
        with tarfile.open(archive_path) as archive:
            db = archive.getmember("studio.db")
            db_end = db.offset_data + ((db.size + 511) // 512) * 512
        compressed = gzip.compress(gzip.decompress(compressed)[:db_end])

    with pytest.raises(SystemExit, match="现有数据未做任何修改"):
        restore_mod.restore_backup(
            stream=io.BytesIO(compressed), database_url=f"sqlite:///{current}/studio.db", data_dir=current,
        )
    with sqlite3.connect(current / "studio.db") as conn:
        assert conn.execute("SELECT title FROM fixture").fetchone() == ("current",)
    assert (current / "assets" / "fixture.txt").read_text() == "current"
    assert list(current.glob(".restore-stage-*")) == []


@pytest.mark.parametrize("rollback_fails", [False, True])
def test_restore_rolls_back_independent_targets_and_preserves_failed_moves(restore_fixture, monkeypatch, rollback_fails):
    import restore as restore_mod

    archive_path, current = restore_fixture
    replace = restore_mod.os.replace

    def fail_asset_move(source, target):
        if target == current / "assets" and (source.parent.name == "extract" or rollback_fails):
            raise OSError("fixture asset move failed")
        replace(source, target)

    monkeypatch.setattr(restore_mod.os, "replace", fail_asset_move)
    expected_error = SystemExit if rollback_fails else OSError
    with pytest.raises(expected_error) as exc:
        restore_mod.restore_backup(archive_path, database_url=f"sqlite:///{current}/studio.db", data_dir=current)

    with sqlite3.connect(current / "studio.db") as conn:
        assert conn.execute("SELECT title FROM fixture").fetchone() == ("current",)
    if rollback_fails:
        stage_dir, = current.glob(".restore-stage-*")
        assert str(stage_dir) in str(exc.value)
        assert (stage_dir / "previous" / "assets" / "fixture.txt").read_text() == "current"
    else:
        assert (current / "assets" / "fixture.txt").read_text() == "current"
        assert list(current.glob(".restore-stage-*")) == []


def test_offline_verification_output_is_outside_source_manifest(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import verify_offline

    monkeypatch.delenv("STUDIO_OFFLINE_EVIDENCE_DIR", raising=False)
    default_out = verify_offline.resolve_output_dir()
    rel = default_out.resolve().relative_to(ROOT.resolve()).as_posix()
    assert rel == "artifacts/offline-evidence"
    manifest_text = (ROOT / "SOURCE_MANIFEST.sha256").read_text(encoding="utf-8")
    assert f"  {rel}/" not in manifest_text


def test_release_version_and_compose_image_are_pinned_to_0_5_1():
    import json
    import tomllib

    from app import __version__
    from colab_studio_client import __version__ as client_version

    assert __version__ == "0.5.1"
    assert client_version == "0.5.1"
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["version"] == "0.5.1"
    client_pyproject = tomllib.loads((ROOT / "packages/studio-client/pyproject.toml").read_text(encoding="utf-8"))
    assert client_pyproject["project"]["version"] == "0.5.1"
    web_pkg = json.loads((ROOT / "web/package.json").read_text(encoding="utf-8"))
    assert web_pkg["version"] == "0.5.1"
    web_lock = json.loads((ROOT / "web/package-lock.json").read_text(encoding="utf-8"))
    assert web_lock["version"] == "0.5.1"
    assert web_lock["packages"][""]["version"] == "0.5.1"
    uv_lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert next(pkg["version"] for pkg in uv_lock["package"] if pkg["name"] == "colab-gpu-studio") == __version__
    assert next(pkg["version"] for pkg in uv_lock["package"] if pkg["name"] == "colab-studio-client") == client_version
    compose_text = (ROOT / "docker-compose.example.yml").read_text(encoding="utf-8")
    assert "ghcr.io/naoya666/colab-comfy-studio:v0.5.1" in compose_text
    assert "ghcr.io/naoya666/colab-comfy-studio:latest" not in compose_text
