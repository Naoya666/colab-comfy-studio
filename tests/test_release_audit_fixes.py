"""Regression tests for pre-release audit fixes (deps, backup/restore, server-side logout)."""

from __future__ import annotations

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
    store.create("projects", "owner", {"title": "Backup Project"}, record_id="proj-bak-1")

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
        tar.extractall(restored_dir, filter="data")

    assert (restored_dir / "asset-thumbs-pinned" / "asset-offloaded-1.webp").read_bytes() == b"webp-thumb-bytes"
    assert (restored_dir / "assets" / "owner" / "sample.png").read_bytes() == b"png-bytes"
    restored_store = Store(f"sqlite:///{restored_dir / 'studio.db'}")
    restored_proj = restored_store.get("projects", "proj-bak-1", "owner")
    assert restored_proj is not None
    assert restored_proj["title"] == "Backup Project"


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
        assert client.get("/api/gpu/projects").status_code == 200

        # Server-side logout clears studio_session cookie.
        logout_resp = client.post("/api/auth/logout")
        assert logout_resp.status_code == 200
        assert logout_resp.json() == {"logged_out": True}
        set_cookie = logout_resp.headers.get("set-cookie", "")
        assert "studio_session=" in set_cookie
        assert "Max-Age=0" in set_cookie or "max-age=0" in set_cookie.lower()

        # Protected reads using the same browser cookie jar now return 401.
        assert client.get("/api/me").status_code == 401
        assert client.get("/api/gpu/projects").status_code == 401

        # Logout remains idempotent when already logged out.
        assert client.post("/api/auth/logout").status_code == 200
