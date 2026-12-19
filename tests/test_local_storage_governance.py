"""Tests for local storage governance: breakdown, preview/execute cleanup, SQLite VACUUM, and snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from datetime import datetime, timedelta, timezone

import pytest
from app.config import settings
from app.db import AssetRow, Store
from app.gpu import model_library
from app.gpu.repository import Repository
from app.main import app
from app.storage import asset_path, save_asset
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient

from tests.studio_auth import issue_test_studio_session
from tests.test_image_metadata_download import _make_png_with_workflow_and_color


@pytest.fixture
def file_db_client(tmp_path, monkeypatch):
    """TestClient backed by a real file-based SQLite DB inside tmp_path."""
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-local-storage")
    monkeypatch.setattr(settings, "encryption_key", "")
    db_file = tmp_path / "studio.db"
    store = Store(f"sqlite:///{db_file}")
    app.state.store = store
    app.state.repo = Repository(store)
    token, _ = issue_studio_session(store)
    user_token = issue_test_studio_session(store, "owner", "user")
    headers = {"Authorization": f"Bearer {token}"}
    user_headers = {"Authorization": f"Bearer {user_token}"}
    with TestClient(app) as client:
        yield client, store, tmp_path, headers, user_headers
    store.engine.dispose()


def _set_asset_age_days(store: Store, asset_id: str, days: int) -> None:
    target_dt = datetime.now(timezone.utc) - timedelta(days=days)
    with store.Session.begin() as session:
        row = session.get(AssetRow, asset_id)
        assert row is not None
        row.created_at = target_dt
        row.updated_at = target_dt


def test_local_storage_breakdown_and_safe_cleanups(file_db_client):
    client, store, data_dir, headers, user_headers = file_db_client
    repo = Repository(store)
    png_raw = _make_png_with_workflow_and_color()

    # 1. Seed assets across all categories
    fav_out = save_asset(store, "owner", None, png_raw, "fav.png", source_job_id="job-fav")
    store.update("assets", fav_out["id"], {"favorite": True}, "owner")
    _set_asset_age_days(store, fav_out["id"], 60)

    old_unfav_1 = save_asset(store, "owner", None, png_raw, "old_1.png", source_job_id="job-old-1")
    _set_asset_age_days(store, old_unfav_1["id"], 45)

    old_unfav_2 = save_asset(store, "owner", None, png_raw, "old_2.png", source_job_id="job-old-2")
    _set_asset_age_days(store, old_unfav_2["id"], 45)

    recent_unfav = save_asset(store, "owner", None, png_raw, "recent.png", source_job_id="job-recent")
    _set_asset_age_days(store, recent_unfav["id"], 2)

    active_protected_out = save_asset(store, "owner", None, png_raw, "protected.png", source_job_id="job-protected")
    _set_asset_age_days(store, active_protected_out["id"], 60)

    ref_upload = save_asset(store, "owner", None, png_raw, "reference.png", source_job_id=None)
    _set_asset_age_days(store, ref_upload["id"], 90)

    diag_asset = save_asset(
        store,
        "owner",
        None,
        b'{"ok": true, "smoke": "diag"}',
        "smoke-report.json",
        source_job_id="job-smoke",
        metadata={"system_smoke": True},
    )

    # 2. Seed an active job protecting `active_protected_out`, `exec-active`, and `active_job["id"]`
    active_job = repo.create(
        "jobs",
        "owner",
        {
            "state": "running",
            "execution_id": "exec-active",
            "asset_ids": [active_protected_out["id"]],
        },
    )

    # 3. Seed thumbnail caches (Studio + Native)
    studio_thumb = data_dir / "asset-thumb-cache" / f"{old_unfav_1['id']}-v1.webp"
    studio_thumb.parent.mkdir(parents=True, exist_ok=True)
    studio_thumb.write_bytes(b"WEBP" + b"x" * 200)

    owner_hash = hashlib.sha256(b"owner").hexdigest()[:20]
    native_thumb = data_dir / "native-thumb-cache" / owner_hash / "drivefile-v1.webp"
    native_thumb.parent.mkdir(parents=True, exist_ok=True)
    native_thumb.write_bytes(b"WEBP" + b"y" * 300)

    # 4. Seed gpu-results (one terminal reclaimable, one active protected)
    term_res = data_dir / "gpu-results" / "owner" / "job-done-1" / "metadata.json"
    term_res.parent.mkdir(parents=True, exist_ok=True)
    term_res.write_bytes(b'{"done": true}')

    act_res = data_dir / "gpu-results" / "owner" / active_job["id"] / "metadata.json"
    act_res.parent.mkdir(parents=True, exist_ok=True)
    act_res.write_bytes(b'{"running": true}')

    # 5. Seed orphans, stale/fresh .partial, terminal/active artifacts, and stale/active model-scratch
    orphan_file = data_dir / "assets" / "owner" / "default" / "orphan-stray.png"
    orphan_file.parent.mkdir(parents=True, exist_ok=True)
    orphan_file.write_bytes(b"ORPHAN" * 40)

    stale_partial = data_dir / "assets" / "owner" / "default" / "old-upload.png.partial"
    stale_partial.write_bytes(b"PARTIAL" * 20)
    old_mtime = time.time() - 3600
    os.utime(stale_partial, (old_mtime, old_mtime))

    fresh_partial = data_dir / "assets" / "owner" / "default" / "live-upload.png.partial"
    fresh_partial.write_bytes(b"FRESH" * 20)

    artifacts_dir = data_dir / "assets" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    lock_file = artifacts_dir / ".artifact.lock"
    lock_file.write_bytes(b"")

    term_key = "a" * 32
    (artifacts_dir / f"{term_key}.json").write_text(json.dumps({"owner_id": "owner", "execution_id": "exec-done"}))
    (artifacts_dir / f"{term_key}.data").write_bytes(b"D" * 512)

    act_key = "b" * 32
    (artifacts_dir / f"{act_key}.json").write_text(json.dumps({"owner_id": "owner", "execution_id": "exec-active"}))
    (artifacts_dir / f"{act_key}.data").write_bytes(b"A" * 512)

    active_dl = repo.create("model_downloads", "owner", {"state": "downloading", "model_id": "m1"})
    active_scratch = model_library.transfer_directory(active_dl["id"])
    active_scratch.mkdir(parents=True, exist_ok=True)
    (active_scratch / "part.bin").write_bytes(b"S" * 100)
    os.utime(active_scratch, (old_mtime, old_mtime))

    stale_scratch = data_dir / "model-scratch" / ("transfer-" + "c" * 64)
    stale_scratch.mkdir(parents=True, exist_ok=True)
    (stale_scratch / "dead.bin").write_bytes(b"Z" * 400)
    os.utime(stale_scratch, (old_mtime, old_mtime))

    # --- Overview check ---
    r_ov = client.get("/api/gpu/storage/local", headers=headers)
    assert r_ov.status_code == 200, r_ov.text
    ov = r_ov.json()["data"]
    cats = {c["key"]: c for c in ov["categories"]}
    assert ov["disk"]["total_bytes"] > 0
    assert ov["database"]["supported"] is True
    assert ov["database"]["dialect"] == "sqlite"
    assert cats["outputs_favorite"]["count"] == 1
    assert cats["outputs_unfavorited"]["count"] == 4
    assert cats["reference_uploads"]["count"] == 1
    assert cats["diagnostics"]["count"] == 2  # diag_asset + term_res (active job's gpu-results excluded)
    assert cats["thumb_cache"]["count"] == 2
    assert cats["temp_and_orphans"]["count"] >= 5  # orphan + stale_partial + 2 term artifact files + stale_scratch
    assert ov["protected_asset_count"] == 1
    assert "projects" not in ov

    # --- Non-admin cannot preview or execute cleanup ---
    r_forbid = client.post(
        "/api/gpu/storage/local/cleanup/preview",
        json={"action": "thumb_cache"},
        headers=user_headers,
    )
    assert r_forbid.status_code == 403

    # --- Confirmed=true required for cleanup ---
    r_unconf = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "thumb_cache"},
        headers=headers,
    )
    assert r_unconf.status_code == 422

    # --- Cleanup 1: thumb_cache ---
    p_thumb = client.post("/api/gpu/storage/local/cleanup/preview", json={"action": "thumb_cache"}, headers=headers)
    assert p_thumb.status_code == 200
    assert p_thumb.json()["data"]["item_count"] == 2

    c_thumb = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "thumb_cache", "confirmed": True},
        headers=headers,
    )
    assert c_thumb.status_code == 200
    assert c_thumb.json()["data"]["deleted_count"] == 2
    assert not studio_thumb.exists()
    assert not native_thumb.exists()

    # --- Cleanup 2: temp_and_orphans (preserves active artifacts, fresh partial, lock, active scratch) ---
    c_temp = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "temp_and_orphans", "confirmed": True},
        headers=headers,
    )
    assert c_temp.status_code == 200, c_temp.text
    assert not orphan_file.exists()
    assert not stale_partial.exists()
    assert not (artifacts_dir / f"{term_key}.data").exists()
    assert not (artifacts_dir / f"{term_key}.json").exists()
    assert not stale_scratch.exists()
    # Protected files must remain untouched!
    assert fresh_partial.exists()
    assert lock_file.exists()
    assert (artifacts_dir / f"{act_key}.data").exists()
    assert (artifacts_dir / f"{act_key}.json").exists()
    assert active_scratch.exists()

    # --- Cleanup 3: diagnostics (preserves active job's gpu-results) ---
    c_diag = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "diagnostics", "confirmed": True},
        headers=headers,
    )
    assert c_diag.status_code == 200
    assert store.get("assets", diag_asset["id"], "owner") is None
    assert not term_res.exists()
    assert act_res.exists()

    # --- Cleanup 4: unfavorited_outputs older than 30 days ---
    p_unfav = client.post(
        "/api/gpu/storage/local/cleanup/preview",
        json={"action": "unfavorited_outputs", "older_than_days": 30},
        headers=headers,
    )
    assert p_unfav.status_code == 200, p_unfav.text
    pv = p_unfav.json()["data"]
    assert pv["item_count"] == 2  # old_unfav_1 + old_unfav_2; fav, recent, ref, and active_protected skipped!
    assert pv["protected_skipped_count"] == 1

    c_unfav = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "unfavorited_outputs", "older_than_days": 30, "confirmed": True},
        headers=headers,
    )
    assert c_unfav.status_code == 200, c_unfav.text
    assert c_unfav.json()["data"]["deleted_count"] == 2
    assert store.get("assets", old_unfav_1["id"], "owner") is None
    assert store.get("assets", old_unfav_2["id"], "owner") is None
    assert not asset_path(old_unfav_1).exists()
    # Strictly preserved assets
    assert store.get("assets", fav_out["id"], "owner") is not None
    assert store.get("assets", recent_unfav["id"], "owner") is not None
    assert store.get("assets", active_protected_out["id"], "owner") is not None
    assert store.get("assets", ref_upload["id"], "owner") is not None


def test_local_storage_sqlite_vacuum_and_consistent_snapshot(file_db_client, tmp_path):
    client, store, _data_dir, headers, user_headers = file_db_client

    # Create a durable setting and inflate then delete bulky settings rows to produce real SQLite freelist pages.
    durable = store.create("settings", "owner", {"title": "快照测试记录"}, record_id="snapshot-sentinel")
    bulk_ids = []
    for i in range(40):
        row = store.create("settings", "owner", {"kind": "bloat", "blob": "X" * 8192}, record_id=f"bloat-{i}")
        bulk_ids.append(row["id"])
    for rid in bulk_ids:
        store.delete("settings", rid, "owner")

    ov_before = client.get("/api/gpu/storage/local", headers=headers).json()["data"]
    assert ov_before["database"]["supported"] is True
    assert ov_before["database"]["reclaimable_bytes"] > 0

    # Non-admin blocked from VACUUM and snapshot
    assert client.post("/api/gpu/storage/local/vacuum", json={"confirmed": True}, headers=user_headers).status_code == 403
    assert client.post("/api/gpu/storage/local/snapshot", headers=user_headers).status_code == 403

    # Confirmed required for VACUUM
    assert client.post("/api/gpu/storage/local/vacuum", json={}, headers=headers).status_code == 422

    # Run VACUUM and verify disk space reclaimed & data intact
    r_vac = client.post("/api/gpu/storage/local/vacuum", json={"confirmed": True}, headers=headers)
    assert r_vac.status_code == 200, r_vac.text
    vac_data = r_vac.json()["data"]
    assert vac_data["freed_bytes"] > 0
    assert vac_data["after_bytes"] < vac_data["before_bytes"]
    assert vac_data["reclaimable_bytes_after"] == 0
    assert store.get("settings", durable["id"], "owner")["title"] == "快照测试记录"

    # Request and download consistent SQLite snapshot
    r_snap_ticket = client.post("/api/gpu/storage/local/snapshot", headers=headers)
    assert r_snap_ticket.status_code == 200, r_snap_ticket.text
    snap_ticket = r_snap_ticket.json()["data"]
    assert snap_ticket["filename"].endswith(".db")
    assert ".env" in snap_ticket["notice"]

    r_snap = client.get(snap_ticket["download_url"], headers={**headers, "Accept-Encoding": "gzip"})
    assert r_snap.status_code == 200, r_snap.text
    assert r_snap.headers["content-type"] == "application/x-sqlite3"
    assert "content-encoding" not in r_snap.headers
    assert int(r_snap.headers["content-length"]) == len(r_snap.content)
    assert r_snap.content[:16] == b"SQLite format 3\x00"

    # Verify the downloaded snapshot opens cleanly, passes integrity_check, and contains our project!
    snap_file = tmp_path / "downloaded-snapshot.db"
    snap_file.write_bytes(r_snap.content)
    with sqlite3.connect(str(snap_file)) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        rows = conn.execute("SELECT id, data FROM settings WHERE id = ?", (durable["id"],)).fetchall()
        assert len(rows) == 1
        assert json.loads(rows[0][1])["title"] == "快照测试记录"


def test_local_storage_skips_model_scratch_when_transfer_lock_is_held(file_db_client):
    client, _store, data_dir, headers, _user_headers = file_db_client
    stale_scratch = data_dir / "model-scratch" / ("transfer-" + "d" * 64)
    stale_scratch.mkdir(parents=True, exist_ok=True)
    (stale_scratch / "part.bin").write_bytes(b"B" * 256)
    old_mtime = time.time() - 3600
    os.utime(stale_scratch, (old_mtime, old_mtime))

    with model_library.transfer_lock() as acquired:
        assert acquired is True
        r = client.post(
            "/api/gpu/storage/local/cleanup",
            json={"action": "temp_and_orphans", "confirmed": True},
            headers=headers,
        )
        assert r.status_code == 200, r.text
        data = r.json()["data"]
        assert data["skipped_count"] >= 1
        assert any("model-scratch" in reason for reason in data["skipped_reasons"])
        assert stale_scratch.exists()


def test_local_storage_memory_sqlite_reports_unsupported_for_vacuum_and_snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-mem")
    mem_store = Store("sqlite:///:memory:")
    app.state.store = mem_store
    app.state.repo = Repository(mem_store)
    token, _ = issue_studio_session(mem_store)
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        r_ov = client.get("/api/gpu/storage/local", headers=headers)
        assert r_ov.status_code == 200
        assert r_ov.json()["data"]["database"]["supported"] is False

        r_vac = client.post("/api/gpu/storage/local/vacuum", json={"confirmed": True}, headers=headers)
        assert r_vac.status_code == 409
        assert r_vac.json()["error"]["code"] == "SQLITE_ONLY"

        r_snap = client.post("/api/gpu/storage/local/snapshot", headers=headers)
        assert r_snap.status_code == 409
        assert r_snap.json()["error"]["code"] == "SQLITE_ONLY"
    mem_store.engine.dispose()


def test_orphan_cleanup_protects_concurrent_upload_and_committed_artifact(file_db_client, monkeypatch):
    from app import local_storage

    client, store, data_dir, headers, _user_headers = file_db_client
    png_raw = _make_png_with_workflow_and_color()

    # Seed a true stray orphan file.
    stray = data_dir / "assets" / "owner" / "default" / "true-orphan.png"
    stray.parent.mkdir(parents=True, exist_ok=True)
    stray.write_bytes(b"ORPHAN" * 16)

    # Seed a committed artifact asset stored under assets/artifacts/<id>.data (terminal execution).
    artifacts_dir = data_dir / "assets" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    committed_aid = "f" * 32
    (artifacts_dir / f"{committed_aid}.json").write_text(
        json.dumps({"owner_id": "owner", "execution_id": "exec-finished"})
    )
    (artifacts_dir / f"{committed_aid}.data").write_bytes(png_raw)
    committed_asset = store.create(
        "assets",
        "owner",
        {
            "filename": "committed.png",
            "mime": "image/png",
            "storage_key": f"artifacts/{committed_aid}.data",
            "size": len(png_raw),
            "favorite": False,
            "source_job_id": "job-done",
        },
        record_id=committed_aid,
    )

    # Simulate a normal upload occurring right between DB snapshot and disk scan.
    uploaded_holder: list[dict] = []
    orig_iter = local_storage._iter_regular_files

    def racing_iter(root):
        if not uploaded_holder and root == (data_dir / "assets" / "owner").resolve():
            uploaded_holder.append(save_asset(store, "owner", None, png_raw, "concurrent-ref.png"))
        return orig_iter(root)

    monkeypatch.setattr(local_storage, "_iter_regular_files", racing_iter)

    res = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "temp_and_orphans", "confirmed": True},
        headers=headers,
    )
    assert res.status_code == 200, res.text
    assert len(uploaded_holder) == 1
    concurrent_asset = uploaded_holder[0]

    # Concurrent upload and committed artifact must BOTH remain intact on disk and in DB.
    assert store.get("assets", concurrent_asset["id"], "owner") is not None
    assert asset_path(concurrent_asset).is_file()
    assert store.get("assets", committed_asset["id"], "owner") is not None
    assert (artifacts_dir / f"{committed_aid}.data").is_file()
    # True stray orphan is still cleaned up.
    assert not stray.exists()


def test_unfavorited_cleanup_protects_uploading_job_outputs_via_source_job_id(file_db_client):
    client, store, _data_dir, headers, _user_headers = file_db_client
    repo = Repository(store)
    png_raw = _make_png_with_workflow_and_color()

    uploading_job = repo.create(
        "jobs",
        "owner",
        {
            "state": "uploading",
            "execution_id": "exec-uploading-1",
            "output_asset_ids": [],
        },
    )
    in_flight_out = save_asset(
        store,
        "owner",
        None,
        png_raw,
        "in-flight.png",
        source_job_id=uploading_job["id"],
    )

    p_res = client.post(
        "/api/gpu/storage/local/cleanup/preview",
        json={"action": "unfavorited_outputs", "older_than_days": 0},
        headers=headers,
    )
    assert p_res.status_code == 200, p_res.text
    assert p_res.json()["data"]["item_count"] == 0
    assert p_res.json()["data"]["protected_skipped_count"] == 1

    c_res = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "unfavorited_outputs", "older_than_days": 0, "confirmed": True},
        headers=headers,
    )
    assert c_res.status_code == 200, c_res.text
    assert c_res.json()["data"]["deleted_count"] == 0
    assert store.get("assets", in_flight_out["id"], "owner") is not None
    assert asset_path(in_flight_out).is_file()


def test_local_storage_reverse_thumbs_scan_preview_and_cleanup_keeps_job_prompt(file_db_client):
    client, store, _data_dir, headers, _user_headers = file_db_client
    from app.gpu.repository import Repository
    from app.reverse_stage import job_thumbnail_path

    repo = Repository(store)
    job = repo.create(
        "jobs",
        "owner",
        {
            "state": "completed",
            "job_kind": "image_reverse",
            "provider": "mock",
            "workflow_key": "tool/image-reverse",
            "reverse_request": {
                "model_key": "wd14-swinv2-v3",
                "model_label": "WD14 SwinV2 v3",
                "output_style": "danbooru_tags",
                "source_summary": {
                    "source_kind": "upload",
                    "orig_width": 640,
                    "orig_height": 480,
                    "retained": False,
                    "has_thumbnail": True,
                },
            },
            "reverse_result": {
                "prompt_text": "1girl, landscape, sunrise",
                "format": "tags",
            },
        },
    )
    thumb_fp = job_thumbnail_path("owner", job["id"])
    thumb_fp.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    thumb_fp.write_bytes(b"RIFF" + b"0" * 2048)

    ov = client.get("/api/gpu/storage/local", headers=headers).json()["data"]
    cats = {c["key"]: c for c in ov["categories"]}
    assert "reverse_thumbs" in cats
    assert cats["reverse_thumbs"]["count"] == 1
    assert cats["reverse_thumbs"]["bytes"] == 2052
    assert cats["reverse_thumbs"]["cleanable"] is True
    assert ov["safe_reclaimable_bytes"] >= 2052

    prev = client.post(
        "/api/gpu/storage/local/cleanup/preview",
        json={"action": "reverse_thumbs"},
        headers=headers,
    ).json()["data"]
    assert prev["item_count"] == 1
    assert prev["reclaimable_bytes"] == 2052
    assert any("保留反推提示词文本" in w for w in prev["warnings"])

    res = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "reverse_thumbs", "confirmed": True},
        headers=headers,
    ).json()["data"]
    assert res["deleted_count"] == 1
    assert res["freed_bytes"] == 2052
    assert not thumb_fp.exists()

    # Thumbnail endpoint now returns 404 with private, no-store, while job & prompt remain intact.
    thumb_resp = client.get(f"/api/gpu/reverse/jobs/{job['id']}/thumbnail", headers=headers)
    assert thumb_resp.status_code == 404
    assert "no-store" in thumb_resp.headers.get("cache-control", "")

    job_resp = client.get(f"/api/gpu/jobs/{job['id']}", headers=headers).json()["data"]
    assert job_resp["reverse_result"]["prompt_text"] == "1girl, landscape, sunrise"
    assert job_resp["reverse_request"]["source_summary"]["has_thumbnail"] is False


def test_local_storage_reclaims_e2ee_bin_staging_and_protects_active(file_db_client):
    client, store, data_dir, headers, _user_headers = file_db_client
    repo = Repository(store)
    repo.create(
        "jobs",
        "owner",
        {"state": "running", "execution_id": "exec-e2ee-active"},
    )

    artifacts_dir = data_dir / "assets" / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Inactive E2EE staging pair (.e2ee.json + .e2ee.bin + .e2ee.tmp)
    dead_key = "d" * 32
    (artifacts_dir / f"{dead_key}.e2ee.json").write_text(
        json.dumps({"owner_id": "owner", "execution_id": "exec-e2ee-failed"})
    )
    (artifacts_dir / f"{dead_key}.e2ee.bin").write_bytes(b"C" * 4096)
    (artifacts_dir / f"{dead_key}.e2ee.tmp").write_bytes(b"T" * 128)

    # Orphaned .e2ee.bin whose .e2ee.json was already deleted, paired with inactive .json
    orphan_key = "e" * 32
    (artifacts_dir / f"{orphan_key}.json").write_text(
        json.dumps({"owner_id": "owner", "execution_id": "exec-e2ee-old"})
    )
    (artifacts_dir / f"{orphan_key}.e2ee.bin").write_bytes(b"O" * 2048)

    # Active E2EE staging pair must stay untouched
    active_key = "f" * 32
    (artifacts_dir / f"{active_key}.e2ee.json").write_text(
        json.dumps({"owner_id": "owner", "execution_id": "exec-e2ee-active"})
    )
    (artifacts_dir / f"{active_key}.e2ee.bin").write_bytes(b"A" * 1024)

    prev = client.post(
        "/api/gpu/storage/local/cleanup/preview",
        json={"action": "temp_and_orphans"},
        headers=headers,
    ).json()["data"]
    assert prev["item_count"] >= 5
    assert prev["reclaimable_bytes"] >= 4096 + 128 + 2048

    res = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "temp_and_orphans", "confirmed": True},
        headers=headers,
    ).json()["data"]
    assert res["deleted_count"] >= 5
    assert not (artifacts_dir / f"{dead_key}.e2ee.bin").exists()
    assert not (artifacts_dir / f"{dead_key}.e2ee.json").exists()
    assert not (artifacts_dir / f"{dead_key}.e2ee.tmp").exists()
    assert not (artifacts_dir / f"{orphan_key}.e2ee.bin").exists()
    assert not (artifacts_dir / f"{orphan_key}.json").exists()
    assert (artifacts_dir / f"{active_key}.e2ee.bin").exists()
    assert (artifacts_dir / f"{active_key}.e2ee.json").exists()


def test_local_storage_counts_native_thumbs_pinned_and_protects_from_thumb_cache_cleanup(file_db_client):
    from app.storage import write_native_pinned_thumb_from_bytes

    client, _store, data_dir, headers, _user_headers = file_db_client
    png_raw = _make_png_with_workflow_and_color()

    pinned = write_native_pinned_thumb_from_bytes("owner", "offloaded-file-1", png_raw)
    assert pinned.is_file()
    pinned_size = pinned.stat().st_size
    assert pinned_size > 0

    # Seed a normal native-thumb-cache file to confirm thumb_cache cleans regular cache without touching pinned
    owner_hash = hashlib.sha256(b"owner").hexdigest()[:20]
    cache_dir = data_dir / "native-thumb-cache" / owner_hash
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "cached.webp"
    cache_file.write_bytes(b"W" * 512)

    ov = client.get("/api/gpu/storage/local", headers=headers).json()["data"]
    assert ov["pinned_thumb_bytes"] >= pinned_size

    res = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "thumb_cache", "confirmed": True},
        headers=headers,
    ).json()["data"]
    assert res["deleted_count"] >= 1
    assert not cache_file.exists()
    assert pinned.is_file()
    assert res["overview"]["pinned_thumb_bytes"] >= pinned_size


def test_local_storage_protects_active_drive_encryption_staging_and_reclaims_terminal_orphans(file_db_client, monkeypatch):
    """Commit 4c: temp_and_orphans protects queued/running/paused migration staging and vault, reclaims terminal/orphan staging."""
    from app import local_storage
    from app.db import DriveEncryptionJobRow, utcnow

    client, store, data_dir, headers, _user_headers = file_db_client
    now = utcnow()
    old_mtime = time.time() - 3600

    # Seed jobs across active (queued/running/paused) and terminal (completed/cancelled/failed) states
    states = {
        "mjob_queued": "queued",
        "mjob_running": "running",
        "mjob_paused": "paused",
        "mjob_completed": "completed",
        "mjob_cancelled": "cancelled",
        "mjob_failed_reclaim": "failed",
        "mjob_failed_race": "failed",
    }
    with store.Session.begin() as session:
        for idx, (jid, st_val) in enumerate(states.items()):
            session.add(
                DriveEncryptionJobRow(
                    id=jid,
                    owner_id="owner",
                    account_id="acc-1",
                    subdir="native-comfy",
                    direction="encrypt",
                    preview_id=f"mprev_{idx}",
                    idempotency_key=f"idem_{idx}",
                    policy_version=1,
                    target_key_id="a" * 32,
                    state=st_val,
                    created_at=now,
                    updated_at=now,
                )
            )

    staging_root = data_dir / "drive-encryption-staging"
    scope_shared = staging_root / ("a" * 24)
    scope_orphan_only = staging_root / ("b" * 24)

    def _seed_stage(scope_dir, job_id: str, *, payload: bytes = b"X" * 512, age_old: bool = True):
        item_dir = scope_dir / job_id / "mitm_1"
        item_dir.mkdir(parents=True, exist_ok=True)
        f = item_dir / "staged.cgsenc"
        f.write_bytes(payload)
        if age_old:
            os.utime(f, (old_mtime, old_mtime))
            os.utime(item_dir, (old_mtime, old_mtime))
            os.utime(scope_dir / job_id, (old_mtime, old_mtime))
        return scope_dir / job_id

    d_queued = _seed_stage(scope_shared, "mjob_queued")
    d_running = _seed_stage(scope_shared, "mjob_running")
    d_paused = _seed_stage(scope_shared, "mjob_paused")
    d_completed = _seed_stage(scope_shared, "mjob_completed")
    d_cancelled = _seed_stage(scope_shared, "mjob_cancelled")
    d_failed_reclaim = _seed_stage(scope_shared, "mjob_failed_reclaim")
    d_failed_race = _seed_stage(scope_shared, "mjob_failed_race")
    d_orphan_stale = _seed_stage(scope_orphan_only, "mjob_unknown_orphan_old")
    d_orphan_fresh = _seed_stage(scope_shared, "mjob_unknown_orphan_fresh", age_old=False)

    # Vault file must NEVER be touched by local storage cleanup
    vault_file = data_dir / "vault" / ("a" * 64) / "drive-vault.json"
    vault_file.parent.mkdir(parents=True, exist_ok=True)
    vault_file.write_text('{"version": 1}', encoding="utf-8")

    # Preview lists only terminal + stale orphan dirs
    prev = client.post(
        "/api/gpu/storage/local/cleanup/preview",
        json={"action": "temp_and_orphans"},
        headers=headers,
    ).json()["data"]
    assert prev["item_count"] == 5  # completed, cancelled, failed_reclaim, failed_race, orphan_stale
    assert prev["reclaimable_bytes"] == 5 * 512
    assert any(s.get("kind") == "drive_encryption_staging" for s in prev["samples"])

    # Simulate race: mjob_failed_race transitions back to queued (retry-failed) right before deletion!
    orig_scan = local_storage._scan_temp_and_orphans
    raced = {"done": False}

    def _racing_scan(*args, **kwargs):
        res = orig_scan(*args, **kwargs)
        if not raced["done"]:
            raced["done"] = True
            with store.Session.begin() as session:
                row = session.get(DriveEncryptionJobRow, "mjob_failed_race")
                assert row is not None
                row.state = "queued"
        return res

    monkeypatch.setattr(local_storage, "_scan_temp_and_orphans", _racing_scan)

    res = client.post(
        "/api/gpu/storage/local/cleanup",
        json={"action": "temp_and_orphans", "confirmed": True},
        headers=headers,
    ).json()["data"]
    assert res["deleted_count"] == 4
    assert res["freed_bytes"] == 4 * 512
    assert res["skipped_count"] >= 1

    # Reclaimed terminal/stale orphan staging dirs deleted; empty orphan scope dir pruned
    assert not d_completed.exists()
    assert not d_cancelled.exists()
    assert not d_failed_reclaim.exists()
    assert not d_orphan_stale.exists()
    assert not scope_orphan_only.exists()

    # Protected active (queued/running/paused), raced retry-failed, fresh orphan, shared scope & vault untouched!
    assert d_queued.exists()
    assert d_running.exists()
    assert d_paused.exists()
    assert d_failed_race.exists()
    assert d_orphan_fresh.exists()
    assert scope_shared.exists()
    assert vault_file.is_file()


@pytest.mark.parametrize("swap", ["root", "root_after_scan", "scope_after_scan"])
def test_drive_migration_cleanup_never_follows_staging_links(file_db_client, monkeypatch, swap):
    from app import local_storage

    _, store, data_dir, _, _ = file_db_client
    root = data_dir / "drive-encryption-staging"
    scope = "a" * 24
    other = data_dir / "other-data"

    def seed(base):
        job = base / scope / "mjob_orphan"
        job.mkdir(parents=True)
        file = job / "unrelated.txt"
        file.write_text("preserve me")
        old = time.time() - 3600
        for path in (file, job):
            os.utime(path, (old, old))
        return file

    protected = seed(other)
    if swap == "root":
        root.symlink_to(other, target_is_directory=True)
    else:
        seed(root)
        original_scan = local_storage._scan_temp_and_orphans

        def scan_then_replace(*args, **kwargs):
            result = original_scan(*args, **kwargs)
            if result["drive_enc_staging_orphan_dirs"]:
                path, dest = (root, other) if swap == "root_after_scan" else (root / scope, other / scope)
                path.rename(data_dir / "moved")
                path.symlink_to(dest, target_is_directory=True)
            return result

        monkeypatch.setattr(local_storage, "_scan_temp_and_orphans", scan_then_replace)

    result = local_storage.execute_local_storage_cleanup(store, "owner", action="temp_and_orphans")
    assert protected.read_text() == "preserve me"
    assert result["deleted_count"] == 0
    assert result["skipped_count"] == int(swap != "root")
