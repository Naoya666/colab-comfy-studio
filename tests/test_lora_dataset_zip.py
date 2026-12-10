"""Stage 1.2 tests for resumable chunked ZIP import, anti-Zip-Bomb guardrails,
worker/watchdog lifecycle, local storage orphan safety, and standard Fizgig/Kohya ZIP export."""

from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import threading
import time
import tomllib
import zipfile
from pathlib import Path

import httpx
import pytest
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu.dataset_service import (
    DatasetService,
    process_next_zip_import,
    reclaim_stale_zip_imports,
)
from app.gpu.dataset_zip import (
    ZIP_MAX_UNCOMPRESSED_BYTES,
    export_slot_tracker,
    inspect_zip_archive_entries,
    render_fizgig_dataset_toml,
    zip_import_dir,
    zip_import_part_path,
)
from app.gpu.drive import FOLDER_MIME, DriveStorage
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.gpu.train_repository import TrainRepository
from app.local_storage import execute_local_storage_cleanup, get_local_storage_overview
from app.main import app
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from tests.studio_auth import issue_test_studio_session


def _make_png(
    size: tuple[int, int] = (512, 512),
    *,
    color: tuple[int, int, int] = (80, 120, 200),
    png_text: dict[str, str] | None = None,
) -> bytes:
    img = Image.new("RGB", size, color)
    buf = io.BytesIO()
    pnginfo = None
    if png_text:
        pnginfo = PngImagePlugin.PngInfo()
        for k, v in png_text.items():
            pnginfo.add_text(k, v)
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _make_webp(size: tuple[int, int] = (512, 512), *, animated: bool = False) -> bytes:
    f1 = Image.new("RGB", size, (180, 90, 40))
    buf = io.BytesIO()
    if animated:
        f2 = Image.new("RGB", size, (40, 180, 90))
        f1.save(buf, format="WEBP", save_all=True, append_images=[f2], duration=80, loop=0)
    else:
        f1.save(buf, format="WEBP")
    return buf.getvalue()


def _build_zip_bytes(entries: list[tuple[str | zipfile.ZipInfo, bytes]], *, compress: int = zipfile.ZIP_DEFLATED) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=compress) as zf:
        for name_or_info, payload in entries:
            if isinstance(name_or_info, zipfile.ZipInfo):
                zf.writestr(name_or_info, payload)
            else:
                zf.writestr(name_or_info, payload)
    return buf.getvalue()


def _upload_zip_via_api(
    client: TestClient,
    headers: dict[str, str],
    dataset_id: str,
    zip_bytes: bytes,
    *,
    filename: str = "dataset.zip",
    chunk_size: int = 2048,
    idem_key: str = "zip-test-key-1",
    inherit_prompt: bool = False,
) -> dict:
    init_resp = client.post(
        f"/api/gpu/train/datasets/{dataset_id}/import/zip/init",
        headers={**headers, "Idempotency-Key": idem_key},
        json={
            "filename": filename,
            "total_bytes": len(zip_bytes),
            "chunk_size_bytes": min(chunk_size, len(zip_bytes)),
            "inherit_prompt": inherit_prompt,
        },
    )
    assert init_resp.status_code == 200, init_resp.text
    job = init_resp.json()["data"]
    import_id = job["id"]
    csize = job["chunk_size_bytes"]
    for idx in range(job["expected_chunk_count"]):
        offset = idx * csize
        part = zip_bytes[offset : offset + csize]
        sha = hashlib.sha256(part).hexdigest()
        put_resp = client.put(
            f"/api/gpu/train/datasets/{dataset_id}/import/zip/{import_id}/chunks/{idx}",
            params={"offset": offset, "size": len(part), "chunk_sha256": sha},
            headers={**headers, "Content-Type": "application/octet-stream"},
            content=part,
        )
        assert put_resp.status_code == 200, put_resp.text
    comp_resp = client.post(
        f"/api/gpu/train/datasets/{dataset_id}/import/zip/{import_id}/complete",
        headers=headers,
    )
    assert comp_resp.status_code == 200, comp_resp.text
    return comp_resp.json()["data"]


@pytest.fixture()
def zip_client(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "studio_password", "secret-pass")
    monkeypatch.setattr(settings, "session_secret", "unit-test-secret-0123456789abcdef")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_dataset_max_images", 500)
    monkeypatch.setattr(settings, "lora_dataset_max_zip_mb", 2048)
    monkeypatch.setattr(settings, "lora_dataset_upload_chunk_mb", 64)
    monkeypatch.setattr(settings, "lora_dataset_max_export_mb", 4096)
    monkeypatch.setattr(settings, "lora_dataset_export_max_concurrency", 2)
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")
    db_file = tmp_path / "studio.db"
    st = Store(f"sqlite:///{db_file}")
    app.state.store = st
    token = issue_test_studio_session(st, "studio-user", "admin")
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        yield client, headers, st


def test_chunked_zip_import_end_to_end_pairing_dedup_retry_and_cleanup(zip_client):
    client, headers, st = zip_client
    ds = client.post(
        "/api/gpu/train/datasets",
        headers=headers,
        json={"name": "ZIP 导入集", "target_arch": "anima", "trigger_word": "my_trig"},
    ).json()["data"]
    ds_id = ds["id"]

    png1 = _make_png((640, 640), color=(10, 20, 30))
    webp2 = _make_webp((512, 768))
    comfy_prompt = json.dumps({
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl, watercolor sunset"}},
        "2": {"class_type": "KSampler", "inputs": {"positive": ["1", 0]}},
    })
    png3 = _make_png((512, 512), color=(40, 120, 60), png_text={"prompt": comfy_prompt})
    png4 = _make_png((512, 512), color=(200, 100, 50))
    anim_webp = _make_webp((128, 128), animated=True)

    zip_bytes = _build_zip_bytes([
        ("photos/001.png", png1),
        ("photos/001.txt", "\ufeffmy_trig, 1girl, solo, blue sky".encode("utf-8")),
        ("photos/002.webp", webp2),
        ("photos/002.TXT", b"my_trig, landscape, mountain"),
        ("photos/dup_of_001.png", png1),  # duplicate SHA-256 -> deduped
        ("photos/003.png", png3),  # no txt -> inherit_prompt from PNG metadata
        ("photos/004.png", png4),
        ("photos/004.txt", b"x" * (16 * 1024 + 50)),  # > 16 KiB caption -> rejected, image still imported
        ("photos/anim.webp", anim_webp),  # animated -> rejected
        ("__MACOSX/photos/._001.png", b"mac resource fork"),
        ("photos/.DS_Store", b"finder junk"),
        ("README.md", b"ignore me"),
    ])

    # Missing Idempotency-Key rejected
    no_idem = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/init",
        headers=headers,
        json={"filename": "pack.zip", "total_bytes": len(zip_bytes), "chunk_size_bytes": 1500},
    )
    assert no_idem.status_code == 422

    # Init with Idempotency-Key + idempotent replay + conflict detection
    init1 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/init",
        headers={**headers, "Idempotency-Key": "idem-zip-01"},
        json={
            "filename": "pack.zip",
            "total_bytes": len(zip_bytes),
            "chunk_size_bytes": 1500,
            "inherit_prompt": True,
        },
    )
    assert init1.status_code == 200
    job = init1.json()["data"]
    import_id = job["id"]
    assert job["state"] == "uploading_chunks"
    assert job["expected_chunk_count"] >= 2

    replay = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/init",
        headers={**headers, "Idempotency-Key": "idem-zip-01"},
        json={
            "filename": "pack.zip",
            "total_bytes": len(zip_bytes),
            "chunk_size_bytes": 1500,
            "inherit_prompt": True,
        },
    )
    assert replay.status_code == 200
    assert replay.json()["data"]["id"] == import_id

    conflict = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/init",
        headers={**headers, "Idempotency-Key": "idem-zip-01"},
        json={"filename": "pack.zip", "total_bytes": len(zip_bytes) + 10, "chunk_size_bytes": 1500},
    )
    assert conflict.status_code == 409

    # Upload chunks: test bad SHA-256 first, then upload, then retry chunk 0 idempotently
    csize = job["chunk_size_bytes"]
    part0 = zip_bytes[:csize]
    bad_sha_resp = client.put(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/{import_id}/chunks/0",
        params={"offset": 0, "size": len(part0), "chunk_sha256": "0" * 64},
        headers={**headers, "Content-Type": "application/octet-stream"},
        content=part0,
    )
    assert bad_sha_resp.status_code == 400
    assert not zip_import_part_path(import_id, 0).exists()

    # Complete before all chunks uploaded -> 422 with missing_chunks
    early_complete = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/{import_id}/complete",
        headers=headers,
    )
    assert early_complete.status_code == 422
    assert 0 in early_complete.json()["error"]["detail"]["missing_chunks"]

    for idx in range(job["expected_chunk_count"]):
        offset = idx * csize
        part = zip_bytes[offset : offset + csize]
        sha = hashlib.sha256(part).hexdigest()
        r = client.put(
            f"/api/gpu/train/datasets/{ds_id}/import/zip/{import_id}/chunks/{idx}",
            params={"offset": offset, "size": len(part), "chunk_sha256": sha},
            headers={**headers, "Content-Type": "application/octet-stream"},
            content=part,
        )
        assert r.status_code == 200
        assert zip_import_part_path(import_id, idx).is_file()

    # Retry chunk 0 (breakpoint resume / idempotent overwrite)
    retry0 = client.put(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/{import_id}/chunks/0",
        params={"offset": 0, "size": len(part0), "chunk_sha256": hashlib.sha256(part0).hexdigest()},
        headers={**headers, "Content-Type": "application/octet-stream"},
        content=part0,
    )
    assert retry0.status_code == 200

    # Complete transitions to queued
    comp = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/{import_id}/complete",
        headers=headers,
    )
    assert comp.status_code == 200
    assert comp.json()["data"]["state"] == "queued"

    # Late chunk after complete MUST be rejected with 409 and leave no .tmp files
    late = client.put(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/{import_id}/chunks/0",
        params={"offset": 0, "size": len(part0), "chunk_sha256": hashlib.sha256(part0).hexdigest()},
        headers={**headers, "Content-Type": "application/octet-stream"},
        content=part0,
    )
    assert late.status_code == 409
    assert not list((zip_import_dir(import_id) / "chunks").glob("*.tmp"))

    # Worker claims and processes
    final = process_next_zip_import(st)
    assert final is not None
    assert final["id"] == import_id
    assert final["state"] == "completed"
    assert final["imported_count"] == 4
    assert final["deduped_count"] == 1
    assert final["skipped_count"] == 3  # __MACOSX + .DS_Store + README.md
    assert final["error_count"] == 2  # anim.webp + oversized 004.txt

    # Temp directory must be physically deleted in finally
    assert not zip_import_dir(import_id).exists()

    # Verify dataset items and paired captions via GET detail
    detail = client.get(f"/api/gpu/train/datasets/{ds_id}", headers=headers).json()["data"]
    assert detail["dataset"]["image_count"] == 4
    by_name = {it["filename"]: it for it in detail["items"]}
    assert by_name["001.png"]["caption"] == "my_trig, 1girl, solo, blue sky"
    assert by_name["001.png"]["caption_source"] == "zip_txt"
    assert by_name["002.webp"]["caption"] == "my_trig, landscape, mountain"
    assert by_name["003.png"]["caption"] == "1girl, watercolor sunset"
    assert by_name["003.png"]["caption_source"] == "png_metadata"
    assert by_name["004.png"]["caption"] == ""

    # GET import status endpoint reflects completed summary
    status_resp = client.get(f"/api/gpu/train/datasets/{ds_id}/imports/{import_id}", headers=headers)
    assert status_resp.status_code == 200
    assert status_resp.json()["data"]["state"] == "completed"


def test_zip_security_guardrails_path_traversal_symlink_and_zip_bomb(zip_client):
    client, headers, st = zip_client
    ds_id = client.post("/api/gpu/train/datasets", headers=headers, json={"name": "安全测试"}).json()["data"]["id"]

    # 1. Path traversal `../`
    traversal_zip = _build_zip_bytes([("../escape.png", _make_png())])
    job1 = _upload_zip_via_api(client, headers, ds_id, traversal_zip, idem_key="sec-traversal")
    res1 = process_next_zip_import(st)
    assert res1 is not None and res1["state"] == "failed"
    assert "ZIP_PATH_TRAVERSAL" in (res1.get("error_message") or "")
    assert not zip_import_dir(job1["id"]).exists()

    # 2. Absolute path
    abs_zip = _build_zip_bytes([("/etc/passwd", b"root:x:0:0")])
    job2 = _upload_zip_via_api(client, headers, ds_id, abs_zip, idem_key="sec-abs")
    res2 = process_next_zip_import(st)
    assert res2 is not None and res2["state"] == "failed"
    assert "ZIP_PATH_TRAVERSAL" in (res2.get("error_message") or "")
    assert not zip_import_dir(job2["id"]).exists()

    # 3. Symlink entry
    sym_info = zipfile.ZipInfo("link.png")
    sym_info.create_system = 3  # Unix
    sym_info.external_attr = (stat.S_IFLNK | 0o777) << 16
    sym_zip = _build_zip_bytes([(sym_info, b"/etc/hosts")])
    job3 = _upload_zip_via_api(client, headers, ds_id, sym_zip, idem_key="sec-symlink")
    res3 = process_next_zip_import(st)
    assert res3 is not None and res3["state"] == "failed"
    assert "ZIP_SYMLINK_REJECTED" in (res3.get("error_message") or "")
    assert not zip_import_dir(job3["id"]).exists()

    # 4. Too many entries (> 2000)
    many_entries = [(f"f_{i:04d}.txt", b"a") for i in range(2005)]
    many_zip = _build_zip_bytes(many_entries)
    job4 = _upload_zip_via_api(client, headers, ds_id, many_zip, idem_key="sec-many", chunk_size=65536)
    res4 = process_next_zip_import(st)
    assert res4 is not None and res4["state"] == "failed"
    assert "ZIP_BOMB_DETECTED" in (res4.get("error_message") or "")
    assert not zip_import_dir(job4["id"]).exists()

    # 5. Abnormal compression ratio (> 100x on > 1 MiB entry)
    bomb_payload = b"\x00" * (3 * 1024 * 1024)  # 3 MiB zeros compresses to ~3 KiB (~1000x ratio)
    bomb_zip = _build_zip_bytes([("zero.png", bomb_payload)], compress=zipfile.ZIP_DEFLATED)
    job5 = _upload_zip_via_api(client, headers, ds_id, bomb_zip, idem_key="sec-ratio", chunk_size=65536)
    res5 = process_next_zip_import(st)
    assert res5 is not None and res5["state"] == "failed"
    assert "ZIP_BOMB_DETECTED" in (res5.get("error_message") or "")
    assert not zip_import_dir(job5["id"]).exists()

    # 6. Declared uncompressed total > 4 GiB rejected up front
    class _FakeZipInfo:
        def __init__(self, filename: str, file_size: int, compress_size: int):
            self.filename = filename
            self.file_size = file_size
            self.compress_size = compress_size
            self.external_attr = 0

        def is_dir(self) -> bool:
            return False

    class _FakeZipFile:
        def infolist(self):
            return [_FakeZipInfo("big.png", ZIP_MAX_UNCOMPRESSED_BYTES + 1, ZIP_MAX_UNCOMPRESSED_BYTES)]

    with pytest.raises(APIError) as exc_info:
        inspect_zip_archive_entries(_FakeZipFile())  # type: ignore[arg-type]
    assert exc_info.value.code == "ZIP_BOMB_DETECTED"


def test_complete_and_chunk_write_mutual_exclusion_and_concurrency_limits(zip_client):
    client, headers, st = zip_client
    ds_id = client.post("/api/gpu/train/datasets", headers=headers, json={"name": "并发互斥测试"}).json()["data"]["id"]

    zip_bytes = _build_zip_bytes([("a.png", _make_png())])
    svc = DatasetService(st, "studio-user")
    job = svc.init_zip_import(
        ds_id,
        filename="race.zip",
        total_bytes=len(zip_bytes),
        chunk_size_bytes=len(zip_bytes),
        idempotency_key="race-1",
    )
    import_id = job["id"]

    # Second concurrent import for same user blocked (per-user max 1)
    with pytest.raises(APIError) as exc_user:
        svc.init_zip_import(
            ds_id,
            filename="race2.zip",
            total_bytes=len(zip_bytes),
            chunk_size_bytes=len(zip_bytes),
            idempotency_key="race-2",
        )
    assert exc_user.value.status == 409
    assert exc_user.value.code == "IMPORT_CONCURRENCY_LIMIT"

    # Global limit (2 across 2 users -> 3rd user blocked)
    svc_u2 = DatasetService(st, "user-2")
    ds2 = svc_u2.create_dataset(name="U2 DS")
    j2 = svc_u2.init_zip_import(
        ds2["id"],
        filename="u2.zip",
        total_bytes=len(zip_bytes),
        chunk_size_bytes=len(zip_bytes),
        idempotency_key="u2-1",
    )
    svc_u3 = DatasetService(st, "user-3")
    ds3 = svc_u3.create_dataset(name="U3 DS")
    with pytest.raises(APIError) as exc_global:
        svc_u3.init_zip_import(
            ds3["id"],
            filename="u3.zip",
            total_bytes=len(zip_bytes),
            chunk_size_bytes=len(zip_bytes),
            idempotency_key="u3-1",
        )
    assert exc_global.value.status == 409
    assert exc_global.value.code == "IMPORT_GLOBAL_CONCURRENCY_LIMIT"
    svc_u2.cancel_zip_import(ds2["id"], j2["id"])

    # Disk space budget (total * 1.5 + 1 GiB) check
    with pytest.raises(APIError) as exc_disk:
        svc_u3.init_zip_import(
            ds3["id"],
            filename="u3_disk.zip",
            total_bytes=len(zip_bytes),
            chunk_size_bytes=len(zip_bytes),
            idempotency_key="u3-disk",
            free_bytes_override=512 * 1024 * 1024,  # < 1 GiB
        )
    assert exc_disk.value.status == 507
    assert exc_disk.value.code == "INSUFFICIENT_DISK_SPACE"

    # Upload initial chunk 0 so complete can succeed
    sha = hashlib.sha256(zip_bytes).hexdigest()
    svc.upload_zip_chunk_bytes(ds_id, import_id, chunk_idx=0, offset=0, chunk_bytes=zip_bytes, chunk_sha256=sha)

    # Race `complete` against a concurrent retry of chunk 0 across threads
    results: dict[str, object] = {}
    barrier = threading.Barrier(2)

    def _run_complete():
        barrier.wait()
        try:
            results["complete"] = svc.complete_zip_import(ds_id, import_id)
        except APIError as e:
            results["complete_err"] = e

    def _run_chunk():
        barrier.wait()
        try:
            results["chunk"] = svc.upload_zip_chunk_bytes(
                ds_id, import_id, chunk_idx=0, offset=0, chunk_bytes=zip_bytes, chunk_sha256=sha
            )
        except APIError as e:
            results["chunk_err"] = e

    t1 = threading.Thread(target=_run_complete)
    t2 = threading.Thread(target=_run_chunk)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # Complete MUST succeed; chunk either succeeded strictly before complete OR failed with 409 after complete
    assert "complete" in results
    assert results["complete"]["state"] == "queued"  # type: ignore[index]
    if "chunk_err" in results:
        err = results["chunk_err"]
        assert isinstance(err, APIError)
        assert err.status == 409
    else:
        assert "chunk" in results
    # No lingering .tmp files
    assert not list((zip_import_dir(import_id) / "chunks").glob("*.tmp"))


def test_watchdog_reclaims_expired_uploads_and_crashed_worker_leases_safely(zip_client):
    client, headers, st = zip_client
    svc = DatasetService(st, "studio-user")
    ds_id = svc.create_dataset(name="Watchdog 测试")["id"]
    train_repo = TrainRepository(st)
    base_now = 1_700_000_000.0

    # Job 1: active uploading_chunks (not expired) -> MUST survive watchdog
    j_active = svc.init_zip_import(
        ds_id, filename="active.zip", total_bytes=1024, chunk_size_bytes=1024,
        idempotency_key="wd-active", now_epoch=base_now,
    )
    part_active = zip_import_part_path(j_active["id"], 0)
    part_active.write_bytes(b"a" * 1024)

    # Job 2: expired uploading_chunks (different user so concurrency allows both)
    svc2 = DatasetService(st, "user-2")
    ds2 = svc2.create_dataset(name="WD U2")["id"]
    j_expired = svc2.init_zip_import(
        ds2, filename="expired.zip", total_bytes=1024, chunk_size_bytes=1024,
        idempotency_key="wd-expired", now_epoch=base_now - 8000.0,
    )
    zip_import_part_path(j_expired["id"], 0).write_bytes(b"b" * 1024)

    # Run Scheduler.watchdog() at base_now
    sched = Scheduler(Repository(st), clock=lambda: base_now)
    wd_res = sched.watchdog()
    assert wd_res["recovered"] >= 1

    # Active job untouched; expired job marked expired & temp dir removed
    assert train_repo.get_import("studio-user", j_active["id"])["state"] == "uploading_chunks"  # type: ignore[index]
    assert part_active.is_file()
    assert train_repo.get_import("user-2", j_expired["id"])["state"] == "expired"  # type: ignore[index]
    assert not zip_import_dir(j_expired["id"]).exists()

    # Now create a claimed `processing` job whose worker crashed (lease_until expired)
    zip_bytes = _build_zip_bytes([("ok.png", _make_png())])
    j_crash = svc2.init_zip_import(
        ds2, filename="crash.zip", total_bytes=len(zip_bytes), chunk_size_bytes=len(zip_bytes),
        idempotency_key="wd-crash", now_epoch=base_now,
    )
    svc2.upload_zip_chunk_bytes(
        ds2, j_crash["id"], chunk_idx=0, offset=0, chunk_bytes=zip_bytes,
        chunk_sha256=hashlib.sha256(zip_bytes).hexdigest(), now_epoch=base_now,
    )
    svc2.complete_zip_import(ds2, j_crash["id"], now_epoch=base_now)
    claimed = train_repo.claim_next_queued_zip_import(lease_seconds=60.0, now_epoch=base_now)
    assert claimed is not None and claimed["id"] == j_crash["id"]

    # Before lease expires: watchdog does NOT reclaim processing job
    assert reclaim_stale_zip_imports(st, now_epoch=base_now + 30.0) == 0
    assert train_repo.get_import("user-2", j_crash["id"])["state"] == "processing"  # type: ignore[index]
    assert zip_import_dir(j_crash["id"]).exists()

    # After lease expires: watchdog marks failed and cleans up temp dir
    assert reclaim_stale_zip_imports(st, now_epoch=base_now + 90.0) == 1
    reaped = train_repo.get_import("user-2", j_crash["id"])
    assert reaped is not None and reaped["state"] == "failed"
    assert not zip_import_dir(j_crash["id"]).exists()

    # Local storage temp_and_orphans respects active job dir while cleaning stale orphan dirs
    orphan_dir = settings.data_dir / "train-import-tmp" / "tdimp_stale_orphan_999"
    (orphan_dir / "chunks").mkdir(parents=True, exist_ok=True)
    (orphan_dir / "chunks" / "0.part").write_bytes(b"orphan-bytes-123456")
    old_mtime = time.time() - 3600
    os.utime(orphan_dir, (old_mtime, old_mtime))

    overview = get_local_storage_overview(st, "studio-user")
    temp_cat = next(c for c in overview["categories"] if c["key"] == "temp_and_orphans")
    assert temp_cat["bytes"] >= len(b"orphan-bytes-123456")

    cleanup_res = execute_local_storage_cleanup(st, "studio-user", action="temp_and_orphans")
    assert cleanup_res["deleted_count"] >= 1
    assert not orphan_dir.exists()
    # Active uploading job dir MUST still exist!
    assert part_active.is_file()


def test_chunk_upload_body_limit_and_cancel_active_import(zip_client, monkeypatch):
    client, headers, st = zip_client
    monkeypatch.setattr(settings, "lora_dataset_upload_chunk_mb", 1)
    ds_id = client.post("/api/gpu/train/datasets", headers=headers, json={"name": "取消与体长测试"}).json()["data"]["id"]

    init_resp = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/init",
        headers={**headers, "Idempotency-Key": "cancel-1"},
        json={"filename": "big.zip", "total_bytes": 2 * 1024 * 1024, "chunk_size_bytes": 1024 * 1024},
    )
    assert init_resp.status_code == 200
    import_id = init_resp.json()["data"]["id"]

    # Oversized chunk (> 1 MiB + 1 MiB middleware guard -> 413)
    too_big = b"z" * (2 * 1024 * 1024 + 10)
    resp_big = client.put(
        f"/api/gpu/train/datasets/{ds_id}/import/zip/{import_id}/chunks/0",
        params={"offset": 0, "size": len(too_big), "chunk_sha256": hashlib.sha256(too_big).hexdigest()},
        headers={**headers, "Content-Type": "application/octet-stream"},
        content=too_big,
    )
    assert resp_big.status_code == 413

    # Cancel active uploading import removes temp dir immediately
    del_resp = client.delete(f"/api/gpu/train/datasets/{ds_id}/imports/{import_id}", headers=headers)
    assert del_resp.status_code == 200
    assert del_resp.json()["data"]["state"] == "cancelled"
    assert not zip_import_dir(import_id).exists()


def test_standard_zip_export_layout_drive_download_concurrency_and_disconnect_cleanup(zip_client):
    client, headers, st = zip_client
    ds_resp = client.post(
        "/api/gpu/train/datasets",
        headers=headers,
        json={"name": "Watercolor Style", "target_arch": "anima", "trigger_word": "wc_style", "keep_tokens": 1},
    )
    ds_id = ds_resp.json()["data"]["id"]

    # Upload 3 images (2 included, 1 excluded)
    png_a = _make_png((640, 640), color=(20, 40, 80))
    png_b = _make_png((768, 512), color=(90, 140, 50))
    png_c = _make_png((512, 512), color=(150, 60, 120))
    up = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/files",
        headers=headers,
        files=[
            ("files", ("a.png", png_a, "image/png")),
            ("files", ("b.png", png_b, "image/png")),
            ("files", ("c.png", png_c, "image/png")),
        ],
    ).json()["data"]
    items = up["items"]
    assert len(items) == 3

    # Edit captions and exclude item 3
    client.patch(
        f"/api/gpu/train/datasets/{ds_id}/items/{items[0]['id']}",
        headers=headers,
        json={"expected_version": items[0]["version"], "caption": "wc_style, girl in garden"},
    )
    client.patch(
        f"/api/gpu/train/datasets/{ds_id}/items/{items[1]['id']}",
        headers=headers,
        json={"expected_version": items[1]["version"], "caption": "wc_style, river bridge"},
    )
    client.patch(
        f"/api/gpu/train/datasets/{ds_id}/items/{items[2]['id']}",
        headers=headers,
        json={"expected_version": items[2]["version"], "caption": "excluded image", "included": False},
    )

    # 1. HTTP export endpoint (default: only included items)
    exp = client.post(f"/api/gpu/train/datasets/{ds_id}/export-zip", headers=headers)
    assert exp.status_code == 200
    assert exp.headers["content-type"] == "application/zip"
    assert "attachment;" in exp.headers["content-disposition"]
    assert exp.headers["cache-control"] == "private, no-store"

    with zipfile.ZipFile(io.BytesIO(exp.content), "r") as zf:
        names = sorted(zf.namelist())
        toml_names = [n for n in names if n.endswith("/dataset.toml")]
        assert len(toml_names) == 1
        slug = toml_names[0].split("/")[0]
        assert f"{slug}/dataset/0001.webp" in names
        assert f"{slug}/dataset/0001.txt" in names
        assert f"{slug}/dataset/0002.webp" in names
        assert f"{slug}/dataset/0002.txt" in names
        assert f"{slug}/dataset/0003.webp" not in names  # excluded omitted

        parsed = tomllib.loads(zf.read(toml_names[0]).decode("utf-8"))
        assert parsed["general"]["caption_extension"] == ".txt"
        assert parsed["general"]["enable_bucket"] is True
        assert parsed["general"]["bucket_no_upscale"] is True
        assert parsed["datasets"][0]["image_directory"] == "./dataset"
        assert zf.read(f"{slug}/dataset/0001.txt").decode("utf-8") == "wc_style, girl in garden"
        assert zf.read(f"{slug}/dataset/0002.txt").decode("utf-8") == "wc_style, river bridge"

    # Slot must be released after HTTP response finishes
    assert export_slot_tracker.snapshot()["active_total"] == 0

    # 2. Real Drive download path preserves exact original PNG bytes
    drive_files = {"drv_a": png_a, "drv_b": png_b}
    repo = Repository(st)

    class _FakeGoogle:
        def access_token(self, purpose: str, *, failed_token=None):
            return "fake-drive-token"

    def _drive_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path.startswith("/drive/v3/files/"):
            fid = request.url.path.split("/")[-1]
            if fid in drive_files:
                return httpx.Response(200, content=drive_files[fid], headers={"Content-Length": str(len(drive_files[fid]))})
        if request.method == "GET" and request.url.path == "/drive/v3/files":
            return httpx.Response(200, json={"files": [{"id": "folder_1", "name": "images", "mimeType": FOLDER_MIME}]})
        return httpx.Response(404)

    mock_http = httpx.Client(transport=httpx.MockTransport(_drive_handler))
    drive = DriveStorage(
        {"id": "test", "owner_id": "studio-user"},
        repo,
        "studio-user",
        client=mock_http,
        google=_FakeGoogle(),  # type: ignore[arg-type]
    )
    # Point items[0] & items[1] to real drive IDs
    with st.db_lock(), st.Session() as session:
        from app.gpu.train_repository import TrainDatasetItemRow
        for row_id, fid in [(items[0]["id"], "drv_a"), (items[1]["id"], "drv_b")]:
            row = session.get(TrainDatasetItemRow, row_id)
            assert row is not None
            d = dict(row.data or {})
            d["drive_file_id"] = fid
            row.data = d
        session.commit()

    svc = DatasetService(st, "studio-user")
    stream_resp = svc.export_dataset_zip(ds_id, drive=drive)
    # While stream is open, slot MUST be held (active_total == 1)
    assert export_slot_tracker.snapshot()["active_total"] == 1

    # Same user concurrent export blocked with 409
    with pytest.raises(APIError) as exc_same:
        svc.export_dataset_zip(ds_id, drive=drive)
    assert exc_same.value.status == 409
    assert exc_same.value.code == "EXPORT_CONCURRENCY_LIMIT"

    # Second user takes 2nd global slot; 3rd user blocked with 409 GLOBAL limit
    rel_u2 = export_slot_tracker.acquire("user-2", required_disk_bytes=1024)
    try:
        with pytest.raises(APIError) as exc_glob:
            export_slot_tracker.acquire("user-3", required_disk_bytes=1024)
        assert exc_glob.value.status == 409
        assert exc_glob.value.code == "EXPORT_GLOBAL_CONCURRENCY_LIMIT"
    finally:
        rel_u2()

    # Simulate client disconnect mid-stream: read 1 chunk then close async iterator
    import asyncio

    async def _read_one_and_disconnect(resp) -> bytes:
        agen = resp.body_iterator
        chunk = await agen.__anext__()
        await agen.aclose()
        return chunk

    async def _read_all(resp) -> bytes:
        chunks = []
        async for part in resp.body_iterator:
            chunks.append(part)
        return b"".join(chunks)

    first_chunk = asyncio.run(_read_one_and_disconnect(stream_resp))
    assert first_chunk.startswith(b"PK")

    # Spool & concurrency slot MUST be freed immediately on disconnect!
    assert export_slot_tracker.snapshot()["active_total"] == 0

    # Consume full export to verify exact original PNG bytes from Drive
    full_resp = svc.export_dataset_zip(ds_id, drive=drive)
    full_bytes = asyncio.run(_read_all(full_resp))
    assert export_slot_tracker.snapshot()["active_total"] == 0
    with zipfile.ZipFile(io.BytesIO(full_bytes), "r") as zf:
        names = sorted(zf.namelist())
        slug = [n for n in names if n.endswith("/dataset.toml")][0].split("/")[0]
        assert zf.read(f"{slug}/dataset/0001.png") == png_a
        assert zf.read(f"{slug}/dataset/0002.png") == png_b

    mock_http.close()


def test_render_fizgig_dataset_toml_strict_schema_fields():
    toml_str = render_fizgig_dataset_toml(
        {"id": "tds_1", "name": "Anima Sample", "target_arch": "anima", "trigger_word": "trig_x", "keep_tokens": 1}
    )
    parsed = tomllib.loads(toml_str)
    allowed_general = {
        "caption_extension",
        "batch_size",
        "num_repeats",
        "resolution",
        "enable_bucket",
        "bucket_no_upscale",
        "clip_megapixels",
        "multi_caption",
    }
    allowed_dataset = allowed_general | {
        "image_directory",
        "cache_directory",
        "control_directory",
        "extra_reference_directory",
        "is_reg",
        "caption_replace",
        "photos_only",
        "mask_directory",
        "item_prefix",
        "default_caption",
    }
    assert set(parsed.keys()) == {"general", "datasets"}
    assert set(parsed["general"].keys()) <= allowed_general
    assert len(parsed["datasets"]) == 1
    assert set(parsed["datasets"][0].keys()) <= allowed_dataset
    assert parsed["datasets"][0]["image_directory"] == "./dataset"
    assert parsed["general"]["caption_extension"] == ".txt"
