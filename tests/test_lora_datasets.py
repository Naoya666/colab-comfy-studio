"""Stage 1.1 tests for LoRA Training Studio datasets, image standardization, gallery import,
Drive storage governance protection, and account lifecycle protection."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import httpx
import pytest
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from app.config import settings
from app.db import Store
from app.gpu import account_lifecycle, drive_storage_governance, drive_usage
from app.gpu.accounts import AccountService
from app.gpu.dataset_service import DatasetService, dataset_thumb_path
from app.gpu.drive import FOLDER_MIME, DriveStorage
from app.gpu.model_library import ModelError, ModelLibrary
from app.gpu.repository import Repository
from app.main import app
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

from tests.studio_auth import issue_test_studio_session


def _make_png_bytes(
    size: tuple[int, int] = (640, 640),
    *,
    mode: str = "RGB",
    color=(120, 180, 210),
    png_text: dict[str, str] | None = None,
) -> bytes:
    img = Image.new(mode, size, color)
    buf = io.BytesIO()
    pnginfo = None
    if png_text:
        pnginfo = PngImagePlugin.PngInfo()
        for k, v in png_text.items():
            pnginfo.add_text(k, v)
    img.save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _make_jpeg_with_exif_orientation(size: tuple[int, int] = (640, 480), orientation: int = 6) -> bytes:
    img = Image.new("RGB", size, (40, 90, 160))
    exif = Image.Exif()
    exif[0x0112] = orientation  # Orientation tag (6 = rotate 90° CW -> swaps width & height)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif.tobytes())
    return buf.getvalue()


def _make_animated_webp() -> bytes:
    f1 = Image.new("RGB", (128, 128), (255, 0, 0))
    f2 = Image.new("RGB", (128, 128), (0, 255, 0))
    buf = io.BytesIO()
    f1.save(buf, format="WEBP", save_all=True, append_images=[f2], duration=100, loop=0)
    return buf.getvalue()


def _make_gif() -> bytes:
    f1 = Image.new("RGB", (128, 128), (10, 20, 30))
    buf = io.BytesIO()
    f1.save(buf, format="GIF")
    return buf.getvalue()


@pytest.fixture()
def train_client(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "studio_password", "secret-pass")
    monkeypatch.setattr(settings, "session_secret", "unit-test-secret-0123456789abcdef")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "lora_training_enabled", True)
    monkeypatch.setattr(settings, "lora_dataset_allow_cross_account_import", True)
    monkeypatch.setattr(settings, "lora_dataset_max_images", 500)
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")
    db_file = tmp_path / "studio.db"
    st = Store(f"sqlite:///{db_file}")
    app.state.store = st
    token = issue_test_studio_session(st, "studio-user", "admin")
    headers = {"Authorization": f"Bearer {token}"}
    with TestClient(app) as client:
        yield client, headers, st


def test_alembic_0017_lora_datasets_upgrade_and_downgrade(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "alembic_0017.db"
    db_url = f"sqlite:///{db_path}"
    monkeypatch.setattr(settings, "database_url", db_url)
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    command.upgrade(cfg, "0017_lora_datasets")

    engine = sa.create_engine(db_url)
    inspector = sa.inspect(engine)
    tables = set(inspector.get_table_names())
    assert {"train_datasets", "train_dataset_items", "train_dataset_imports", "train_caption_runs"} <= tables

    import_indexes = {idx["name"]: idx for idx in inspector.get_indexes("train_dataset_imports")}
    assert "uq_train_dataset_imports_owner_idempotency" in import_indexes
    assert import_indexes["uq_train_dataset_imports_owner_idempotency"]["unique"] in {1, True}

    cap_indexes = {idx["name"]: idx for idx in inspector.get_indexes("train_caption_runs")}
    assert "uq_train_caption_runs_owner_idempotency" in cap_indexes
    assert cap_indexes["uq_train_caption_runs_owner_idempotency"]["unique"] in {1, True}

    # Verify partial unique index enforces idempotency_key uniqueness per owner while allowing multiple NULLs
    with engine.begin() as conn:
        conn.execute(
            sa.text(
                "INSERT INTO train_dataset_imports "
                "(id, owner_id, dataset_id, idempotency_key, state, version, data, created_at, updated_at) "
                "VALUES ('i1', 'u1', 'd1', NULL, 'uploading_chunks', 0, '{}', '2026-12-10T00:00:00Z', '2026-12-10T00:00:00Z'), "
                "('i2', 'u1', 'd1', NULL, 'uploading_chunks', 0, '{}', '2026-12-10T00:00:00Z', '2026-12-10T00:00:00Z'), "
                "('i3', 'u1', 'd1', 'idem-1', 'uploading_chunks', 0, '{}', '2026-12-10T00:00:00Z', '2026-12-10T00:00:00Z')"
            )
        )
        with pytest.raises(sa.exc.IntegrityError):
            conn.execute(
                sa.text(
                    "INSERT INTO train_dataset_imports "
                    "(id, owner_id, dataset_id, idempotency_key, state, version, data, created_at, updated_at) "
                    "VALUES ('i4', 'u1', 'd1', 'idem-1', 'uploading_chunks', 0, '{}', '2026-12-10T00:00:00Z', '2026-12-10T00:00:00Z')"
                )
            )

    command.downgrade(cfg, "0016_drive_storage_governance")
    tables_after = set(sa.inspect(engine).get_table_names())
    assert not ({"train_datasets", "train_dataset_items", "train_dataset_imports", "train_caption_runs"} & tables_after)
    engine.dispose()


def test_dataset_crud_upload_standardization_and_optimistic_locking(train_client, monkeypatch):
    client, headers, st = train_client

    # 1. Create dataset
    resp = client.post(
        "/api/gpu/train/datasets",
        headers=headers,
        json={
            "name": "画师A-水彩风",
            "target_arch": "anima",
            "concept_type": "style",
            "trigger_word": "artist_alpha",
            "keep_tokens": 1,
            "rgba_bg_color": "#FFFFFF",
        },
    )
    assert resp.status_code == 200
    ds = resp.json()["data"]
    ds_id = ds["id"]
    assert ds["name"] == "画师A-水彩风"
    assert ds["image_count"] == 0

    # 2. Upload local images:
    # - EXIF-rotated 640x480 JPEG (orientation=6 -> transposed 480x640, low_resolution warning < 512)
    # - RGBA PNG with ComfyUI positive prompt metadata (should extract positive, ignore negative)
    # - Animated WebP (must be rejected)
    # - GIF (must be rejected)
    # - Duplicate of the RGBA PNG (must be deduped)
    rot_jpeg = _make_jpeg_with_exif_orientation((640, 480), orientation=6)
    comfy_graph = {
        "1": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl, watercolor, soft light"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "bad hands, blurry"}},
        "3": {"class_type": "KSampler", "inputs": {"positive": ["1", 0], "negative": ["2", 0]}},
    }
    rgba_png = _make_png_bytes(
        (768, 768),
        mode="RGBA",
        color=(100, 120, 200, 180),
        png_text={"prompt": json.dumps(comfy_graph)},
    )
    anim_webp = _make_animated_webp()
    gif_bytes = _make_gif()

    up = client.post(
        f"/api/gpu/train/datasets/{ds_id}/import/files",
        headers=headers,
        data={"inherit_prompt": "true"},
        files=[
            ("files", ("rotated.jpg", rot_jpeg, "image/jpeg")),
            ("files", ("alpha.png", rgba_png, "image/png")),
            ("files", ("alpha_dup.png", rgba_png, "image/png")),
            ("files", ("anim.webp", anim_webp, "image/webp")),
            ("files", ("anim.gif", gif_bytes, "image/gif")),
        ],
    )
    assert up.status_code == 200
    up_data = up.json()["data"]
    assert up_data["imported_count"] == 2
    assert up_data["deduped_count"] == 1
    assert up_data["error_count"] == 2
    error_codes = {e["code"] for e in up_data["errors"]}
    assert error_codes == {"ANIMATED_IMAGE_NOT_ALLOWED"}

    by_name = {item["filename"]: item for item in up_data["items"]}
    # EXIF orientation=6 swaps 640x480 -> 480x640
    assert by_name["rotated.jpg"]["width"] == 480
    assert by_name["rotated.jpg"]["height"] == 640
    assert "low_resolution" in by_name["rotated.jpg"]["quality_warnings"]

    # RGBA alpha detected & ComfyUI positive prompt inherited
    alpha_item = by_name["alpha.png"]
    assert alpha_item["has_alpha"] is True
    assert "has_alpha" in alpha_item["quality_warnings"]
    assert alpha_item["caption"] == "1girl, watercolor, soft light"
    assert alpha_item["version"] == 1

    # Verify thumbnail served with Cache-Control: private, no-store and stripped EXIF
    thumb_resp = client.get(
        f"/api/gpu/train/datasets/{ds_id}/items/{by_name['rotated.jpg']['id']}/thumb",
        headers=headers,
    )
    assert thumb_resp.status_code == 200
    assert thumb_resp.headers["content-type"] == "image/webp"
    assert thumb_resp.headers["cache-control"] == "private, no-store"
    with Image.open(io.BytesIO(thumb_resp.content)) as timg:
        assert timg.format == "WEBP"
        assert max(timg.size) <= 400
        assert not timg.getexif()

    # Verify dataset counters updated atomically
    det = client.get(f"/api/gpu/train/datasets/{ds_id}", headers=headers)
    assert det.status_code == 200
    detail = det.json()["data"]
    assert detail["dataset"]["image_count"] == 2
    assert detail["dataset"]["captioned_count"] == 1
    assert detail["health_summary"]["has_alpha_count"] == 1
    assert detail["health_summary"]["low_resolution_count"] == 1

    # 3. Optimistic lock on single item edit
    patch_ok = client.patch(
        f"/api/gpu/train/datasets/{ds_id}/items/{alpha_item['id']}",
        headers=headers,
        json={"expected_version": 1, "caption": "1girl, watercolor, blue dress"},
    )
    assert patch_ok.status_code == 200
    assert patch_ok.json()["data"]["version"] == 2

    # Stale expected_version=1 must return 409 VERSION_CONFLICT
    patch_stale = client.patch(
        f"/api/gpu/train/datasets/{ds_id}/items/{alpha_item['id']}",
        headers=headers,
        json={"expected_version": 1, "caption": "stale overwrite"},
    )
    assert patch_stale.status_code == 409
    assert patch_stale.json()["error"]["code"] == "VERSION_CONFLICT"

    # 4. Batch caption edit MUST increment version on every modified item and be idempotent for prepend_trigger
    b1 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/items/batch-caption-edit",
        headers=headers,
        json={"action": "prepend_trigger"},
    )
    assert b1.status_code == 200
    assert b1.json()["data"]["updated_count"] == 2

    det2 = client.get(f"/api/gpu/train/datasets/{ds_id}", headers=headers).json()["data"]
    items_after_b1 = {it["filename"]: it for it in det2["items"]}
    assert items_after_b1["alpha.png"]["caption"] == "artist_alpha, 1girl, watercolor, blue dress"
    assert items_after_b1["alpha.png"]["version"] == 3
    assert items_after_b1["rotated.jpg"]["caption"] == "artist_alpha"
    assert items_after_b1["rotated.jpg"]["version"] == 2

    # Second prepend_trigger must be idempotent (0 updated, versions unchanged)
    b2 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/items/batch-caption-edit",
        headers=headers,
        json={"action": "prepend_trigger"},
    )
    assert b2.status_code == 200
    assert b2.json()["data"]["updated_count"] == 0

    # Remove tag 'blue dress' -> only alpha.png changes & increments version to 4
    b3 = client.post(
        f"/api/gpu/train/datasets/{ds_id}/items/batch-caption-edit",
        headers=headers,
        json={"action": "remove_tags", "tags": ["blue dress"]},
    )
    assert b3.status_code == 200
    assert b3.json()["data"]["updated_count"] == 1
    det3 = client.get(f"/api/gpu/train/datasets/{ds_id}", headers=headers).json()["data"]
    items_after_b3 = {it["filename"]: it for it in det3["items"]}
    assert items_after_b3["alpha.png"]["caption"] == "artist_alpha, 1girl, watercolor"
    assert items_after_b3["alpha.png"]["version"] == 4
    assert items_after_b3["rotated.jpg"]["version"] == 2

    # 5. Cross-owner isolation: another user cannot read or delete this dataset
    other_token = issue_test_studio_session(st, "other-user", "user")
    other_headers = {"Authorization": f"Bearer {other_token}"}
    assert client.get(f"/api/gpu/train/datasets/{ds_id}", headers=other_headers).status_code == 404
    assert client.delete(f"/api/gpu/train/datasets/{ds_id}", headers=other_headers).status_code == 404

    # 6. Server-side disable flag blocks API; otherwise API is accessible regardless of UI switch
    monkeypatch.setattr(settings, "lora_training_enabled", False)
    blocked = client.get("/api/gpu/train/datasets", headers=headers)
    assert blocked.status_code == 403
    assert blocked.json()["error"]["code"] == "LORA_TRAINING_DISABLED"
    monkeypatch.setattr(settings, "lora_training_enabled", True)

    # 6. Delete dataset cleans up local thumbs
    thumb_file = dataset_thumb_path("studio-user", ds_id, alpha_item["id"])
    assert thumb_file.exists()
    del_resp = client.delete(f"/api/gpu/train/datasets/{ds_id}", headers=headers)
    assert del_resp.status_code == 200
    assert not thumb_file.exists()


def test_drive_storage_governance_protects_datasets_and_training_runs(tmp_path: Path):
    st = Store(f"sqlite:///{tmp_path / 'gov.db'}")
    repo = Repository(st)
    owner = "u-gov"

    # Fake Drive tree containing datasets/, training-runs/, and studio_other (runtime-cache/)
    files_db = [
        {"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME, "parents": ["root"]},
        {"id": "f-owner", "name": owner, "mimeType": FOLDER_MIME, "parents": ["f-root"]},
        {"id": "f-ds", "name": "datasets", "mimeType": FOLDER_MIME, "parents": ["f-owner"]},
        {"id": "f-ds1", "name": "tds_1", "mimeType": FOLDER_MIME, "parents": ["f-ds"]},
        {"id": "f-tr", "name": "training-runs", "mimeType": FOLDER_MIME, "parents": ["f-owner"]},
        {"id": "f-rc", "name": "runtime-cache", "mimeType": FOLDER_MIME, "parents": ["f-owner"]},
        {
            "id": "ds-img-1",
            "name": "img1.png",
            "mimeType": "image/png",
            "size": "4000",
            "quotaBytesUsed": "4000",
            "parents": ["f-ds1"],
            "ownedByMe": True,
            "capabilities": {"canTrash": True, "canDelete": True},
        },
        {
            "id": "tr-ckpt-1",
            "name": "lora-e04.safetensors",
            "mimeType": "application/octet-stream",
            "size": "9000",
            "quotaBytesUsed": "9000",
            "parents": ["f-tr"],
            "ownedByMe": True,
            "capabilities": {"canTrash": True, "canDelete": True},
        },
        {
            "id": "rc-old-1",
            "name": "stale.bin",
            "mimeType": "application/octet-stream",
            "size": "500",
            "quotaBytesUsed": "500",
            "parents": ["f-rc"],
            "ownedByMe": True,
            "capabilities": {"canTrash": True, "canDelete": True},
        },
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/about"):
            return httpx.Response(
                200,
                json={"storageQuota": {"limit": "100000", "usage": "13500", "usageInDrive": "13500", "usageInDriveTrash": "0"}},
            )
        if request.url.path.endswith("/files"):
            q = request.url.params.get("q", "")
            if "trashed = true" in q:
                return httpx.Response(200, json={"files": []})
            if "name = 'AI-Studio'" in q:
                return httpx.Response(200, json={"files": [files_db[0]]})
            if f"name = '{owner}'" in q:
                return httpx.Response(200, json={"files": [files_db[1]]})
            return httpx.Response(200, json={"files": files_db})
        return httpx.Response(404, json={})

    class FakeGoogle:
        def access_token(self, purpose="drive", **_kw):
            return "tok"

    drive = DriveStorage(
        {"id": "gov-job", "owner_id": owner},
        repo,
        owner,
        account_id="acc-gov",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        google=FakeGoogle(),
    )
    report = drive_usage.collect_drive_usage(repo, owner, force_refresh=True, drive=drive)
    by_key = {c["key"]: c for c in report["categories"]}
    assert by_key["train_datasets"]["bytes"] == 4000
    assert by_key["train_datasets"]["count"] == 1
    assert by_key["train_runs"]["bytes"] == 9000
    assert by_key["train_runs"]["count"] == 1
    assert by_key["studio_other"]["bytes"] == 500
    assert by_key["studio_other"]["count"] == 1

    # studio_other_cleanup MUST NOT include datasets/ or training-runs/
    preview = drive_storage_governance.preview_cleanup(
        repo,
        owner,
        action="studio_other_cleanup",
        delete_mode="trash",
        account_id="acc-gov",
        params={"file_ids": ["ds-img-1", "tr-ckpt-1", "rc-old-1"]},
        drive=drive,
    )
    target_ids = [s["id"] for s in preview["samples"]]
    assert target_ids == ["rc-old-1"]
    assert preview["item_count"] == 1
    assert preview["protected_skipped_count"] >= 2


def test_account_lifecycle_and_model_library_block_when_datasets_exist(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")
    st = Store(f"sqlite:///{tmp_path / 'life.db'}")
    repo = Repository(st)
    owner = "u-life"
    accts = AccountService(repo, owner)
    acc1 = accts.create({"alias": "主账号"})
    acc2 = accts.create({"alias": "备用号"})
    acc1_id = acc1["account_id"]
    acc2_id = acc2["account_id"]

    lib = ModelLibrary(repo, owner)
    lib.save_storage(acc1_id)
    assert lib.models() == []

    # Create a dataset while model library has 0 models
    svc = DatasetService(st, owner)
    ds = svc.create_dataset(name="角色A数据集")
    assert ds["drive_account_id"] == acc1_id

    # 1. account_lifecycle bindings must report dataset_count=1 and blocking=True
    inv = account_lifecycle.bindings(accts, acc1_id)
    storage_bindings = [b for b in inv["bindings"] if b["kind"] == "model_library_storage"]
    assert len(storage_bindings) == 1
    assert storage_bindings[0]["dataset_count"] == 1
    assert storage_bindings[0]["blocking"] is True

    # 2. Archiving acc1 must be blocked with 409 MODEL_LIBRARY_STORAGE_IN_USE
    with pytest.raises(Exception) as exc_info:
        account_lifecycle.change(accts, acc1_id, "archive", {})
    assert getattr(exc_info.value, "code", None) == "MODEL_LIBRARY_STORAGE_IN_USE"
    assert getattr(exc_info.value, "status", None) == 409

    # 3. Switching model library storage account must also be blocked
    with pytest.raises(ModelError):
        lib.save_storage(acc2_id)

    # 4. After deleting the dataset, switching storage account and archiving acc1 succeed
    svc.delete_dataset(ds["id"])
    inv_after = account_lifecycle.bindings(accts, acc1_id)
    storage_after = [b for b in inv_after["bindings"] if b["kind"] == "model_library_storage"]
    assert storage_after[0]["dataset_count"] == 0
    assert storage_after[0]["blocking"] is False

    lib.save_storage(acc2_id)
    archived = account_lifecycle.change(accts, acc1_id, "archive", {})
    assert archived["archived"] is True


def test_gallery_import_same_account_copy_and_cross_account_stream_and_block(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setenv("GPU_REAL_ENABLED", "0")
    st = Store(f"sqlite:///{tmp_path / 'gallery.db'}")
    repo = Repository(st)
    owner = "u-gal"
    accts = AccountService(repo, owner)
    acc_drive_a = accts.create({"alias": "Drive A"})
    acc_drive_b = accts.create({"alias": "Drive B"})
    acc_drive_a_id = acc_drive_a["account_id"]
    acc_drive_b_id = acc_drive_b["account_id"]
    ModelLibrary(repo, owner).save_storage(acc_drive_a_id)

    png_bytes = _make_png_bytes(
        (600, 600),
        png_text={"parameters": "masterpiece, cherry blossoms\nNegative prompt: ugly\nSteps: 20"},
    )
    png_sha = hashlib.sha256(png_bytes).hexdigest()

    recorded_calls: list[tuple[str, str]] = []

    class FakeGoogle:
        def access_token(self, purpose="drive", **_kw):
            return "fake-token"

    def make_fake_drive(account_id: str) -> DriveStorage:
        def handler(request: httpx.Request) -> httpx.Response:
            recorded_calls.append((account_id, f"{request.method} {request.url.path}"))
            path = request.url.path
            if request.method == "GET" and path.endswith("/files"):
                return httpx.Response(200, json={"files": []})
            if request.method == "POST" and path.endswith("/files") and request.url.params.get("uploadType") == "resumable":
                return httpx.Response(
                    200,
                    headers={"Location": f"https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id={account_id}-u1"},
                )
            if request.method == "PUT" and "upload_id=" in str(request.url):
                return httpx.Response(
                    200,
                    json={
                        "id": f"uploaded-{account_id}-1",
                        "name": "streamed.png",
                        "size": str(len(request.content)),
                        "mimeType": "image/png",
                        "sha256Checksum": png_sha,
                    },
                )
            if request.method == "POST" and path.endswith("/files"):
                return httpx.Response(200, json={"id": f"folder-{account_id}-{len(recorded_calls)}", "name": "dir", "mimeType": FOLDER_MIME})
            if request.method == "POST" and path.endswith("/copy"):
                return httpx.Response(
                    200,
                    json={"id": f"copied-{account_id}-1", "name": "copied.png", "size": str(len(png_bytes)), "mimeType": "image/png"},
                )
            if request.method == "GET" and request.url.params.get("alt") == "media":
                return httpx.Response(
                    200,
                    content=png_bytes,
                    headers={"Content-Length": str(len(png_bytes))},
                )
            if request.method == "DELETE":
                return httpx.Response(204)
            return httpx.Response(404, json={})

        return DriveStorage(
            {"id": f"job-{account_id}", "owner_id": owner},
            repo,
            owner,
            account_id=account_id,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
            google=FakeGoogle(),
        )

    drive_a = make_fake_drive(acc_drive_a_id)
    drive_b = make_fake_drive(acc_drive_b_id)

    svc = DatasetService(st, owner)
    ds = svc.create_dataset(name="作品集导入测试", drive=drive_a)

    # 1. Same-account gallery preview + copy
    same_items = [
        {"id": "out-same-1", "filename": "sakura.png", "mime": "image/png", "size": len(png_bytes), "account_id": acc_drive_a_id},
        {"id": "out-vid-1", "filename": "clip.mp4", "mime": "video/mp4", "size": 1000, "account_id": acc_drive_a_id},
    ]
    monkeypatch.setattr(
        "app.gpu.dataset_service.resolve_output_items",
        lambda _repo, _owner, _ids, drive=None: (same_items, drive_a, False),
    )

    prev_same = svc.preview_gallery_import(ds["id"], ["out-same-1", "out-vid-1"], source_drive=drive_a)
    assert prev_same["same_account_count"] == 1
    assert prev_same["cross_account_count"] == 0
    assert prev_same["unsupported_count"] == 1
    assert prev_same["can_import"] is True

    imp_same = svc.import_from_gallery(
        ds["id"],
        ["out-same-1", "out-vid-1"],
        inherit_prompt=True,
        source_drive=drive_a,
        target_drive=drive_a,
    )
    assert imp_same["imported_count"] == 1
    assert imp_same["same_account_copied"] == 1
    assert imp_same["cross_account_streamed"] == 0
    assert imp_same["items"][0]["caption"] == "masterpiece, cherry blossoms"
    assert any(acct == acc_drive_a_id and "/copy" in call for acct, call in recorded_calls)

    # 2. Cross-account gallery import DISABLED branch
    png_bytes_2 = _make_png_bytes((620, 620), color=(20, 200, 120))
    cross_items = [
        {"id": "out-cross-1", "filename": "cross.png", "mime": "image/png", "size": len(png_bytes_2), "account_id": acc_drive_b_id},
    ]
    monkeypatch.setattr(
        "app.gpu.dataset_service.resolve_output_items",
        lambda _repo, _owner, _ids, drive=None: (cross_items, drive_b, False),
    )
    monkeypatch.setattr(settings, "lora_dataset_allow_cross_account_import", False)

    prev_blocked = svc.preview_gallery_import(ds["id"], ["out-cross-1"], source_drive=drive_b)
    assert prev_blocked["cross_account_count"] == 1
    assert prev_blocked["blocked_cross_account_count"] == 1
    assert prev_blocked["can_import"] is False

    with pytest.raises(Exception) as exc_info:
        svc.import_from_gallery(ds["id"], ["out-cross-1"], source_drive=drive_b, target_drive=drive_a)
    assert getattr(exc_info.value, "code", None) == "CROSS_ACCOUNT_IMPORT_DISABLED"
    assert getattr(exc_info.value, "status", None) == 403

    # 3. Cross-account gallery import ENABLED branch (zero-disk streaming into target resumable upload)
    monkeypatch.setattr(settings, "lora_dataset_allow_cross_account_import", True)
    # Swap bytes returned by drive_b so sha256 differs from png_bytes (not deduped)
    png_bytes = png_bytes_2
    png_sha = hashlib.sha256(png_bytes_2).hexdigest()
    recorded_calls.clear()

    prev_allowed = svc.preview_gallery_import(ds["id"], ["out-cross-1"], source_drive=drive_b)
    assert prev_allowed["cross_account_count"] == 1
    assert prev_allowed["blocked_cross_account_count"] == 0
    assert prev_allowed["can_import"] is True

    imp_cross = svc.import_from_gallery(
        ds["id"],
        ["out-cross-1"],
        source_drive=drive_b,
        target_drive=drive_a,
    )
    assert imp_cross["imported_count"] == 1
    assert imp_cross["cross_account_streamed"] == 1
    assert imp_cross["items"][0]["source_kind"] == "gallery_cross_account_stream"
    # Verify target Drive A received a resumable upload PUT (zero VPS temp files)
    assert any(acct == acc_drive_a_id and call.startswith("PUT ") for acct, call in recorded_calls)
