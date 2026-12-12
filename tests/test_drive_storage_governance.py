"""Tests for Google Drive Storage Governance (Phases 1-4)."""

from __future__ import annotations

import httpx
import pytest
from app.config import settings
from app.db import Store
from app.gpu import drive_usage, native_outputs
from app.gpu.drive import FOLDER_MIME, DriveError, DriveStorage
from app.gpu.google import GoogleService
from app.gpu.repository import Repository
from app.main import app
from app.studio_sessions import issue_studio_session
from fastapi.testclient import TestClient

from tests.studio_auth import issue_test_studio_session


@pytest.fixture
def gov_client(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    monkeypatch.setattr(settings, "session_secret", "test-session-secret-drive-gov")
    monkeypatch.setattr(settings, "encryption_key", "")
    drive_usage.invalidate_drive_usage_cache()
    native_outputs.invalidate_native_outputs_cache()
    db_file = tmp_path / "studio.db"
    store = Store(f"sqlite:///{db_file}")
    app.state.store = store
    app.state.repo = Repository(store)
    admin_token, _ = issue_studio_session(store)
    user_token = issue_test_studio_session(store, "owner", "user")
    admin_headers = {"Authorization": f"Bearer {admin_token}"}
    user_headers = {"Authorization": f"Bearer {user_token}"}
    with TestClient(app) as client:
        yield client, store, tmp_path, admin_headers, user_headers
    drive_usage.invalidate_drive_usage_cache()
    native_outputs.invalidate_native_outputs_cache()
    store.engine.dispose()


class _FakeGoogle(GoogleService):
    def __init__(self, account_id: str | None = None):
        self.account_id = account_id

    def access_token(self, purpose: str = "drive", **_kw) -> str:
        return f"fake-token-{self.account_id or 'default'}"

    def status(self, **_kw):
        return {"drive": {"connected": True, "auth_state": "healthy"}, "colab": {"connected": False}}


def _seed_drive_account(
    repo: Repository,
    account_id: str,
    alias: str,
    *,
    enabled: bool = True,
    archived: bool = False,
    auth_state: str = "healthy",
    connected: bool = True,
    drive_account_id: str | None = None,
):
    repo.create(
        "accounts",
        "owner",
        {
            "account_id": account_id,
            "alias": alias,
            "enabled": enabled,
            "archived": archived,
            "allow_allocation": True,
            "drive_account_id": drive_account_id,
        },
        record_id=account_id,
    )
    if connected:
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


def _make_mock_drive(
    repo: Repository,
    *,
    account_id: str,
    active_tree: dict[str, list[dict]],
    trashed_entries: list[dict] | None = None,
    quota: dict | None = None,
    active_incomplete: bool = False,
    trash_incomplete: bool = False,
) -> DriveStorage:
    trashed_entries = list(trashed_entries or [])

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/about"):
            if quota is None:
                return httpx.Response(403, json={"error": "forbidden"})
            return httpx.Response(200, json={"storageQuota": quota})
        if path.endswith("/files") and request.method == "GET":
            q = request.url.params.get("q", "").strip()
            if q == "trashed = false":
                all_entries = [
                    {**e, "parents": e.get("parents") or [parent_id]}
                    for parent_id, entries in active_tree.items()
                    for e in entries
                ]
                return httpx.Response(
                    200,
                    json={"files": all_entries, "incompleteSearch": active_incomplete},
                )
            if q == "trashed = true":
                return httpx.Response(
                    200,
                    json={"files": trashed_entries, "incompleteSearch": trash_incomplete},
                )
            for parent_id, entries in active_tree.items():
                if f"'{parent_id}' in parents" in q:
                    matched = list(entries)
                    if "name = '" in q:
                        target_name = q.split("name = '", 1)[1].split("'", 1)[0]
                        matched = [e for e in matched if e["name"] == target_name]
                    if f"mimeType = '{FOLDER_MIME}'" in q:
                        matched = [e for e in matched if e["mimeType"] == FOLDER_MIME]
                    return httpx.Response(200, json={"files": matched})
            return httpx.Response(200, json={"files": []})
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return DriveStorage(
        {"id": "test-drive-gov", "owner_id": "owner"},
        repo,
        account_id=account_id,
        client=client,
        google=_FakeGoogle(account_id),
    )


def test_phase1_strict_explicit_account_no_silent_fallback(gov_client):
    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)

    _seed_drive_account(repo, "acc-good", "主力盘", enabled=True, archived=False, auth_state="healthy")
    _seed_drive_account(repo, "acc-disabled", "已停用盘", enabled=False, archived=False, auth_state="healthy")
    _seed_drive_account(repo, "acc-archived", "已归档盘", enabled=True, archived=True, auth_state="healthy")
    _seed_drive_account(repo, "acc-reauth", "失效盘", enabled=True, archived=False, auth_state="reauth_required")

    # Explicit disabled account must fail 409 ACCOUNT_DISABLED, never fall back to acc-good
    r_disabled = client.get("/api/gpu/storage/drive/overview?account_id=acc-disabled", headers=admin_headers)
    assert r_disabled.status_code == 409
    assert r_disabled.json()["code"] == "ACCOUNT_DISABLED"

    # Explicit archived account must fail 409 ACCOUNT_ARCHIVED
    r_archived = client.get("/api/gpu/storage/drive/overview?account_id=acc-archived", headers=admin_headers)
    assert r_archived.status_code == 409
    assert r_archived.json()["code"] == "ACCOUNT_ARCHIVED"

    # /accounts listing excludes archived accounts while keeping active, disabled, and reauth-required ones
    r_accts = client.get("/api/gpu/storage/drive/accounts", headers=admin_headers)
    assert r_accts.status_code == 200
    listed_ids = {item["account_id"] for item in r_accts.json()["data"]["accounts"]}
    assert "acc-archived" not in listed_ids
    assert {"acc-good", "acc-disabled", "acc-reauth"}.issubset(listed_ids)

    # Explicit reauth-required account must fail 409 DRIVE_ACCOUNT_REAUTH_REQUIRED
    r_reauth = client.get("/api/gpu/storage/drive/overview?account_id=acc-reauth", headers=admin_headers)
    assert r_reauth.status_code == 409
    assert r_reauth.json()["code"] == "DRIVE_ACCOUNT_REAUTH_REQUIRED"

    # Unknown account must fail 422 DRIVE_ACCOUNT_NOT_FOUND
    r_missing = client.get("/api/gpu/storage/drive/overview?account_id=acc-nope", headers=admin_headers)
    assert r_missing.status_code == 422
    assert r_missing.json()["code"] == "DRIVE_ACCOUNT_NOT_FOUND"


def test_phase1_9bucket_dual_metrics_truncation_snapshot_and_verified_trash(gov_client, monkeypatch):
    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-1", "主力盘", enabled=True, archived=False, auth_state="healthy")

    repo.create(
        "model_library",
        "owner",
        {
            "display_name": "Flux Dev",
            "filename": "flux.safetensors",
            "model_type": "diffusion_models",
            "state": "ready",
            "size": 1000,
            "drive_file_id": "m-idx-1",
            "drive_account_id": "acc-1",
        },
        record_id="ml-flux-1",
    )

    active_tree = {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [
            {"id": "f-models", "name": "models", "mimeType": FOLDER_MIME},
            {"id": "f-native", "name": "native-comfy", "mimeType": FOLDER_MIME},
            {"id": "f-other", "name": "runtime-cache", "mimeType": FOLDER_MIME},
        ],
        "f-models": [
            {"id": "m-idx-1", "name": "flux.safetensors", "mimeType": "application/octet-stream", "size": "1000", "quotaBytesUsed": "1000"},
            {"id": "m-wild-1", "name": "wild.safetensors", "mimeType": "application/octet-stream", "size": "600", "quotaBytesUsed": "400"},
        ],
        "f-native": [
            {"id": "f-out", "name": "output", "mimeType": FOLDER_MIME},
            {"id": "f-in", "name": "input", "mimeType": FOLDER_MIME},
            {"id": "f-env", "name": "env-cache", "mimeType": FOLDER_MIME},
            {"id": "f-plg", "name": "plugins", "mimeType": FOLDER_MIME},
            {"id": "f-user", "name": "user", "mimeType": FOLDER_MIME},
        ],
        "f-out": [{"id": "out-1", "name": "img.png", "mimeType": "image/png", "size": "500", "quotaBytesUsed": "500"}],
        "f-in": [{"id": "in-1", "name": "ref.png", "mimeType": "image/png", "size": "350", "quotaBytesUsed": "350"}],
        "f-env": [{"id": "env-1", "name": "env.tar.gz", "mimeType": "application/gzip", "size": "800", "quotaBytesUsed": "800"}],
        "f-plg": [{"id": "plg-1", "name": "node.tar.gz", "mimeType": "application/gzip", "size": "200", "quotaBytesUsed": "200"}],
        "f-user": [{"id": "usr-1", "name": "wf.json", "mimeType": "application/json", "size": "50", "quotaBytesUsed": "50"}],
        "f-other": [{"id": "oth-1", "name": "old.bin", "mimeType": "application/octet-stream", "size": "150", "quotaBytesUsed": "150"}],
    }

    trashed_entries = [
        # 1. Cleanable ordinary file inside AI-Studio/owner/native-comfy/output, personal Drive missing trashedTime
        {
            "id": "tr-clean-1",
            "name": "deleted_img.png",
            "mimeType": "image/png",
            "size": "900",
            "quotaBytesUsed": "900",
            "parents": ["f-out"],
            "modifiedTime": "2026-12-01T10:00:00Z",
            "explicitlyTrashed": True,
            "ownedByMe": True,
            "capabilities": {"canDelete": True, "canUntrash": True},
        },
        # 2. Restricted: trashed folder
        {
            "id": "tr-folder-1",
            "name": "old_folder",
            "mimeType": FOLDER_MIME,
            "size": "0",
            "parents": ["f-owner"],
            "modifiedTime": "2026-12-02T10:00:00Z",
            "explicitlyTrashed": True,
            "ownedByMe": True,
            "capabilities": {"canDelete": True, "canUntrash": True},
        },
        # 3. Restricted: implicitly trashed child inside trashed folder
        {
            "id": "tr-implicit-1",
            "name": "inside.png",
            "mimeType": "image/png",
            "size": "300",
            "quotaBytesUsed": "300",
            "parents": ["tr-folder-1"],
            "modifiedTime": "2026-12-02T11:00:00Z",
            "explicitlyTrashed": False,
            "ownedByMe": True,
            "capabilities": {"canDelete": True, "canUntrash": True},
        },
        # 4. Restricted: unproven ownership (outside AI-Studio/owner)
        {
            "id": "tr-foreign-1",
            "name": "unrelated.pdf",
            "mimeType": "application/pdf",
            "size": "700",
            "quotaBytesUsed": "700",
            "parents": ["some-other-root"],
            "modifiedTime": "2026-12-03T10:00:00Z",
            "explicitlyTrashed": True,
            "ownedByMe": True,
            "capabilities": {"canDelete": True, "canUntrash": True},
        },
        # 5. Restricted: not ownedByMe / cannot delete
        {
            "id": "tr-not-owned-1",
            "name": "shared.png",
            "mimeType": "image/png",
            "size": "400",
            "quotaBytesUsed": "400",
            "parents": ["f-out"],
            "modifiedTime": "2026-12-04T10:00:00Z",
            "explicitlyTrashed": True,
            "ownedByMe": False,
            "capabilities": {"canDelete": False, "canUntrash": False},
        },
    ]

    mock_drive = _make_mock_drive(
        repo,
        account_id="acc-1",
        active_tree=active_tree,
        trashed_entries=trashed_entries,
        quota={
            "limit": "10000",
            "usage": "9000",
            "usageInDrive": "7500",
            "usageInDriveTrash": "3000",
        },
        active_incomplete=True,
    )

    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: mock_drive)

    r_ov = client.get("/api/gpu/storage/drive/overview?account_id=acc-1&refresh=true", headers=admin_headers)
    assert r_ov.status_code == 200
    ov = r_ov.json()["data"]
    assert ov["connected"] is True
    assert ov["account_id"] == "acc-1"
    assert ov["truncated"] is True
    assert ov["active_truncated"] is True
    assert ov["quota"]["usage"] == 9000
    assert ov["quota"]["usage_in_drive"] == 7500
    assert ov["other_google_services_bytes"] == 1500

    # Verify 11 buckets & dual metering (size vs quota_bytes)
    by_key = {c["key"]: c for c in ov["categories"]}
    assert set(by_key.keys()) == {
        "models_indexed",
        "models_other",
        "native_outputs",
        "native_env_cache",
        "native_plugins",
        "native_input",
        "native_workspace",
        "train_datasets",
        "train_runs",
        "studio_other",
        "studio_trash",
    }
    assert by_key["models_other"]["bytes"] == 600
    assert by_key["models_other"]["quota_bytes"] == 400
    assert by_key["native_input"]["bytes"] == 350
    assert by_key["studio_trash"]["bytes"] == 900
    assert by_key["studio_trash"]["count"] == 1

    # Active total excludes studio_trash
    assert ov["studio_total_bytes"] == 1000 + 600 + 500 + 350 + 800 + 200 + 50 + 150
    assert ov["studio_total_quota_bytes"] == 1000 + 400 + 500 + 350 + 800 + 200 + 50 + 150
    # Unclassified = usage - studio_total_quota_bytes - verified_cleanable_quota_bytes
    assert ov["unclassified_usage_bytes"] == 9000 - 3450 - 900

    # Verify trash endpoint & fallback modifiedTime when trashedTime is absent
    r_tr = client.get("/api/gpu/storage/drive/trash?account_id=acc-1", headers=admin_headers)
    assert r_tr.status_code == 200
    tr = r_tr.json()["data"]
    assert len(tr["cleanable"]) == 1
    assert tr["cleanable"][0]["id"] == "tr-clean-1"
    assert tr["cleanable"][0]["trashed_at"] is None
    assert tr["cleanable"][0]["modified_at"] == "2026-12-01T10:00:00Z"
    assert tr["cleanable"][0]["display_time_source"] == "modified_at"
    assert tr["cleanable"][0]["path"] == "native-comfy/output/deleted_img.png"

    restricted_by_id = {item["id"]: item for item in tr["restricted"]}
    assert set(restricted_by_id.keys()) == {"tr-folder-1", "tr-implicit-1", "tr-foreign-1", "tr-not-owned-1"}
    assert restricted_by_id["tr-folder-1"]["restricted_code"] == "folder"
    assert restricted_by_id["tr-implicit-1"]["restricted_code"] == "implicitly_trashed"
    assert restricted_by_id["tr-foreign-1"]["restricted_code"] == "unproven_ownership"
    assert restricted_by_id["tr-not-owned-1"]["restricted_code"] == "not_owned_by_me"

    # Unattributed trash bytes = 3000 - (900 + 300 + 700 + 400) = 700
    assert tr["summary"]["unattributed_trash_bytes"] == 700

    # Clear in-memory cache: persisted SQLite snapshot must still power /accounts quota_alerts and cached_only overview!
    drive_usage.invalidate_drive_usage_cache()
    r_accts = client.get("/api/gpu/storage/drive/accounts", headers=admin_headers)
    assert r_accts.status_code == 200
    accts_data = r_accts.json()["data"]
    assert len(accts_data["quota_alerts"]) == 1
    assert accts_data["quota_alerts"][0]["account_id"] == "acc-1"
    assert accts_data["quota_alerts"][0]["usage_percent"] == 90.0
    assert accts_data["quota_alerts"][0]["level"] == "warning"

    r_cached = client.get("/api/gpu/storage/drive/overview?account_id=acc-1&cached_only=true", headers=admin_headers)
    assert r_cached.status_code == 200
    assert r_cached.json()["data"]["from_cache"] is True
    assert r_cached.json()["data"]["studio_total_bytes"] == ov["studio_total_bytes"]


def test_phase1_outputs_volume_summary_and_sort_largest(gov_client, monkeypatch):
    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-1", "主力盘")

    raw_items = [
        {
            "id": "out-small",
            "filename": "small.png",
            "subfolder": "2026-12",
            "path": "2026-12/small.png",
            "mime": "image/png",
            "size": 1000,
            "modified_at": "2026-12-09T12:00:00Z",
            "created_at": "2026-12-09T12:00:00Z",
            "account_id": "acc-1",
            "account_alias": "主力盘",
            "thumbnail_url": "/api/gpu/native/outputs/out-small/thumbnail",
            "content_url": "/api/gpu/native/outputs/out-small/content",
        },
        {
            "id": "out-huge",
            "filename": "huge.mp4",
            "subfolder": "2026-12",
            "path": "2026-12/huge.mp4",
            "mime": "video/mp4",
            "size": 50000,
            "modified_at": "2026-12-08T12:00:00Z",
            "created_at": "2026-12-08T12:00:00Z",
            "account_id": "acc-1",
            "account_alias": "主力盘",
            "thumbnail_url": "/api/gpu/native/outputs/out-huge/thumbnail",
            "content_url": "/api/gpu/native/outputs/out-huge/content",
        },
        {
            "id": "out-mid",
            "filename": "mid.png",
            "subfolder": "2026-12",
            "path": "2026-12/mid.png",
            "mime": "image/png",
            "size": 8000,
            "modified_at": "2026-12-07T12:00:00Z",
            "created_at": "2026-12-07T12:00:00Z",
            "account_id": "acc-1",
            "account_alias": "主力盘",
            "thumbnail_url": "/api/gpu/native/outputs/out-mid/thumbnail",
            "content_url": "/api/gpu/native/outputs/out-mid/content",
        },
    ]

    dummy_drive = _make_mock_drive(repo, account_id="acc-1", active_tree={})
    monkeypatch.setattr(native_outputs, "_open_drive", lambda r, o, drive=None: (dummy_drive, "acc-1", "主力盘", False))
    monkeypatch.setattr(native_outputs, "_scan_output_tree", lambda *a, **kw: (list(raw_items), None, 1700000000.0))

    r_largest = client.get("/api/gpu/native/outputs?sort=largest", headers=admin_headers)
    assert r_largest.status_code == 200
    d = r_largest.json()["data"]
    assert [i["id"] for i in d["items"]] == ["out-huge", "out-mid", "out-small"]
    assert d["drive_total_bytes"] == 59000
    assert d["filtered_total_bytes"] == 59000
    assert d["offloaded_count"] == 0

    r_img = client.get("/api/gpu/native/outputs?media_type=image&sort=largest", headers=admin_headers)
    assert r_img.status_code == 200
    d_img = r_img.json()["data"]
    assert [i["id"] for i in d_img["items"]] == ["out-mid", "out-small"]
    assert d_img["filtered_total_bytes"] == 9000
    assert d_img["drive_total_bytes"] == 59000

    r_bad = client.get("/api/gpu/native/outputs?sort=invalid", headers=admin_headers)
    assert r_bad.status_code == 422


# ---------------------------------------------------------------------------
# Phase 2 Tests: Write Safety Base, Preview Binding, Fault Injection, Trash & Models
# ---------------------------------------------------------------------------


class _StatefulMockDrive:
    """Mutable Drive mock supporting GET/PATCH/DELETE, fault injection, and 404/permission simulation."""

    def __init__(
        self,
        repo: Repository,
        *,
        account_id: str,
        active_tree: dict[str, list[dict]],
        trashed_entries: list[dict] | None = None,
        quota: dict | None = None,
    ):
        self.repo = repo
        self.account_id = account_id
        self.quota = quota or {"limit": "100000", "usage": "20000", "usageInDrive": "18000", "usageInDriveTrash": "2000"}
        self.files: dict[str, dict] = {}
        for parent_id, entries in active_tree.items():
            for e in entries:
                self.files[e["id"]] = {
                    **e,
                    "parents": list(e.get("parents") or [parent_id]),
                    "trashed": False,
                    "ownedByMe": e.get("ownedByMe", True),
                    "capabilities": e.get("capabilities") or {"canTrash": True, "canDelete": True, "canUntrash": True},
                }
        for t in (trashed_entries or []):
            self.files[t["id"]] = {
                **t,
                "trashed": True,
            }
        self.delete_calls: list[str] = []
        self.patch_calls: list[tuple[str, dict]] = []
        self.transport_fail_ids: set[str] = set()
        self.transport_apply_before_fail: bool = True
        self.force_404_ids: set[str] = set()
        self.owner_folder_unhealthy: bool = False
        self.owner_folder_id: str = "f-owner"

    def build(self) -> DriveStorage:
        def handler(request: httpx.Request) -> httpx.Response:
            path = request.url.path
            if path.endswith("/about"):
                return httpx.Response(200, json={"storageQuota": self.quota})
            if path.endswith("/files") and request.method == "GET":
                q = request.url.params.get("q", "").strip()
                if q == "trashed = false":
                    return httpx.Response(
                        200,
                        json={"files": [f for f in self.files.values() if not f.get("trashed")]},
                    )
                if q == "trashed = true":
                    return httpx.Response(
                        200,
                        json={"files": [f for f in self.files.values() if f.get("trashed")]},
                    )
                matched = []
                for f in self.files.values():
                    if f.get("trashed"):
                        continue
                    ok_match = True
                    if " in parents" in q:
                        pid = q.split(" in parents", 1)[0].rsplit("'", 2)[-2]
                        if pid not in (f.get("parents") or []):
                            ok_match = False
                    if "name = '" in q:
                        target_name = q.split("name = '", 1)[1].split("'", 1)[0]
                        if f.get("name") != target_name:
                            ok_match = False
                    if f"mimeType = '{FOLDER_MIME}'" in q and f.get("mimeType") != FOLDER_MIME:
                        ok_match = False
                    if ok_match:
                        matched.append(f)
                return httpx.Response(200, json={"files": matched})

            if "/files/" in path:
                fid = path.rsplit("/files/", 1)[1]
                if fid == self.owner_folder_id and self.owner_folder_unhealthy:
                    return httpx.Response(404, json={"error": "not found / revoked"})
                if request.method == "GET":
                    if fid in self.force_404_ids or fid not in self.files:
                        return httpx.Response(404, json={"error": "not found"})
                    return httpx.Response(200, json=self.files[fid])
                if request.method == "PATCH":
                    import json as _json

                    body = _json.loads(request.content.decode("utf-8") or "{}")
                    self.patch_calls.append((fid, body))
                    if fid in self.force_404_ids:
                        return httpx.Response(404, json={"error": "not found"})
                    if fid in self.transport_fail_ids:
                        if self.transport_apply_before_fail and fid in self.files:
                            self.files[fid]["trashed"] = bool(body.get("trashed", True))
                            if self.files[fid]["trashed"]:
                                self.files[fid]["explicitlyTrashed"] = True
                        raise httpx.ReadTimeout("simulated drive timeout after remote write")
                    if fid not in self.files:
                        return httpx.Response(404, json={"error": "not found"})
                    self.files[fid]["trashed"] = bool(body.get("trashed", True))
                    if self.files[fid]["trashed"]:
                        self.files[fid]["explicitlyTrashed"] = True
                    return httpx.Response(200, json=self.files[fid])
                if request.method == "DELETE":
                    self.delete_calls.append(fid)
                    if fid in self.force_404_ids:
                        return httpx.Response(404, json={"error": "not found"})
                    if fid in self.transport_fail_ids:
                        if self.transport_apply_before_fail:
                            self.files.pop(fid, None)
                        raise httpx.ReadTimeout("simulated drive timeout after delete")
                    if fid not in self.files:
                        return httpx.Response(404, json={"error": "not found"})
                    self.files.pop(fid, None)
                    return httpx.Response(204)
            return httpx.Response(404)

        client = httpx.Client(transport=httpx.MockTransport(handler))
        return DriveStorage(
            {"id": "stateful-drive", "owner_id": "owner"},
            self.repo,
            account_id=self.account_id,
            client=client,
            google=_FakeGoogle(self.account_id),
            sleeper=lambda _: None,
        )


def test_phase2_preview_binding_idempotency_and_trash_scope_enforcement(gov_client, monkeypatch):
    from datetime import timedelta

    from app.db import DriveCleanupPreviewRow, utcnow
    from app.gpu import drive_storage_governance as dsg

    client, store, _, admin_headers, user_headers = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-1", "主力盘")

    active_tree = {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [
            {"id": "f-models", "name": "models", "mimeType": FOLDER_MIME},
            {"id": "f-native", "name": "native-comfy", "mimeType": FOLDER_MIME},
        ],
        "f-native": [{"id": "f-out", "name": "output", "mimeType": FOLDER_MIME}],
    }
    trashed = [
        {
            "id": "tr-ok-1",
            "name": "a.png",
            "mimeType": "image/png",
            "size": "1000",
            "quotaBytesUsed": "1000",
            "parents": ["f-out"],
            "modifiedTime": "2026-12-01T00:00:00Z",
            "explicitlyTrashed": True,
            "ownedByMe": True,
            "capabilities": {"canDelete": True, "canUntrash": True},
        },
        {
            "id": "tr-ok-2",
            "name": "b.png",
            "mimeType": "image/png",
            "size": "2000",
            "quotaBytesUsed": "2000",
            "parents": ["f-out"],
            "modifiedTime": "2026-12-02T00:00:00Z",
            "explicitlyTrashed": True,
            "ownedByMe": True,
            "capabilities": {"canDelete": True, "canUntrash": True},
        },
        {
            "id": "tr-dir",
            "name": "folder",
            "mimeType": FOLDER_MIME,
            "size": "0",
            "parents": ["f-owner"],
            "modifiedTime": "2026-12-02T00:00:00Z",
            "explicitlyTrashed": True,
            "ownedByMe": True,
            "capabilities": {"canDelete": True, "canUntrash": True},
        },
        {
            "id": "tr-foreign",
            "name": "outside.pdf",
            "mimeType": "application/pdf",
            "size": "500",
            "parents": ["foreign-root"],
            "modifiedTime": "2026-12-02T00:00:00Z",
            "explicitlyTrashed": True,
            "ownedByMe": True,
            "capabilities": {"canDelete": True, "canUntrash": True},
        },
    ]
    stateful = _StatefulMockDrive(repo, account_id="acc-1", active_tree=active_tree, trashed_entries=trashed)
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dsg, "DriveStorage", lambda *a, **kw: stateful.build())

    # Non-admin rejected
    r_forbidden = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "trash_empty"},
        headers=user_headers,
    )
    assert r_forbidden.status_code == 403

    # Attempting to delete restricted trash folder or foreign file is hard-rejected
    r_restricted = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "trash_delete", "params": {"file_ids": ["tr-dir", "tr-foreign"]}},
        headers=admin_headers,
    )
    assert r_restricted.status_code == 409
    assert r_restricted.json()["code"] == "TRASH_SCOPE_RESTRICTED"

    # Preview trash_empty -> binds ONLY tr-ok-1 and tr-ok-2
    r_prev = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "trash_empty"},
        headers=admin_headers,
    )
    assert r_prev.status_code == 200
    prev = r_prev.json()["data"]
    assert prev["item_count"] == 2
    assert prev["releases_quota_immediately"] is True
    preview_id = prev["preview_id"]

    # After preview: add a brand-new trashed file tr-new-after-preview AND restore tr-ok-2 out of trash
    stateful.files["tr-new-after-preview"] = {
        "id": "tr-new-after-preview",
        "name": "new.png",
        "mimeType": "image/png",
        "size": "999",
        "parents": ["f-out"],
        "trashed": True,
        "explicitlyTrashed": True,
        "ownedByMe": True,
        "capabilities": {"canDelete": True, "canUntrash": True},
    }
    stateful.files["tr-ok-2"]["trashed"] = False

    # Execute with Idempotency-Key -> skips tr-ok-2 (no longer trashed), deletes tr-ok-1, NEVER touches tr-new-after-preview or tr-dir!
    r_exec1 = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": preview_id, "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-trash-1"},
    )
    assert r_exec1.status_code == 200
    job1 = r_exec1.json()["data"]
    assert job1["state"] == "completed"
    assert job1["succeeded_count"] == 1
    assert job1["skipped_count"] == 1
    assert stateful.delete_calls == ["tr-ok-1"]
    assert "tr-new-after-preview" in stateful.files
    assert "tr-dir" in stateful.files
    assert "tr-foreign" in stateful.files

    # Duplicate submit with SAME Idempotency-Key returns same job_id without executing again
    r_exec2 = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": preview_id, "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-trash-1"},
    )
    assert r_exec2.status_code == 200
    assert r_exec2.json()["data"]["job_id"] == job1["job_id"]
    assert stateful.delete_calls == ["tr-ok-1"]

    # Reusing consumed preview_id with a NEW Idempotency-Key is rejected
    r_reused = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": preview_id, "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-trash-2"},
    )
    assert r_reused.status_code == 409
    assert r_reused.json()["code"] == "PREVIEW_ALREADY_CONSUMED"

    # Expired preview is rejected
    r_prev2 = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "trash_empty"},
        headers=admin_headers,
    )
    pid2 = r_prev2.json()["data"]["preview_id"]
    with store.Session.begin() as session:
        row = session.get(DriveCleanupPreviewRow, pid2)
        row.expires_at = utcnow() - timedelta(minutes=1)
    r_exp = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": pid2, "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-exp"},
    )
    assert r_exp.status_code == 409
    assert r_exp.json()["code"] == "PREVIEW_EXPIRED"


def test_phase2_model_offload_transport_timeout_404_semantics_and_startup_reconcile(gov_client, monkeypatch):
    from app.gpu import drive_storage_governance as dsg
    from app.gpu.model_library import ModelLibrary

    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-1", "主力盘")

    repo.create(
        "model_library",
        "owner",
        {
            "display_name": "SDXL Base",
            "filename": "sdxl_base.safetensors",
            "relative_path": "sdxl_base.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "size": 5000,
            "managed_file": True,
            "drive_file_id": "m-file-1",
            "drive_account_id": "acc-1",
            "source": "huggingface",
            "source_url": "https://huggingface.co/stabilityai/sdxl/resolve/main/sdxl_base.safetensors",
            "tags": ["sdxl", "base"],
            "trigger_words": ["masterpiece"],
        },
        record_id="ml-sdxl-1",
    )
    repo.create(
        "model_library",
        "owner",
        {
            "display_name": "Broken Link Model",
            "filename": "broken.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "size": 3000,
            "managed_file": True,
            "drive_file_id": "m-file-2",
            "drive_account_id": "acc-1",
            "source": "huggingface",
            "source_url": "https://huggingface.co/dead/repo/resolve/main/broken.safetensors",
        },
        record_id="ml-broken-1",
    )

    active_tree = {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [{"id": "f-models", "name": "models", "mimeType": FOLDER_MIME}],
        "f-models": [
            {"id": "m-file-1", "name": "sdxl_base.safetensors", "mimeType": "application/octet-stream", "size": "5000"},
            {"id": "m-file-2", "name": "broken.safetensors", "mimeType": "application/octet-stream", "size": "3000"},
        ],
    }
    stateful = _StatefulMockDrive(repo, account_id="acc-1", active_tree=active_tree)
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dsg, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(
        dsg,
        "verify_model_external_source",
        lambda lib, m: (True, None) if m["id"] == "ml-sdxl-1" else (False, "外部源返回 404"),
    )

    # 1. Broken external link is blocked during preview
    r_broken = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "models_offload_remote", "params": {"model_ids": ["ml-broken-1"]}},
        headers=admin_headers,
    )
    assert r_broken.status_code == 409
    assert "404" in r_broken.json()["message"]

    # 2. Inject transport timeout AFTER Drive actually trashes m-file-1
    stateful.transport_fail_ids.add("m-file-1")
    stateful.transport_apply_before_fail = True

    r_prev = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "models_offload_remote", "delete_mode": "trash", "params": {"model_ids": ["ml-sdxl-1"]}},
        headers=admin_headers,
    )
    assert r_prev.status_code == 200
    pid = r_prev.json()["data"]["preview_id"]

    r_exec = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": pid, "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-offload-1"},
    )
    assert r_exec.status_code == 200
    job = r_exec.json()["data"]
    assert job["state"] == "needs_reconcile"
    assert job["uncertain_count"] == 1

    # Model must stay in transitional 'offloading' state and block enqueue()
    mid_row = repo.get("model_library", "ml-sdxl-1", "owner")
    assert mid_row["state"] == "offloading"
    lib = ModelLibrary(repo, "owner")
    try:
        with pytest.raises(Exception):
            lib.enqueue("ml-sdxl-1", "prepare")
    finally:
        lib.close()

    # 3. Simulate unhealthy 404 (credential/root unreachable) during reconcile -> stays needs_reconcile!
    stateful.transport_fail_ids.clear()
    stateful.force_404_ids.add("m-file-1")
    stateful.owner_folder_unhealthy = True
    r_rec_bad = client.post(
        f"/api/gpu/storage/drive/cleanup/jobs/{job['job_id']}/reconcile",
        headers=admin_headers,
    )
    assert r_rec_bad.status_code == 200
    assert r_rec_bad.json()["data"]["state"] == "needs_reconcile"
    assert repo.get("model_library", "ml-sdxl-1", "owner")["state"] == "offloading"

    # 4. Restore healthy owner_folder -> startup reconciler converges to remote_only preserving metadata!
    stateful.force_404_ids.clear()
    stateful.owner_folder_unhealthy = False
    stats = dsg.reconcile_drive_governance_on_startup(store, drive_factory=lambda owner, acct: stateful.build())
    assert stats["jobs_reconciled"] == 1
    final_row = repo.get("model_library", "ml-sdxl-1", "owner")
    assert final_row["state"] == "remote_only"
    assert final_row["drive_file_id"] is None
    assert final_row["tags"] == ["sdxl", "base"]
    assert final_row["trigger_words"] == ["masterpiece"]


def test_phase2_three_state_model_references_and_single_model_offload_fingerprint(gov_client, monkeypatch):
    from app.gpu import drive_storage_governance as dsg

    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-1", "主力盘")

    repo.create(
        "model_library",
        "owner",
        {
            "display_name": "By Filename Match",
            "filename": "hero_model.safetensors",
            "relative_path": "hero_model.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "size": 4000,
            "managed_file": True,
            "drive_file_id": "m-hero",
            "drive_account_id": "acc-1",
            "source": "huggingface",
            "source_url": "https://huggingface.co/org/repo/resolve/main/hero_model.safetensors",
        },
        record_id="ml-hero",
    )
    repo.create(
        "model_library",
        "owner",
        {
            "display_name": "Unused Model",
            "filename": "unused.safetensors",
            "relative_path": "unused.safetensors",
            "model_type": "checkpoints",
            "state": "ready",
            "size": 2000,
            "managed_file": True,
            "drive_file_id": "m-unused",
            "drive_account_id": "acc-1",
            "source": "huggingface",
            "source_url": "https://huggingface.co/org/repo/resolve/main/unused.safetensors",
        },
        record_id="ml-unused",
    )

    models = repo.list("model_library", "owner")
    # Workflow referencing hero_model.safetensors via CheckpointLoaderSimple (matches via resolved_candidate.id!)
    wf_ok = {
        "id": "wf-1",
        "source": "comfy",
        "path": "portrait.json",
        "payload": {
            "1": {
                "class_type": "CheckpointLoaderSimple",
                "inputs": {"ckpt_name": "hero_model.safetensors"},
            }
        },
    }

    # Case A: Clean complete scan -> ml-hero is referenced, ml-unused is unreferenced
    res_clean = dsg.analyze_model_references(repo, "owner", models=models, workflow_docs=[wf_ok])
    assert res_clean["scan_complete"] is True
    assert res_clean["by_model"]["ml-hero"]["reference_state"] == "referenced"
    assert res_clean["by_model"]["ml-hero"]["reference_count"] == 1
    assert res_clean["by_model"]["ml-unused"]["reference_state"] == "unreferenced"

    # Case B: One workflow fails to parse -> ml-hero stays referenced, ml-unused MUST be 'unknown' (not unreferenced!)
    wf_bad = {"id": "wf-bad", "source": "comfy", "path": "corrupt.json", "parse_error": "JSON syntax error"}
    res_partial = dsg.analyze_model_references(repo, "owner", models=models, workflow_docs=[wf_ok, wf_bad])
    assert res_partial["scan_complete"] is False
    assert res_partial["by_model"]["ml-hero"]["reference_state"] == "referenced"
    assert res_partial["by_model"]["ml-unused"]["reference_state"] == "unknown"
    assert res_partial["by_model"]["ml-unused"]["reference_unknown_reason"]

    # Single-model offload endpoint fingerprint validation
    active_tree = {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [{"id": "f-models", "name": "models", "mimeType": FOLDER_MIME}],
        "f-models": [{"id": "m-unused", "name": "unused.safetensors", "mimeType": "application/octet-stream", "size": "2000"}],
    }
    stateful = _StatefulMockDrive(repo, account_id="acc-1", active_tree=active_tree)
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dsg, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dsg, "verify_model_external_source", lambda lib, m: (True, None))

    # Wrong fingerprint rejected with 409
    r_bad_fp = client.post(
        "/api/gpu/model-library/ml-unused/offload-remote",
        json={
            "expected_account_id": "acc-1",
            "expected_drive_file_id": "wrong-file-id",
            "expected_version": 0,
            "delete_mode": "trash",
            "confirmed": True,
        },
        headers={**admin_headers, "Idempotency-Key": "idem-single-bad"},
    )
    assert r_bad_fp.status_code == 409
    assert r_bad_fp.json()["code"] == "FINGERPRINT_MISMATCH"

    # Valid fingerprint succeeds and converts model to remote_only
    r_ok_fp = client.post(
        "/api/gpu/model-library/ml-unused/offload-remote",
        json={
            "expected_account_id": "acc-1",
            "expected_drive_file_id": "m-unused",
            "expected_version": 0,
            "delete_mode": "trash",
            "confirmed": True,
        },
        headers={**admin_headers, "Idempotency-Key": "idem-single-ok"},
    )
    assert r_ok_fp.status_code == 200
    assert r_ok_fp.json()["data"]["state"] == "completed"
    assert repo.get("model_library", "ml-unused", "owner")["state"] == "remote_only"


def test_phase2_alembic_0016_upgrade_from_0015(tmp_path):
    import os
    import sqlite3
    import subprocess
    import sys

    db_file = tmp_path / "alembic_0016.db"
    conn = sqlite3.connect(str(db_file))
    conn.execute("CREATE TABLE alembic_version (version_num VARCHAR(32) NOT NULL PRIMARY KEY)")
    conn.execute("INSERT INTO alembic_version VALUES ('0015_v2_cleanup')")
    conn.commit()
    conn.close()

    env = {**os.environ, "DATABASE_URL": f"sqlite:///{db_file}"}
    res = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "0016_drive_storage_governance"], env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    conn = sqlite3.connect(str(db_file))
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    rev = conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]
    conn.close()
    assert rev == "0016_drive_storage_governance"
    for expected_table in (
        "native_offloaded_outputs",
        "native_output_redirects",
        "drive_cleanup_previews",
        "drive_cleanup_jobs",
        "drive_cleanup_items",
    ):
        assert expected_table in tables


# ---------------------------------------------------------------------------
# Phase 3 Tests: Outputs Summary, Way-A ImgBed Offload Verification, Timeout Reconcile & Idempotent Restore
# ---------------------------------------------------------------------------


def _make_valid_png(color=(20, 120, 220), size=(32, 32)) -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_phase3_outputs_summary_imgbed_offload_verification_and_stripped_separation(gov_client, monkeypatch):
    import hashlib
    from contextlib import contextmanager

    from app import imgbed_routes
    from app.gpu import drive_outputs_governance as dog
    from app.gpu import drive_storage_governance as dsg
    from app.integrations.imgbed import ImgBedError
    from app.storage import native_pinned_thumb_path

    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-1", "主力盘")

    png_ok = _make_valid_png((10, 200, 100), (32, 32))
    png_other = _make_valid_png((200, 10, 10), (32, 32))
    png_stripped = _make_valid_png((80, 80, 220), (32, 32))
    ok_md5 = hashlib.md5(png_ok).hexdigest()
    other_md5 = hashlib.md5(png_other).hexdigest()

    active_tree = {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [{"id": "f-native", "name": "native-comfy", "mimeType": FOLDER_MIME}],
        "f-native": [{"id": "f-out", "name": "output", "mimeType": FOLDER_MIME}],
        "f-out": [
            {"id": "out-ok", "name": "ok.png", "mimeType": "image/png", "size": str(len(png_ok)), "md5Checksum": ok_md5},
            {"id": "out-bad-404", "name": "bad404.png", "mimeType": "image/png", "size": str(len(png_ok)), "md5Checksum": ok_md5},
            {"id": "out-bad-hash", "name": "badhash.png", "mimeType": "image/png", "size": str(len(png_other)), "md5Checksum": other_md5},
            {"id": "out-bad-notimg", "name": "notimg.png", "mimeType": "image/png", "size": "100", "md5Checksum": "deadbeef"},
            {"id": "out-stripped", "name": "stripped.png", "mimeType": "image/png", "size": str(len(png_stripped))},
        ],
    }
    stateful = _StatefulMockDrive(repo, account_id="acc-1", active_tree=active_tree)
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dsg, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dog, "DriveStorage", lambda *a, **kw: stateful.build())

    def _raw_outputs_from_stateful():
        out = []
        for fid in ("out-ok", "out-bad-404", "out-bad-hash", "out-bad-notimg", "out-stripped"):
            f = stateful.files.get(fid)
            if not f or f.get("trashed"):
                continue
            out.append(
                {
                    "id": fid,
                    "filename": f["name"],
                    "subfolder": "2026-12",
                    "path": f"2026-12/{f['name']}",
                    "mime": "image/png",
                    "size": int(f["size"]),
                    "width": 32,
                    "height": 32,
                    "md5": f.get("md5Checksum"),
                    "modified_at": "2026-12-01T10:00:00Z",
                    "created_at": "2026-12-01T10:00:00Z",
                    "account_id": "acc-1",
                    "account_alias": "主力盘",
                    "thumbnail_url": f"/api/gpu/native/outputs/{fid}/thumbnail",
                    "content_url": f"/api/gpu/native/outputs/{fid}/content",
                }
            )
        return out

    monkeypatch.setattr(native_outputs, "_open_drive", lambda r, o, drive=None: (stateful.build(), "acc-1", "主力盘", False))
    monkeypatch.setattr(native_outputs, "_scan_output_tree", lambda *a, **kw: (_raw_outputs_from_stateful(), None, 1700000000.0))

    # Bind ImgBed records
    for fid, mode in [
        ("out-ok", "original"),
        ("out-bad-404", "original"),
        ("out-bad-hash", "original"),
        ("out-bad-notimg", "original"),
        ("out-stripped", "stripped"),
    ]:
        native_outputs.set_native_output_imgbed(
            store,
            "owner",
            fid,
            {
                "remote_id": f"folder/{fid}.png",
                "url": f"https://img.example.com/file/{fid}.png",
                "base_url": "https://img.example.com",
                "mode": mode,
            },
        )

    class _FakeImgBedClient:
        def download_file(self, url: str, *, max_bytes: int, allow_auth: bool = True):
            if "out-ok" in url:
                return png_ok, "image/png"
            if "out-bad-404" in url:
                raise ImgBedError("IMGBED_NOT_FOUND", "404 Not Found", 404)
            if "out-bad-hash" in url:
                return png_ok, "image/png"  # wrong bytes vs other_md5!
            if "out-bad-notimg" in url:
                return b"<html>not an image</html>", "text/html"
            if "out-stripped" in url:
                return png_stripped, "image/png"
            raise ImgBedError("IMGBED_NOT_FOUND", "404", 404)

    @contextmanager
    def _fake_open_client(_store, _owner):
        yield _FakeImgBedClient(), {"base_url": "https://img.example.com"}

    monkeypatch.setattr(imgbed_routes, "_open_client", _fake_open_client)

    # 1. Outputs storage summary distinguishes original vs stripped
    r_sum = client.get("/api/gpu/storage/drive/outputs/summary?account_id=acc-1", headers=admin_headers)
    assert r_sum.status_code == 200
    sdata = r_sum.json()["data"]
    assert sdata["totals"]["drive_count"] == 5
    assert sdata["totals"]["imgbed_original_count"] == 4
    assert sdata["totals"]["imgbed_stripped_count"] == 1

    # 2. Preview offload with default allow_stripped=False excludes out-stripped!
    r_prev = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "outputs_offload_imgbed", "delete_mode": "trash", "params": {"allow_stripped": False}},
        headers=admin_headers,
    )
    assert r_prev.status_code == 200
    prev = r_prev.json()["data"]
    assert prev["item_count"] == 4
    assert prev["stripped_excluded_count"] == 1

    # Execute -> ONLY out-ok succeeds; bad-404, bad-hash, bad-notimg are SKIPPED and stay on Drive!
    r_exec = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": prev["preview_id"], "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-offload-out-1"},
    )
    assert r_exec.status_code == 200
    job = r_exec.json()["data"]
    assert job["succeeded_count"] == 1
    assert job["skipped_count"] == 3
    assert stateful.files["out-ok"]["trashed"] is True
    assert stateful.files["out-bad-404"]["trashed"] is False
    assert stateful.files["out-bad-hash"]["trashed"] is False
    assert stateful.files["out-bad-notimg"]["trashed"] is False
    assert stateful.files["out-stripped"]["trashed"] is False

    # Pinned thumb exists & gallery lists out-ok as drive_offloaded
    assert native_pinned_thumb_path("owner", "out-ok").is_file()
    r_list_off = client.get("/api/gpu/native/outputs?storage=offloaded", headers=admin_headers)
    assert r_list_off.status_code == 200
    off_page = r_list_off.json()["data"]
    assert off_page["offloaded_count"] == 1
    assert [i["id"] for i in off_page["items"]] == ["out-ok"]
    assert off_page["items"][0]["storage_state"] == "drive_offloaded"

    # Thumbnail & content proxy work for drive_offloaded item
    r_thumb = client.get("/api/gpu/native/outputs/out-ok/thumbnail", headers=admin_headers)
    assert r_thumb.status_code == 200
    assert r_thumb.headers["content-type"] == "image/webp"

    r_content = client.get("/api/gpu/native/outputs/out-ok/content", headers=admin_headers)
    assert r_content.status_code == 200
    assert r_content.content == png_ok

    # Deleting ImgBed binding directly on drive_offloaded item is blocked (409) to prevent hollow records
    r_del_ib = client.delete("/api/gpu/native/outputs/out-ok/imgbed", headers=admin_headers)
    assert r_del_ib.status_code == 409
    assert r_del_ib.json()["code"] == "OFFLOADED_IMGBED_PROTECTED"


def test_phase3_offload_transport_timeout_no_rollback_and_idempotent_restore_with_redirect(gov_client, monkeypatch):
    import hashlib
    from contextlib import contextmanager

    from app import imgbed_routes
    from app.gpu import drive_outputs_governance as dog
    from app.gpu import drive_storage_governance as dsg

    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-1", "主力盘")

    png_ok = _make_valid_png((60, 180, 90), (24, 24))
    ok_md5 = hashlib.md5(png_ok).hexdigest()

    active_tree = {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [{"id": "f-native", "name": "native-comfy", "mimeType": FOLDER_MIME}],
        "f-native": [{"id": "f-out", "name": "output", "mimeType": FOLDER_MIME}],
        "f-out": [
            {"id": "f-sub", "name": "2026-12", "mimeType": FOLDER_MIME},
        ],
        "f-sub": [
            {"id": "out-timeout", "name": "timeout.png", "mimeType": "image/png", "size": str(len(png_ok)), "md5Checksum": ok_md5},
        ],
    }
    stateful = _StatefulMockDrive(repo, account_id="acc-1", active_tree=active_tree)
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dsg, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dog, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(native_outputs, "_open_drive", lambda r, o, drive=None: (stateful.build(), "acc-1", "主力盘", False))

    def _scan_live(*a, **kw):
        rows = []
        for fid, f in stateful.files.items():
            if f.get("trashed") or f.get("mimeType") == FOLDER_MIME:
                continue
            rows.append(
                {
                    "id": fid,
                    "filename": f["name"],
                    "subfolder": "2026-12",
                    "path": f"2026-12/{f['name']}",
                    "mime": "image/png",
                    "size": int(f.get("size") or len(png_ok)),
                    "width": 24,
                    "height": 24,
                    "md5": f.get("md5Checksum"),
                    "modified_at": "2026-12-01T10:00:00Z",
                    "created_at": "2026-12-01T10:00:00Z",
                    "account_id": "acc-1",
                    "account_alias": "主力盘",
                    "thumbnail_url": f"/api/gpu/native/outputs/{fid}/thumbnail",
                    "content_url": f"/api/gpu/native/outputs/{fid}/content",
                }
            )
        return rows, None, 1700000000.0

    monkeypatch.setattr(native_outputs, "_scan_output_tree", _scan_live)

    # Mark favorite + ImgBed
    native_outputs._mutate_favorites(store, "owner", lambda s: (s.add("out-timeout") or True))
    native_outputs.set_native_output_imgbed(
        store,
        "owner",
        "out-timeout",
        {"remote_id": "folder/timeout.png", "url": "https://img.example.com/file/timeout.png", "base_url": "https://img.example.com", "mode": "original"},
    )

    class _FakeImgBedClient:
        def download_file(self, url: str, *, max_bytes: int, allow_auth: bool = True):
            return png_ok, "image/png"

    @contextmanager
    def _fake_open_client(_store, _owner):
        yield _FakeImgBedClient(), {"base_url": "https://img.example.com"}

    monkeypatch.setattr(imgbed_routes, "_open_client", _fake_open_client)

    # 1. Inject transport timeout during Drive delete (Drive actually trashes out-timeout!)
    stateful.transport_fail_ids.add("out-timeout")
    stateful.transport_apply_before_fail = True

    r_prev = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={
            "account_id": "acc-1",
            "action": "outputs_offload_imgbed",
            "delete_mode": "trash",
            "params": {"include_favorited": True},
        },
        headers=admin_headers,
    )
    assert r_prev.status_code == 200
    r_exec = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": r_prev.json()["data"]["preview_id"], "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-out-timeout"},
    )
    assert r_exec.status_code == 200
    job = r_exec.json()["data"]
    assert job["state"] == "needs_reconcile"

    # Offloaded DB record MUST NOT have been rolled back/deleted!
    rec = dog.get_offloaded_output(store, "owner", "out-timeout")
    assert rec is not None
    assert rec["state"] == "offloading"

    # 2. Reconcile confirms Drive trashed -> advances to 'offloaded'
    stateful.transport_fail_ids.clear()
    r_rec = client.post(f"/api/gpu/storage/drive/cleanup/jobs/{job['job_id']}/reconcile", headers=admin_headers)
    assert r_rec.status_code == 200
    assert r_rec.json()["data"]["state"] == "completed"
    rec2 = dog.get_offloaded_output(store, "owner", "out-timeout")
    assert rec2 is not None and rec2["state"] == "offloaded"

    # 3. Restore to Drive: simulate first attempt uploads with token then fails -> retry reuses uploaded file!
    uploaded_by_token: dict[str, dict] = {}
    upload_calls = 0

    def _fake_find(storage, parent_fid, token):
        return uploaded_by_token.get(token)

    def _fake_upload(storage, *, parent_folder_id, filename, mime, content, app_properties):
        nonlocal upload_calls
        upload_calls += 1
        token = app_properties["studio_restore_token"]
        new_id = "out-restored-new-1"
        file_obj = {
            "id": new_id,
            "name": filename,
            "mimeType": mime,
            "size": str(len(content)),
            "parents": [parent_folder_id],
            "trashed": False,
            "appProperties": app_properties,
        }
        uploaded_by_token[token] = file_obj
        stateful.files[new_id] = file_obj
        if upload_calls == 1:
            # Simulate response lost right after Drive persisted the upload!
            raise DriveError("simulated upload timeout after Drive persisted file")
        return file_obj

    monkeypatch.setattr(dog, "_find_restored_file_by_token", _fake_find)
    monkeypatch.setattr(dog, "_upload_image_multipart_with_app_properties", _fake_upload)

    # First restore call fails after remote upload persisted
    r_rst1 = client.post("/api/gpu/native/outputs/out-timeout/restore-drive", headers=admin_headers)
    assert r_rst1.status_code == 422
    assert upload_calls == 1

    # Second restore retry finds existing file via studio_restore_token -> reuses it, ZERO duplicate upload!
    r_rst2 = client.post("/api/gpu/native/outputs/out-timeout/restore-drive", headers=admin_headers)
    assert r_rst2.status_code == 200
    rst = r_rst2.json()["data"]
    assert rst["restored"] is True
    assert rst["reused_existing_upload"] is True
    assert rst["new_file_id"] == "out-restored-new-1"
    assert upload_calls == 1  # Never uploaded a duplicate!

    # Favorites & ImgBed migrated atomically, old_file_id redirects to new_file_id!
    assert "out-restored-new-1" in native_outputs._load_favorites(store, "owner")
    assert "out-timeout" not in native_outputs._load_favorites(store, "owner")
    assert native_outputs.get_native_output_imgbed(store, "owner", "out-restored-new-1") is not None
    assert dog.resolve_output_redirect(store, "owner", "out-timeout") == "out-restored-new-1"
    assert dog.get_offloaded_output(store, "owner", "out-timeout") is None


# ---------------------------------------------------------------------------
# Phase 4 Tests: native-comfy/input Online Protection & studio_other Parent-Chain Cleanup
# ---------------------------------------------------------------------------


def test_phase4_misc_input_online_protection_and_studio_other_cleanup(gov_client, monkeypatch):
    from app.gpu import drive_storage_governance as dsg

    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-1", "主力盘")

    active_tree = {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [
            {"id": "f-native", "name": "native-comfy", "mimeType": FOLDER_MIME},
            {"id": "f-rc", "name": "runtime-cache", "mimeType": FOLDER_MIME},
        ],
        "f-native": [
            {"id": "f-in", "name": "input", "mimeType": FOLDER_MIME},
            {"id": "f-env", "name": "env-cache", "mimeType": FOLDER_MIME},
            {"id": "f-plg", "name": "plugins", "mimeType": FOLDER_MIME},
        ],
        "f-in": [
            {"id": "in-ref-1", "name": "pose.png", "mimeType": "image/png", "size": "1200"},
        ],
        "f-env": [
            {"id": "env-1", "name": "env.tar.gz", "mimeType": "application/gzip", "size": "4000"},
        ],
        "f-plg": [
            {"id": "plg-1", "name": "node.tar.gz", "mimeType": "application/gzip", "size": "800"},
        ],
        "f-rc": [
            {"id": "rc-old-1", "name": "stale.bin", "mimeType": "application/octet-stream", "size": "900"},
        ],
    }
    stateful = _StatefulMockDrive(repo, account_id="acc-1", active_tree=active_tree)
    monkeypatch.setattr(drive_usage, "DriveStorage", lambda *a, **kw: stateful.build())
    monkeypatch.setattr(dsg, "DriveStorage", lambda *a, **kw: stateful.build())

    # 1. Active native ComfyUI instance -> /misc reports runtime_active=True and preview blocks native_input_cleanup!
    repo.create(
        "instances",
        "owner",
        {"instance_pool": "native", "state": "ready", "runtime_deleted": False, "account_id": "acc-1"},
        record_id="inst-native-online",
    )
    r_misc = client.get("/api/gpu/storage/drive/misc?account_id=acc-1&refresh=true", headers=admin_headers)
    assert r_misc.status_code == 200
    mdata = r_misc.json()["data"]
    assert mdata["runtime_active"] is True
    assert mdata["native_input"]["total_count"] == 1
    assert mdata["studio_other"]["total_count"] == 1
    assert mdata["studio_other"]["by_subdir"][0]["sub_dir"] == "runtime-cache"
    assert mdata["env_cache"]["bytes"] == 4000
    assert mdata["plugins"]["bytes"] == 800

    r_blocked = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "native_input_cleanup", "params": {"file_ids": ["in-ref-1"]}},
        headers=admin_headers,
    )
    assert r_blocked.status_code == 409
    assert r_blocked.json()["code"] == "RUNTIME_ACTIVE_PROTECTED"

    # 2. Stop native instance -> native_input_cleanup succeeds with parent-chain verification
    repo.update("instances", "inst-native-online", {"state": "stopped", "runtime_deleted": True}, "owner")
    r_in_prev = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "native_input_cleanup", "delete_mode": "trash", "params": {"file_ids": ["in-ref-1"]}},
        headers=admin_headers,
    )
    assert r_in_prev.status_code == 200
    r_in_exec = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": r_in_prev.json()["data"]["preview_id"], "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-input-clean-1"},
    )
    assert r_in_exec.status_code == 200
    assert r_in_exec.json()["data"]["succeeded_count"] == 1
    assert stateful.files["in-ref-1"]["trashed"] is True

    # 3. studio_other_cleanup cleans runtime-cache/stale.bin permanently when selected
    r_oth_prev = client.post(
        "/api/gpu/storage/drive/cleanup/preview",
        json={"account_id": "acc-1", "action": "studio_other_cleanup", "delete_mode": "permanent", "params": {"file_ids": ["rc-old-1"]}},
        headers=admin_headers,
    )
    assert r_oth_prev.status_code == 200
    r_oth_exec = client.post(
        "/api/gpu/storage/drive/cleanup/execute",
        json={"preview_id": r_oth_prev.json()["data"]["preview_id"], "confirmed": True},
        headers={**admin_headers, "Idempotency-Key": "idem-other-clean-1"},
    )
    assert r_oth_exec.status_code == 200
    assert r_oth_exec.json()["data"]["succeeded_count"] == 1
    assert "rc-old-1" not in stateful.files


def test_drive_storage_accounts_excludes_archived_without_legacy_fallback(gov_client):
    client, store, _, admin_headers, _ = gov_client
    repo = Repository(store)
    _seed_drive_account(repo, "acc-arch-only", "归档小号", enabled=False, archived=True, auth_state="not_connected")

    r_accts = client.get("/api/gpu/storage/drive/accounts", headers=admin_headers)
    assert r_accts.status_code == 200
    data = r_accts.json()["data"]
    assert data["accounts"] == []
    assert data["recommended_account_id"] is None




