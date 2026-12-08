"""Tests for Native ComfyUI Drive outputs SQLite persistence, output/ subtree scan,
Google Drive Changes API incremental sync, and Stale-While-Revalidate behavior."""

from __future__ import annotations

import threading
import time
from typing import Any

import httpx
import pytest
from app.config import settings
from app.db import Store
from app.gpu import native_outputs
from app.gpu.drive import FOLDER_MIME, DriveStorage
from app.gpu.google import GoogleService
from app.gpu.repository import Repository


class _FakeGoogle(GoogleService):
    def __init__(self):
        pass

    def access_token(self, purpose: str = "drive") -> str:
        return "fake-drive-token"

    def status(self):
        return {"drive": {"connected": True}, "colab": {"connected": False}}


class _ChangesAwareMockDrive:
    """In-memory Google Drive v3 mock supporting folder-scoped queries AND Changes API."""

    def __init__(self, tree: dict[str, list[dict[str, Any]]], *, start_token: str = "tok-1"):
        self.tree = tree
        self.start_token = start_token
        self.changes_by_token: dict[str, dict[str, Any]] = {}
        self.changes_status_override: dict[str, int] = {}
        self.requests: list[tuple[str, str, dict[str, str]]] = []
        self.trashed: set[str] = set()
        self.changes_delay: float = 0.0
        self.changes_event = threading.Event()

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        self.requests.append((request.method, path, params))

        if path.endswith("/changes/startPageToken") and request.method == "GET":
            return httpx.Response(200, json={"kind": "drive#startPageToken", "startPageToken": self.start_token})

        if path.endswith("/changes") and request.method == "GET":
            if self.changes_delay > 0:
                time.sleep(self.changes_delay)
            token = params.get("pageToken", "")
            status_override = self.changes_status_override.get(token)
            if status_override is not None:
                return httpx.Response(status_override, json={"error": {"code": status_override}})
            resp_payload = self.changes_by_token.get(token)
            self.changes_event.set()
            if resp_payload is None:
                return httpx.Response(200, json={"changes": [], "newStartPageToken": token})
            return httpx.Response(200, json=resp_payload)

        if path.endswith("/files") and request.method == "GET":
            q = params.get("q", "")
            for parent_id, entries in self.tree.items():
                if f"'{parent_id}' in parents" in q:
                    matched = [
                        {**e, "parents": [parent_id]}
                        for e in entries
                        if e["id"] not in self.trashed
                    ]
                    if "name = '" in q:
                        target_name = q.split("name = '", 1)[1].split("'", 1)[0]
                        matched = [e for e in matched if e["name"] == target_name]
                    if f"mimeType = '{FOLDER_MIME}'" in q:
                        matched = [e for e in matched if e["mimeType"] == FOLDER_MIME]
                    return httpx.Response(200, json={"files": matched})
            return httpx.Response(200, json={"files": []})

        if "/files/" in path:
            fid = path.rsplit("/files/", 1)[1]
            if request.method == "PATCH":
                self.trashed.add(fid)
                return httpx.Response(200, json={"id": fid, "trashed": True})
            if request.method == "GET":
                for parent_id, entries in self.tree.items():
                    for entry in entries:
                        if entry["id"] == fid and fid not in self.trashed:
                            return httpx.Response(200, json={**entry, "parents": [parent_id], "trashed": False})
                return httpx.Response(404)

        return httpx.Response(404)


def _make_drive(repo: Repository, mock: _ChangesAwareMockDrive, account_id: str = "acc-drive") -> DriveStorage:
    client = httpx.Client(transport=httpx.MockTransport(mock.handler))
    return DriveStorage(
        {"id": "test", "owner_id": "owner"},
        repo,
        account_id=account_id,
        client=client,
        google=_FakeGoogle(),
    )


def _base_tree() -> dict[str, list[dict[str, Any]]]:
    return {
        "root": [{"id": "f-root", "name": "AI-Studio", "mimeType": FOLDER_MIME}],
        "f-root": [{"id": "f-owner", "name": "owner", "mimeType": FOLDER_MIME}],
        "f-owner": [
            {"id": "f-models", "name": "models", "mimeType": FOLDER_MIME},
            {"id": "f-native", "name": "native-comfy", "mimeType": FOLDER_MIME},
        ],
        "f-models": [
            {"id": "model-1", "name": "flux.safetensors", "mimeType": "application/octet-stream", "size": "999999"},
        ],
        "f-native": [
            {"id": "f-plugins", "name": "plugins", "mimeType": FOLDER_MIME},
            {"id": "f-out", "name": "output", "mimeType": FOLDER_MIME},
        ],
        "f-plugins": [
            {"id": "plugin-1", "name": "pack.tar.gz", "mimeType": "application/gzip", "size": "1234"},
        ],
        "f-out": [
            {"id": "f-sub", "name": "2026-12-07", "mimeType": FOLDER_MIME},
            {
                "id": "img-root",
                "name": "root_0001.png",
                "mimeType": "image/png",
                "size": "1024",
                "md5Checksum": "md5-root",
                "modifiedTime": "2026-12-07T10:00:00Z",
                "imageMediaMetadata": {"width": 512, "height": 512},
            },
        ],
        "f-sub": [
            {
                "id": "img-sub",
                "name": "sub_0001.png",
                "mimeType": "image/png",
                "size": "2048",
                "md5Checksum": "md5-sub",
                "modifiedTime": "2026-12-07T11:00:00Z",
                "imageMediaMetadata": {"width": 768, "height": 1024},
            },
        ],
    }


def test_subtree_only_scan_and_changes_api_incremental_sync(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    native_outputs.invalidate_native_outputs_cache()

    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    mock = _ChangesAwareMockDrive(_base_tree(), start_token="tok-1")
    mock_drive = _make_drive(repo, mock)
    monkeypatch.setattr(
        native_outputs,
        "_open_drive",
        lambda r, owner, drive=None, _d=mock_drive: (drive or _d, "acc-drive", "主盘", False),
    )

    try:
        # 1. Cold start: must scan ONLY output/ subtree (never q="trashed = false", never models/ or plugins/).
        first = native_outputs.list_native_outputs(repo, "owner")
        assert first["connected"] is True
        assert first["syncing"] is False
        assert first["sync_mode"] == "subtree"
        assert [item["id"] for item in first["items"]] == ["img-sub", "img-root"]

        file_queries = [params.get("q", "") for _, path, params in mock.requests if path.endswith("/files")]
        assert all(q.strip() != "trashed = false" for q in file_queries)
        assert not any("f-models" in q or "f-plugins" in q for q in file_queries)
        assert any(path.endswith("/changes/startPageToken") for _, path, _ in mock.requests)

        # Persisted SQLite snapshot should exist with start_token="tok-1" and folders map.
        snap = native_outputs._load_persisted_snapshot(store, "owner", "acc-drive")
        assert snap is not None
        assert snap["change_page_token"] == "tok-1"
        assert snap["output_folder_id"] == "f-out"
        assert "f-sub" in snap["folders"]

        # 2. Prepare Drive changes for tok-1 -> tok-2:
        #    - new image in output root
        #    - rename f-sub -> 2026-12-07-renamed (img-sub path updates automatically)
        #    - move in brand-new folder f-moved-in with pre-existing image inside
        #    - trash img-root
        #    - unrelated change in f-models (ignored)
        mock.tree["f-moved-in"] = [
            {
                "id": "img-moved-in",
                "name": "legacy.png",
                "mimeType": "image/png",
                "size": "4096",
                "md5Checksum": "md5-moved",
                "modifiedTime": "2026-12-08T08:00:00Z",
                "imageMediaMetadata": {"width": 1024, "height": 1024},
            }
        ]
        mock.changes_by_token["tok-1"] = {
            "newStartPageToken": "tok-2",
            "changes": [
                {
                    "fileId": "img-new",
                    "removed": False,
                    "file": {
                        "id": "img-new",
                        "name": "fresh_0001.png",
                        "mimeType": "image/png",
                        "size": "3000",
                        "parents": ["f-out"],
                        "trashed": False,
                        "md5Checksum": "md5-new",
                        "modifiedTime": "2026-12-08T09:00:00Z",
                        "imageMediaMetadata": {"width": 832, "height": 1216},
                    },
                },
                {
                    "fileId": "f-sub",
                    "removed": False,
                    "file": {
                        "id": "f-sub",
                        "name": "2026-12-07-renamed",
                        "mimeType": FOLDER_MIME,
                        "parents": ["f-out"],
                        "trashed": False,
                    },
                },
                {
                    "fileId": "f-moved-in",
                    "removed": False,
                    "file": {
                        "id": "f-moved-in",
                        "name": "moved-pack",
                        "mimeType": FOLDER_MIME,
                        "parents": ["f-out"],
                        "trashed": False,
                    },
                },
                {
                    "fileId": "img-root",
                    "removed": False,
                    "file": {
                        "id": "img-root",
                        "name": "root_0001.png",
                        "mimeType": "image/png",
                        "parents": ["f-out"],
                        "trashed": True,
                    },
                },
                {
                    "fileId": "model-2",
                    "removed": False,
                    "file": {
                        "id": "model-2",
                        "name": "extra.safetensors",
                        "mimeType": "application/octet-stream",
                        "parents": ["f-models"],
                        "trashed": False,
                    },
                },
            ],
        }
        mock.requests.clear()

        # 3. Refresh must use Changes API incremental sync (NO rescan of f-out or f-sub!).
        second = native_outputs.list_native_outputs(repo, "owner", refresh=True)
        assert second["sync_mode"] == "incremental"
        assert second["syncing"] is False
        assert [item["id"] for item in second["items"]] == ["img-new", "img-moved-in", "img-sub"]

        by_id = {item["id"]: item for item in second["items"]}
        assert by_id["img-sub"]["subfolder"] == "2026-12-07-renamed"
        assert by_id["img-sub"]["path"] == "2026-12-07-renamed/sub_0001.png"
        assert by_id["img-moved-in"]["subfolder"] == "moved-pack"
        assert by_id["img-moved-in"]["path"] == "moved-pack/legacy.png"

        assert any(path.endswith("/changes") for _, path, _ in mock.requests)
        delta_file_queries = [params.get("q", "") for _, path, params in mock.requests if path.endswith("/files")]
        # Only the newly attached folder `f-moved-in` was scanned; `f-out` and `f-sub` were NOT rescanned!
        assert len(delta_file_queries) == 1
        assert "'f-moved-in' in parents" in delta_file_queries[0]

        snap2 = native_outputs._load_persisted_snapshot(store, "owner", "acc-drive")
        assert snap2 is not None
        assert snap2["change_page_token"] == "tok-2"

        # 4. Expired pageToken (HTTP 410) gracefully falls back to targeted output/ subtree scan.
        mock.changes_status_override["tok-2"] = 410
        mock.start_token = "tok-fresh"
        mock.requests.clear()
        third = native_outputs.list_native_outputs(repo, "owner", refresh=True)
        assert third["sync_mode"] == "subtree"
        snap3 = native_outputs._load_persisted_snapshot(store, "owner", "acc-drive")
        assert snap3 is not None
        assert snap3["change_page_token"] == "tok-fresh"
    finally:
        mock_drive.client.close()
        native_outputs.invalidate_native_outputs_cache()
        store.engine.dispose()


def test_sqlite_persistence_swr_and_cold_restart_thumbnail_fast_path(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    native_outputs.invalidate_native_outputs_cache()

    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    mock = _ChangesAwareMockDrive(_base_tree(), start_token="tok-10")
    mock_drive = _make_drive(repo, mock)
    monkeypatch.setattr(
        native_outputs,
        "_open_drive",
        lambda r, owner, drive=None, _d=mock_drive: (drive or _d, "acc-drive", "主盘", False),
    )

    try:
        # 1. Initial sync builds persisted snapshot in SQLite.
        initial = native_outputs.list_native_outputs(repo, "owner")
        assert [i["id"] for i in initial["items"]] == ["img-sub", "img-root"]

        # Create local disk thumbnail for img-sub.
        thumb_path = native_outputs._thumb_path("owner", "img-sub", "md5-sub")
        thumb_path.write_bytes(b"RIFF\x00\x00\x00\x00WEBP")

        # 2. Simulate server restart + expired TTL: clear in-memory caches and backdate SQLite snapshot.
        native_outputs.invalidate_native_outputs_cache()
        key = native_outputs._snapshot_key("owner", "acc-drive")
        row = store.get("settings", key, "owner")
        assert row is not None
        store.update("settings", key, {**row, "synced_at": time.time() - 600.0}, "owner")

        # 3. Verify disk thumbnail fast path works immediately after restart without calling Drive!
        mock.requests.clear()
        orig_open_drive = native_outputs._open_drive
        monkeypatch.setattr(native_outputs, "_open_drive", native_outputs._DEFAULT_OPEN_DRIVE)
        monkeypatch.setattr(native_outputs, "resolve_owner_drive_account", lambda *_: ("acc-drive", "主盘"))
        drive_ctor_calls = 0

        def _fail_if_opened(*_a, **_kw):
            nonlocal drive_ctor_calls
            drive_ctor_calls += 1
            raise AssertionError("DriveStorage should not be opened on persisted thumbnail fast path")

        monkeypatch.setattr(native_outputs, "DriveStorage", _fail_if_opened)
        thumb_bytes, ctype = native_outputs.get_native_output_thumbnail(repo, "owner", "img-sub")
        assert ctype == "image/webp"
        assert thumb_bytes.startswith(b"RIFF")
        assert drive_ctor_calls == 0

        # Restore mock _open_drive for SWR test.
        monkeypatch.setattr(native_outputs, "_open_drive", orig_open_drive)

        # 4. Prepare incremental addition for background sync.
        mock.changes_delay = 0.08
        mock.changes_by_token["tok-10"] = {
            "newStartPageToken": "tok-11",
            "changes": [
                {
                    "fileId": "img-bg-new",
                    "removed": False,
                    "file": {
                        "id": "img-bg-new",
                        "name": "bg_sync.png",
                        "mimeType": "image/png",
                        "size": "512",
                        "parents": ["f-out"],
                        "trashed": False,
                        "md5Checksum": "md5-bg",
                        "modifiedTime": "2026-12-08T12:00:00Z",
                    },
                }
            ],
        }
        native_outputs.invalidate_native_outputs_cache()
        mock.changes_event.clear()

        # First call returns persisted snapshot IMMEDIATELY (SWR) with syncing=True!
        t0 = time.monotonic()
        stale_resp = native_outputs.list_native_outputs(repo, "owner")
        elapsed = time.monotonic() - t0
        assert elapsed < 0.06
        assert stale_resp["sync_mode"] == "stale_cache"
        assert stale_resp["syncing"] is True
        assert [i["id"] for i in stale_resp["items"]] == ["img-sub", "img-root"]

        # Wait for background incremental sync to complete.
        assert mock.changes_event.wait(timeout=3.0)
        deadline = time.monotonic() + 3.0
        fresh_resp = None
        while time.monotonic() < deadline:
            fresh_resp = native_outputs.list_native_outputs(repo, "owner")
            if not fresh_resp["syncing"] and fresh_resp["sync_mode"] == "cache":
                break
            time.sleep(0.02)
        assert fresh_resp is not None
        assert fresh_resp["syncing"] is False
        assert fresh_resp["sync_mode"] == "cache"
        assert [i["id"] for i in fresh_resp["items"]] == ["img-bg-new", "img-sub", "img-root"]

        # 5. Trashing an item removes it from SQLite snapshot while keeping change_page_token intact.
        native_outputs.trash_native_output(repo, "owner", "img-root")
        snap_after_trash = native_outputs._load_persisted_snapshot(store, "owner", "acc-drive")
        assert snap_after_trash is not None
        assert snap_after_trash["change_page_token"] == "tok-11"
        assert "img-root" not in [i["id"] for i in snap_after_trash["items"]]

        # 6. Disconnecting Google Drive clears both memory cache and persisted SQLite snapshot.
        repo.create(
            "credentials",
            "owner",
            {
                "provider": "google",
                "purpose": "drive",
                "account_id": "acc-drive",
                "revoked": False,
                "encrypted_access_token": "x",
                "encrypted_refresh_token": "y",
            },
        )
        assert GoogleService(repo, "owner", account_id="acc-drive").disconnect("drive", revoke_remote=False) is True
        assert native_outputs._load_persisted_snapshot(store, "owner", "acc-drive") is None
    finally:
        mock_drive.client.close()
        native_outputs.invalidate_native_outputs_cache()
        store.engine.dispose()
