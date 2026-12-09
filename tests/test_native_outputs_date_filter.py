"""Tests for Native ComfyUI outputs date-range filtering and pagination."""

from __future__ import annotations

import pytest
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import native_outputs
from app.gpu.repository import Repository

from tests.test_native_outputs_incremental_sync import (
    _ChangesAwareMockDrive,
    _base_tree,
    _make_drive,
)


def _seed_dated_outputs(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    tree = _base_tree()
    tree["f-out"] = [
        {
            "id": "img-dec09-utc",
            "name": "dec09.png",
            "mimeType": "image/png",
            "size": "100",
            # 2026-12-08T18:00:00Z -> 2026-12-09 02:00:00 in Asia/Shanghai
            "modifiedTime": "2026-12-08T18:00:00Z",
            "createdTime": "2026-12-08T18:00:00Z",
        },
        {
            "id": "img-dec08",
            "name": "dec08.png",
            "mimeType": "image/png",
            "size": "100",
            "modifiedTime": "2026-12-08T10:00:00Z",
            "createdTime": "2026-12-08T10:00:00Z",
        },
        {
            "id": "img-dec05",
            "name": "dec05.png",
            "mimeType": "image/png",
            "size": "100",
            "modifiedTime": "2026-12-05T06:00:00Z",
            "createdTime": "2026-12-05T06:00:00Z",
        },
        {
            "id": "img-nov20",
            "name": "nov20.png",
            "mimeType": "image/png",
            "size": "100",
            "modifiedTime": "2026-11-20T06:00:00Z",
            "createdTime": "2026-11-20T06:00:00Z",
        },
    ]
    mock = _ChangesAwareMockDrive(tree)
    drive = _make_drive(repo, mock)
    return repo, drive


def test_list_native_outputs_filters_by_studio_timezone_date_range_and_paginates(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "studio_timezone", "Asia/Shanghai")
    native_outputs.invalidate_native_outputs_cache()
    repo, drive = _seed_dated_outputs(tmp_path)

    all_res = native_outputs.list_native_outputs(repo, "owner", drive=drive)
    assert all_res["connected"] is True
    assert all_res["total"] == 4
    assert all_res["total_all"] == 4
    assert isinstance(all_res["local_date"], str) and len(all_res["local_date"]) == 10

    # Single-day filter hits the item whose UTC timestamp crosses midnight into Dec 9 in Asia/Shanghai
    dec09 = native_outputs.list_native_outputs(
        repo, "owner", start_date="2026-12-09", end_date="2026-12-09", drive=drive,
    )
    assert [it["id"] for it in dec09["items"]] == ["img-dec09-utc"]
    assert dec09["total"] == 1
    assert dec09["total_all"] == 4

    # Closed range + pagination (page 1 & page 2 with limit=2)
    page1 = native_outputs.list_native_outputs(
        repo, "owner", start_date="2026-12-05", end_date="2026-12-09", limit=2, offset=0, drive=drive,
    )
    assert [it["id"] for it in page1["items"]] == ["img-dec09-utc", "img-dec08"]
    assert page1["total"] == 3
    assert page1["has_more"] is True

    page2 = native_outputs.list_native_outputs(
        repo, "owner", start_date="2026-12-05", end_date="2026-12-09", limit=2, offset=2, drive=drive,
    )
    assert [it["id"] for it in page2["items"]] == ["img-dec05"]
    assert page2["total"] == 3
    assert page2["has_more"] is False

    # Open-ended start_date and end_date
    since_dec08 = native_outputs.list_native_outputs(repo, "owner", start_date="2026-12-08", drive=drive)
    assert [it["id"] for it in since_dec08["items"]] == ["img-dec09-utc", "img-dec08"]

    until_dec05 = native_outputs.list_native_outputs(repo, "owner", end_date="2026-12-05", drive=drive)
    assert [it["id"] for it in until_dec05["items"]] == ["img-dec05", "img-nov20"]

    # Invalid range raises 422 INVALID_DATE_RANGE
    with pytest.raises(APIError) as exc_info:
        native_outputs.list_native_outputs(
            repo, "owner", start_date="2026-12-10", end_date="2026-12-05", drive=drive,
        )
    assert exc_info.value.code == "INVALID_DATE_RANGE"
    assert exc_info.value.status == 422


def test_list_outputs_route_validates_date_range_and_passes_params(gpu_client, monkeypatch):
    client, _store, _user, _project, headers = gpu_client
    captured: list[dict] = []

    def _fake_list(_repo, _owner_id, **kwargs):
        captured.append(kwargs)
        return {
            "connected": True,
            "account_id": "acc-1",
            "account_alias": "demo",
            "items": [],
            "total": 0,
            "total_all": 0,
            "subfolders": [],
            "workflow_counts": [],
            "origin_counts": {"create": 0, "canvas": 0, "external": 0, "unknown": 0},
            "has_more": False,
            "cached_at": 0.0,
            "local_date": "2026-12-09",
            "syncing": False,
        }

    monkeypatch.setattr(native_outputs, "list_native_outputs", _fake_list)

    ok_resp = client.get(
        "/api/gpu/native/outputs",
        params={"limit": 24, "offset": 48, "start_date": "2026-12-01", "end_date": "2026-12-09"},
        headers=headers,
    )
    assert ok_resp.status_code == 200
    assert captured[-1]["limit"] == 24
    assert captured[-1]["offset"] == 48
    assert captured[-1]["start_date"] == "2026-12-01"
    assert captured[-1]["end_date"] == "2026-12-09"

    bad_resp = client.get(
        "/api/gpu/native/outputs",
        params={"start_date": "2026-12-10", "end_date": "2026-12-01"},
        headers=headers,
    )
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"]["code"] == "INVALID_DATE_RANGE"
