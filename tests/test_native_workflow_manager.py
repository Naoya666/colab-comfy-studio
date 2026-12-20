"""Tests for Native ComfyUI Workflow Manager backend: rich metadata, cover cleanup, read, fetch-url & online/offline import."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.common import APIError
from app.config import settings
from app.db import Store
from app.gpu import native, native_workflow_prefs, native_workspace
from app.gpu.repository import Repository
from app.main import app as studio_app
from app.studio_sessions import issue_studio_session
from starlette.testclient import TestClient

SAMPLE_UI_GRAPH: dict[str, Any] = {
    "last_node_id": 2,
    "last_link_id": 1,
    "nodes": [
        {"id": 1, "type": "CheckpointLoaderSimple", "pos": [0, 0], "widgets_values": ["demo.safetensors"]},
        {"id": 2, "type": "SaveImage", "pos": [400, 0], "widgets_values": ["output"]},
    ],
    "links": [],
    "groups": [],
    "config": {},
    "extra": {},
    "version": 0.4,
}

SAMPLE_API_GRAPH: dict[str, Any] = {
    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": "demo.safetensors"}},
    "2": {"class_type": "CLIPTextEncode", "inputs": {"text": "sunset", "clip": ["1", 1]}},
}


class FakeWorkspaceDrive:
    """In-memory _WorkspaceDrive double supporting folder traversal and JSON read/write."""

    def __init__(self):
        self.folders: dict[tuple[str, str], str] = {}
        self.files: dict[tuple[str, str], dict[str, Any]] = {}
        self.by_id: dict[str, dict[str, Any]] = {}
        self._seq = 1

    def _next_id(self, prefix: str) -> str:
        val = f"{prefix}-{self._seq}"
        self._seq += 1
        return val

    def find_owner_folder(self, *, create: bool = False) -> str | None:
        return self.find_child_folder("root", "owner", create=create)

    def find_native_subdir_folder(self, owner_fid: str, *, create: bool = False) -> str | None:
        from app.gpu.native_drive_scope import native_drive_subdir

        return self.find_child_folder(owner_fid, native_drive_subdir(), create=create)

    def find_child_folder(self, parent_id: str, name: str, *, create: bool = False) -> str | None:
        key = (parent_id, name)
        if key in self.folders:
            return self.folders[key]
        if not create:
            return None
        fid = self._next_id("dir")
        self.folders[key] = fid
        return fid

    def find_folder_path(self, parent_id: str, segments: tuple[str, ...], *, create: bool = False) -> str | None:
        cur = parent_id
        for seg in segments:
            nxt = self.find_child_folder(cur, seg, create=create)
            if nxt is None:
                return None
            cur = nxt
        return cur

    def find_files_by_name(self, parent_id: str, name: str) -> list[dict[str, Any]]:
        item = self.files.get((parent_id, name))
        return [item] if item else []

    def download_json(self, file_id: str, **_kw) -> Any:
        return json.loads(self.by_id[file_id]["raw"].decode("utf-8"))

    def write_json_inplace(self, parent_id: str, name: str, data: Any) -> str:
        raw = json.dumps(data, ensure_ascii=False, indent=2).encode("utf-8")
        existing = self.files.get((parent_id, name))
        fid = existing["id"] if existing else self._next_id("file")
        meta = {"id": fid, "name": name, "size": str(len(raw)), "raw": raw, "modifiedTime": "2026-12-08T12:00:00Z"}
        self.files[(parent_id, name)] = meta
        self.by_id[fid] = meta
        return fid


class _FakeStorage:
    def close(self) -> None:
        pass


class _FakeWriteLease:
    def ensure_held(self) -> None:
        pass

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _setup_app(tmp_path: Path, monkeypatch) -> tuple[Repository, dict[str, str]]:
    store = Store(f"sqlite:///{tmp_path / 'studio.db'}")
    repo = Repository(store)
    monkeypatch.setattr(settings, "studio_password", "test-native-wf-manager-pw")
    monkeypatch.setattr(settings, "session_secret", "test-native-wf-manager-secret-0123456789")
    monkeypatch.setattr(studio_app.state, "store", store, raising=False)
    monkeypatch.setattr(studio_app.state, "repo", repo, raising=False)
    token, _ = issue_studio_session(store)
    return repo, {"Authorization": f"Bearer {token}"}


def test_rich_metadata_crud_archived_enrichment_and_asset_delete_cover_cleanup(tmp_path: Path, monkeypatch):
    repo, headers = _setup_app(tmp_path, monkeypatch)
    owner_id = "owner"

    # Save rich metadata fields across two accounts referencing the same cover asset.
    res = native_workflow_prefs.update_prefs(
        repo,
        owner_id,
        {
            "add_category": "Flux",
            "items": [
                {
                    "source": "comfy",
                    "path": "flux/portrait.json",
                    "category": "Flux",
                    "display_name": "Flux 写实人像",
                    "description": "推荐 1024x1024，20 步 Euler",
                    "cover_asset_id": "asset-cover-1",
                    "llm_prompt_notes": "使用自然语言长句描述光线与景深",
                    "favorite": True,
                }
            ],
        },
        drive_account_id="acc-1",
    )
    item = res["items"]["comfy:flux/portrait.json"]
    assert item["display_name"] == "Flux 写实人像"
    assert item["description"] == "推荐 1024x1024，20 步 Euler"
    assert item["cover_asset_id"] == "asset-cover-1"
    assert item["llm_prompt_notes"] == "使用自然语言长句描述光线与景深"
    assert item["favorite"] is True

    # Native Drive output cover_asset_id (`native:<file_id>`) is accepted.
    native_res = native_workflow_prefs.update_prefs(
        repo,
        owner_id,
        {"items": [{"source": "comfy", "path": "flux/portrait.json", "cover_asset_id": "native:driveFile_123"}]},
        drive_account_id="acc-1",
    )
    assert native_res["items"]["comfy:flux/portrait.json"]["cover_asset_id"] == "native:driveFile_123"
    # Restore asset-cover-1 for downstream assertion
    native_workflow_prefs.update_prefs(
        repo,
        owner_id,
        {"items": [{"source": "comfy", "path": "flux/portrait.json", "cover_asset_id": "asset-cover-1"}]},
        drive_account_id="acc-1",
    )

    # Invalid cover_asset_id is rejected.
    with pytest.raises(APIError) as exc:
        native_workflow_prefs.update_prefs(
            repo,
            owner_id,
            {"items": [{"source": "comfy", "path": "flux/portrait.json", "cover_asset_id": "../bad/id"}]},
            drive_account_id="acc-1",
        )
    assert exc.value.status == 422

    # enrich_workspace_overview carries metadata onto BOTH active AND archived workflows!
    overview = {
        "drive_account_id": "acc-1",
        "workflows": {
            "active": [{"source": "comfy", "path": "flux/portrait.json"}],
            "archived": [{"source": "archived", "path": "flux/portrait.json"}],
            "warmup": [],
            "studio_published": [],
        },
    }
    enriched = native_workflow_prefs.enrich_workspace_overview(overview, repo, owner_id)
    assert enriched["workflows"]["active"][0]["display_name"] == "Flux 写实人像"
    assert enriched["workflows"]["active"][0]["cover_asset_id"] == "asset-cover-1"
    assert enriched["workflows"]["archived"][0]["display_name"] == "Flux 写实人像"
    assert enriched["workflows"]["archived"][0]["cover_asset_id"] == "asset-cover-1"
    assert enriched["workflows"]["archived"][0]["category"] == "Flux"

    # Creating & deleting the referenced Studio asset automatically clears cover_asset_id!
    monkeypatch.setattr(settings, "data_dir", tmp_path)
    storage_key = f"{owner_id}/proj-1/cover.png"
    img_path = tmp_path / "assets" / storage_key
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    repo.store.create(
        "assets",
        owner_id,
        {
            "filename": "cover.png",
            "mime": "image/png",
            "storage_key": storage_key,
            "size": 12,
        },
        record_id="asset-cover-1",
    )
    client = TestClient(studio_app)
    del_resp = client.delete("/api/assets/asset-cover-1", headers=headers)
    assert del_resp.status_code == 200, del_resp.text

    after = native_workflow_prefs.load_prefs(repo, owner_id, "acc-1")
    after_item = after["items"]["comfy:flux/portrait.json"]
    assert after_item["cover_asset_id"] is None
    assert after_item["display_name"] == "Flux 写实人像"


def test_offline_import_read_conflict_overwrite_and_api_to_canvas(tmp_path: Path, monkeypatch):
    repo, headers = _setup_app(tmp_path, monkeypatch)
    fake_wdrive = FakeWorkspaceDrive()

    monkeypatch.setattr(native, "active_lease", lambda _repo, _owner: None)
    monkeypatch.setattr(
        native_workspace,
        "_open_drive_for",
        lambda _repo, _owner, drive=None, account_id=None: (_FakeStorage(), False, "acc-drive-1", "Main Drive"),
    )
    monkeypatch.setattr(native_workspace, "_WorkspaceDrive", lambda *_a, **_kw: fake_wdrive)
    monkeypatch.setattr(native_workspace, "_offline_write_guard", lambda *_a, **_kw: _FakeWriteLease())

    client = TestClient(studio_app)

    # 1. Offline import of UI workflow + rich metadata (with brand-new category)
    resp = client.post(
        "/api/gpu/native/workflows/import",
        headers=headers,
        json={
            "path": "portraits/flux_v1",
            "workflow": SAMPLE_UI_GRAPH,
            "target": "comfy",
            "metadata": {
                "display_name": "Flux 人像",
                "category": "Flux",
                "description": "离线导入测试",
            },
        },
    )
    assert resp.status_code == 201, resp.text
    data = resp.json()["data"]
    assert data["mode"] == "offline"
    assert data["source"] == "comfy"
    assert data["path"] == "portraits/flux_v1.json"
    assert data["converted_to_canvas"] is False
    assert data["prefs"]["categories"] == ["Flux"]
    assert data["prefs"]["items"]["comfy:portraits/flux_v1.json"]["display_name"] == "Flux 人像"

    # 2. Conflict without overwrite -> 409
    conflict = client.post(
        "/api/gpu/native/workflows/import",
        headers=headers,
        json={"path": "portraits/flux_v1.json", "workflow": SAMPLE_UI_GRAPH, "overwrite": False},
    )
    assert conflict.status_code == 409

    # 3. Overwrite succeeds
    overwrite = client.post(
        "/api/gpu/native/workflows/import",
        headers=headers,
        json={"path": "portraits/flux_v1.json", "workflow": SAMPLE_UI_GRAPH, "overwrite": True},
    )
    assert overwrite.status_code == 201

    # 4. Read content back via GET /workflows/content (offline Drive path)
    content = client.get(
        "/api/gpu/native/workflows/content",
        headers=headers,
        params={"source": "comfy", "path": "portraits/flux_v1.json"},
    )
    assert content.status_code == 200, content.text
    cdata = content.json()["data"]
    assert cdata["source_origin"] == "drive"
    assert cdata["is_ui_graph"] is True
    assert cdata["is_api_graph"] is False
    assert len(cdata["workflow"]["nodes"]) == 2

    # 5. Pure API graph imported to comfy with convert_api_to_canvas=True converts to canvas UI graph!
    conv = client.post(
        "/api/gpu/native/workflows/import",
        headers=headers,
        json={
            "path": "converted_api.json",
            "workflow": SAMPLE_API_GRAPH,
            "target": "comfy",
            "convert_api_to_canvas": True,
        },
    )
    assert conv.status_code == 201, conv.text
    conv_data = conv.json()["data"]
    assert conv_data["converted_to_canvas"] is True
    read_conv = client.get(
        "/api/gpu/native/workflows/content",
        headers=headers,
        params={"source": "comfy", "path": "converted_api.json"},
    )
    assert read_conv.status_code == 200
    saved_canvas = read_conv.json()["data"]["workflow"]
    assert isinstance(saved_canvas.get("nodes"), list)
    assert len(saved_canvas["nodes"]) >= 2


def test_online_import_read_and_transitioning_guard(tmp_path: Path, monkeypatch):
    repo, headers = _setup_app(tmp_path, monkeypatch)

    posted: list[tuple[str, dict[str, str], bytes]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET" and (req.url.path == "/object_info" or req.url.path.startswith("/object_info/")):
            return httpx.Response(200, json={})
        if req.method == "POST" and req.url.path.startswith("/api/userdata/"):
            posted.append((str(req.url), dict(req.headers), req.content))
            return httpx.Response(200, json={"path": "workflows/live_test.json"})
        if req.method == "GET" and req.url.path.startswith("/api/userdata/"):
            return httpx.Response(200, json=SAMPLE_UI_GRAPH)
        return httpx.Response(404)

    from app import native_route_helpers

    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(native_route_helpers, "_http_client", lambda _app: httpx.AsyncClient(transport=transport))
    monkeypatch.setattr(native, "begin_write", lambda *_a, **_kw: None)
    monkeypatch.setattr(native, "update_write", lambda *_a, **_kw: None)

    async def fake_backend_async(_repo, _owner, _lease, _app):
        return "https://live-comfy.example.test", {"X-Test": "1"}

    monkeypatch.setattr(native, "backend_async", fake_backend_async)

    client = TestClient(studio_app)

    # 1. Transitioning lease returns 409 NATIVE_INSTANCE_TRANSITIONING
    monkeypatch.setattr(
        native,
        "active_lease",
        lambda _repo, _owner: {"id": "lease-1", "native_ready": False, "native_drive_account_id": "acc-1"},
    )
    trans = client.post(
        "/api/gpu/native/workflows/import",
        headers=headers,
        json={"path": "live_test.json", "workflow": SAMPLE_UI_GRAPH},
    )
    assert trans.status_code == 409
    assert trans.json()["error"]["code"] == "NATIVE_INSTANCE_TRANSITIONING"

    # 2. Ready lease pushes directly to live ComfyUI /api/userdata/workflows%2Flive_test.json
    monkeypatch.setattr(
        native,
        "active_lease",
        lambda _repo, _owner: {"id": "lease-1", "native_ready": True, "native_drive_account_id": "acc-1"},
    )
    ok_resp = client.post(
        "/api/gpu/native/workflows/import",
        headers=headers,
        json={"path": "live_test.json", "workflow": SAMPLE_UI_GRAPH, "overwrite": True},
    )
    assert ok_resp.status_code == 201, ok_resp.text
    odata = ok_resp.json()["data"]
    assert odata["mode"] == "online"
    assert odata["path"] == "live_test.json"
    assert len(posted) == 1
    assert "workflows%2Flive_test.json" in posted[0][0]

    # 3. GET /workflows/content prefers live_comfy when online & ready
    live_read = client.get(
        "/api/gpu/native/workflows/content",
        headers=headers,
        params={"source": "comfy", "path": "live_test.json"},
    )
    assert live_read.status_code == 200, live_read.text
    ldata = live_read.json()["data"]
    assert ldata["source_origin"] == "live_comfy"
    assert ldata["is_ui_graph"] is True


def test_fetch_url_endpoint_json_and_validation(tmp_path: Path, monkeypatch):
    _repo, headers = _setup_app(tmp_path, monkeypatch)
    from app.gpu import workflow_sources

    monkeypatch.setattr(
        workflow_sources,
        "fetch_workflow_source",
        lambda _http, url, **_kw: {
            "kind": "json",
            "payload": SAMPLE_UI_GRAPH,
            "source_name": "remote_flux.json",
            "source_host": "raw.githubusercontent.com",
            "note": "已自动转换为 raw 直链",
            "warnings": [],
            "preview_data_url": None,
        },
    )

    client = TestClient(studio_app)
    resp = client.post(
        "/api/gpu/native/workflows/fetch-url",
        headers=headers,
        json={"url": "https://github.com/example/repo/blob/main/remote_flux.json"},
    )
    assert resp.status_code == 200, resp.text
    fdata = resp.json()["data"]
    assert fdata["kind"] == "json"
    assert fdata["format"] == "ui"
    assert fdata["source_name"] == "remote_flux.json"
    assert fdata["ui_graph"]["nodes"][0]["type"] == "CheckpointLoaderSimple"

    bad = client.post("/api/gpu/native/workflows/fetch-url", headers=headers, json={"url": ""})
    assert bad.status_code == 422


def test_fetch_url_endpoint_png_extraction_and_allow_preview(tmp_path: Path, monkeypatch):
    _repo, headers = _setup_app(tmp_path, monkeypatch)
    from app.gpu import workflow_sources

    seen_allow_params: list[bool] = []

    def fake_fetch(_http, url, **kw):
        seen_allow_params.append(bool(kw.get("allow_parameters_only")))
        if "a1111" in url:
            return {
                "kind": "png",
                "source_name": "a1111.png",
                "source_host": "cdn.example.com",
                "preview_data_url": "data:image/png;base64,AAAA",
                "image_extraction": {
                    "parameters": "masterpiece, 1girl\nNegative prompt: lowres\nSteps: 28, Sampler: Euler a, CFG scale: 7, Seed: 42, Size: 832x1216",
                    "metadata": [],
                    "warnings": [],
                    "node_count": 0,
                    "node_types": [],
                    "model_files": [],
                    "image_width": 832,
                    "image_height": 1216,
                    "file_size": 12345,
                },
            }
        return {
            "kind": "png",
            "source_name": "comfy.png",
            "source_host": "cdn.discordapp.com",
            "preview_data_url": "data:image/png;base64,BBBB",
            "image_extraction": {
                "prompt": SAMPLE_API_GRAPH,
                "metadata": [],
                "warnings": [],
                "node_count": len(SAMPLE_API_GRAPH),
                "node_types": sorted({n["class_type"] for n in SAMPLE_API_GRAPH.values()}),
                "model_files": ["flux1-dev.safetensors"],
                "image_width": 1024,
                "image_height": 1024,
                "file_size": 54321,
            },
        }

    monkeypatch.setattr(workflow_sources, "fetch_workflow_source", fake_fetch)

    client = TestClient(studio_app)
    resp = client.post(
        "/api/gpu/native/workflows/fetch-url",
        headers=headers,
        json={"url": "https://cdn.discordapp.com/attachments/1/2/comfy.png", "allow_preview": True},
    )
    assert resp.status_code == 200, resp.text
    fdata = resp.json()["data"]
    assert fdata["kind"] == "png"
    assert fdata["format"] == "api"
    assert fdata["extraction"]["model_files"] == ["flux1-dev.safetensors"]
    assert fdata["extraction"]["image_width"] == 1024

    # A1111 parameters-only PNG succeeds when allow_preview=True, fails with 422 when False
    preview_resp = client.post(
        "/api/gpu/native/workflows/fetch-url",
        headers=headers,
        json={"url": "https://cdn.example.com/a1111.png", "allow_preview": True},
    )
    assert preview_resp.status_code == 200, preview_resp.text
    pdata = preview_resp.json()["data"]
    assert pdata["format"] == "parameters"
    assert pdata["workflow"] is None
    assert "Steps: 28" in pdata["extraction"]["parameters"]

    strict_resp = client.post(
        "/api/gpu/native/workflows/fetch-url",
        headers=headers,
        json={"url": "https://cdn.example.com/a1111.png", "allow_preview": False},
    )
    assert strict_resp.status_code == 422
    assert seen_allow_params == [True, True, False]


def test_workspace_workflows_action_route_payload_contract(tmp_path: Path, monkeypatch):
    _repo, headers = _setup_app(tmp_path, monkeypatch)
    recorded: list[dict[str, Any]] = []

    def fake_apply_workflow_action(
        repo,
        owner_id: str,
        *,
        action: str,
        items: list[dict[str, Any]],
        overwrite: bool = False,
        also_plugins: dict[str, Any] | None = None,
        account_id: str | None = None,
    ):
        recorded.append(
            {
                "owner_id": owner_id,
                "action": action,
                "items": items,
                "overwrite": overwrite,
                "also_plugins": also_plugins,
                "account_id": account_id,
            }
        )
        return {"action": action, "processed": items}

    monkeypatch.setattr(native_workspace, "apply_workflow_action", fake_apply_workflow_action)
    client = TestClient(studio_app)

    # Valid `items` payload succeeds for trash / archive / restore.
    resp = client.post(
        "/api/gpu/native/workspace/workflows/action",
        headers=headers,
        json={
            "action": "trash",
            "items": [{"source": "comfy", "path": "demo/portrait.json"}],
        },
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["data"] == {
        "action": "trash",
        "processed": [{"source": "comfy", "path": "demo/portrait.json"}],
    }
    assert recorded == [
        {
            "owner_id": "owner",
            "action": "trash",
            "items": [{"source": "comfy", "path": "demo/portrait.json"}],
            "overwrite": False,
            "also_plugins": None,
            "account_id": None,
        }
    ]

    # Legacy/unsupported `workflows` field is explicitly rejected with 422.
    bad_resp = client.post(
        "/api/gpu/native/workspace/workflows/action",
        headers=headers,
        json={
            "action": "trash",
            "workflows": [{"source": "comfy", "path": "demo/portrait.json"}],
        },
    )
    assert bad_resp.status_code == 422
    err = bad_resp.json()["error"]
    assert err["code"] == "WORKSPACE_INVALID_INPUT"
    assert "包含不支持的参数字段" in err["message"]

