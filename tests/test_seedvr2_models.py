"""Tests for ComfyUI-SeedVR2_VideoUpscaler v2.5.24 (SEEDVR2) model support."""
from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from app import creation_api, native_api
from app.db import Store
from app.gpu import model_dependencies as deps
from app.gpu import model_sources, native_models, native_runtime, runtime_worker
from app.gpu.model_library import ModelLibrary, ModelTransfer
from app.gpu.model_sources import ModelError, SourceHTTP
from app.gpu.repository import Repository


def _make_safetensors_bytes(payload: bytes = b"\x00\x01\x02\x03\x04\x05\x06\x07") -> bytes:
    header = json.dumps({"w": {"dtype": "F16", "shape": [2, 2], "data_offsets": [0, len(payload)]}}).encode("utf-8")
    return len(header).to_bytes(8, "little") + header + payload


def _make_gguf_bytes(body: bytes = b"\x03\x00\x00\x00" + b"\x00" * 32) -> bytes:
    return b"GGUF" + body


class _FakeDriveResponse:
    def __init__(self, status_code=200, data=None, headers=None):
        self.status_code = status_code
        self._data = data if data is not None else {}
        self.headers = headers or {}

    @property
    def is_success(self):
        return 200 <= self.status_code < 300

    def json(self):
        return self._data


class _FakeDrive:
    def __init__(self, files: dict[str, bytes] | None = None, *, include_native_sha: bool = True):
        self.base_url = "https://www.googleapis.com/drive/v3"
        self.upload_url = "https://www.googleapis.com/upload/drive/v3"
        self.account_id = "acct-default"
        self._owns_client = False
        self.files = dict(files or {})
        self.include_native_sha = include_native_sha
        self.google = SimpleNamespace(access_token=lambda _scope: "fake-token")
        self._seq = 0

    def model_cache(self):
        return {"folder_id": "folder-models", "access_token": "fake-token"}

    def _folder(self, name, parent):
        return f"folder-{name}"

    def _q(self, val):
        return val

    def _ensure_ok(self, resp, _label):
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code}")
        return resp.json()

    def _request(self, method, url, *, params=None, json_body=None, headers=None, content=None, retryable=True):
        if method == "POST" and url.endswith("/files") and (params or {}).get("uploadType") == "resumable":
            self._seq += 1
            fid = (json_body or {}).get("id") or f"drvfile{self._seq}"
            return _FakeDriveResponse(
                200,
                {"id": fid},
                headers={"location": f"https://www.googleapis.com/upload/drive/v3/files?upload_id={fid}"},
            )
        if method == "GET" and url.endswith("/files/generateIds"):
            self._seq += 1
            return _FakeDriveResponse(200, {"ids": [f"drvgen{self._seq}"]})
        if method == "GET" and "/files/" in url:
            fid = url.rsplit("/files/", 1)[1].split("?", 1)[0]
            if fid not in self.files:
                return _FakeDriveResponse(404, {})
            raw = self.files[fid]
            payload = {
                "id": fid,
                "name": fid,
                "size": str(len(raw)),
                "mimeType": "application/octet-stream",
                "trashed": False,
                "md5Checksum": hashlib.md5(raw, usedforsecurity=False).hexdigest(),
            }
            if self.include_native_sha:
                payload["sha256Checksum"] = hashlib.sha256(raw).hexdigest()
            return _FakeDriveResponse(200, payload)
        if method == "GET" and url.endswith("/files"):
            return _FakeDriveResponse(200, {"files": []})
        if method == "PUT" and "upload_id=" in url:
            fid = url.split("upload_id=", 1)[1]
            data = b"".join(content) if content is not None else b""
            self.files[fid] = data
            return _FakeDriveResponse(200, {
                "id": fid,
                "name": fid,
                "size": str(len(data)),
                "mimeType": "application/octet-stream",
                "trashed": False,
                "md5Checksum": hashlib.md5(data, usedforsecurity=False).hexdigest(),
                "sha256Checksum": hashlib.sha256(data).hexdigest(),
            })
        return _FakeDriveResponse(200, {})


def test_directories_case_sensitivity_and_split_target_path():
    dmap = deps.directories()
    assert dmap["SEEDVR2"] == "SEEDVR2"
    assert "seedvr2" not in dmap

    assert deps.split_target_path("SEEDVR2/seedvr2_ema_3b_fp8_e4m3fn.safetensors") == (
        "SEEDVR2",
        "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
    )
    assert deps.split_target_path("models/SEEDVR2/ema_vae_fp16.safetensors") == (
        "SEEDVR2",
        "ema_vae_fp16.safetensors",
    )
    assert deps.split_target_path("SEEDVR2/gguf/seedvr2_ema_7b_Q4_K_M.gguf") == (
        "SEEDVR2",
        "gguf/seedvr2_ema_7b_Q4_K_M.gguf",
    )


def test_native_runtime_seedvr2_paths_and_index(tmp_path):
    assert "SEEDVR2" in native_runtime.CATEGORIES
    assert "seedvr2" not in native_runtime.CATEGORIES

    cfg = native_runtime.model_paths(tmp_path / "mount")["studio_drive"]
    assert cfg["SEEDVR2"] == "models/SEEDVR2\nmodels/native-index/SEEDVR2"
    assert cfg["seedvr2"] == "models/SEEDVR2\nmodels/native-index/SEEDVR2"

    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    mount = tmp_path / "mount"
    mount.mkdir()
    native_runtime.prepare_paths(comfy, mount, local=True)
    assert (comfy / "models" / "SEEDVR2").is_dir()
    assert "SEEDVR2" in {p.name for p in (comfy / "models").iterdir()}
    assert "seedvr2" not in {p.name for p in (comfy / "models").iterdir()}

    # Verify Drive shortcut indexing supports SEEDVR2
    created_folders = []
    created_shortcuts = []

    class _FakeCache:
        def __init__(self, _token, folder_id):
            self.folder_id = folder_id

        def _folder(self, name, parent, _create=False):
            created_folders.append((parent, name))
            return f"{parent}/{name}"

        def _q(self, val):
            return val

        def _json(self, method, _url, body=None):
            if method == "GET":
                return {"files": []}
            created_shortcuts.append(body)
            return {}

    fake_worker = SimpleNamespace(DriveCache=_FakeCache, DRIVE_API="https://www.googleapis.com/drive/v3")
    aliases = native_runtime._index_models(
        {
            "access_token": "tok",
            "models_folder_id": "root-models",
            "models": [
                {"category": "SEEDVR2", "filename": "seedvr2_ema_3b_fp8_e4m3fn.safetensors", "file_id": "fid1"},
                {"category": "SEEDVR2", "filename": "ema_vae_fp16.safetensors", "file_id": "fid2"},
            ],
        },
        fake_worker,
    )
    assert ("root-models/native-index", "SEEDVR2") in created_folders
    assert aliases == [
        {"category": "SEEDVR2", "alias": "fid1-seedvr2_ema_3b_fp8_e4m3fn.safetensors"},
        {"category": "SEEDVR2", "alias": "fid2-ema_vae_fp16.safetensors"},
    ]
    assert len(created_shortcuts) == 2


def test_seedvr2_format_and_security_validation(tmp_path):
    st_bytes = _make_safetensors_bytes()
    st_file = tmp_path / "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
    st_file.write_bytes(st_bytes)
    model_sources.filename("seedvr2_ema_3b_fp8_e4m3fn.safetensors", model_type="SEEDVR2")
    model_sources.validate_weight_file(st_file, st_file.name, len(st_bytes), model_type="SEEDVR2")

    gguf_bytes = _make_gguf_bytes()
    gguf_file = tmp_path / "seedvr2_ema_7b_Q4_K_M.gguf"
    gguf_file.write_bytes(gguf_bytes)
    model_sources.filename("seedvr2_ema_7b_Q4_K_M.gguf", model_type="SEEDVR2")
    model_sources.validate_weight_file(gguf_file, gguf_file.name, len(gguf_bytes), model_type="SEEDVR2")

    # Spoofed GGUF (wrong magic bytes) MUST fail
    bad_gguf = tmp_path / "fake.gguf"
    bad_gguf.write_bytes(b"NOTG" + b"\x00" * 32)
    with pytest.raises(ModelError):
        model_sources.validate_weight_file(bad_gguf, bad_gguf.name, 36, model_type="SEEDVR2")

    # Spoofed safetensors (pickle / ZIP / HTML) MUST fail
    for idx, payload in enumerate((b"\x80\x04fake", b"PK\x03\x04fake", b"<html>error</html>")):
        bad_st = tmp_path / f"spoof_{idx}.safetensors"
        bad_st.write_bytes(payload)
        with pytest.raises(ModelError):
            model_sources.validate_weight_file(bad_st, bad_st.name, len(payload), model_type="SEEDVR2")

    # Disallowed extensions (.pt/.pth/.ckpt/.bin) MUST be rejected for SEEDVR2
    for ext in (".pt", ".pth", ".ckpt", ".bin"):
        with pytest.raises(ModelError):
            model_sources.filename(f"seedvr2{ext}", model_type="SEEDVR2")


def test_seedvr2_workflow_dependency_extraction_matching_and_fingerprint():
    api_graph = {
        "10": {
            "class_type": "SeedVR2LoadDiTModel",
            "inputs": {
                "model": "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                "device": "cuda:0",
                "blocks_to_swap": 0,
            },
        },
        "11": {
            "class_type": "SeedVR2LoadVAEModel",
            "inputs": {
                "model": "ema_vae_fp16.safetensors",
                "device": "cuda:0",
                "encode_tiled": False,
            },
        },
        "12": {
            "class_type": "SeedVR2LoadDiTModel",
            "inputs": {
                "model": "seedvr2_ema_7b_Q4_K_M.gguf",
                "device": "cuda:0",
            },
        },
    }
    scanned = deps.scan({"api_graph": api_graph})
    assert len(scanned) == 3
    by_node = {d["node_id"]: d for d in scanned}
    assert by_node["10"]["model_type"] == "SEEDVR2"
    assert by_node["10"]["field"] == "model"
    assert by_node["10"]["reference"] == "seedvr2_ema_3b_fp8_e4m3fn.safetensors"
    assert deps.target_for(by_node["10"]) == "SEEDVR2/seedvr2_ema_3b_fp8_e4m3fn.safetensors"

    assert by_node["11"]["model_type"] == "SEEDVR2"
    assert by_node["11"]["field"] == "model"
    assert by_node["11"]["reference"] == "ema_vae_fp16.safetensors"
    assert deps.target_for(by_node["11"]) == "SEEDVR2/ema_vae_fp16.safetensors"

    assert by_node["12"]["model_type"] == "SEEDVR2"
    assert by_node["12"]["reference"] == "seedvr2_ema_7b_Q4_K_M.gguf"
    assert deps.target_for(by_node["12"]) == "SEEDVR2/seedvr2_ema_7b_Q4_K_M.gguf"

    # Visual workflow with widgets_values list + properties.models hints (both SEEDVR2 and seedvr2) + bypassed node
    visual = {
        "nodes": [
            {
                "id": 21,
                "type": "SeedVR2LoadDiTModel",
                "widgets_values": ["seedvr2_ema_3b_fp8_e4m3fn.safetensors", "cuda:0", 0],
                "properties": {
                    "models": [
                        {
                            "name": "seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                            "directory": "SEEDVR2",
                            "url": "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_3b_fp8_e4m3fn.safetensors",
                        }
                    ]
                },
            },
            {
                "id": 22,
                "type": "SeedVR2LoadVAEModel",
                "widgets_values": ["ema_vae_fp16.safetensors", "cuda:0"],
                "properties": {
                    "models": [
                        {
                            "name": "ema_vae_fp16.safetensors",
                            "directory": "seedvr2",
                            "url": "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors",
                        }
                    ]
                },
            },
            {
                "id": 23,
                "type": "SeedVR2LoadDiTModel",
                "mode": 4,
                "widgets_values": ["seedvr2_ema_7b_fp16.safetensors", "cuda:0"],
            },
        ]
    }
    catalog_models = [
        {"id": "m-dit", "model_type": "SEEDVR2", "filename": "seedvr2_ema_3b_fp8_e4m3fn.safetensors", "state": "ready", "sha256": "a" * 64},
        {"id": "m-vae", "model_type": "SEEDVR2", "filename": "ema_vae_fp16.safetensors", "state": "ready", "sha256": "b" * 64},
    ]
    vis_result = deps.inspect_workflow(visual, catalog_models)
    assert len(vis_result["dependencies"]) == 3
    vis_by_node = {d["node_id"]: d for d in vis_result["dependencies"]}
    assert vis_by_node["21"]["model_type"] == "SEEDVR2"
    assert vis_by_node["21"]["candidates"] == ["m-dit"]
    assert vis_by_node["21"]["source_hint"].endswith("/seedvr2_ema_3b_fp8_e4m3fn.safetensors")
    assert vis_by_node["22"]["model_type"] == "SEEDVR2"
    assert vis_by_node["22"]["candidates"] == ["m-vae"]
    assert vis_by_node["22"]["source_hint"].endswith("/ema_vae_fp16.safetensors")
    assert vis_by_node["23"]["required"] is False
    assert vis_by_node["23"]["bypassed"] is True

    # Heuristic category guess does not misclassify SeedVR2 VAE as generic vae
    assert deps._guess_model_type_from_node("SeedVR2LoadVAEModel", "model", "ema_vae_fp16.safetensors") == "SEEDVR2"
    assert deps._guess_model_type_from_node("CustomLoader", "model", "seedvr2_ema_7b_Q4_K_M.gguf") == "SEEDVR2"

    # Workflow fingerprint distinguishes different SeedVR2 models
    fp1 = native_api.workflow_switch_fingerprint({"prompt": {"1": api_graph["10"], "2": api_graph["11"]}})
    fp2 = native_api.workflow_switch_fingerprint({"prompt": {"1": api_graph["12"], "2": api_graph["11"]}})
    assert fp1 and fp2 and fp1 != fp2


def test_model_library_seedvr2_url_upload_drive_import_and_dedup(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_LIBRARY_SCRATCH", str(tmp_path / "scratch"))
    store = Store(f"sqlite:///{tmp_path / 'db.sqlite'}")
    repo = Repository(store)
    dit_bytes = _make_gguf_bytes()
    dit_sha = hashlib.sha256(dit_bytes).hexdigest()
    vae_bytes = _make_safetensors_bytes()
    vae_sha = hashlib.sha256(vae_bytes).hexdigest()

    drive = _FakeDrive({"drv-dit": dit_bytes, "drv-vae": vae_bytes}, include_native_sha=False)

    def hf_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith("/api/models/numz/SeedVR2_comfyUI/revision/"):
            return httpx.Response(200, json={
                "sha": "2" * 40,
                "siblings": [
                    {"rfilename": "seedvr2_ema_7b_Q4_K_M.gguf", "size": len(dit_bytes), "lfs": {"sha256": dit_sha, "size": len(dit_bytes)}},
                    {"rfilename": "ema_vae_fp16.safetensors", "size": len(vae_bytes), "lfs": {"sha256": vae_sha, "size": len(vae_bytes)}},
                ],
            })
        if request.url.path.endswith("/seedvr2_ema_7b_Q4_K_M.gguf"):
            return httpx.Response(200, content=dit_bytes, headers={"content-length": str(len(dit_bytes))})
        if request.url.path.endswith("/ema_vae_fp16.safetensors"):
            return httpx.Response(200, content=vae_bytes, headers={"content-length": str(len(vae_bytes))})
        return httpx.Response(404)

    http = SourceHTTP({}, client=httpx.Client(transport=httpx.MockTransport(hf_handler)), resolver=lambda _h: ["8.8.8.8"])
    lib = ModelLibrary(repo, "owner", drive=drive, http=http)

    # 1. Upload sessions allow safetensors & gguf under SEEDVR2, reject .pt
    s1 = lib.upload_session("seedvr2_ema_7b_Q4_K_M.gguf", len(dit_bytes), "https://studio.example", model_type="SEEDVR2")
    s2 = lib.upload_session("ema_vae_fp16.safetensors", len(vae_bytes), "https://studio.example", model_type="SEEDVR2")
    assert s1["upload_url"].startswith("https://www.googleapis.com/")
    assert s2["upload_url"].startswith("https://www.googleapis.com/")
    with pytest.raises(ModelError):
        lib.upload_session("seedvr2.pt", 100, "https://studio.example", model_type="SEEDVR2")

    # 2. Local upload & Drive import verify bytes and reach ready
    def fake_read_drive(self, path):
        raw = drive.files[self.model["drive_file_id"]]
        path.write_bytes(raw)
        sha = hashlib.sha256(raw)
        md5 = hashlib.md5(raw, usedforsecurity=False)
        meta = drive._request("GET", f"{drive.base_url}/files/{self.model['drive_file_id']}").json()
        return meta, (sha, md5, len(raw))

    monkeypatch.setattr(ModelTransfer, "read_drive", fake_read_drive)

    uploaded_dit = lib.add({
        "source": "upload",
        "drive_file_id": "drv-dit",
        "filename": "seedvr2_ema_7b_Q4_K_M.gguf",
        "model_type": "SEEDVR2",
    })
    ModelTransfer(lib, lib.enqueue(uploaded_dit["id"])).run()
    ready_dit = lib.get(uploaded_dit["id"])
    assert ready_dit["state"] == "ready"
    assert ready_dit["model_type"] == "SEEDVR2"
    assert ready_dit["sha256"] == dit_sha

    imported_vae = lib.add({
        "source": "drive",
        "drive_file_id": "drv-vae",
        "filename": "ema_vae_fp16.safetensors",
        "model_type": "SEEDVR2",
    })
    ModelTransfer(lib, lib.enqueue(imported_vae["id"])).run()
    ready_vae = lib.get(imported_vae["id"])
    assert ready_vae["state"] == "ready"
    assert ready_vae["model_type"] == "SEEDVR2"
    assert ready_vae["sha256"] == vae_sha

    # 3. URL resolve + download + deduplication
    resolved = lib.resolve({
        "url": "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors",
        "model_type": "SEEDVR2",
    })
    assert len(resolved) == 1
    assert resolved[0]["filename"] == "ema_vae_fp16.safetensors"
    url_row_1 = lib.add({**resolved[0], "model_type": "SEEDVR2"})
    url_row_2 = lib.add({**resolved[0], "model_type": "SEEDVR2"})
    assert url_row_1["id"] == url_row_2["id"]
    ModelTransfer(lib, lib.enqueue(url_row_1["id"])).run()
    assert lib.get(url_row_1["id"])["state"] == "ready"


def test_native_local_persistence_creation_and_api_modes(tmp_path, monkeypatch):
    dit_bytes = _make_gguf_bytes()
    dit_sha = hashlib.sha256(dit_bytes).hexdigest()
    vae_bytes = _make_safetensors_bytes()
    vae_sha = hashlib.sha256(vae_bytes).hexdigest()

    root = tmp_path / "native"
    root.mkdir()
    comfy = tmp_path / "ComfyUI"
    model_dir = comfy / "models"
    (model_dir / "SEEDVR2").mkdir(parents=True)

    dit_url = "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_7b_Q4_K_M.gguf"
    vae_url = "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors"

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/seedvr2_ema_7b_Q4_K_M.gguf"):
            return httpx.Response(200, stream=httpx.ByteStream(dit_bytes), headers={"content-length": str(len(dit_bytes))})
        if request.url.path.endswith("/ema_vae_fp16.safetensors"):
            return httpx.Response(200, stream=httpx.ByteStream(vae_bytes), headers={"content-length": str(len(vae_bytes))})
        return httpx.Response(404)

    config = {
        "channel": "chan-seedvr2",
        "catalog": [
            {
                "model_type": "SEEDVR2",
                "filename": "seedvr2_ema_7b_Q4_K_M.gguf",
                "sha256": dit_sha,
                "size": len(dit_bytes),
                "source": {"download_url": dit_url, "status": "verified"},
            },
            {
                "model_type": "SEEDVR2",
                "filename": "ema_vae_fp16.safetensors",
                "sha256": vae_sha,
                "size": len(vae_bytes),
                "source": {"download_url": vae_url, "status": "verified"},
            },
        ],
    }
    (root / "local-model-config.json").write_text(json.dumps(config))

    monkeypatch.setattr(
        native_models,
        "SourceHTTP",
        lambda tokens=None, client=None: SourceHTTP(tokens, client=client, resolver=lambda _h: ["8.8.8.8"]),
    )
    local = native_models.LocalModels(
        root,
        model_dir,
        config,
        http=httpx.Client(transport=httpx.MockTransport(transport)),
    )
    prompt = {
        "prompt": {
            "1": {"class_type": "SeedVR2LoadDiTModel", "inputs": {"model": "seedvr2_ema_7b_Q4_K_M.gguf"}},
            "2": {"class_type": "SeedVR2LoadVAEModel", "inputs": {"model": "ema_vae_fp16.safetensors"}},
        }
    }
    rows = asyncio.run(local.prepare(prompt, [], config["catalog"]))
    assert len(rows) == 2
    assert all(r["state"] == "ready" and r["category"] == "SEEDVR2" for r in rows)

    dit_dest = model_dir / "SEEDVR2" / "seedvr2_ema_7b_Q4_K_M.gguf"
    vae_dest = model_dir / "SEEDVR2" / "ema_vae_fp16.safetensors"
    assert dit_dest.is_file() and dit_dest.read_bytes() == dit_bytes
    assert vae_dest.is_file() and vae_dest.read_bytes() == vae_bytes

    # Local inventory scan & persistence
    inv = local.scan_inventory()
    assert inv["wild_models"] == []
    rec_names = {(item["category"], item["name"]) for item in inv["recoverable_models"]}
    assert ("SEEDVR2", "seedvr2_ema_7b_Q4_K_M.gguf") in rec_names
    assert ("SEEDVR2", "ema_vae_fp16.safetensors") in rec_names

    # Creation mode weight validation & external API match_version / model_inventory
    workflow = {
        "api_graph": {
            "1": {"class_type": "SeedVR2LoadDiTModel", "inputs": {"model": "seedvr2_ema_7b_Q4_K_M.gguf"}},
            "2": {"class_type": "SeedVR2LoadVAEModel", "inputs": {"model": "ema_vae_fp16.safetensors"}},
            "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "upscale"}},
        },
        "manifest": {
            "parameters": {
                "prompt": {"type": "string", "binding": "3.inputs.text", "default": "upscale"},
            },
            "weight_files": [
                {"source": "drive", "drive_file_id": "1SeedVR2DiTFileId00001", "sha256": dit_sha, "size": len(dit_bytes), "target": "SEEDVR2/seedvr2_ema_7b_Q4_K_M.gguf"},
                {"source": "drive", "drive_file_id": "1SeedVR2VaeFileId00002", "sha256": vae_sha, "size": len(vae_bytes), "target": "SEEDVR2/ema_vae_fp16.safetensors"},
            ],
        },
    }
    validated_weights = runtime_worker._validate_weights(workflow["manifest"])
    assert [w["target"] for w in validated_weights] == [
        "SEEDVR2/seedvr2_ema_7b_Q4_K_M.gguf",
        "SEEDVR2/ema_vae_fp16.safetensors",
    ]

    params, reason = creation_api.match_version(workflow["api_graph"], workflow)
    assert reason is None and params == {"prompt": "upscale"}
    tampered = {
        "1": {"class_type": "SeedVR2LoadDiTModel", "inputs": {"model": "other.gguf"}},
        "2": {"class_type": "SeedVR2LoadVAEModel", "inputs": {"model": "ema_vae_fp16.safetensors"}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": "upscale"}},
    }
    _, bad_reason = creation_api.match_version(tampered, workflow)
    assert bad_reason is not None

    inventory = creation_api.model_inventory([workflow])
    assert inventory["SEEDVR2"] == {"seedvr2_ema_7b_Q4_K_M.gguf", "ema_vae_fp16.safetensors"}


@pytest.mark.parametrize("registered_key", [None, "seedvr2", "SEEDVR2"])
def test_native_install_object_info_models_and_studio_handoff(tmp_path, monkeypatch, registered_key):
    def fake_json_response(data, status=200):
        return SimpleNamespace(
            status=status,
            content_type="application/json",
            body=json.dumps(data).encode("utf-8"),
        )

    monkeypatch.setitem(sys.modules, "aiohttp", SimpleNamespace(web=SimpleNamespace(
        middleware=lambda fn: fn,
        json_response=fake_json_response,
        HTTPNotFound=RuntimeError,
    )))

    root = tmp_path / "native"
    root.mkdir()
    comfy = tmp_path / "ComfyUI"
    models_dir = comfy / "models"
    seedvr2_dir = models_dir / "SEEDVR2"
    seedvr2_dir.mkdir(parents=True)
    output_dir = comfy / "output"
    output_dir.mkdir(parents=True)

    dit_bytes = _make_gguf_bytes()
    vae_bytes = _make_safetensors_bytes()
    (seedvr2_dir / "seedvr2_ema_7b_Q4_K_M.gguf").write_bytes(dit_bytes)
    (seedvr2_dir / "ema_vae_fp16.safetensors").write_bytes(vae_bytes)

    config = {
        "channel": "chan-seedvr2",
        "catalog": [
            {
                "model_type": "SEEDVR2",
                "filename": "seedvr2_ema_7b_Q4_K_M.gguf",
                "sha256": hashlib.sha256(dit_bytes).hexdigest(),
                "size": len(dit_bytes),
                "source": {"download_url": "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/seedvr2_ema_7b_Q4_K_M.gguf", "status": "verified"},
            },
            {
                "model_type": "SEEDVR2",
                "filename": "ema_vae_fp16.safetensors",
                "sha256": hashlib.sha256(vae_bytes).hexdigest(),
                "size": len(vae_bytes),
                "source": {"download_url": "https://huggingface.co/numz/SeedVR2_comfyUI/resolve/main/ema_vae_fp16.safetensors", "status": "verified"},
            },
        ],
    }
    (root / "local-model-config.json").write_text(json.dumps(config))

    folder_names_and_paths: dict[str, tuple[list[str], set[str]]] = {}
    if registered_key is not None:
        folder_names_and_paths[registered_key] = ([str(seedvr2_dir)], {".safetensors"})

    def add_model_folder_path(cat, path, is_default=False):
        paths, _ = folder_names_and_paths.setdefault(cat, ([], set()))
        if path not in paths:
            if is_default:
                paths.insert(0, path)
            else:
                paths.append(path)

    def get_full_path(cat, name):
        for p in folder_names_and_paths.get(cat, ([], set()))[0]:
            cand = Path(p) / name
            if cand.is_file():
                return str(cand)
        return None

    folder_paths = SimpleNamespace(
        models_dir=str(models_dir),
        folder_names_and_paths=folder_names_and_paths,
        add_model_folder_path=add_model_folder_path,
        get_full_path=get_full_path,
        get_output_directory=lambda: str(output_dir),
        filename_list_cache={},
    )

    routes: dict[tuple[str, str], object] = {}

    class _DummyRoutes:
        def get(self, path):
            def _dec(fn):
                routes[("GET", path)] = fn
                return fn
            return _dec

        def post(self, path):
            def _dec(fn):
                routes[("POST", path)] = fn
                return fn
            return _dec

    middlewares = []
    server = SimpleNamespace(routes=_DummyRoutes(), app=SimpleNamespace(middlewares=middlewares))
    native_models.install(server, root, folder_paths, node_types={})
    mw = middlewares[0]

    # 1. GET /object_info populates both DiT (gguf + safetensors) and VAE models
    req = SimpleNamespace(method="GET", path="/object_info", headers={})

    async def fake_obj_handler(_request):
        return fake_json_response({
            "SeedVR2LoadDiTModel": {"input": {"required": {"model": [["existing_dit.safetensors"]]}}},
            "SeedVR2LoadVAEModel": {"input": {"required": {"model": [["existing_vae.safetensors"]]}}},
        })

    resp = asyncio.run(mw(req, fake_obj_handler))
    payload = json.loads(resp.body)
    dit_opts = payload["SeedVR2LoadDiTModel"]["input"]["required"]["model"][0]
    vae_opts = payload["SeedVR2LoadVAEModel"]["input"]["required"]["model"][0]
    assert "existing_dit.safetensors" in dit_opts
    assert "seedvr2_ema_7b_Q4_K_M.gguf" in dit_opts
    assert "ema_vae_fp16.safetensors" in dit_opts
    assert "existing_vae.safetensors" in vae_opts
    assert "ema_vae_fp16.safetensors" in vae_opts

    # 2. GET /models/SEEDVR2 and GET /models/seedvr2 both surface catalog models
    for model_path in ("/models/SEEDVR2", "/models/seedvr2"):
        m_req = SimpleNamespace(method="GET", path=model_path, headers={})

        async def fake_models_handler(_request):
            return fake_json_response([])

        m_resp = asyncio.run(mw(m_req, fake_models_handler))
        m_list = json.loads(m_resp.body)
        assert "seedvr2_ema_7b_Q4_K_M.gguf" in m_list
        assert "ema_vae_fp16.safetensors" in m_list

    # 3. Creation mode handoff (verify_studio_paths) succeeds for SEEDVR2 weights
    prepare_studio = routes[("POST", "/studio_native/models/prepare-studio")]
    monkeypatch.setattr(runtime_worker, "_local_models", lambda _comfy: models_dir)

    async def _run_prepare_studio():
        studio_req = SimpleNamespace(
            headers={"X-Studio-Model-Channel": "chan-seedvr2"},
            json=lambda: asyncio.sleep(0, result={
                "workflow": {"prompt": {"1": {"class_type": "SeedVR2LoadDiTModel", "inputs": {"model": "seedvr2_ema_7b_Q4_K_M.gguf"}}}},
                "weights": [
                    {
                        "source": "drive",
                        "drive_file_id": "1SeedVR2DiTFileId00001",
                        "sha256": hashlib.sha256(dit_bytes).hexdigest(),
                        "size": len(dit_bytes),
                        "target": "SEEDVR2/seedvr2_ema_7b_Q4_K_M.gguf",
                    },
                    {
                        "source": "drive",
                        "drive_file_id": "1SeedVR2VaeFileId00002",
                        "sha256": hashlib.sha256(vae_bytes).hexdigest(),
                        "size": len(vae_bytes),
                        "target": "SEEDVR2/ema_vae_fp16.safetensors",
                    },
                ],
                "loras": [],
                "timeout": 60,
            }),
        )
        res = await prepare_studio(studio_req)
        assert res.status == 202
        prep_id = json.loads(res.body)["id"]
        status_handler = routes[("GET", "/studio_native/models/prepare/{ident}")]
        for _ in range(50):
            st_resp = await status_handler(SimpleNamespace(
                headers={"X-Studio-Model-Channel": "chan-seedvr2"},
                match_info={"ident": prep_id},
            ))
            st_body = json.loads(st_resp.body)
            if st_body["state"] != "preparing":
                return st_body
            await asyncio.sleep(0.02)
        raise AssertionError("prepare-studio did not finish")

    studio_status = asyncio.run(_run_prepare_studio())
    assert studio_status["state"] == "ready"
