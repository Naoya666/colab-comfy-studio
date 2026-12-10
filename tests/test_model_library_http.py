"""Exercise real authenticated HTTP routes against an isolated DB; no outbound transport."""
import pytest
from app.common import current_user
from app.config import settings
from app.db import Store
from app.gpu.repository import Repository
from app.main import app
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings,"encryption_key",Fernet.generate_key().decode())
    st=Store("sqlite:///:memory:")
    app.state.store=st
    app.dependency_overrides[current_user]=lambda:{"id":"library-http-owner","role":"admin"}
    with TestClient(app) as client:
        yield client,Repository(st)
    app.dependency_overrides.clear()


def test_catalog_queue_credentials_and_deletion_over_http(client):
    c,repo=client
    assert c.get('/api/gpu/model-library').json()['data']['items'] == []
    response=c.post('/api/gpu/model-library',json={"source":"https","download_url":"https://example.com/base.safetensors","filename":"base.safetensors","model_type":"checkpoints"})
    assert response.status_code == 201,response.text
    m=response.json()['data']
    first=c.post(f"/api/gpu/model-library/{m['id']}/prepare",json={})
    assert first.status_code == 202
    task=first.json()['data']
    assert c.post(f"/api/gpu/model-library/{m['id']}/prepare",json={}).json()['data']['id'] == task['id']
    assert c.post(f"/api/gpu/model-library/tasks/{task['id']}/cancel",json={}).json()['data']['state'] == 'cancelled'
    assert c.put('/api/gpu/model-library/source-settings/civitai',json={"token":"PRIVATE-KEY"}).json()['data']['civitai']
    assert 'PRIVATE-KEY' not in c.get('/api/gpu/model-library/source-settings').text
    assert 'encrypted_' not in c.get('/api/gpu/model-library/tasks').text
    assert c.patch(f"/api/gpu/model-library/{m['id']}",json={"display_name":"Base XL","architecture":"SDXL","sha256":"forged"}).status_code == 200
    assert repo.get('model_library',m['id'],'library-http-owner')['sha256'] is None
    assert c.delete(f"/api/gpu/model-library/{m['id']}").status_code == 200


def test_http_security_paths_and_ownership(client):
    c,repo=client
    bad=c.post('/api/gpu/model-library',json={"source":"https","download_url":"https://example.com/base","filename":"../escape.safetensors","model_type":"vae"})
    assert bad.status_code == 422
    foreign=repo.create('model_library','someone-else',{"display_name":"private","filename":"hidden.safetensors","model_type":"vae","architecture":"unknown","state":"ready"})
    assert c.get('/api/gpu/model-library/' + foreign['id']).status_code == 422
    assert c.get('/api/gpu/model-library').json()['data']['items'] == []


def test_http_hf_dataset_resolve_and_add_roundtrip(client, monkeypatch):
    import hashlib

    import httpx
    from app.gpu.model_sources import SourceHTTP

    c, _repo = client
    commit = "d" * 40
    digest = hashlib.sha256(b"dataset-lora").hexdigest()

    def handler(request):
        assert request.url.raw_path.decode() == "/api/datasets/ACCC1380/Anima_Lora_Collection/revision/main?blobs=true"
        return httpx.Response(200, json={"sha": commit, "siblings": [
            {"rfilename": "upload/kazutake-hazano_v2_epoch28.safetensors", "lfs": {"sha256": digest, "size": 23074144}},
        ]})

    monkeypatch.setattr(
        "app.gpu.model_library.SourceHTTP",
        lambda tokens=None: SourceHTTP(tokens, client=httpx.Client(transport=httpx.MockTransport(handler)), resolver=lambda _h: ["8.8.8.8"]),
    )
    url = "https://huggingface.co/datasets/ACCC1380/Anima_Lora_Collection/resolve/main/upload/kazutake-hazano_v2_epoch28.safetensors"
    resolved = c.post("/api/gpu/model-library/resolve", json={"url": url})
    assert resolved.status_code == 200, resolved.text
    files = resolved.json()["data"]["files"]
    assert len(files) == 1
    assert files[0]["download_url"] == f"https://huggingface.co/datasets/ACCC1380/Anima_Lora_Collection/resolve/{commit}/upload/kazutake-hazano_v2_epoch28.safetensors"
    added = c.post("/api/gpu/model-library", json={**files[0], "model_type": "loras"})
    assert added.status_code == 201, added.text
    row = added.json()["data"]
    assert row["source_identity"]["repo_type"] == "datasets"
    assert row["expected_sha256"] == digest and row["expected_size"] == 23074144


def test_http_upscale_pt_and_pth_controlled_import(client, monkeypatch):
    import httpx
    from app.gpu.model_sources import SourceHTTP

    c, _repo = client
    commit = "d2db793b0909d31d651019f7aa17891616cc3327"
    ultra_sha = "a5812231fc936b42af08a5edba784195495d303d5b3248c24489ef0c4021fe01"

    def handler(request):
        path = request.url.raw_path.decode()
        if path == "/api/models/MochaPixel/4XUltrasharpV10/revision/main?blobs=true":
            return httpx.Response(200, json={"sha": commit, "siblings": [
                {"rfilename": "4xUltrasharp_4xUltrasharpV10.pt", "lfs": {"sha256": ultra_sha, "size": 66961958}},
            ]})
        if path == "/repos/xinntao/Real-ESRGAN/releases/tags/v0.2.2.4":
            return httpx.Response(200, json={"assets": [
                {"name": "RealESRGAN_x4plus_anime_6B.pth", "size": 17938799, "digest": None},
            ]})
        return httpx.Response(404)

    monkeypatch.setattr(
        "app.gpu.model_library.SourceHTTP",
        lambda tokens=None: SourceHTTP(tokens, client=httpx.Client(transport=httpx.MockTransport(handler)), resolver=lambda _h: ["8.8.8.8"]),
    )

    ultra_url = "https://huggingface.co/MochaPixel/4XUltrasharpV10/blob/main/4xUltrasharp_4xUltrasharpV10.pt"
    # Rejected under checkpoints
    denied = c.post("/api/gpu/model-library/resolve", json={"url": ultra_url, "model_type": "checkpoints"})
    assert denied.status_code == 422

    # Allowed under upscale_models and round-trips through POST /api/gpu/model-library
    ok_res = c.post("/api/gpu/model-library/resolve", json={"url": ultra_url, "model_type": "upscale_models"})
    assert ok_res.status_code == 200, ok_res.text
    file_item = ok_res.json()["data"]["files"][0]
    assert file_item["model_type"] == "upscale_models"
    added = c.post("/api/gpu/model-library", json={**file_item, "model_type": "upscale_models"})
    assert added.status_code == 201, added.text
    assert added.json()["data"]["expected_sha256"] == ultra_sha

    # Rejected if client tampers model_type back to checkpoints on POST /api/gpu/model-library
    tampered = c.post("/api/gpu/model-library", json={**file_item, "model_type": "checkpoints"})
    assert tampered.status_code == 422

    # Trusted GitHub Release .pth resolves with size under upscale_models
    gh_url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth"
    gh_res = c.post("/api/gpu/model-library/resolve", json={"url": gh_url, "model_type": "upscale_models"})
    assert gh_res.status_code == 200, gh_res.text
    gh_item = gh_res.json()["data"]["files"][0]
    assert gh_item["expected_size"] == 17938799
    gh_added = c.post("/api/gpu/model-library", json={**gh_item, "model_type": "upscale_models"})
    assert gh_added.status_code == 201, gh_added.text


def test_http_inspect_workflow_stateless_and_search_warnings(client, monkeypatch):
    import httpx
    from app.gpu.model_sources import SourceHTTP

    c, _repo = client

    raw_workflow = {
        "nodes": [
            {
                "id": 1,
                "type": "UNETLoader",
                "widgets_values": ["flux_dev_fp8.safetensors", "fp8_e4m3fn"],
                "properties": {
                    "models": [
                        {
                            "name": "flux_dev_fp8.safetensors",
                            "url": "https://huggingface.co/Comfy-Org/flux1-dev/resolve/main/flux_dev_fp8.safetensors",
                            "directory": "diffusion_models",
                        }
                    ]
                },
            },
            {
                "id": 2,
                "type": "LoraLoaderModelOnly",
                "widgets_values": ["cinema_lora.safetensors", 0.75],
            },
        ],
        "links": [],
    }

    resp = c.post("/api/gpu/model-library/inspect-workflow", json=raw_workflow)
    assert resp.status_code == 200, resp.text
    data = resp.json()["data"]
    assert data["format"] == "visual"
    assert data["summary"]["total"] == 2
    assert data["summary"]["with_source_hint"] == 1
    by_ref = {d["reference"]: d for d in data["dependencies"]}
    assert by_ref["flux_dev_fp8.safetensors"]["source_hint"] == "https://huggingface.co/Comfy-Org/flux1-dev/resolve/main/flux_dev_fp8.safetensors"
    assert not by_ref["cinema_lora.safetensors"].get("source_hint")

    # Invalid payload returns 422.
    bad = c.post("/api/gpu/model-library/inspect-workflow", json={"foo": "bar"})
    assert bad.status_code == 422

    # Search tolerates one upstream outage and returns warnings.
    def handler(request):
        if request.headers.get("host") == "civitai.com":
            return httpx.Response(502)
        return httpx.Response(200, json=[{"id": "Comfy-Org/flux1-dev"}])

    monkeypatch.setattr(
        "app.gpu.model_library.SourceHTTP",
        lambda tokens=None: SourceHTTP(tokens, client=httpx.Client(transport=httpx.MockTransport(handler)), resolver=lambda _h: ["8.8.8.8"]),
    )
    search_resp = c.get("/api/gpu/model-library/search?q=flux")
    assert search_resp.status_code == 200, search_resp.text
    search_data = search_resp.json()["data"]
    assert search_data["candidates"] == [{"name": "Comfy-Org/flux1-dev", "source": "huggingface", "url": "https://huggingface.co/Comfy-Org/flux1-dev"}]
    assert len(search_data["warnings"]) == 1
    assert search_data["auth_status"] == {"civitai": False, "huggingface": False}

    # Saving Civitai token reflects in search auth_status and forwards to civitai.red searches.
    c.put("/api/gpu/model-library/source-settings/civitai", json={"token": "civitai-secret-token"})
    seen_red = []

    def red_handler(request):
        seen_red.append((request.headers.get("host"), dict(request.url.params), request.headers.get("authorization")))
        if request.headers.get("host") == "civitai.red":
            return httpx.Response(200, json={"items": [{"id": 55, "name": "Red LoRA", "type": "LORA", "nsfw": True}]})
        return httpx.Response(404)

    monkeypatch.setattr(
        "app.gpu.model_library.SourceHTTP",
        lambda tokens=None: SourceHTTP(tokens, client=httpx.Client(transport=httpx.MockTransport(red_handler)), resolver=lambda _h: ["8.8.8.8"]),
    )
    red_resp = c.get("/api/gpu/model-library/search?q=red&source=civitai_red&include_nsfw=true&base_model=Illustrious")
    assert red_resp.status_code == 200, red_resp.text
    red_data = red_resp.json()["data"]
    assert red_data["auth_status"] == {"civitai": True, "huggingface": False}
    assert red_data["candidates"][0]["source"] == "civitai_red"
    assert red_data["candidates"][0]["url"] == "https://civitai.red/models/55"
    assert seen_red == [
        ("civitai.red", {"limit": "20", "nsfw": "true", "query": "red", "baseModels": "Illustrious"}, "Bearer civitai-secret-token")
    ]


@pytest.mark.parametrize("payload", [
    {"api_graph": {"1": {"class_typo": "VAELoader", "inputs": {"vae_name": "v.safetensors"}}}},
    {"image_extraction": {"prompt": ["invalid"]}},
    {"nodes": [{"id": 1, "type": "VAELoader", "widgets_values": ["v.safetensors"], "properties": ["invalid"]}]},
])
def test_inspector_rejects_malformed_graph(client, payload):
    c, _ = client
    response = c.post("/api/gpu/model-library/inspect-workflow", json=payload)
    assert response.status_code == 422, response.text


def test_inspector_recovers_valid_visual_graph_from_bundle(client):
    c, _ = client
    response = c.post("/api/gpu/model-library/inspect-workflow", json={
        "image_extraction": {
            "prompt": ["invalid"],
            "workflow": {"nodes": [{"id": 1, "type": "VAELoader", "widgets_values": ["v.safetensors"]}]},
        },
    })
    assert response.status_code == 200, response.text
    result = response.json()["data"]
    assert result["warnings"]
    assert result["dependencies"][0]["reference"] == "v.safetensors"
    assert result["models_ready"] is False


def test_catalog_items_ignore_retired_workflow_dependencies_and_allow_delete(client):
    c, repo = client
    owner = "library-http-owner"
    m1 = repo.create("model_library", owner, {
        "display_name": "Shared VAE", "filename": "ae.safetensors", "model_type": "vae",
        "architecture": "FLUX", "state": "ready", "size": 1024, "managed_file": True,
    })
    m2 = repo.create("model_library", owner, {
        "display_name": "Unused LoRA", "filename": "unused.safetensors", "model_type": "loras",
        "architecture": "FLUX", "state": "ready", "size": 2048, "managed_file": False,
    })
    # Verify retired v1 gpu_model_dependencies table is not registered and model deletion succeeds cleanly
    from sqlalchemy import inspect as sa_inspect

    assert "gpu_model_dependencies" not in set(sa_inspect(repo.store.engine).get_table_names())

    items = {item["id"]: item for item in c.get("/api/gpu/model-library").json()["data"]["items"]}
    assert items[m1["id"]]["reference_count"] == 0
    assert items[m1["id"]]["managed_file"] is True
    assert items[m2["id"]]["reference_count"] == 0
    assert items[m2["id"]]["managed_file"] is False

    deleted = c.delete(f"/api/gpu/model-library/{m1['id']}")
    assert deleted.status_code == 200, deleted.text
    assert deleted.json()["data"]["removed"] == m1["id"]


def test_http_civitai_red_resolve_and_add_roundtrip(client, monkeypatch):
    import hashlib

    import httpx
    from app.gpu.model_sources import SourceHTTP

    c, _repo = client
    digest = hashlib.sha256(b"civitai-red-lora").hexdigest()

    def handler(request):
        assert request.headers["host"] == "civitai.red"
        assert request.url.path == "/api/v1/model-versions/3270971"
        return httpx.Response(200, json={
            "id": 3270971,
            "modelId": 2771337,
            "name": "v2.0",
            "baseModel": "Krea 2",
            "trainedWords": [],
            "model": {"name": "Z3ZZ4 Krea 2", "type": "LORA"},
            "files": [
                {
                    "id": 3154864,
                    "name": "z3zz4-k2-5_c1-st6000.safetensors",
                    "sizeKB": 229180.23,
                    "hashes": {"SHA256": digest},
                    "downloadUrl": "https://civitai.red/api/download/models/3270971?fileId=3154864",
                }
            ],
        })

    monkeypatch.setattr(
        "app.gpu.model_library.SourceHTTP",
        lambda tokens=None: SourceHTTP(tokens, client=httpx.Client(transport=httpx.MockTransport(handler)), resolver=lambda _h: ["8.8.8.8"]),
    )

    for url in (
        "https://civitai.red/api/download/models/3270971?fileId=3154864",
        "https://civitai.red/models/2771337?modelVersionId=3270971&utm_source=chatgpt.com",
    ):
        resolved = c.post("/api/gpu/model-library/resolve", json={"url": url, "model_type": "loras"})
        assert resolved.status_code == 200, resolved.text
        files = resolved.json()["data"]["files"]
        assert len(files) == 1
        choice = files[0]
        assert choice["source"] == "civitai"
        assert choice["filename"] == "z3zz4-k2-5_c1-st6000.safetensors"
        assert choice["source_url"] == "https://civitai.red/models/2771337?modelVersionId=3270971"
        assert choice["download_url"] == "https://civitai.red/api/download/models/3270971?fileId=3154864"

        created = c.post("/api/gpu/model-library", json=choice)
        assert created.status_code == 201, created.text
        row = created.json()["data"]
        assert row["source"] == "civitai"
        assert row["filename"] == "z3zz4-k2-5_c1-st6000.safetensors"
        assert row["expected_sha256"] == digest


def test_http_remote_only_virtual_model_roundtrip_and_upgrade(client, monkeypatch):
    import hashlib

    import httpx
    from app.gpu.model_sources import SourceHTTP

    c, _repo = client
    commit = "e" * 40
    digest = hashlib.sha256(b"virtual-hf-weights").hexdigest()

    def handler(request):
        if request.url.path == "/api/models/org/demo/revision/main":
            return httpx.Response(200, json={
                "sha": commit,
                "siblings": [{
                    "rfilename": "demo_virtual.safetensors",
                    "lfs": {"sha256": digest, "size": 4096},
                }],
            })
        return httpx.Response(404)

    monkeypatch.setattr(
        "app.gpu.model_library.SourceHTTP",
        lambda tokens=None: SourceHTTP(tokens, client=httpx.Client(transport=httpx.MockTransport(handler)), resolver=lambda _h: ["8.8.8.8"]),
    )

    resolved = c.post("/api/gpu/model-library/resolve", json={
        "url": "https://huggingface.co/org/demo/blob/main/demo_virtual.safetensors",
        "model_type": "diffusion_models",
    })
    assert resolved.status_code == 200, resolved.text
    choice = resolved.json()["data"]["files"][0]

    created = c.post("/api/gpu/model-library", json={**choice, "model_type": "diffusion_models", "remote_only": True})
    assert created.status_code == 201, created.text
    row = created.json()["data"]
    assert row["state"] == "remote_only"
    assert row.get("drive_file_id") is None
    assert row["expected_sha256"] == digest
    assert row["expected_size"] == 4096

    listed = c.get("/api/gpu/model-library")
    assert listed.status_code == 200
    stats = listed.json()["data"]["statistics"]
    assert stats["count"] == 1
    assert stats["remote_only_count"] == 1
    assert stats["bytes"] == 0

    filtered = c.get("/api/gpu/model-library", params={"state": "remote_only"})
    assert filtered.status_code == 200
    assert len(filtered.json()["data"]["items"]) == 1

    # No download task was created
    tasks = c.get("/api/gpu/model-library/tasks")
    assert tasks.status_code == 200
    assert tasks.json()["data"] == []

    # Upgrading to Drive cache via /prepare creates a pending task
    prep = c.post(f"/api/gpu/model-library/{row['id']}/prepare", json={"action": "prepare"})
    assert prep.status_code == 202
    assert prep.json()["data"]["state"] == "pending"


def test_http_civitai_obfuscated_filename_preserves_client_name(client, monkeypatch):
    """When Civitai still returns obfuscated LoRA.safetensors on re-resolve, preserve safe client filename."""
    from app.gpu import model_library as ml

    sha = "a" * 64
    obfuscated_opt = {
        "display_name": "Kardia Style",
        "filename": "LoRA.safetensors",
        "model_type": "loras",
        "architecture": "Illustrious",
        "source": "civitai",
        "source_url": "https://civitai.com/models/555?modelVersionId=777",
        "download_url": "https://civitai.com/api/download/models/777",
        "expected_sha256": sha,
        "expected_size": None,
        "source_identity": {"model_id": 555, "version_id": 777, "file_id": 999},
    }
    monkeypatch.setattr(ml.ModelLibrary, "resolve", lambda self, body: [dict(obfuscated_opt)])

    c, _ = client
    created = c.post(
        "/api/gpu/model-library",
        json={
            **obfuscated_opt,
            "filename": "kardia-000009.safetensors",
            "relative_path": "kardia-000009.safetensors",
            "remote_only": True,
        },
    )
    assert created.status_code == 201, created.text
    row = created.json()["data"]
    assert row["filename"] == "kardia-000009.safetensors"
    assert row["relative_path"] == "kardia-000009.safetensors"
