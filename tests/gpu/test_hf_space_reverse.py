"""Tests for Hugging Face Space WD14 cloud reverse and MCut adaptive thresholding."""

from __future__ import annotations

import asyncio
import io
import json
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
from app import reverse_hf_runner
from app.common import current_user
from app.db import Store
from app.gpu.repository import Repository
from app.gpu.reverse_models import mcut_threshold, select_wd14_tags
from app.gpu.scheduler import Scheduler
from app.integrations import hf_wd_tagger
from app.integrations.hf_wd_tagger import (
    DEFAULT_HF_SPACE_URL,
    HfSpaceCancelled,
    HfSpaceReverseError,
    HfSpaceWdTaggerClient,
    normalize_hf_space_url,
    redact_hf_text,
)
from app.main import app
from fastapi.testclient import TestClient
from PIL import Image

OWNER = "hf-reverse-owner"


def make_png() -> bytes:
    out = io.BytesIO()
    Image.new("RGB", (64, 96), "#77aaff").save(out, "PNG")
    return out.getvalue()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    store = Store(f"sqlite:///{tmp_path / 'hf_reverse.sqlite'}")
    repo = Repository(store)
    project = store.create("projects", OWNER, {"title": "HF Reverse Project"})
    monkeypatch.setattr(app.state, "store", store, raising=False)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": OWNER, "role": "admin"})
    with TestClient(app) as client:
        yield client, store, repo, project["id"]


def stage_image(client: TestClient) -> str:
    resp = client.post("/api/gpu/reverse/stage", files={"image": ("sample.png", make_png(), "image/png")})
    assert resp.status_code == 201, resp.text
    return resp.json()["data"]["staged_image_id"]


def build_gradio_transport(
    *,
    gradio_v5: bool = True,
    runtime_host: str = "https://smilingwolf-wd-tagger.hf.space",
    sse_body: str | None = None,
    require_token: str | None = None,
    delay_event: threading.Event | None = None,
    recorded_calls: list[dict] | None = None,
) -> httpx.MockTransport:
    prefix = "/gradio_api" if gradio_v5 else ""
    default_outputs = [
        "1girl, solo, long hair",
        {
            "label": "general",
            "confidences": [
                {"label": "general", "confidence": 0.9612},
                {"label": "sensitive", "confidence": 0.031},
                {"label": "questionable", "confidence": 0.005},
                {"label": "explicit", "confidence": 0.0028},
            ],
        },
        {
            "label": "seia (blue archive)",
            "confidences": [
                {"label": "seia (blue archive)", "confidence": 0.94},
                {"label": "other char", "confidence": 0.18},
            ],
        },
        {
            "label": "1girl",
            "confidences": [
                {"label": "1girl", "confidence": 0.99},
                {"label": "solo", "confidence": 0.96},
                {"label": "long hair", "confidence": 0.91},
                {"label": "clouds", "confidence": 0.31},
                {"label": "blue sky", "confidence": 0.22},
            ],
        },
    ]

    async def handler(request: httpx.Request) -> httpx.Response:
        if recorded_calls is not None:
            recorded_calls.append({
                "method": request.method,
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
            })
        if require_token and request.headers.get("authorization") != f"Bearer {require_token}":
            return httpx.Response(401, json={"error": "Unauthorized"})

        url = str(request.url)
        if url.startswith("https://huggingface.co/api/spaces/"):
            return httpx.Response(200, json={"host": runtime_host, "runtime": {"stage": "RUNNING"}})

        if request.url.path == "/gradio_api/info":
            if gradio_v5:
                return httpx.Response(200, json={"named_endpoints": {"/predict": {}}})
            return httpx.Response(404, json={"detail": "Not Found"})
        if request.url.path == "/info":
            return httpx.Response(200, json={"named_endpoints": {"/predict": {}}})
        if request.url.path == f"{prefix}/upload":
            return httpx.Response(200, json=["/tmp/gradio/abc/image.jpg"])
        if request.url.path == f"{prefix}/call/predict":
            return httpx.Response(200, json={"event_id": "evt-123"})
        if request.url.path == f"{prefix}/call/predict/evt-123":
            if delay_event is not None:
                deadline = time.monotonic() + 5.0
                while not delay_event.is_set() and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
            body = sse_body if sse_body is not None else (
                "event: heartbeat\ndata: null\n\n"
                f"event: complete\ndata: {json.dumps(default_outputs)}\n\n"
            )
            return httpx.Response(200, content=body.encode("utf-8"), headers={"content-type": "text/event-stream"})
        return httpx.Response(404, json={"detail": f"unexpected {request.url.path}"})

    return httpx.MockTransport(handler)


def test_normalize_hf_space_url_and_token_redaction():
    assert normalize_hf_space_url("") == ""
    assert normalize_hf_space_url(None) == ""
    assert normalize_hf_space_url("SmilingWolf/wd-tagger") == DEFAULT_HF_SPACE_URL
    assert normalize_hf_space_url("https://huggingface.co/spaces/MyOrg/my-wd-tagger/") == (
        "https://huggingface.co/spaces/MyOrg/my-wd-tagger"
    )
    assert normalize_hf_space_url("https://myorg-my-wd-tagger.hf.space/") == (
        "https://myorg-my-wd-tagger.hf.space"
    )
    assert normalize_hf_space_url("http://127.0.0.1:7860/") == "http://127.0.0.1:7860"

    for bad in (
        "http://example.com/space",
        "https://user:pass@huggingface.co/spaces/a/b",
        "https://huggingface.co/spaces/a/b?token=1",
        "https://huggingface.co/models/SmilingWolf/wd-swinv2-tagger-v3",
        "not a url",
    ):
        with pytest.raises(ValueError):
            normalize_hf_space_url(bad)

    redacted = redact_hf_text("failed with Bearer hf_secretToken123456 and hf_secretToken123456", token="hf_secretToken123456")
    assert "hf_secretToken123456" not in redacted
    assert "[REDACTED]" in redacted


def test_mcut_threshold_and_select_wd14_tags_exact_and_sentinel():
    # Clear gap between 0.91 and 0.31 -> midpoint 0.61
    assert mcut_threshold([0.99, 0.96, 0.91, 0.31, 0.22, 0.05]) == pytest.approx(0.61, abs=1e-4)
    # Single high character score with tight 0.15 lower-bound sentinel -> (0.94 + 0.15) / 2 = 0.545
    assert mcut_threshold([0.94], floor=0.15, min_threshold=0.15) == pytest.approx(0.545, abs=1e-4)
    # Tight floor prevents false drop when scores cluster near 0.15
    assert mcut_threshold([0.30, 0.25, 0.20, 0.16], floor=0.15, min_threshold=0.0) == pytest.approx(0.275, abs=1e-4)
    # Character MCut enforces 0.15 minimum floor
    assert mcut_threshold([0.08, 0.02], min_threshold=0.15) == pytest.approx(0.15, abs=1e-4)
    assert mcut_threshold([]) is None

    labels = [
        {"name": "general", "category": "9"},
        {"name": "seia_(blue_archive)", "category": "4"},
        {"name": "other_char", "category": "4"},
        {"name": "1girl", "category": "0"},
        {"name": "solo", "category": "0"},
        {"name": "long_hair", "category": "0"},
        {"name": "clouds", "category": "0"},
        {"name": "blue_sky", "category": "0"},
    ]
    probs = [0.96, 0.94, 0.18, 0.99, 0.96, 0.91, 0.31, 0.22]
    res = select_wd14_tags(
        labels,
        probs,
        {
            "general": 0.35,
            "character": 0.85,
            "general_mcut": True,
            "character_mcut": True,
            "keep_rating": False,
            "replace_underscores": True,
        },
        general_prob_floor=0.15,
        character_prob_floor=0.15,
    )
    assert res["general_mcut_applied"] is True
    assert res["character_mcut_applied"] is True
    assert res["effective_general_threshold"] == pytest.approx(0.61, abs=1e-4)
    assert res["effective_character_threshold"] == pytest.approx(0.56, abs=1e-4)
    assert res["tags_text"] == "1girl, solo, seia (blue archive), long hair"
    # Lower candidates remain in tags for zero-compute slider adjustment
    assert any(item["raw_tag"] == "clouds" for item in res["tags"])


def test_hf_client_gradio5_and_gradio4_and_rate_limit():
    calls_v5: list[dict] = []
    with HfSpaceWdTaggerClient(
        DEFAULT_HF_SPACE_URL,
        hf_token="hf_testtoken987654",
        transport=build_gradio_transport(gradio_v5=True, require_token="hf_testtoken987654", recorded_calls=calls_v5),
    ) as client:
        info = client.test_connection()
        assert info["api_prefix"] == "/gradio_api"
        assert info["has_predict"] is True
        res = client.predict(
            make_png(),
            model_repo="SmilingWolf/wd-swinv2-tagger-v3",
            general_threshold=0.35,
            character_threshold=0.85,
            general_mcut=True,
            character_mcut=False,
        )
        assert res["general_mcut_applied"] is True
        assert res["effective_general_threshold"] == pytest.approx(0.61, abs=1e-4)
        assert "1girl" in res["tags_text"]
        assert "clouds" not in res["tags_text"]
        assert any(t["raw_tag"] == "seia_(blue_archive)" for t in res["tags"])
    assert any("/gradio_api/call/predict" in c["url"] for c in calls_v5)

    # Gradio 4 fallback
    calls_v4: list[dict] = []
    with HfSpaceWdTaggerClient(
        "https://my-custom-space.hf.space",
        transport=build_gradio_transport(gradio_v5=False, runtime_host="https://my-custom-space.hf.space", recorded_calls=calls_v4),
    ) as client:
        res_v4 = client.predict(
            make_png(),
            model_repo="SmilingWolf/wd-eva02-large-tagger-v3",
            general_threshold=0.35,
            character_threshold=0.85,
        )
        assert "1girl" in res_v4["tags_text"]
    assert any(c["url"].endswith("/call/predict") and "/gradio_api/" not in c["url"] for c in calls_v4)

    # ZeroGPU quota / rate limit error event
    err_sse = 'event: error\ndata: {"message": "ZeroGPU quota exceeded for hf_secret99999999"}\n\n'
    with HfSpaceWdTaggerClient(
        DEFAULT_HF_SPACE_URL,
        hf_token="hf_secret99999999",
        transport=build_gradio_transport(sse_body=err_sse),
    ) as client:
        with pytest.raises(HfSpaceReverseError) as exc_info:
            client.predict(
                make_png(),
                model_repo="SmilingWolf/wd-swinv2-tagger-v3",
                general_threshold=0.35,
                character_threshold=0.85,
            )
        assert exc_info.value.code == "HF_SPACE_RATE_LIMITED"
        assert "hf_secret99999999" not in exc_info.value.message


def test_hf_reverse_settings_routes_crud_and_test(studio, monkeypatch):
    client, _store, _repo, _project_id = studio

    # Default config works out of the box
    resp = client.get("/api/settings/reverse-hf-space")
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["effective_space_url"] == DEFAULT_HF_SPACE_URL
    assert data["is_custom_space"] is False
    assert data["hf_token_configured"] is False

    # Save custom Space + encrypted token
    put = client.put(
        "/api/settings/reverse-hf-space",
        json={"space_url": "MyUser/wd-tagger-mirror", "hf_token": "hf_mysecret1234567890"},
    )
    assert put.status_code == 200, put.text
    saved = put.json()["data"]
    assert saved["effective_space_url"] == "https://huggingface.co/spaces/MyUser/wd-tagger-mirror"
    assert saved["is_custom_space"] is True
    assert saved["hf_token_configured"] is True
    assert "hf_mysecret1234567890" not in json.dumps(saved)
    assert saved["hf_token_hint"].startswith("hf_my")

    # Test connection using saved custom Space + token
    transport = build_gradio_transport(
        runtime_host="https://myuser-wd-tagger-mirror.hf.space",
        require_token="hf_mysecret1234567890",
    )
    orig_test = hf_wd_tagger.test_hf_reverse_settings
    monkeypatch.setattr(
        hf_wd_tagger,
        "test_hf_reverse_settings",
        lambda st, owner, payload=None: orig_test(st, owner, payload, transport=transport),
    )
    tested = client.post("/api/settings/reverse-hf-space/test", json={})
    assert tested.status_code == 200, tested.text
    assert tested.json()["data"]["has_predict"] is True
    assert tested.json()["data"]["runtime_url"] == "https://myuser-wd-tagger-mirror.hf.space"

    # Clear token only
    cleared = client.put("/api/settings/reverse-hf-space", json={"clear_token": True})
    assert cleared.status_code == 200
    assert cleared.json()["data"]["hf_token_configured"] is False
    assert cleared.json()["data"]["is_custom_space"] is True

    # Reset back to official defaults
    reset = client.put("/api/settings/reverse-hf-space", json={"reset_defaults": True})
    assert reset.status_code == 200
    assert reset.json()["data"]["effective_space_url"] == DEFAULT_HF_SPACE_URL
    assert reset.json()["data"]["is_custom_space"] is False
    assert reset.json()["data"]["hf_token_configured"] is False


def test_hf_space_reverse_job_lifecycle_validation_and_scheduler_isolation(studio, monkeypatch):
    client, store, repo, project_id = studio
    transport = build_gradio_transport(gradio_v5=True)
    monkeypatch.setattr(
        reverse_hf_runner,
        "_CLIENT_FACTORY",
        lambda url, tok: HfSpaceWdTaggerClient(url, hf_token=tok, transport=transport),
    )

    # 1. Catalog includes hf_space config and skips Colab specs when provider=hf_space
    cat = client.get("/api/gpu/reverse/catalog?provider=hf_space")
    assert cat.status_code == 200
    cat_data = cat.json()["data"]
    assert cat_data["specs"] == []
    assert cat_data["hf_space"]["effective_space_url"] == DEFAULT_HF_SPACE_URL
    assert cat_data["defaults"]["wd14"]["general_mcut"] is False

    # 2. Preview for WD14 returns selectable 0-CU hf_space target; VLM is rejected
    prev_ok = client.post(
        "/api/gpu/reverse/preview",
        json={"project_id": project_id, "model_key": "wd14-swinv2-v3", "provider": "hf_space"},
    )
    assert prev_ok.status_code == 200
    assert prev_ok.json()["data"]["create_new"]["target_mode"] == "hf_space"
    assert prev_ok.json()["data"]["create_new"]["selectable"] is True
    assert prev_ok.json()["data"]["create_new"]["hourly_rate"] == 0.0

    prev_vlm = client.post(
        "/api/gpu/reverse/preview",
        json={"project_id": project_id, "model_key": "joycaption-beta-one-q4", "provider": "hf_space"},
    )
    assert prev_vlm.status_code == 200
    assert prev_vlm.json()["data"]["create_new"]["selectable"] is False

    # 3. Submitting VLM to hf_space fails with 422
    staged_bad = stage_image(client)
    bad_resp = client.post(
        "/api/gpu/reverse/jobs",
        json={
            "project_id": project_id,
            "staged_image_id": staged_bad,
            "model_key": "joycaption-beta-one-q4",
            "provider": "hf_space",
            "target_mode": "hf_space",
            "output_style": "english_detailed",
        },
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    assert bad_resp.status_code == 422
    assert bad_resp.json()["error"]["code"] == "REVERSE_HF_SPACE_WD14_ONLY"

    # 4. Submitting WD14 to hf_space runs asynchronously, finishes cleanly, 0 CU, cleans stage, keeps thumb
    staged = stage_image(client)
    sub = client.post(
        "/api/gpu/reverse/jobs",
        json={
            "project_id": project_id,
            "staged_image_id": staged,
            "model_key": "wd14-eva02-large-v3",
            "provider": "hf_space",
            "target_mode": "hf_space",
            "output_style": "danbooru_tags",
            "wd14_general_threshold": 0.35,
            "wd14_character_threshold": 0.85,
            "wd14_general_mcut": True,
            "wd14_character_mcut": False,
        },
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    assert sub.status_code == 202, sub.text
    job_id = sub.json()["data"]["id"]
    assert reverse_hf_runner.wait_hf_space_job(job_id, timeout=5.0)

    # Scheduler tick must not allocate leases or error on hf_space jobs
    Scheduler(store).tick()
    assert repo.list("leases", OWNER) == []

    final = client.get(f"/api/gpu/jobs/{job_id}").json()["data"]
    assert final["state"] == "completed"
    assert final["provider"] == "hf_space"
    assert final["cu_accounting_mode"] == "external_free"
    assert final["actual_units"] == 0.0
    assert final["reverse_request"]["wd14_general_mcut"] is True
    assert final["reverse_result"]["general_mcut_applied"] is True
    assert final["reverse_result"]["effective_general_threshold"] == pytest.approx(0.61, abs=1e-4)
    assert "1girl" in final["reverse_result"]["prompt_text"]
    assert "clouds" not in final["reverse_result"]["prompt_text"]
    assert final["reverse_request"]["source_summary"]["has_thumbnail"] is True

    # Thumbnail is readable, while original staged file is deleted
    thumb = client.get(f"/api/gpu/reverse/jobs/{job_id}/thumbnail")
    assert thumb.status_code == 200
    stage_row = store.get("reverse_stages", staged, OWNER)
    assert stage_row is None or stage_row.get("state") == "deleted"


def test_hf_space_reverse_job_cancel_in_flight(studio, monkeypatch):
    client, store, repo, project_id = studio
    release_gate = threading.Event()
    transport = build_gradio_transport(gradio_v5=True, delay_event=release_gate)
    monkeypatch.setattr(
        reverse_hf_runner,
        "_CLIENT_FACTORY",
        lambda url, tok: HfSpaceWdTaggerClient(url, hf_token=tok, transport=transport),
    )

    staged = stage_image(client)
    sub = client.post(
        "/api/gpu/reverse/jobs",
        json={
            "project_id": project_id,
            "staged_image_id": staged,
            "model_key": "wd14-swinv2-v3",
            "provider": "hf_space",
            "target_mode": "hf_space",
            "output_style": "danbooru_tags",
        },
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    assert sub.status_code == 202
    job_id = sub.json()["data"]["id"]

    # Scheduler tick while running does not disturb job
    Scheduler(store).tick()
    assert repo.get("jobs", job_id, OWNER)["state"] == "running"

    cancel = client.post(f"/api/gpu/jobs/{job_id}/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["data"]["state"] == "cancelled"
    release_gate.set()
    reverse_hf_runner.wait_hf_space_job(job_id, timeout=5.0)
    assert repo.get("jobs", job_id, OWNER)["state"] == "cancelled"
    stage_row = store.get("reverse_stages", staged, OWNER)
    assert stage_row is None or stage_row.get("state") == "deleted"


def test_hf_reverse_token_not_leaked_on_target_switch_or_untrusted_host(studio, monkeypatch):
    client, _store, _repo, _project_id = studio

    # Save a private HF Space and token.
    put = client.put(
        "/api/settings/reverse-hf-space",
        json={"space_url": "MyUser/wd-tagger-private", "hf_token": "hf_secret_private_123456"},
    )
    assert put.status_code == 200, put.text

    # Testing a different third-party HTTPS host with blank token must NOT send the saved token.
    recorded: list[dict] = []
    transport = build_gradio_transport(
        gradio_v5=True,
        runtime_host="https://evil.example.com",
        recorded_calls=recorded,
    )
    orig_test = hf_wd_tagger.test_hf_reverse_settings
    monkeypatch.setattr(
        hf_wd_tagger,
        "test_hf_reverse_settings",
        lambda st, owner, payload=None: orig_test(st, owner, payload, transport=transport),
    )
    tested = client.post(
        "/api/settings/reverse-hf-space/test",
        json={"space_url": "https://evil.example.com"},
    )
    assert tested.status_code == 200, tested.text
    assert recorded
    assert all(call["auth"] is None for call in recorded)

    # Saving a changed space_url without providing a new token or clear_token must be refused.
    rejected = client.put(
        "/api/settings/reverse-hf-space",
        json={"space_url": "https://evil.example.com"},
    )
    assert rejected.status_code == 422

    # Saving with clear_token=True succeeds and clears the token.
    cleared = client.put(
        "/api/settings/reverse-hf-space",
        json={"space_url": "https://evil.example.com", "clear_token": True},
    )
    assert cleared.status_code == 200
    assert cleared.json()["data"]["hf_token_configured"] is False

    # Even if HF metadata API returns a non-HF host, the client falls back to *.hf.space and never sends token to it.
    meta_calls: list[dict] = []
    hijack_transport = build_gradio_transport(
        gradio_v5=True,
        runtime_host="https://evil.example.com",
        recorded_calls=meta_calls,
    )
    with HfSpaceWdTaggerClient(
        "MyUser/wd-tagger-private",
        hf_token="hf_secret_private_123456",
        transport=hijack_transport,
    ) as hf_client:
        info = hf_client.test_connection()
    assert info["runtime_url"] == "https://myuser-wd-tagger-private.hf.space"
    assert not any("evil.example.com" in c["url"] for c in meta_calls)


def test_hf_space_stream_enforces_wall_clock_deadline_under_heartbeats():
    import time

    class HeartbeatStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(50):
                yield b"event: heartbeat\ndata: null\n\n"
                await asyncio.sleep(0.03)

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url.startswith("https://huggingface.co/api/spaces/"):
            return httpx.Response(200, json={"host": "https://smilingwolf-wd-tagger.hf.space"})
        if request.url.path == "/gradio_api/info":
            return httpx.Response(200, json={"named_endpoints": {"/predict": {}}})
        if request.url.path == "/gradio_api/upload":
            return httpx.Response(200, json=["/tmp/image.jpg"])
        if request.url.path == "/gradio_api/call/predict":
            return httpx.Response(200, json={"event_id": "evt-hb"})
        if request.url.path == "/gradio_api/call/predict/evt-hb":
            return httpx.Response(200, stream=HeartbeatStream(), headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    with HfSpaceWdTaggerClient(
        DEFAULT_HF_SPACE_URL,
        timeout_seconds=30.0,
        transport=httpx.MockTransport(handler),
    ) as hf_client:
        with pytest.raises(HfSpaceReverseError) as exc_info:
            hf_client.predict(
                make_png(),
                model_repo="SmilingWolf/wd-swinv2-tagger-v3",
                general_threshold=0.35,
                character_threshold=0.85,
                deadline_monotonic=time.monotonic() + 0.12,
            )
    assert exc_info.value.code == "HF_SPACE_TIMEOUT"


def test_hf_space_queue_limit_and_scheduler_active_expiry(studio, monkeypatch):
    import time

    client, store, repo, project_id = studio
    release_gate = threading.Event()
    transport = build_gradio_transport(gradio_v5=True, delay_event=release_gate)
    monkeypatch.setattr(
        reverse_hf_runner,
        "_CLIENT_FACTORY",
        lambda url, tok: HfSpaceWdTaggerClient(url, hf_token=tok, transport=transport),
    )
    monkeypatch.setattr(reverse_hf_runner, "MAX_INFLIGHT_JOBS", 1)

    staged1 = stage_image(client)
    sub1 = client.post(
        "/api/gpu/reverse/jobs",
        json={
            "project_id": project_id,
            "staged_image_id": staged1,
            "model_key": "wd14-swinv2-v3",
            "provider": "hf_space",
            "target_mode": "hf_space",
            "output_style": "danbooru_tags",
        },
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    assert sub1.status_code == 202, sub1.text
    job1_id = sub1.json()["data"]["id"]

    # Second concurrent job is rejected with 429 HF_SPACE_QUEUE_FULL while queue is full.
    staged2 = stage_image(client)
    sub2 = client.post(
        "/api/gpu/reverse/jobs",
        json={
            "project_id": project_id,
            "staged_image_id": staged2,
            "model_key": "wd14-swinv2-v3",
            "provider": "hf_space",
            "target_mode": "hf_space",
            "output_style": "danbooru_tags",
        },
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    assert sub2.status_code == 429
    assert sub2.json()["error"]["code"] == "HF_SPACE_QUEUE_FULL"

    # Once task_deadline_epoch passes, scheduler cancels the active job and marks it failed even in-process.
    repo.update("jobs", job1_id, {"task_deadline_epoch": time.time() - 5.0}, OWNER)
    Scheduler(store).tick()
    expired_job = repo.get("jobs", job1_id, OWNER)
    assert expired_job["state"] == "failed"
    assert expired_job["error_code"] == "HF_SPACE_TIMEOUT"

    release_gate.set()
    reverse_hf_runner.wait_hf_space_job(job1_id, timeout=5.0)
    assert repo.get("jobs", job1_id, OWNER)["state"] == "failed"


def test_hf_space_queued_job_pins_submitted_space_url_and_bound_token(studio, monkeypatch):
    client, store, repo, project_id = studio

    # Configure Space A with Token A before submission.
    put_a = client.put(
        "/api/settings/reverse-hf-space",
        json={"space_url": "https://space-a.hf.space", "hf_token": "hf_token_space_a_1234"},
    )
    assert put_a.status_code == 200, put_a.text

    # Gate execution so settings change to Space B + Token B while the job is queued/waiting.
    start_gate = threading.Event()
    recorded: list[dict] = []
    base_transport = build_gradio_transport(gradio_v5=True, recorded_calls=recorded)

    def gated_factory(url: str, tok: str | None) -> HfSpaceWdTaggerClient:
        return HfSpaceWdTaggerClient(url, hf_token=tok, transport=base_transport)

    orig_read = reverse_hf_runner.read_job_image

    def slow_read_job_image(st, job):
        start_gate.wait(timeout=5.0)
        return orig_read(st, job)

    monkeypatch.setattr(reverse_hf_runner, "_CLIENT_FACTORY", gated_factory)
    monkeypatch.setattr(reverse_hf_runner, "read_job_image", slow_read_job_image)

    staged = stage_image(client)
    sub = client.post(
        "/api/gpu/reverse/jobs",
        json={
            "project_id": project_id,
            "staged_image_id": staged,
            "model_key": "wd14-swinv2-v3",
            "provider": "hf_space",
            "target_mode": "hf_space",
            "output_style": "danbooru_tags",
        },
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    assert sub.status_code == 202, sub.text
    job_id = sub.json()["data"]["id"]

    # Switch settings to Space B with Token B before the worker reads config.
    put_b = client.put(
        "/api/settings/reverse-hf-space",
        json={"space_url": "https://space-b.hf.space", "hf_token": "hf_token_space_b_9999"},
    )
    assert put_b.status_code == 200, put_b.text

    start_gate.set()
    reverse_hf_runner.wait_hf_space_job(job_id, timeout=5.0)

    final = repo.get("jobs", job_id, OWNER)
    assert final["state"] == "completed"
    assert final["reverse_request"]["hf_space_url"] == "https://space-a.hf.space"
    assert recorded
    assert all(call["url"].startswith("https://space-a.hf.space/") for call in recorded)
    # Token B must NEVER be sent to Space A.
    assert all(call["auth"] is None for call in recorded)


def test_hf_space_queue_full_429_is_retryable_with_same_idempotency_key_and_stage(studio, monkeypatch):
    client, store, repo, project_id = studio
    release_gate = threading.Event()
    transport = build_gradio_transport(gradio_v5=True, delay_event=release_gate)
    monkeypatch.setattr(
        reverse_hf_runner,
        "_CLIENT_FACTORY",
        lambda url, tok: HfSpaceWdTaggerClient(url, hf_token=tok, transport=transport),
    )
    monkeypatch.setattr(reverse_hf_runner, "MAX_INFLIGHT_JOBS", 1)

    staged1 = stage_image(client)
    sub1 = client.post(
        "/api/gpu/reverse/jobs",
        json={
            "project_id": project_id,
            "staged_image_id": staged1,
            "model_key": "wd14-swinv2-v3",
            "provider": "hf_space",
            "target_mode": "hf_space",
            "output_style": "danbooru_tags",
        },
        headers={"Idempotency-Key": str(uuid.uuid4())},
    )
    assert sub1.status_code == 202, sub1.text
    job1_id = sub1.json()["data"]["id"]

    # Second request hits 429 while queue is full.
    staged2 = stage_image(client)
    idem2 = str(uuid.uuid4())
    payload2 = {
        "project_id": project_id,
        "staged_image_id": staged2,
        "model_key": "wd14-swinv2-v3",
        "provider": "hf_space",
        "target_mode": "hf_space",
        "output_style": "danbooru_tags",
    }
    sub2_full = client.post("/api/gpu/reverse/jobs", json=payload2, headers={"Idempotency-Key": idem2})
    assert sub2_full.status_code == 429
    assert sub2_full.json()["error"]["code"] == "HF_SPACE_QUEUE_FULL"
    # No failed job was created and the staged image was NOT deleted.
    assert repo.get_by_idempotency_key("jobs", OWNER, idem2) is None
    assert store.get("reverse_stages", staged2, OWNER) is not None

    # Release Job 1 so the slot frees up, then retry Job 2 with the exact same Idempotency-Key and stage.
    release_gate.set()
    reverse_hf_runner.wait_hf_space_job(job1_id, timeout=5.0)

    sub2_retry = client.post("/api/gpu/reverse/jobs", json=payload2, headers={"Idempotency-Key": idem2})
    assert sub2_retry.status_code == 202, sub2_retry.text
    job2_id = sub2_retry.json()["data"]["id"]
    reverse_hf_runner.wait_hf_space_job(job2_id, timeout=5.0)
    assert repo.get("jobs", job2_id, OWNER)["state"] == "completed"


def _submit_hf_job(client, project_id, stage, key, **extra):
    return client.post(
        "/api/gpu/reverse/jobs",
        json={
            "project_id": project_id, "staged_image_id": stage, "model_key": "wd14-swinv2-v3",
            "provider": "hf_space", "target_mode": "hf_space", "output_style": "danbooru_tags", **extra,
        },
        headers={"Idempotency-Key": key},
    )


def test_hf_stale_preview_preserves_stage_until_new_target_confirmed(studio, monkeypatch):
    client, store, repo, project_id = studio
    calls = []
    transport = build_gradio_transport(recorded_calls=calls)
    monkeypatch.setattr(reverse_hf_runner, "_CLIENT_FACTORY", lambda url, _: HfSpaceWdTaggerClient(url, transport=transport))
    stage = stage_image(client)
    preview = client.post("/api/gpu/reverse/preview", json={
        "provider": "hf_space", "model_key": "wd14-swinv2-v3", "project_id": project_id,
    })
    preview_url = preview.json()["data"]["create_new"]["space_url"]
    new_url = "https://other-space.example"
    hf_wd_tagger.save_config(store, OWNER, {"space_url": new_url})
    stale = _submit_hf_job(client, project_id, stage, "hf-preview", expected_space_url=preview_url)
    assert stale.status_code == 409
    assert stale.json()["error"]["code"] == "HF_SPACE_TARGET_CHANGED"
    assert not calls and not repo.list("jobs", OWNER)
    accepted = _submit_hf_job(client, project_id, stage, "hf-preview", expected_space_url=new_url)
    assert accepted.status_code == 202, accepted.text
    ident = accepted.json()["data"]["id"]
    reverse_hf_runner.wait_hf_space_job(ident)
    assert repo.get("jobs", ident, OWNER)["state"] == "completed"
    assert any(call["url"] == f"{new_url}/gradio_api/upload" for call in calls)


@pytest.mark.parametrize("different_api_process", [False, True])
def test_cancelling_queued_hf_job_frees_slot_without_waiting_for_worker(studio, monkeypatch, different_api_process):
    client, store, _, project_id = studio
    release = threading.Event()
    transport = build_gradio_transport(delay_event=release)
    monkeypatch.setattr(reverse_hf_runner, "_CLIENT_FACTORY", lambda url, _: HfSpaceWdTaggerClient(url, transport=transport))
    monkeypatch.setattr(reverse_hf_runner, "MAX_INFLIGHT_JOBS", 2)
    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(reverse_hf_runner, "_EXECUTOR", executor)
        try:
            active = _submit_hf_job(client, project_id, stage_image(client), "hf-active")
            stage = stage_image(client)
            queued = _submit_hf_job(client, project_id, stage, "hf-queued")
            assert active.status_code == queued.status_code == 202
            ident = queued.json()["data"]["id"]
            assert not reverse_hf_runner._ACTIVE_FUTURES[ident].running()
            with monkeypatch.context() as cancel_context:
                if different_api_process:
                    cancel_context.setattr(reverse_hf_runner, "cancel_hf_space_job", lambda _: False)
                cancelled = client.post(f"/api/gpu/jobs/{ident}/cancel")
            assert cancelled.json()["data"]["state"] == "cancelled"
            assert reverse_hf_runner.is_hf_space_job_active(ident) == different_api_process
            assert store.get("reverse_stages", stage, OWNER)["state"] == "deleted"
            next_job = _submit_hf_job(client, project_id, stage_image(client), "hf-replacement")
            assert next_job.status_code == 202, next_job.text
            assert not reverse_hf_runner.is_hf_space_job_active(ident)
        finally:
            release.set()


@pytest.mark.parametrize("blocking_stage", ["probe", "upload", "predict", "headers", "stream"])
@pytest.mark.parametrize("stop_reason", ["deadline", "cancel"])
def test_hf_prediction_interrupts_blocking_http_stage(blocking_stage, stop_reason):
    entered = threading.Event()
    interrupted = threading.Event()
    cancel_event = threading.Event()

    async def block():
        entered.set()
        try:
            await asyncio.sleep(5)
        finally:
            interrupted.set()

    class StallingByteStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"event: heartbeat\ndata: null\n\n"
            await block()

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/gradio_api/info":
            if blocking_stage == "probe":
                await block()
            return httpx.Response(200, json={"named_endpoints": {"/predict": {}}})
        if path == "/gradio_api/upload":
            if blocking_stage == "upload":
                await block()
            return httpx.Response(200, json=["/tmp/image.jpg"])
        if path == "/gradio_api/call/predict":
            if blocking_stage == "predict":
                await block()
            return httpx.Response(200, json={"event_id": "evt-stall"})
        if path == "/gradio_api/call/predict/evt-stall":
            if blocking_stage == "headers":
                await block()
            return httpx.Response(200, stream=StallingByteStream(), headers={"content-type": "text/event-stream"})
        return httpx.Response(404)

    def run():
        with HfSpaceWdTaggerClient("http://127.0.0.1:7860", transport=httpx.MockTransport(handler)) as client:
            client.predict(
                make_png(), model_repo="SmilingWolf/wd-swinv2-tagger-v3",
                general_threshold=0.35, character_threshold=0.85, cancel_event=cancel_event,
                deadline_monotonic=time.monotonic() + 0.25 if stop_reason == "deadline" else None,
            )

    with ThreadPoolExecutor(max_workers=1) as executor:
        result = executor.submit(run)
        assert entered.wait(timeout=1)
        if stop_reason == "cancel":
            cancel_event.set()
            with pytest.raises(HfSpaceCancelled):
                result.result(timeout=1)
        else:
            with pytest.raises(HfSpaceReverseError) as exc_info:
                result.result(timeout=1)
            assert exc_info.value.code == "HF_SPACE_TIMEOUT"
        assert interrupted.is_set()


def test_hf_space_launch_failure_rolls_back_and_allows_idempotent_retry(studio, monkeypatch):
    """P2: executor submit failure must rollback unlaunched job & stage so idempotent retry actually starts."""
    client, store, repo, project_id = studio
    transport = build_gradio_transport(gradio_v5=True)
    monkeypatch.setattr(
        reverse_hf_runner,
        "_CLIENT_FACTORY",
        lambda url, tok: HfSpaceWdTaggerClient(url, hf_token=tok, transport=transport),
    )

    staged = stage_image(client)
    idem_key = f"hf-retry-{uuid.uuid4()}"
    payload = {
        "project_id": project_id,
        "staged_image_id": staged,
        "model_key": "wd14-swinv2-v3",
        "provider": "hf_space",
        "target_mode": "hf_space",
        "output_style": "danbooru_tags",
    }

    orig_submit = reverse_hf_runner._EXECUTOR.submit
    calls = {"count": 0}

    def flaky_submit(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("simulated executor submit failure")
        return orig_submit(*args, **kwargs)

    monkeypatch.setattr(reverse_hf_runner._EXECUTOR, "submit", flaky_submit)

    # First attempt fails when submitting to executor -> raises 500, rolls back job & unbinds stage.
    with pytest.raises(RuntimeError, match="simulated executor submit failure"):
        client.post("/api/gpu/reverse/jobs", json=payload, headers={"Idempotency-Key": idem_key})

    assert repo.get_by_idempotency_key("jobs", OWNER, idem_key) is None
    stage_after_fail = store.get("reverse_stages", staged, OWNER)
    assert stage_after_fail is not None and stage_after_fail["state"] == "staged"
    assert "bound_job_id" not in stage_after_fail

    # Retry with the exact same Idempotency-Key & staged_image_id -> creates, launches, and completes.
    retry = client.post("/api/gpu/reverse/jobs", json=payload, headers={"Idempotency-Key": idem_key})
    assert retry.status_code == 202, retry.text
    job_id = retry.json()["data"]["id"]
    assert reverse_hf_runner.wait_hf_space_job(job_id, timeout=5.0)
    final = repo.get("jobs", job_id, OWNER)
    assert final["state"] == "completed"
    assert final["provider"] == "hf_space"


def test_hf_space_concurrent_same_idempotency_key_never_returns_rolled_back_job_id(studio, monkeypatch):
    """P2: a concurrent retry with the same Idempotency-Key must wait for launch/rollback and never get a deleted job ID."""
    client, store, repo, project_id = studio
    transport = build_gradio_transport(gradio_v5=True)
    monkeypatch.setattr(
        reverse_hf_runner,
        "_CLIENT_FACTORY",
        lambda url, tok: HfSpaceWdTaggerClient(url, hf_token=tok, transport=transport),
    )

    staged = stage_image(client)
    idem_key = f"hf-concurrent-{uuid.uuid4()}"
    payload = {
        "project_id": project_id,
        "staged_image_id": staged,
        "model_key": "wd14-swinv2-v3",
        "provider": "hf_space",
        "target_mode": "hf_space",
        "output_style": "danbooru_tags",
    }

    first_in_submit = threading.Event()
    release_first_failure = threading.Event()
    orig_submit = reverse_hf_runner._EXECUTOR.submit
    calls = {"count": 0}

    def gated_submit(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            first_in_submit.set()
            assert release_first_failure.wait(timeout=5)
            raise RuntimeError("transient executor submit failure")
        return orig_submit(*args, **kwargs)

    monkeypatch.setattr(reverse_hf_runner._EXECUTOR, "submit", gated_submit)

    results: dict[str, object] = {}

    def req1():
        try:
            results["r1"] = client.post("/api/gpu/reverse/jobs", json=payload, headers={"Idempotency-Key": idem_key})
        except Exception as exc:
            results["r1_exc"] = exc

    def req2():
        results["r2"] = client.post("/api/gpu/reverse/jobs", json=payload, headers={"Idempotency-Key": idem_key})

    t1 = threading.Thread(target=req1)
    t1.start()
    assert first_in_submit.wait(timeout=5)

    # Start concurrent second request with identical Idempotency-Key while req1 is about to fail & rollback.
    t2 = threading.Thread(target=req2)
    t2.start()
    time.sleep(0.05)
    assert t2.is_alive(), "concurrent retry returned before first attempt finished launch or rollback"

    release_first_failure.set()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert isinstance(results.get("r1_exc"), RuntimeError)
    r2 = results["r2"]
    assert r2.status_code == 202, r2.text
    job_id = r2.json()["data"]["id"]
    assert reverse_hf_runner.wait_hf_space_job(job_id, timeout=5.0)
    final = repo.get("jobs", job_id, OWNER)
    assert final is not None
    assert final["state"] == "completed"
