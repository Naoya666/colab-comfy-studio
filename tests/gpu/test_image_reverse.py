"""Image reversal admission, input privacy, execution and native fencing."""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import pytest
from app.common import APIError, current_user
from app.db import Store
from app.gpu import native, reverse_vm
from app.gpu.compute import MockColabProvider, MockGPUExecutor
from app.gpu.mcp import build_reverse_launch_code, build_reverse_poll_code
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler
from app.main import app
from app.reverse_stage import prepare_image, sweep_stages
from app.reverse_url_fetch import fetch_reverse_image
from fastapi.testclient import TestClient
from PIL import Image, PngImagePlugin

OWNER = "image-reverse-owner"
CPU = {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}
T4 = {"variant": "VARIANT_GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
A100 = {**T4, "accelerator": "A100"}


def png(prompt="sunlight over a mountain"):
    out = io.BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", prompt + "\nNegative prompt: blur\nSteps: 12", zip=True)
    Image.new("RGB", (80, 120), "#fab676").save(out, "PNG", pnginfo=meta)
    return out.getvalue()


@pytest.fixture
def studio(tmp_path, monkeypatch):
    store = Store(f"sqlite:///{tmp_path / 'reverse.sqlite'}")
    repo = Repository(store)
    project = store.create("projects", OWNER, {"title": "Reverse testing"})
    monkeypatch.setattr(app.state, "store", store, raising=False)
    monkeypatch.setitem(app.dependency_overrides, current_user, lambda: {"id": OWNER, "role": "admin"})
    with TestClient(app) as client:
        yield client, repo, project["id"]


def stage(client):
    response = client.post("/api/gpu/reverse/stage", files={"image": ("example.png", png(), "image/png")})
    assert response.status_code == 201, response.text
    data = response.json()["data"]
    assert data["orig_width"] == 80 and data["orig_height"] == 120
    assert data["embedded_prompt"]["prompt_text"] == "sunlight over a mountain"
    return data["staged_image_id"]


def submission(project_id, staged, **changes):
    return {"project_id": project_id, "staged_image_id": staged, "model_key": "wd14-swinv2-v3",
            "output_style": "danbooru_tags", "compute_spec": CPU, "target_mode": "create_new", **changes}


def submit(client, body, key=None):
    return client.post("/api/gpu/reverse/jobs", json=body, headers={"Idempotency-Key": key or str(uuid.uuid4())})


def tick_to(scheduler, repo, job_id, *states):
    for _ in range(25):
        job = repo.get("jobs", job_id, OWNER)
        if job["state"] in states:
            return job
        scheduler.tick()
    pytest.fail(f"job stuck in {job['state']}: {job.get('error_message')}")


def make_idle(repo, project, spec, pool="native", *, queue="idle"):
    provider = MockColabProvider()
    request_id, runtime_id = str(uuid.uuid4()), str(uuid.uuid4())
    handle = provider.create(spec, request_id, "original-job", runtime_id)
    if hasattr(provider, "bind_owner"):
        handle = provider.bind_owner(handle, OWNER)
    handle.update(owner_id=OWNER, owner_job_id="original-job", job_id="original-job")
    deadline = time.time() + 3600
    instance = repo.create("instances", OWNER, {
        "state": "retained_idle", "instance_pool": pool, "provider": "mock", "retention_mode": "retain",
        "retain_idle_minutes": 60, "idle_deadline_at": deadline, "runtime_spec_reported": {"key": spec},
        "native_comfy": pool == "native",
    }, project)
    lease = repo.create("leases", OWNER, {
        "state": "idle", "provider": "mock", "instance_id": instance["id"], "instance_pool": pool,
        "native_comfy": pool == "native", "native_ready": pool == "native", "mock_native_queue_state": queue,
        "owner_job_id": "original-job", "request_id": request_id, "runtime_id": runtime_id, "handle": handle,
        "deadline_epoch": deadline, "idle_deadline_at": deadline,
    })
    repo.update("instances", instance["id"], {"lease_id": lease["id"]}, OWNER)
    return instance, lease


@pytest.mark.parametrize("state", ["queued", "validating", "waiting_for_capacity"])
def test_sweep_removes_expired_bound_inputs_without_a_scheduler(studio, state):
    client, repo, project = studio
    stage_id = stage(client)
    response = submit(client, submission(project, stage_id))
    assert response.status_code == 202, response.text
    job_id = response.json()["data"]["id"]
    repo.update("jobs", job_id, {"state": state}, OWNER)
    row = repo.store.get("reverse_stages", stage_id, OWNER)
    path = Path(row["file_path"])
    staged_thumbnail = path.with_name(f"{stage_id}.thumb.webp")

    sweep_stages(repo.store, row["bound_expires_at"] - 1)
    assert path.is_file() and staged_thumbnail.is_file()

    sweep_stages(repo.store, row["bound_expires_at"])
    assert not path.exists()
    assert not staged_thumbnail.exists()
    assert repo.store.get("reverse_stages", stage_id, OWNER)["state"] == "deleted"
    assert repo.get("jobs", job_id, OWNER)["state"] == state


def test_cpu_lifecycle_privacy_idempotency_and_explicit_reuse(studio):
    client, repo, project = studio
    catalog = client.get("/api/gpu/reverse/catalog").json()["data"]
    assert len(catalog["models"]) == 6
    assert any(m["model_key"] == "llm-api-vision" for m in catalog["models"])
    assert len(catalog["specs"][0]["eligible_models"]) == 2
    staged = stage(client)
    row = repo.store.get("reverse_stages", staged, OWNER)
    path = Path(row["file_path"])
    assert path.stat().st_mode & 0o777 == 0o600
    body = submission(project, staged)
    response = submit(client, body, "cpu")
    assert response.status_code == 202, response.text
    job_id = response.json()["data"]["id"]
    assert client.delete(f"/api/gpu/reverse/stage/{staged}").status_code == 409
    scheduler = Scheduler(repo)
    job = tick_to(scheduler, repo, job_id, "completed", "failed")
    assert job["state"] == "completed", job
    assert job["reverse_result"]["format"] == "tags"
    assert job["instance_pool"] == "creation"
    assert job["reverse_request"]["effective_spec"] == CPU
    assert repo.store.list("assets", OWNER) == []
    assert not path.exists()
    assert submit(client, body, "cpu").json()["data"]["id"] == job_id
    assert submit(client, {**body, "staged_image_id": "invalid"}, "cpu").status_code == 409
    assert client.post(f"/api/gpu/jobs/{job_id}/retry", headers={"Idempotency-Key": "retry"}).status_code == 409

    second = submission(project, stage(client), target_mode="reuse_instance", target_instance_id=job["instance_id"],
                        lifecycle="save")
    denied = submit(client, second)
    assert denied.json()["error"]["code"] == "REVERSE_LIFETIME_CONFIRMATION_REQUIRED", denied.text
    confirmed = submit(client, {**second, "confirm_lifetime_shortening": True})
    assert confirmed.status_code == 202, confirmed.text
    second_job = tick_to(scheduler, repo, confirmed.json()["data"]["id"], "completed", "failed")
    assert second_job["state"] == "completed", second_job
    assert second_job["instance_id"] == job["instance_id"]


def test_native_downgrade_fence_probe_rollback_and_cancellation(studio):
    client, repo, project = studio
    native_inst, lease = make_idle(repo, project, T4)
    ephemeral, _ = make_idle(repo, project, T4, pool="ephemeral")
    staged_id = stage(client)
    model = "joycaption-beta-one-q4"
    body = submission(project, staged_id, model_key=model, output_style="english_detailed", compute_spec=A100,
                      target_mode="reuse_instance", target_instance_id=native_inst["id"])
    selection = {key: body[key] for key in ("model_key", "compute_spec")}
    repo.update("leases", lease["id"], {"native_writes": {"test": time.time()}}, OWNER)
    assert submit(client, body).json()["error"]["code"] == "NATIVE_WRITE_IN_FLIGHT"
    repo.update("leases", lease["id"], {"native_writes": {}, "mock_native_queue_state": "busy"}, OWNER)
    preview = client.post("/api/gpu/reverse/preview", json=selection).json()["data"]
    assert [item["target_instance_id"] for item in preview["reusable_instances"]] == [native_inst["id"]]
    assert preview["reusable_instances"][0]["spec_relation"] == "downgrade"
    assert not preview["reusable_instances"][0]["selectable"]
    assert submit(client, {**body, "target_instance_id": ephemeral["id"]}).status_code == 409
    denied = submit(client, body)
    assert denied.json()["error"]["code"] == "NATIVE_INSTANCE_BUSY", denied.text
    assert not repo.get("leases", lease["id"], OWNER).get("reverse_borrow_job_id")
    assert repo.store.get("reverse_stages", staged_id, OWNER)["state"] == "staged"
    repo.update("leases", lease["id"], {"mock_native_queue_state": "idle"}, OWNER)

    accepted = submit(client, body)
    assert accepted.status_code == 202, accepted.text
    job_id = accepted.json()["data"]["id"]
    assert accepted.json()["data"]["reverse_request"]["effective_spec"] == T4
    assert accepted.json()["data"]["cu_accounting_mode"] == "native_session_reference"
    with pytest.raises(APIError) as error:
        native.begin_write(repo, repo.get("leases", lease["id"], OWNER))
    assert error.value.code == "NATIVE_BORROWED_FOR_REVERSE"

    class SlowCancel(MockGPUExecutor):
        confirmed = False

        def cancel_reverse_execution(self, handle, job, execution_id):
            if not self.confirmed:
                return {"process_exited": False, "input_cleaned": True}
            return super().cancel_reverse_execution(handle, job, execution_id)

        def interrupt_creation_service(self, *args):
            pytest.fail("reverse cancellation must not interrupt ComfyUI")

    now = time.time()
    executor = SlowCancel(polls_before_complete=5)
    scheduler = Scheduler(repo, executor_factory=lambda job: executor, clock=lambda: now)
    tick_to(scheduler, repo, job_id, "running")
    assert client.post(f"/api/gpu/jobs/{job_id}/cancel").status_code == 200
    tick_to(scheduler, repo, job_id, "cleanup_pending")
    assert repo.get("leases", lease["id"], OWNER)["reverse_borrow_job_id"] == job_id
    assert repo.store.get("reverse_stages", staged_id, OWNER)["state"] == "deleted"
    executor.confirmed = True
    now += 12
    result = tick_to(scheduler, repo, job_id, "cancelled")
    assert result["estimated_reference_cu"] == 0
    restored = repo.get("leases", lease["id"], OWNER)
    assert restored.get("reverse_borrow_job_id") is None
    assert restored["deadline_epoch"] == lease["deadline_epoch"]
    assert restored["idle_deadline_at"] == lease["idle_deadline_at"]
    assert restored["instance_pool"] == "native" and not restored.get("force_stop")
    assert repo.get("instances", native_inst["id"], OWNER)["state"] == "retained_idle"


def test_json_schema_bound_on_server_and_queue_expiration(studio):
    client, repo, project = studio
    repo.create("workflows", OWNER, {
        "workflow_key": "reverse-json", "workflow_version": "1.0.0", "state": "published",
        "manifest": {"parameters": {"prompt": {"type": "json", "default": {"scene": "Mountain"},
                                             "json_schema": {"type": "object"}}}},
    }, record_id="json-wf")
    staged = stage(client)
    request = submission(project, staged, compute_spec=T4, model_key="qwen3-vl-8b-instruct-q4",
                         output_style="workflow_json", workflow_id="json-wf")
    assert submit(client, {**request, "schema_spec": {"malicious": True}}).status_code == 422
    assert submit(client, {**request, "compute_spec": CPU}).status_code == 422
    response = submit(client, request)
    assert response.status_code == 202, response.text
    job_id = response.json()["data"]["id"]
    job = tick_to(Scheduler(repo), repo, job_id, "completed", "failed")
    assert job["reverse_result"]["parsed_json"] == {"scene": "Mountain"}
    assert job["reverse_result"]["json_valid"] is True
    assert job["snapshot"]["schema_spec"]["json_schema"] == {"type": "object"}

    expired = submit(client, submission(project, stage(client))).json()["data"]["id"]
    repo.update("jobs", expired, {"reverse_queue_deadline": time.time() - 1}, OWNER)
    failed = tick_to(Scheduler(repo), repo, expired, "failed")
    assert failed["error_code"] == "reverse_stage_queue_timeout"
    sweep_id = stage(client)
    row = repo.store.get("reverse_stages", sweep_id, OWNER)
    sweep_stages(repo.store, time.time() + 1801)
    assert not Path(row["file_path"]).exists()


def test_concurrent_delete_and_submit(studio):
    client, repo, project = studio
    staged = stage(client)
    body = submission(project, staged)
    with ThreadPoolExecutor() as pool:
        posted = pool.submit(submit, client, body, "race")
        deleted = pool.submit(client.delete, f"/api/gpu/reverse/stage/{staged}")
        post_status, delete_status = posted.result().status_code, deleted.result().status_code
    assert (post_status, delete_status) in {(202, 409), (410, 200)}
    job = repo.get_by_idempotency_key("jobs", OWNER, "race")
    if job:
        assert Path(repo.store.get("reverse_stages", staged, OWNER)["file_path"]).is_file()


@pytest.mark.asyncio
@pytest.mark.parametrize("target", ["127.0.0.1", "10.1.2.3", "100.64.0.1", "169.254.169.254", "::1", "::ffff:127.0.0.1"])
async def test_reverse_url_blocks_all_nonpublic_dns_answers(target):
    async def resolver(*args, **kwargs):
        return [(None, None, None, "", ("8.8.8.8", 443)), (None, None, None, "", (target, 443))]

    with pytest.raises(APIError) as error:
        await fetch_reverse_image("https://example.org/img", resolver=resolver)
    assert error.value.code == "REVERSE_URL_BLOCKED"


@pytest.mark.asyncio
async def test_reverse_url_locks_ip_host_sni_and_rechecks_redirect(monkeypatch):
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:8001")
    seen = []

    async def resolver(host, *args, **kwargs):
        seen.append(host)
        return [(None, None, None, "", ("1.1.1.1" if host == "example.org" else "127.0.0.1", 443))]

    async def response(request):
        assert request.url.host == "1.1.1.1"
        assert request.headers["host"] == "example.org"
        assert request.extensions["sni_hostname"] == "example.org"
        assert request.headers["cookie"] == ""
        return httpx.Response(302, headers={"location": "https://internal.example/image"})

    with pytest.raises(APIError) as error:
        await fetch_reverse_image("https://example.org/test?secret=x", resolver=resolver,
                                  transport=httpx.MockTransport(response))
    assert seen == ["example.org", "internal.example"]
    assert error.value.code == "REVERSE_URL_BLOCKED"


def test_decode_limits_and_unsafe_png_metadata_are_independent():
    out = io.BytesIO()
    meta = PngImagePlugin.PngInfo()
    meta.add_text("parameters", "X" * 600000, zip=True)
    Image.new("RGB", (8, 6)).save(out, "PNG", pnginfo=meta)
    assert prepare_image(out.getvalue())[-1] == {"detected": False}
    with pytest.raises(APIError) as error:
        prepare_image(b"X" * (20 * 1024 * 1024 + 1))
    assert error.value.status == 413
    out = io.BytesIO()
    Image.new("1", (8001, 8001)).save(out, "PNG")
    with pytest.raises(APIError) as error:
        prepare_image(out.getvalue())
    assert error.value.code == "REVERSE_IMAGE_TOO_MANY_PIXELS"


def test_remote_launch_transports_input_separately_and_cleans_process(tmp_path):
    # Exercise the actual launch/probe/cancel templates using tiny trusted stand-in workers.
    execution_id = str(uuid.uuid4())
    root = tmp_path / execution_id
    image = b"private-image-bytes"
    assert compile(build_reverse_launch_code(execution_id, {"extra_instruction": "\n'unit'"}, image), "<launch>", "exec")
    assert compile(build_reverse_poll_code(execution_id), "<poll>", "exec")
    worker = b"""
import pathlib, sys, time
root = pathlib.Path(sys.argv[1])
data = (root / 'input.bin').read_bytes()
(root / 'input.bin').unlink()
(root / 'input-was-removed').touch()
time.sleep(30)
"""
    try:
        reverse_vm.reverse_launch(root, {"reverse_worker.py": worker}, {"mode": "image_reverse"}, image, None)
        assert "private-image-bytes" not in (root / "payload.json").read_text()
        deadline = time.monotonic() + 3
        while not (root / "input-was-removed").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert (root / "input-was-removed").exists()
        assert not (root / "input.bin").exists()
        assert reverse_vm.reverse_probe(root)["state"] == "running"
    finally:
        assert reverse_vm.reverse_cancel(root)["process_exited"]
    assert not (root / "input.bin").exists()
    assert reverse_vm.reverse_launch(root, {}, {}, image, None)["existing"]
    assert os.stat(root / "payload.json").st_mode & 0o777 == 0o600


@pytest.mark.asyncio
async def test_url_download_stream_size_and_total_deadline():
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"\xff\xd8"
            yield b"\xff\xd9"

    async def resolver(host, *args, **kwargs):
        return [(None, None, None, "", ("2606:4700:4700::1111", 443))]

    async def success(request):
        assert request.url.host == "2606:4700:4700::1111"
        return httpx.Response(200, stream=Body())

    data, host = await fetch_reverse_image("https://example.org/image?q=discard", resolver=resolver,
                                          transport=httpx.MockTransport(success))
    assert (data, host) == (b"\xff\xd8\xff\xd9", "example.org")

    class TooLarge(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = b"x" * (1024 * 1024)
            for _ in range(21):
                yield chunk

    with pytest.raises(APIError) as oversized:
        await fetch_reverse_image("https://example.org/image", resolver=resolver, transport=httpx.MockTransport(
            lambda request: httpx.Response(200, stream=TooLarge()),
        ))
    assert oversized.value.status == 413

    async def stalled(host, *args, **kwargs):
        import asyncio

        await asyncio.sleep(1)

    with pytest.raises(APIError) as timeout:
        await fetch_reverse_image("https://example.org/image", resolver=stalled, total_timeout=0.01)
    assert timeout.value.code == "REVERSE_URL_TIMEOUT"


def test_url_stage_persists_host_and_existing_assets_remain(studio, monkeypatch):
    from app.storage import asset_path, save_asset

    client, repo, project = studio

    async def image_from_url(url):
        assert url == "https://example.org/sample.png?secret=transient"
        return png(), "example.org"

    monkeypatch.setattr("app.reverse_routes.fetch_reverse_image", image_from_url)
    request = {"source_kind": "url", "url": "https://example.org/sample.png?secret=transient"}
    response = client.post("/api/gpu/reverse/stage", json=request)
    assert response.status_code == 201, response.text
    staged = response.json()["data"]["staged_image_id"]
    result = submit(client, submission(project, staged))
    assert result.status_code == 202 and "secret=transient" not in result.text
    assert result.json()["data"]["reverse_request"]["source_summary"]["source_host"] == "example.org"
    assert "transient" not in repr(repo.store.get("reverse_stages", staged, OWNER))
    assert not repo.store.list("assets", OWNER)

    original = save_asset(repo.store, OWNER, project, png(), "existing.png")
    response = client.post("/api/gpu/reverse/stage", json={"source_kind": "asset", "asset_id": original["id"]})
    assert response.status_code == 201, response.text
    staged = response.json()["data"]["staged_image_id"]
    body = submission(project, staged)
    accepted = submit(client, body)
    assert accepted.status_code == 202, accepted.text
    scheduler = Scheduler(repo)
    job = tick_to(scheduler, repo, accepted.json()["data"]["id"], "completed", "failed")
    assert job["state"] == "completed"
    assert asset_path(original).read_bytes() == png()
    assert len(repo.store.list("assets", OWNER)) == 1


def test_creation_cancel_returns_confirmed_process_to_retention(studio):
    client, repo, project = studio

    class ControlledExecutor(MockGPUExecutor):
        def interrupt_creation_service(self, *args):
            pytest.fail("reverse cancellation reached the ComfyUI interrupt API")

    executor = ControlledExecutor(polls_before_complete=10)
    scheduler = Scheduler(repo, executor_factory=lambda job: executor)
    staged_id = stage(client)
    submitted = submit(client, submission(project, staged_id)).json()["data"]
    job = tick_to(scheduler, repo, submitted["id"], "running")
    client.post(f"/api/gpu/jobs/{job['id']}/cancel")
    cancelled = tick_to(scheduler, repo, job["id"], "cancelled")
    lease = repo.get("leases", cancelled["lease_id"], OWNER)
    assert lease["state"] == "idle" and not lease.get("force_stop")
    assert repo.store.get("reverse_stages", staged_id, OWNER)["state"] == "deleted"


def test_reverse_checksum_mismatch_discards_partial_without_evicting_models(tmp_path, monkeypatch):
    from app.gpu import reverse_worker
    from app.gpu.runtime_worker import _evict_unused_weights_if_needed

    monkeypatch.setattr(reverse_worker.urllib.request, "urlopen", lambda *args, **kwargs: io.BytesIO(b"no"))
    destination = tmp_path / "reverse-models" / "fake" / "model.onnx"
    destination.parent.mkdir(parents=True)
    saved = destination.parent / "sibling.weights"
    saved.write_bytes(b"existing")
    with pytest.raises(reverse_worker.ReverseError, match="reverse_artifact_checksum_mismatch"):
        reverse_worker._download({"url": "https://unused.example/input", "expected_bytes": 2,
                                  "sha256": "0" * 64}, destination)
    assert not destination.with_name("model.onnx.part").exists()
    service_dir = tmp_path / "instance-service"
    service_dir.mkdir()
    _evict_unused_weights_if_needed(service_dir, tmp_path, set(), 10**15)
    assert saved.read_bytes() == b"existing"


@pytest.mark.parametrize(
    ("model", "requested", "eligible"),
    [("wd14-swinv2-v3", CPU, True), ("joycaption-beta-one-q4", T4, True),
     ("joycaption-beta-one-q4", CPU, False)],
)
def test_scheduler_matches_flat_reverse_request_against_colab_catalog(studio, model, requested, eligible):
    from app.gpu.scheduler import SpecIneligibleError

    _, repo, _ = studio

    class DiscoveredSpecs:
        def list_specs(self):
            return [{"eligible": True, "key": spec} for spec in (CPU, T4, A100)]

    job = {"job_kind": "image_reverse", "model_id": model, "requested_spec": requested}
    scheduler = Scheduler(repo)
    if eligible:
        assert scheduler._select_spec(job, DiscoveredSpecs())["key"] == requested
    else:
        with pytest.raises(SpecIneligibleError):
            scheduler._select_spec(job, DiscoveredSpecs())


def test_worker_failure_finishes_reverse_job_without_interrupting_scheduler(studio):
    client, repo, project = studio
    executor = MockGPUExecutor(fail_on_poll=True)
    scheduler = Scheduler(repo, executor_factory=lambda job: executor)
    submitted = submit(client, submission(project, stage(client))).json()["data"]
    job = tick_to(scheduler, repo, submitted["id"], "failed")
    assert job["error_code"] == "reverse_mock_failed"
    assert job["reverse_execution_exited"] is True
    assert job["execution_seconds"] >= 0
    assert repo.store.get("reverse_stages", job["reverse_stage_id"], OWNER)["state"] == "deleted"


@pytest.mark.parametrize("uv", ["/usr/local/bin/uv", None])
def test_wd14_venv_does_not_require_ensurepip_or_use_system_packages(tmp_path, monkeypatch, uv):
    from app.gpu import reverse_worker

    calls = []
    environments = []
    monkeypatch.setenv("UV_SYSTEM_PYTHON", "true")
    monkeypatch.setenv("UV_BREAK_SYSTEM_PACKAGES", "true")
    monkeypatch.setattr(reverse_worker.shutil, "which", lambda name: uv)
    monkeypatch.setattr(reverse_worker, "_space", lambda *args: None)

    def run(args, *, env=None):
        calls.append(args)
        environments.append(env)
        if "venv" in args:
            Path(args[-1]).mkdir()

    monkeypatch.setattr(reverse_worker, "_run", run)
    python = reverse_worker._wd14_runtime(tmp_path)
    assert calls[0][2:5] == ["venv", "--without-pip", str(python.parent.parent)]
    assert str(python) in calls[1] and "--system" not in calls[1]
    assert "--system-site-packages" not in calls[0]
    assert "UV_SYSTEM_PYTHON" not in environments[1]
    assert "UV_BREAK_SYSTEM_PACKAGES" not in environments[1]
    assert environments[1]["VIRTUAL_ENV"] == str(python.parent.parent)
    assert reverse_worker._wd14_runtime(tmp_path) == python
    assert len(calls) == 2


def test_vlm_invocation_uses_supported_mtmd_flags_and_anonymous_image(tmp_path, monkeypatch):
    from app.gpu import reverse_worker

    def run(args, *, fds, env):
        assert "--simple-io" not in args
        assert args[args.index("--device") + 1] == "CUDA0"
        assert "--image" in args and "--mmproj" in args
        assert args[args.index("--image") + 1] == f"/proc/self/fd/{fds[0]}"
        assert os.read(fds[0], 16) == b"transient image"
        return b"an image prompt"

    monkeypatch.setattr(reverse_worker, "_run", run)
    result = reverse_worker._generate_vlm(
        tmp_path / "llama-mtmd-cli", {}, ["model.gguf", "mmproj.gguf"], b"transient image",
        {"output_style": "english_detailed"},
    )
    assert result == "an image prompt"


def test_llama_runtime_preserves_colab_driver_search_path(tmp_path, monkeypatch):
    from app.gpu import reverse_models, reverse_worker

    target = tmp_path / "llama-cpp" / reverse_models.LLAMA_TAG
    runtime = target / "release"
    runtime.mkdir(parents=True)
    (target / ".ready").touch()
    (runtime / "libggml-cuda.so").touch()
    cli = runtime / "llama-mtmd-cli"
    cli.touch()
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/lib64-nvidia::/usr/local/lib")

    resolved, env = reverse_worker._llama_runtime(tmp_path)

    assert resolved == cli
    assert env["LD_LIBRARY_PATH"].split(os.pathsep) == [str(runtime), "/usr/lib64-nvidia", "/usr/local/lib"]


def test_vlm_workflow_json_uses_an_example_value_and_constrains_the_output(tmp_path, monkeypatch):
    from app.gpu import reverse_worker

    def run(args, **kwargs):
        assert json.loads(args[args.index("--json-schema") + 1]) == {"type": "object"}
        prompt = args[args.index("-p") + 1]
        assert 'Workflow fields: {"type":"object"}' in prompt
        assert 'Replace the example values: {"caption":"a sample caption"}' in prompt
        assert '"default"' not in prompt
        return b'{"caption":"mountains"}'

    monkeypatch.setattr(reverse_worker, "_run", run)
    result = reverse_worker._generate_vlm(
        tmp_path / "llama-mtmd-cli", {}, ["model.gguf", "mmproj.gguf"], b"transient image",
        {"output_style": "workflow_json", "schema_spec": {
            "json_schema": {"type": "object"}, "default": '{"caption": "a sample caption"}',
        }},
    )
    assert json.loads(result) == {"caption": "mountains"}


def test_dual_output_same_vlm_and_dual_model_combos_end_to_end(studio):
    from app.gpu.reverse_models import combine_prompt_parts

    client, repo, project = studio
    assert combine_prompt_parts("A sunlit hill", "landscape, hill") == "A sunlit hill, landscape, hill"
    assert combine_prompt_parts("A sunlit hill,", ", landscape, hill") == "A sunlit hill, landscape, hill"
    assert combine_prompt_parts("金色山坡，", "landscape, hill") == "金色山坡，landscape, hill"

    # Validation rejections
    bad_primary = submission(project, stage(client), model_key="wd14-swinv2-v3", tag_model_key="wd14-swinv2-v3",
                             output_style="danbooru_tags", compute_spec=CPU)
    assert submit(client, bad_primary).json()["error"]["code"] == "REVERSE_MODEL_INVALID"

    bad_style = submission(project, stage(client), model_key="joycaption-beta-one-q4",
                           tag_model_key="joycaption-beta-one-q4", output_style="danbooru_tags", compute_spec=T4)
    assert submit(client, bad_style).json()["error"]["code"] == "REVERSE_STYLE_INVALID"

    bad_cpu = submission(project, stage(client), model_key="joycaption-beta-one-q4",
                         tag_model_key="wd14-swinv2-v3", output_style="english_detailed", compute_spec=CPU)
    assert submit(client, bad_cpu).json()["error"]["code"] == "REVERSE_COMPUTE_INELIGIBLE"

    # Scheme B: same VLM twice
    same_body = submission(project, stage(client), model_key="joycaption-beta-one-q4",
                           tag_model_key="joycaption-beta-one-q4", output_style="english_detailed",
                           extra_instruction="focus on lighting", compute_spec=T4)
    same_resp = submit(client, same_body)
    assert same_resp.status_code == 202, same_resp.text
    scheduler = Scheduler(repo)
    same_job = tick_to(scheduler, repo, same_resp.json()["data"]["id"], "completed", "failed")
    assert same_job["state"] == "completed", same_job
    assert same_job["reverse_request"]["tag_model_key"] == "joycaption-beta-one-q4"
    res = same_job["reverse_result"]
    assert res["format"] == "dual"
    assert res["caption_text"].startswith("A sunrise bathes layered mountains")
    assert res["tags_text"] == "landscape, mountains, sunrise"
    assert res["prompt_text"] == f"{res['caption_text']}, {res['tags_text']}"

    # Preview cache hit requires BOTH models cached in dual-model mode
    inst_id = same_job["instance_id"]
    preview_partial = client.post("/api/gpu/reverse/preview", json={
        "model_key": "joycaption-beta-one-q4", "tag_model_key": "wd14-swinv2-v3", "compute_spec": T4,
    }).json()["data"]
    reusable = [item for item in preview_partial["reusable_instances"] if item["target_instance_id"] == inst_id]
    assert len(reusable) == 1 and reusable[0]["cached_model_hit"] is False

    # Scheme C1: VLM + WD14 reusing the instance caches both models
    combo_wd14 = submission(project, stage(client), model_key="joycaption-beta-one-q4",
                            tag_model_key="wd14-swinv2-v3", output_style="english_concise",
                            compute_spec=T4, target_mode="reuse_instance", target_instance_id=inst_id)
    wd14_resp = submit(client, combo_wd14)
    assert wd14_resp.status_code == 202, wd14_resp.text
    wd14_job = tick_to(scheduler, repo, wd14_resp.json()["data"]["id"], "completed", "failed")
    assert wd14_job["state"] == "completed", wd14_job
    assert wd14_job["reverse_result"]["format"] == "dual"
    assert wd14_job["reverse_result"]["tag_engine"] == "onnx_wd14"
    assert set(repo.get("instances", inst_id, OWNER)["cached_reverse_models"]) == {
        "joycaption-beta-one-q4", "wd14-swinv2-v3",
    }

    preview_both = client.post("/api/gpu/reverse/preview", json={
        "model_key": "joycaption-beta-one-q4", "tag_model_key": "wd14-swinv2-v3", "compute_spec": T4,
    }).json()["data"]
    reusable_both = [item for item in preview_both["reusable_instances"] if item["target_instance_id"] == inst_id]
    assert len(reusable_both) == 1 and reusable_both[0]["cached_model_hit"] is True

    # Scheme C2: VLM + another VLM
    combo_vlm = submission(project, stage(client), model_key="joycaption-beta-one-q4",
                           tag_model_key="qwen3-vl-8b-instruct-q4", output_style="english_detailed",
                           compute_spec=T4)
    vlm_resp = submit(client, combo_vlm)
    assert vlm_resp.status_code == 202, vlm_resp.text
    vlm_job = tick_to(scheduler, repo, vlm_resp.json()["data"]["id"], "completed", "failed")
    assert vlm_job["state"] == "completed", vlm_job
    assert vlm_job["reverse_result"]["format"] == "dual"
    assert vlm_job["reverse_result"]["tag_model_key"] == "qwen3-vl-8b-instruct-q4"
    assert vlm_job["reverse_result"]["tag_engine"] == "llama_cpp_vlm"


def test_worker_dual_runs_extra_instruction_only_on_caption_and_supports_vlm_plus_wd14_and_vlm(tmp_path, monkeypatch):
    from app.gpu import reverse_models, reverse_worker

    monkeypatch.setattr(reverse_worker, "_llama_runtime", lambda runtime: (tmp_path / "llama-mtmd-cli", {}))
    monkeypatch.setattr(reverse_worker, "_wd14_runtime", lambda runtime: tmp_path / "wd14-python")
    monkeypatch.setattr(reverse_worker, "_verified", lambda path, item: True)
    monkeypatch.setattr(reverse_worker, "_free_comfy", lambda borrowed, vlm: None)
    monkeypatch.setattr(reverse_worker, "_hardware", lambda models, effective: None)

    # 1. Scheme B: same VLM called twice via llama-mtmd-cli; extra_instruction only on caption call
    calls = []

    def fake_run_same(args, *, data=None, fds=(), env=None):
        calls.append(args)
        if len(calls) == 1:
            return b"A sunlit meadow with wildflowers."
        return b"meadow, wildflowers, sunlight"

    monkeypatch.setattr(reverse_worker, "_run", fake_run_same)
    root_same = tmp_path / "exec-same"
    root_same.mkdir()
    (root_same / "input.bin").write_bytes(b"img-bytes")
    reverse_worker.run({
        "model_key": "joycaption-beta-one-q4", "tag_model_key": "joycaption-beta-one-q4",
        "output_style": "english_detailed", "extra_instruction": "emphasize warm tone",
        "effective_spec": T4, "wd14_params": reverse_models.WD14_DEFAULTS,
    }, root_same)
    assert len(calls) == 2
    assert "emphasize warm tone" in calls[0][calls[0].index("-p") + 1]
    assert "emphasize warm tone" not in calls[1][calls[1].index("-p") + 1]
    assert reverse_models.PROMPTS["danbooru_tags"] in calls[1][calls[1].index("-p") + 1]
    status_same = json.loads((root_same / "status.json").read_text())
    assert status_same["state"] == "completed"
    assert status_same["reverse_result"]["caption_text"] == "A sunlit meadow with wildflowers."
    assert status_same["reverse_result"]["tags_text"] == "meadow, wildflowers, sunlight"
    assert status_same["reverse_result"]["prompt_text"] == "A sunlit meadow with wildflowers., meadow, wildflowers, sunlight"

    # 2. Scheme C1: VLM + WD14
    calls.clear()

    def fake_run_wd14(args, *, data=None, fds=(), env=None):
        calls.append((args, data))
        if "--tag-image" in args:
            return json.dumps([{"tag": "1girl", "score": 0.95}, {"tag": "sunlight", "score": 0.8}]).encode()
        return b"A girl standing in soft sunlight."

    monkeypatch.setattr(reverse_worker, "_run", fake_run_wd14)
    root_wd14 = tmp_path / "exec-wd14"
    root_wd14.mkdir()
    (root_wd14 / "input.bin").write_bytes(b"img-bytes")
    reverse_worker.run({
        "model_key": "joycaption-beta-one-q4", "tag_model_key": "wd14-swinv2-v3",
        "output_style": "english_concise", "extra_instruction": "mention camera angle",
        "effective_spec": T4, "wd14_params": reverse_models.WD14_DEFAULTS,
    }, root_wd14)
    assert len(calls) == 2
    assert "mention camera angle" in calls[0][0][calls[0][0].index("-p") + 1]
    assert "--tag-image" in calls[1][0] and calls[1][1] == b"img-bytes"
    status_wd14 = json.loads((root_wd14 / "status.json").read_text())
    assert status_wd14["state"] == "completed"
    assert status_wd14["reverse_result"]["tags_text"] == "1girl, sunlight"
    assert status_wd14["reverse_result"]["tags"] == [{"tag": "1girl", "score": 0.95}, {"tag": "sunlight", "score": 0.8}]
    assert status_wd14["reverse_result"]["prompt_text"] == "A girl standing in soft sunlight., 1girl, sunlight"

    # 3. Scheme C2: VLM A + VLM B uses distinct model weights and restricts extra_instruction to caption
    calls.clear()

    def fake_run_two_vlm(args, *, data=None, fds=(), env=None):
        calls.append(args)
        if len(calls) == 1:
            return b"A dramatic coastal cliff."
        return b"cliff, ocean, dramatic lighting"

    monkeypatch.setattr(reverse_worker, "_run", fake_run_two_vlm)
    root_two = tmp_path / "exec-two-vlm"
    root_two.mkdir()
    (root_two / "input.bin").write_bytes(b"img-bytes")
    reverse_worker.run({
        "model_key": "joycaption-beta-one-q4", "tag_model_key": "qwen3-vl-8b-instruct-q4",
        "output_style": "english_detailed", "extra_instruction": "cinematic framing",
        "effective_spec": T4, "wd14_params": reverse_models.WD14_DEFAULTS,
    }, root_two)
    assert len(calls) == 2
    assert "joycaption-beta-one-q4" in calls[0][calls[0].index("-m") + 1]
    assert "qwen3-vl-8b-instruct-q4" in calls[1][calls[1].index("-m") + 1]
    assert "cinematic framing" in calls[0][calls[0].index("-p") + 1]
    assert "cinematic framing" not in calls[1][calls[1].index("-p") + 1]
    status_two = json.loads((root_two / "status.json").read_text())
    assert status_two["state"] == "completed"
    assert status_two["reverse_result"]["prompt_text"] == "A dramatic coastal cliff., cliff, ocean, dramatic lighting"


def test_reverse_timings_stage_started_validation_and_subprogress(studio):
    client, repo, project = studio
    staged = stage(client)
    resp = submit(client, submission(project, staged))
    assert resp.status_code == 202
    job_id = resp.json()["data"]["id"]

    clock_val = [10_000.0]

    class ControlledExecutor(MockGPUExecutor):
        def __init__(self):
            super().__init__(polls_before_complete=0)
            self.step = 0

        def poll(self, handle, job):
            self.step += 1
            if self.step == 1:
                # Valid worker stage_started (3s before now)
                return {
                    "execution_id": job["execution_id"],
                    "state": "running",
                    "stage": "reverse_download_model",
                    "stage_started": clock_val[0] - 3.0,
                    "stage_progress": 42.5,
                    "stage_detail": "正在下载 model.onnx（100.0 / 235.0 MB）",
                    "timings": {"reverse_prepare_runtime": 1.1},
                }
            if self.step == 2:
                # Invalid stage_started (>1h drift) -> must fall back to clock_val[0]
                return {
                    "execution_id": job["execution_id"],
                    "state": "running",
                    "stage": "reverse_infer",
                    "stage_started": clock_val[0] - 9999.0,
                    "stage_progress": 65.0,
                    "stage_detail": "正在使用 WD14 推理…",
                    "timings": {"reverse_prepare_runtime": 1.1, "reverse_download_model": 5.2},
                }
            return super().poll(handle, job)

    controlled = ControlledExecutor()
    scheduler = Scheduler(repo, executor_factory=lambda _job: controlled, clock=lambda: clock_val[0])
    # Drive to running + first poll
    for _ in range(15):
        scheduler.tick()
        job = repo.get("jobs", job_id, OWNER)
        if job.get("stage") == "reverse_download_model":
            break
    assert job["stage"] == "reverse_download_model"
    assert job["stage_started"] == pytest.approx(clock_val[0] - 3.0)
    assert job["stage_progress"] == 42.5
    assert "正在下载" in job["stage_detail"]

    api_running = client.get(f"/api/gpu/jobs/{job_id}").json()["data"]
    assert api_running["stage_progress"] == 42.5
    assert api_running["stage_detail"] == "正在下载 model.onnx（100.0 / 235.0 MB）"
    assert api_running["timings"]["reverse_prepare_runtime"] == 1.1
    assert api_running["timing_details"]["reverse_download_model"]["status"] == "in_progress"

    # Advance clock & transition to reverse_infer with drifted stage_started
    clock_val[0] += 5.0
    scheduler.tick()
    job = repo.get("jobs", job_id, OWNER)
    assert job["stage"] == "reverse_infer"
    assert job["stage_started"] == pytest.approx(clock_val[0])

    # Finish job
    clock_val[0] += 2.0
    done = tick_to(scheduler, repo, job_id, "completed", "failed")
    assert done["state"] == "completed"
    assert done.get("stage_progress") is None
    assert done.get("stage_detail") is None
    api_done = client.get(f"/api/gpu/jobs/{job_id}").json()["data"]
    assert api_done["timings"]["reverse_prepare_runtime"] == 0.1
    assert api_done["timings"]["reverse_model_reuse"] == 0.1
    assert api_done["timings"]["reverse_infer"] == 0.2
    assert "queue" in api_done["timing_details"] or "allocate" in api_done["timing_details"]

    # Check build_reverse_poll_code allows stage_progress and stage_detail
    poll_code = build_reverse_poll_code(str(uuid.uuid4()))
    assert "stage_progress" in poll_code and "stage_detail" in poll_code


def test_wd14_structured_output_split_pool_truncation_and_zero_tag_boundaries():
    from app.gpu import reverse_models, reverse_worker
    from app.gpu.scheduler_reverse import clean_result

    # 1. Normal threshold: 4 ratings, split character/general pools, floor = 0.15
    labels = [
        {"name": "general", "category": "9"},
        {"name": "sensitive", "category": "9"},
        {"name": "questionable", "category": "9"},
        {"name": "explicit", "category": "9"},
        {"name": "seia_(blue_archive)", "category": "4"},
        {"name": "1girl", "category": "0"},
        {"name": "clouds", "category": "0"},
        {"name": "very_low", "category": "0"},
    ]
    probs = [0.92, 0.05, 0.02, 0.01, 0.91, 0.98, 0.22, 0.04]
    out = reverse_worker._select_wd14_tags(labels, probs, reverse_models.WD14_DEFAULTS)
    assert len(out["ratings"]) == 4
    assert out["ratings"][0]["raw_tag"] == "general"
    assert out["tags_text"] == "1girl, seia (blue archive)"
    assert out["candidates_truncated"] is False
    assert out["empty_at_threshold"] is False
    assert out["general_candidate_floor"] == 0.15
    assert out["character_candidate_floor"] == 0.15
    assert any(t["raw_tag"] == "clouds" and t["category"] == "general" for t in out["tags"])
    assert not any(t["raw_tag"] == "very_low" for t in out["tags"])

    # 2. Threshold 0 triggering truncation: full default text preserved, character pool reserved >= 50
    many_labels = [{"name": "general", "category": "9"}]
    many_probs = [0.9]
    for i in range(60):
        many_labels.append({"name": f"char_{i}", "category": "4"})
        many_probs.append(0.8 - i * 0.005)
    for i in range(400):
        many_labels.append({"name": f"gen_{i}", "category": "0"})
        many_probs.append(0.95 - i * 0.002)
    trunc = reverse_worker._select_wd14_tags(
        many_labels,
        many_probs,
        {"general": 0.0, "character": 0.0, "keep_rating": False, "replace_underscores": False},
    )
    assert trunc["candidates_truncated"] is True
    assert len(trunc["tags"]) == reverse_models.WD14_MAX_TOTAL_CANDIDATES
    kept_chars = [t for t in trunc["tags"] if t["category"] == "character"]
    kept_gens = [t for t in trunc["tags"] if t["category"] == "general"]
    assert len(kept_chars) == reverse_models.WD14_MAX_CHARACTER_CANDIDATES
    assert len(kept_gens) == reverse_models.WD14_MAX_TOTAL_CANDIDATES - reverse_models.WD14_MAX_CHARACTER_CANDIDATES
    assert trunc["character_candidate_floor"] == kept_chars[-1]["score"]
    assert trunc["general_candidate_floor"] == kept_gens[-1]["score"]
    # Full untruncated default text has all 460 tags!
    assert len(trunc["tags_text"].split(", ")) == 460

    # 3. High threshold 0 hits: single WD14 preserves candidates & clean_result accepts it
    zero_out = reverse_worker._select_wd14_tags(
        labels, probs, {"general": 0.99, "character": 0.99, "keep_rating": False, "replace_underscores": True},
    )
    assert zero_out["tags_text"] == ""
    assert zero_out["empty_at_threshold"] is True
    assert len(zero_out["tags"]) > 0
    cleaned_single = clean_result(
        {"reverse_request": {"model_key": "wd14-swinv2-v3", "output_style": "danbooru_tags"}},
        {**zero_out, "prompt_text": "", "inference_seconds": 0.3},
    )
    assert cleaned_single["prompt_text"] == ""
    assert cleaned_single["empty_at_threshold"] is True
    assert len(cleaned_single["tags"]) == len(zero_out["tags"])

    # 4. Dual VLM + WD14 with 0 WD14 hits preserves natural language caption
    cleaned_dual = clean_result(
        {
            "reverse_request": {
                "model_key": "joycaption-beta-one-q4",
                "tag_model_key": "wd14-swinv2-v3",
                "output_style": "english_detailed",
            }
        },
        {
            "prompt_text": "A serene twilight lake.",
            "caption_text": "A serene twilight lake.",
            "tags_text": "",
            "tags": zero_out["tags"],
            "ratings": zero_out["ratings"],
            "empty_at_threshold": True,
            "inference_seconds": 1.4,
        },
    )
    assert cleaned_dual["caption_text"] == "A serene twilight lake."
    assert cleaned_dual["tags_text"] == ""
    assert cleaned_dual["prompt_text"] == "A serene twilight lake."
    assert cleaned_dual["empty_at_threshold"] is True


def test_reverse_thumbnail_lifecycle_idempotency_history_clear_failure_and_sweep(studio, monkeypatch):
    from app import reverse_stage
    from app.reverse_stage import job_thumbnail_path

    client, repo, project = studio
    staged = stage(client)
    row = repo.store.get("reverse_stages", staged, OWNER)
    jpg_path = Path(row["file_path"])
    stage_thumb = reverse_stage._thumb_stage_path(OWNER, staged)
    assert jpg_path.is_file() and stage_thumb.is_file()

    # Submit twice with same idempotency key: second hit must not create orphan thumb
    idem = "thumb-idem-" + str(uuid.uuid4())
    r1 = submit(client, submission(project, staged), idem)
    assert r1.status_code == 202
    job_id = r1.json()["data"]["id"]
    assert r1.json()["data"]["reverse_request"]["source_summary"]["has_thumbnail"] is True

    r2 = submit(client, submission(project, staged), idem)
    assert r2.status_code == 202
    assert r2.json()["data"]["id"] == job_id

    thumb_path = job_thumbnail_path(OWNER, job_id)
    assert thumb_path.is_file()
    assert thumb_path.stat().st_mode & 0o777 == 0o600

    # Complete job: staged .jpg & .thumb.webp destroyed, persistent thumb stays readable with private, no-store
    scheduler = Scheduler(repo)
    done = tick_to(scheduler, repo, job_id, "completed", "failed")
    assert done["state"] == "completed"
    assert not jpg_path.exists()
    assert not stage_thumb.exists()
    assert thumb_path.is_file()

    t_resp = client.get(f"/api/gpu/reverse/jobs/{job_id}/thumbnail")
    assert t_resp.status_code == 200
    assert t_resp.headers["content-type"] == "image/webp"
    assert t_resp.headers["cache-control"] == "private, no-store"
    assert t_resp.headers["pragma"] == "no-cache"
    assert t_resp.headers["x-content-type-options"] == "nosniff"

    # Another user gets 404
    app.dependency_overrides[current_user] = lambda: {"id": "other-user", "role": "user"}
    try:
        assert client.get(f"/api/gpu/reverse/jobs/{job_id}/thumbnail").status_code == 404
    finally:
        app.dependency_overrides[current_user] = lambda: {"id": OWNER, "role": "admin"}

    # Simulate OSError during disk delete on history/clear: must NOT mark history_cleared_at!
    real_delete = reverse_stage.delete_job_thumbnail

    def fail_delete(owner, jid):
        raise OSError("simulated read-only disk")

    monkeypatch.setattr(reverse_stage, "delete_job_thumbnail", fail_delete)
    fail_single = client.post("/api/gpu/jobs/history/clear", json={"job_ids": [job_id]})
    assert fail_single.status_code == 500
    assert fail_single.json()["error"]["code"] == "REVERSE_THUMB_DELETE_FAILED"
    assert repo.get("jobs", job_id, OWNER).get("history_cleared_at") is None

    fail_batch = client.post("/api/gpu/jobs/history/clear", json={"scope": "all_terminal"})
    assert fail_batch.status_code == 200
    assert fail_batch.json()["data"]["cleared"] == 0
    assert fail_batch.json()["data"]["failed_count"] == 1
    assert job_id in fail_batch.json()["data"]["failed_ids"]
    assert repo.get("jobs", job_id, OWNER).get("history_cleared_at") is None

    # Restore disk delete -> retry succeeds, file deleted, thumbnail URL returns 404 no-store
    monkeypatch.setattr(reverse_stage, "delete_job_thumbnail", real_delete)
    ok_clear = client.post("/api/gpu/jobs/history/clear", json={"job_ids": [job_id]})
    assert ok_clear.status_code == 200
    assert ok_clear.json()["data"]["cleared"] == 1
    assert not thumb_path.exists()
    assert repo.get("jobs", job_id, OWNER).get("history_cleared_at") is not None
    assert repo.get("jobs", job_id, OWNER)["reverse_request"]["source_summary"]["has_thumbnail"] is False

    after = client.get(f"/api/gpu/reverse/jobs/{job_id}/thumbnail")
    assert after.status_code == 404
    assert after.headers["cache-control"] == "private, no-store"

    # Sweep orphans across both tmp/reverse_stage and reverse-thumbs
    owner_stage_dir = reverse_stage._root() / "orphan-owner"
    owner_stage_dir.mkdir(parents=True, exist_ok=True)
    orphan_stage_files = [
        owner_stage_dir / f"{uuid.uuid4()}.jpg",
        owner_stage_dir / f"{uuid.uuid4()}.thumb.webp",
        owner_stage_dir / "partial.tmp",
    ]
    orphan_thumb_dir = reverse_stage._thumb_root() / "orphan-owner"
    orphan_thumb_dir.mkdir(parents=True, exist_ok=True)
    orphan_thumb_files = [
        orphan_thumb_dir / f"{uuid.uuid4()}.webp",
        orphan_thumb_dir / f"{job_id}.webp",  # belongs to cleared job!
        orphan_thumb_dir / "temp.tmp",
    ]
    old_time = time.time() - 3600
    for fp in orphan_stage_files + orphan_thumb_files:
        fp.write_bytes(b"orphan")
        os.utime(fp, (old_time, old_time))

    sweep_stages(repo.store)
    for fp in orphan_stage_files + orphan_thumb_files:
        assert not fp.exists(), f"expected sweep_stages to remove {fp}"


def test_reverse_drive_cache_download_reports_incremental_progress_and_skips_second_digest(tmp_path, monkeypatch):
    from app.gpu import reverse_worker

    payload = b"joycaption-weights-" * 4096
    sha = hashlib.sha256(payload).hexdigest()
    md5 = hashlib.md5(payload, usedforsecurity=False).hexdigest()
    item = {"url": "https://unused.example/model.gguf", "expected_bytes": len(payload), "sha256": sha}
    dest = tmp_path / "reverse-models" / "joycaption-beta-one-q4" / "model.gguf"
    dest.parent.mkdir(parents=True)

    # Controlled monotonic clock so we verify 1.5s throttling and immediate completion/reset reporting.
    clock = iter([10.0, 10.2, 11.6, 12.0, 13.5])
    monkeypatch.setattr(reverse_worker.time, "monotonic", lambda: next(clock, 20.0))
    monkeypatch.setattr(reverse_worker, "_digest", lambda _path: pytest.fail("should not re-hash verified Drive hit"))

    class _FakeDriveCache:
        def lookup(self, key, expected_sha, expected_size):
            assert key == "joycaption-beta-one-q4/model.gguf"
            assert expected_sha == sha and expected_size == len(payload)
            return {"id": "drive-file-1", "size": str(len(payload)), "md5Checksum": md5}

        def fetch(self, entry, destination, *, expected_sha256=None, on_progress=None):
            assert expected_sha256 == sha
            assert on_progress is not None
            quarter = len(payload) // 4
            on_progress(quarter, len(payload))       # t=10.2 -> throttled (<1.5s)
            on_progress(quarter * 2, len(payload))   # t=11.6 -> reported (>=1.5s)
            on_progress(quarter * 3, len(payload))   # t=12.0 -> throttled (<1.5s)
            destination.write_bytes(payload)
            on_progress(len(payload), len(payload))  # t=13.5 -> reported (complete)
            return sha, md5

    events: list[tuple[int, int, str, str]] = []
    hit = reverse_worker._download(
        item,
        dest,
        cache=_FakeDriveCache(),
        cache_key="joycaption-beta-one-q4/model.gguf",
        on_progress=lambda r, t, name, *, source="http": events.append((r, t, name, source)),
    )
    assert hit is True
    assert dest.read_bytes() == payload
    assert events == [
        (0, len(payload), "model.gguf", "drive"),
        (len(payload) // 2, len(payload), "model.gguf", "drive"),
        (len(payload), len(payload), "model.gguf", "drive"),
    ]


def test_reverse_worker_run_formats_drive_cache_progress_in_status(tmp_path, monkeypatch):
    from app.gpu import reverse_models, reverse_worker

    model = reverse_models.MODELS["wd14-swinv2-v3"]
    root = tmp_path / "exec-1"
    root.mkdir()
    (root / "input.bin").write_bytes(b"fake-image-bytes")

    # Build tiny deterministic fake artifacts matching the catalog shape
    fake_artifacts = []
    payloads = {}
    for idx, art in enumerate(model["artifacts"]):
        data = (f"artifact-{idx}-".encode() * 128)
        sha = hashlib.sha256(data).hexdigest()
        fake_artifacts.append({
            **art,
            "expected_bytes": len(data),
            "sha256": sha,
        })
        payloads[art["filename"]] = (data, sha, hashlib.md5(data, usedforsecurity=False).hexdigest())

    fake_model = {**model, "artifacts": fake_artifacts}
    monkeypatch.setitem(reverse_models.MODELS, "wd14-swinv2-v3", fake_model)
    monkeypatch.setattr(reverse_worker, "_wd14_runtime", lambda runtime: tmp_path / "wd14-python")
    monkeypatch.setattr(reverse_worker, "_free_comfy", lambda borrowed, vlm: None)
    monkeypatch.setattr(reverse_worker, "_hardware", lambda models, effective: None)
    monkeypatch.setattr(
        reverse_worker,
        "_run_wd14",
        lambda python, paths, image, params: {"tags_text": "1girl, solo", "tags": [{"tag": "1girl", "score": 0.99}]},
    )
    monkeypatch.setattr(reverse_worker, "_launch_backfill", lambda *args: None)

    now = {"t": 0.0}
    def fake_mono():
        now["t"] += 2.0
        return now["t"]
    monkeypatch.setattr(reverse_worker.time, "monotonic", fake_mono)

    class _FakeDriveCache:
        def __init__(self, token, folder_id):
            pass

        def lookup(self, key, expected_sha, expected_size):
            filename = key.split("/", 1)[1]
            data, sha, md5 = payloads[filename]
            return {"id": filename, "size": str(len(data)), "md5Checksum": md5}

        def fetch(self, entry, destination, *, expected_sha256=None, on_progress=None):
            data, sha, md5 = payloads[entry["id"]]
            if on_progress:
                on_progress(len(data) // 2, len(data))
            destination.write_bytes(data)
            if on_progress:
                on_progress(len(data), len(data))
            return sha, md5

    monkeypatch.setattr(reverse_worker, "DriveCache", _FakeDriveCache)

    recorded_statuses: list[dict] = []
    orig_status = reverse_worker._status

    def capture_status(status_root, state, **fields):
        recorded_statuses.append({"state": state, **fields})
        return orig_status(status_root, state, **fields)

    monkeypatch.setattr(reverse_worker, "_status", capture_status)

    reverse_worker.run(
        {
            "model_key": "wd14-swinv2-v3",
            "output_style": "danbooru_tags",
            "effective_spec": {"variant": "VARIANT_CPU", "accelerator": "NONE"},
            "wd14_params": reverse_models.WD14_DEFAULTS,
            "drive_cache": {"access_token": "tok" * 10, "folder_id": "fld" * 5},
        },
        root,
    )

    drive_updates = [
        (s.get("stage_progress"), s.get("stage_detail"))
        for s in recorded_statuses
        if s.get("stage") == "reverse_download_model" and s.get("stage_detail")
    ]
    assert any("正在从 Drive 缓存拉取" in detail and "/" in detail for _, detail in drive_updates)
    progresses = [p for p, _ in drive_updates if isinstance(p, (int, float))]
    assert any(0.0 < p < 100.0 for p in progresses)
    assert progresses[-1] == 100.0

