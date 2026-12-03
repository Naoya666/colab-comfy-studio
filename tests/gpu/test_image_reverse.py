"""Image reversal admission, input privacy, execution and native fencing."""
from __future__ import annotations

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


def test_cpu_lifecycle_privacy_idempotency_and_explicit_reuse(studio):
    client, repo, project = studio
    catalog = client.get("/api/gpu/reverse/catalog").json()["data"]
    assert len(catalog["models"]) == 5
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
