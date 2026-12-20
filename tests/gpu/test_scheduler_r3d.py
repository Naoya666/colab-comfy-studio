"""R3d baseline contract tests for Scheduler spec selection, allocation retry/unknown
outcome recovery, process restart recovery, lock-free external I/O, and repeated cleanup.
"""
from __future__ import annotations

from pathlib import Path

import pytest
from app.db import Store
from app.gpu.colab import ColabError
from app.gpu.compute import ComputeError, GpuConfig
from app.gpu.repository import Repository
from app.gpu.scheduler import Scheduler, SpecIneligibleError
from app.gpu.specs import CPU_TRANSFER_SPEC_KEY


def _make_repo(tmp_path: Path, name: str) -> tuple[Store, Repository]:
    store = Store(f"sqlite:///{tmp_path / name}")
    return store, Repository(store)


T4_KEY = {"variant": "GPU", "accelerator": "T4", "shape": "SHAPE_STANDARD"}
L4_KEY = {"variant": "GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"}
A100_KEY = {"variant": "GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}
def _tiny_png_bytes() -> bytes:
    import io

    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (1, 1), color=(12, 34, 56)).save(buf, format="PNG")
    return buf.getvalue()


TINY_PNG = _tiny_png_bytes()


def _create_colab_job(
    repo: Repository,
    *,
    owner: str = "owner-1",
    key: str = "job-1",
    requested_spec: dict | None = None,
    snapshot: dict | None = None,
    state: str = "allocating",
    extra: dict | None = None,
) -> dict:
    spec = requested_spec if requested_spec is not None else {"key": dict(T4_KEY)}
    job = repo.create(
        "jobs",
        owner,
        {
            "state": state,
            "provider": "colab",
            "account_id": "acc-1",
            "project_id": "proj-1",
            "requested_spec": spec,
            "snapshot": snapshot or {"manifest": {"compute_spec": dict(T4_KEY)}},
            "execution_policy": {"provider": "colab", "lifecycle": "ephemeral", "requested_spec": spec},
            "estimated_units": 0,
            **(extra or {}),
        },
        record_id=key,
    )
    return job


# ---------------------------------------------------------------------------
# 1. Spec selection contracts
# ---------------------------------------------------------------------------


def test_select_spec_gpu_cpu_transfer_and_ineligible_refusal(tmp_path):
    store, repo = _make_repo(tmp_path, "spec-select.db")
    try:
        t4_spec = {"key": dict(T4_KEY), "eligible": True}
        l4_spec = {"key": dict(L4_KEY), "eligible": True}
        a100_ineligible = {"key": dict(A100_KEY), "eligible": False}
        cpu_spec = {"key": dict(CPU_TRANSFER_SPEC_KEY), "eligible": True}

        class FakeProvider:
            def list_specs(self):
                return [t4_spec, l4_spec, a100_ineligible, cpu_spec]

        sched = Scheduler(repo, config=GpuConfig(enabled=True, real_enabled=False))

        # Exact eligible GPU match
        job_t4 = _create_colab_job(repo, key="j-t4", requested_spec={"key": dict(T4_KEY)})
        assert sched._select_spec(job_t4, FakeProvider()) == t4_spec

        # Ineligible GPU raises SpecIneligibleError and NEVER silently switches to T4/L4
        job_a100 = _create_colab_job(repo, key="j-a100", requested_spec={"key": dict(A100_KEY)})
        with pytest.raises(SpecIneligibleError):
            sched._select_spec(job_a100, FakeProvider())

        # Missing requested_spec and manifest compute_spec raises ComputeError
        job_none = repo.create(
            "jobs",
            "owner-1",
            {"state": "allocating", "provider": "colab", "snapshot": {}, "execution_policy": {}},
            record_id="j-none",
        )
        with pytest.raises(ComputeError):
            sched._select_spec(job_none, FakeProvider())

        # CPU model_transfer always selects CPU_TRANSFER_SPEC_KEY and skips GPU specs
        job_cpu = _create_colab_job(
            repo,
            key="j-cpu",
            requested_spec={"key": dict(T4_KEY)},
            snapshot={"model_transfer": True},
        )
        assert sched._select_spec(job_cpu, FakeProvider()) == cpu_spec
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 2. Allocation retry & unknown outcome recovery contracts
# ---------------------------------------------------------------------------


def test_allocation_pre_post_transient_retries_once_then_fails_unallocated(tmp_path):
    store, repo = _make_repo(tmp_path, "alloc-prepost.db")
    try:
        now = [1000.0]
        job = _create_colab_job(repo, key="j-prepost")
        create_calls: list[int] = []
        delete_calls: list[dict] = []

        class FailingPrePostProvider:
            def list_specs(self):
                return [{"key": dict(T4_KEY), "eligible": True}]

            def create(self, spec, request_id, job_id, runtime_id):
                create_calls.append(len(create_calls) + 1)
                raise ColabError(
                    "transient 502 before assign POST",
                    phase="assign_get",
                    error_code="COLAB_HTTP_502",
                    remote_state_unknown=False,
                    retryable_before_post=True,
                )

            def delete(self, handle):
                delete_calls.append(dict(handle))
                return {"deleted": True}

        sched = Scheduler(
            repo,
            provider_factory=lambda _j: FailingPrePostProvider(),
            clock=lambda: now[0],
            config=GpuConfig(enabled=True, real_enabled=False, create_retries=2),
        )
        # Attempt 1: stays in allocating (Option A retries strictly once before POST)
        after1 = sched._allocation(repo.get("jobs", job["id"], "owner-1"))
        assert after1["state"] == "allocating"
        assert len(create_calls) == 1
        lease1 = repo.get("leases", after1["lease_id"], "owner-1")
        assert lease1["create_attempts"] == 1
        assert lease1["create_in_flight"] is False
        assert lease1.get("prior_create_remote_unknown") is not True

        # Attempt 2: exceeds pre_post_limit=1 -> marks pre_post_unallocated and moves to cleaning_up
        now[0] = 1005.0
        after2 = sched._allocation(repo.get("jobs", job["id"], "owner-1"))
        assert after2["state"] == "cleaning_up"
        assert len(create_calls) == 2
        lease2 = repo.get("leases", after2["lease_id"], "owner-1")
        assert lease2["allocation_reconciliation"] == "pre_post_unallocated"
        assert lease2["operation_done"] is True
        assert after2["error_details"]["reconciling"] is False
        assert after2["error_details"]["reconciliation_result"] == "pre_post_unallocated"

        # Cleanup settles confirmed_unallocated lease WITHOUT calling provider.delete
        settled = sched._cleanup(repo.get("jobs", job["id"], "owner-1"))
        assert settled["state"] == "failed"
        assert delete_calls == []
    finally:
        store.engine.dispose()


def test_allocation_unknown_outcome_absent_allows_retry_while_present_cleans_and_fails(tmp_path):
    store, repo = _make_repo(tmp_path, "alloc-unknown.db")
    try:
        now = [2000.0]

        # Case A: unknown create -> inspect returns missing (absent) -> retry succeeds on next call
        job_a = _create_colab_job(repo, key="j-unk-absent")
        attempts_a = {"create": 0, "inspect": 0}

        class AbsentThenSucceedProvider:
            def list_specs(self):
                return [{"key": dict(T4_KEY), "eligible": True}]

            def create(self, spec, request_id, job_id, runtime_id):
                attempts_a["create"] += 1
                if attempts_a["create"] == 1:
                    raise ColabError(
                        "POST read timeout",
                        phase="assign_post",
                        error_code="COLAB_TIMEOUT",
                        remote_state_unknown=True,
                    )
                return {"runtime_name": f"runtimes/{runtime_id}", "ready": True}

            def inspect(self, handle):
                attempts_a["inspect"] += 1
                return {"deleted": True, "status": "missing"}

        sched_a = Scheduler(
            repo,
            provider_factory=lambda _j: AbsentThenSucceedProvider(),
            clock=lambda: now[0],
            config=GpuConfig(enabled=True, real_enabled=False, create_retries=2),
        )
        res_a1 = sched_a._allocation(repo.get("jobs", job_a["id"], "owner-1"))
        assert res_a1["state"] == "allocating"
        assert attempts_a == {"create": 1, "inspect": 1}
        lease_a1 = repo.get("leases", res_a1["lease_id"], "owner-1")
        assert lease_a1["prior_create_remote_unknown"] is False
        assert lease_a1["create_in_flight"] is False

        now[0] = 2010.0
        res_a2 = sched_a._allocation(repo.get("jobs", job_a["id"], "owner-1"))
        assert res_a2["state"] == "preparing"
        assert attempts_a == {"create": 2, "inspect": 1}

        # Case B: unknown create -> inspect returns present -> delete succeeds -> cleaned & failed (no double create!)
        job_b = _create_colab_job(repo, key="j-unk-present")
        calls_b = {"create": 0, "inspect": 0, "delete": 0}

        class PresentCleanedProvider:
            def list_specs(self):
                return [{"key": dict(T4_KEY), "eligible": True}]

            def create(self, spec, request_id, job_id, runtime_id):
                calls_b["create"] += 1
                raise ColabError(
                    "POST connection reset",
                    phase="assign_post",
                    error_code="COLAB_RESET",
                    remote_state_unknown=True,
                )

            def inspect(self, handle):
                calls_b["inspect"] += 1
                return {"deleted": False, "status": "present"}

            def delete(self, handle):
                calls_b["delete"] += 1
                return {"deleted": True}

        sched_b = Scheduler(
            repo,
            provider_factory=lambda _j: PresentCleanedProvider(),
            clock=lambda: now[0],
            config=GpuConfig(enabled=True, real_enabled=False, create_retries=2),
        )
        res_b = sched_b._allocation(repo.get("jobs", job_b["id"], "owner-1"))
        assert res_b["state"] == "cleaning_up"
        assert res_b["error_details"]["reconciling"] is False
        assert res_b["error_details"]["reconciliation_result"] == "cleaned"
        assert calls_b == {"create": 1, "inspect": 1, "delete": 1}
        assert repo.get("leases", res_b["lease_id"], "owner-1")["state"] == "deleted"

        # Case C: sticky prior_create_remote_unknown prevents downgrading a subsequent pre-POST error to unallocated
        job_c = _create_colab_job(repo, key="j-sticky-unk")
        lease_c = repo.create(
            "leases",
            "owner-1",
            {
                "owner_job_id": job_c["id"],
                "provider": "colab",
                "state": "creating",
                "request_id": "req-sticky",
                "runtime_id": "rt-sticky",
                "created_epoch": now[0],
                "last_seen": now[0],
                "create_attempts": 1,
                "create_in_flight": False,
                "prior_create_remote_unknown": True,
                "deadline_epoch": now[0] + 3600.0,
            },
            record_id="lease-sticky",
        )
        repo.update("jobs", job_c["id"], {"lease_id": lease_c["id"]}, "owner-1")

        class PrePostFailProvider:
            def list_specs(self):
                return [{"key": dict(T4_KEY), "eligible": True}]

            def create(self, spec, request_id, job_id, runtime_id):
                raise ColabError(
                    "auth error before POST",
                    phase="auth",
                    error_code="COLAB_AUTH",
                    remote_state_unknown=False,
                    retryable_before_post=False,
                )

        sched_c = Scheduler(
            repo,
            provider_factory=lambda _j: PrePostFailProvider(),
            clock=lambda: now[0],
            config=GpuConfig(enabled=True, real_enabled=False, create_retries=2),
        )
        res_c = sched_c._allocation(repo.get("jobs", job_c["id"], "owner-1"))
        assert res_c["state"] == "cleaning_up"
        assert res_c["error_details"]["reconciling"] is True
        saved_lease_c = repo.get("leases", lease_c["id"], "owner-1")
        assert saved_lease_c["state"] == "cleanup_pending"
        assert saved_lease_c.get("allocation_reconciliation") is None
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 3. Process restart recovery contracts (mid-create and mid-loading)
# ---------------------------------------------------------------------------


def test_process_restart_mid_create_reconciles_before_any_new_create(tmp_path):
    store, repo = _make_repo(tmp_path, "restart-create.db")
    try:
        now = [3000.0]
        # Scenario 1: crashed while create_in_flight=True, remote actually created -> cleans and aborts without second create
        job1 = _create_colab_job(repo, key="j-restart-1")
        lease1 = repo.create(
            "leases",
            "owner-1",
            {
                "owner_job_id": job1["id"],
                "provider": "colab",
                "state": "creating",
                "request_id": "req-r1",
                "runtime_id": "rt-r1",
                "created_epoch": now[0] - 30,
                "last_seen": now[0] - 30,
                "create_attempts": 1,
                "create_in_flight": True,
                "deadline_epoch": now[0] + 3600.0,
            },
            record_id="lease-r1",
        )
        repo.update("jobs", job1["id"], {"lease_id": lease1["id"]}, "owner-1")
        calls1 = {"inspect": 0, "delete": 0, "create": 0}

        class RestartProviderPresent:
            def list_specs(self):
                return [{"key": dict(T4_KEY), "eligible": True}]

            def inspect(self, handle):
                calls1["inspect"] += 1
                return {"deleted": False, "status": "present"}

            def delete(self, handle):
                calls1["delete"] += 1
                return {"deleted": True}

            def create(self, *args, **kwargs):
                calls1["create"] += 1
                raise AssertionError("must not call create after recovering present runtime")

        # Fresh Scheduler simulating a new process after restart
        restarted_sched = Scheduler(
            repo,
            provider_factory=lambda _j: RestartProviderPresent(),
            clock=lambda: now[0],
            config=GpuConfig(enabled=True, real_enabled=False),
        )
        tick_res = restarted_sched.tick()
        assert tick_res["advanced"] is True
        assert tick_res["state"] == "cleaning_up"
        assert calls1 == {"inspect": 1, "delete": 1, "create": 0}
        assert repo.get("leases", lease1["id"], "owner-1")["state"] == "deleted"

        # Scenario 2: crashed while create_in_flight=True, remote confirmed missing -> allocates cleanly once
        job2 = _create_colab_job(repo, key="j-restart-2")
        lease2 = repo.create(
            "leases",
            "owner-1",
            {
                "owner_job_id": job2["id"],
                "provider": "colab",
                "state": "creating",
                "request_id": "req-r2",
                "runtime_id": "rt-r2",
                "created_epoch": now[0] - 30,
                "last_seen": now[0] - 30,
                "create_attempts": 0,
                "create_in_flight": True,
                "deadline_epoch": now[0] + 3600.0,
            },
            record_id="lease-r2",
        )
        repo.update("jobs", job2["id"], {"lease_id": lease2["id"]}, "owner-1")
        calls2 = {"inspect": 0, "create": 0}

        class RestartProviderMissing:
            def list_specs(self):
                return [{"key": dict(T4_KEY), "eligible": True}]

            def inspect(self, handle):
                calls2["inspect"] += 1
                return {"deleted": True, "status": "missing"}

            def create(self, spec, request_id, job_id, runtime_id):
                calls2["create"] += 1
                return {"runtime_name": f"runtimes/{runtime_id}", "ready": True}

        restarted_sched2 = Scheduler(
            repo,
            provider_factory=lambda _j: RestartProviderMissing(),
            clock=lambda: now[0],
            config=GpuConfig(enabled=True, real_enabled=False),
        )
        after2 = restarted_sched2._allocation(repo.get("jobs", job2["id"], "owner-1"))
        assert after2["state"] == "preparing"
        assert calls2 == {"inspect": 1, "create": 1}
    finally:
        store.engine.dispose()


def test_process_restart_mid_loading_reuses_execution_id_and_recovers_started_execution(tmp_path):
    store, repo = _make_repo(tmp_path, "restart-load.db")
    try:
        now = [4000.0]
        job = repo.create(
            "jobs",
            "owner-1",
            {
                "state": "loading",
                "provider": "mock",
                "snapshot": {"manifest": {"mock": True}, "model_transfer": True},
                "execution_policy": {"provider": "mock"},
            },
            record_id="j-load",
        )
        lease = repo.create(
            "leases",
            "owner-1",
            {
                "owner_job_id": job["id"],
                "provider": "mock",
                "state": "active",
                "request_id": "req-l",
                "runtime_id": "rt-l",
                "handle": {"runtime_name": "runtimes/rt-l", "ready": True},
                "created_epoch": now[0],
                "last_seen": now[0],
                "deadline_epoch": now[0] + 3600.0,
            },
            record_id="lease-l",
        )
        repo.update("jobs", job["id"], {"lease_id": lease["id"]}, "owner-1")
        # Register execution (simulating first process registering before crash)
        prepared = repo.prepare_execution(job["id"], "owner-1", lease["id"], now[0])
        exec_id = prepared["execution_id"]
        assert exec_id

        seen_exec_ids: list[str] = []

        class RecordingExecutor:
            def start(self, handle, executor_job, execution_id, **kwargs):
                seen_exec_ids.append(execution_id)
                return {"execution_id": execution_id}

        # Fresh Scheduler after crash sees execution in 'starting' -> reuses exact same execution_id
        sched1 = Scheduler(repo, executor_factory=lambda _j: RecordingExecutor(), clock=lambda: now[0])
        res = sched1._load(repo.get("jobs", job["id"], "owner-1"))
        assert res["state"] == "running"
        assert seen_exec_ids == [exec_id]

        # If execution already left 'starting' (e.g., 'running') before crash -> recovers to running with 0 executor.start calls
        repo.update("jobs", job["id"], {"state": "loading"}, "owner-1")
        repo.update("executions", exec_id, {"state": "running"}, "owner-1")
        sched2 = Scheduler(repo, executor_factory=lambda _j: RecordingExecutor(), clock=lambda: now[0])
        res2 = sched2._load(repo.get("jobs", job["id"], "owner-1"))
        assert res2["state"] == "running"
        assert seen_exec_ids == [exec_id]
    finally:
        store.engine.dispose()


# ---------------------------------------------------------------------------
# 4. External I/O outside dispatch_lock & repeated/idempotent cleanup contracts
# ---------------------------------------------------------------------------


def test_external_io_never_holds_dispatch_lock_and_repeated_cleanup_is_idempotent(tmp_path):
    store, repo = _make_repo(tmp_path, "lock-and-cleanup.db")
    try:
        now = [5000.0]
        lock_observations: list[tuple[str, bool]] = []

        def assert_dispatch_lock_free(op: str) -> None:
            # Non-blocking dispatch_lock acquisition succeeds iff no outer holder holds it
            with store.dispatch_lock() as acquired:
                lock_observations.append((op, bool(acquired)))
            assert acquired is True, f"dispatch_lock was held during external I/O: {op}"

        delete_attempts: list[int] = []
        inspect_calls: list[int] = []

        class ObservableProvider:
            def list_specs(self):
                assert_dispatch_lock_free("provider.list_specs")
                return [{"key": dict(T4_KEY), "eligible": True}]

            def create(self, spec, request_id, job_id, runtime_id):
                assert_dispatch_lock_free("provider.create")
                return {"runtime_name": f"runtimes/{runtime_id}", "ready": True}

            def inspect(self, handle):
                assert_dispatch_lock_free("provider.inspect")
                inspect_calls.append(1)
                return {"deleted": False, "ready": True, "status": "present"}

            def delete(self, handle):
                assert_dispatch_lock_free("provider.delete")
                delete_attempts.append(len(delete_attempts) + 1)
                # First delete returns pending (not yet confirmed), second confirms deletion
                return {"deleted": len(delete_attempts) >= 2}

        class ObservableExecutor:
            def start(self, handle, executor_job, execution_id, **kwargs):
                assert_dispatch_lock_free("executor.start")
                return {"execution_id": execution_id}

            def poll(self, handle, executor_job):
                assert_dispatch_lock_free("executor.poll")
                return {
                    "state": "completed",
                    "execution_id": executor_job["execution_id"],
                    "outputs": [{"filename": "out.png", "mime": "image/png", "content": TINY_PNG}],
                }

        job = repo.create(
            "jobs",
            "owner-1",
            {
                "state": "queued",
                "provider": "mock",
                "project_id": "proj-1",
                "snapshot": {"manifest": {"mock": True}, "model_transfer": True},
                "execution_policy": {"provider": "mock", "lifecycle": "save"},
                "estimated_units": 0,
            },
            record_id="j-full-io",
        )
        sched = Scheduler(
            repo,
            provider_factory=lambda _j: ObservableProvider(),
            executor_factory=lambda _j: ObservableExecutor(),
            clock=lambda: now[0],
            config=GpuConfig(enabled=True, real_enabled=False),
        )

        # Advance tick by tick until cleanup_pending (each tick persists exactly one state change)
        seen_states = [job["state"]]
        for _ in range(12):
            tick = sched.tick()
            assert tick["acquired"] is True
            cur = repo.get("jobs", job["id"], "owner-1")
            assert cur.get("claim_token") is None
            seen_states.append(cur["state"])
            if cur["state"] == "cleanup_pending":
                break
        assert seen_states == [
            "queued",
            "validating",
            "waiting_for_capacity",
            "allocating",
            "preparing",
            "loading",
            "running",
            "uploading",
            "cleaning_up",
            "cleanup_pending",
        ]
        assert len(delete_attempts) == 1

        # Tick before cleanup_next_epoch makes 0 additional delete calls
        pending_job = repo.get("jobs", job["id"], "owner-1")
        retry_at = float(pending_job["cleanup_next_epoch"])
        now[0] = retry_at - 1.0
        sched.tick()
        assert len(delete_attempts) == 1
        assert repo.get("jobs", job["id"], "owner-1")["state"] == "cleanup_pending"

        # Tick after cleanup_next_epoch confirms delete, settles completed, records usage once
        now[0] = retry_at + 1.0
        sched.tick()
        done_job = repo.get("jobs", job["id"], "owner-1")
        assert done_job["state"] == "completed"
        assert done_job["runtime_deleted"] is True
        assert len(delete_attempts) == 2
        lease_done = repo.get("leases", done_job["lease_id"], "owner-1")
        assert lease_done["state"] == "deleted"
        usage_before = repo.list("usage", "owner-1")
        assert len(usage_before) == 1

        # Repeated _cleanup call on already-deleted lease is idempotent: 0 deletes, 0 extra usage rows
        sched._cleanup(done_job)
        assert len(delete_attempts) == 2
        assert len(repo.list("usage", "owner-1")) == 1

        # Confirm every external I/O operation ran with dispatch_lock free
        ops_checked = {op for op, _ in lock_observations}
        assert {"provider.create", "provider.inspect", "provider.delete", "executor.start", "executor.poll"} <= ops_checked
    finally:
        store.engine.dispose()
