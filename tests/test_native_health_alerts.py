import httpx
import pytest
from app import telegram_notify
from app.db import Store
from app.gpu import native, native_keepalive
from app.gpu.repository import Repository


@pytest.fixture
def native_health(monkeypatch):
    repo = Repository(Store("sqlite:///:memory:"))
    lease = repo.create("leases", "owner", {
        "state": "idle",
        "native_comfy": True,
        "native_ready": True,
        "native_idle_minutes": 120,
        "native_last_busy": 1_000,
        "deadline_epoch": 10_000,
    })
    state = {"busy": False, "lease_id": lease["id"], "plugins": {"durable": True}}
    alerts = []
    paths = []

    def handler(request):
        paths.append(request.url.path)
        if request.url.path == "/queue":
            q_failure = state.get("queue_failure")
            if isinstance(q_failure, int):
                return httpx.Response(q_failure)
            if q_failure == "malformed":
                return httpx.Response(200, json={"unexpected": True})
            if q_failure:
                raise q_failure("queue offline", request=request)
            return httpx.Response(200, json={"queue_running": [], "queue_pending": []})
        assert request.url.path == "/studio_native/state"
        failure = state.get("failure")
        if isinstance(failure, int):
            return httpx.Response(failure)
        if failure:
            raise failure("offline", request=request)
        payload = {k: v for k, v in state.items() if k not in {"failure", "queue_failure"}}
        return httpx.Response(200, json=payload)

    client = httpx.Client
    monkeypatch.setenv("GPU_REAL_ENABLED", "1")
    monkeypatch.setattr(native, "backend_for", lambda *_: ("https://native.example", {}))
    monkeypatch.setattr(native_keepalive, "keepalive_lease", lambda *args, **kwargs: None)
    monkeypatch.setattr(native.httpx, "Client", lambda **kwargs: client(
        transport=httpx.MockTransport(handler), **kwargs
    ))
    monkeypatch.setattr(telegram_notify, "notify_native_health_alert", lambda *args, **kwargs: alerts.append(kwargs))

    def poll(now):
        paths.clear()
        current = repo.get("leases", lease["id"], "owner")
        assert native.protect_lease(repo, current, clock=lambda: now, check_remote=False)
        assert paths == ["/studio_native/state", "/queue"]
        return repo.get("leases", lease["id"], "owner")

    return repo, state, alerts, poll


@pytest.mark.parametrize("failure", [httpx.ConnectError, httpx.ReadTimeout, 502])
def test_tunnel_failure_alerts_after_ten_continuous_minutes(native_health, failure, caplog):
    _, state, alerts, poll = native_health
    caplog.set_level("INFO", logger="studio.native")
    state["failure"] = failure
    assert poll(1_000)["native_unknown_since"] == 1_000
    assert "operation=/studio_native/state" in caplog.text
    if isinstance(failure, int):
        assert f"http_status={failure}" in caplog.text
    else:
        assert f"error={failure.__name__}" in caplog.text
    poll(1_599)
    assert alerts == []

    state.pop("failure")
    assert poll(1_600)["native_unknown_since"] is None
    state["failure"] = failure
    poll(1_601)
    assert poll(2_200).get("native_plugin_sync_error") is None
    assert alerts == []

    poll(2_201)
    assert [alert["kind"] for alert in alerts] == ["tunnel_unknown"]


def test_unreachable_state_protects_expired_idle_lease(native_health):
    repo, state, alerts, poll = native_health
    repo.update("leases", state["lease_id"], {"native_idle_minutes": 1}, "owner")
    state["failure"] = httpx.ConnectError
    current = poll(1_700)
    assert current["native_last_busy"] == 1_000
    assert not current.get("native_draining")
    assert alerts == []


def test_plugin_unsaved_timer_resets_after_recovery(native_health):
    _, state, alerts, poll = native_health
    state.update(busy=True, busy_reason="plugins", plugins={"durable": False})
    assert poll(1_000)["native_plugin_unsaved_since"] == 1_000
    poll(1_299)
    assert alerts == []

    state.update(busy=False, plugins={"durable": True})
    assert poll(1_300)["native_plugin_unsaved_since"] is None
    state.update(busy=True, plugins={"durable": False})
    poll(1_301)
    state["failure"] = httpx.ReadTimeout
    assert poll(1_602)["native_plugin_unsaved_since"] is None
    state.pop("failure")
    assert poll(1_603)["native_plugin_unsaved_since"] == 1_603
    poll(1_902)
    assert alerts == []

    poll(1_903)
    assert [alert["kind"] for alert in alerts] == ["plugin_sync"]
    assert "5 分钟" in alerts[0]["detail"]
    state.update(busy=False, plugins={"durable": True})
    assert poll(1_904)["native_plugin_sync_error"] is None


def test_dependency_error_is_not_a_backup_failure(native_health):
    _, state, alerts, poll = native_health
    state.update(busy=True, busy_reason="plugins", plugins={"durable": True, "error": "dependency install failed"})
    poll(1_000)
    current = poll(1_600)
    assert alerts == []
    assert current["native_last_busy"] == 1_000


@pytest.mark.parametrize(("failure", "message"), [
    ("runtime", "Colab 报告"),
    ("manifest", "清单未通过校验"),
    ("mirror", "清单写入 VPS 失败"),
])
def test_confirmed_plugin_failure_alerts_immediately(native_health, monkeypatch, failure, message):
    repo, state, alerts, poll = native_health
    old_manifest = {"schema": 1, "plugins": [], "generation": native.digest([])}
    state["plugins"]["manifest"] = old_manifest
    poll(1_000)
    mirror_key = native.plugin_settings_key("owner")

    plugins = [{"path": "custom-node"}]
    new_manifest = {"schema": 1, "plugins": plugins, "generation": native.digest(plugins)}
    state["plugins"]["manifest"] = new_manifest
    store_update = repo.store.update
    if failure == "runtime":
        state.update(busy=True, busy_reason="plugins")
        state["plugins"] = {"manifest": old_manifest, "durable": False, "backup_failed": True, "error": "upload failed"}
    elif failure == "manifest":
        state["plugins"]["manifest"] = {**new_manifest, "generation": "invalid"}
    else:
        def fail_mirror_update(kind, key, patch, owner):
            assert (kind, key, owner) == ("settings", mirror_key, "owner")
            raise OSError("disk full")

        monkeypatch.setattr(repo.store, "update", fail_mirror_update)

    current = poll(1_001)
    assert current.get("native_unknown_since") is None
    assert [alert["kind"] for alert in alerts] == ["plugin_sync"]
    assert message in alerts[0]["detail"]
    assert repo.store.get("settings", mirror_key, "owner")["manifest"] == old_manifest

    monkeypatch.setattr(repo.store, "update", store_update)
    state.update(busy=False, plugins={"manifest": new_manifest, "durable": True})
    assert poll(1_002)["native_plugin_sync_error"] is None
    assert repo.store.get("settings", mirror_key, "owner")["manifest"] == new_manifest


@pytest.mark.parametrize("queue_failure", [502, httpx.ReadTimeout, "malformed"])
def test_queue_failure_alerts_after_ten_continuous_minutes_when_state_is_healthy(native_health, queue_failure, caplog):
    _, state, alerts, poll = native_health
    caplog.set_level("INFO", logger="studio.native")
    state["queue_failure"] = queue_failure

    assert poll(1_000)["native_unknown_since"] == 1_000
    assert "operation=/queue" in caplog.text
    poll(1_599)
    assert alerts == []

    # Recovery clears the unknown timer before the 10-minute alert threshold.
    state.pop("queue_failure")
    assert poll(1_600)["native_unknown_since"] is None

    # A sustained 10-minute /queue outage triggers tunnel_unknown even though /studio_native/state is 200.
    state["queue_failure"] = queue_failure
    poll(1_601)
    poll(2_200)
    assert alerts == []
    poll(2_201)
    assert [alert["kind"] for alert in alerts] == ["tunnel_unknown"]


def test_state_busy_reason_unknown_also_alerts_after_ten_minutes(native_health):
    _, state, alerts, poll = native_health
    state.update(busy=True, busy_reason="unknown")

    assert poll(1_000)["native_unknown_since"] == 1_000
    poll(1_599)
    assert alerts == []
    poll(1_600)
    assert [alert["kind"] for alert in alerts] == ["tunnel_unknown"]
