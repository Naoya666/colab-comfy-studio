"""Phase 4 regression tests for studio-client SDK, `ccs` CLI, and MCP server REST channel support."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from app.agent_client import StudioClient
from app.mcp_server import create_mcp_server
from colab_studio_client import cli, service
from mcp.types import CallToolResult, TextContent


def _parse_mcp(res: Any) -> tuple[dict[str, Any], bool]:
    assert isinstance(res, CallToolResult)
    assert res.content and isinstance(res.content[0], TextContent)
    data = res.structuredContent if isinstance(res.structuredContent, dict) else json.loads(res.content[0].text)
    return data, bool(res.isError)


def test_service_channel_normalization_and_summaries():
    assert service.normalize_allocation_channel("cli") == "colab_cli"
    assert service.normalize_allocation_channel("colab_cli") == "colab_cli"
    assert service.normalize_allocation_channel("rest") == "colab_rest"
    assert service.normalize_allocation_channel("colab_rest") == "colab_rest"
    assert service.normalize_allocation_channel(None) is None
    with pytest.raises(service.StudioClientError) as exc_info:
        service.normalize_allocation_channel("invalid")
    assert exc_info.value.code == "CLI_INPUT"

    acct_summary = service.summarize_account_row({
        "account_id": "acct-1",
        "alias": "Pro号",
        "status": "connected",
        "enabled": True,
        "allow_allocation": True,
        "colab_connected": True,
        "colab_auth_state": "healthy",
        "colab_rest_connected": True,
        "colab_rest_auth_state": "healthy",
        "rest_quota": {
            "google_sub_group": "abcdef123456",
            "gcp_project_key": "1234567890",
            "window_1m_attempts": 1,
            "window_1m_limit": 2,
            "window_4h_succeeded": 3,
            "window_4h_attempts": 5,
            "window_4h_limit": 8,
            "window_24h_succeeded": 4,
            "window_24h_attempts": 9,
            "window_24h_limit": 20,
            "can_send_now": True,
            "extra_internal_field": "dropped",
        },
        "drive_connected": True,
        "active_instance_count": 0,
        "instance_count": 2,
    })
    assert acct_summary["colab_rest_connected"] is True
    assert acct_summary["colab_rest_auth_state"] == "healthy"
    assert acct_summary["rest_quota"]["window_4h_succeeded"] == 3
    assert acct_summary["rest_quota"]["window_4h_attempts"] == 5
    assert "extra_internal_field" not in acct_summary["rest_quota"]

    budget_retry = service.summarize_allocation_retry({
        "enabled": True,
        "active": False,
        "phase": "exhausted",
        "allocation_channel": "colab_rest",
        "total_attempts_used": 10,
        "max_total_attempts": 10,
        "max_attempts_per_account": 6,
        "last_error_code": "COLAB_REST_ATTEMPT_BUDGET_EXHAUSTED",
        "stop_reason": "已达到本次任务 REST 抢卡尝试预算上限（10/10）",
    })
    assert budget_retry["allocation_channel"] == "colab_rest"
    assert budget_retry["total_attempts_used"] == 10
    assert budget_retry["max_total_attempts"] == 10
    assert budget_retry["last_error_code"] == "COLAB_REST_ATTEMPT_BUDGET_EXHAUSTED"

    quota_retry = service.summarize_allocation_retry({
        "enabled": True,
        "active": False,
        "phase": "exhausted",
        "allocation_channel": "colab_rest",
        "total_attempts_used": 2,
        "max_total_attempts": 10,
        "cooldown_until": 1700000300.0,
        "cooldown_scope": "project",
        "earliest_recovery_at": 1700000300.0,
        "last_error_code": "COLAB_REST_QUOTA_EXHAUSTED",
        "stop_reason": "本地硬配额已满",
    })
    assert quota_retry["last_error_code"] == "COLAB_REST_QUOTA_EXHAUSTED"
    assert quota_retry["cooldown_scope"] == "project"
    assert quota_retry["earliest_recovery_at"] == 1700000300.0

    job_summary = service.summarize_job_row({
        "id": "job-rest-1",
        "state": "waiting_for_capacity",
        "allocation_channel": "colab_rest",
        "allocation_retry": budget_retry,
    })
    assert job_summary["allocation_channel"] == "colab_rest"
    assert job_summary["allocation_retry"]["allocation_channel"] == "colab_rest"

    native_summary = service.summarize_native_status({
        "ready": False,
        "state": "waiting_for_capacity",
        "allocation_channel": "colab_rest",
        "rest_quota_summary": {
            "bound_accounts": 2,
            "ready_accounts": 1,
            "window_4h_succeeded": 3,
            "window_4h_attempts": 7,
            "active_cooldown_count": 1,
            "earliest_ready_at": None,
        },
        "allocation_retry": quota_retry,
        "events": [{"message": "REST waiting", "state": "waiting_for_capacity"}],
    })
    assert native_summary["allocation_channel"] == "colab_rest"
    assert native_summary["rest_quota_summary"]["bound_accounts"] == 2
    assert native_summary["allocation_retry"]["last_error_code"] == "COLAB_REST_QUOTA_EXHAUSTED"


def test_cli_native_start_channel_and_quota_commands(capsys):
    seen_start_payloads: list[dict[str, Any]] = []
    seen_retry_puts: list[dict[str, Any]] = []

    quota_payload = {
        "settings": {
            "enabled": True,
            "min_post_interval_seconds": 32,
            "retry_cooldown_seconds": 5,
            "max_total_attempts": 10,
            "max_attempts_per_account": 6,
            "enforce_local_window_limits": False,
            "local_window_count_mode": "succeeded_only",
            "quota_per_user_per_minute": 2,
            "quota_per_user_per_4hours": 8,
            "quota_per_user_per_day": 20,
            "quota_per_project_per_minute": 20,
            "updated_at": 1700000000,
        },
        "summary": {
            "bound_accounts": 1,
            "ready_accounts": 1,
            "distinct_google_subs": 1,
            "window_4h_succeeded": 2,
            "window_4h_attempts": 4,
            "window_24h_succeeded": 3,
            "window_24h_attempts": 6,
            "active_cooldown_count": 0,
            "earliest_ready_at": None,
        },
        "accounts": [
            {
                "account_id": "acct-1",
                "alias": "主号",
                "enabled": True,
                "allow_allocation": True,
                "colab_cli_connected": True,
                "colab_rest_connected": True,
                "colab_rest_auth_state": "healthy",
                "rest_ready": True,
                "reason_code": None,
                "google_sub_group": "a1b2c3d4e5f6",
                "shared_account_ids": ["acct-1"],
                "gcp_project_key": "12345678",
                "rest_quota": {
                    "window_1m_attempts": 0,
                    "window_1m_limit": 2,
                    "window_4h_succeeded": 2,
                    "window_4h_attempts": 4,
                    "window_4h_limit": 8,
                    "window_24h_succeeded": 3,
                    "window_24h_attempts": 6,
                    "window_24h_limit": 20,
                    "can_send_now": True,
                },
            }
        ],
        "projects": [
            {
                "gcp_project_key": "12345678",
                "account_ids": ["acct-1"],
                "window_1m_attempts": 0,
                "window_1m_limit": 20,
                "cooldown_until": None,
                "can_send_now": True,
                "next_ready_at": None,
            }
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/gpu/native/start" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            seen_start_payloads.append(body)
            return httpx.Response(
                202,
                json={
                    "error": None,
                    "data": {
                        "job_id": "job-1",
                        "state": "queued",
                        "allocation_channel": body.get("allocation_channel", "colab_cli"),
                    },
                },
            )
        if request.url.path == "/api/gpu/compute/rest-quota" and request.method == "GET":
            return httpx.Response(200, json={"error": None, "data": quota_payload})
        if request.url.path == "/api/gpu/settings/allocation-retry-rest" and request.method == "GET":
            return httpx.Response(200, json={"error": None, "data": quota_payload["settings"]})
        if request.url.path == "/api/gpu/settings/allocation-retry-rest" and request.method == "PUT":
            body = json.loads(request.content.decode("utf-8"))
            seen_retry_puts.append(body)
            return httpx.Response(200, json={"error": None, "data": {**quota_payload["settings"], **body}})
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": "not found"}})

    with httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler)) as http:
        studio = StudioClient("http://studio.local", "tok", client=http)

        # CLI default channel -> colab_cli
        assert cli.main(["native", "start", "--gpu", "L4"], client=studio) == 0
        out_cli = json.loads(capsys.readouterr().out)
        assert seen_start_payloads[-1]["allocation_channel"] == "colab_cli"
        assert out_cli["allocation_channel"] == "colab_cli"

        # CLI explicit --channel rest -> colab_rest
        assert cli.main(["native", "start", "--gpu", "G4", "--channel", "rest"], client=studio) == 0
        out_rest = json.loads(capsys.readouterr().out)
        assert seen_start_payloads[-1]["allocation_channel"] == "colab_rest"
        assert seen_start_payloads[-1]["spec"]["accelerator"] == "G4"
        assert out_rest["allocation_channel"] == "colab_rest"

        # CLI native quota
        assert cli.main(["native", "quota"], client=studio) == 0
        out_quota = json.loads(capsys.readouterr().out)
        assert out_quota["summary"]["bound_accounts"] == 1
        assert out_quota["summary"]["window_4h_succeeded"] == 2
        assert out_quota["accounts"][0]["colab_rest_connected"] is True
        assert out_quota["projects"][0]["gcp_project_key"] == "12345678"

        # StudioClient REST retry settings helpers
        cfg = studio.rest_retry_settings()
        assert cfg["min_post_interval_seconds"] == 32
        updated = studio.update_rest_retry_settings({"enabled": False, "max_total_attempts": 8})
        assert seen_retry_puts[-1] == {"enabled": False, "max_total_attempts": 8}
        assert updated["max_total_attempts"] == 8

        # StudioClient native_start allocation_channel kwarg
        started_kw = studio.native_start({"spec": {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"}}, allocation_channel="colab_rest")
        assert seen_start_payloads[-1]["allocation_channel"] == "colab_rest"
        assert started_kw["allocation_channel"] == "colab_rest"


@pytest.mark.asyncio
async def test_mcp_native_start_channel_and_status_rest_summary():
    start_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/health":
            return httpx.Response(200, json={"ok": True})
        if path == "/api/gpu/settings":
            return httpx.Response(200, json={"error": None, "data": {"real_enabled": True, "storage": "drive"}})
        if path == "/api/gpu/usage":
            return httpx.Response(200, json={"error": None, "data": {"today_actual_cu": 1.2, "accounts": []}})
        if path == "/api/gpu/instances":
            return httpx.Response(200, json={"error": None, "data": []})
        if path == "/api/gpu/accounts":
            return httpx.Response(
                200,
                json={
                    "error": None,
                    "data": [
                        {
                            "account_id": "acct-1",
                            "alias": "Pro主号",
                            "status": "connected",
                            "enabled": True,
                            "allow_allocation": True,
                            "colab_connected": True,
                            "colab_auth_state": "healthy",
                            "colab_rest_connected": True,
                            "colab_rest_auth_state": "healthy",
                            "rest_quota": {
                                "window_4h_succeeded": 1,
                                "window_4h_attempts": 2,
                                "window_4h_limit": 8,
                                "window_24h_succeeded": 2,
                                "window_24h_attempts": 5,
                                "window_24h_limit": 20,
                                "can_send_now": True,
                            },
                            "drive_connected": True,
                            "active_instance_count": 0,
                        }
                    ],
                },
            )
        if path == "/api/gpu/native/status":
            return httpx.Response(
                200,
                json={
                    "error": None,
                    "data": {
                        "ready": False,
                        "state": "stopped",
                        "allocation_channel": "colab_rest",
                        "rest_quota_summary": {
                            "bound_accounts": 1,
                            "ready_accounts": 1,
                            "distinct_google_subs": 1,
                            "window_4h_succeeded": 1,
                            "window_4h_attempts": 2,
                            "window_24h_succeeded": 2,
                            "window_24h_attempts": 5,
                            "active_cooldown_count": 0,
                            "earliest_ready_at": None,
                            "retry_enabled": True,
                            "enforce_local_window_limits": False,
                        },
                        "events": [],
                    },
                },
            )
        if path == "/api/gpu/native/start" and request.method == "POST":
            body = json.loads(request.content.decode("utf-8"))
            start_payloads.append(body)
            return httpx.Response(
                202,
                json={
                    "error": None,
                    "data": {
                        "job_id": "job-mcp-1",
                        "state": "queued",
                        "allocation_channel": body.get("allocation_channel"),
                    },
                },
            )
        return httpx.Response(404, json={"error": {"code": "NOT_FOUND", "message": path}})

    with httpx.Client(base_url="http://studio.local", transport=httpx.MockTransport(handler)) as http:
        studio = StudioClient("http://studio.local", "tok", client=http)
        mcp = create_mcp_server(client=studio, profile="generate", toolsets="generate")

        # studio_status exposes rest_channels & native.allocation_channel
        st, is_err = _parse_mcp(await mcp.call_tool("studio_status", {}))
        assert not is_err
        assert st["native"]["allocation_channel"] == "colab_rest"
        assert st["rest_channels"]["bound_accounts"] == 1
        assert st["rest_channels"]["ready_accounts"] == 1
        assert st["rest_channels"]["window_4h_succeeded"] == 1

        # native_status exposes allocation_channel & rest_quota_summary
        nst, is_err = _parse_mcp(await mcp.call_tool("native_status", {}))
        assert not is_err
        assert nst["allocation_channel"] == "colab_rest"
        assert nst["rest_quota_summary"]["retry_enabled"] is True

        # studio_accounts_list exposes colab_rest_connected & rest_quota
        accts, is_err = _parse_mcp(await mcp.call_tool("studio_accounts_list", {}))
        assert not is_err
        assert accts["accounts"][0]["colab_rest_connected"] is True
        assert accts["accounts"][0]["rest_quota"]["window_4h_attempts"] == 2

        # native_start(channel="rest") sends allocation_channel="colab_rest"
        res_rest, is_err = _parse_mcp(await mcp.call_tool("native_start", {"gpu": "L4", "channel": "rest", "wait": False}))
        assert not is_err
        assert start_payloads[-1]["allocation_channel"] == "colab_rest"
        assert res_rest["allocation_channel"] == "colab_rest"

        # native_start default sends allocation_channel="colab_cli"
        res_cli, is_err = _parse_mcp(await mcp.call_tool("native_start", {"gpu": "L4", "wait": False}))
        assert not is_err
        assert start_payloads[-1]["allocation_channel"] == "colab_cli"
        assert res_cli["allocation_channel"] == "colab_cli"
