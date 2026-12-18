#!/usr/bin/env python3
"""Phase 0c PoC: Verify Colab Jupyter WSS stdin secret delivery & isolation.

Safety invariants:
- Read-only against Studio DB (reads OAuth credentials only; never mutates DB rows).
- Zero Google Drive API calls or file mutations.
- Uses a one-time random test value; NEVER prints the raw secret to stdout/stderr/logs.
- Always unassigns the allocated Colab runtime in a ``finally`` block and verifies
  removal from ``/tun/m/assignments``.

Run inside the Studio API container (e.g. via ``docker exec -i colab-gpu-studio-api-1 python3 -``):
    python3 scripts/poc_colab_stdin_secret.py --account-id <id> --accelerator T4
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import secrets
import sys
import time
import uuid
from typing import Any
from urllib.parse import urlencode


def _ws_pack_default(msg: dict[str, Any]) -> bytes:
    body = json.dumps(msg, default=str).encode("utf-8")
    buffers = [body, b""]
    nbufs = len(buffers)
    offsets = [4 * (nbufs + 1)]
    for index in range(nbufs - 1):
        offsets.append(offsets[-1] + len(buffers[index]))
    frame = bytearray(offsets[-1] + len(buffers[-1]))
    frame[0:4] = nbufs.to_bytes(4, "big")
    for index, offset in enumerate(offsets):
        start = 4 * (index + 1)
        frame[start : start + 4] = offset.to_bytes(4, "big")
    for index, buffer in enumerate(buffers):
        start = offsets[index]
        frame[start : start + len(buffer)] = buffer
    return bytes(frame)


def _ws_unpack_default(raw: str | bytes) -> dict[str, Any]:
    if isinstance(raw, str):
        return json.loads(raw)
    nbufs = int.from_bytes(raw[:4], "big")
    if nbufs < 1:
        raise ValueError("invalid jupyter ws frame")
    offsets = [int.from_bytes(raw[4 * (i + 1) : 4 * (i + 2)], "big") for i in range(nbufs)]
    json_stop = offsets[1] if nbufs > 1 else len(raw)
    return json.loads(raw[offsets[0] : json_stop].decode("utf-8"))


class _StdinExecSession:
    """Minimal Jupyter WSS client for Phase 0c stdin secret delivery validation."""

    def __init__(self, proxy_url: str, proxy_token: str, kernel_id: str, client) -> None:
        self.proxy_url = proxy_url.rstrip("/")
        self.proxy_token = proxy_token
        self.kernel_id = kernel_id
        self.client = client
        self.auth_params = {"colab-runtime-proxy-token": proxy_token, "authuser": "0"}
        self.headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
            "X-Colab-Runtime-Proxy-Token": proxy_token,
        }

    def interrupt_kernel(self) -> int:
        r = self.client.post(
            f"{self.proxy_url}/api/kernels/{self.kernel_id}/interrupt",
            headers=self.headers,
            params=self.auth_params,
            timeout=10.0,
        )
        return int(r.status_code)

    def execute(
        self,
        code: str,
        *,
        allow_stdin: bool = False,
        expected_prompt: str | None = None,
        secret_value: str | None = None,
        require_password_flag: bool = True,
        max_deliveries: int = 1,
        stdin_deadline_seconds: float = 15.0,
        exec_timeout_seconds: float = 30.0,
        pack_mode: str = "binary",
        reject_behavior: str = "send_empty_and_record",
    ) -> dict[str, Any]:
        from app.gpu.mcp import _connect_ipv4_socket
        from websockets.sync.client import connect as ws_connect

        ws_base = re.sub(r"^http", "ws", self.proxy_url, count=1)
        session_id = uuid.uuid4().hex
        msg_id = uuid.uuid4().hex
        query = urlencode({**self.auth_params, "session_id": session_id})
        ws_url = f"{ws_base}/api/kernels/{self.kernel_id}/channels?{query}"

        req_msg = {
            "header": {
                "msg_id": msg_id,
                "username": "studio",
                "session": session_id,
                "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "content": {
                "code": code,
                "silent": False,
                "store_history": False,
                "user_expressions": {},
                "allow_stdin": bool(allow_stdin),
                "stop_on_error": True,
            },
            "channel": "shell",
        }

        ws_kwargs_base: dict[str, Any] = {
            "additional_headers": {
                "X-Colab-Client-Agent": "colab-cli",
                "X-Colab-Runtime-Proxy-Token": self.proxy_token,
            },
            "open_timeout": 15.0,
            "close_timeout": 5.0,
            "max_size": 16 * 1024 * 1024,
        }

        stdout_parts: list[str] = []
        stderr_parts: list[str] = []
        errors: list[dict[str, Any]] = []
        stdin_events: list[dict[str, Any]] = []
        raw_frames_wire_types: set[str] = set()
        secret_seen_in_recv = False
        deliveries = 0
        reply_seen = False
        idle_seen = False

        def _pack(m: dict[str, Any]) -> bytes | str:
            if pack_mode == "text":
                return json.dumps(m, default=str)
            return _ws_pack_default(m)

        ws_ctx = None
        last_open_err: Exception | None = None
        for open_attempt in range(3):
            sock = None
            try:
                ws_kwargs = dict(ws_kwargs_base)
                sock = _connect_ipv4_socket(ws_url, 15.0)
                if sock is not None:
                    ws_kwargs["sock"] = sock
                ws_ctx = ws_connect(ws_url, **ws_kwargs)
                break
            except Exception as exc:
                if sock is not None:
                    try:
                        sock.close()
                    except OSError:
                        pass
                last_open_err = exc
                if open_attempt < 2:
                    time.sleep(1.5 * (open_attempt + 1))
        if ws_ctx is None:
            raise last_open_err or TimeoutError("WebSocket handshake failed")

        t0 = time.monotonic()
        stdin_deadline = t0 + stdin_deadline_seconds
        exec_deadline = t0 + exec_timeout_seconds

        with ws_ctx as ws:
            ws.send(_pack(req_msg))
            while True:
                remaining = exec_deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("execute_request timed out waiting for idle+reply")
                raw = ws.recv(timeout=remaining)
                raw_frames_wire_types.add("str" if isinstance(raw, str) else "bytes")
                if secret_value:
                    if isinstance(raw, str) and secret_value in raw:
                        secret_seen_in_recv = True
                    elif isinstance(raw, bytes) and secret_value.encode("utf-8") in raw:
                        secret_seen_in_recv = True

                msg = _ws_unpack_default(raw)
                parent_msg_id = (msg.get("parent_header") or {}).get("msg_id")
                mtype = (msg.get("header") or {}).get("msg_type") or msg.get("msg_type")
                channel = msg.get("channel")
                content = msg.get("content") or {}

                if parent_msg_id != msg_id:
                    continue

                if mtype == "input_request":
                    now = time.monotonic()
                    prompt = content.get("prompt")
                    pw_flag = content.get("password")
                    reason: str | None = None
                    if not allow_stdin:
                        reason = "stdin_disallowed"
                    elif channel not in {None, "stdin"}:
                        reason = f"unexpected_channel:{channel}"
                    elif now > stdin_deadline:
                        reason = "stdin_timeout"
                    elif deliveries >= max_deliveries:
                        reason = "replay_exceeded"
                    elif require_password_flag and pw_flag is not True:
                        reason = f"password_flag_not_true:{pw_flag!r}"
                    elif expected_prompt is not None and prompt != expected_prompt:
                        reason = "prompt_mismatch"
                    elif secret_value is None:
                        reason = "no_secret_configured"

                    event = {
                        "channel": channel,
                        "password": pw_flag,
                        "prompt_matched": prompt == expected_prompt if expected_prompt is not None else None,
                        "elapsed_ms": round((now - t0) * 1000, 1),
                        "accepted": reason is None,
                        "reject_reason": reason,
                    }
                    stdin_events.append(event)

                    if reason is None:
                        deliveries += 1
                        reply_msg = {
                            "header": {
                                "msg_id": uuid.uuid4().hex,
                                "username": "studio",
                                "session": session_id,
                                "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                "msg_type": "input_reply",
                                "version": "5.3",
                            },
                            "parent_header": msg.get("header") or {},
                            "metadata": {},
                            "content": {"value": secret_value},
                            "channel": "stdin",
                        }
                        ws.send(_pack(reply_msg))
                    else:
                        if reject_behavior == "send_empty_and_record":
                            # Unblock the waiting getpass/input with empty string (never the secret)
                            # so the kernel returns cleanly and we can assert rejection deterministically.
                            reject_reply = {
                                "header": {
                                    "msg_id": uuid.uuid4().hex,
                                    "username": "studio",
                                    "session": session_id,
                                    "date": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                    "msg_type": "input_reply",
                                    "version": "5.3",
                                },
                                "parent_header": msg.get("header") or {},
                                "metadata": {},
                                "content": {"value": ""},
                                "channel": "stdin",
                            }
                            ws.send(_pack(reject_reply))
                        elif reject_behavior == "interrupt":
                            self.interrupt_kernel()
                elif mtype == "stream":
                    text = str(content.get("text") or "")
                    if content.get("name") == "stderr":
                        stderr_parts.append(text)
                    else:
                        stdout_parts.append(text)
                elif mtype in ("execute_result", "display_data"):
                    plain = (content.get("data") or {}).get("text/plain")
                    if isinstance(plain, str):
                        stdout_parts.append(plain + "\n")
                elif mtype == "error":
                    errors.append(
                        {
                            "ename": content.get("ename"),
                            "evalue": str(content.get("evalue") or "")[:300],
                            "traceback_len": len(content.get("traceback") or []),
                            "secret_in_traceback": bool(
                                secret_value
                                and any(secret_value in str(line) for line in (content.get("traceback") or []))
                            ),
                        }
                    )
                elif mtype == "execute_reply":
                    reply_seen = True
                    if content.get("status") == "error" and not errors:
                        errors.append(
                            {
                                "ename": content.get("ename"),
                                "evalue": str(content.get("evalue") or "")[:300],
                            }
                        )
                elif mtype == "status" and content.get("execution_state") == "idle":
                    idle_seen = True

                if reply_seen and idle_seen:
                    break

        return {
            "elapsed_ms": round((time.monotonic() - t0) * 1000, 1),
            "stdout": "".join(stdout_parts),
            "stderr": "".join(stderr_parts),
            "errors": errors,
            "stdin_events": stdin_events,
            "deliveries": deliveries,
            "wire_types": sorted(raw_frames_wire_types),
            "secret_seen_in_recv": secret_seen_in_recv,
        }


def _parse_last_json(stdout: str) -> dict[str, Any] | None:
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue
    return None


def _assign_t4_runtime(prov, accelerator: str) -> dict[str, Any]:
    from app.gpu.colab import _uuid_to_web_safe_base64

    req_uuid = uuid.uuid4()
    nbh = _uuid_to_web_safe_base64(req_uuid)
    params = {"nbh": nbh, "variant": "GPU", "accelerator": accelerator.upper()}
    first_resp = prov._tunnel_request("GET", "/tun/m/assign", params=params, timeout=30.0)
    first = prov._tunnel_json(first_resp)
    if "endpoint" in first and isinstance(first.get("runtimeProxyInfo"), dict):
        assigned = first
    else:
        xsrf = first.get("token")
        if not isinstance(xsrf, str) or not xsrf:
            raise RuntimeError(f"assign GET missing xsrf token: keys={sorted(first.keys())}")
        post_resp = prov._tunnel_request(
            "POST",
            "/tun/m/assign",
            params=params,
            headers={"X-Goog-Colab-Token": xsrf},
            timeout=60.0,
        )
        assigned = prov._tunnel_json(post_resp)
    endpoint = assigned.get("endpoint")
    proxy = assigned.get("runtimeProxyInfo") or {}
    proxy_url = proxy.get("url")
    proxy_token = proxy.get("token")
    if not (endpoint and proxy_url and proxy_token):
        raise RuntimeError(f"assign POST did not return runtime: outcome={assigned.get('outcome')}")
    return {
        "endpoint": endpoint,
        "nbh": nbh,
        "proxy_url": proxy_url.rstrip("/"),
        "proxy_token": proxy_token,
        "accelerator": assigned.get("accelerator") or accelerator.upper(),
    }


def _unassign_runtime(prov, endpoint: str) -> dict[str, Any]:
    unassign_get = prov._tunnel_request("GET", f"/tun/m/unassign/{endpoint}", timeout=20.0)
    if unassign_get.status_code == 404:
        remaining = [a.get("endpoint") for a in prov._tunnel_assignments()]
        return {"status": "already_gone_404", "present_after": endpoint in remaining}
    xsrf = prov._tunnel_json(unassign_get).get("token")
    if not isinstance(xsrf, str) or not xsrf:
        raise RuntimeError("unassign GET missing xsrf token")
    post_resp = prov._tunnel_request(
        "POST",
        f"/tun/m/unassign/{endpoint}",
        headers={"X-Goog-Colab-Token": xsrf},
        timeout=20.0,
    )
    time.sleep(1.5)
    remaining = [a.get("endpoint") for a in prov._tunnel_assignments()]
    return {
        "status": f"post_http_{post_resp.status_code}",
        "present_after": endpoint in remaining,
        "remaining_assignments": len(remaining),
    }


def run_poc(account_id: str, owner_id: str, accelerator: str) -> dict[str, Any]:
    from app.db import Store
    from app.gpu.colab import GoogleColabProvider
    from app.gpu.repository import Repository

    repo = Repository(Store())
    prov = GoogleColabProvider(repo, owner_id, account_id=account_id)
    report: dict[str, Any] = {
        "started_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "account_id": account_id,
        "accelerator_requested": accelerator.upper(),
        "tests": {},
    }

    before_assignments = prov._tunnel_assignments()
    report["assignments_before"] = len(before_assignments)

    runtime: dict[str, Any] | None = None
    try:
        t_alloc = time.monotonic()
        runtime = _assign_t4_runtime(prov, accelerator)
        report["runtime_assigned"] = {
            "endpoint_tail": runtime["endpoint"][-6:],
            "accelerator": runtime["accelerator"],
            "alloc_seconds": round(time.monotonic() - t_alloc, 2),
        }

        print(f"[poc] assigned T4 tail={runtime['endpoint'][-6:]} in {report['runtime_assigned']['alloc_seconds']}s", file=sys.stderr, flush=True)

        proxy_url = runtime["proxy_url"]
        proxy_token = runtime["proxy_token"]
        auth_params = {"colab-runtime-proxy-token": proxy_token, "authuser": "0"}
        p_headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "X-Colab-Client-Agent": "colab-cli",
            "X-Colab-Runtime-Proxy-Token": proxy_token,
        }

        # Wait briefly for proxy kernel API to come up, then list existing kernels & create a dedicated kernel
        existing_kernels: list[dict[str, Any]] = []
        kernel_id: str | None = None
        for attempt in range(15):
            try:
                rk = prov.client.get(f"{proxy_url}/api/kernels", headers=p_headers, params=auth_params, timeout=10.0)
                if rk.status_code == 200:
                    existing_kernels = rk.json() if isinstance(rk.json(), list) else []
                    rc = prov.client.post(
                        f"{proxy_url}/api/kernels",
                        json={"name": "python3"},
                        headers=p_headers,
                        params=auth_params,
                        timeout=15.0,
                    )
                    if rc.status_code < 400:
                        kernel_id = rc.json().get("id")
                        if isinstance(kernel_id, str) and kernel_id:
                            break
            except Exception:
                pass
            time.sleep(2.0)
        if not kernel_id:
            raise RuntimeError("Failed to create dedicated python3 kernel on Colab proxy")

        report["dedicated_kernel"] = {
            "existing_kernels_before": len(existing_kernels),
            "created_kernel_id_prefix": kernel_id[:8],
        }
        sess = _StdinExecSession(proxy_url, proxy_token, kernel_id, prov.client)

        # Generate one-time test value (NEVER printed)
        raw_canary = secrets.token_bytes(32)
        canary_token = "CGS_POC_CANARY_" + base64.urlsafe_b64encode(raw_canary).decode("ascii").rstrip("=")
        canary_sha256 = hashlib.sha256(canary_token.encode("utf-8")).hexdigest()
        canary_prefix = "CGS_POC_CANARY_"
        lease_id = f"poc-lease-{uuid.uuid4().hex[:8]}"
        exec_id = str(uuid.uuid4())
        challenge = secrets.token_hex(16)
        expected_prompt = f"CGS-KEY-V1:{lease_id}:{exec_id}:{challenge}"

        # ------------------------------------------------------------------
        # Test 1: Normal stdin(password=True) delivery + leakage audit
        # ------------------------------------------------------------------
        code_t1 = f"""
def _poc_t1():
    import gc, getpass, hashlib, json
    _s = getpass.getpass({expected_prompt!r})
    _out = {{"sha256": hashlib.sha256(_s.encode("utf-8")).hexdigest(), "len": len(_s)}}
    del _s
    gc.collect()
    print(json.dumps(_out, separators=(",", ":")))
_poc_t1()
del _poc_t1
"""
        assert canary_token not in code_t1 and canary_prefix not in code_t1
        r1 = sess.execute(
            code_t1,
            allow_stdin=True,
            expected_prompt=expected_prompt,
            secret_value=canary_token,
            require_password_flag=True,
            max_deliveries=1,
            stdin_deadline_seconds=15.0,
        )
        t1_json = _parse_last_json(r1["stdout"]) or {}

        # Audit IPython history, globals, SQLite history DB, and VM logs for ANY trace of canary
        # Use hashed/split search marker so the audit code itself never contains the canary token!
        audit_code = f"""
def _poc_audit():
    import glob, hashlib, json, os, sqlite3
    _prefix = "CGS_POC_" + "CANARY_"
    _target_sha = {canary_sha256!r}
    _hits = []
    # 1. Globals & IPython In/Out
    for _k, _v in list(globals().items()):
        try:
            _s = repr(_v)
            if _prefix in _s:
                _hits.append(f"global:{{_k}}")
        except Exception:
            pass
    try:
        _ip = get_ipython()
        _hist_file = getattr(getattr(_ip, "history_manager", None), "hist_file", None)
        _hist_rows = 0
        if _hist_file and os.path.isfile(_hist_file):
            _conn = sqlite3.connect(_hist_file)
            try:
                for (_src,) in _conn.execute("SELECT source FROM history"):
                    _hist_rows += 1
                    if isinstance(_src, str) and _prefix in _src:
                        _hits.append("ipython_history_sqlite")
                        break
            finally:
                _conn.close()
    except Exception as _e:
        _hist_file = f"err:{{type(_e).__name__}}"
        _hist_rows = -1
    # 2. Common Colab/Jupyter log files
    _log_paths = []
    for _pat in ("/var/log/colab*", "/var/log/jupyter*", "/tmp/*colab*", "/tmp/*jupyter*", "/root/.ipython/**/*.sqlite"):
        _log_paths.extend(glob.glob(_pat, recursive=True))
    _scanned_files = 0
    for _p in sorted(set(_log_paths)):
        if os.path.isfile(_p) and os.path.getsize(_p) <= 20 * 1024 * 1024:
            _scanned_files += 1
            try:
                with open(_p, "rb") as _f:
                    if _prefix.encode("ascii") in _f.read():
                        _hits.append(f"file:{{_p}}")
            except Exception:
                pass
    print(json.dumps({{
        "hits": _hits,
        "hist_file": str(_hist_file),
        "hist_rows": _hist_rows,
        "scanned_log_files": _scanned_files,
        "target_sha_prefix": _target_sha[:12],
    }}, separators=(",", ":")))
_poc_audit()
del _poc_audit
"""
        r1_audit = sess.execute(audit_code, allow_stdin=False)
        t1_audit = _parse_last_json(r1_audit["stdout"]) or {}

        # Also test exception traceback behavior when a local holds a secret
        exc_secret = "CGS_EXC_CANARY_" + secrets.token_hex(16)
        exc_prompt = f"CGS-EXC:{uuid.uuid4().hex}"
        code_t1_exc = f"""
def _poc_t1_exc():
    import getpass
    _local_secret = getpass.getpass({exc_prompt!r})
    raise RuntimeError("intentional_poc_error_without_secret")
_poc_t1_exc()
"""
        r1_exc = sess.execute(
            code_t1_exc,
            allow_stdin=True,
            expected_prompt=exc_prompt,
            secret_value=exc_secret,
        )

        report["tests"]["t1_wss_stdin_delivery_and_leak_audit"] = {
            "sha256_matched": t1_json.get("sha256") == canary_sha256,
            "received_len": t1_json.get("len"),
            "expected_len": len(canary_token),
            "deliveries": r1["deliveries"],
            "elapsed_ms": r1["elapsed_ms"],
            "wire_types": r1["wire_types"],
            "stdin_events": r1["stdin_events"],
            "errors": r1["errors"],
            "secret_seen_in_wss_recv": r1["secret_seen_in_recv"],
            "vm_leak_audit": t1_audit,
            "exception_traceback_leaked_secret": (
                r1_exc["secret_seen_in_recv"]
                or any(e.get("secret_in_traceback") for e in r1_exc["errors"])
            ),
            "exception_errors": r1_exc["errors"],
        }

        print(f"[poc] t1 done: sha_ok={t1_json.get('sha256') == canary_sha256} leaks={t1_audit.get('hits')} exc_leak={report['tests']['t1_wss_stdin_delivery_and_leak_audit']['exception_traceback_leaked_secret']}", file=sys.stderr, flush=True)
        time.sleep(0.3)

        # ------------------------------------------------------------------
        # Test 2: Correlation & Rejection Guards
        # ------------------------------------------------------------------
        # 2a. allow_stdin=False blocks getpass
        r2a = sess.execute(
            "import getpass; getpass.getpass('DISALLOWED')",
            allow_stdin=False,
        )
        time.sleep(0.3)
        # 2b. Prompt / challenge mismatch rejected (secret NOT sent)
        r2b = sess.execute(
            f"""
import getpass, hashlib, json
_v = getpass.getpass("CGS-WRONG-CHALLENGE")
print(json.dumps({{"len": len(_v), "matched": hashlib.sha256(_v.encode()).hexdigest() == {canary_sha256!r}}}))
""",
            allow_stdin=True,
            expected_prompt=expected_prompt,
            secret_value=canary_token,
        )
        time.sleep(0.3)
        # 2c. password=False (plain input()) rejected (secret NOT sent)
        r2c = sess.execute(
            f"""
import hashlib, json
_v = input({expected_prompt!r})
print(json.dumps({{"len": len(_v), "matched": hashlib.sha256(_v.encode()).hexdigest() == {canary_sha256!r}}}))
""",
            allow_stdin=True,
            expected_prompt=expected_prompt,
            secret_value=canary_token,
            require_password_flag=True,
        )
        time.sleep(0.3)
        # 2d. Replay (second getpass in same execution) rejected
        r2d = sess.execute(
            f"""
import getpass, hashlib, json
_v1 = getpass.getpass({expected_prompt!r})
_v2 = getpass.getpass({expected_prompt!r})
print(json.dumps({{
    "first_matched": hashlib.sha256(_v1.encode()).hexdigest() == {canary_sha256!r},
    "second_len": len(_v2),
    "second_matched": hashlib.sha256(_v2.encode()).hexdigest() == {canary_sha256!r},
}}))
""",
            allow_stdin=True,
            expected_prompt=expected_prompt,
            secret_value=canary_token,
            max_deliveries=1,
        )
        time.sleep(0.3)
        # 2e. Timeout enforcement (kernel sleeps past stdin_deadline_seconds)
        r2e = sess.execute(
            f"""
import getpass, hashlib, json, time
time.sleep(2.5)
_v = getpass.getpass({expected_prompt!r})
print(json.dumps({{"len": len(_v), "matched": hashlib.sha256(_v.encode()).hexdigest() == {canary_sha256!r}}}))
""",
            allow_stdin=True,
            expected_prompt=expected_prompt,
            secret_value=canary_token,
            stdin_deadline_seconds=1.0,
        )
        print("[poc] t2 done", file=sys.stderr, flush=True)
        time.sleep(0.3)

        report["tests"]["t2_correlation_and_rejections"] = {
            "t2a_allow_stdin_false_blocked": (
                any(e.get("ename") == "StdinNotImplementedError" for e in r2a["errors"])
                and r2a["deliveries"] == 0
            ),
            "t2a_errors": r2a["errors"],
            "t2b_prompt_mismatch_rejected": (
                r2b["deliveries"] == 0
                and (_parse_last_json(r2b["stdout"]) or {}).get("matched") is False
                and any(ev.get("reject_reason") == "prompt_mismatch" for ev in r2b["stdin_events"])
            ),
            "t2b_events": r2b["stdin_events"],
            "t2c_non_password_input_rejected": (
                r2c["deliveries"] == 0
                and (_parse_last_json(r2c["stdout"]) or {}).get("matched") is False
                and any(
                    str(ev.get("reject_reason") or "").startswith("password_flag_not_true")
                    for ev in r2c["stdin_events"]
                )
            ),
            "t2c_events": r2c["stdin_events"],
            "t2d_replay_rejected": (
                r2d["deliveries"] == 1
                and (_parse_last_json(r2d["stdout"]) or {}).get("first_matched") is True
                and (_parse_last_json(r2d["stdout"]) or {}).get("second_matched") is False
                and any(ev.get("reject_reason") == "replay_exceeded" for ev in r2d["stdin_events"])
            ),
            "t2d_events": r2d["stdin_events"],
            "t2e_timeout_rejected": (
                r2e["deliveries"] == 0
                and (_parse_last_json(r2e["stdout"]) or {}).get("matched") is False
                and any(ev.get("reject_reason") == "stdin_timeout" for ev in r2e["stdin_events"])
            ),
            "t2e_events": r2e["stdin_events"],
        }

        # ------------------------------------------------------------------
        # Test 3: Bootstrap -> worker -> sync/ComfyUI anonymous pipe FD isolation
        #         + prctl(PR_SET_DUMPABLE, 0) + RLIMIT_CORE=0
        # ------------------------------------------------------------------
        pipe_prompt = f"CGS-PIPE:{lease_id}:{secrets.token_hex(8)}"
        worker_script = r'''
import ctypes, errno, hashlib, json, os, resource, subprocess, sys

r_fd = int(sys.argv[1])
expected_sha = sys.argv[2]

# Disable core dumps & ptrace dumpability
libc = ctypes.CDLL("libc.so.6", use_errno=True)
PR_GET_DUMPABLE = 3
PR_SET_DUMPABLE = 4
set_rc = libc.prctl(PR_SET_DUMPABLE, 0, 0, 0, 0)
dumpable_after = libc.prctl(PR_GET_DUMPABLE, 0, 0, 0, 0)
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
rlimit_core = resource.getrlimit(resource.RLIMIT_CORE)

with os.fdopen(r_fd, "rb") as f:
    secret_bytes = f.read()
worker_sha_ok = hashlib.sha256(secret_bytes).hexdigest() == expected_sha

# 1. Spawn sync child with dedicated anonymous pipe via pass_fds
sync_r, sync_w = os.pipe()
sync_code = """
import errno, hashlib, json, os, sys
fd = int(sys.argv[1])
exp = sys.argv[2]
with os.fdopen(fd, 'rb') as f:
    data = f.read()
try:
    os.fstat(fd)
    fd_closed = False
except OSError as exc:
    fd_closed = exc.errno == errno.EBADF
print(json.dumps({
    'sha_ok': hashlib.sha256(data).hexdigest() == exp,
    'fd_closed': fd_closed,
}))
"""
sync_proc = subprocess.Popen(
    [sys.executable, "-c", sync_code, str(sync_r), expected_sha],
    pass_fds=(sync_r,),
    close_fds=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
os.close(sync_r)
with os.fdopen(sync_w, "wb") as wf:
    wf.write(secret_bytes)
sync_out, sync_err = sync_proc.communicate(timeout=15)

# 2. Spawn untrusted ComfyUI child with NO pass_fds while another pipe fd is open in parent!
#    This proves close_fds=True prevents inheritance even of STILL-OPEN secret pipes.
live_r, live_w = os.pipe()
comfy_code = """
import errno, json, os, sys
probed_fds = [int(x) for x in sys.argv[1:]]
marker = 'CGS_POC_' + 'CANARY_'
ebadf_all = True
inherited_fds = []
for fd in probed_fds:
    try:
        os.fstat(fd)
        ebadf_all = False
        inherited_fds.append(fd)
    except OSError as exc:
        if exc.errno != errno.EBADF:
            ebadf_all = False
            inherited_fds.append(fd)
env_leak = any(marker in f'{k}={v}' for k, v in os.environ.items())
cmd_leak = any(marker in arg for arg in sys.argv)
print(json.dumps({
    'probed_fds': probed_fds,
    'inherited_fds': inherited_fds,
    'any_probed_inherited': bool(inherited_fds),
    'ebadf_all': ebadf_all,
    'env_leak': env_leak,
    'cmd_leak': cmd_leak,
}))
"""
comfy_proc = subprocess.Popen(
    [sys.executable, "-c", comfy_code, str(r_fd), str(sync_r), str(live_r), str(live_w)],
    close_fds=True,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
)
comfy_out, comfy_err = comfy_proc.communicate(timeout=15)
os.close(live_r)
os.close(live_w)
del secret_bytes

print(json.dumps({
    "prctl_set_dumpable_rc": set_rc,
    "prctl_get_dumpable_after": dumpable_after,
    "rlimit_core": list(rlimit_core),
    "worker_sha_ok": worker_sha_ok,
    "sync_rc": sync_proc.returncode,
    "sync_result": json.loads(sync_out.decode("utf-8").strip()) if sync_out.strip() else {"stderr": sync_err.decode("utf-8", "replace")},
    "comfy_rc": comfy_proc.returncode,
    "comfy_result": json.loads(comfy_out.decode("utf-8").strip()) if comfy_out.strip() else {"stderr": comfy_err.decode("utf-8", "replace")},
}))
'''
        code_t3 = f"""
def _poc_t3():
    import gc, getpass, json, os, shutil, subprocess, sys, tempfile
    _secret = getpass.getpass({pipe_prompt!r}).encode("utf-8")
    _tmp = tempfile.mkdtemp(prefix="cgs_poc_pipe_")
    try:
        _wpath = os.path.join(_tmp, "worker.py")
        with open(_wpath, "w", encoding="utf-8") as _f:
            _f.write({worker_script!r})
        _r_fd, _w_fd = os.pipe()
        _proc = subprocess.Popen(
            [sys.executable, _wpath, str(_r_fd), {canary_sha256!r}],
            pass_fds=(_r_fd,),
            close_fds=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        os.close(_r_fd)
        with os.fdopen(_w_fd, "wb") as _wf:
            _wf.write(_secret)
        del _secret
        gc.collect()
        _out, _err = _proc.communicate(timeout=25)
        print(_out.decode("utf-8", "replace").strip() or json.dumps({{"rc": _proc.returncode, "stderr": _err.decode("utf-8", "replace")[:400]}}))
    finally:
        shutil.rmtree(_tmp, ignore_errors=True)
_poc_t3()
del _poc_t3
"""
        r3 = sess.execute(
            code_t3,
            allow_stdin=True,
            expected_prompt=pipe_prompt,
            secret_value=canary_token,
            exec_timeout_seconds=40.0,
        )
        t3_json = _parse_last_json(r3["stdout"]) or {}
        report["tests"]["t3_pipe_fd_isolation_and_dumpable"] = {
            "deliveries": r3["deliveries"],
            "secret_seen_in_wss_recv": r3["secret_seen_in_recv"],
            "errors": r3["errors"],
            "result": t3_json,
        }

        # ------------------------------------------------------------------
        # Test 4: Host Python cryptography + Pillow + environment inspection
        # ------------------------------------------------------------------
        code_t4 = r"""
import hashlib, json, os, subprocess, sys
out = {
    "kernel_executable": sys.executable,
    "kernel_version": sys.version.split()[0],
    "in_venv": sys.prefix != getattr(sys, "base_prefix", sys.prefix),
    "uid": os.getuid(),
}
try:
    import cryptography
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF
    mk = bytes(range(32))
    salt = bytes(range(64, 76))
    wrap_key = HKDF(algorithm=hashes.SHA256(), length=32, salt=salt, info=b"CGSENC/v1/wrap").derive(mk)
    ct = AESGCM(wrap_key).encrypt(bytes(range(76, 88)), bytes(range(32, 64)), b"aad")
    pt = AESGCM(wrap_key).decrypt(bytes(range(76, 88)), ct, b"aad")
    out["cryptography"] = {
        "version": cryptography.__version__,
        "file": cryptography.__file__,
        "hkdf_aesgcm_ok": pt == bytes(range(32, 64)),
    }
except Exception as exc:
    out["cryptography"] = {"error": f"{type(exc).__name__}: {exc}"}

try:
    import PIL
    from PIL import Image, features
    out["pillow"] = {
        "version": PIL.__version__,
        "webp": bool(features.check("webp")),
    }
except Exception as exc:
    out["pillow"] = {"error": f"{type(exc).__name__}: {exc}"}

# Also check /usr/bin/python3 if distinct
if os.path.realpath("/usr/bin/python3") != os.path.realpath(sys.executable):
    try:
        p = subprocess.run(
            ["/usr/bin/python3", "-c", "import cryptography, sys; print(sys.version.split()[0], cryptography.__version__)"],
            capture_output=True, text=True, timeout=10,
        )
        out["usr_bin_python3"] = {"rc": p.returncode, "out": p.stdout.strip(), "err": p.stderr.strip()[:200]}
    except Exception as exc:
        out["usr_bin_python3"] = {"error": f"{type(exc).__name__}: {exc}"}
else:
    out["usr_bin_python3"] = "same_as_kernel"

print(json.dumps(out, separators=(",", ":")))
"""
        r4 = sess.execute(code_t4, allow_stdin=False)
        report["tests"]["t4_host_python_cryptography"] = _parse_last_json(r4["stdout"]) or {"raw": r4["stdout"][:400], "errors": r4["errors"]}

        # ------------------------------------------------------------------
        # Test 5: Dedicated kernel & external adoption boundary observation
        # ------------------------------------------------------------------
        rk_after = prov.client.get(f"{proxy_url}/api/kernels", headers=p_headers, params=auth_params, timeout=10.0)
        kernels_after = rk_after.json() if rk_after.status_code == 200 and isinstance(rk_after.json(), list) else []
        report["tests"]["t5_external_adoption_boundary"] = {
            "dedicated_kernel_stdin_verified": bool(
                t1_json.get("sha256") == canary_sha256 and not r1["secret_seen_in_recv"]
            ),
            "kernels_visible_on_proxy": len(kernels_after),
            "v1beta_mcp_execute_code_only_has_stdin": False,
            "external_adoption_policy_note": (
                "CLI-tunnel dedicated kernel technically supports WSS stdin, "
                "but externally adopted VMs may share root UID/filesystem with pre-existing browser kernels "
                "and lack clean VM provenance; Phase 3 must fail-closed for both execute_code-only backends "
                "and external_adopted runtimes."
            ),
        }

    except Exception as exc:
        report["fatal_error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if runtime and runtime.get("endpoint"):
            try:
                report["cleanup"] = _unassign_runtime(prov, runtime["endpoint"])
            except Exception as exc:
                report["cleanup"] = {"error": f"{type(exc).__name__}: {exc}"}
        prov.close()

    report["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Phase 0c Colab Jupyter WSS stdin secret delivery PoC")
    parser.add_argument("--account-id", required=True, help="Studio Colab account ID")
    parser.add_argument("--owner-id", default="owner", help="Studio owner ID (default: owner)")
    parser.add_argument("--accelerator", default="T4", help="Colab GPU accelerator (default: T4)")
    args = parser.parse_args()

    report = run_poc(args.account_id, args.owner_id, args.accelerator)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    # Return non-zero if cleanup left runtime present or core tests failed
    cleanup_ok = not (report.get("cleanup") or {}).get("present_after", True)
    t1 = report.get("tests", {}).get("t1_wss_stdin_delivery_and_leak_audit") or {}
    t2 = report.get("tests", {}).get("t2_correlation_and_rejections") or {}
    t3 = (report.get("tests", {}).get("t3_pipe_fd_isolation_and_dumpable") or {}).get("result") or {}
    t4 = (report.get("tests", {}).get("t4_host_python_cryptography") or {}).get("cryptography") or {}
    all_ok = (
        cleanup_ok
        and t1.get("sha256_matched") is True
        and t1.get("secret_seen_in_wss_recv") is False
        and (t1.get("vm_leak_audit") or {}).get("hits") == []
        and t1.get("exception_traceback_leaked_secret") is False
        and t2.get("t2a_allow_stdin_false_blocked") is True
        and t2.get("t2b_prompt_mismatch_rejected") is True
        and t2.get("t2c_non_password_input_rejected") is True
        and t2.get("t2d_replay_rejected") is True
        and t2.get("t2e_timeout_rejected") is True
        and t3.get("worker_sha_ok") is True
        and t3.get("prctl_get_dumpable_after") == 0
        and (t3.get("sync_result") or {}).get("sha_ok") is True
        and (t3.get("comfy_result") or {}).get("any_probed_inherited") is False
        and (t3.get("comfy_result") or {}).get("ebadf_all") is True
        and t4.get("hkdf_aesgcm_ok") is True
    )
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
