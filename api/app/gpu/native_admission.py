"""Native SSH account eligibility, real-time CU admission, and Native ComfyUI start admission decisions."""

import math
import os
import time
from typing import Any

from app.errors import APIError

from . import ccu

CLI_REQUIRED = "NATIVE_SSH_CLI_REQUIRED"
CU_REQUIRED = "NATIVE_SSH_CU_REQUIRED"
CU_UNVERIFIED = "NATIVE_SSH_CU_UNVERIFIED"
MESSAGES = {
    CLI_REQUIRED: "Native SSH 需要通过 Colab CLI 隧道授权的账号",
    CU_REQUIRED: "Native SSH 需要正 Compute Units 余额，请补充 CU 后重试",
    CU_UNVERIFIED: "暂时无法确认 Compute Units 余额，请刷新余额后再试",
}
VALID_ALLOCATION_CHANNELS = frozenset({"colab_cli", "colab_rest"})


def normalize_allocation_channel(raw: Any) -> str:
    """Validate and normalize requested allocation_channel ('colab_cli' | 'colab_rest')."""
    if raw is None or raw == "":
        return "colab_cli"
    if isinstance(raw, str):
        cleaned = raw.strip()
        if cleaned in VALID_ALLOCATION_CHANNELS:
            return cleaned
    raise APIError("NATIVE_INPUT", "allocation_channel 仅支持 colab_cli 或 colab_rest", 422)


def channel_display_name(channel: str | None) -> str:
    return "官方 REST API" if channel == "colab_rest" else "Colab CLI"


def resolve_session_channel(source: dict | None, live_lease: dict | None = None) -> str:
    for obj in (source, live_lease):
        if not isinstance(obj, dict):
            continue
        raw = obj.get("allocation_channel")
        if raw in VALID_ALLOCATION_CHANNELS:
            return raw
        pol = obj.get("execution_policy")
        if isinstance(pol, dict) and pol.get("allocation_channel") in VALID_ALLOCATION_CHANNELS:
            return pol["allocation_channel"]
    return "colab_cli"


def require_rest_credential(repo, owner: str, account: str, *, credentials=None) -> tuple[str, str]:
    """Ensure the account has healthy CLI base + matching google_sub colab_rest credential."""
    from .account_health import account_error
    from .colab_rest_quota import rest_credential_identity

    creds = credentials if credentials is not None else repo.list("credentials", owner)
    acct_row = repo.get("accounts", account, owner) or {"id": account, "account_id": account, "owner_id": owner}
    ok_id, err_code, google_sub, gcp_project_key = rest_credential_identity(acct_row, creds)
    if not ok_id or not google_sub or not gcp_project_key:
        if err_code == CLI_REQUIRED:
            raise error(CLI_REQUIRED)
        raise account_error(err_code or "ACCOUNT_COLAB_REST_NOT_CONNECTED")
    return google_sub, gcp_project_key


def error(code):
    return APIError(code, MESSAGES[code], 503 if code == CU_UNVERIFIED else 409, code == CU_UNVERIFIED)


def cli_authorized(repo, owner, account, *, credentials=None):
    from .colab import is_cli_tunnel_credential
    from .google import GoogleService

    google = GoogleService(repo, owner, account_id=account)
    try:
        return is_cli_tunnel_credential(google._credential("colab", account_id=account, credentials=credentials))
    finally:
        google.close()


def balance_reason(snapshot):
    snapshot = snapshot or {}
    value, sampled = snapshot.get("balance"), snapshot.get("sampled_at")
    try:
        valid_balance = type(value) in (float, int) and math.isfinite(value)
        valid_time = type(sampled) in (float, int) and 0 <= time.time() - sampled <= 300
    except OverflowError:
        return CU_UNVERIFIED
    if snapshot.get("error") or snapshot.get("balance_stale") or not valid_balance or not valid_time:
        return CU_UNVERIFIED
    return CU_REQUIRED if value <= 0 else None


def eligibility(repo, owner, accounts):
    snapshots = ccu.snapshots(repo, owner)
    credentials = repo.list("credentials", owner)
    result = {}
    for account in accounts:
        ident = account.get("account_id") or account["id"]
        if not cli_authorized(repo, owner, ident, credentials=credentials):
            reason = CLI_REQUIRED
        else:
            reason = balance_reason(snapshots.get(ident))
        result[ident] = {"eligible": reason is None, "reason_code": reason}
    return result


def verify_live(repo, owner, account, *, allocation_channel: str = "colab_cli"):
    from .account_admission import _require_colab_account
    from .account_health import require_drive_account

    _require_colab_account(repo, owner, account)

    if not cli_authorized(repo, owner, account):
        raise error(CLI_REQUIRED)
    if allocation_channel == "colab_rest":
        require_rest_credential(repo, owner, account)
    require_drive_account(repo, owner, account)
    sampled = ccu.sample_and_record(
        repo, owner, account, "native_rest_admission" if allocation_channel == "colab_rest" else "native_ssh_admission"
    )
    reason = balance_reason(sampled)
    if reason:
        raise error(reason)
    return sampled["sampled_at"]


def recheck_live(repo, owner, account, sample_version, *, allocation_channel: str = "colab_cli"):
    from .account_health import require_drive_account

    require_drive_account(repo, owner, account)
    if not cli_authorized(repo, owner, account):
        raise error(CLI_REQUIRED)
    if allocation_channel == "colab_rest":
        require_rest_credential(repo, owner, account)
    snapshot = ccu.snapshots(repo, owner).get(account)
    reason = balance_reason(snapshot)
    if reason:
        raise error(reason)
    if snapshot["sampled_at"] < sample_version:
        raise error(CU_UNVERIFIED)
    return snapshot


def candidate_error(reasons):
    reasons = set(reasons)
    if CU_UNVERIFIED in reasons:
        return error(CU_UNVERIFIED)
    if CU_REQUIRED in reasons:
        return error(CU_REQUIRED)
    return error(CLI_REQUIRED)


def select_verified_account(repo, job):
    """Rank eligible accounts and try the live balance gate in that order."""
    from .account_admission import _eligible_colab_accounts
    from .account_health import require_drive_account
    from .account_selection import (
        STRATEGY_MAX_BALANCE,
        account_balances_in_tx,
        extract_job_strategy,
        order_accounts_in_tx,
    )
    from .cu_guard import CuGuardService
    from .repository import GpuAllocationCursorRow

    owner = job["owner_id"]
    project = job.get("project_id")
    policy = job.get("execution_policy") if isinstance(job.get("execution_policy"), dict) else {}
    job_channel = resolve_session_channel(job)
    pinned = job.get("requested_account_id")
    if not pinned and job.get("auto_select_account") is not True:
        pinned = policy.get("account_id") or job.get("account_id")
    if not pinned:
        req_inst_id = policy.get("requested_instance_id") or policy.get("instance_id") or job.get("reused_instance_id")
        if req_inst_id:
            inst_row = repo.get("instances", req_inst_id, owner)
            if isinstance(inst_row, dict) and inst_row.get("account_id"):
                pinned = str(inst_row["account_id"])
    job_spec = job.get("requested_spec")
    if pinned:
        if job_channel == "colab_rest":
            from . import colab_rest_quota

            sub, proj_key = require_rest_credential(repo, owner, pinned)
            now_f = time.time()
            rest_cfg = colab_rest_quota.rest_allocation_retry_settings(repo, owner)
            base_store = colab_rest_quota._base_store(repo)
            if colab_rest_quota._has_sql_store(base_store):
                with base_store.db_lock(), base_store.Session() as session:
                    quota = colab_rest_quota.evaluate_subject_quota_in_tx(
                        session, owner, google_sub=sub, gcp_project_key=proj_key, cfg=rest_cfg, now=now_f
                    )
                if not quota["can_send_now"]:
                    if quota["is_long_block"]:
                        err_code = quota["error_code"] or colab_rest_quota.ERR_QUOTA_EXHAUSTED
                        msg = (
                            "指定账号官方 REST API 处于上游 429 长冷却保护中，暂不可发起创建"
                            if err_code == colab_rest_quota.ERR_RATE_LIMITED
                            else "指定账号官方 REST API 已达到本地 4h/24h 硬配额上限"
                        )
                        raise APIError(
                            err_code,
                            msg,
                            409,
                            detail={"earliest_recovery_at": quota.get("next_ready_at")},
                        )
                    raise APIError(
                        colab_rest_quota.ERR_THROTTLED,
                        "指定账号官方 REST API 处于发包间隔或短冷却中，稍后自动继续",
                        409,
                        True,
                        detail={"next_ready_at": quota.get("next_ready_at"), "account_id": pinned},
                    )
        if job_channel == "colab_rest":
            return pinned, verify_live(repo, owner, pinned, allocation_channel=job_channel)
        return pinned, verify_live(repo, owner, pinned)
    rows, rejected = _eligible_colab_accounts(repo, owner, project_id=project, requested_spec=job_spec)
    if not rows and rejected and all(code == "ACCOUNT_SPEC_ALLOCATION_DISABLED" for code in rejected):
        from .account_health import normalize_allocation_key

        spec_label = normalize_allocation_key(job_spec) or "所选算力"
        raise APIError(
            "ACCOUNT_SPEC_ALLOCATION_DISABLED",
            f"当前没有允许分配 {spec_label} 的可用 Google 账号，请在账号设置中开启",
            409,
        )
    if job_channel == "colab_rest":
        from . import colab_rest_quota
        from .account_health import account_error

        credentials = repo.list("credentials", owner)
        rest_rows = []
        rest_identities: dict[str, tuple[str, str]] = {}
        rest_rejects: list[str] = []
        for row in rows:
            aid = str(row.get("account_id") or row["id"])
            ok_id, err_code, sub, proj_key = colab_rest_quota.rest_credential_identity(row, credentials)
            if ok_id and sub and proj_key:
                rest_rows.append(row)
                rest_identities[aid] = (sub, proj_key)
            elif err_code:
                rest_rejects.append(err_code)
        if not rest_rows:
            if any(c == "ACCOUNT_COLAB_REST_REAUTH_REQUIRED" for c in rest_rejects):
                raise account_error("ACCOUNT_COLAB_REST_REAUTH_REQUIRED")
            if any(c == "OAUTH_CLIENT_MISCONFIGURED" for c in rest_rejects):
                raise account_error("OAUTH_CLIENT_MISCONFIGURED")
            raise account_error("ACCOUNT_COLAB_REST_NOT_CONNECTED")
        rows = rest_rows
    results = eligibility(repo, owner, rows)
    retry = job.get("allocation_retry") or {}
    excluded = retry.get("excluded_accounts") or {}
    ineligible_pairs = set(retry.get("ineligible_pairs") or ())
    allowed_specs = job.get("eligible_account_ids") or ()
    if ineligible_pairs:
        from .specs import spec_id, spec_key

        requested_spec = spec_id(spec_key(job["requested_spec"]))
    else:
        requested_spec = None
    guard = CuGuardService(repo).state(owner)
    if guard["soft_tripped"]:
        raise APIError("CU_DAILY_LIMIT_REACHED", guard["daily_message"], 409)
    floor_excluded = {row["account_id"] for row in guard["hard_tripped_accounts"]}
    reasons = []
    drive_errors: list[APIError] = []
    positive, unknown = [], []
    for account, result in results.items():
        if (account in excluded or (allowed_specs and account not in allowed_specs)
                or f"{account}|{requested_spec}" in ineligible_pairs):
            continue
        try:
            require_drive_account(repo, owner, account)
        except APIError as exc:
            drive_errors.append(exc)
            continue
        reason = result["reason_code"]
        if account in floor_excluded:
            reasons.append(reason or CU_UNVERIFIED)
        elif result["eligible"]:
            positive.append(account)
        elif reason == CU_UNVERIFIED:
            unknown.append(account)
        else:
            reasons.append(reason)
    if job_channel == "colab_rest":
        from . import colab_rest_quota

        now_f = time.time()
        rest_cfg = colab_rest_quota.rest_allocation_retry_settings(repo, owner)
        candidates_all = [*positive, *unknown]
        if not candidates_all:
            if not reasons and drive_errors:
                reauth_err = next((exc for exc in drive_errors if exc.code == "DRIVE_ACCOUNT_REAUTH_REQUIRED"), None)
                raise reauth_err or drive_errors[0]
            raise candidate_error(reasons or [CU_UNVERIFIED])
        attempts_by_acct = retry.get("attempts_by_account") if isinstance(retry.get("attempts_by_account"), dict) else {}
        max_per_acct = int(rest_cfg["max_attempts_per_account"])
        if rest_cfg["enabled"]:
            under_cap = [aid for aid in candidates_all if int(attempts_by_acct.get(aid) or 0) < max_per_acct]
            if not under_cap:
                raise APIError(
                    colab_rest_quota.ERR_ATTEMPT_BUDGET_EXHAUSTED,
                    f"所有候选账号均已达到单账号最大 REST 尝试次数（{max_per_acct} 次）",
                    409,
                )
            candidates_all = under_cap
        with repo.store.db_lock(), repo.store.Session() as session:
            balances = account_balances_in_tx(session, owner, candidates_all)
            ledger_rows = colab_rest_quota.load_owner_window_rows_in_tx(session, owner, now=now_f)
        # Deduplicate same google_sub within one round
        by_sub: dict[str, str] = {}
        for aid in sorted(
            candidates_all,
            key=lambda x: (int(attempts_by_acct.get(x) or 0), -(balances.get(x) or 0.0), x),
        ):
            sub, _ = rest_identities[aid]
            if sub not in by_sub:
                by_sub[sub] = aid
        deduped_ids = list(by_sub.values())
        ready_now: list[tuple[str, dict]] = []
        short_wait: list[tuple[str, dict]] = []
        long_blocked: list[tuple[str, dict]] = []
        for aid in deduped_ids:
            sub, proj_key = rest_identities[aid]
            q = colab_rest_quota.evaluate_subject_quota_from_rows(
                ledger_rows, google_sub=sub, gcp_project_key=proj_key, cfg=rest_cfg, now=now_f
            )
            if q["can_send_now"]:
                ready_now.append((aid, q))
            elif q["is_long_block"]:
                long_blocked.append((aid, q))
            else:
                short_wait.append((aid, q))
        ready_now.sort(
            key=lambda pair: (
                int(pair[1]["window_4h_succeeded"]),
                int(pair[1]["window_4h_attempts"]),
                float(pair[1]["last_post_at"] or 0.0),
                -(balances.get(pair[0]) or 0.0),
                pair[0],
            )
        )
        short_wait.sort(
            key=lambda pair: (
                float(pair[1]["next_ready_at"] or now_f),
                int(pair[1]["window_4h_succeeded"]),
                int(pair[1]["window_4h_attempts"]),
                float(pair[1]["last_post_at"] or 0.0),
                -(balances.get(pair[0]) or 0.0),
                pair[0],
            )
        )
        if not ready_now:
            if short_wait:
                wait_aid, wait_q = short_wait[0]
                raise APIError(
                    colab_rest_quota.ERR_THROTTLED,
                    "所有候选 REST 账号处于发包节流或短冷却中，稍后自动继续",
                    409,
                    True,
                    detail={"next_ready_at": wait_q.get("next_ready_at"), "account_id": wait_aid},
                )
            earliest_vals = [float(q["next_ready_at"]) for _, q in long_blocked if q.get("next_ready_at") is not None]
            earliest = round(min(earliest_vals), 1) if earliest_vals else None
            has_local = any(q.get("block_reason") in {"quota_4h_exhausted", "quota_24h_exhausted"} for _, q in long_blocked)
            has_rl = any(q.get("block_reason") in {"rate_limited_user", "rate_limited_project"} for _, q in long_blocked)
            err_code = colab_rest_quota.ERR_RATE_LIMITED if (has_rl and not has_local) else colab_rest_quota.ERR_QUOTA_EXHAUSTED
            msg = (
                "所有候选 REST 账号均处于上游 429 长冷却保护中，已停止分配"
                if err_code == colab_rest_quota.ERR_RATE_LIMITED
                else "所有候选 REST 账号已耗尽本地 4h/24h 硬配额上限，已停止分配"
            )
            raise APIError(err_code, msg, 409, detail={"earliest_recovery_at": earliest})
        ordered = [aid for aid, _ in ready_now]
        retry_target = job.get("retry_target_account_id")
        if retry_target in ordered:
            ordered.remove(retry_target)
            ordered.insert(0, retry_target)
        for account in ordered:
            try:
                return account, verify_live(repo, owner, account, allocation_channel="colab_rest")
            except APIError as exc:
                reasons.append(exc.code)
        raise candidate_error(reasons or [CU_UNVERIFIED])
    with repo.store.db_lock(), repo.store.Session() as session:
        strategy = extract_job_strategy(job)
        if strategy == STRATEGY_MAX_BALANCE:
            balances = account_balances_in_tx(session, owner, positive)
            ordered = sorted(positive, key=lambda aid: (-(balances.get(aid) or 0), aid)) + sorted(unknown)
        else:
            ordered = [
                account for bucket in (positive, unknown)
                for account in order_accounts_in_tx(
                    session, bucket, owner, project, strategy=strategy, cursor_model=GpuAllocationCursorRow,
                )
            ]
    retry_target = job.get("retry_target_account_id")
    if retry_target in ordered:
        ordered.remove(retry_target)
        ordered.insert(0, retry_target)
    for account in ordered:
        try:
            return account, verify_live(repo, owner, account)
        except APIError as exc:
            reasons.append(exc.code)
    if not reasons and drive_errors:
        reauth_err = next((exc for exc in drive_errors if exc.code == "DRIVE_ACCOUNT_REAUTH_REQUIRED"), None)
        raise reauth_err or drive_errors[0]
    raise candidate_error(reasons or [CU_UNVERIFIED])


# ---------------------------------------------------------------------------
# Native ComfyUI Start Admission Decisions (used by native._admit_locked)
# ---------------------------------------------------------------------------


def check_idempotent_replay(previous: dict | None, request_hash: str) -> dict | None:
    """Return previous job on exact idempotent replay, or raise 409 on payload mismatch."""
    if not previous:
        return None
    if previous.get("native_request_hash") != request_hash:
        raise APIError("IDEMPOTENCY_CONFLICT", "幂等键参数冲突", 409)
    return previous


def resolve_drive_ready_candidates(
    repo,
    owner: str,
    *,
    account: str | None,
    credentials: list[dict],
) -> tuple[list[dict], list[str], bool, APIError | None]:
    """Resolve eligible Colab account candidates and verify Drive storage readiness."""
    from .account_admission import _eligible_colab_accounts, _require_colab_account
    from .account_health import account_error, require_drive_account

    candidates, rejected = _eligible_colab_accounts(repo, owner, allow_test_stub=True)
    if account is not None:
        candidates = [_require_colab_account(repo, owner, account, allow_test_stub=True)]
    if not candidates:
        code = (
            "ALL_ACCOUNTS_REAUTH_REQUIRED"
            if any(reason in {"ACCOUNT_COLAB_REAUTH_REQUIRED", "OAUTH_CLIENT_MISCONFIGURED"} for reason in rejected)
            else "ACCOUNT_COLAB_NOT_CONNECTED"
        )
        raise account_error(code)
    storage_checked = bool(credentials or not (os.getenv("PYTEST_CURRENT_TEST") or os.getenv("STUDIO_OFFLINE_TEST") == "1"))
    storage_ready: list[str] = []
    drive_error: APIError | None = None
    if storage_checked:
        for candidate in candidates:
            candidate_id = candidate.get("account_id") or candidate["id"]
            try:
                require_drive_account(repo, owner, candidate_id)
                storage_ready.append(candidate_id)
            except APIError as exc:
                if drive_error is None or exc.code == "DRIVE_ACCOUNT_REAUTH_REQUIRED":
                    drive_error = exc
        if not storage_ready:
            raise drive_error
    return candidates, storage_ready, storage_checked, drive_error


def evaluate_native_instance_blocks(
    instances: list[dict],
    *,
    account: str | None,
    pool_native: str,
    instance_pool_of,
    auth_lost_quarantine,
) -> list[str]:
    """Block start while another instance is transferring into native or quarantined in native."""
    warnings: list[str] = []
    for inst in instances:
        if inst.get("state") == "deleted":
            continue
        if inst.get("state") == "transferring" and (inst.get("transfer_state") or {}).get("to_pool") == pool_native:
            raise APIError("NATIVE_ACTIVE", "已有 GPU 实例正在转移至原生域，请等待转移完成", 409)
        if inst.get("state") == "quarantined" and instance_pool_of(inst) == pool_native:
            if auth_lost_quarantine(inst) and (account is None or account != inst.get("account_id")):
                warnings.append("旧账号仍有凭证失效隔离记录待核销")
                continue
            raise APIError("NATIVE_ACTIVE", "原生域存在保护隔离中的实例，请先在实例中心处理后再启动", 409)
    return warnings


def evaluate_standby_retry_candidate(
    live: dict | None,
    live_inst: dict | None,
    requested_spec: dict,
    *,
    account: str | None,
    now: float | None = None,
    requested_channel: str = "colab_cli",
) -> tuple[dict | None, str | None]:
    """Decide whether a failed standby instance can be retried in-place or blocks start."""
    if not live or not live_inst:
        return None, account
    now_check = time.time() if now is None else now
    deadlines = [
        float(v)
        for v in (
            live_inst.get("idle_deadline_at"),
            live.get("idle_deadline_at"),
            live.get("deadline_epoch"),
        )
        if v is not None
    ]
    if not (
        live_inst.get("native_bootstrap_failed") is True
        and not live.get("native_ready")
        and live.get("state") == "idle"
        and live_inst.get("state") == "retained_idle"
        and not live_inst.get("manual_stop_requested")
        and not live_inst.get("force_stop")
        and (not deadlines or now_check < min(deadlines))
    ):
        return None, account

    live_channel = resolve_session_channel(live, live_inst)
    if live_channel != requested_channel:
        raise APIError(
            "NATIVE_ACTIVE",
            f"当前已有通过「{channel_display_name(live_channel)}」启动的失败待命实例，请先停止旧实例后再切换抢卡通道",
            409,
        )

    from .specs import spec_id, spec_key

    inst_spec = live_inst.get("runtime_spec_reported") or live_inst.get("runtime_spec_requested")
    try:
        same_spec = bool(inst_spec and spec_key(inst_spec) == spec_key(requested_spec))
        spec_label = spec_id(spec_key(inst_spec)) if inst_spec else (live_inst.get("gpu_reported") or "GPU")
    except ValueError:
        same_spec = False
        spec_label = str(live_inst.get("gpu_reported") or "GPU")
    same_account = (account is None) or (live_inst.get("account_id") == account)
    if not same_account or not same_spec:
        raise APIError(
            "NATIVE_ACTIVE",
            f"原生域已有失败待命实例（规格 {spec_label}），请先在实例中心停止或转移后再切换规格",
            409,
        )
    return live_inst, live_inst.get("account_id")


def evaluate_existing_native_session(
    source: dict | None,
    body: dict,
    *,
    account: str | None,
    timeouts: dict,
    storage: dict,
    default_idle_minutes: int,
    default_max_runtime_minutes: int,
    model_storage_fn,
    api_key_id: str | None = None,
    requested_channel: str = "colab_cli",
    explicit_channel: bool = False,
    live_lease: dict | None = None,
) -> dict:
    """Decide whether an existing running job / live lease can be reused or rejects start."""
    source_channel = resolve_session_channel(source, live_lease)
    if api_key_id and source:
        if explicit_channel and source_channel != requested_channel:
            raise APIError(
                "NATIVE_ACTIVE",
                f"当前已有通过「{channel_display_name(source_channel)}」启动的原生会话，请先停止旧实例后再切换抢卡通道",
                409,
            )
        source_account = source.get("account_id") or source.get("requested_account_id")
        if account is not None and source_account != account:
            raise APIError("NATIVE_ACTIVE", "正在启动的原生会话绑定了其他账号，请确认默认算力账号", 409)
        return source
    if source_channel != requested_channel:
        raise APIError(
            "NATIVE_ACTIVE",
            f"当前已有通过「{channel_display_name(source_channel)}」启动的原生会话，请先停止旧实例后再切换抢卡通道",
            409,
        )
    from .specs import spec_key

    try:
        source_spec = source.get("initial_requested_spec") or source.get("requested_spec") if source else None
        same_spec = bool(source and source_spec and spec_key(source_spec) == spec_key(body["spec"]))
    except ValueError:
        same_spec = False
    same_account = (account is None) or bool(
        source and (source.get("account_id") or source.get("requested_account_id")) == account
    )
    if not source or not same_account or not same_spec:
        raise APIError("NATIVE_ACTIVE", "已有原生会话；请等待任务和同步完成后停止旧实例，再切换 GPU", 409)
    policy = source.get("execution_policy") or {}
    if any(
        field in body and timeouts[field] != policy.get(field, default)
        for field, default in (
            ("retain_idle_minutes", default_idle_minutes),
            ("max_runtime_minutes", default_max_runtime_minutes),
        )
    ):
        raise APIError("NATIVE_ACTIVE", "已有原生会话；请停止旧实例后重新启动以调整时间参数", 409)
    if any(field in body and storage[field] != model_storage_fn(policy)[field] for field in storage):
        raise APIError("NATIVE_ACTIVE", "已有原生会话；请停止实例并重新启动以修改模型存储配置", 409)
    return source


def find_lingering_native_lease(
    leases: list[dict],
    *,
    standby_retry_instance_id: str | None = None,
) -> dict | None:
    """Return any native lease still releasing/active other than the standby retry target."""
    return next(
        (
            lease
            for lease in leases
            if lease.get("native_comfy")
            and lease.get("state") not in {"deleted", "quarantined"}
            and (standby_retry_instance_id is None or lease.get("instance_id") != standby_retry_instance_id)
        ),
        None,
    )


def filter_spec_eligible_candidates(
    repo,
    owner: str,
    *,
    candidates: list[dict],
    account: str | None,
    requested_spec: dict,
    storage_checked: bool,
    storage_ready: list[str],
    drive_error: APIError | None,
) -> list[dict]:
    """Filter candidate accounts by per-account GPU spec allocation permissions and Drive readiness."""
    from .account_health import account_allows_allocation_spec, account_error, normalize_allocation_key

    if account is not None:
        acct_row = candidates[0] if candidates else repo.get("accounts", account, owner)
        if acct_row and not account_allows_allocation_spec(acct_row, requested_spec):
            raise account_error(
                "ACCOUNT_SPEC_ALLOCATION_DISABLED",
                account_alias=acct_row.get("alias"),
                spec=requested_spec,
            )
        return candidates

    spec_candidates = [c for c in candidates if account_allows_allocation_spec(c, requested_spec)]
    if not spec_candidates:
        spec_label = normalize_allocation_key(requested_spec) or "所选算力"
        raise APIError(
            "ACCOUNT_SPEC_ALLOCATION_DISABLED",
            f"当前没有允许分配 {spec_label} 的可用 Google 账号，请在账号设置中开启",
            409,
        )
    if storage_checked:
        spec_storage_candidates = [
            c for c in spec_candidates if (c.get("account_id") or c["id"]) in storage_ready
        ]
        if not spec_storage_candidates:
            if drive_error is not None:
                raise drive_error
            raise account_error("DRIVE_ACCOUNT_NOT_CONNECTED")
        return spec_storage_candidates
    return spec_candidates


def verify_ssh_admission(
    repo,
    owner: str,
    *,
    account: str | None,
    candidates: list[dict],
    credentials: list[dict],
    storage_ready: list[str],
    verified_accounts: dict | None,
    allocation_channel: str = "colab_cli",
) -> None:
    """Enforce SSH / REST CLI authorization and live/cached CU balance checks during native admission."""
    if account is not None and verified_accounts is not None:
        if isinstance(verified_accounts.get(account), APIError):
            raise verified_accounts[account]
        if account in verified_accounts:
            if allocation_channel == "colab_rest":
                recheck_live(repo, owner, account, verified_accounts[account], allocation_channel=allocation_channel)
            else:
                recheck_live(repo, owner, account, verified_accounts[account])
    if account is not None and not cli_authorized(repo, owner, account):
        raise error(CLI_REQUIRED)
    if verified_accounts is None or account not in verified_accounts:
        eligible_accounts = [
            candidate
            for candidate in candidates
            if not credentials or (candidate.get("account_id") or candidate["id"]) in storage_ready
        ]
        results = eligibility(repo, owner, eligible_accounts)
        if account is not None:
            reason = results.get(account, {}).get("reason_code", CU_UNVERIFIED)
            if reason:
                raise error(reason)
        elif not any(
            item["eligible"] or item["reason_code"] == CU_UNVERIFIED
            for item in results.values()
        ):
            raise candidate_error(item["reason_code"] for item in results.values())


def verify_rest_admission(
    repo,
    owner: str,
    *,
    account: str | None,
    candidates: list[dict],
    credentials: list[dict],
    storage_ready: list[str],
    verified_accounts: dict | None,
) -> tuple[list[dict], float | None]:
    """Enforce unified REST channel admission across both SSH and Cloudflare connection modes:
    CLI base + live/positive CU + Drive + matching colab_rest credential + quota preflight.
    """
    from . import colab_rest_quota
    from .account_health import account_error

    rest_candidates: list[dict] = []
    identities: dict[str, tuple[str, str]] = {}
    rejects: list[str] = []
    for cand in candidates:
        aid = str(cand.get("account_id") or cand["id"])
        ok_id, err_code, sub, proj_key = colab_rest_quota.rest_credential_identity(cand, credentials)
        if ok_id and sub and proj_key:
            rest_candidates.append(cand)
            identities[aid] = (sub, proj_key)
        elif err_code:
            rejects.append(err_code)

    if not rest_candidates:
        if account is not None:
            first_err = rejects[0] if rejects else "ACCOUNT_COLAB_REST_NOT_CONNECTED"
            if first_err == CLI_REQUIRED:
                raise error(CLI_REQUIRED)
            raise account_error(first_err)
        if any(c == "ACCOUNT_COLAB_REST_REAUTH_REQUIRED" for c in rejects):
            raise account_error("ACCOUNT_COLAB_REST_REAUTH_REQUIRED")
        if any(c == "OAUTH_CLIENT_MISCONFIGURED" for c in rejects):
            raise account_error("OAUTH_CLIENT_MISCONFIGURED")
        if rejects and all(c == CLI_REQUIRED for c in rejects):
            raise error(CLI_REQUIRED)
        raise account_error("ACCOUNT_COLAB_REST_NOT_CONNECTED")

    verify_ssh_admission(
        repo,
        owner,
        account=account,
        candidates=rest_candidates,
        credentials=credentials,
        storage_ready=storage_ready,
        verified_accounts=verified_accounts,
        allocation_channel="colab_rest",
    )

    # Quota preflight across REST-eligible candidates
    base_store = colab_rest_quota._base_store(repo)
    if not colab_rest_quota._has_sql_store(base_store):
        return rest_candidates, None

    now_f = time.time()
    rest_cfg = colab_rest_quota.rest_allocation_retry_settings(base_store, owner)
    with base_store.db_lock(), base_store.Session() as session:
        rows = colab_rest_quota.load_owner_window_rows_in_tx(session, owner, now=now_f)

    ready_any = False
    short_waits: list[dict] = []
    long_blocks: list[dict] = []
    for cand in rest_candidates:
        aid = str(cand.get("account_id") or cand["id"])
        sub, proj_key = identities[aid]
        q = colab_rest_quota.evaluate_subject_quota_from_rows(
            rows, google_sub=sub, gcp_project_key=proj_key, cfg=rest_cfg, now=now_f
        )
        if q["can_send_now"]:
            ready_any = True
        elif q["is_long_block"]:
            long_blocks.append(q)
        else:
            short_waits.append(q)

    if ready_any:
        return rest_candidates, None

    if short_waits:
        earliest_short = min(
            (float(q["next_ready_at"]) for q in short_waits if q.get("next_ready_at") is not None),
            default=None,
        )
        all_rate_limited = all(
            q.get("block_reason") in {"rate_limited_user", "rate_limited_project"} for q in short_waits
        )
        if not rest_cfg["enabled"] and all_rate_limited:
            raise APIError(
                colab_rest_quota.ERR_RATE_LIMITED,
                "候选账号官方 REST API 正处于上游 429 冷却中，请稍后再试或开启 REST 自动排队抢卡",
                409,
                detail={"earliest_recovery_at": round(earliest_short, 1) if earliest_short is not None else None},
            )
        return rest_candidates, earliest_short

    if long_blocks:
        earliest_long = min(
            (float(q["next_ready_at"]) for q in long_blocks if q.get("next_ready_at") is not None),
            default=None,
        )
        has_local = any(q.get("block_reason") in {"quota_4h_exhausted", "quota_24h_exhausted"} for q in long_blocks)
        has_rl = any(q.get("block_reason") in {"rate_limited_user", "rate_limited_project"} for q in long_blocks)
        err_code = colab_rest_quota.ERR_RATE_LIMITED if (has_rl and not has_local) else colab_rest_quota.ERR_QUOTA_EXHAUSTED
        msg = (
            "所有候选 REST 账号均处于上游 429 长冷却保护中，暂不可启动"
            if err_code == colab_rest_quota.ERR_RATE_LIMITED
            else "所有候选 REST 账号已耗尽本地 4h/24h 硬配额上限，暂不可启动"
        )
        raise APIError(
            err_code,
            msg,
            409,
            detail={"earliest_recovery_at": round(earliest_long, 1) if earliest_long is not None else None},
        )
    return rest_candidates, None


def check_adopted_standby_bindings(
    repo,
    owner: str,
    standby_retry_instance: dict,
    *,
    account: str | None,
    mode: str,
) -> str:
    """Verify pinned Drive account and connection mode have not drifted on an externally adopted standby."""
    from .account_health import require_drive_account

    pinned_drive = standby_retry_instance.get("native_drive_account_id")
    if not pinned_drive or pinned_drive != require_drive_account(repo, owner, account):
        raise APIError("INSTANCE_CONFLICT", "待命实例的 Drive 绑定已变更，请恢复原绑定或停止实例", 409)
    if mode != standby_retry_instance.get("native_connection_mode"):
        raise APIError("INSTANCE_CONFLICT", "待命实例的连接方式已变更，请恢复原配置或停止实例", 409)
    return pinned_drive


def check_encryption_and_migration_guards(
    repo,
    owner: str,
    *,
    candidates: list[dict],
    account: str | None,
    is_adopted_standby: bool,
    pinned_drive: str | None,
    val_mig_job_id: str | None,
) -> list[dict]:
    """Run Drive client-side encryption preflight and cross-account migration admission guards."""
    from .accounts import AccountService
    from .drive_encryption_session import check_native_admission_encryption_preflight

    acct_svc = AccountService(repo, owner)
    drive_account_ids_for_enc: list[str] = []
    if is_adopted_standby and pinned_drive:
        drive_account_ids_for_enc.append(pinned_drive)
    else:
        for cand in candidates:
            cid = cand.get("account_id") or cand["id"]
            resolved_d = acct_svc.resolve_drive_account_id(cid) or cid
            if resolved_d:
                drive_account_ids_for_enc.append(resolved_d)
        if not drive_account_ids_for_enc and account:
            resolved_d = acct_svc.resolve_drive_account_id(account) or account
            if resolved_d:
                drive_account_ids_for_enc.append(resolved_d)

    filtered = check_native_admission_encryption_preflight(
        repo,
        owner,
        drive_account_ids=drive_account_ids_for_enc,
        compute_candidates=candidates,
        explicit_account_id=account,
        is_adopted_standby=is_adopted_standby,
    )
    if val_mig_job_id is not None and not isinstance(val_mig_job_id, str):
        raise APIError("NATIVE_INPUT", "migration_validation_job_id 必须为字符串", 422)

    if hasattr(repo, "store"):
        from .drive_account_migration import (
            assert_native_session_allowed_under_migration,
            get_active_migration_guard,
        )

        mig_guard = get_active_migration_guard(repo.store, owner)
        if val_mig_job_id is not None and (
            not mig_guard
            or mig_guard.get("guard_phase") != "validating"
            or not val_mig_job_id.strip()
            or val_mig_job_id.strip() != mig_guard.get("job_id")
        ):
            raise APIError("ACCOUNT_MIGRATION_VALIDATION_MISMATCH", "该作业不在验收阶段，请重新打开迁移向导", 409)
        if mig_guard is not None and mig_guard.get("guard_phase") != "paused":
            if (
                mig_guard.get("guard_phase") == "validating"
                and isinstance(val_mig_job_id, str)
                and val_mig_job_id.strip() == str(mig_guard.get("job_id"))
            ):
                target_acct = str(mig_guard.get("target_account_id") or "")
                filtered_cands = []
                for cand in filtered:
                    cid = cand.get("account_id") or cand["id"]
                    resolved_d = pinned_drive if is_adopted_standby else (acct_svc.resolve_drive_account_id(cid) or cid)
                    if resolved_d == target_acct:
                        filtered_cands.append(cand)
                if not filtered_cands:
                    assert_native_session_allowed_under_migration(
                        repo.store,
                        owner,
                        drive_account_ids=drive_account_ids_for_enc,
                        validation_job_id=val_mig_job_id,
                    )
                filtered = filtered_cands
                assert_native_session_allowed_under_migration(
                    repo.store,
                    owner,
                    drive_account_ids=[target_acct],
                    validation_job_id=val_mig_job_id,
                )
            else:
                assert_native_session_allowed_under_migration(
                    repo.store,
                    owner,
                    drive_account_ids=drive_account_ids_for_enc,
                    validation_job_id=val_mig_job_id,
                )
    return filtered


def normalize_native_spec(raw_spec: Any) -> tuple[Any, Any]:
    """Return ``(canonical_spec_key, normalized_spec)`` for native admission."""
    from .specs import spec_key

    try:
        canonical_spec_key = spec_key(raw_spec)
        return canonical_spec_key, {"key": canonical_spec_key}
    except ValueError:
        canonical_spec_key = raw_spec.get("key", raw_spec) if isinstance(raw_spec, dict) else raw_spec
        return canonical_spec_key, raw_spec
