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


def verify_live(repo, owner, account):
    from .account_admission import _require_colab_account
    from .account_health import require_drive_account

    _require_colab_account(repo, owner, account)

    if not cli_authorized(repo, owner, account):
        raise error(CLI_REQUIRED)
    require_drive_account(repo, owner, account)
    sampled = ccu.sample_and_record(repo, owner, account, "native_ssh_admission")
    reason = balance_reason(sampled)
    if reason:
        raise error(reason)
    return sampled["sampled_at"]


def recheck_live(repo, owner, account, sample_version):
    from .account_health import require_drive_account

    require_drive_account(repo, owner, account)
    if not cli_authorized(repo, owner, account):
        raise error(CLI_REQUIRED)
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
) -> dict:
    """Decide whether an existing running job / live lease can be reused or rejects start."""
    if api_key_id and source:
        source_account = source.get("account_id") or source.get("requested_account_id")
        if account is not None and source_account != account:
            raise APIError("NATIVE_ACTIVE", "正在启动的原生会话绑定了其他账号，请确认默认算力账号", 409)
        return source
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
) -> None:
    """Enforce SSH CLI authorization and live/cached CU balance checks during native admission."""
    if account is not None and verified_accounts is not None:
        if isinstance(verified_accounts.get(account), APIError):
            raise verified_accounts[account]
        if account in verified_accounts:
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
