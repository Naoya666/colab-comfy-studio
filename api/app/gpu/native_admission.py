"""Native SSH account eligibility and real-time CU admission."""

import math
import time

from app.common import APIError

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
