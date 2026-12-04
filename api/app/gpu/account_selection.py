"""Unified multi-account selection strategies and reserved alias validation."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from sqlalchemy import select

STRATEGY_SMART = "smart"
STRATEGY_ROUND_ROBIN = "round_robin"
STRATEGY_MAX_BALANCE = "max_balance"
STRATEGY_IDLE_FIRST = "idle_first"

VALID_STRATEGIES = frozenset(
    {
        STRATEGY_SMART,
        STRATEGY_ROUND_ROBIN,
        STRATEGY_MAX_BALANCE,
        STRATEGY_IDLE_FIRST,
    }
)

DEFAULT_GPU_STRATEGY = STRATEGY_SMART
DEFAULT_TRANSFER_STRATEGY = STRATEGY_IDLE_FIRST

RESERVED_ACCOUNT_ALIASES = frozenset(
    {
        "智能调度",
        "轮询",
        "余额最多",
        "空闲优先",
    }
)

RESERVED_ACCOUNT_ALIAS_LIST = ("智能调度", "轮询", "余额最多", "空闲优先")

_LIVE_INSTANCE_STATES = frozenset(
    {
        "requested",
        "allocating",
        "ready",
        "busy",
        "retained_idle",
        "transferring",
        "releasing",
        "unknown",
        "cleanup_pending",
        "quarantined",
    }
)


def is_reserved_account_alias(alias: str | None) -> bool:
    if not isinstance(alias, str):
        return False
    return alias.strip() in RESERVED_ACCOUNT_ALIASES


def normalize_strategy(
    value: Any,
    *,
    default: str = DEFAULT_GPU_STRATEGY,
    allow_none: bool = True,
) -> str:
    if value is None or value == "":
        if allow_none:
            return default
        raise ValueError("账号选择策略不能为空")
    if not isinstance(value, str):
        raise ValueError("账号选择策略必须为字符串")
    cleaned = value.strip()
    if not cleaned:
        if allow_none:
            return default
        raise ValueError("账号选择策略不能为空")
    if cleaned not in VALID_STRATEGIES:
        raise ValueError("不支持的账号选择策略")
    return cleaned


def extract_job_strategy(
    job: Mapping[str, Any] | None,
    *,
    default: str = DEFAULT_GPU_STRATEGY,
) -> str:
    if not isinstance(job, Mapping):
        return default
    policy = job.get("execution_policy") if isinstance(job.get("execution_policy"), Mapping) else {}
    raw = job.get("account_selection_strategy")
    if raw in (None, ""):
        raw = policy.get("account_selection_strategy")
    try:
        return normalize_strategy(raw, default=default)
    except ValueError:
        return default


def is_single_account_strategy(strategy: str | None) -> bool:
    return strategy == STRATEGY_MAX_BALANCE


def active_instance_counts_from_rows(
    instances: Sequence[Any],
    *,
    provider: str | None = "colab",
) -> dict[str, int]:
    """Count live non-deleted instances per account_id from ORM rows or dicts."""
    counts: dict[str, int] = {}
    for inst in instances:
        if isinstance(inst, Mapping):
            state = inst.get("state")
            data = inst
            aid = inst.get("account_id")
        else:
            state = getattr(inst, "state", None)
            data = getattr(inst, "data", None) or {}
            aid = getattr(inst, "account_id", None) or data.get("account_id")
        if state == "deleted" or state not in _LIVE_INSTANCE_STATES:
            continue
        if data.get("runtime_deleted") is True:
            continue
        if provider is not None:
            inst_provider = data.get("provider", provider)
            if inst_provider != provider:
                continue
        if isinstance(aid, str) and aid:
            counts[aid] = counts.get(aid, 0) + 1
    return counts


def active_instance_counts_in_tx(
    session,
    owner_id: str,
    *,
    provider: str | None = "colab",
) -> dict[str, int]:
    from .repository import GpuInstanceRow

    rows = session.scalars(
        select(GpuInstanceRow).where(
            GpuInstanceRow.owner_id == owner_id,
            GpuInstanceRow.state != "deleted",
        )
    ).all()
    return active_instance_counts_from_rows(rows, provider=provider)


def account_balances_in_tx(
    session,
    owner_id: str,
    account_ids: Sequence[str],
) -> dict[str, float | None]:
    """Return latest error-free CU balance per account, or None if unsampled/failed."""
    from .ccu import _snapshot_key, setting

    result: dict[str, float | None] = {}
    for aid in account_ids:
        snapshot = setting(session, _snapshot_key(owner_id, aid))
        raw_bal = snapshot.get("balance")
        if raw_bal is None or snapshot.get("error"):
            result[aid] = None
            continue
        try:
            result[aid] = float(raw_bal)
        except (TypeError, ValueError):
            result[aid] = None
    return result


def cursor_id(owner_id: str, project_id: str | None, scope: str = "") -> str:
    base = f"colab-gpu-allocation-cursor:{owner_id}:{project_id or ''}"
    if scope:
        base = f"{base}:{scope}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, base))


def _rotate_by_cursor(
    items: list[Any],
    *,
    session,
    cursor_model,
    owner_id: str,
    project_id: str | None,
    id_of: Callable[[Any], str],
    advance: bool,
    utcnow_fn: Callable[[], Any] | None = None,
    set_row_fn: Callable[..., Any] | None = None,
    scope: str = "",
) -> list[Any]:
    if len(items) <= 1 or cursor_model is None or session is None:
        return list(items)
    from app.db import utcnow as default_utcnow

    cid = cursor_id(owner_id, project_id, scope=scope)
    cursor = session.scalar(select(cursor_model).where(cursor_model.id == cid))
    if cursor is None:
        if not advance:
            return list(items)
        now = (utcnow_fn or default_utcnow)()
        cursor = cursor_model(
            id=cid,
            owner_id=owner_id,
            project_id=project_id,
            state="active",
            version=0,
            data={"next_index": 0},
            created_at=now,
            updated_at=now,
        )
        session.add(cursor)
        session.flush()
    data = dict(getattr(cursor, "data", None) or {})
    index = int(data.get("next_index", 0)) % len(items)
    rotated = items[index:] + items[:index]
    if advance:
        selected = rotated[0]
        data.update(next_index=(index + 1) % len(items), last_account_id=id_of(selected))
        if set_row_fn is not None:
            set_row_fn(cursor, data, state="active", session=session)
        else:
            cursor.data = data
            cursor.state = "active"
            cursor.version = int(cursor.version or 0) + 1
            cursor.updated_at = (utcnow_fn or default_utcnow)()
    return rotated


def order_accounts_in_tx(
    session,
    accounts: Sequence[Any],
    owner_id: str,
    project_id: str | None,
    *,
    strategy: str = DEFAULT_GPU_STRATEGY,
    provider: str | None = "colab",
    id_of: Callable[[Any], str] = lambda item: str(item),
    cursor_model=None,
    advance_cursor: bool = False,
    utcnow_fn: Callable[[], Any] | None = None,
    set_row_fn: Callable[..., Any] | None = None,
    active_counts: Mapping[str, int] | None = None,
    balances: Mapping[str, float | None] | None = None,
) -> list[Any]:
    """Order eligible accounts according to ``strategy``.

    - ``smart``: fewest active instances (idle first) -> valid balance -> highest balance -> round-robin tie-break.
    - ``round_robin``: valid-balance accounts preferred (matching legacy behavior) -> project cursor round-robin.
    - ``max_balance``: strictly returns the single highest-balance account (single-account semantics).
    - ``idle_first``: grouped by active instance count ascending (idle tier first), round-robin within tier.
    """
    items = sorted(list(accounts), key=id_of)
    if not items:
        return []

    norm = normalize_strategy(strategy, default=DEFAULT_GPU_STRATEGY)
    aids = [id_of(item) for item in items]

    if balances is None:
        bal_map = account_balances_in_tx(session, owner_id, aids) if session is not None else {aid: None for aid in aids}
    else:
        bal_map = {aid: balances.get(aid) for aid in aids}

    if norm == STRATEGY_MAX_BALANCE:
        ranked = sorted(
            items,
            key=lambda item: (
                0 if bal_map.get(id_of(item)) is not None else 1,
                -(bal_map[id_of(item)] if bal_map.get(id_of(item)) is not None else 0.0),
                id_of(item),
            ),
        )
        return [ranked[0]]

    if norm == STRATEGY_ROUND_ROBIN:
        preferred = [item for item in items if bal_map.get(id_of(item)) is not None]
        rest = [item for item in items if bal_map.get(id_of(item)) is None]
        primary = preferred if preferred else items
        rotated = _rotate_by_cursor(
            primary,
            session=session,
            cursor_model=cursor_model,
            owner_id=owner_id,
            project_id=project_id,
            id_of=id_of,
            advance=advance_cursor,
            utcnow_fn=utcnow_fn,
            set_row_fn=set_row_fn,
        )
        return rotated + (rest if preferred else [])

    counts = (
        dict(active_counts)
        if active_counts is not None
        else (active_instance_counts_in_tx(session, owner_id, provider=provider) if session is not None else {})
    )

    if norm == STRATEGY_IDLE_FIRST:
        tiers: dict[int, list[Any]] = {}
        for item in items:
            cnt = int(counts.get(id_of(item), 0))
            tiers.setdefault(cnt, []).append(item)
        ordered: list[Any] = []
        first_tier = True
        for cnt in sorted(tiers.keys()):
            group = tiers[cnt]
            if first_tier:
                group = _rotate_by_cursor(
                    group,
                    session=session,
                    cursor_model=cursor_model,
                    owner_id=owner_id,
                    project_id=project_id,
                    id_of=id_of,
                    advance=advance_cursor,
                    utcnow_fn=utcnow_fn,
                    set_row_fn=set_row_fn,
                    scope="idle_first",
                )
                first_tier = False
            ordered.extend(group)
        return ordered

    # STRATEGY_SMART: fewest active instances (0 = idle first), then valid balance, then balance DESC.
    # For ties in the top bucket (e.g., identical balance and active count), rotate via cursor so ties distribute fairly.
    def _smart_key(item: Any) -> tuple[int, int, float]:
        aid = id_of(item)
        cnt = int(counts.get(aid, 0))
        bal = bal_map.get(aid)
        return (cnt, 0 if bal is not None else 1, -(bal if bal is not None else 0.0))

    buckets: dict[tuple[int, int, float], list[Any]] = {}
    for item in items:
        buckets.setdefault(_smart_key(item), []).append(item)

    ordered = []
    first_bucket = True
    for key in sorted(buckets.keys()):
        group = buckets[key]
        if first_bucket and len(group) > 1:
            group = _rotate_by_cursor(
                group,
                session=session,
                cursor_model=cursor_model,
                owner_id=owner_id,
                project_id=project_id,
                id_of=id_of,
                advance=advance_cursor,
                utcnow_fn=utcnow_fn,
                set_row_fn=set_row_fn,
                scope="smart",
            )
        first_bucket = False
        ordered.extend(group)
    return ordered
