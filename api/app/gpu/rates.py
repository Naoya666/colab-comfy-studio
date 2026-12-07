"""Realistic CU estimates: per-accelerator hourly rate x expected minutes.

Hourly rate priority:
1. Live provider rate (`live_rate_hourly`, when exclusively running one instance)
2. Historical dynamic rate (median of up to 5 recent closed exclusive sessions >= 5 min
   within the last 30 days; if none in 30 days, falls back to older historical sessions
   while marking `stale_window=True`)
3. Static reference rate (`HOURLY` / `HIGHMEM_HOURLY`)
4. Configured fallback rate (`fallback_rate` / `GPU_UNIT_RATE`)

Expected minutes come from the median of the last completed runs of the same workflow and mode,
each scaled back to the default frames x pixels, else the manifest's typical_minutes, else the cap.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from collections.abc import Mapping
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import select, text
from sqlalchemy.exc import IntegrityError, OperationalError

from app.config import settings
from app.db import SettingRow, utcnow

HOURLY = {
    "L4": 1.64,
    "T4": 1.15,
    "A100": 5.37,
    "G4": 8.8,
    "H100": 14.5,
    "NONE": 0.07,
}
T4_HIGHMEM = 1.2
A100_HIGHMEM = 6.8
HIGHMEM_HOURLY = {
    "T4": T4_HIGHMEM,
    "A100": A100_HIGHMEM,
}

# Accelerators whose Colab shape is always normalized to SHAPE_STANDARD (matches specs.py / colab.py).
_HIGH_MEM_ONLY_ACCELERATORS = frozenset({"L4", "G4", "H100", "V5E1", "V6E1"})

DYNAMIC_RATE_SETTING_PREFIX = "dynamic-gpu-rates:"
DYNAMIC_RATE_CACHE_VERSION = 3
DYNAMIC_RATE_WINDOW_DAYS = 30
DYNAMIC_RATE_MAX_SAMPLES = 5
DYNAMIC_RATE_MIN_DURATION_MINUTES = 5.0
DYNAMIC_RATE_PREFERRED_MIN_DURATION_MINUTES = 15.0
DYNAMIC_RATE_MIN_HOURLY = 0.01
DYNAMIC_RATE_MAX_HOURLY = 200.0
DYNAMIC_RATE_LIVE_RATIO_MIN = 0.5
DYNAMIC_RATE_LIVE_RATIO_MAX = 1.5
DYNAMIC_RATE_ESTIMATED_RATIO_MIN = 0.4
DYNAMIC_RATE_ESTIMATED_RATIO_MAX = 1.8
DYNAMIC_RATE_OUTLIER_RATIO_MIN = 0.5
DYNAMIC_RATE_OUTLIER_RATIO_MAX = 1.8
DYNAMIC_RATE_OUTLIER_POOL_SIZE = 10
DYNAMIC_RATE_CACHE_TTL_SECONDS = 3600.0

CPU_SPEC_KEY = {"variant": "VARIANT_CPU", "accelerator": "NONE", "shape": "SHAPE_STANDARD"}


def _base_store(repo_or_store):
    if repo_or_store is None:
        return None
    return repo_or_store.store if hasattr(repo_or_store, "store") else repo_or_store


def _dynamic_rate_setting_key(owner_id: str) -> str:
    return f"{DYNAMIC_RATE_SETTING_PREFIX}{owner_id}"


def normalize_rate_spec(spec_key: dict | str | None) -> tuple[str | None, dict[str, str] | None]:
    """Normalize any spec dict/string into `(spec_id, canonical_spec_key)`."""
    if spec_key is None:
        return None, None
    accel = ""
    shape_raw = ""
    variant = ""
    if isinstance(spec_key, str):
        raw = spec_key.strip().upper()
        if not raw:
            return None, None
        if ":" in raw:
            parts = raw.split(":", 1)
            accel, shape_raw = parts[0].strip(), parts[1].strip()
        elif "HIGHMEM" in raw:
            accel = raw.replace("SHAPE_HIGHMEM", "").replace("HIGHMEM", "").strip(" -_·:")
            shape_raw = "SHAPE_HIGHMEM"
        else:
            accel = raw
            shape_raw = "SHAPE_STANDARD"
    elif isinstance(spec_key, Mapping):
        key = spec_key
        if isinstance(key.get("key"), Mapping):
            key = key["key"]
        accel = str(key.get("accelerator") or "").strip().upper()
        variant = str(key.get("variant") or "").strip().upper()
        shape_raw = str(key.get("shape") or "").strip().upper()
    else:
        return None, None

    if accel in {"CPU", "NONE"} or (not accel and variant in {"CPU", "VARIANT_CPU"}):
        return "NONE:SHAPE_STANDARD", dict(CPU_SPEC_KEY)
    if not accel or accel == "未知规格":
        return None, None

    shape = "SHAPE_HIGHMEM" if "HIGHMEM" in shape_raw else "SHAPE_STANDARD"
    if accel in _HIGH_MEM_ONLY_ACCELERATORS:
        shape = "SHAPE_STANDARD"
    if variant not in {"VARIANT_GPU", "VARIANT_TPU", "VARIANT_CPU"}:
        variant = "VARIANT_TPU" if accel.startswith("V") and accel[1:2].isdigit() else "VARIANT_GPU"
    canonical = {"variant": variant, "accelerator": accel, "shape": shape}
    return f"{accel}:{shape}", canonical


def rate_spec_id(spec_key: dict | str | None) -> str | None:
    return normalize_rate_spec(spec_key)[0]


def rate_spec_label(spec_id: str | None) -> str:
    if not spec_id:
        return "未知规格"
    accel, _, shape = spec_id.partition(":")
    if accel in {"NONE", "CPU"}:
        return "CPU"
    if accel in _HIGH_MEM_ONLY_ACCELERATORS:
        return f"{accel} · 标准内存"
    return f"{accel} · {'高内存' if shape == 'SHAPE_HIGHMEM' else '标准内存'}"


def static_reference_hourly(spec_key: dict | str | None) -> float | None:
    sid, canonical = normalize_rate_spec(spec_key)
    if not sid or not canonical:
        return None
    accel = canonical["accelerator"]
    shape = canonical["shape"]
    if shape == "SHAPE_HIGHMEM" and accel in HIGHMEM_HOURLY:
        return HIGHMEM_HOURLY[accel]
    if accel in HOURLY:
        return HOURLY[accel]
    return None


def _valid_positive(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) and num > 0 else None


def resolve_rate_info(
    spec_key: dict | str | None,
    *,
    live_rate_hourly: float | None = None,
    dynamic_rate_hourly: float | None = None,
    dynamic_rates: Mapping[str, Mapping[str, Any]] | None = None,
    fallback_rate: float | None = None,
) -> dict[str, Any]:
    """Resolve effective minute/hourly rate and full provenance metadata."""
    sid, _ = normalize_rate_spec(spec_key)
    static_ref = static_reference_hourly(spec_key)
    dyn_entry = (dynamic_rates.get(sid) if (sid and isinstance(dynamic_rates, Mapping)) else None) or None

    dyn_hourly = _valid_positive(dynamic_rate_hourly)
    if dyn_hourly is None and isinstance(dyn_entry, Mapping):
        dyn_hourly = _valid_positive(dyn_entry.get("rate_hourly"))

    live_hourly = _valid_positive(live_rate_hourly)
    sample_count = int(dyn_entry.get("sample_count") or 0) if isinstance(dyn_entry, Mapping) else (1 if dyn_hourly else 0)
    window_mode = dyn_entry.get("window_mode") if isinstance(dyn_entry, Mapping) else None
    stale_window = bool(dyn_entry.get("stale_window")) if isinstance(dyn_entry, Mapping) else False
    latest_ended_at = dyn_entry.get("latest_ended_at") if isinstance(dyn_entry, Mapping) else None
    latest_local_date = dyn_entry.get("latest_local_date") if isinstance(dyn_entry, Mapping) else None

    if live_hourly is not None:
        return {
            "spec_id": sid,
            "minute_rate": live_hourly / 60,
            "hourly_rate": round(live_hourly, 6),
            "rate_source": "live",
            "static_reference_rate_hourly": static_ref,
            "dynamic_rate_hourly": dyn_hourly,
            "sample_count": sample_count,
            "window_mode": window_mode,
            "stale_window": stale_window,
            "latest_ended_at": latest_ended_at,
            "latest_local_date": latest_local_date,
            "window_days": DYNAMIC_RATE_WINDOW_DAYS,
        }

    if dyn_hourly is not None:
        return {
            "spec_id": sid,
            "minute_rate": dyn_hourly / 60,
            "hourly_rate": round(dyn_hourly, 6),
            "rate_source": "dynamic",
            "static_reference_rate_hourly": static_ref,
            "dynamic_rate_hourly": dyn_hourly,
            "sample_count": sample_count,
            "window_mode": window_mode or "recent_30d",
            "stale_window": stale_window,
            "latest_ended_at": latest_ended_at,
            "latest_local_date": latest_local_date,
            "window_days": DYNAMIC_RATE_WINDOW_DAYS,
        }

    if static_ref is not None:
        return {
            "spec_id": sid,
            "minute_rate": static_ref / 60,
            "hourly_rate": round(static_ref, 6),
            "rate_source": "reference",
            "static_reference_rate_hourly": static_ref,
            "dynamic_rate_hourly": None,
            "sample_count": 0,
            "window_mode": None,
            "stale_window": False,
            "latest_ended_at": None,
            "latest_local_date": None,
            "window_days": DYNAMIC_RATE_WINDOW_DAYS,
        }

    configured = _valid_positive(fallback_rate if fallback_rate is not None else os.getenv("GPU_UNIT_RATE"))
    if configured is not None:
        return {
            "spec_id": sid,
            "minute_rate": configured,
            "hourly_rate": round(configured * 60, 6),
            "rate_source": "fallback",
            "static_reference_rate_hourly": None,
            "dynamic_rate_hourly": None,
            "sample_count": 0,
            "window_mode": None,
            "stale_window": False,
            "latest_ended_at": None,
            "latest_local_date": None,
            "window_days": DYNAMIC_RATE_WINDOW_DAYS,
        }

    return {
        "spec_id": sid,
        "minute_rate": None,
        "hourly_rate": None,
        "rate_source": None,
        "static_reference_rate_hourly": None,
        "dynamic_rate_hourly": None,
        "sample_count": 0,
        "window_mode": None,
        "stale_window": False,
        "latest_ended_at": None,
        "latest_local_date": None,
        "window_days": DYNAMIC_RATE_WINDOW_DAYS,
    }


def minute_rate(
    spec_key: dict | str | None,
    live_rate_hourly: float | None = None,
    fallback_rate: float | None = None,
    *,
    dynamic_rate_hourly: float | None = None,
    dynamic_rates: Mapping[str, Mapping[str, Any]] | None = None,
) -> float | None:
    return resolve_rate_info(
        spec_key,
        live_rate_hourly=live_rate_hourly,
        dynamic_rate_hourly=dynamic_rate_hourly,
        dynamic_rates=dynamic_rates,
        fallback_rate=fallback_rate,
    )["minute_rate"]


def _normalize_reset_after(raw: Any) -> dict[str, Any]:
    if not isinstance(raw, Mapping):
        return {"__all__": None, "by_spec": {}}
    all_ts = _valid_positive(raw.get("__all__"))
    by_spec: dict[str, float] = {}
    raw_by_spec = raw.get("by_spec")
    if isinstance(raw_by_spec, Mapping):
        for k, v in raw_by_spec.items():
            sid = rate_spec_id(str(k))
            if not sid:
                continue
            if v == 0 or v == 0.0:
                by_spec[sid] = 0.0
            else:
                num = _valid_positive(v)
                if num is not None:
                    by_spec[sid] = num
    return {"__all__": all_ts, "by_spec": by_spec}


def _effective_reset_cutoff(reset_after: Mapping[str, Any], spec_id: str) -> float:
    by_spec = reset_after.get("by_spec") or {}
    if spec_id in by_spec:
        return float(by_spec[spec_id] or 0.0)
    return float(reset_after.get("__all__") or 0.0)


def _has_active_reset(reset_after: Mapping[str, Any]) -> bool:
    if (reset_after.get("__all__") or 0.0) > 0.0:
        return True
    return any(float(v or 0.0) > 0.0 for v in (reset_after.get("by_spec") or {}).values())


def _epoch_to_local_date(ts: float) -> str:
    return datetime.fromtimestamp(ts, ZoneInfo(settings.studio_timezone)).date().isoformat()


def _filter_cross_sample_outliers(pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop isolated unverified spikes/dips relative to the recent pool median without blocking regime shifts."""
    ref_pool = pool[:DYNAMIC_RATE_OUTLIER_POOL_SIZE]
    if len(ref_pool) < 3:
        return pool
    pool_median = float(statistics.median([item["rate_hourly_exact"] for item in ref_pool]))
    if not (math.isfinite(pool_median) and pool_median > 0.0):
        return pool
    high_bound = pool_median * DYNAMIC_RATE_OUTLIER_RATIO_MAX
    low_bound = pool_median * DYNAMIC_RATE_OUTLIER_RATIO_MIN
    newest_two_high = len(ref_pool) >= 2 and all(item["rate_hourly_exact"] > high_bound for item in ref_pool[:2])
    newest_two_low = len(ref_pool) >= 2 and all(item["rate_hourly_exact"] < low_bound for item in ref_pool[:2])
    kept: list[dict[str, Any]] = []
    for item in pool:
        if item.get("live_verified"):
            kept.append(item)
            continue
        rate = item["rate_hourly_exact"]
        if rate > high_bound and not newest_two_high:
            continue
        if rate < low_bound and not newest_two_low:
            continue
        kept.append(item)
    return kept or pool


def _compute_dynamic_rates_payload(
    segment_rows: list[tuple[str | None, str | None, dict]],
    *,
    reset_after: Mapping[str, Any] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    ts = time.time() if now is None else float(now)
    normalized_reset = _normalize_reset_after(reset_after)
    window_cutoff = ts - DYNAMIC_RATE_WINDOW_DAYS * 86400.0
    grouped: dict[str, list[dict[str, Any]]] = {}
    canonical_keys: dict[str, dict[str, str]] = {}

    for instance_id, account_id, data in segment_rows:
        if not isinstance(data, Mapping) or not data.get("session_kind"):
            continue
        if (
            data.get("attribution") != "exclusive"
            or data.get("had_prorated")
            or data.get("has_balance_anomaly")
            or data.get("had_external_assignment")
            or data.get("exclude_from_dynamic_rate")
        ):
            continue
        actual_cu = _valid_positive(data.get("actual_cu"))
        duration_min = _valid_positive(
            data.get("duration_minutes") if data.get("duration_minutes") is not None else data.get("elapsed_minutes")
        )
        if actual_cu is None or duration_min is None or duration_min < DYNAMIC_RATE_MIN_DURATION_MINUTES:
            continue
        raw_spec = data.get("spec_key") or data.get("gpu_label")
        sid, canonical = normalize_rate_spec(raw_spec)
        if not sid or not canonical:
            continue
        started_at = _valid_positive(data.get("started_at"))
        ended_at = _valid_positive(data.get("ended_at"))
        if ended_at is None and started_at is not None:
            ended_at = started_at + duration_min * 60.0
        if ended_at is None:
            continue

        cutoff = _effective_reset_cutoff(normalized_reset, sid)
        if cutoff > 0.0 and ended_at <= cutoff:
            continue

        hourly_rate = actual_cu / (duration_min / 60.0)
        if not (math.isfinite(hourly_rate) and DYNAMIC_RATE_MIN_HOURLY <= hourly_rate <= DYNAMIC_RATE_MAX_HOURLY):
            continue

        live_avg = _valid_positive(data.get("live_rate_hourly_avg"))
        live_verified = False
        if live_avg is not None:
            live_ratio = hourly_rate / live_avg
            if not (DYNAMIC_RATE_LIVE_RATIO_MIN <= live_ratio <= DYNAMIC_RATE_LIVE_RATIO_MAX):
                continue
            live_verified = True
        else:
            est_cu = _valid_positive(data.get("estimated_cu"))
            unit_rate = _valid_positive(data.get("unit_rate"))
            static_ref = static_reference_hourly(canonical)
            est_hourly = (
                unit_rate * 60.0
                if unit_rate is not None
                else (est_cu / (duration_min / 60.0) if est_cu is not None else None)
            )
            is_non_static_estimate = (
                est_hourly is not None
                and (static_ref is None or abs(est_hourly - static_ref) > 1e-3)
            )
            if est_cu is not None and is_non_static_estimate:
                est_ratio = actual_cu / est_cu
                if not (DYNAMIC_RATE_ESTIMATED_RATIO_MIN <= est_ratio <= DYNAMIC_RATE_ESTIMATED_RATIO_MAX):
                    continue

        canonical_keys[sid] = canonical
        local_day = str(data.get("local_date") or _epoch_to_local_date(ended_at))
        grouped.setdefault(sid, []).append(
            {
                "instance_id": instance_id,
                "account_id": account_id,
                "session_kind": str(data.get("session_kind")),
                "local_date": local_day,
                "started_at": started_at,
                "ended_at": ended_at,
                "duration_minutes": round(duration_min, 2),
                "actual_cu": round(actual_cu, 6),
                "rate_hourly_exact": hourly_rate,
                "rate_hourly": round(hourly_rate, 4),
                "in_window": ended_at >= window_cutoff,
                "live_verified": live_verified,
            }
        )

    specs_map: dict[str, dict[str, Any]] = {}
    for sid, items in grouped.items():
        items.sort(key=lambda item: (item["ended_at"], item["started_at"] or 0.0, str(item["instance_id"] or "")), reverse=True)
        recent = [item for item in items if item["in_window"]]
        if recent:
            window_pool = recent
            window_mode = "recent_30d"
            stale_window = False
        else:
            window_pool = items
            window_mode = "historical_fallback"
            stale_window = True
        long_pool = [
            item for item in window_pool if item["duration_minutes"] >= DYNAMIC_RATE_PREFERRED_MIN_DURATION_MINUTES
        ]
        if long_pool:
            duration_pool = long_pool
            short_duration_fallback = False
        else:
            duration_pool = window_pool
            short_duration_fallback = True
        filtered_pool = _filter_cross_sample_outliers(duration_pool)
        selected = filtered_pool[:DYNAMIC_RATE_MAX_SAMPLES]
        median_hourly = round(float(statistics.median([item["rate_hourly_exact"] for item in selected])), 4)
        samples_clean = [
            {k: v for k, v in item.items() if k not in {"rate_hourly_exact", "live_verified"}}
            for item in selected
        ]
        specs_map[sid] = {
            "spec_id": sid,
            "spec_key": canonical_keys[sid],
            "rate_hourly": median_hourly,
            "sample_count": len(samples_clean),
            "window_mode": window_mode,
            "stale_window": stale_window,
            "short_duration_fallback": short_duration_fallback,
            "latest_ended_at": selected[0]["ended_at"],
            "latest_local_date": selected[0]["local_date"],
            "samples": samples_clean,
        }

    return {
        "version": DYNAMIC_RATE_CACHE_VERSION,
        "window_days": DYNAMIC_RATE_WINDOW_DAYS,
        "max_samples": DYNAMIC_RATE_MAX_SAMPLES,
        "min_duration_minutes": DYNAMIC_RATE_MIN_DURATION_MINUTES,
        "preferred_min_duration_minutes": DYNAMIC_RATE_PREFERRED_MIN_DURATION_MINUTES,
        "reset_after": normalized_reset,
        "computed_at": ts,
        "specs": specs_map,
    }


def _load_closed_segments_in_session(session, owner_id: str) -> list[tuple[str | None, str | None, dict]]:
    from .repository import GpuInstanceUsageSegmentRow

    rows = session.scalars(
        select(GpuInstanceUsageSegmentRow).where(
            GpuInstanceUsageSegmentRow.owner_id == owner_id,
            GpuInstanceUsageSegmentRow.state == "closed",
        )
    )
    return [(row.instance_id, row.account_id, row.data or {}) for row in rows]


def _read_setting_in_session(session, key: str) -> dict[str, Any]:
    row = session.get(SettingRow, key)
    return dict(row.data or {}) if row and isinstance(row.data, Mapping) else {}


def _write_setting_in_session(session, key: str, owner_id: str, value: dict[str, Any]) -> None:
    now_dt = utcnow()
    row = session.get(SettingRow, key)
    if row is not None:
        row.data = value
        row.updated_at = now_dt
        return
    bind = session.get_bind()
    dialect = getattr(getattr(bind, "dialect", None), "name", "")
    if dialect == "sqlite":
        from sqlalchemy.dialects.sqlite import insert as sqlite_insert

        stmt = sqlite_insert(SettingRow).values(
            id=key,
            owner_id=owner_id,
            project_id=None,
            state=None,
            version=0,
            data=value,
            created_at=now_dt,
            updated_at=now_dt,
        ).on_conflict_do_update(
            index_elements=[SettingRow.id],
            set_={"data": value, "updated_at": now_dt},
        )
        session.execute(stmt)
        return
    if dialect == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as pg_insert

        stmt = pg_insert(SettingRow).values(
            id=key,
            owner_id=owner_id,
            project_id=None,
            state=None,
            version=0,
            data=value,
            created_at=now_dt,
            updated_at=now_dt,
        ).on_conflict_do_update(
            index_elements=[SettingRow.id],
            set_={"data": value, "updated_at": now_dt},
        )
        session.execute(stmt)
        return
    row = SettingRow(id=key, owner_id=owner_id, data=value)
    session.add(row)


def _lock_rate_settings(session, owner_id: str) -> None:
    if session.get_bind().dialect.name == "postgresql":
        session.execute(
            text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
            {"key": _dynamic_rate_setting_key(owner_id)},
        )


def _run_rate_write_tx(base, owner_id, fn):
    for attempt in range(5):
        try:
            with base.db_lock(), base.Session.begin() as s:
                if hasattr(base, "begin_immediate"):
                    base.begin_immediate(s)
                _lock_rate_settings(s, owner_id)
                return fn(s)
        except IntegrityError:
            if attempt == 4:
                raise
        except OperationalError as exc:
            if "locked" not in str(exc).lower() or attempt == 4:
                raise
        time.sleep(0.02 * (attempt + 1))


def _cache_is_fresh(saved: Mapping[str, Any], now: float) -> bool:
    if not saved or saved.get("version") != DYNAMIC_RATE_CACHE_VERSION:
        return False
    computed_at = _valid_positive(saved.get("computed_at"))
    if computed_at is None:
        return False
    return (now - computed_at) < DYNAMIC_RATE_CACHE_TTL_SECONDS


def refresh_dynamic_rates_in_tx(
    session,
    owner_id: str,
    *,
    now: float | None = None,
    reset_after_override: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Recompute and persist the owner's dynamic GPU rate snapshot inside an active transaction."""
    if not owner_id:
        return _compute_dynamic_rates_payload([], now=now)
    _lock_rate_settings(session, owner_id)
    key = _dynamic_rate_setting_key(owner_id)
    if reset_after_override is not None:
        reset_after = reset_after_override
    else:
        existing = _read_setting_in_session(session, key)
        reset_after = existing.get("reset_after")
    segments = _load_closed_segments_in_session(session, owner_id)
    payload = _compute_dynamic_rates_payload(segments, reset_after=reset_after, now=now)
    _write_setting_in_session(session, key, owner_id, payload)
    return payload


def get_dynamic_rate_cache_in_session(
    session,
    owner_id: str,
    *,
    now: float | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    ts = time.time() if now is None else float(now)
    if not owner_id:
        return _compute_dynamic_rates_payload([], now=ts)
    key = _dynamic_rate_setting_key(owner_id)
    saved = _read_setting_in_session(session, key)
    if not force_refresh and _cache_is_fresh(saved, ts):
        return saved
    segments = _load_closed_segments_in_session(session, owner_id)
    return _compute_dynamic_rates_payload(segments, reset_after=saved.get("reset_after"), now=ts)


def dynamic_rate_map(
    repo_or_store,
    owner_id: str | None,
    *,
    session=None,
    now: float | None = None,
    force_refresh: bool = False,
) -> dict[str, dict[str, Any]]:
    """Read (and lazily backfill/refresh) the owner's `spec_id -> dynamic rate entry` map."""
    if not owner_id:
        return {}
    ts = time.time() if now is None else float(now)
    if session is not None:
        payload = get_dynamic_rate_cache_in_session(session, owner_id, now=ts, force_refresh=force_refresh)
        return dict(payload.get("specs") or {})
    base = _base_store(repo_or_store)
    if base is None or not hasattr(base, "db_lock") or not hasattr(base, "Session"):
        return {}
    key = _dynamic_rate_setting_key(owner_id)
    with base.db_lock(), base.Session() as s:
        saved = _read_setting_in_session(s, key)
        if not force_refresh and _cache_is_fresh(saved, ts):
            return dict(saved.get("specs") or {})
    try:
        payload = _run_rate_write_tx(base, owner_id, lambda s: refresh_dynamic_rates_in_tx(s, owner_id, now=ts))
        return dict(payload.get("specs") or {})
    except Exception:
        with base.db_lock(), base.Session() as s:
            payload = get_dynamic_rate_cache_in_session(s, owner_id, now=ts, force_refresh=True)
            return dict(payload.get("specs") or {})


def resolve_rate_info_for_owner(
    repo_or_store,
    owner_id: str | None,
    spec_key: dict | str | None,
    *,
    live_rate_hourly: float | None = None,
    fallback_rate: float | None = None,
    dynamic_rates: Mapping[str, Mapping[str, Any]] | None = None,
    session=None,
    now: float | None = None,
) -> dict[str, Any]:
    rates_map = dynamic_rates
    if rates_map is None and _valid_positive(live_rate_hourly) is None and owner_id:
        rates_map = dynamic_rate_map(repo_or_store, owner_id, session=session, now=now)
    return resolve_rate_info(
        spec_key,
        live_rate_hourly=live_rate_hourly,
        dynamic_rates=rates_map,
        fallback_rate=fallback_rate,
    )


def dynamic_rates_overview(
    repo_or_store,
    owner_id: str,
    *,
    now: float | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Build the full per-spec dynamic rate overview (including sample details) for ComputePage."""
    from .repository import GpuAccountRow
    from .specs import gpu_spec_order_settings

    ts = time.time() if now is None else float(now)
    base = _base_store(repo_or_store)
    account_labels: dict[str, str] = {}
    if base is not None and hasattr(base, "db_lock") and hasattr(base, "Session"):
        key = _dynamic_rate_setting_key(owner_id)
        payload: dict[str, Any] | None = None
        with base.db_lock(), base.Session() as s:
            saved = _read_setting_in_session(s, key)
            if not force_refresh and _cache_is_fresh(saved, ts):
                payload = saved
            for acct in s.scalars(select(GpuAccountRow).where(GpuAccountRow.owner_id == owner_id)):
                adata = acct.data or {}
                account_labels[acct.id] = (
                    (adata.get("alias") or "").strip()
                    or (adata.get("email") or "").strip()
                    or acct.id[:8]
                )
        if payload is None:
            try:
                payload = _run_rate_write_tx(
                    base,
                    owner_id,
                    lambda s: (
                        saved_in_tx
                        if (
                            not force_refresh
                            and _cache_is_fresh(saved_in_tx := _read_setting_in_session(s, key), ts)
                        )
                        else refresh_dynamic_rates_in_tx(s, owner_id, now=ts)
                    ),
                )
            except Exception:
                with base.db_lock(), base.Session() as s:
                    payload = get_dynamic_rate_cache_in_session(s, owner_id, now=ts, force_refresh=True)
    else:
        payload = _compute_dynamic_rates_payload([], now=ts)

    order_settings = gpu_spec_order_settings(base, owner_id) if base is not None else {"ordered_specs": [], "discovered_specs": []}
    ordered_ids: list[str] = []
    canonical_by_id: dict[str, dict[str, str]] = {}

    def register_spec(raw: Any) -> None:
        sid, canonical = normalize_rate_spec(raw)
        if sid and canonical and sid not in canonical_by_id:
            canonical_by_id[sid] = canonical
            ordered_ids.append(sid)

    for item in order_settings.get("ordered_specs") or []:
        register_spec(item)
    for item in order_settings.get("discovered_specs") or []:
        if isinstance(item, Mapping):
            register_spec(item.get("spec") or item)
    dyn_specs: dict[str, dict[str, Any]] = dict(payload.get("specs") or {})
    for sid, entry in dyn_specs.items():
        if sid != "NONE:SHAPE_STANDARD":
            register_spec(entry.get("spec_key") or sid)
    register_spec(CPU_SPEC_KEY)

    reset_after = _normalize_reset_after(payload.get("reset_after"))
    items: list[dict[str, Any]] = []
    for sid in ordered_ids:
        canonical = canonical_by_id[sid]
        dyn_entry = dyn_specs.get(sid)
        info = resolve_rate_info(canonical, dynamic_rates=dyn_specs)
        static_ref = info["static_reference_rate_hourly"]
        eff_rate = info["hourly_rate"]
        delta_ratio = (
            round((eff_rate - static_ref) / static_ref, 4)
            if (eff_rate is not None and static_ref is not None and static_ref > 0 and info["rate_source"] == "dynamic")
            else None
        )
        cutoff = _effective_reset_cutoff(reset_after, sid)
        raw_samples = list((dyn_entry or {}).get("samples") or [])
        enriched_samples = [
            {
                **sample,
                "account_alias": account_labels.get(str(sample.get("account_id") or "")) if sample.get("account_id") else None,
            }
            for sample in raw_samples
        ]
        items.append(
            {
                "spec_id": sid,
                "spec_key": canonical,
                "label": rate_spec_label(sid),
                "effective_rate_hourly": eff_rate,
                "rate_source": info["rate_source"],
                "dynamic_rate_hourly": info["dynamic_rate_hourly"],
                "static_reference_rate_hourly": static_ref,
                "delta_ratio": delta_ratio,
                "sample_count": info["sample_count"],
                "window_mode": info["window_mode"],
                "stale_window": info["stale_window"],
                "short_duration_fallback": bool((dyn_entry or {}).get("short_duration_fallback")),
                "latest_ended_at": info["latest_ended_at"],
                "latest_local_date": info["latest_local_date"],
                "reset_at": cutoff if cutoff > 0.0 else None,
                "samples": enriched_samples,
            }
        )

    return {
        "window_days": DYNAMIC_RATE_WINDOW_DAYS,
        "max_samples": DYNAMIC_RATE_MAX_SAMPLES,
        "min_duration_minutes": DYNAMIC_RATE_MIN_DURATION_MINUTES,
        "preferred_min_duration_minutes": DYNAMIC_RATE_PREFERRED_MIN_DURATION_MINUTES,
        "computed_at": payload.get("computed_at") or ts,
        "has_active_reset": _has_active_reset(reset_after),
        "specs": items,
    }


def reset_dynamic_rates(
    repo_or_store,
    owner_id: str,
    *,
    spec_id: str | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Reset one spec or all specs back to reference rate by advancing reset_after cutoff."""
    ts = time.time() if now is None else float(now)
    normalized_sid = None
    if spec_id is not None and str(spec_id).strip():
        normalized_sid = rate_spec_id(str(spec_id))
        if not normalized_sid:
            raise ValueError("无效的 GPU 规格标识")

    base = _base_store(repo_or_store)
    if base is not None and hasattr(base, "db_lock") and hasattr(base, "Session"):
        key = _dynamic_rate_setting_key(owner_id)

        def _do_reset(s):
            saved = _read_setting_in_session(s, key)
            reset_after = _normalize_reset_after(saved.get("reset_after"))
            if normalized_sid is None:
                reset_after = {"__all__": ts, "by_spec": {}}
            else:
                reset_after["by_spec"][normalized_sid] = ts
            return refresh_dynamic_rates_in_tx(s, owner_id, now=ts, reset_after_override=reset_after)

        _run_rate_write_tx(base, owner_id, _do_reset)
    return dynamic_rates_overview(repo_or_store, owner_id, now=ts)


def recalculate_dynamic_rates(
    repo_or_store,
    owner_id: str,
    *,
    spec_id: str | None = None,
    clear_reset: bool = True,
    now: float | None = None,
) -> dict[str, Any]:
    """Recalculate dynamic rates (optionally clearing reset cutoffs for one or all specs)."""
    ts = time.time() if now is None else float(now)
    normalized_sid = None
    if spec_id is not None and str(spec_id).strip():
        normalized_sid = rate_spec_id(str(spec_id))
        if not normalized_sid:
            raise ValueError("无效的 GPU 规格标识")

    base = _base_store(repo_or_store)
    if base is not None and hasattr(base, "db_lock") and hasattr(base, "Session"):
        key = _dynamic_rate_setting_key(owner_id)

        def _do_recalc(s):
            saved = _read_setting_in_session(s, key)
            reset_after = _normalize_reset_after(saved.get("reset_after"))
            if clear_reset:
                if normalized_sid is None:
                    reset_after = {"__all__": None, "by_spec": {}}
                else:
                    if (reset_after.get("__all__") or 0.0) > 0.0:
                        reset_after["by_spec"][normalized_sid] = 0.0
                    else:
                        reset_after["by_spec"].pop(normalized_sid, None)
            return refresh_dynamic_rates_in_tx(s, owner_id, now=ts, reset_after_override=reset_after)

        _run_rate_write_tx(base, owner_id, _do_recalc)
    return dynamic_rates_overview(repo_or_store, owner_id, now=ts)


def mode_param(manifest: dict) -> tuple[str, dict] | None:
    """The graph-variant choice (e.g. 快速/高质量), if the workflow has one."""
    params = manifest.get("parameters") or {}
    return next(((k, v) for k, v in params.items() if isinstance(v, dict) and "variants" in v), None)


def expected_minutes(
    repo, owner: str, workflow_key: str | None, manifest: dict, cap: float, prep: bool = False, mode: str | None = None,
    *, session=None,
) -> float:
    picked = mode_param(manifest)
    key = picked[0] if picked else None
    # Each run is normalised back to the default size (a 10 s sample must not make 5 s look dear).
    if session is not None:
        from .repository import GpuJobRow

        rows = session.scalars(select(GpuJobRow).where(
            GpuJobRow.owner_id == owner, GpuJobRow.state == "completed",
        ).order_by(GpuJobRow.created_at.desc()))
        completed_jobs = [repo._row(row) for row in rows]
    elif hasattr(repo, "list_by_states"):
        completed_jobs = repo.list_by_states("jobs", ("completed",), owner)
    else:
        completed_jobs = repo.list("jobs", owner)
    runs = [
        float(j["execution_seconds"]) / 60 / (1.0 if prep else length_factor(manifest, (j.get("snapshot") or {}).get("resolved_params") or {}))
        for j in sorted(completed_jobs, key=lambda j: j.get("execution_ended_at") or 0)
        if j.get("execution_seconds") and j.get("provider") == "colab"
        and j.get("state") == "completed"
        and bool(j.get("prep")) == prep
        and j.get("workflow_key") == workflow_key
        and (prep or key is None or ((j.get("snapshot") or {}).get("resolved_params") or {}).get(key) == mode)
    ][-5:]
    if runs:
        return statistics.median(runs)
    typical = manifest.get("prep_minutes") if prep else (picked[1].get("typical_minutes", {}).get(mode) if picked else manifest.get("typical_minutes"))
    return float(typical) if typical else float(cap)


def estimate(
    repo, owner: str, workflow_key: str | None, manifest: dict, spec_key: dict | None, cap: float,
    prep: bool = False, mode: str | None = None, fallback_rate: float | None = None,
    live_rate_hourly: float | None = None,
    dynamic_rates: Mapping[str, Mapping[str, Any]] | None = None,
    *, session=None,
) -> tuple[float | None, float | None]:
    """Returns (estimated CU, CU per minute)."""
    info = resolve_rate_info_for_owner(
        repo,
        owner,
        spec_key,
        live_rate_hourly=live_rate_hourly,
        fallback_rate=fallback_rate,
        dynamic_rates=dynamic_rates,
        session=session,
    )
    rate = info["minute_rate"]
    if rate is None:
        return None, None
    return round(expected_minutes(repo, owner, workflow_key, manifest, cap, prep, mode, session=session) * rate, 3), rate


SAMPLING_SHARE = 0.35  # sampling is ~1/3 of a 5 s H3 run; restore/start dominate the rest
LENGTH_EXPONENT = 1.7  # attention cost grows faster than linear with frames


def length_factor(manifest: dict, params: dict) -> float:
    """Work relative to the manifest defaults (frames x pixels); scales the sampling share of a run."""
    spec = manifest.get("parameters") or {}
    ratio = 1.0
    for keys in (("length",), ("width", "height")):
        defaults = [(spec.get(k) or {}).get("default") for k in keys]
        values = [params.get(k) for k in keys]
        if all(isinstance(v, int | float) and v > 0 for v in defaults + values):
            for d, v in zip(defaults, values):
                ratio *= v / d
    return (1 - SAMPLING_SHARE) + SAMPLING_SHARE * ratio ** LENGTH_EXPONENT
