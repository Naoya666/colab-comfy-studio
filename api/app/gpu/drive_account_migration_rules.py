"""Dependency-free input rules and defaults for Drive account migration."""

from typing import Any

DEFAULT_PREVIEW_TTL_SECONDS = 900  # 15 minutes (§6.1)
DEFAULT_LEASE_TTL_SECONDS = 120


def parse_nonnegative_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = int(val)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None
