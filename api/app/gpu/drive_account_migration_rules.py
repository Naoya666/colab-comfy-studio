"""Dependency-free input rules for Drive account migration."""

from typing import Any


def parse_nonnegative_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        parsed = int(val)
        return parsed if parsed >= 0 else None
    except (TypeError, ValueError):
        return None
