#!/usr/bin/env python3
"""Build and verify the read-only SQLite prompt library index.

Usage:
    python scripts/build_prompt_index.py
    python scripts/build_prompt_index.py --csv api/app/prompt_data/danbooru_tags_full_zh.csv \
        --builtin api/app/prompt_data/builtin_prompt_zh.json \
        --output api/app/prompt_data/prompt_index.sqlite
    python scripts/build_prompt_index.py --verify-only --output api/app/prompt_data/prompt_index.sqlite
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _SCRIPT_DIR.parent
_API_APP_DIR = _REPO_ROOT / "api" / "app"

# Support both repo-root execution and minimal Docker build stage execution.
for _candidate in (_SCRIPT_DIR, _API_APP_DIR):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from prompt_index_builder import build_prompt_index, verify_prompt_index  # noqa: E402


def _default_data_dir() -> Path:
    repo_data = _REPO_ROOT / "api" / "app" / "prompt_data"
    if repo_data.is_dir():
        return repo_data
    return _SCRIPT_DIR / "prompt_data"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    data_dir = _default_data_dir()
    parser = argparse.ArgumentParser(description="Build and verify read-only SQLite prompt library index.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=data_dir / "danbooru_tags_full_zh.csv",
        help="Path to danbooru_tags_full_zh.csv",
    )
    parser.add_argument(
        "--builtin",
        type=Path,
        default=data_dir / "builtin_prompt_zh.json",
        help="Path to builtin_prompt_zh.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=data_dir / "prompt_index.sqlite",
        help="Output SQLite index path",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing SQLite index instead of rebuilding it",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.verify_only:
            result = verify_prompt_index(
                args.output,
                args.csv,
                args.builtin,
                verify_full_mapping=True,
                verify_queries=True,
            )
        else:
            result = build_prompt_index(
                args.csv,
                args.builtin,
                args.output,
                verify_full_mapping=True,
                verify_queries=True,
                require_sources=True,
            )
    except Exception as exc:
        print(f"ERROR: prompt index build/verify failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
