#!/usr/bin/env python3
"""Reproducible builder for the frontend Danbooru English-to-Chinese tag dictionary.

Inputs:
- Pinned WD14 v3 ``selected_tags.csv`` (10,861 tags; SHA-256 verified)
- Pinned MIT-licensed ``amenorira/danbooru-tags-data-zh`` CSVs (commit & SHA-256 verified)

Output:
- Deterministic sorted JSON at ``web/src/data/danbooru-tags-zh.json``
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import sys
import urllib.request
from pathlib import Path

SELECTED_TAGS_URL = (
    "https://huggingface.co/SmilingWolf/wd-swinv2-tagger-v3/resolve/"
    "627aef95638667ddcaa3ac8ae625e88ea5b02f51/selected_tags.csv"
)
SELECTED_TAGS_SHA256 = "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"

UPSTREAM_REPO = "amenorira/danbooru-tags-data-zh"
UPSTREAM_COMMIT = "f0d42acfb101688977439f81ecd9f84dc4c253f4"
UPSTREAM_LICENSE = "MIT"
GENERAL_CSV_URL = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/tags/general.csv"
GENERAL_CSV_SHA256 = "276b729393ba0dc14ab76ca5e3d79e68bfb5b4eebc524457356159beecd9474e"
CHARACTER_CSV_URL = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_COMMIT}/tags/character.csv"
CHARACTER_CSV_SHA256 = "bf6dce546210f9ed3f46c3875d5532d2ecdca412de616cc172c4445b0cf8499c"

MIN_TOP2000_COVERAGE = 0.90
MAX_GZIP_BYTES = 180 * 1024

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]+")
_ESCAPED_PAREN_RE = re.compile(r"\\([()])")
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_danbooru_key(tag: str) -> str:
    cleaned = _ESCAPED_PAREN_RE.sub(r"\1", tag.strip().lower())
    return _WHITESPACE_RE.sub("_", cleaned)


def clean_zh_value(raw: str) -> str:
    text = _CONTROL_RE.sub(" ", raw or "")
    text = _WHITESPACE_RE.sub(" ", text).strip()
    if len(text) > 64:
        text = text[:64].rstrip()
    return text


def _load_bytes(path: Path | None, url: str, expected_sha256: str, *, verify: bool = True) -> bytes:
    if path is not None:
        data = path.read_bytes()
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "colab-comfy-studio-dict-builder/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = resp.read()
    actual = hashlib.sha256(data).hexdigest()
    if verify and actual != expected_sha256:
        raise RuntimeError(f"SHA-256 mismatch for {path or url}: expected {expected_sha256}, got {actual}")
    return data


def build_dictionary(
    selected_bytes: bytes,
    general_bytes: bytes,
    character_bytes: bytes,
) -> tuple[dict[str, str], dict[str, object]]:
    zh_general: dict[str, str] = {}
    zh_character: dict[str, str] = {}

    for row in csv.DictReader(io.StringIO(general_bytes.decode("utf-8-sig"))):
        key = normalize_danbooru_key(row.get("tag") or "")
        zh = clean_zh_value(row.get("zh") or "")
        if key and zh and key not in zh_general:
            zh_general[key] = zh

    for row in csv.DictReader(io.StringIO(character_bytes.decode("utf-8-sig"))):
        key = normalize_danbooru_key(row.get("tag") or "")
        zh = clean_zh_value(row.get("zh") or "")
        if key and zh and key not in zh_character:
            zh_character[key] = zh

    selected_rows = list(csv.DictReader(io.StringIO(selected_bytes.decode("utf-8-sig"))))
    general_rows = [r for r in selected_rows if str(r.get("category")) == "0"]
    character_rows = [r for r in selected_rows if str(r.get("category")) == "4"]
    target_rows = general_rows + character_rows

    output: dict[str, str] = {}
    for row in general_rows:
        key = normalize_danbooru_key(row.get("name") or "")
        zh = zh_general.get(key) or zh_character.get(key)
        if key and zh:
            output[key] = zh
    for row in character_rows:
        key = normalize_danbooru_key(row.get("name") or "")
        zh = zh_character.get(key) or zh_general.get(key)
        if key and zh:
            output[key] = zh

    top2000_general = sorted(general_rows, key=lambda r: int(r.get("count") or 0), reverse=True)[:2000]
    top2000_hits = sum(1 for r in top2000_general if normalize_danbooru_key(r["name"]) in output)
    general_hits = sum(1 for r in general_rows if normalize_danbooru_key(r["name"]) in output)
    character_hits = sum(1 for r in character_rows if normalize_danbooru_key(r["name"]) in output)

    sorted_output = dict(sorted(output.items()))
    raw_bytes = json.dumps(sorted_output, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    gzip_bytes = len(gzip.compress(raw_bytes, compresslevel=9))

    stats = {
        "total_selected_cat0_4": len(target_rows),
        "total_matched": len(sorted_output),
        "overall_coverage": len(sorted_output) / max(1, len(target_rows)),
        "general_total": len(general_rows),
        "general_matched": general_hits,
        "general_coverage": general_hits / max(1, len(general_rows)),
        "top2000_general_total": len(top2000_general),
        "top2000_general_matched": top2000_hits,
        "top2000_general_coverage": top2000_hits / max(1, len(top2000_general)),
        "character_total": len(character_rows),
        "character_matched": character_hits,
        "character_coverage": character_hits / max(1, len(character_rows)),
        "json_bytes": len(raw_bytes),
        "gzip_bytes": gzip_bytes,
    }
    return sorted_output, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Danbooru Chinese tag dictionary JSON")
    parser.add_argument("--selected-tags", type=Path, default=None, help="Local path to selected_tags.csv")
    parser.add_argument("--general-csv", type=Path, default=None, help="Local path to general.csv")
    parser.add_argument("--character-csv", type=Path, default=None, help="Local path to character.csv")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 verification for custom local inputs")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "web" / "src" / "data" / "danbooru-tags-zh.json",
        help="Destination JSON path",
    )
    args = parser.parse_args(argv)

    verify = not args.no_verify
    selected_bytes = _load_bytes(args.selected_tags, SELECTED_TAGS_URL, SELECTED_TAGS_SHA256, verify=verify)
    general_bytes = _load_bytes(args.general_csv, GENERAL_CSV_URL, GENERAL_CSV_SHA256, verify=verify)
    character_bytes = _load_bytes(args.character_csv, CHARACTER_CSV_URL, CHARACTER_CSV_SHA256, verify=verify)

    dictionary, stats = build_dictionary(selected_bytes, general_bytes, character_bytes)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(dictionary, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    args.output.write_text(serialized, encoding="utf-8")

    print(f"Wrote {args.output}")
    print(f"  Upstream: {UPSTREAM_REPO}@{UPSTREAM_COMMIT} ({UPSTREAM_LICENSE})")
    print(
        f"  Overall (cat 0+4): {stats['total_matched']}/{stats['total_selected_cat0_4']} "
        f"({stats['overall_coverage'] * 100:.2f}%)"
    )
    print(
        f"  General (cat 0):   {stats['general_matched']}/{stats['general_total']} "
        f"({stats['general_coverage'] * 100:.2f}%)"
    )
    print(
        f"  Top 2000 General:  {stats['top2000_general_matched']}/{stats['top2000_general_total']} "
        f"({stats['top2000_general_coverage'] * 100:.2f}%)"
    )
    print(
        f"  Character (cat 4): {stats['character_matched']}/{stats['character_total']} "
        f"({stats['character_coverage'] * 100:.2f}%)"
    )
    print(f"  Size: {stats['json_bytes']:,} B raw, {stats['gzip_bytes']:,} B ({stats['gzip_bytes'] / 1024:.1f} KB) gzip")

    if stats["top2000_general_coverage"] < MIN_TOP2000_COVERAGE:
        print(
            f"ERROR: Top 2000 general coverage {stats['top2000_general_coverage'] * 100:.2f}% "
            f"< {MIN_TOP2000_COVERAGE * 100:.0f}%",
            file=sys.stderr,
        )
        return 1
    if stats["gzip_bytes"] > MAX_GZIP_BYTES:
        print(
            f"ERROR: gzip size {stats['gzip_bytes']} B exceeds limit {MAX_GZIP_BYTES} B",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
