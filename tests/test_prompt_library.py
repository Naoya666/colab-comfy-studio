"""Tests for prompt dictionary, favorites, PoseWear, Danbooru helpers, Wildcards, and job expansion."""

from __future__ import annotations

import json
import logging
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from app import prompt_library as pl
from app.config import settings
from app.db import Store
from app.main import app
from app.prompt_index_builder import build_prompt_index
from app.prompt_library import (
    POSEWEAR_ALLOWED_HOSTS,
    PromptIndexUnavailableError,
    close_prompt_index_pool,
    expand_wildcards_in_text,
    lookup_tag_zh,
    lookup_zh_batch,
    resolve_proxy_url,
    save_wildcard_card,
    search_zh_to_en,
    suggest_tags,
    validate_proxy_image_url,
    write_cached_image,
)
from fastapi.testclient import TestClient

from tests.studio_auth import issue_test_studio_session


@pytest.fixture(scope="module")
def real_prompt_index_path(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("prompt_index") / "prompt_index.sqlite"
    build_prompt_index(
        pl.DANBOORU_CSV_PATH,
        pl.BUILTIN_ZH_PATH,
        out,
        verify_full_mapping=True,
        verify_queries=True,
    )
    return out


@pytest.fixture(autouse=True)
def _reset_prompt_index_pool():
    close_prompt_index_pool()
    yield
    close_prompt_index_pool()


def _client_and_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "session_secret", "test-prompt-lib-session-secret")
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    store = Store(f"sqlite:///{tmp_path / 'prompt_lib.db'}")
    app.state.store = store
    token = issue_test_studio_session(store, "owner", "admin")
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_suggest_and_translate_bilingual(tmp_path, monkeypatch, real_prompt_index_path):
    monkeypatch.setattr(settings, "prompt_library_backend", "sqlite")
    monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(real_prompt_index_path))
    client, headers, store = _client_and_headers(tmp_path, monkeypatch)
    try:
        r = client.post("/api/prompt-library/suggest", json={"keyword": "1gir", "limit": 10}, headers=headers)
        assert r.status_code == 200
        items = r.json()["data"]["items"]
        assert any(it["tag"] == "1girl" for it in items)

        # Chinese query match
        r_zh = client.post("/api/prompt-library/suggest", json={"keyword": "女仆", "limit": 10}, headers=headers)
        assert r_zh.status_code == 200
        assert len(r_zh.json()["data"]["items"]) > 0

        # Artists-only filter (used by Anima @ autocomplete)
        r_art = client.post(
            "/api/prompt-library/suggest",
            json={"keyword": "cilor", "limit": 10, "artists_only": True},
            headers=headers,
        )
        assert r_art.status_code == 200
        art_items = r_art.json()["data"]["items"]
        assert len(art_items) > 0
        assert all(it["category"] == 1 for it in art_items)

        # Batch offline translate
        r_tr = client.post(
            "/api/prompt-library/translate",
            json={"tags": ["1girl", "long hair", "@ciloranko"]},
            headers=headers,
        )
        assert r_tr.status_code == 200
        tr = r_tr.json()["data"]["translations"]
        assert tr["1girl"]
        assert tr["long hair"]
    finally:
        store.engine.dispose()


def test_max_length_wildcard_card_round_trips():
    category = "L" * 80
    name = "C" * 80
    card = save_wildcard_card("owner", category, name, "sunrise")
    variants = f"{card['token']}, <{category}:{name}>"
    assert expand_wildcards_in_text("owner", variants)[0] == "sunrise, sunrise"


def test_favorites_and_meta_crud(tmp_path, monkeypatch):
    client, headers, store = _client_and_headers(tmp_path, monkeypatch)
    try:
        r_add = client.post(
            "/api/prompt-library/favorites",
            json={"text": "cinematic rim light", "category": "打光收藏", "zh": "电影轮廓光"},
            headers=headers,
        )
        assert r_add.status_code == 200
        assert any(it["text"] == "cinematic rim light" for it in r_add.json()["data"]["items"])

        r_meta = client.post(
            "/api/prompt-library/meta",
            json={"categories": ["打光收藏", "空分类"]},
            headers=headers,
        )
        assert r_meta.status_code == 200
        assert "空分类" in r_meta.json()["data"]["categories"]

        r_del_cat = client.post(
            "/api/prompt-library/favorites/delete-category",
            json={"category": "打光收藏"},
            headers=headers,
        )
        assert r_del_cat.status_code == 200
        assert not any(it["category"] == "打光收藏" for it in r_del_cat.json()["data"]["items"])
        assert "打光收藏" not in r_del_cat.json()["data"]["meta"]["categories"]
    finally:
        store.engine.dispose()


def test_posewear_meta_list_and_blindbox_draw(tmp_path, monkeypatch):
    client, headers, store = _client_and_headers(tmp_path, monkeypatch)
    try:
        r_meta = client.get("/api/prompt-library/posewear/meta", headers=headers)
        assert r_meta.status_code == 200
        catalogs = r_meta.json()["data"]["catalogs"]
        keys = {c["key"]: c for c in catalogs}
        assert len(catalogs) == 19
        assert keys["characters"]["booru_specific"] is True
        assert keys["danbooru_dict"]["booru_specific"] is True
        assert keys["poses"]["booru_specific"] is False
        assert keys["poses"]["total"] >= 200

        r_list = client.get(
            "/api/prompt-library/posewear/list?catalog=poses&adult=safe&page=1&limit=10",
            headers=headers,
        )
        assert r_list.status_code == 200
        data = r_list.json()["data"]
        assert len(data["items"]) > 0
        assert all(not it["adult"] for it in data["items"])
        assert data["items"][0]["prompt"]

        r_draw = client.get(
            "/api/prompt-library/posewear/draw?slots=character,poses,outfit,scenes,lights&char_mode=oc&outfit=costumes",
            headers=headers,
        )
        assert r_draw.status_code == 200
        slots = r_draw.json()["data"]["slots"]
        for k in ("character", "poses", "outfit", "scenes", "lights"):
            assert k in slots
            assert slots[k]["prompt"]
    finally:
        store.engine.dispose()


def test_proxy_resolution_and_image_cache_and_ssrf_guard(tmp_path, monkeypatch):
    monkeypatch.delenv("DANBOORU_PROXY_URL", raising=False)
    monkeypatch.delenv("POSEWEAR_PROXY_URL", raising=False)
    monkeypatch.delenv("PROMPT_LIBRARY_PROXY_URL", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    assert resolve_proxy_url("danbooru") is None

    monkeypatch.setenv("PROMPT_LIBRARY_PROXY_URL", "http://127.0.0.1:7890")
    assert resolve_proxy_url("danbooru") == "http://127.0.0.1:7890"
    assert resolve_proxy_url("posewear") == "http://127.0.0.1:7890"

    monkeypatch.setenv("POSEWEAR_PROXY_URL", "socks5://127.0.0.1:1080")
    assert resolve_proxy_url("posewear") == "socks5://127.0.0.1:1080"
    assert resolve_proxy_url("danbooru") == "http://127.0.0.1:7890"

    # SSRF allowlist rejects non-allowlisted hosts
    try:
        validate_proxy_image_url("https://example.com/a.png", POSEWEAR_ALLOWED_HOSTS)
        raise AssertionError("expected ValueError")
    except ValueError:
        pass

    # Cached image served offline without touching network
    client, headers, store = _client_and_headers(tmp_path, monkeypatch)
    sample_url = "https://pwimg.0vo.pro/p/t/full_single_P001_front.webp"
    write_cached_image("posewear", sample_url, b"WEBP_FAKE_BYTES", "image/webp")
    try:
        r_bad = client.get("/api/prompt-library/posewear/image?url=https://evil.example/x.png", headers=headers)
        assert r_bad.status_code == 400
        r_ok = client.get(f"/api/prompt-library/posewear/image?url={sample_url}", headers=headers)
        assert r_ok.status_code == 200
        assert r_ok.content == b"WEBP_FAKE_BYTES"
        assert r_ok.headers["content-type"].startswith("image/webp")
    finally:
        store.engine.dispose()


def test_wildcards_crud_expansion_and_batch_job_admission(tmp_path, monkeypatch):
    client, headers, store = _client_and_headers(tmp_path, monkeypatch)
    try:
        # 1. Create type & cards
        assert client.post("/api/prompt-library/wildcards/types", json={"type": "打光"}, headers=headers).status_code == 200
        assert client.post(
            "/api/prompt-library/wildcards/cards",
            json={"type": "打光", "name": "A黄昏", "tags": "golden hour, warm sunlight"},
            headers=headers,
        ).status_code == 200
        assert client.post(
            "/api/prompt-library/wildcards/cards",
            json={"type": "打光", "name": "B霓虹", "tags": "neon lights, rainy night"},
            headers=headers,
        ).status_code == 200

        # Upload & fetch cover
        r_cov = client.post(
            "/api/prompt-library/wildcards/打光/A黄昏/cover",
            files={"file": ("cover.png", b"\x89PNG\r\n\x1a\nFAKE", "image/png")},
            headers=headers,
        )
        assert r_cov.status_code == 200
        cover_url = r_cov.json()["data"]["cover_url"]
        r_get_cov = client.get(cover_url, headers=headers)
        assert r_get_cov.status_code == 200
        assert r_get_cov.content.startswith(b"\x89PNG")

        # 2. Preview does not advance sequential state; Lora tags stay untouched
        r_prev = client.post(
            "/api/prompt-library/wildcards/preview",
            json={"text": "<lora:test:0.8>, __打光/顺序__, <打光:A黄昏>"},
            headers=headers,
        )
        assert r_prev.status_code == 200
        expanded = r_prev.json()["data"]["expanded"]
        assert "<lora:test:0.8>" in expanded
        assert "golden hour, warm sunlight" in expanded

        # 3. Direct sequential expansion advances cleanly across calls
        t1, e1 = expand_wildcards_in_text("owner", "portrait, __打光/顺序__", advance_seq=True)
        t2, e2 = expand_wildcards_in_text("owner", "portrait, __打光/顺序__", advance_seq=True)
        assert t1 == "portrait, golden hour, warm sunlight"
        assert t2 == "portrait, neon lights, rainy night"
        assert len(e1) == 1 and len(e2) == 1
    finally:
        store.engine.dispose()


def test_wildcards_directory_isolation_and_underscore_tokens(tmp_path, monkeypatch):
    client, headers, store = _client_and_headers(tmp_path, monkeypatch)
    try:
        # Prepare another user's wildcard card and an outside .txt file
        other_card = settings.data_dir / "wildcards" / "other_user" / "Secret" / "leak.txt"
        other_card.parent.mkdir(parents=True, exist_ok=True)
        other_card.write_text("OTHER_USER_SECRET", encoding="utf-8")

        outside_txt = tmp_path / "outside_secret.txt"
        outside_txt.write_text("HOST_SECRET_CONTENT", encoding="utf-8")
        outside_no_ext = str(outside_txt)[:-4]

        # Create category and card containing single underscores
        assert client.post(
            "/api/prompt-library/wildcards/types",
            json={"type": "warm_light"},
            headers=headers,
        ).status_code == 200
        r_save = client.post(
            "/api/prompt-library/wildcards/cards",
            json={"type": "warm_light", "name": "morning_light", "tags": "soft morning sun"},
            headers=headers,
        )
        assert r_save.status_code == 200
        token = r_save.json()["data"]["card"]["token"]
        assert token == "__warm_light/morning_light__"

        # Auto-generated underscore token expands cleanly
        r_ok = client.post(
            "/api/prompt-library/wildcards/preview",
            json={"text": f"1girl, {token}, __morning_light__"},
            headers=headers,
        )
        assert r_ok.status_code == 200
        assert r_ok.json()["data"]["expanded"] == "1girl, soft morning sun, soft morning sun"

        # Delimiter-conflicting names are rejected on save
        for bad_name in ("bad__name", "_leading", "trailing_"):
            r_bad = client.post(
                "/api/prompt-library/wildcards/cards",
                json={"type": "warm_light", "name": bad_name, "tags": "x"},
                headers=headers,
            )
            assert r_bad.status_code == 400

        # Symlink inside user's category pointing outside must also be ignored
        owner_cat_dir = settings.data_dir / "wildcards" / "owner" / "warm_light"
        (owner_cat_dir / "sym_leak.txt").symlink_to(outside_txt)

        # Path traversal, cross-user traversal, absolute paths, and symlink must NOT expand
        probes = [
            "__warm_light/../../other_user/Secret/leak__",
            "<warm_light:../../other_user/Secret/leak>",
            f"<warm_light:{outside_no_ext}>",
            f"__warm_light/{outside_no_ext}__",
            "__warm_light/sym_leak__",
            "<warm_light:sym_leak>",
        ]
        for probe in probes:
            r_probe = client.post(
                "/api/prompt-library/wildcards/preview",
                json={"text": probe},
                headers=headers,
            )
            assert r_probe.status_code == 200
            expanded = r_probe.json()["data"]["expanded"]
            assert "OTHER_USER_SECRET" not in expanded
            assert "HOST_SECRET_CONTENT" not in expanded
            assert expanded == probe
    finally:
        store.engine.dispose()


def test_danbooru_quick_tags_db_persistence_and_owner_isolation(tmp_path, monkeypatch):
    client, headers, store = _client_and_headers(tmp_path, monkeypatch)
    try:
        # 1. Defaults when no DB record exists
        r_init = client.get("/api/prompt-library/danbooru/quick-tags", headers=headers)
        assert r_init.status_code == 200
        init_data = r_init.json()["data"]
        assert init_data["is_custom"] is False
        assert init_data["items"][0]["id"] == "builtin_hot"
        assert init_data["items"][0]["query"] == ""
        initial_count = len(init_data["items"])
        assert initial_count >= 5

        # 2. Add custom quick tag (with explicit label)
        r_add = client.post(
            "/api/prompt-library/danbooru/quick-tags",
            json={"label": "芙宁娜", "query": "furina_(genshin_impact)"},
            headers=headers,
        )
        assert r_add.status_code == 200
        add_data = r_add.json()["data"]
        assert add_data["is_custom"] is True
        assert len(add_data["items"]) == initial_count + 1
        furina = next(it for it in add_data["items"] if it["query"] == "furina_(genshin_impact)")
        assert furina["label"] == "芙宁娜"
        assert furina["builtin"] is False

        # 3. Updating same query (case-insensitive) updates label without duplicating
        r_upd = client.post(
            "/api/prompt-library/danbooru/quick-tags",
            json={"label": "水神芙宁娜", "query": "FURINA_(GENSHIN_IMPACT)"},
            headers=headers,
        )
        assert r_upd.status_code == 200
        upd_items = r_upd.json()["data"]["items"]
        assert len(upd_items) == initial_count + 1
        assert any(it["label"] == "水神芙宁娜" for it in upd_items)

        # 4. Empty label falls back to query; empty query rejected
        r_fallback = client.post(
            "/api/prompt-library/danbooru/quick-tags",
            json={"label": "", "query": "silver_hair   blue_eyes"},
            headers=headers,
        )
        assert r_fallback.status_code == 200
        assert any(it["label"] == "silver_hair blue_eyes" and it["query"] == "silver_hair blue_eyes" for it in r_fallback.json()["data"]["items"])

        r_empty = client.post(
            "/api/prompt-library/danbooru/quick-tags",
            json={"label": "空", "query": "   "},
            headers=headers,
        )
        assert r_empty.status_code == 400

        # 5. Re-reading from GET returns persisted DB items (multi-device sync)
        r_sync = client.get("/api/prompt-library/danbooru/quick-tags", headers=headers)
        assert r_sync.status_code == 200
        assert r_sync.json()["data"]["is_custom"] is True
        assert any(it["label"] == "水神芙宁娜" for it in r_sync.json()["data"]["items"])

        # 6. Another owner sees clean defaults (owner isolation)
        other_token = issue_test_studio_session(store, "other-user", "admin")
        r_other = client.get(
            "/api/prompt-library/danbooru/quick-tags",
            headers={"Authorization": f"Bearer {other_token}"},
        )
        assert r_other.status_code == 200
        assert r_other.json()["data"]["is_custom"] is False
        assert not any(it["label"] == "水神芙宁娜" for it in r_other.json()["data"]["items"])

        # 7. Deleting builtin_hot is rejected; deleting custom tag works
        r_del_hot = client.delete("/api/prompt-library/danbooru/quick-tags/builtin_hot", headers=headers)
        assert r_del_hot.status_code == 400

        r_del = client.delete(f"/api/prompt-library/danbooru/quick-tags/{furina['id']}", headers=headers)
        assert r_del.status_code == 200
        assert not any(it["id"] == furina["id"] for it in r_del.json()["data"]["items"])

        # 8. Reset restores defaults
        r_reset = client.post("/api/prompt-library/danbooru/quick-tags/reset", headers=headers)
        assert r_reset.status_code == 200
        reset_data = r_reset.json()["data"]
        assert reset_data["is_custom"] is False
        assert len(reset_data["items"]) == initial_count
    finally:
        store.engine.dispose()


def test_danbooru_quick_tags_concurrent_multiprocess_writes_preserve_both_tags(tmp_path):
    import subprocess
    import sys

    db_url = f"sqlite:///{tmp_path / 'concurrent_quick_tags.db'}"
    store = Store(db_url)
    store.engine.dispose()

    worker_code = (
        "import sys, time; "
        "from app.db import Store; "
        "from app.prompt_library import add_danbooru_quick_tag; "
        "db_url, owner, label, query, start_at = sys.argv[1:6]; "
        "store = Store(db_url); "
        "delay = float(start_at) - time.time(); "
        "time.sleep(max(0.0, delay)); "
        "add_danbooru_quick_tag(store, owner, label, query); "
        "store.engine.dispose()"
    )
    import time as _time

    start_at = str(_time.time() + 0.15)
    p1 = subprocess.Popen(
        [sys.executable, "-c", worker_code, db_url, "owner-mp", "标签甲", "tag_alpha_1", start_at],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    p2 = subprocess.Popen(
        [sys.executable, "-c", worker_code, db_url, "owner-mp", "标签乙", "tag_beta_2", start_at],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out1, err1 = p1.communicate(timeout=20)
    out2, err2 = p2.communicate(timeout=20)
    assert p1.returncode == 0, err1 or out1
    assert p2.returncode == 0, err2 or out2

    verify_store = Store(db_url)
    try:
        from app.prompt_library import get_danbooru_quick_tags

        items = get_danbooru_quick_tags(verify_store, "owner-mp")["items"]
        queries = {item["query"] for item in items}
        assert "tag_alpha_1" in queries
        assert "tag_beta_2" in queries
    finally:
        verify_store.engine.dispose()


def test_sqlite_and_memory_backend_exact_parity(monkeypatch, real_prompt_index_path):
    # Reset memory caches so we verify SQLite mode does not construct Python heap dicts.
    monkeypatch.setattr(pl, "_TAGS_CACHE", None)
    monkeypatch.setattr(pl, "_ZH_MAP", None)
    monkeypatch.setattr(pl, "_ZH_REVERSE_CACHE", None)
    # Use a generous scan timeout during parity comparison so memory mode does not
    # prematurely truncate before 150k rows on slower CI CPUs.
    monkeypatch.setattr(pl, "_SUGGEST_SCAN_MAX_MS", 10_000.0)

    monkeypatch.setattr(settings, "prompt_library_backend", "sqlite")
    monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(real_prompt_index_path))
    monkeypatch.setattr(settings, "prompt_library_sqlite_immutable", True)

    translate_samples = [
        "1girl",
        "1GIRL",
        "long hair",
        "long_hair",
        "@ciloranko",
        "artist:wlop",
        "by wlop",
        "masterpiece",
        "  solo  ",
        "",
        "nonexistent_tag_xyz_12345",
        "100%",
        "blue_eyes",
    ]
    suggest_samples = [
        ("1gir", 10, False),
        ("1girl", 20, False),
        ("long_h", 20, False),
        ("long hair", 20, False),
        ("blue_e", 20, False),
        ("dress", 20, False),
        ("dress", 50, False),
        ("miku", 20, False),
        ("miku", 50, False),
        ("wlop", 20, True),
        ("cilor", 10, True),
        ("ma", 20, True),
        ("ma", 50, False),
        ("a", 20, False),
        ("v", 20, False),
        ("?", 10, False),
        ("_", 20, False),
        ("%", 20, False),
        ("50%", 20, False),
        ("100%", 20, False),
        ("_eyes", 20, False),
        ("女仆", 20, False),
        ("少女", 20, False),
        ("δ", 20, False),
        ("ω", 20, False),
        ("⑨", 10, False),
        ("zzz_no_match_bench", 20, False),
    ]
    zh_reverse_samples = [
        ("少女", 10),
        ("长发", 10),
        ("蓝眼", 10),
        ("星空", 10),
        ("女仆", 20),
        ("女仆", 1),
        ("δ", 10),
        ("不存在的中文词", 10),
    ]

    sql_tr_batch = lookup_zh_batch(translate_samples)
    sql_tr_single = [lookup_tag_zh(t) for t in translate_samples]
    sql_suggest = [suggest_tags(kw, limit=lim, artists_only=art) for kw, lim, art in suggest_samples]
    sql_zh_rev = [search_zh_to_en(q, limit=lim) for q, lim in zh_reverse_samples]

    # SQLite queries must never trigger in-memory dictionary build.
    assert pl._TAGS_CACHE is None
    assert pl._ZH_MAP is None
    assert pl._ZH_REVERSE_CACHE is None

    monkeypatch.setattr(settings, "prompt_library_backend", "memory")
    mem_tr_batch = lookup_zh_batch(translate_samples)
    mem_tr_single = [lookup_tag_zh(t) for t in translate_samples]
    mem_suggest = [suggest_tags(kw, limit=lim, artists_only=art) for kw, lim, art in suggest_samples]
    mem_zh_rev = [search_zh_to_en(q, limit=lim) for q, lim in zh_reverse_samples]

    assert sql_tr_batch == mem_tr_batch
    assert sql_tr_single == mem_tr_single
    for (kw, lim, art), s_res, m_res in zip(suggest_samples, sql_suggest, mem_suggest):
        assert s_res == m_res, f"suggest mismatch for ({kw!r}, {lim}, {art})"
    for (q, lim), s_res, m_res in zip(zh_reverse_samples, sql_zh_rev, mem_zh_rev):
        assert s_res == m_res, f"search_zh_to_en mismatch for ({q!r}, {lim})"


def test_translate_400_boundary_and_large_candidate_expansion(monkeypatch, real_prompt_index_path):
    monkeypatch.setattr(settings, "prompt_library_backend", "sqlite")
    monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(real_prompt_index_path))

    # 450 tags including duplicates, blanks, and tags with spaces/prefixes that expand to >400 SQL keys.
    tags = ["", "   ", "1girl", "1girl"] + [f"by synthetic tag {i:04d}" for i in range(446)]
    result = lookup_zh_batch(tags)

    # First 400 slice has 2 blanks + 2x "1girl" + 396 unique synthetic tags = 397 output keys.
    assert len(result) == 397
    assert result["1girl"] != ""
    assert "by synthetic tag 0395" in result
    assert result["by synthetic tag 0395"] == ""
    assert "by synthetic tag 0396" not in result

    # Compare directly against memory backend for the exact same 450-item input.
    monkeypatch.setattr(settings, "prompt_library_backend", "memory")
    assert result == lookup_zh_batch(tags)


def test_synthetic_special_chars_alias_precedence_and_reverse_dedup(tmp_path, monkeypatch):
    csv_path = tmp_path / "tags.csv"
    builtin_path = tmp_path / "builtin.json"
    idx_path = tmp_path / "index.sqlite"

    csv_path.write_text(
        "\n".join(
            [
                # Higher count tag with alias "shared_key" -> sets alias translation first
                "top_tag,0,1000,\"shared_key,first_alias,second_alias\",顶级标签",
                # Lower count tag whose canonical tag IS "shared_key" -> overwrites translation, preserves ordinal
                "shared_key,0,500,alt_shared,精确覆盖",
                # Artist with underscore and percent literals
                "artist_100%_real,1,400,\"100%_art,art_alias\",百分百画师",
                # Non-matching distractors that SQL LIKE would falsely match if %/_ were unescaped
                "artist_1000_fake,1,390,,一千画师",
                "a_b_literal,0,300,,下划线词",
                "axb_wild,0,290,,字母词",
                # Separator prefix test for reverse search
                "sep_slash,0,200,,前缀/猫耳",
                "sep_dun,0,190,,前缀、猫耳",
                'sep_comma,0,180,,"前缀,猫耳"',
                "sep_contains,0,170,,大猫耳朵",
                "sep_exact,0,160,,猫耳",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    builtin_path.write_text(
        json.dumps(
            {
                "top_tag": "不应覆盖CSV",
                "builtin_only": "仅内置词",
                "dup space": "空格版",
                "dup_space": "下划线版",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    build_prompt_index(csv_path, builtin_path, idx_path, verify_full_mapping=True, verify_queries=True)

    monkeypatch.setattr(pl, "DANBOORU_CSV_PATH", csv_path)
    monkeypatch.setattr(pl, "BUILTIN_ZH_PATH", builtin_path)
    monkeypatch.setattr(pl, "_TAGS_CACHE", None)
    monkeypatch.setattr(pl, "_ZH_MAP", None)
    monkeypatch.setattr(pl, "_ZH_REVERSE_CACHE", None)
    monkeypatch.setattr(pl, "_BUILTIN_ZH", None)

    monkeypatch.setattr(settings, "prompt_library_backend", "sqlite")
    monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(idx_path))

    # Translation precedence
    assert lookup_tag_zh("shared_key") == "精确覆盖"
    assert lookup_tag_zh("first_alias") == "顶级标签"
    assert lookup_tag_zh("top_tag") == "顶级标签"
    assert lookup_tag_zh("builtin_only") == "仅内置词"
    assert lookup_tag_zh("@artist_100%_real") == "百分百画师"

    # Literal % and _ matching (must NOT match LIKE wildcards)
    pct_hits = suggest_tags("100%", limit=10)
    assert [it["tag"] for it in pct_hits] == ["artist_100%_real"]
    assert pct_hits[0]["alias"] == "100%_art"

    us_hits = suggest_tags("a_b", limit=10)
    assert [it["tag"] for it in us_hits] == ["a_b_literal"]

    # Reverse Chinese priority: exact > separator prefix > contains
    rev_sql = search_zh_to_en("猫耳", limit=10)
    assert [it["value"] for it in rev_sql] == ["sep_exact", "sep_slash", "sep_dun", "sep_comma", "sep_contains"]

    # Reverse dedup for "dup space" vs "dup_space"
    rev_dup_sql = search_zh_to_en("版", limit=10)

    # Compare every check against memory backend
    monkeypatch.setattr(settings, "prompt_library_backend", "memory")
    assert lookup_tag_zh("shared_key") == "精确覆盖"
    assert suggest_tags("100%", limit=10) == pct_hits
    assert suggest_tags("a_b", limit=10) == us_hits
    assert search_zh_to_en("猫耳", limit=10) == rev_sql
    assert search_zh_to_en("版", limit=10) == rev_dup_sql


def test_prompt_index_missing_or_corrupt_fails_closed_without_heap_fallback(tmp_path, monkeypatch, caplog):
    client, headers, store = _client_and_headers(tmp_path, monkeypatch)
    monkeypatch.setattr(pl, "_TAGS_CACHE", None)
    monkeypatch.setattr(pl, "_ZH_MAP", None)
    monkeypatch.setattr(pl, "_ZH_REVERSE_CACHE", None)
    monkeypatch.setattr(settings, "prompt_library_backend", "sqlite")

    try:
        # 1. Missing explicit index file
        missing_path = tmp_path / "does_not_exist.sqlite"
        monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(missing_path))
        secret_canary = "secret_prompt_canary_xyz"

        with caplog.at_level(logging.WARNING, logger="app.prompt_library"):
            r_sug = client.post("/api/prompt-library/suggest", json={"keyword": secret_canary}, headers=headers)
            r_tr = client.post("/api/prompt-library/translate", json={"tags": [secret_canary]}, headers=headers)
            r_ac = client.get(f"/api/prompt-library/danbooru/autocomplete?q=猫耳{secret_canary}", headers=headers)

        assert r_sug.status_code == 503
        assert r_sug.json()["error"]["code"] == "PROMPT_INDEX_UNAVAILABLE"
        assert r_tr.status_code == 503
        assert r_tr.json()["error"]["code"] == "PROMPT_INDEX_UNAVAILABLE"
        assert r_ac.status_code == 503
        assert r_ac.json()["error"]["code"] == "PROMPT_INDEX_UNAVAILABLE"

        # Logs must never leak prompt query text
        assert secret_canary not in caplog.text
        # Must never silently fall back to constructing Python heap dictionaries
        assert pl._TAGS_CACHE is None
        assert pl._ZH_MAP is None
        assert pl._ZH_REVERSE_CACHE is None

        # Non-dictionary APIs remain healthy
        r_fav = client.post(
            "/api/prompt-library/favorites",
            json={"text": "still works without index", "category": "默认"},
            headers=headers,
        )
        assert r_fav.status_code == 200
        assert client.get("/api/prompt-library/meta", headers=headers).status_code == 200

        # 2. Corrupt (non-SQLite garbage bytes) index file
        corrupt_path = tmp_path / "corrupt.sqlite"
        corrupt_path.write_bytes(b"not a valid sqlite database payload" * 16)
        monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(corrupt_path))
        close_prompt_index_pool()
        r_corrupt = client.post("/api/prompt-library/translate", json={"tags": ["1girl"]}, headers=headers)
        assert r_corrupt.status_code == 503
        assert r_corrupt.json()["error"]["code"] == "PROMPT_INDEX_UNAVAILABLE"

        # 3. Valid SQLite file with wrong schema / missing required tables
        bad_schema = tmp_path / "bad_schema.sqlite"
        c = sqlite3.connect(str(bad_schema))
        c.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT)")
        c.execute("INSERT INTO meta VALUES ('format_version', '999')")
        c.commit()
        c.close()
        monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(bad_schema))
        close_prompt_index_pool()
        r_schema = client.post("/api/prompt-library/suggest", json={"keyword": "1girl"}, headers=headers)
        assert r_schema.status_code == 503
        assert r_schema.json()["error"]["code"] == "PROMPT_INDEX_UNAVAILABLE"

        # 4. Production mode with missing default index must fail closed (no auto-rebuild)
        monkeypatch.setattr(settings, "prompt_library_sqlite_path", "")
        monkeypatch.setattr(settings, "environment", "production")
        monkeypatch.setattr(pl, "DEFAULT_PROMPT_INDEX_PATH", tmp_path / "absent_default.sqlite")
        close_prompt_index_pool()
        with pytest.raises(PromptIndexUnavailableError):
            lookup_tag_zh("1girl")

        assert pl._TAGS_CACHE is None
        assert pl._ZH_MAP is None
    finally:
        store.engine.dispose()


def test_concurrent_first_query_dev_rebuild_and_pool_cleanup(tmp_path, monkeypatch):
    csv_path = tmp_path / "dev_tags.csv"
    builtin_path = tmp_path / "dev_builtin.json"
    csv_path.write_text(
        "\n".join(
            [
                "1girl,0,500000,girl,1个女孩",
                "long_hair,0,400000,longhair,长发",
                "ciloranko,1,50000,,画师ciloranko",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    builtin_path.write_text(json.dumps({"masterpiece": "杰作"}, ensure_ascii=False), encoding="utf-8")

    monkeypatch.setattr(pl, "DANBOORU_CSV_PATH", csv_path)
    monkeypatch.setattr(pl, "BUILTIN_ZH_PATH", builtin_path)
    monkeypatch.setattr(pl, "DEFAULT_PROMPT_INDEX_PATH", tmp_path / "no_default.sqlite")
    monkeypatch.setattr(settings, "data_dir", tmp_path / "dev_data")
    monkeypatch.setattr(settings, "environment", "development")
    monkeypatch.setattr(settings, "prompt_library_backend", "sqlite")
    monkeypatch.setattr(settings, "prompt_library_sqlite_path", "")
    monkeypatch.setattr(settings, "prompt_library_sqlite_immutable", False)

    build_calls = 0
    orig_build = pl.build_prompt_index

    def _counting_build(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(pl, "build_prompt_index", _counting_build)
    close_prompt_index_pool()

    def _worker(idx: int):
        tr = lookup_zh_batch(["1girl", "long hair", "masterpiece"])
        sug = suggest_tags("1g", limit=5)
        rev = search_zh_to_en("长发", limit=5)
        return idx, tr, sug, rev

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(16)))

    # Concurrent first queries must build the dev cache exactly once and never deadlock.
    assert build_calls == 1
    assert len(results) == 16
    for _idx, tr, sug, rev in results:
        assert tr == {"1girl": "1个女孩", "long hair": "长发", "masterpiece": "杰作"}
        assert sug[0]["tag"] == "1girl"
        assert rev[0]["value"] == "long_hair"

    # Pool must never hold more than max_connections idle connections, and close() drains all.
    assert len(pl._PROMPT_INDEX_POOL._idle) <= pl._PROMPT_INDEX_POOL_MAX_CONNS
    close_prompt_index_pool()
    assert len(pl._PROMPT_INDEX_POOL._idle) == 0


def test_memory_backend_rollback_switch(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "prompt_library_backend", "memory")
    monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(tmp_path / "nonexistent.sqlite"))
    assert lookup_tag_zh("1girl") != ""
    assert any(it["tag"] == "1girl" for it in suggest_tags("1gir", limit=5))
    assert len(search_zh_to_en("少女", limit=5)) > 0


def test_build_prompt_index_cli_verify_and_corruption_exit_code(tmp_path):
    csv_path = tmp_path / "cli_tags.csv"
    builtin_path = tmp_path / "cli_builtin.json"
    out_path = tmp_path / "cli_index.sqlite"
    csv_path.write_text("1girl,0,1000,girl,1个女孩\nciloranko,1,500,,画师\n", encoding="utf-8")
    builtin_path.write_text(json.dumps({"masterpiece": "杰作"}, ensure_ascii=False), encoding="utf-8")

    script = Path(__file__).resolve().parents[1] / "scripts" / "build_prompt_index.py"
    r_build = subprocess.run(
        [sys.executable, str(script), "--csv", str(csv_path), "--builtin", str(builtin_path), "--output", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_build.returncode == 0, r_build.stderr
    payload = json.loads(r_build.stdout)
    assert payload["tags_count"] == 2
    assert payload["translations_count"] == 4

    r_verify = subprocess.run(
        [
            sys.executable,
            str(script),
            "--verify-only",
            "--csv",
            str(csv_path),
            "--builtin",
            str(builtin_path),
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_verify.returncode == 0, r_verify.stderr

    # Tamper with the database -> verify must fail with non-zero exit code
    conn = sqlite3.connect(str(out_path))
    conn.execute("UPDATE translations SET zh = 'tampered' WHERE key = '1girl'")
    conn.commit()
    conn.close()

    r_tampered = subprocess.run(
        [
            sys.executable,
            str(script),
            "--verify-only",
            "--csv",
            str(csv_path),
            "--builtin",
            str(builtin_path),
            "--output",
            str(out_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r_tampered.returncode != 0


def test_standalone_launcher_prepares_verified_index_before_production_startup(tmp_path, monkeypatch):
    from app.launcher import _prepare_prompt_index

    sources = tmp_path / "api/app/prompt_data"
    sources.mkdir(parents=True)
    csv = sources / "danbooru_tags_full_zh.csv"
    csv.write_text("cat,0,100,,猫\n", encoding="utf-8")
    (sources / "builtin_prompt_zh.json").write_text("{}", encoding="utf-8")

    def prepare():
        env = {"ENVIRONMENT": "production", "DATA_DIR": "./test-data"}
        _prepare_prompt_index(tmp_path, env)
        return Path(env["PROMPT_LIBRARY_SQLITE_PATH"])

    first = prepare()
    assert first.parent == tmp_path / "test-data/prompt_index_cache"
    mtime = first.stat().st_mtime_ns
    assert prepare() == first
    assert first.stat().st_mtime_ns == mtime
    first.write_bytes(b"corrupt")
    assert prepare() == first
    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "prompt_library_backend", "sqlite")
    monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(first))
    assert lookup_tag_zh("cat") == "猫"
    csv.write_text("dog,0,100,,狗\n", encoding="utf-8")
    second = prepare()
    assert second != first
    monkeypatch.setattr(settings, "prompt_library_sqlite_path", str(second))
    assert lookup_tag_zh("dog") == "狗"


def test_standalone_launcher_leaves_memory_explicit_and_bundled_options_alone(tmp_path):
    from app.launcher import _prepare_prompt_index

    for env in ({"PROMPT_LIBRARY_BACKEND": "memory"}, {"PROMPT_LIBRARY_SQLITE_PATH": "/custom.sqlite"}):
        before = dict(env)
        _prepare_prompt_index(tmp_path, env)
        assert env == before
    sources = tmp_path / "api/app/prompt_data"
    sources.mkdir(parents=True)
    (sources / "prompt_index.sqlite").touch()
    env = {}
    _prepare_prompt_index(tmp_path, env)
    assert env == {}
