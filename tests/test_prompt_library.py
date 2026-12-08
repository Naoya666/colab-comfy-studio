"""Tests for prompt dictionary, favorites, PoseWear, Danbooru helpers, Wildcards, and job expansion."""

from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Lock

import pytest
from app.config import settings
from app.db import Store
from app.main import app
from app.prompt_library import (
    POSEWEAR_ALLOWED_HOSTS,
    WildcardSequence,
    expand_wildcards_in_text,
    resolve_proxy_url,
    save_wildcard_card,
    validate_proxy_image_url,
    write_cached_image,
)
from fastapi.testclient import TestClient

from tests.studio_auth import issue_test_studio_session


def _client_and_headers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "session_secret", "test-prompt-lib-session-secret")
    monkeypatch.setattr(settings, "studio_password", "test-pass")
    store = Store(f"sqlite:///{tmp_path / 'prompt_lib.db'}")
    app.state.store = store
    token = issue_test_studio_session(store, "owner", "admin")
    client = TestClient(app)
    headers = {"Authorization": f"Bearer {token}"}
    return client, headers, store


def test_suggest_and_translate_bilingual(tmp_path, monkeypatch):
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
