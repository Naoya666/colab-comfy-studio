"""Contract tests for R3a: native workspace path validation, plugin matching,
dependency extraction, and cache / invalidation semantics.
"""
from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from app.common import APIError
from app.db import Store
from app.gpu import native_workspace, native_workspace_cache, native_workspace_rules
from app.gpu import node_persistence as np_mod
from app.gpu.drive import FOLDER_MIME, DriveStorage
from app.gpu.google import GoogleService
from app.gpu.repository import Repository


def _clear_all_caches() -> None:
    native_workspace_cache.invalidate_workspace_cache()


# ---------------------------------------------------------------------------
# 1. Path validation contracts
# ---------------------------------------------------------------------------


class TestWorkflowAndPluginPathValidation:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("hero.json", "hero.json"),
            ("  nested/folder/工作流_v1.JSON  ", "nested/folder/工作流_v1.JSON"),
            ("sub//a/./demo.json", "sub/a/demo.json"),
            ("nested/_enc/ok.json", "nested/_enc/ok.json"),
            ("nested/_enc_workflows/ok.json", "nested/_enc_workflows/ok.json"),
        ],
    )
    def test_valid_workflow_relpaths_normalize(self, raw: str, expected: str):
        assert native_workspace_rules.validate_workflow_relpath(raw) == expected
        for src in ("comfy", "archived", "warmup"):
            assert native_workspace_rules.validate_workflow_relpath(raw, source=src) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            123,
            "",
            "   ",
            "/abs.json",
            "trailing/",
            "dir\\file.json",
            "drive:file.json",
            "ctrl\x00.json",
            "ctrl\x1f.json",
            "del\x7f.json",
            "c1\u0085ctrl.json",
            ".",
            "..",
            "../escape.json",
            "a/../../escape.json",
            ".hidden.json",
            "sub/.hidden.json",
            "a" * 201 + ".json",
            "sub/" + ("b" * 252) + ".json",
            ("汉" * 86) + ".json",  # > 255 UTF-8 bytes in single segment
            "notes.txt",
            "no_extension",
        ],
    )
    def test_invalid_workflow_relpaths_rejected(self, bad: Any):
        with pytest.raises(APIError) as exc:
            native_workspace_rules.validate_workflow_relpath(bad)
        assert exc.value.code == "WORKSPACE_INVALID_PATH"
        assert exc.value.status == 422

    @pytest.mark.parametrize(
        "reserved",
        [
            "_enc/a.json",
            "_enc_workflows/a.json",
            "_migration_staging/a.json",
            "_enc/deep/nested.json",
        ],
    )
    def test_reserved_workflow_root_segments_rejected(self, reserved: str):
        with pytest.raises(APIError) as exc:
            native_workspace_rules.validate_workflow_relpath(reserved)
        assert exc.value.code == "WORKSPACE_RESERVED_PATH"
        assert exc.value.status == 422

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("LanPaint", "LanPaint"),
            ("  comfyui-kjnodes  ", "comfyui-kjnodes"),
            ("websocket_image_save.py", "websocket_image_save.py"),
            (".disabled/LanPaint", ".disabled/LanPaint"),
            ("disabled/old-tool.disabled", "disabled/old-tool.disabled"),
        ],
    )
    def test_valid_plugin_paths(self, raw: str, expected: str):
        assert native_workspace_rules.validate_plugin_path(raw) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            None,
            42,
            "",
            "   ",
            "/abs",
            "a\\b",
            "a:b",
            "ctrl\x07name",
            "del\x7fname",
            ".",
            "..",
            "../outside",
            "a/b/c",
            "x" * 201,
            ("a" * 150) + "/" + ("b" * 150),
        ],
    )
    def test_invalid_plugin_paths_rejected(self, bad: Any):
        with pytest.raises(APIError) as exc:
            native_workspace_rules.validate_plugin_path(bad)
        assert exc.value.code == "WORKSPACE_INVALID_PLUGIN"
        assert exc.value.status == 422


# ---------------------------------------------------------------------------
# 2. Plugin matching, manifest validation, disabled doc & orphan objects
# ---------------------------------------------------------------------------


class TestPluginMatchingAndManifestRules:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("LanPaint", "LanPaint"),
            (".disabled/LanPaint", "LanPaint"),
            ("disabled/LanPaint", "LanPaint"),
            ("old-tool.disabled", "old-tool"),
            (".disabled/old-tool.disabled", "old-tool"),
            ("websocket_image_save.py", "websocket_image_save"),
            (".disabled/websocket_image_save.py", "websocket_image_save"),
        ],
    )
    def test_strip_plugin_decorators(self, raw: str, expected: str):
        assert native_workspace_rules.strip_plugin_decorators(raw) == expected

    def test_build_plugin_lookup_and_match_by_meta(self):
        lookup = native_workspace_rules.build_plugin_lookup(
            [
                "comfyui-kjnodes",
                ".disabled/comfyui-kjnodes",
                "LanPaint",
                "ComfyUI",
                "websocket_image_save.py",
            ]
        )
        # First-seen precedence wins when active & disabled share normalized key
        assert lookup["comfyuikjnodes"] == "comfyui-kjnodes"
        assert lookup["kjnodes"] == "comfyui-kjnodes"
        assert lookup["lanpaint"] == "LanPaint"
        assert lookup["websocketimagesave"] == "websocket_image_save.py"
        # Short "ComfyUI" does not add empty-string key
        assert "" not in lookup

        # Built-in comfy-core ignored in cnr_id
        assert native_workspace_rules.match_plugin_by_meta("comfy-core", None, lookup) is None
        # Exact & owner/repo aux_id resolution
        assert native_workspace_rules.match_plugin_by_meta(None, "kijai/ComfyUI-KJNodes", lookup) == "comfyui-kjnodes"
        assert native_workspace_rules.match_plugin_by_meta("KJNodes", None, lookup) == "comfyui-kjnodes"
        # cnr_id takes precedence over aux_id
        assert native_workspace_rules.match_plugin_by_meta("LanPaint", "kijai/ComfyUI-KJNodes", lookup) == "LanPaint"
        # Unmatched third-party
        assert native_workspace_rules.match_plugin_by_meta("unknown-pack", "author/unknown-pack", lookup) is None

    def test_manifest_validation_disabled_doc_and_orphan_computation(self):
        sha_a, sha_b, sha_c, sha_orphan = "a" * 64, "b" * 64, "c" * 64, "f" * 64
        plugins = [
            {"path": "LanPaint", "archive": sha_a, "enabled": True},
        ]
        gen = np_mod.digest(plugins)
        doc = {"schema": 1, "plugins": plugins, "generation": gen}
        assert native_workspace_rules.validate_manifest_doc(doc, label="head.json") is doc

        for bad in (
            None,
            {"schema": 2, "plugins": plugins, "generation": gen},
            {"schema": 1, "plugins": "not-a-list", "generation": gen},
            {"schema": 1, "plugins": plugins, "generation": "0" * 64},
        ):
            with pytest.raises(APIError) as exc:
                native_workspace_rules.validate_manifest_doc(bad, label="test.json")
            assert exc.value.code == "WORKSPACE_MANIFEST_INVALID"
            assert exc.value.status == 502

        raw_disabled = {
            "schema": 1,
            "plugins": [
                {
                    "entry": {
                        "path": "zeta",
                        "archive": sha_b,
                        "disabled_at": 123,
                        "disabled_reason": "tmp",
                        "source_generation": "old",
                        "origin": "x",
                    },
                    "disabled_at": "2026-12-01T00:00:00Z",
                    "source_generation": gen,
                    "origin": "manual",
                },
                # Duplicate path ignored
                {"entry": {"path": "zeta", "archive": sha_c}},
                # Invalid archive ignored
                {"entry": {"path": "bad-sha", "archive": "not-hex"}},
                # Valid earlier-sorting path with default origin
                {"entry": {"path": "alpha", "archive": sha_c}, "disabled_at": 1700000000},
            ],
        }
        parsed = native_workspace_rules.parse_disabled_doc(raw_disabled)
        assert [row["entry"]["path"] for row in parsed] == ["alpha", "zeta"]
        assert parsed[0]["origin"] == "studio_offline"
        assert parsed[0]["disabled_at"] == 1700000000.0
        assert "disabled_reason" not in parsed[1]["entry"]
        assert "disabled_at" not in parsed[1]["entry"]
        assert native_workspace_rules.disabled_entries_digest(parsed) == native_workspace_rules.disabled_entries_digest(
            list(reversed(parsed))
        )
        assert native_workspace_rules.parse_disabled_doc({"schema": 99, "plugins": []}) == []

        bundle = {
            "head": {"plugins": [{"path": "LanPaint", "archive": sha_a}]},
            "pending": None,
            "effective": {"plugins": [{"path": "LanPaint", "archive": sha_a}]},
            "disabled": [{"entry": {"path": "alpha", "archive": sha_b}}],
            "history": [
                {"generation": "1" * 64, "plugins": [{"path": "hist1", "archive": sha_c}]},
                {"generation": "2" * 64, "plugins": [{"path": "hist2", "archive": sha_orphan}]},
            ],
            "objects": {
                sha_a: {"id": "o1", "name": f"{sha_a}.tar.gz", "size_bytes": 100, "modified_at": 1.0, "duplicate_ids": []},
                sha_b: {"id": "o2", "name": f"{sha_b}.tar.gz", "size_bytes": 200, "modified_at": 2.0, "duplicate_ids": []},
                sha_c: {"id": "o3", "name": f"{sha_c}.tar.gz", "size_bytes": 300, "modified_at": 3.0, "duplicate_ids": []},
                sha_orphan: {
                    "id": "o4",
                    "name": f"{sha_orphan}.tar.gz",
                    "size_bytes": 400,
                    "modified_at": 4.0,
                    "duplicate_ids": ["o4-dup"],
                },
            },
        }
        report_k1 = native_workspace_rules.compute_orphan_objects(bundle, keep_history=1)
        assert report_k1["keep_history"] == 1
        assert report_k1["protected_count"] == 3
        assert report_k1["protected_bytes"] == 600
        assert report_k1["orphan_count"] == 1
        assert report_k1["orphan_bytes"] == 400
        assert [it["sha256"] for it in report_k1["items"]] == [sha_orphan]

        report_k2 = native_workspace_rules.compute_orphan_objects(bundle, keep_history=2)
        assert report_k2["orphan_count"] == 0
        assert report_k2["protected_count"] == 4


# ---------------------------------------------------------------------------
# 3. Workflow dependency extraction contracts
# ---------------------------------------------------------------------------


class TestWorkflowDependencyExtraction:
    def test_ui_graph_subgraphs_tiers_and_unresolved_dedup(self):
        plugin_paths = ["LanPaint", ".disabled/comfyui-kjnodes"]
        known_plugins = set(plugin_paths)
        lookup = native_workspace_rules.build_plugin_lookup(plugin_paths)
        telemetry_map = {
            "LanPaint_KSampler": "LanPaint",
            # Telemetry refers to active name, but installed plugin is under .disabled/
            "KJ_Custom": "comfyui-kjnodes",
        }
        wf = {
            "nodes": [
                {"id": 1, "type": "sg-1", "mode": 0, "properties": {"cnr_id": "comfy-core"}},
                {"id": 2, "type": "LanPaint_KSampler", "mode": 0, "properties": {}},
                {"id": 3, "type": "KSampler", "mode": 0, "properties": {"cnr_id": "comfy-core"}},
                {"id": 4, "type": "Note", "mode": 0, "properties": {}},
                {"id": 5, "type": "MysteryB", "mode": 0, "properties": {"aux_id": "org/pack-b"}},
                {"id": 6, "type": "MysteryA", "mode": 0, "properties": {"cnr_id": "pack-a"}},
                # Duplicate unresolved entry should be deduplicated
                {"id": 7, "type": "MysteryA", "mode": 2, "properties": {"cnr_id": "pack-a"}},
            ],
            "definitions": {
                "subgraphs": [
                    {
                        "id": "sg-1",
                        "nodes": [
                            {"id": 10, "type": "KJ_Custom", "mode": 0, "properties": {}},
                            {
                                "id": 11,
                                "type": "GetNode",
                                "mode": 0,
                                "properties": {"aux_id": "kijai/ComfyUI-KJNodes"},
                            },
                        ],
                    }
                ]
            },
        }
        deps = native_workspace_rules.extract_workflow_dependencies(
            wf,
            telemetry_node_map=telemetry_map,
            plugin_lookup=lookup,
            known_plugins=known_plugins,
        )
        # 8 real nodes (sg-1 wrapper excluded; Note included in node_count)
        assert deps["node_count"] == 8
        assert deps["plugins"] == [".disabled/comfyui-kjnodes", "LanPaint"]
        assert deps["plugin_nodes"] == {
            ".disabled/comfyui-kjnodes": ["GetNode", "KJ_Custom"],
            "LanPaint": ["LanPaint_KSampler"],
        }
        assert deps["unresolved_nodes"] == [
            {"type": "MysteryA", "cnr_id": "pack-a", "aux_id": None},
            {"type": "MysteryB", "cnr_id": None, "aux_id": "org/pack-b"},
        ]

    def test_api_prompt_graph_and_non_dict_inputs(self):
        plugin_paths = ["LanPaint"]
        lookup = native_workspace_rules.build_plugin_lookup(plugin_paths)
        api_prompt = {
            "1": {"class_type": "LanPaint_KSampler", "inputs": {}},
            "2": {"class_type": "KSampler", "inputs": {}},
            "meta": "ignored",
        }
        deps = native_workspace_rules.extract_workflow_dependencies(
            api_prompt,
            telemetry_node_map={"LanPaint_KSampler": "LanPaint"},
            plugin_lookup=lookup,
            known_plugins=set(plugin_paths),
        )
        assert deps == {
            "node_count": 2,
            "plugins": ["LanPaint"],
            "plugin_nodes": {"LanPaint": ["LanPaint_KSampler"]},
            "unresolved_nodes": [],
        }

        empty = native_workspace_rules.extract_workflow_dependencies(
            ["not", "a", "dict"],
            telemetry_node_map={},
            plugin_lookup={},
            known_plugins=set(),
        )
        assert empty == {"node_count": 0, "plugins": [], "plugin_nodes": {}, "unresolved_nodes": []}


# ---------------------------------------------------------------------------
# 4. Cache & invalidation contracts (account switching, TTL, epochs, canary)
# ---------------------------------------------------------------------------


class _MinimalDriveBackend:
    """Minimal Drive mock for multi-account & cache lifecycle tests."""

    def __init__(self, workflow_name: str) -> None:
        self.seq = 0
        self.files: dict[str, dict[str, Any]] = {}
        self.content: dict[str, bytes] = {}
        self.media_downloads = 0
        ai = self._mkdir("AI-Studio", "root")
        ow = self._mkdir("owner", ai)
        nc = self._mkdir("native-comfy", ow)
        user = self._mkdir("user", nc)
        default = self._mkdir("default", user)
        wfs = self._mkdir("workflows", default)
        self._put_json(workflow_name, wfs, {"nodes": [{"id": 1, "type": "KSampler"}]})

    def _next_id(self) -> str:
        self.seq += 1
        return f"f-{self.seq}"

    def _mkdir(self, name: str, parent: str) -> str:
        fid = self._next_id()
        self.files[fid] = {
            "id": fid,
            "name": name,
            "mimeType": FOLDER_MIME,
            "parents": [parent],
            "size": "0",
            "modifiedTime": "2026-12-01T00:00:00Z",
        }
        return fid

    def _put_json(self, name: str, parent: str, payload: dict[str, Any]) -> str:
        import json

        fid = self._next_id()
        raw = json.dumps(payload).encode("utf-8")
        self.files[fid] = {
            "id": fid,
            "name": name,
            "mimeType": "application/json",
            "parents": [parent],
            "size": str(len(raw)),
            "modifiedTime": "2026-12-01T00:00:00Z",
        }
        self.content[fid] = raw
        return fid

    def handler(self, request: httpx.Request) -> httpx.Response:
        from urllib.parse import parse_qs, unquote, urlsplit

        parsed = urlsplit(str(request.url))
        qs = parse_qs(parsed.query)
        if parsed.path == "/drive/v3/files" and request.method == "GET":
            q = (qs.get("q") or [""])[0]
            matches = list(self.files.values())
            if "mimeType = 'application/vnd.google-apps.folder'" in q:
                matches = [m for m in matches if m["mimeType"] == FOLDER_MIME]
            import re

            m_name = re.search(r"name = '([^']*)'", q)
            if m_name:
                matches = [m for m in matches if m["name"] == m_name.group(1)]
            m_parent = re.search(r"'([^']*)' in parents", q)
            if m_parent:
                matches = [m for m in matches if m_parent.group(1) in m["parents"]]
            return httpx.Response(200, json={"files": matches})
        if parsed.path.startswith("/drive/v3/files/") and (qs.get("alt") or [""])[0] == "media":
            fid = unquote(parsed.path.rsplit("/", 1)[-1])
            self.media_downloads += 1
            return httpx.Response(200, content=self.content[fid])
        return httpx.Response(404)


def _make_storage(repo: Repository, owner_id: str, account_id: str, backend: _MinimalDriveBackend) -> DriveStorage:
    client = httpx.Client(transport=httpx.MockTransport(backend.handler))

    class _FakeGoogle(GoogleService):
        def access_token(self, purpose: str = "drive") -> str:
            return "tok"

    return DriveStorage(
        {"id": f"ws-{account_id}", "owner_id": owner_id},
        repo,
        owner_id,
        account_id=account_id,
        client=client,
        google=_FakeGoogle(repo, owner_id, client=client),
    )


class TestWorkspaceCacheAndInvalidation:
    def setup_method(self):
        _clear_all_caches()

    def teardown_method(self):
        _clear_all_caches()

    def test_cache_key_scopes_owner_account_and_subdir(self):
        k_default = native_workspace_cache.workspace_cache_key("owner-1", None)
        k_blank = native_workspace_cache.workspace_cache_key("owner-1", "   ")
        k_acc_a = native_workspace_cache.workspace_cache_key("owner-1", "acc-A")
        k_acc_b = native_workspace_cache.workspace_cache_key("owner-1", "acc-B")
        k_owner2 = native_workspace_cache.workspace_cache_key("owner-2", "acc-A")
        k_canary = native_workspace_cache.workspace_cache_key("owner-1", "acc-A", subdir="native-comfy-canary")

        assert k_default == k_blank
        assert len({k_default, k_acc_a, k_acc_b, k_owner2, k_canary}) == 5

    def test_invalidation_isolates_owners_and_accounts(self, tmp_path: Path):
        store = Store(f"sqlite:///{tmp_path}/studio.db")
        repo = Repository(store)
        try:
            # Seed persisted cache for two accounts under owner-1 and one under owner-2
            for owner, acc, wf_id in [
                ("owner-1", "acc-A", "wf-a"),
                ("owner-1", "acc-B", "wf-b"),
                ("owner-2", "acc-A", "wf-o2"),
            ]:
                native_workspace_cache.save_persisted_workspace_cache(
                    repo,
                    owner,
                    acc,
                    keep_history=5,
                    overview_payload={"drive_account_id": acc, "workflows": {"active": []}},
                    workflow_files={wf_id: {"path": f"{wf_id}.json"}},
                    vault_signature="sig-1",
                )
            # Populate in-memory overview & history caches for both owners
            with native_workspace_cache._OVERVIEW_LOCK:
                native_workspace_cache._OVERVIEW_CACHE[("owner-1", "acc-A", 5, "native-comfy", "sig-1")] = (1000.0, {"a": 1})
                native_workspace_cache._OVERVIEW_CACHE[("owner-2", "acc-A", 5, "native-comfy", "sig-1")] = (1000.0, {"a": 2})
            with native_workspace_cache._HISTORY_CACHE_LOCK:
                native_workspace_cache._HISTORY_JSON_CACHE[("owner-1", "acc-A", "g1", "native-comfy")] = {"schema": 1}
                native_workspace_cache._HISTORY_JSON_CACHE[("owner-2", "acc-A", "g1", "native-comfy")] = {"schema": 1}

            # 1. Invalidate only owner-1 / acc-A
            native_workspace_cache.invalidate_workspace_cache("owner-1", repo=repo, drive_account_id="acc-A")

            # owner-1 memory cleared, owner-2 memory intact
            with native_workspace_cache._OVERVIEW_LOCK:
                assert ("owner-1", "acc-A", 5, "native-comfy", "sig-1") not in native_workspace_cache._OVERVIEW_CACHE
                assert ("owner-2", "acc-A", 5, "native-comfy", "sig-1") in native_workspace_cache._OVERVIEW_CACHE
            with native_workspace_cache._HISTORY_CACHE_LOCK:
                assert ("owner-1", "acc-A", "g1", "native-comfy") not in native_workspace_cache._HISTORY_JSON_CACHE
                assert ("owner-2", "acc-A", "g1", "native-comfy") in native_workspace_cache._HISTORY_JSON_CACHE

            # Persisted: only owner-1/acc-A invalidated, workflow_files preserved; owner-1/acc-B and owner-2 untouched
            p_o1_a = native_workspace_cache.load_persisted_workspace_cache(repo, "owner-1", "acc-A")
            p_o1_b = native_workspace_cache.load_persisted_workspace_cache(repo, "owner-1", "acc-B")
            p_o2_a = native_workspace_cache.load_persisted_workspace_cache(repo, "owner-2", "acc-A")
            assert p_o1_a is not None and p_o1_a["invalidated"] is True
            assert p_o1_a["workflow_files"] == {"wf-a": {"path": "wf-a.json"}}
            assert p_o1_b is not None and p_o1_b["invalidated"] is False
            assert p_o2_a is not None and p_o2_a["invalidated"] is False

            # 2. Invalidate all accounts of owner-1 (drive_account_id=None)
            native_workspace_cache.invalidate_workspace_cache("owner-1", repo=repo)
            p_o1_b_after = native_workspace_cache.load_persisted_workspace_cache(repo, "owner-1", "acc-B")
            p_o2_a_after = native_workspace_cache.load_persisted_workspace_cache(repo, "owner-2", "acc-A")
            assert p_o1_b_after is not None and p_o1_b_after["invalidated"] is True
            assert p_o2_a_after is not None and p_o2_a_after["invalidated"] is False
        finally:
            store.engine.dispose()

    def test_account_switching_ttl_expiration_and_vault_sig_change(self, tmp_path: Path, monkeypatch):
        store = Store(f"sqlite:///{tmp_path}/studio.db")
        repo = Repository(store)
        backend_a = _MinimalDriveBackend("alpha.json")
        backend_b = _MinimalDriveBackend("beta.json")
        storages: list[DriveStorage] = []
        active_account = {"id": "acc-A", "alias": "盘A"}
        now = {"ts": 1_700_000_000.0}
        vault_sig = {"value": "vault-v1"}

        def fake_open_drive_for(r, o, drive=None, account_id=None):
            aid = account_id or active_account["id"]
            be = backend_a if aid == "acc-A" else backend_b
            st = _make_storage(r, o, aid, be)
            storages.append(st)
            return st, False, aid, ("盘A" if aid == "acc-A" else "盘B")

        monkeypatch.setattr(native_workspace, "_open_drive_for", fake_open_drive_for)
        monkeypatch.setattr(native_workspace, "_vault_cache_signature", lambda *a, **kw: vault_sig["value"])
        monkeypatch.setattr("time.time", lambda: now["ts"])

        try:
            # 1. Cold load for acc-A
            ov_a1 = native_workspace.get_workspace_overview(repo, "owner", account_id="acc-A", background_refresh=False)
            assert ov_a1["cache_source"] == "drive"
            assert [w["path"] for w in ov_a1["workflows"]["active"]] == ["alpha.json"]

            # 2. Switch to acc-B -> must NOT hit acc-A memory or persisted cache
            ov_b1 = native_workspace.get_workspace_overview(repo, "owner", account_id="acc-B", background_refresh=False)
            assert ov_b1["cache_source"] == "drive"
            assert ov_b1["drive_account_id"] == "acc-B"
            assert [w["path"] for w in ov_b1["workflows"]["active"]] == ["beta.json"]

            # 3. Within TTL (29.9s later) -> acc-A hits memory cache
            now["ts"] += native_workspace_cache.OVERVIEW_CACHE_TTL_SECONDS - 0.1
            ov_a2 = native_workspace.get_workspace_overview(repo, "owner", account_id="acc-A", background_refresh=False)
            assert ov_a2["cache_source"] == "memory"
            assert [w["path"] for w in ov_a2["workflows"]["active"]] == ["alpha.json"]

            # 4. At/past TTL (30.0s after load) -> memory expired, falls back to persisted snapshot
            now["ts"] += 0.2
            ov_a3 = native_workspace.get_workspace_overview(repo, "owner", account_id="acc-A", background_refresh=False)
            assert ov_a3["cache_source"] == "persisted"
            assert ov_a3["cache_stale"] is True
            assert [w["path"] for w in ov_a3["workflows"]["active"]] == ["alpha.json"]

            # 5. Vault key / encryption config signature changes -> bypasses both memory and persisted cache
            vault_sig["value"] = "vault-v2"
            ov_a4 = native_workspace.get_workspace_overview(repo, "owner", account_id="acc-A", background_refresh=False)
            assert ov_a4["cache_source"] == "drive"
            assert ov_a4["cache_stale"] is False
        finally:
            for st in storages:
                st.close()
            store.engine.dispose()

    def test_inflight_overview_build_does_not_repopulate_cache_after_invalidation(self, tmp_path: Path, monkeypatch):
        store = Store(f"sqlite:///{tmp_path}/studio.db")
        repo = Repository(store)
        backend = _MinimalDriveBackend("race.json")
        st = _make_storage(repo, "owner", "acc-A", backend)

        orig_build = native_workspace._build_overview_payload

        def racing_build(*args, **kwargs):
            result = orig_build(*args, **kwargs)
            # Simulate concurrent mutation invalidating cache while Drive scan was in flight
            native_workspace_cache.invalidate_workspace_cache("owner", repo=repo, drive_account_id="acc-A")
            return result

        monkeypatch.setattr(native_workspace, "_open_drive_for", lambda *a, **kw: (st, False, "acc-A", "盘A"))
        monkeypatch.setattr(native_workspace, "_build_overview_payload", racing_build)

        try:
            ov = native_workspace.get_workspace_overview(repo, "owner", account_id="acc-A", background_refresh=False)
            assert ov["cache_source"] == "drive"
            # Because invalidation happened mid-flight, neither memory nor persisted cache should be populated
            with native_workspace_cache._OVERVIEW_LOCK:
                assert not any(k[0] == "owner" for k in native_workspace_cache._OVERVIEW_CACHE)
            assert native_workspace_cache.load_persisted_workspace_cache(repo, "owner", "acc-A") is None
        finally:
            st.close()
            store.engine.dispose()

    def test_background_refresh_deduplicates_inflight_requests(self, monkeypatch):
        started = threading.Event()
        release = threading.Event()
        calls: list[tuple[str, str | None, int]] = []

        def fake_get_overview(repo, owner_id, *, refresh, keep_history, account_id, background_refresh):
            calls.append((owner_id, account_id, keep_history))
            started.set()
            release.wait(timeout=3.0)
            return {}

        monkeypatch.setattr(native_workspace, "get_workspace_overview", fake_get_overview)

        assert native_workspace._schedule_background_overview_refresh(None, "owner-bg", "acc-1", 5) is True
        assert started.wait(timeout=2.0)
        # Second schedule for same key while first is still running must not start another call
        assert native_workspace._schedule_background_overview_refresh(None, "owner-bg", "acc-1", 5) is True
        release.set()
        # Wait briefly for daemon thread cleanup
        for _ in range(100):
            with native_workspace_cache._BG_REFRESH_LOCK:
                if not any(k[0] == "owner-bg" for k in native_workspace_cache._BG_REFRESH_INFLIGHT):
                    break
            threading.Event().wait(0.01)
        assert len(calls) == 1


# ---------------------------------------------------------------------------
# 5. Standalone module parity & unidirectional import isolation guards (R3a)
# ---------------------------------------------------------------------------


class TestExtractedModulesParityAndIsolation:
    def setup_method(self):
        native_workspace_cache.invalidate_workspace_cache()

    def teardown_method(self):
        native_workspace_cache.invalidate_workspace_cache()

    def test_reexports_share_exact_single_source_of_truth(self):
        # Pure rules re-exports
        assert native_workspace._validate_workflow_relpath is native_workspace_rules.validate_workflow_relpath
        assert native_workspace._validate_plugin_path is native_workspace_rules.validate_plugin_path
        assert native_workspace._normalize_alnum is native_workspace_rules.normalize_alnum
        assert native_workspace._strip_plugin_decorators is native_workspace_rules.strip_plugin_decorators
        assert native_workspace._build_plugin_lookup is native_workspace_rules.build_plugin_lookup
        assert native_workspace._match_plugin_by_meta is native_workspace_rules.match_plugin_by_meta
        assert native_workspace.extract_workflow_dependencies is native_workspace_rules.extract_workflow_dependencies
        assert native_workspace._validate_manifest_doc is native_workspace_rules.validate_manifest_doc
        assert native_workspace._parse_disabled_doc is native_workspace_rules.parse_disabled_doc
        assert native_workspace._disabled_entries_digest is native_workspace_rules.disabled_entries_digest
        assert native_workspace._compute_orphan_objects is native_workspace_rules.compute_orphan_objects

        # Cache & invalidation re-exports share exact locks, dicts, and functions
        assert native_workspace._OVERVIEW_LOCK is native_workspace_cache._OVERVIEW_LOCK
        assert native_workspace._OVERVIEW_CACHE is native_workspace_cache._OVERVIEW_CACHE
        assert native_workspace._OVERVIEW_GEN is native_workspace_cache._OVERVIEW_GEN
        assert native_workspace._GLOBAL_OVERVIEW_GEN is native_workspace_cache._GLOBAL_OVERVIEW_GEN
        assert native_workspace._HISTORY_CACHE_LOCK is native_workspace_cache._HISTORY_CACHE_LOCK
        assert native_workspace._HISTORY_JSON_CACHE is native_workspace_cache._HISTORY_JSON_CACHE
        assert native_workspace._BG_REFRESH_LOCK is native_workspace_cache._BG_REFRESH_LOCK
        assert native_workspace._BG_REFRESH_INFLIGHT is native_workspace_cache._BG_REFRESH_INFLIGHT
        assert native_workspace.invalidate_workspace_cache is native_workspace_cache.invalidate_workspace_cache
        assert native_workspace._workspace_cache_key is native_workspace_cache.workspace_cache_key
        assert native_workspace._load_persisted_workspace_cache is native_workspace_cache.load_persisted_workspace_cache
        assert native_workspace._save_persisted_workspace_cache is native_workspace_cache.save_persisted_workspace_cache
        assert native_workspace._mark_persisted_cache_invalidated is native_workspace_cache.mark_persisted_cache_invalidated

    def test_standalone_cache_module_primitives_and_cross_entry_invalidation(self):
        key = ("owner-standalone", "acc-1", 5, "native-comfy", "sig-a")
        epoch = native_workspace_cache.capture_overview_epoch("owner-standalone")
        assert native_workspace_cache.commit_cached_overview_if_fresh(
            "owner-standalone",
            key,
            {"ok": True},
            build_epoch=epoch,
            now=100.0,
        ) is True
        assert native_workspace_cache.get_cached_overview(key, now=129.9) == {"ok": True}
        assert native_workspace_cache.get_cached_overview(key, now=130.0) is None

        hist_key = ("owner-standalone", "acc-1", "a" * 64, "native-comfy")
        native_workspace_cache.set_cached_history_json(hist_key, {"schema": 1})
        assert native_workspace_cache.get_cached_history_json(hist_key) == {"schema": 1}

        # Invalidating via standalone cache clears state visible through native_workspace
        native_workspace_cache.invalidate_workspace_cache("owner-standalone")
        assert native_workspace_cache.get_cached_overview(key, now=101.0) is None
        assert native_workspace_cache.get_cached_history_json(hist_key) is None
        # Stale epoch commit must be rejected
        assert native_workspace_cache.commit_cached_overview_if_fresh(
            "owner-standalone",
            key,
            {"stale": True},
            build_epoch=epoch,
            now=102.0,
        ) is False

    @pytest.mark.parametrize(
        ("module_name", "forbidden"),
        [
            (
                "app.gpu.native_workspace_rules",
                {
                    "app.gpu.native_workspace",
                    "app.gpu.native_workspace_cache",
                    "app.gpu.native",
                    "app.gpu.drive",
                    "fastapi",
                    "starlette",
                    "sqlalchemy",
                    "httpx",
                },
            ),
            (
                "app.gpu.native_workspace_cache",
                {
                    "app.gpu.native_workspace",
                    "app.gpu.native_workspace_rules",
                    "app.gpu.native",
                    "app.gpu.drive",
                    "app.gpu.drive_crypto",
                    "fastapi",
                    "starlette",
                    "sqlalchemy",
                    "httpx",
                },
            ),
        ],
    )
    def test_extracted_modules_import_unidirectionally_without_heavy_deps(
        self, module_name: str, forbidden: set[str]
    ):
        repo_root = Path(__file__).resolve().parents[2]
        code = (
            "import importlib, json, sys; "
            f"importlib.import_module({module_name!r}); "
            f"leaked = sorted(m for m in {sorted(forbidden)!r} if m in sys.modules); "
            "print(json.dumps(leaked))"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(repo_root / "api"),
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        import json

        leaked = json.loads(proc.stdout.strip())
        assert leaked == [], f"{module_name} unexpectedly imported: {leaked}"

