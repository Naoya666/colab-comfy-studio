"""Tests for Phase 4a shared atomic metadata reference migration (`migrate_output_references_atomic`)."""

from __future__ import annotations

import pytest
from app.db import (
    DriveWorkspaceEntryRow,
    NativeOffloadedOutputRow,
    NativeOutputRedirectRow,
    SettingRow,
    Store,
    utcnow,
)
from app.gpu import (
    drive_outputs_governance as dog,
)
from app.gpu import (
    native_output_attribution,
    native_outputs,
    native_workflow_prefs,
)
from app.gpu.repository import Repository
from sqlalchemy import select

OWNER = "owner-4a"
OTHER_OWNER = "owner-other"
ACC_A = "acc-primary"
ACC_B = "acc-secondary"
SUBDIR = "native-comfy"


@pytest.fixture()
def store_and_repo(tmp_path):
    store = Store(f"sqlite:///{tmp_path / 'meta_mig.db'}")
    repo = Repository(store)
    yield store, repo
    store.engine.dispose()


def _seed_output_references(store: Store, repo: Repository, owner_id: str, file_id: str, *, account_id: str = ACC_A):
    """Seed favorites, ImgBed, real `by_file_id` attribution, and workflow + preset covers."""
    native_outputs._save_favorites(store, owner_id, {file_id, "fav-untouched"})
    native_outputs.set_native_output_imgbed(
        store,
        owner_id,
        file_id,
        {
            "remote_id": f"imgbed/{file_id}.png",
            "url": f"https://img.example.com/{file_id}.png",
            "base_url": "https://img.example.com",
            "upload_mode": "original",
        },
    )
    # Seed real attribution in `by_file_id` (the actual schema used by native_output_attribution.py)
    doc = native_output_attribution._load_attr_doc(store, owner_id)
    doc["by_file_id"][file_id] = {
        "workflow_key": "comfy:portrait.json",
        "workflow_title": "Portrait",
        "origin": "create",
        "drive_account_id": account_id,
        "recorded_at": 1700000000.0,
    }
    native_output_attribution._save_attr_doc(store, owner_id, doc)

    # Seed workflow prefs with both workflow-level cover and preset-level cover
    native_workflow_prefs.update_prefs(
        repo,
        owner_id,
        {
            "items": [
                {
                    "source": "comfy",
                    "path": "portrait.json",
                    "display_name": "Portrait",
                    "cover_asset_id": f"native:{file_id}",
                },
                {
                    "source": "comfy",
                    "path": "other.json",
                    "cover_asset_id": "native:unrelated-fid",
                },
            ]
        },
        drive_account_id=account_id,
    )
    native_workflow_prefs.upsert_workflow_preset(
        repo,
        owner_id,
        "comfy",
        "portrait.json",
        {
            "name": "Warm Preset",
            "cover_asset_id": f"native:{file_id}",
            "values": {"steps": 24},
        },
        drive_account_id=account_id,
    )


def test_output_migration_without_offloaded_row_and_strict_idempotency(store_and_repo):
    """Core Phase 4a requirement: works with zero offloaded rows, fixes `by_file_id`, and is strictly idempotent."""
    store, repo = store_and_repo
    _seed_output_references(store, repo, OWNER, "fid-plain-1")

    # Confirm no NativeOffloadedOutputRow exists
    assert dog.get_offloaded_output(store, OWNER, "fid-plain-1") is None

    res1 = dog.migrate_output_references_atomic(
        store,
        OWNER,
        old_file_id="fid-plain-1",
        new_file_id="fid-enc-1",
        category="output",
        drive_account_id=ACC_A,
        redirect_metadata={"reason": "encryption_migration", "direction": "encrypt"},
    )
    assert res1["changed"] is True
    assert res1["favorites_migrated"] is True
    assert res1["imgbed_migrated"] is True
    assert res1["attribution_migrated"] is True
    assert res1["workflow_covers_updated"] == 2  # workflow cover + preset cover
    assert res1["redirect_created"] is True
    assert res1["redirects_compressed"] == 0
    assert res1["offloaded_deleted"] is False

    # Verify all references moved cleanly
    favs = native_outputs._load_favorites(store, OWNER)
    assert favs == {"fid-enc-1", "fav-untouched"}
    assert native_outputs.get_native_output_imgbed(store, OWNER, "fid-plain-1") is None
    assert native_outputs.get_native_output_imgbed(store, OWNER, "fid-enc-1")["remote_id"] == "imgbed/fid-plain-1.png"

    attr_map = native_output_attribution.load_attribution_map(store, OWNER)
    assert "fid-plain-1" not in attr_map
    assert attr_map["fid-enc-1"]["workflow_key"] == "comfy:portrait.json"
    assert attr_map["fid-enc-1"]["origin"] == "create"

    prefs = native_workflow_prefs.load_prefs(repo, OWNER, ACC_A)
    portrait_pref = prefs["items"]["comfy:portrait.json"]
    assert portrait_pref["cover_asset_id"] == "native:fid-enc-1"
    assert portrait_pref["presets"][0]["cover_asset_id"] == "native:fid-enc-1"
    assert prefs["items"]["comfy:other.json"]["cover_asset_id"] == "native:unrelated-fid"
    assert dog.resolve_output_redirect(store, OWNER, "fid-plain-1") == "fid-enc-1"

    # Snapshot versions of all settings and redirect rows before re-running
    with store.Session() as session:
        setting_versions_before = {
            r.id: r.version for r in session.scalars(select(SettingRow).where(SettingRow.owner_id == OWNER)).all()
        }
        redirs_before = [
            (r.id, r.old_file_id, r.new_file_id, r.version)
            for r in session.scalars(
                select(NativeOutputRedirectRow).where(NativeOutputRedirectRow.owner_id == OWNER)
            ).all()
        ]

    # Re-run exact same migration twice -> true no-op, zero duplicates, zero version bumps!
    for _ in range(2):
        res_retry = dog.migrate_output_references_atomic(
            store,
            OWNER,
            old_file_id="fid-plain-1",
            new_file_id="fid-enc-1",
            category="output",
            drive_account_id=ACC_A,
            redirect_metadata={"reason": "encryption_migration", "direction": "encrypt"},
        )
        assert res_retry["changed"] is False
        assert res_retry["redirect_created"] is False
        assert res_retry["redirect_updated"] is False
        assert res_retry["favorites_migrated"] is False
        assert res_retry["imgbed_migrated"] is False
        assert res_retry["attribution_migrated"] is False
        assert res_retry["workflow_covers_updated"] == 0

    with store.Session() as session:
        setting_versions_after = {
            r.id: r.version for r in session.scalars(select(SettingRow).where(SettingRow.owner_id == OWNER)).all()
        }
        redirs_after = [
            (r.id, r.old_file_id, r.new_file_id, r.version)
            for r in session.scalars(
                select(NativeOutputRedirectRow).where(NativeOutputRedirectRow.owner_id == OWNER)
            ).all()
        ]
    assert setting_versions_after == setting_versions_before
    assert redirs_after == redirs_before


def test_redirect_chain_compression_beyond_max_hops_and_legacy_chains(store_and_repo):
    """Redirect chain compression collapses multi-step encrypt/rekey/decrypt hops and legacy chains to 1 hop."""
    store, repo = store_and_repo
    _seed_output_references(store, repo, OWNER, "id-0")

    # 1. Seed a pre-existing legacy uncompressed chain: legacy-a -> legacy-b -> id-0
    #    Also give legacy-a a custom non-standard row ID to verify unique-(owner, old_file_id) handling!
    now = utcnow()
    with store.Session.begin() as session:
        session.add(
            NativeOutputRedirectRow(
                id="custom-legacy-row-a",
                owner_id=OWNER,
                old_file_id="legacy-a",
                new_file_id="legacy-b",
                state="active",
                data={"old_file_id": "legacy-a", "new_file_id": "legacy-b"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            NativeOutputRedirectRow(
                id="custom-legacy-row-b",
                owner_id=OWNER,
                old_file_id="legacy-b",
                new_file_id="id-0",
                state="active",
                data={"old_file_id": "legacy-b", "new_file_id": "id-0"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )

    # 2. Migrate 8 consecutive hops (exceeding resolve_output_redirect default max_hops=5!)
    chain_ids = [f"id-{i}" for i in range(9)]
    for prev_id, next_id in zip(chain_ids[:-1], chain_ids[1:], strict=True):
        res = dog.migrate_output_references_atomic(
            store,
            OWNER,
            old_file_id=prev_id,
            new_file_id=next_id,
            category="output",
        )
        assert res["changed"] is True
        assert res["redirect_created"] is True

    final_id = chain_ids[-1]
    # Every single historical ID (including legacy-a and legacy-b) must point DIRECTLY to final_id in 1 hop!
    with store.Session() as session:
        rows = session.scalars(
            select(NativeOutputRedirectRow).where(NativeOutputRedirectRow.owner_id == OWNER)
        ).all()
    by_old = {r.old_file_id: r.new_file_id for r in rows}
    expected_olds = {"legacy-a", "legacy-b", *chain_ids[:-1]}
    assert set(by_old.keys()) == expected_olds
    assert len(rows) == len(expected_olds)
    for old_id in expected_olds:
        assert by_old[old_id] == final_id
        # Resolving with max_hops=1 proves 1-hop direct compression!
        assert dog.resolve_output_redirect(store, OWNER, old_id, max_hops=1) == final_id

    # Favorites, ImgBed, attribution, and workflow covers all followed to final_id
    assert final_id in native_outputs._load_favorites(store, OWNER)
    assert native_outputs.get_native_output_imgbed(store, OWNER, final_id) is not None
    assert native_output_attribution.load_attribution_map(store, OWNER)[final_id]["origin"] == "create"
    prefs = native_workflow_prefs.load_prefs(repo, OWNER, ACC_A)
    assert prefs["items"]["comfy:portrait.json"]["cover_asset_id"] == f"native:{final_id}"
    assert prefs["items"]["comfy:portrait.json"]["presets"][0]["cover_asset_id"] == f"native:{final_id}"


def test_redirect_cycle_prevention_and_custom_row_id_update(store_and_repo):
    """Resurrecting a previous ID never creates self-loops or cycles; custom row IDs update in place."""
    store, _ = store_and_repo
    now = utcnow()
    with store.Session.begin() as session:
        session.add(
            NativeOutputRedirectRow(
                id="non-canonical-id-1",
                owner_id=OWNER,
                old_file_id="fid-a",
                new_file_id="fid-b",
                state="active",
                data={"old_file_id": "fid-a", "new_file_id": "fid-b"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )

    # First: updating fid-a -> fid-b2 reuses the existing non-canonical row without IntegrityError
    res_upd = dog.migrate_output_references_atomic(
        store, OWNER, old_file_id="fid-a", new_file_id="fid-b2", category="output"
    )
    assert res_upd["redirect_updated"] is True
    assert dog.resolve_output_redirect(store, OWNER, "fid-a", max_hops=1) == "fid-b2"

    # Second: migrating fid-b2 -> fid-a must delete stale fid-a -> fid-b2 instead of creating fid-a -> fid-a loop!
    res_back = dog.migrate_output_references_atomic(
        store, OWNER, old_file_id="fid-b2", new_file_id="fid-a", category="output"
    )
    assert res_back["redirects_deleted_cycle"] == 1
    assert dog.resolve_output_redirect(store, OWNER, "fid-b2", max_hops=1) == "fid-a"
    assert dog.resolve_output_redirect(store, OWNER, "fid-a", max_hops=1) == "fid-a"


def test_legacy_list_favorites_and_png_scanned_attribution_stub_upgrade(store_and_repo):
    """Legacy list favorites normalize cleanly; rich attribution supersedes an empty png_scanned stub."""
    store, _ = store_and_repo
    # Seed legacy list-shaped favorites
    store.create(
        "settings",
        OWNER,
        {"kind": "native_output_favorites", "ids": ["fid-old", "fid-keep"]},
        record_id=native_outputs._favorites_key(OWNER),
    )
    # Seed attribution where new_file_id already has an empty png_scanned stub from a background scan
    doc = native_output_attribution._load_attr_doc(store, OWNER)
    doc["by_file_id"]["fid-old"] = {
        "workflow_key": "comfy:real.json",
        "origin": "canvas",
        "recorded_at": 100.0,
    }
    doc["by_file_id"]["fid-new"] = {"png_scanned": True, "recorded_at": 200.0}
    native_output_attribution._save_attr_doc(store, OWNER, doc)

    res = dog.migrate_output_references_atomic(
        store, OWNER, old_file_id="fid-old", new_file_id="fid-new", category="output"
    )
    assert res["favorites_migrated"] is True
    assert res["attribution_migrated"] is True
    assert native_outputs._load_favorites(store, OWNER) == {"fid-new", "fid-keep"}
    attr = native_output_attribution.load_attribution_map(store, OWNER)
    assert "fid-old" not in attr
    assert attr["fid-new"]["workflow_key"] == "comfy:real.json"
    assert attr["fid-new"]["origin"] == "canvas"


def test_workflow_prefs_bindings_api_cache_and_workspace_entry_atomic_migration(store_and_repo):
    """Workflow migration updates prefs, bindings, warmup API cache file_id/path, attribution, and workspace entries atomically and scoped by account."""
    store, repo = store_and_repo

    # Seed ACC_A canvas workflow bound to warmup `flux_api.json` + cached warmup API doc + captured canvas API
    native_workflow_prefs.update_prefs(
        repo,
        OWNER,
        {
            "add_category": "Flux",
            "items": [
                {"source": "comfy", "path": "canvas/main.json", "category": "Flux", "favorite": True},
                {"source": "warmup", "path": "flux_api.json", "display_name": "Flux API"},
            ],
        },
        drive_account_id=ACC_A,
    )
    native_workflow_prefs.set_workflow_api_binding(
        repo,
        OWNER,
        "canvas/main.json",
        api_path="flux_api.json",
        canvas_mtime=1234.5,
        drive_account_id=ACC_A,
    )
    native_workflow_prefs.upsert_cached_api_doc(
        repo,
        OWNER,
        "flux_api.json",
        {"1": {"class_type": "KSampler"}},
        file_id="wf-warmup-old",
        modified_at=100.0,
        size_bytes=512,
        drive_account_id=ACC_A,
    )
    native_workflow_prefs.save_captured_canvas_api(
        repo,
        OWNER,
        "canvas/main.json",
        {"1": {"class_type": "KSampler"}},
        drive_account_id=ACC_A,
    )
    # Seed ACC_B with identical workflow names to prove strict account isolation!
    native_workflow_prefs.set_workflow_api_binding(
        repo,
        OWNER,
        "canvas/main.json",
        api_path="flux_api.json",
        drive_account_id=ACC_B,
    )
    native_workflow_prefs.upsert_cached_api_doc(
        repo,
        OWNER,
        "flux_api.json",
        {"1": {"class_type": "KSampler"}},
        file_id="wf-acc-b-untouched",
        drive_account_id=ACC_B,
    )
    # Seed attribution referencing the canvas workflow key
    native_output_attribution.record_prompt_attribution(
        store,
        OWNER,
        "prompt-1",
        workflow_key="comfy:canvas/main.json",
        origin="create",
        drive_account_id=ACC_A,
    )
    attr_doc = native_output_attribution._load_attr_doc(store, OWNER)
    attr_doc["by_file_id"]["out-1"] = {
        "workflow_key": "comfy:canvas/main.json",
        "origin": "create",
        "drive_account_id": ACC_A,
    }
    native_output_attribution._save_attr_doc(store, OWNER, attr_doc)

    # 1. Encrypt warmup workflow in place (same logical path, new Drive file_id) -> updates API cache file_id & workspace entry, NO output redirect!
    res_warmup = dog.migrate_output_references_atomic(
        repo,
        OWNER,
        old_file_id="wf-warmup-old",
        new_file_id="wf-warmup-enc",
        category="warmup",
        drive_account_id=ACC_A,
        native_subdir=SUBDIR,
        workspace_entry={
            "category": "warmup",
            "relpath": "flux_api.json",
            "file_id": "wf-warmup-enc",
            "remote_version": "2",
            "plain_size": 512,
            "plain_sha256": "a" * 64,
            "encrypted": True,
            "key_id": "0123456789abcdef0123456789abcdef",
        },
    )
    assert res_warmup["changed"] is True
    assert res_warmup["redirect_created"] is False
    assert res_warmup["workflow_api_cache_updated"] == 1
    assert res_warmup["workspace_entry_updated"] is True
    assert dog.resolve_output_redirect(store, OWNER, "wf-warmup-old") == "wf-warmup-old"

    cached_a = native_workflow_prefs.get_cached_api_doc(repo, OWNER, "flux_api.json", drive_account_id=ACC_A)
    assert cached_a is not None and cached_a["file_id"] == "wf-warmup-enc"
    # ACC_B untouched!
    cached_b = native_workflow_prefs.get_cached_api_doc(repo, OWNER, "flux_api.json", drive_account_id=ACC_B)
    assert cached_b is not None and cached_b["file_id"] == "wf-acc-b-untouched"

    # 2. Rename warmup workflow path (`flux_api.json` -> `flux_api_restored.json`) -> updates comfy binding, warmup prefs, API cache, and workspace entry atomically
    res_w_rename = dog.migrate_output_references_atomic(
        repo,
        OWNER,
        old_file_id="wf-warmup-enc",
        new_file_id="wf-warmup-dec",
        category="warmup",
        drive_account_id=ACC_A,
        native_subdir=SUBDIR,
        workflow_migration={
            "source": "warmup",
            "old_path": "flux_api.json",
            "new_path": "flux_api_restored.json",
            "modified_at": 200.0,
            "size_bytes": 520,
        },
        workspace_entry={
            "category": "warmup",
            "old_relpath": "flux_api.json",
            "relpath": "flux_api_restored.json",
            "file_id": "wf-warmup-dec",
            "remote_version": "1",
            "encrypted": False,
        },
    )
    assert res_w_rename["changed"] is True
    assert res_w_rename["workflow_prefs_updated"] == 1
    assert res_w_rename["workflow_bindings_updated"] == 1
    assert res_w_rename["workflow_api_cache_updated"] >= 1
    assert res_w_rename["workspace_entry_updated"] is True

    prefs_a = native_workflow_prefs.load_prefs(repo, OWNER, ACC_A)
    assert prefs_a["items"]["comfy:canvas/main.json"]["bound_api_path"] == "flux_api_restored.json"
    assert "warmup:flux_api.json" not in prefs_a["items"]
    assert prefs_a["items"]["warmup:flux_api_restored.json"]["display_name"] == "Flux API"
    # ACC_B binding untouched!
    prefs_b = native_workflow_prefs.load_prefs(repo, OWNER, ACC_B)
    assert prefs_b["items"]["comfy:canvas/main.json"]["bound_api_path"] == "flux_api.json"

    # Re-running warmup rename is completely idempotent!
    res_w_retry = dog.migrate_output_references_atomic(
        repo,
        OWNER,
        old_file_id="wf-warmup-enc",
        new_file_id="wf-warmup-dec",
        category="warmup",
        drive_account_id=ACC_A,
        native_subdir=SUBDIR,
        workflow_migration={
            "source": "warmup",
            "old_path": "flux_api.json",
            "new_path": "flux_api_restored.json",
            "modified_at": 200.0,
            "size_bytes": 520,
        },
        workspace_entry={
            "category": "warmup",
            "old_relpath": "flux_api.json",
            "relpath": "flux_api_restored.json",
            "file_id": "wf-warmup-dec",
            "remote_version": "1",
            "encrypted": False,
        },
    )
    assert res_w_retry["changed"] is False

    # 3. Rename canvas workflow (`canvas/main.json` -> `canvas/main_v2.json`) -> moves prefs, captured canvas API, and rewrites attribution/pending prompts!
    res_c_rename = dog.migrate_output_references_atomic(
        repo,
        OWNER,
        category="workflow",
        drive_account_id=ACC_A,
        workflow_migration={
            "source": "workflow",
            "old_path": "canvas/main.json",
            "new_path": "canvas/main_v2.json",
        },
    )
    assert res_c_rename["workflow_prefs_updated"] == 1
    assert res_c_rename["captured_canvas_api_updated"] == 1
    assert res_c_rename["attribution_migrated"] is True

    prefs_a2 = native_workflow_prefs.load_prefs(repo, OWNER, ACC_A)
    assert "comfy:canvas/main.json" not in prefs_a2["items"]
    assert prefs_a2["items"]["comfy:canvas/main_v2.json"]["bound_api_path"] == "flux_api_restored.json"
    assert native_workflow_prefs.get_captured_canvas_api(repo, OWNER, "canvas/main_v2.json", drive_account_id=ACC_A) is not None
    assert native_output_attribution.load_attribution_map(store, OWNER)["out-1"]["workflow_key"] == "comfy:canvas/main_v2.json"
    assert native_output_attribution._load_pending_doc(store, OWNER)["prompt-1"]["workflow_key"] == "comfy:canvas/main_v2.json"

    # Verify only one workspace entry row exists for warmup in ACC_A
    with store.Session() as session:
        ws_rows = session.scalars(
            select(DriveWorkspaceEntryRow).where(
                DriveWorkspaceEntryRow.owner_id == OWNER,
                DriveWorkspaceEntryRow.account_id == ACC_A,
            )
        ).all()
    assert len(ws_rows) == 1
    assert ws_rows[0].relpath == "flux_api_restored.json"
    assert ws_rows[0].file_id == "wf-warmup-dec"


def test_cross_owner_isolation_and_optional_offloaded_deletion(store_and_repo):
    """Another owner's references & offloaded rows are untouched; delete_offloaded_row_id works atomically."""
    store, repo = store_and_repo
    _seed_output_references(store, repo, OWNER, "shared-fid")
    _seed_output_references(store, repo, OTHER_OWNER, "shared-fid")

    off_id_owner = dog.offloaded_row_id(OWNER, "shared-fid")
    off_id_other = dog.offloaded_row_id(OTHER_OWNER, "shared-fid")
    now = utcnow()
    with store.Session.begin() as session:
        session.add(
            NativeOffloadedOutputRow(
                id=off_id_owner,
                owner_id=OWNER,
                account_id=ACC_A,
                file_id="shared-fid",
                state="offloaded",
                source_created_at=now,
                data={"filename": "a.png"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )
        session.add(
            NativeOffloadedOutputRow(
                id=off_id_other,
                owner_id=OTHER_OWNER,
                account_id=ACC_A,
                file_id="shared-fid",
                state="offloaded",
                source_created_at=now,
                data={"filename": "b.png"},
                version=0,
                created_at=now,
                updated_at=now,
            )
        )

    # Passing OTHER_OWNER's offloaded row ID while migrating OWNER must NOT delete OTHER_OWNER's row!
    res_wrong_off = dog.migrate_output_references_atomic(
        store,
        OWNER,
        old_file_id="shared-fid",
        new_file_id="owner-new-fid",
        delete_offloaded_row_id=off_id_other,
    )
    assert res_wrong_off["offloaded_deleted"] is False
    assert dog.get_offloaded_output(store, OTHER_OWNER, "shared-fid") is not None
    assert dog.get_offloaded_output(store, OWNER, "shared-fid") is not None

    # Passing OWNER's own offloaded row ID deletes it cleanly (even on retry after IDs already migrated)
    res_del = dog.migrate_output_references_atomic(
        store,
        OWNER,
        old_file_id="shared-fid",
        new_file_id="owner-new-fid",
        delete_offloaded_row_id=off_id_owner,
    )
    assert res_del["offloaded_deleted"] is True
    assert dog.get_offloaded_output(store, OWNER, "shared-fid") is None

    # OTHER_OWNER's favorites, imgbed, attribution, covers, redirects, and offloaded row are completely untouched!
    assert "shared-fid" in native_outputs._load_favorites(store, OTHER_OWNER)
    assert native_outputs.get_native_output_imgbed(store, OTHER_OWNER, "shared-fid") is not None
    assert "shared-fid" in native_output_attribution.load_attribution_map(store, OTHER_OWNER)
    assert dog.resolve_output_redirect(store, OTHER_OWNER, "shared-fid") == "shared-fid"
    assert dog.get_offloaded_output(store, OTHER_OWNER, "shared-fid") is not None


def test_atomic_rollback_on_mid_transaction_failure(store_and_repo, monkeypatch):
    """Any exception inside the transaction rolls back ALL mutations (favorites, imgbed, attribution, covers, redirects)."""
    store, repo = store_and_repo
    _seed_output_references(store, repo, OWNER, "fid-atomic-old")

    # Inject a failure right after redirects & settings have been mutated (at the workspace_entry step via session.add)
    orig_session_cls = store.Session

    class _FailingSessionWrapper:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def add(self, obj):
            if isinstance(obj, DriveWorkspaceEntryRow):
                raise RuntimeError("injected DB failure before commit")
            return self._inner.add(obj)

    class _Ctx:
        def __init__(self):
            self._cm = orig_session_cls.begin()

        def __enter__(self):
            return _FailingSessionWrapper(self._cm.__enter__())

        def __exit__(self, exc_type, exc, tb):
            return self._cm.__exit__(exc_type, exc, tb)

    class _FakeSessionFactory:
        def begin(self):
            return _Ctx()

        def __call__(self):
            return orig_session_cls()

    monkeypatch.setattr(store, "Session", _FakeSessionFactory())

    with pytest.raises(RuntimeError, match="injected DB failure before commit"):
        dog.migrate_output_references_atomic(
            store,
            OWNER,
            old_file_id="fid-atomic-old",
            new_file_id="fid-atomic-new",
            category="output",
            drive_account_id=ACC_A,
            workspace_entry={"category": "output", "relpath": "x.png"},
        )

    # Restore real Session factory and confirm ZERO partial state leaked!
    monkeypatch.setattr(store, "Session", orig_session_cls)
    assert "fid-atomic-old" in native_outputs._load_favorites(store, OWNER)
    assert "fid-atomic-new" not in native_outputs._load_favorites(store, OWNER)
    assert native_outputs.get_native_output_imgbed(store, OWNER, "fid-atomic-old") is not None
    assert native_outputs.get_native_output_imgbed(store, OWNER, "fid-atomic-new") is None
    assert "fid-atomic-old" in native_output_attribution.load_attribution_map(store, OWNER)
    assert "fid-atomic-new" not in native_output_attribution.load_attribution_map(store, OWNER)
    assert dog.resolve_output_redirect(store, OWNER, "fid-atomic-old") == "fid-atomic-old"
    prefs = native_workflow_prefs.load_prefs(repo, OWNER, ACC_A)
    assert prefs["items"]["comfy:portrait.json"]["cover_asset_id"] == "native:fid-atomic-old"


def test_input_validation_and_cache_invalidation_helper(store_and_repo, tmp_path, monkeypatch):
    """Invalid arguments fail before touching DB; post-commit cache invalidation cleans stale thumbnails and encrypted cache."""
    store, repo = store_and_repo
    monkeypatch.setenv("DATA_DIR", str(tmp_path))

    with pytest.raises(ValueError, match="owner_id"):
        dog.migrate_output_references_atomic(store, "", old_file_id="a", new_file_id="b")

    with pytest.raises(ValueError, match="both be provided"):
        dog.migrate_output_references_atomic(store, OWNER, old_file_id="a", new_file_id=None)

    with pytest.raises(ValueError, match="drive_account_id"):
        dog.migrate_output_references_atomic(
            store,
            OWNER,
            old_file_id="a",
            new_file_id="b",
            workspace_entry={"category": "workflow", "relpath": "a.json"},
        )

    # No-op when old_file_id == new_file_id
    noop = dog.migrate_output_references_atomic(store, OWNER, old_file_id="same-id", new_file_id="same-id")
    assert noop["changed"] is False

    # Post-commit cache invalidation clears cached thumb/preview files cleanly
    thumb_file = native_outputs._thumb_path(OWNER, "fid-stale", "rev1")
    thumb_file.parent.mkdir(parents=True, exist_ok=True)
    thumb_file.write_bytes(b"fake-webp")
    preview_file = native_outputs._preview_path(OWNER, "fid-stale", "rev1")
    preview_file.parent.mkdir(parents=True, exist_ok=True)
    preview_file.write_bytes(b"fake-preview")

    dog.invalidate_migrated_references_caches(
        repo,
        OWNER,
        old_file_id="fid-stale",
        new_file_id="fid-fresh",
        category="output",
        drive_account_id=ACC_A,
        native_subdir=SUBDIR,
    )
    assert not thumb_file.exists()
    assert not preview_file.exists()


def test_explicit_bound_api_path_create_update_clear_and_legacy_attr_items(store_and_repo):
    """Explicit bound_api_path creates prefs row if absent, updates/clears idempotently, and migrates legacy attribution items."""
    store, repo = store_and_repo

    # 1. Create binding when no native-workflow-prefs-* row exists yet
    res_create = dog.migrate_output_references_atomic(
        repo,
        OWNER,
        category="workflow",
        drive_account_id=ACC_A,
        workflow_migration={
            "source": "comfy",
            "new_path": "fresh/canvas.json",
            "bound_api_path": "fresh/api.json",
            "bound_api_canvas_mtime": 555.5,
            "bound_api_canvas_digest": "a" * 32,
        },
    )
    assert res_create["changed"] is True
    assert res_create["workflow_bindings_updated"] == 1
    prefs = native_workflow_prefs.load_prefs(repo, OWNER, ACC_A)
    assert prefs["items"]["comfy:fresh/canvas.json"]["bound_api_path"] == "fresh/api.json"
    assert prefs["items"]["comfy:fresh/canvas.json"]["bound_api_canvas_digest"] == "a" * 32

    # 2. Repeat exact same explicit binding -> idempotent no-op
    res_same = dog.migrate_output_references_atomic(
        repo,
        OWNER,
        category="workflow",
        drive_account_id=ACC_A,
        workflow_migration={
            "source": "comfy",
            "new_path": "fresh/canvas.json",
            "bound_api_path": "fresh/api.json",
            "bound_api_canvas_mtime": 555.5,
            "bound_api_canvas_digest": "a" * 32,
        },
    )
    assert res_same["changed"] is False

    # 3. Clear binding -> removes default item cleanly
    res_clear = dog.migrate_output_references_atomic(
        repo,
        OWNER,
        category="workflow",
        drive_account_id=ACC_A,
        workflow_migration={
            "source": "comfy",
            "new_path": "fresh/canvas.json",
            "bound_api_path": None,
        },
    )
    assert res_clear["changed"] is True
    assert res_clear["workflow_bindings_updated"] == 1
    assert "comfy:fresh/canvas.json" not in native_workflow_prefs.load_prefs(repo, OWNER, ACC_A)["items"]

    # 4. Legacy attribution row using `items` key still migrates cleanly
    store.create(
        "settings",
        OWNER,
        {"items": {"leg-old": {"workflow_key": "comfy:legacy.json", "origin": "create"}}},
        record_id="native-output-attribution-legacy",
    )
    res_leg = dog.migrate_output_references_atomic(
        store, OWNER, old_file_id="leg-old", new_file_id="leg-new", category="output"
    )
    assert res_leg["attribution_migrated"] is True
    leg_row = store.get("settings", "native-output-attribution-legacy", OWNER)
    assert "leg-old" not in leg_row["items"]
    assert leg_row["items"]["leg-new"]["workflow_key"] == "comfy:legacy.json"

