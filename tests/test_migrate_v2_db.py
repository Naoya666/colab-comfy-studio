from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from app.db import Store
from app.gpu.repository import Repository

REPO_ROOT = Path(__file__).resolve().parents[1]
MIGRATE_SCRIPT = REPO_ROOT / "scripts" / "migrate_v2_db.py"


def _seed_v1_database(db_path: Path) -> None:
    """Create a realistic v1 studio.db containing retained + retired tables and rows."""
    store = Store(f"sqlite:///{db_path}")
    Repository(store)
    fixed_prompt_sha = hashlib.sha256(b"fixed-prompts:owner:proj-1:wf-1").hexdigest()
    unrelated_sha = hashlib.sha256(b"native-other:owner:item-1").hexdigest()
    store.create("settings", "owner", {"id": "creation-workflow-prefs:owner", "items": {}}, record_id="creation-workflow-prefs:owner")
    store.create("settings", "owner", {"items": {"wf-1": {"family": "Flux"}}}, record_id="creation-workflow-prefs-0123456789abcdef0123456789abcdef")
    store.create("settings", "owner", {"account_id": "acc-1", "path_code": "secret"}, record_id="creation-api:owner")
    store.create("settings", "owner", {"mode": "e2ee"}, record_id="creation-output-transport:owner")
    store.create("settings", "owner", {"id": "fixed-prompts:proj-1:wf-1", "positive": {"text": "old"}}, record_id="fixed-prompts:proj-1:wf-1")
    store.create(
        "settings",
        "owner",
        {
            "kind": "fixed_prompts",
            "project_id": "proj-1",
            "workflow_id": "wf-1",
            "positive": {"enabled": True, "text": "masterpiece", "position": "prefix", "separator": "comma"},
            "negative": {"enabled": True, "text": "", "position": "prefix", "separator": "comma"},
        },
        record_id=fixed_prompt_sha,
    )
    store.create("settings", "owner", {"id": "telegram_notify", "enabled": True, "chat_id": "12345"}, record_id="telegram_notify")
    store.create("settings", "owner", {"account_id": "acc-1", "path_code": "native-ok"}, record_id="native-api:owner")
    store.create("settings", "owner", {"items": {"comfy:a.json": {"category": "Flux"}}}, record_id="native-workflow-prefs-0123456789abcdef0123456789abcdef")
    store.create("settings", "owner", {"kind": "custom_retained", "value": 1}, record_id=unrelated_sha)
    store.create(
        "gpu_instances",
        "owner",
        {
            "id": "inst-cpu-1",
            "instance_id": "inst-cpu-1",
            "instance_pool": "ephemeral",
            "model_transfer": True,
            "state": "deleted",
            "creation_runtime": {"process": "comfy"},
            "transfer_state": {"phase": "done"},
        },
        record_id="inst-cpu-1",
    )
    store.create(
        "gpu_instances",
        "owner",
        {
            "id": "inst-native-1",
            "instance_id": "inst-native-1",
            "instance_pool": "native",
            "state": "transferring",
            "transfer_to_pool": "creation",
        },
        record_id="inst-native-1",
    )
    assert store.get("gpu_instances", "inst-cpu-1", "owner") is not None
    store.engine.dispose()

    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute(
            "INSERT INTO gpu_jobs (id, owner_id, project_id, state, version, data, idempotency_key, body_hash, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)",
            (
                "job-rev-1",
                "owner",
                "proj-1",
                "completed",
                0,
                json.dumps(
                    {
                        "id": "job-rev-1",
                        "job_kind": "image_reverse",
                        "instance_pool": "creation",
                        "creation_key_id": "ck-1",
                        "state": "completed",
                    }
                ),
                "idem-rev-1",
                "hash-rev-1",
            ),
        )
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS creation_api_keys (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                name TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gpu_models (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gpu_workflows (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gpu_batches (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gpu_presets (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS gpu_model_dependencies (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS projects (
                id TEXT PRIMARY KEY,
                owner_id TEXT NOT NULL,
                data TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS alembic_version (
                version_num VARCHAR(32) NOT NULL
            );
            """
        )
        conn.execute("INSERT INTO creation_api_keys VALUES ('ck-1', 'owner', 'old key')")
        conn.execute("INSERT INTO gpu_models VALUES ('m-1', 'owner', '{}')")
        conn.execute("INSERT INTO gpu_workflows VALUES ('w-1', 'owner', '{}')")
        conn.execute("INSERT INTO gpu_batches VALUES ('b-1', 'owner', '{}')")
        conn.execute("INSERT INTO gpu_presets VALUES ('p-1', 'owner', '{}')")
        conn.execute("INSERT INTO projects VALUES ('proj-1', 'owner', '{\"title\": \"My Native Project\"}')")
        conn.execute("DELETE FROM alembic_version")
        conn.execute("INSERT INTO alembic_version VALUES ('0012_recovery_plans')")
        conn.commit()
    finally:
        conn.close()


def _run_cli(*args: str) -> dict:
    proc = subprocess.run(
        [sys.executable, str(MIGRATE_SCRIPT), *args, "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


def test_migrate_v2_dry_run_does_not_modify_source(tmp_path: Path):
    src = tmp_path / "studio-v1.db"
    _seed_v1_database(src)

    report = _run_cli("--source", str(src), "--dry-run")
    assert report["dry_run"] is True
    assert set(report["retired_tables_dropped"].keys()) == {
        "creation_api_keys",
        "gpu_models",
        "gpu_workflows",
        "gpu_batches",
        "gpu_presets",
        "gpu_model_dependencies",
        "projects",
    }
    assert report["retired_settings_dropped"] == 6
    assert report["tables_migrated"]["settings"] >= 4

    # Confirm source database is completely untouched
    conn = sqlite3.connect(str(src))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "gpu_workflows" in tables
        assert "creation_api_keys" in tables
    finally:
        conn.close()


def test_migrate_v2_target_cleans_and_boots_cleanly(tmp_path: Path):
    src = tmp_path / "studio-v1.db"
    dst = tmp_path / "studio-v2.db"
    _seed_v1_database(src)

    report = _run_cli("--source", str(src), "--target", str(dst))
    assert report["dry_run"] is False
    assert dst.is_file()
    assert report["alembic_revision"] == "0015_v2_cleanup"
    assert report["rows_normalized"]["gpu_instances"] == 2
    assert report["rows_normalized"]["gpu_jobs"] == 1

    conn = sqlite3.connect(str(dst))
    try:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for retired in ("creation_api_keys", "gpu_models", "gpu_workflows", "gpu_batches", "gpu_presets", "gpu_model_dependencies", "projects"):
            assert retired not in tables
        assert "gpu_instances" in tables

        fixed_prompt_sha = hashlib.sha256(b"fixed-prompts:owner:proj-1:wf-1").hexdigest()
        unrelated_sha = hashlib.sha256(b"native-other:owner:item-1").hexdigest()
        setting_ids = {r[0] for r in conn.execute("SELECT id FROM settings")}
        assert "telegram_notify" in setting_ids
        assert "native-api:owner" in setting_ids
        assert "native-workflow-prefs-0123456789abcdef0123456789abcdef" in setting_ids
        assert unrelated_sha in setting_ids
        assert "creation-workflow-prefs:owner" not in setting_ids
        assert "creation-workflow-prefs-0123456789abcdef0123456789abcdef" not in setting_ids
        assert "creation-api:owner" not in setting_ids
        assert "creation-output-transport:owner" not in setting_ids
        assert "fixed-prompts:proj-1:wf-1" not in setting_ids
        assert fixed_prompt_sha not in setting_ids

        cpu_inst = json.loads(conn.execute("SELECT data FROM gpu_instances WHERE id='inst-cpu-1'").fetchone()[0])
        assert cpu_inst["instance_pool"] == "cpu_transfer"
        assert "creation_runtime" not in cpu_inst
        assert "transfer_state" not in cpu_inst

        native_inst_row = conn.execute("SELECT state, data FROM gpu_instances WHERE id='inst-native-1'").fetchone()
        assert native_inst_row[0] == "unknown"
        native_inst = json.loads(native_inst_row[1])
        assert native_inst["state"] == "unknown"
        assert "transfer_to_pool" not in native_inst

        rev_job = json.loads(conn.execute("SELECT data FROM gpu_jobs WHERE id='job-rev-1'").fetchone()[0])
        assert rev_job["instance_pool"] == "reverse"
        assert "creation_key_id" not in rev_job

        rev = conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]
        assert rev == "0015_v2_cleanup"
    finally:
        conn.close()

    # Verify Store + Repository boots cleanly against migrated v2 DB
    store = Store(f"sqlite:///{dst}")
    Repository(store)
    inst = store.get("gpu_instances", "inst-cpu-1", "owner")
    assert inst is not None and inst["instance_pool"] == "cpu_transfer"
    store.engine.dispose()


def test_migrate_v2_in_place_creates_backup(tmp_path: Path):
    src = tmp_path / "studio.db"
    _seed_v1_database(src)

    report = _run_cli("--source", str(src), "--in-place")
    assert report["dry_run"] is False
    backup_path = Path(report["backup"])
    assert backup_path.is_file()

    # Backup still has v1 tables; migrated source does not
    b_conn = sqlite3.connect(str(backup_path))
    s_conn = sqlite3.connect(str(src))
    try:
        b_tables = {r[0] for r in b_conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        s_tables = {r[0] for r in s_conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert "gpu_workflows" in b_tables
        assert "gpu_workflows" not in s_tables
    finally:
        b_conn.close()
        s_conn.close()


def test_migrate_v2_reports_legacy_studio_media_assets_warning(tmp_path: Path):
    src = tmp_path / "studio-media-v1.db"
    _seed_v1_database(src)
    store = Store(f"sqlite:///{src}")
    store.create("assets", "owner", {"source_job_id": "job-1", "mime": "image/png"}, project_id="proj-1", record_id="a-img-1")
    store.create("assets", "owner", {"source_job_id": "job-2", "mime": "application/json"}, project_id="proj-1", record_id="a-diag-1")
    store.create("assets", "owner", {"mime": "image/png"}, project_id="proj-1", record_id="a-ref-1")
    store.engine.dispose()

    report = _run_cli("--source", str(src), "--dry-run")
    assert report["legacy_studio_media_assets"] == 1

    proc = subprocess.run(
        [sys.executable, str(MIGRATE_SCRIPT), "--source", str(src), "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "api")},
    )
    assert "Studio 作品" in proc.stdout
    assert "docs/MIGRATION_V2.md" in proc.stdout
