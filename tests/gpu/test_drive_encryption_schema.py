"""Tests for Alembic 0020 migration and Drive client-side encryption ORM models (Commit 1a)."""

from __future__ import annotations

import importlib.util
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import sqlalchemy as sa
from alembic import command as alembic_command
from alembic.config import Config as AlembicConfig
from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.config import settings as app_settings
from app.db import (
    DriveEncryptionItemRow,
    DriveEncryptionJobRow,
    DriveWorkspaceEntryRow,
    Store,
)
from app.security import decrypt_secret, encrypt_secret
from sqlalchemy import select
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateIndex, CreateTable

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"
MIGRATION_0020_PATH = REPO_ROOT / "migrations" / "versions" / "0020_drive_client_encryption.py"

NEW_TABLES = (
    "drive_encryption_jobs",
    "drive_encryption_items",
    "drive_workspace_entries",
)


def _load_0020_module():
    spec = importlib.util.spec_from_file_location("mig_0020", MIGRATION_0020_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _inspect_schema(engine: sa.Engine) -> dict[str, dict]:
    insp = sa.inspect(engine)
    out: dict[str, dict] = {}
    for table in NEW_TABLES:
        cols = {c["name"]: c["nullable"] for c in insp.get_columns(table)}
        idxs = {
            idx["name"]: (tuple(idx["column_names"]), bool(idx["unique"]))
            for idx in insp.get_indexes(table)
        }
        out[table] = {"columns": cols, "indexes": idxs}
    return out


def test_alembic_0020_revision_fits_postgresql_version_column():
    mod = _load_0020_module()
    assert mod.revision == "0020_drive_client_encryption"
    assert mod.down_revision == "0019_native_external_adoption"
    # Alembic's default alembic_version.version_num is VARCHAR(32) on PostgreSQL.
    assert len(mod.revision) <= 32


def test_alembic_0020_upgrade_downgrade_idempotency_and_orm_parity(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "alembic_0020.db"
    db_url = f"sqlite:///{db_path}"
    monkeypatch.setattr(app_settings, "database_url", db_url)
    cfg = AlembicConfig(str(ALEMBIC_INI))
    cfg.set_main_option("sqlalchemy.url", db_url)

    # 1. Full upgrade from empty DB to 0020 (exercises 0001_initial + 0020 idempotent path)
    alembic_command.upgrade(cfg, "0020_drive_client_encryption")
    engine = sa.create_engine(db_url)
    try:
        assert set(NEW_TABLES) <= set(sa.inspect(engine).get_table_names())

        # 2. Downgrade cleanly to 0019 without touching existing tables
        alembic_command.downgrade(cfg, "0019_native_external_adoption")
        tables_0019 = set(sa.inspect(engine).get_table_names())
        assert "gpu_leases" in tables_0019
        assert "drive_cleanup_jobs" in tables_0019
        assert not (set(NEW_TABLES) & tables_0019)

        # 3. Upgrade 0019 -> 0020 from scratch
        alembic_command.upgrade(cfg, "0020_drive_client_encryption")
        migrated_schema = _inspect_schema(engine)

        # Verify expected columns
        assert {
            "id",
            "owner_id",
            "account_id",
            "subdir",
            "direction",
            "preview_id",
            "idempotency_key",
            "policy_version",
            "target_key_id",
            "scope_json",
            "state",
            "progress_json",
            "lease_token",
            "lease_until",
            "version",
            "created_at",
            "updated_at",
        } == set(migrated_schema["drive_encryption_jobs"]["columns"])

        assert {
            "id",
            "job_id",
            "category",
            "old_file_id",
            "source_version",
            "source_parent_id",
            "source_digest",
            "new_file_id",
            "target_version",
            "target_path",
            "plain_size",
            "plain_sha256",
            "target_digest",
            "target_size",
            "staged_path",
            "upload_session_ref",
            "confirmed_offset",
            "checkpoint",
            "state",
            "error_code",
            "meta_json",
            "created_at",
            "updated_at",
        } == set(migrated_schema["drive_encryption_items"]["columns"])

        assert {
            "id",
            "owner_id",
            "account_id",
            "subdir",
            "category",
            "relpath",
            "file_id",
            "remote_version",
            "remote_md5",
            "plain_size",
            "plain_sha256",
            "encrypted",
            "key_id",
            "supersedes_file_id",
            "supersedes_version",
            "state",
            "conflict_json",
            "deleted_at",
            "meta_json",
            "version",
            "created_at",
            "updated_at",
        } == set(migrated_schema["drive_workspace_entries"]["columns"])

        # 4. Re-running upgrade() directly is idempotent and repairs missing indexes
        mod = _load_0020_module()
        with engine.begin() as conn:
            conn.execute(sa.text("DROP INDEX ix_drive_enc_jobs_preview_id"))
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mod.upgrade()
        assert "ix_drive_enc_jobs_preview_id" in _inspect_schema(engine)["drive_encryption_jobs"]["indexes"]

        # 5. Compare 0020-migrated schema against Store.create_all() ORM schema
        orm_store = Store(f"sqlite:///{tmp_path / 'orm_0020.db'}")
        try:
            orm_schema = _inspect_schema(orm_store.engine)
            assert migrated_schema == orm_schema
        finally:
            orm_store.engine.dispose()

        # 6. Final downgrade back to 0019 succeeds cleanly and is idempotent
        alembic_command.downgrade(cfg, "0019_native_external_adoption")
        assert not (set(NEW_TABLES) & set(sa.inspect(engine).get_table_names()))
        with engine.begin() as conn:
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mod.downgrade()
    finally:
        engine.dispose()


def test_drive_encryption_models_constraints_and_roundtrip(tmp_path: Path):
    store = Store(f"sqlite:///{tmp_path / 'enc_models.db'}")
    try:
        now = datetime.now(timezone.utc)
        lease_until = now + timedelta(minutes=5)

        with store.Session.begin() as session:
            job1 = DriveEncryptionJobRow(
                id="job-1",
                owner_id="owner-a",
                account_id="acc-1",
                subdir="native-comfy",
                direction="encrypt",
                preview_id="prev-1",
                idempotency_key="idem-shared",
                policy_version=2,
                target_key_id="2c72481f53d63ca878a8a8d0eba7916c",
                scope_json={"input_action": "encrypt", "total_files": 3},
                state="queued",
                progress_json={"done": 0, "failed": 0},
                lease_token="tok-1",
                lease_until=lease_until,
            )
            # Same idempotency_key in a different subdir (canary isolation) succeeds
            job_canary = DriveEncryptionJobRow(
                id="job-canary",
                owner_id="owner-a",
                account_id="acc-1",
                subdir="native-comfy-canary",
                direction="decrypt",
                preview_id="prev-2",
                idempotency_key="idem-shared",
                policy_version=1,
                target_key_id=None,
                state="queued",
            )
            # Same idempotency_key for another account or owner succeeds
            job_other_acc = DriveEncryptionJobRow(
                id="job-acc2",
                owner_id="owner-a",
                account_id="acc-2",
                subdir="native-comfy",
                direction="rekey",
                preview_id="prev-3",
                idempotency_key="idem-shared",
                target_key_id="aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            )
            session.add_all([job1, job_canary, job_other_acc])

        # Duplicate idempotency_key within same (owner_id, account_id, subdir) is rejected
        with pytest.raises(IntegrityError):
            with store.Session.begin() as session:
                session.add(
                    DriveEncryptionJobRow(
                        id="job-dup",
                        owner_id="owner-a",
                        account_id="acc-1",
                        subdir="native-comfy",
                        direction="encrypt",
                        preview_id="prev-9",
                        idempotency_key="idem-shared",
                    )
                )

        # DriveEncryptionItemRow: encrypted upload_session_ref, 64-bit sizes, job-scoped uniqueness
        raw_session_uri = "https://www.googleapis.com/upload/drive/v3/files?uploadType=resumable&upload_id=ADPycd_test_" + ("x" * 600)
        enc_session_ref = encrypt_secret(raw_session_uri)
        large_size = 5 * 1024 * 1024 * 1024  # 5 GiB (> 32-bit signed int max)

        with store.Session.begin() as session:
            item1 = DriveEncryptionItemRow(
                id="item-1",
                job_id="job-1",
                category="output",
                old_file_id="drive-file-001",
                source_version="12",
                source_parent_id="folder-out",
                source_digest="d41d8cd98f00b204e9800998ecf8427e",
                new_file_id="drive-enc-001",
                target_version="1",
                target_path="output/_enc/2026-12/uuid.cgsenc",
                plain_size=large_size,
                plain_sha256="a" * 64,
                target_digest="b" * 64,
                target_size=large_size + 4096,
                staged_path="/var/lib/studio/tmp/enc/job-1/item-1.cgsenc",
                upload_session_ref=enc_session_ref,
                confirmed_offset=large_size - 65536,
                checkpoint="uploaded",
                state="running",
            )
            # Same old_file_id in another job is allowed
            item_other_job = DriveEncryptionItemRow(
                id="item-other-job",
                job_id="job-canary",
                category="output",
                old_file_id="drive-file-001",
            )
            session.add_all([item1, item_other_job])

        # Duplicate (job_id, old_file_id) is rejected
        with pytest.raises(IntegrityError):
            with store.Session.begin() as session:
                session.add(
                    DriveEncryptionItemRow(
                        id="item-dup",
                        job_id="job-1",
                        category="output",
                        old_file_id="drive-file-001",
                    )
                )

        with store.Session() as session:
            loaded_item = session.get(DriveEncryptionItemRow, "item-1")
            assert loaded_item is not None
            assert loaded_item.plain_size == large_size
            assert loaded_item.confirmed_offset == large_size - 65536
            assert loaded_item.upload_session_ref == enc_session_ref
            assert decrypt_secret(loaded_item.upload_session_ref) == raw_session_uri

        # DriveWorkspaceEntryRow: scoped (owner, account, subdir, category, relpath) uniqueness
        with store.Session.begin() as session:
            ws1 = DriveWorkspaceEntryRow(
                id="ws-1",
                owner_id="owner-a",
                account_id="acc-1",
                subdir="native-comfy",
                category="workflow",
                relpath="portraits/flux.json",
                file_id="drive-wf-enc-1",
                remote_version="7",
                plain_size=12345,
                plain_sha256="c" * 64,
                encrypted=True,
                key_id="2c72481f53d63ca878a8a8d0eba7916c",
                supersedes_file_id="drive-wf-plain-1",
                supersedes_version="6",
                state="active",
                meta_json={"mime": "application/json"},
            )
            # Same relpath in archived category succeeds
            ws_archived = DriveWorkspaceEntryRow(
                id="ws-2",
                owner_id="owner-a",
                account_id="acc-1",
                subdir="native-comfy",
                category="archived",
                relpath="portraits/flux.json",
                file_id="drive-wf-arch-1",
                encrypted=False,
                state="conflict",
                conflict_json={"reason": "external_modification"},
            )
            session.add_all([ws1, ws_archived])

        with pytest.raises(IntegrityError):
            with store.Session.begin() as session:
                session.add(
                    DriveWorkspaceEntryRow(
                        id="ws-dup",
                        owner_id="owner-a",
                        account_id="acc-1",
                        subdir="native-comfy",
                        category="workflow",
                        relpath="portraits/flux.json",
                        file_id="drive-wf-enc-2",
                    )
                )

        with store.Session() as session:
            loaded_ws = session.get(DriveWorkspaceEntryRow, "ws-1")
            assert loaded_ws is not None
            assert loaded_ws.encrypted is True
            assert loaded_ws.supersedes_file_id == "drive-wf-plain-1"
            assert loaded_ws.supersedes_version == "6"
    finally:
        store.engine.dispose()


def test_postgresql_and_sqlite_ddl_and_query_compilation(monkeypatch, capsys):
    pg_dialect = postgresql.dialect()
    sqlite_dialect = sqlite.dialect()

    for model in (DriveEncryptionJobRow, DriveEncryptionItemRow, DriveWorkspaceEntryRow):
        table = model.__table__
        for dialect in (sqlite_dialect, pg_dialect):
            create_sql = str(CreateTable(table).compile(dialect=dialect))
            assert table.name in create_sql
            for idx in table.indexes:
                idx_sql = str(CreateIndex(idx).compile(dialect=dialect))
                assert idx.name in idx_sql

        pg_create = str(CreateTable(table).compile(dialect=pg_dialect))
        assert "TIMESTAMP WITH TIME ZONE" in pg_create
        if model in (DriveEncryptionItemRow, DriveWorkspaceEntryRow):
            assert "BIGINT" in pg_create
        if model is DriveWorkspaceEntryRow:
            assert "BOOLEAN" in pg_create

    # Also execute Alembic 0020 upgrade & downgrade in PostgreSQL offline SQL mode
    monkeypatch.setattr(app_settings, "database_url", "postgresql://user:pass@localhost/studio")
    capsys.readouterr()
    cfg_up = AlembicConfig(str(ALEMBIC_INI))
    alembic_command.upgrade(cfg_up, "0019_native_external_adoption:0020_drive_client_encryption", sql=True)
    pg_up_sql = capsys.readouterr().out
    assert "CREATE TABLE drive_encryption_jobs" in pg_up_sql
    assert "CREATE TABLE drive_encryption_items" in pg_up_sql
    assert "CREATE TABLE drive_workspace_entries" in pg_up_sql
    assert "CREATE UNIQUE INDEX uq_drive_enc_jobs_scope_idempotency" in pg_up_sql
    assert "CREATE UNIQUE INDEX uq_drive_enc_items_job_old_file" in pg_up_sql
    assert "CREATE UNIQUE INDEX uq_drive_ws_entries_scope_cat_path" in pg_up_sql
    assert "TIMESTAMP WITH TIME ZONE" in pg_up_sql
    assert "BIGINT" in pg_up_sql
    assert "BOOLEAN DEFAULT false" in pg_up_sql
    assert "0020_drive_client_encryption" in pg_up_sql

    cfg_down = AlembicConfig(str(ALEMBIC_INI))
    alembic_command.downgrade(cfg_down, "0020_drive_client_encryption:0019_native_external_adoption", sql=True)
    pg_down_sql = capsys.readouterr().out
    assert "DROP TABLE drive_workspace_entries" in pg_down_sql
    assert "DROP TABLE drive_encryption_items" in pg_down_sql
    assert "DROP TABLE drive_encryption_jobs" in pg_down_sql

    # Compile representative ORM queries under PostgreSQL dialect
    now = datetime.now(timezone.utc)
    queries = [
        select(DriveEncryptionJobRow).where(
            DriveEncryptionJobRow.owner_id == "u1",
            DriveEncryptionJobRow.account_id == "a1",
            DriveEncryptionJobRow.subdir == "native-comfy",
            DriveEncryptionJobRow.state.in_(("queued", "running", "paused")),
        ),
        select(DriveEncryptionJobRow).where(
            DriveEncryptionJobRow.state == "running",
            DriveEncryptionJobRow.lease_until < now,
        ),
        select(DriveEncryptionItemRow).where(
            DriveEncryptionItemRow.job_id == "j1",
            DriveEncryptionItemRow.state == "pending",
        ),
        select(DriveWorkspaceEntryRow).where(
            DriveWorkspaceEntryRow.owner_id == "u1",
            DriveWorkspaceEntryRow.account_id == "a1",
            DriveWorkspaceEntryRow.subdir == "native-comfy",
            DriveWorkspaceEntryRow.encrypted.is_(True),
            DriveWorkspaceEntryRow.key_id == "2c72481f53d63ca878a8a8d0eba7916c",
        ),
    ]
    for stmt in queries:
        sql = str(stmt.compile(dialect=pg_dialect))
        assert "SELECT" in sql
        assert "json_extract" not in sql
