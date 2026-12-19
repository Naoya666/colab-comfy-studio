"""Tests for Alembic 0021 migration and cross-account Drive migration ORM models (Phase 0)."""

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
    DriveAccountMigrationAttemptRow,
    DriveAccountMigrationCommandRow,
    DriveAccountMigrationGuardRow,
    DriveAccountMigrationItemRow,
    DriveAccountMigrationJobRow,
    DriveAccountMigrationPreviewRow,
    DriveAccountMigrationRefRow,
    DriveOutputLocationRow,
    Store,
)
from app.security import decrypt_secret, encrypt_secret
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.exc import IntegrityError
from sqlalchemy.schema import CreateIndex, CreateTable

REPO_ROOT = Path(__file__).resolve().parents[2]
ALEMBIC_INI = REPO_ROOT / "alembic.ini"
MIGRATION_0021_PATH = REPO_ROOT / "migrations" / "versions" / "0021_drive_account_migration.py"

NEW_TABLES = (
    "drive_account_migration_previews",
    "drive_account_migration_jobs",
    "drive_account_migration_items",
    "drive_account_migration_refs",
    "drive_account_migration_attempts",
    "drive_account_migration_guards",
    "drive_account_migration_commands",
    "drive_output_locations",
)


def _load_0021_module():
    spec = importlib.util.spec_from_file_location("mig_0021", MIGRATION_0021_PATH)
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


def test_alembic_0021_revision_fits_postgresql_version_column():
    mod = _load_0021_module()
    assert mod.revision == "0021_drive_account_migration"
    assert mod.down_revision == "0020_drive_client_encryption"
    assert len(mod.revision) <= 32


def test_alembic_0021_upgrade_downgrade_idempotency_and_orm_parity(tmp_path: Path, monkeypatch):
    db_path = tmp_path / "alembic_0021.db"
    db_url = f"sqlite:///{db_path}"
    monkeypatch.setattr(app_settings, "database_url", db_url)
    cfg = AlembicConfig(str(ALEMBIC_INI))
    cfg.set_main_option("sqlalchemy.url", db_url)

    # 1. Full upgrade to head (0021)
    alembic_command.upgrade(cfg, "0021_drive_account_migration")
    engine = sa.create_engine(db_url)
    try:
        assert set(NEW_TABLES) <= set(sa.inspect(engine).get_table_names())

        # 2. Downgrade cleanly to 0020 without touching existing tables
        alembic_command.downgrade(cfg, "0020_drive_client_encryption")
        tables_0020 = set(sa.inspect(engine).get_table_names())
        assert "drive_encryption_jobs" in tables_0020
        assert "drive_workspace_entries" in tables_0020
        assert not (set(NEW_TABLES) & tables_0020)

        # 3. Upgrade 0020 -> 0021 from scratch
        alembic_command.upgrade(cfg, "0021_drive_account_migration")
        migrated_schema = _inspect_schema(engine)

        # 4. Re-running upgrade() directly is idempotent and repairs dropped indexes
        mod = _load_0021_module()
        with engine.begin() as conn:
            conn.execute(sa.text("DROP INDEX ix_drive_acct_mig_previews_job_id"))
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mod.upgrade()
        assert (
            "ix_drive_acct_mig_previews_job_id"
            in _inspect_schema(engine)["drive_account_migration_previews"]["indexes"]
        )

        # 5. Compare 0021-migrated schema against Store.create_all() ORM schema
        orm_store = Store(f"sqlite:///{tmp_path / 'orm_0021.db'}")
        try:
            orm_schema = _inspect_schema(orm_store.engine)
            assert migrated_schema == orm_schema
        finally:
            orm_store.engine.dispose()

        # 6. Final downgrade back to 0020 is clean and idempotent
        alembic_command.downgrade(cfg, "0020_drive_client_encryption")
        assert not (set(NEW_TABLES) & set(sa.inspect(engine).get_table_names()))
        with engine.begin() as conn:
            ctx = MigrationContext.configure(conn)
            with Operations.context(ctx):
                mod.downgrade()
    finally:
        engine.dispose()


def test_0021_postgresql_and_sqlite_ddl_compilation():
    models = (
        DriveAccountMigrationPreviewRow,
        DriveAccountMigrationJobRow,
        DriveAccountMigrationItemRow,
        DriveAccountMigrationRefRow,
        DriveAccountMigrationAttemptRow,
        DriveAccountMigrationGuardRow,
        DriveAccountMigrationCommandRow,
        DriveOutputLocationRow,
    )
    for dialect in (sqlite.dialect(), postgresql.dialect()):
        for model in models:
            table = model.__table__
            ddl = str(CreateTable(table).compile(dialect=dialect))
            assert table.name in ddl
            for idx in table.indexes:
                idx_ddl = str(CreateIndex(idx).compile(dialect=dialect))
                assert idx.name in idx_ddl


def test_0021_orm_constraints_and_secret_roundtrip(tmp_path: Path):
    store = Store(f"sqlite:///{tmp_path / 'mig_orm.db'}")
    try:
        now = datetime.now(timezone.utc)
        with store.Session.begin() as session:
            session.add(
                DriveAccountMigrationPreviewRow(
                    id="prev-1",
                    owner_id="owner-1",
                    kind="initial",
                    expires_at=now + timedelta(minutes=15),
                    snapshot_digest="digest-1",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveAccountMigrationJobRow(
                    id="job-1",
                    owner_id="owner-1",
                    preview_id="prev-1",
                    idempotency_key="idem-1",
                    request_hash="hash-1",
                    source_account_id="acct-a",
                    target_account_id="acct-b",
                    subdir="native-comfy",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveAccountMigrationItemRow(
                    id="item-1",
                    preview_id="prev-1",
                    job_id="job-1",
                    owner_id="owner-1",
                    old_file_id="old-f1",
                    bucket="native_outputs",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveAccountMigrationRefRow(
                    id="ref-1",
                    preview_id="prev-1",
                    job_id="job-1",
                    owner_id="owner-1",
                    item_id="item-1",
                    entity_type="favorite",
                    entity_id="old-f1",
                    role="output",
                    action="migrate",
                    created_at=now,
                    updated_at=now,
                )
            )
            enc_uri = encrypt_secret("https://www.googleapis.com/upload/drive/v3/files?upload_id=secret-123")
            session.add(
                DriveAccountMigrationAttemptRow(
                    id="att-1",
                    item_id="item-1",
                    job_id="job-1",
                    owner_id="owner-1",
                    attempt=1,
                    lease_epoch=1,
                    upload_session_ref=enc_uri,
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveAccountMigrationGuardRow(
                    owner_id="owner-1",
                    job_id="job-1",
                    source_account_id="acct-a",
                    target_account_id="acct-b",
                    subdir="native-comfy",
                    guard_phase="active",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveAccountMigrationCommandRow(
                    id="cmd-1",
                    owner_id="owner-1",
                    idempotency_key="idem-1",
                    action="create_job",
                    request_hash="hash-1",
                    job_id="job-1",
                    state="completed",
                    created_at=now,
                    updated_at=now,
                )
            )
            session.add(
                DriveOutputLocationRow(
                    id="loc-1",
                    owner_id="owner-1",
                    file_id="new-f1",
                    account_id="acct-b",
                    subdir="native-comfy",
                    created_at=now,
                    updated_at=now,
                )
            )

        with store.Session() as session:
            att = session.get(DriveAccountMigrationAttemptRow, "att-1")
            assert att is not None
            assert att.upload_session_ref is not None
            assert "secret-123" not in att.upload_session_ref
            assert decrypt_secret(att.upload_session_ref).endswith("upload_id=secret-123")

        # Unique owner guard blocks second concurrent guard row for same owner
        with pytest.raises(IntegrityError):
            with store.Session.begin() as session:
                session.add(
                    DriveAccountMigrationGuardRow(
                        owner_id="owner-1",
                        job_id="job-1",
                        source_account_id="acct-a",
                        target_account_id="acct-b",
                        subdir="native-comfy",
                        guard_phase="active",
                        created_at=now,
                        updated_at=now,
                    )
                )
    finally:
        store.engine.dispose()
