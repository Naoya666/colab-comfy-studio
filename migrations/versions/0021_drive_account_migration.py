"""Add cross-account Google Drive migration tables and durable output location index."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0021_drive_account_migration"
down_revision = "0020_drive_client_encryption"
branch_labels = None
depends_on = None


def _ensure_index(
    inspector: sa.Inspector | None,
    table_name: str,
    index_name: str,
    columns: list[str],
    *,
    unique: bool = False,
) -> None:
    existing_indexes = (
        {idx["name"] for idx in inspector.get_indexes(table_name)}
        if inspector is not None
        else set()
    )
    if index_name not in existing_indexes:
        op.create_index(index_name, table_name, columns, unique=unique)


def upgrade() -> None:
    offline = bool(op.get_context().as_sql)
    bind = None if offline else op.get_bind()
    inspector = None if offline else sa.inspect(bind)
    existing = set() if inspector is None else set(inspector.get_table_names())

    if "drive_account_migration_previews" not in existing:
        op.create_table(
            "drive_account_migration_previews",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column("kind", sa.String(32), nullable=False),
            sa.Column("job_id", sa.String(64), nullable=True),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("snapshot_digest", sa.String(128), nullable=False),
            sa.Column("scope_json", sa.JSON(), nullable=True),
            sa.Column("options_json", sa.JSON(), nullable=True),
            sa.Column("report_json", sa.JSON(), nullable=True),
            sa.Column("state", sa.String(32), nullable=False, server_default="ready"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_account_migration_previews",
        "ix_drive_acct_mig_previews_owner_kind_created",
        ["owner_id", "kind", "created_at"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_previews",
        "ix_drive_acct_mig_previews_owner_expires",
        ["owner_id", "expires_at"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_previews",
        "ix_drive_acct_mig_previews_job_id",
        ["job_id"],
    )

    if "drive_account_migration_jobs" not in existing:
        op.create_table(
            "drive_account_migration_jobs",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column(
                "preview_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_previews.id"),
                nullable=False,
            ),
            sa.Column("idempotency_key", sa.String(200), nullable=False),
            sa.Column("request_hash", sa.String(128), nullable=False),
            sa.Column("source_account_id", sa.String(128), nullable=False),
            sa.Column("target_account_id", sa.String(128), nullable=False),
            sa.Column("subdir", sa.String(256), nullable=False),
            sa.Column("source_identity_json", sa.JSON(), nullable=True),
            sa.Column("target_identity_json", sa.JSON(), nullable=True),
            sa.Column("topology_json", sa.JSON(), nullable=True),
            sa.Column("options_json", sa.JSON(), nullable=True),
            sa.Column("progress_json", sa.JSON(), nullable=True),
            sa.Column("key_prep_json", sa.JSON(), nullable=True),
            sa.Column("publish_guard_json", sa.JSON(), nullable=True),
            sa.Column("cutover_summary_json", sa.JSON(), nullable=True),
            sa.Column("cutover_committed_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("validation_json", sa.JSON(), nullable=True),
            sa.Column("finalization_json", sa.JSON(), nullable=True),
            sa.Column("phase_mode", sa.String(32), nullable=False, server_default="standard"),
            sa.Column("paused_from_state", sa.String(32), nullable=True),
            sa.Column("state", sa.String(32), nullable=False, server_default="queued"),
            sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("lease_epoch", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("lease_token", sa.String(128), nullable=True),
            sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_account_migration_jobs",
        "uq_drive_acct_mig_jobs_owner_idempotency",
        ["owner_id", "idempotency_key"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_account_migration_jobs",
        "uq_drive_acct_mig_jobs_preview_id",
        ["preview_id"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_account_migration_jobs",
        "ix_drive_acct_mig_jobs_owner_state",
        ["owner_id", "state"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_jobs",
        "ix_drive_acct_mig_jobs_state_lease",
        ["state", "lease_until"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_jobs",
        "ix_drive_acct_mig_jobs_owner_created",
        ["owner_id", "created_at"],
    )

    if "drive_account_migration_items" not in existing:
        op.create_table(
            "drive_account_migration_items",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column(
                "preview_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_previews.id"),
                nullable=False,
            ),
            sa.Column(
                "job_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_jobs.id"),
                nullable=True,
            ),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column("old_file_id", sa.String(200), nullable=False),
            sa.Column("bucket", sa.String(64), nullable=False),
            sa.Column("category", sa.String(32), nullable=True),
            sa.Column("group_id", sa.String(128), nullable=True),
            sa.Column("source_parent_id", sa.String(200), nullable=True),
            sa.Column("source_name", sa.Text(), nullable=True),
            sa.Column("source_relpath", sa.Text(), nullable=True),
            sa.Column("source_version", sa.String(128), nullable=True),
            sa.Column("source_revision", sa.String(128), nullable=True),
            sa.Column("source_digest", sa.String(128), nullable=True),
            sa.Column("source_size", sa.BigInteger(), nullable=True),
            sa.Column("source_key_id", sa.String(64), nullable=True),
            sa.Column("source_encrypted", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("target_path", sa.Text(), nullable=True),
            sa.Column("new_file_id", sa.String(200), nullable=True),
            sa.Column("target_parent_id", sa.String(200), nullable=True),
            sa.Column("target_parent_chain_json", sa.JSON(), nullable=True),
            sa.Column("target_version", sa.String(128), nullable=True),
            sa.Column("target_digest", sa.String(128), nullable=True),
            sa.Column("target_size", sa.BigInteger(), nullable=True),
            sa.Column("target_key_id", sa.String(64), nullable=True),
            sa.Column("plain_sha256", sa.String(64), nullable=True),
            sa.Column("plain_size", sa.BigInteger(), nullable=True),
            sa.Column("target_origin", sa.String(32), nullable=True),
            sa.Column("effective_transport", sa.String(32), nullable=True),
            sa.Column("checkpoint", sa.String(32), nullable=False, server_default="pending"),
            sa.Column("state", sa.String(32), nullable=False, server_default="pending"),
            sa.Column("error_code", sa.String(128), nullable=True),
            sa.Column("cleanup_eligible", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("publish_evidence_json", sa.JSON(), nullable=True),
            sa.Column("trash_evidence_json", sa.JSON(), nullable=True),
            sa.Column("meta_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_account_migration_items",
        "uq_drive_acct_mig_items_preview_old_file",
        ["preview_id", "old_file_id"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_account_migration_items",
        "ix_drive_acct_mig_items_job_bucket_ckpt",
        ["job_id", "bucket", "checkpoint"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_items",
        "ix_drive_acct_mig_items_job_state",
        ["job_id", "state"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_items",
        "ix_drive_acct_mig_items_old_file_id",
        ["old_file_id"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_items",
        "ix_drive_acct_mig_items_new_file_id",
        ["new_file_id"],
    )

    if "drive_account_migration_refs" not in existing:
        op.create_table(
            "drive_account_migration_refs",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column(
                "preview_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_previews.id"),
                nullable=False,
            ),
            sa.Column(
                "job_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_jobs.id"),
                nullable=True,
            ),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column(
                "item_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_items.id"),
                nullable=True,
            ),
            sa.Column("entity_type", sa.String(64), nullable=False),
            sa.Column("entity_id", sa.String(256), nullable=False),
            sa.Column("role", sa.String(64), nullable=False),
            sa.Column("group_id", sa.String(128), nullable=True),
            sa.Column("expected_version", sa.String(128), nullable=True),
            sa.Column("action", sa.String(64), nullable=False),
            sa.Column("mapping_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_account_migration_refs",
        "uq_drive_acct_mig_refs_preview_entity",
        ["preview_id", "entity_type", "entity_id", "role"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_account_migration_refs",
        "ix_drive_acct_mig_refs_job_entity",
        ["job_id", "entity_type"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_refs",
        "ix_drive_acct_mig_refs_item_id",
        ["item_id"],
    )

    if "drive_account_migration_attempts" not in existing:
        op.create_table(
            "drive_account_migration_attempts",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column(
                "item_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_items.id"),
                nullable=False,
            ),
            sa.Column(
                "job_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_jobs.id"),
                nullable=False,
            ),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column("attempt", sa.Integer(), nullable=False),
            sa.Column("lease_epoch", sa.Integer(), nullable=False),
            sa.Column("new_file_id", sa.String(200), nullable=True),
            sa.Column("target_digest", sa.String(128), nullable=True),
            sa.Column("target_size", sa.BigInteger(), nullable=True),
            sa.Column("staged_path", sa.Text(), nullable=True),
            sa.Column("upload_session_ref", sa.Text(), nullable=True),
            sa.Column("confirmed_offset", sa.BigInteger(), nullable=False, server_default="0"),
            sa.Column("state", sa.String(32), nullable=False, server_default="active"),
            sa.Column("meta_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_account_migration_attempts",
        "uq_drive_acct_mig_attempts_item_attempt",
        ["item_id", "attempt"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_account_migration_attempts",
        "ix_drive_acct_mig_attempts_job_state",
        ["job_id", "state"],
    )
    _ensure_index(
        inspector,
        "drive_account_migration_attempts",
        "ix_drive_acct_mig_attempts_new_file_id",
        ["new_file_id"],
    )

    if "drive_account_migration_guards" not in existing:
        op.create_table(
            "drive_account_migration_guards",
            sa.Column("owner_id", sa.String(128), primary_key=True),
            sa.Column(
                "job_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_jobs.id"),
                nullable=False,
            ),
            sa.Column("source_account_id", sa.String(128), nullable=False),
            sa.Column("target_account_id", sa.String(128), nullable=False),
            sa.Column("subdir", sa.String(256), nullable=False),
            sa.Column("guard_phase", sa.String(32), nullable=False),
            sa.Column("publish_scope_json", sa.JSON(), nullable=True),
            sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_account_migration_guards",
        "uq_drive_acct_mig_guards_job_id",
        ["job_id"],
        unique=True,
    )

    if "drive_account_migration_commands" not in existing:
        op.create_table(
            "drive_account_migration_commands",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column("idempotency_key", sa.String(200), nullable=False),
            sa.Column("action", sa.String(64), nullable=False),
            sa.Column("request_hash", sa.String(128), nullable=False),
            sa.Column(
                "job_id",
                sa.String(64),
                sa.ForeignKey("drive_account_migration_jobs.id"),
                nullable=True,
            ),
            sa.Column("state", sa.String(32), nullable=False, server_default="in_progress"),
            sa.Column("result_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_account_migration_commands",
        "uq_drive_acct_mig_commands_owner_key",
        ["owner_id", "idempotency_key"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_account_migration_commands",
        "ix_drive_acct_mig_commands_job_id",
        ["job_id"],
    )

    if "drive_output_locations" not in existing:
        op.create_table(
            "drive_output_locations",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column("file_id", sa.String(200), nullable=False),
            sa.Column("account_id", sa.String(128), nullable=False),
            sa.Column("subdir", sa.String(256), nullable=False),
            sa.Column("remote_version", sa.String(128), nullable=True),
            sa.Column("migration_job_id", sa.String(64), nullable=True),
            sa.Column("meta_json", sa.JSON(), nullable=True),
            sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_output_locations",
        "uq_drive_output_locations_owner_file",
        ["owner_id", "file_id"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_output_locations",
        "ix_drive_output_locations_owner_acct_subdir",
        ["owner_id", "account_id", "subdir"],
    )


def downgrade() -> None:
    tables_in_drop_order = (
        "drive_output_locations",
        "drive_account_migration_commands",
        "drive_account_migration_guards",
        "drive_account_migration_attempts",
        "drive_account_migration_refs",
        "drive_account_migration_items",
        "drive_account_migration_jobs",
        "drive_account_migration_previews",
    )
    if op.get_context().as_sql:
        for table_name in tables_in_drop_order:
            op.drop_table(table_name)
        return

    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())
    for table_name in tables_in_drop_order:
        if table_name in existing:
            op.drop_table(table_name)
