"""Add client-side Drive encryption migration job, item, and workspace mapping tables."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0020_drive_client_encryption"
down_revision = "0019_native_external_adoption"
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

    if "drive_encryption_jobs" not in existing:
        op.create_table(
            "drive_encryption_jobs",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column("account_id", sa.String(128), nullable=False),
            sa.Column("subdir", sa.String(256), nullable=False),
            sa.Column("direction", sa.String(32), nullable=False),
            sa.Column("preview_id", sa.String(64), nullable=False),
            sa.Column("idempotency_key", sa.String(200), nullable=False),
            sa.Column("policy_version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("target_key_id", sa.String(64), nullable=True),
            sa.Column("scope_json", sa.JSON(), nullable=True),
            sa.Column("state", sa.String(32), nullable=False, server_default="queued"),
            sa.Column("progress_json", sa.JSON(), nullable=True),
            sa.Column("lease_token", sa.String(128), nullable=True),
            sa.Column("lease_until", sa.DateTime(timezone=True), nullable=True),
            sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_encryption_jobs",
        "uq_drive_enc_jobs_scope_idempotency",
        ["owner_id", "account_id", "subdir", "idempotency_key"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_encryption_jobs",
        "ix_drive_enc_jobs_scope_state",
        ["owner_id", "account_id", "subdir", "state"],
    )
    _ensure_index(
        inspector,
        "drive_encryption_jobs",
        "ix_drive_enc_jobs_state_lease",
        ["state", "lease_until"],
    )
    _ensure_index(
        inspector,
        "drive_encryption_jobs",
        "ix_drive_enc_jobs_account_id",
        ["account_id"],
    )
    _ensure_index(
        inspector,
        "drive_encryption_jobs",
        "ix_drive_enc_jobs_preview_id",
        ["preview_id"],
    )
    _ensure_index(
        inspector,
        "drive_encryption_jobs",
        "ix_drive_enc_jobs_owner_created",
        ["owner_id", "created_at"],
    )

    if "drive_encryption_items" not in existing:
        op.create_table(
            "drive_encryption_items",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("job_id", sa.String(64), nullable=False),
            sa.Column("category", sa.String(32), nullable=False),
            sa.Column("old_file_id", sa.String(200), nullable=False),
            sa.Column("source_version", sa.String(128), nullable=True),
            sa.Column("source_parent_id", sa.String(200), nullable=True),
            sa.Column("source_digest", sa.String(128), nullable=True),
            sa.Column("new_file_id", sa.String(200), nullable=True),
            sa.Column("target_version", sa.String(128), nullable=True),
            sa.Column("target_path", sa.Text(), nullable=True),
            sa.Column("plain_size", sa.BigInteger(), nullable=True),
            sa.Column("plain_sha256", sa.String(64), nullable=True),
            sa.Column("target_digest", sa.String(128), nullable=True),
            sa.Column("target_size", sa.BigInteger(), nullable=True),
            sa.Column("staged_path", sa.Text(), nullable=True),
            sa.Column("upload_session_ref", sa.Text(), nullable=True),
            sa.Column("confirmed_offset", sa.BigInteger(), nullable=False, server_default="0"),
            sa.Column("checkpoint", sa.String(32), nullable=False, server_default="pending"),
            sa.Column("state", sa.String(32), nullable=False, server_default="pending"),
            sa.Column("error_code", sa.String(128), nullable=True),
            sa.Column("meta_json", sa.JSON(), nullable=True),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_encryption_items",
        "uq_drive_enc_items_job_old_file",
        ["job_id", "old_file_id"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_encryption_items",
        "ix_drive_enc_items_job_state",
        ["job_id", "state"],
    )
    _ensure_index(
        inspector,
        "drive_encryption_items",
        "ix_drive_enc_items_old_file_id",
        ["old_file_id"],
    )
    _ensure_index(
        inspector,
        "drive_encryption_items",
        "ix_drive_enc_items_new_file_id",
        ["new_file_id"],
    )

    if "drive_workspace_entries" not in existing:
        op.create_table(
            "drive_workspace_entries",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column("account_id", sa.String(128), nullable=False),
            sa.Column("subdir", sa.String(256), nullable=False),
            sa.Column("category", sa.String(32), nullable=False),
            sa.Column("relpath", sa.String(1024), nullable=False),
            sa.Column("file_id", sa.String(200), nullable=True),
            sa.Column("remote_version", sa.String(128), nullable=True),
            sa.Column("remote_md5", sa.String(64), nullable=True),
            sa.Column("plain_size", sa.BigInteger(), nullable=True),
            sa.Column("plain_sha256", sa.String(64), nullable=True),
            sa.Column("encrypted", sa.Boolean(), nullable=False, server_default=sa.false()),
            sa.Column("key_id", sa.String(64), nullable=True),
            sa.Column("supersedes_file_id", sa.String(200), nullable=True),
            sa.Column("supersedes_version", sa.String(128), nullable=True),
            sa.Column("state", sa.String(32), nullable=False, server_default="active"),
            sa.Column("conflict_json", sa.JSON(), nullable=True),
            sa.Column("deleted_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("meta_json", sa.JSON(), nullable=True),
            sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
            sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        )
        if not offline:
            inspector = sa.inspect(bind)

    _ensure_index(
        inspector,
        "drive_workspace_entries",
        "uq_drive_ws_entries_scope_cat_path",
        ["owner_id", "account_id", "subdir", "category", "relpath"],
        unique=True,
    )
    _ensure_index(
        inspector,
        "drive_workspace_entries",
        "ix_drive_ws_entries_scope_file",
        ["owner_id", "account_id", "subdir", "file_id"],
    )
    _ensure_index(
        inspector,
        "drive_workspace_entries",
        "ix_drive_ws_entries_scope_state",
        ["owner_id", "account_id", "subdir", "state"],
    )
    _ensure_index(
        inspector,
        "drive_workspace_entries",
        "ix_drive_ws_entries_scope_key_id",
        ["owner_id", "account_id", "subdir", "key_id"],
    )


def downgrade() -> None:
    if op.get_context().as_sql:
        for table_name in (
            "drive_workspace_entries",
            "drive_encryption_items",
            "drive_encryption_jobs",
        ):
            op.drop_table(table_name)
        return

    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())
    for table_name in (
        "drive_workspace_entries",
        "drive_encryption_items",
        "drive_encryption_jobs",
    ):
        if table_name in existing:
            op.drop_table(table_name)
