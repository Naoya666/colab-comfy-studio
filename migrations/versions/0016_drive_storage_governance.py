"""Add Google Drive storage governance tables (previews, jobs, items, offloaded outputs, redirects)."""

import sqlalchemy as sa
from alembic import op

revision = "0016_drive_storage_governance"
down_revision = "0015_v2_cleanup"
branch_labels = None
depends_on = None


def _common_columns() -> list[sa.Column]:
    return [
        sa.Column("id", sa.String(64), primary_key=True),
        sa.Column("owner_id", sa.String(128), nullable=True, index=True),
        sa.Column("project_id", sa.String(128), nullable=True, index=True),
        sa.Column("state", sa.String(64), nullable=True, index=True),
        sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("data", sa.JSON(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=True),
    ]


def upgrade():
    bind = op.get_bind()
    existing = set(sa.inspect(bind).get_table_names())

    if "native_offloaded_outputs" not in existing:
        op.create_table(
            "native_offloaded_outputs",
            *_common_columns(),
            sa.Column("account_id", sa.String(128), nullable=True, index=True),
            sa.Column("file_id", sa.String(200), nullable=False),
            sa.Column("source_created_at", sa.DateTime(timezone=True), nullable=True),
        )
        op.create_index("uq_native_offloaded_owner_file", "native_offloaded_outputs", ["owner_id", "file_id"], unique=True)
        op.create_index("ix_native_offloaded_owner_source_created", "native_offloaded_outputs", ["owner_id", "source_created_at"])

    if "native_output_redirects" not in existing:
        op.create_table(
            "native_output_redirects",
            *_common_columns(),
            sa.Column("old_file_id", sa.String(200), nullable=False),
            sa.Column("new_file_id", sa.String(200), nullable=False),
        )
        op.create_index("uq_native_redirect_owner_old", "native_output_redirects", ["owner_id", "old_file_id"], unique=True)

    if "drive_cleanup_previews" not in existing:
        op.create_table(
            "drive_cleanup_previews",
            *_common_columns(),
            sa.Column("account_id", sa.String(128), nullable=True, index=True),
            sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False, index=True),
        )

    if "drive_cleanup_jobs" not in existing:
        op.create_table(
            "drive_cleanup_jobs",
            *_common_columns(),
            sa.Column("account_id", sa.String(128), nullable=True, index=True),
            sa.Column("preview_id", sa.String(64), nullable=False, index=True),
            sa.Column("idempotency_key", sa.String(200), nullable=False),
        )
        op.create_index("uq_drive_cleanup_owner_idempotency", "drive_cleanup_jobs", ["owner_id", "idempotency_key"], unique=True)

    if "drive_cleanup_items" not in existing:
        op.create_table(
            "drive_cleanup_items",
            *_common_columns(),
            sa.Column("job_id", sa.String(64), nullable=False, index=True),
        )
        op.create_index("ix_drive_cleanup_items_job_state", "drive_cleanup_items", ["job_id", "state"])


def downgrade():
    op.drop_table("drive_cleanup_items")
    op.drop_table("drive_cleanup_jobs")
    op.drop_table("drive_cleanup_previews")
    op.drop_table("native_output_redirects")
    op.drop_table("native_offloaded_outputs")
