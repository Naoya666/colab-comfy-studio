"""Add LoRA training dataset tables (datasets, items, chunked imports, caption runs)."""

import sqlalchemy as sa
from alembic import op

revision = "0017_lora_datasets"
down_revision = "0016_drive_storage_governance"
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

    if "train_datasets" not in existing:
        op.create_table(
            "train_datasets",
            *_common_columns(),
        )
        op.create_index("ix_train_datasets_owner_created", "train_datasets", ["owner_id", "created_at"])

    if "train_dataset_items" not in existing:
        op.create_table(
            "train_dataset_items",
            *_common_columns(),
            sa.Column("dataset_id", sa.String(64), nullable=False, index=True),
            sa.Column("sha256", sa.String(64), nullable=True),
        )
        op.create_index(
            "ix_train_dataset_items_owner_dataset_sha256",
            "train_dataset_items",
            ["owner_id", "dataset_id", "sha256"],
        )
        op.create_index(
            "ix_train_dataset_items_dataset_state",
            "train_dataset_items",
            ["dataset_id", "state"],
        )

    if "train_dataset_imports" not in existing:
        op.create_table(
            "train_dataset_imports",
            *_common_columns(),
            sa.Column("dataset_id", sa.String(64), nullable=False, index=True),
            sa.Column("idempotency_key", sa.String(200), nullable=True),
        )
        op.create_index(
            "uq_train_dataset_imports_owner_idempotency",
            "train_dataset_imports",
            ["owner_id", "idempotency_key"],
            unique=True,
            sqlite_where=sa.text("idempotency_key IS NOT NULL"),
            postgresql_where=sa.text("idempotency_key IS NOT NULL"),
        )

    if "train_caption_runs" not in existing:
        op.create_table(
            "train_caption_runs",
            *_common_columns(),
            sa.Column("dataset_id", sa.String(64), nullable=False, index=True),
            sa.Column("job_id", sa.String(64), nullable=True, index=True),
            sa.Column("idempotency_key", sa.String(200), nullable=True),
        )
        op.create_index(
            "uq_train_caption_runs_owner_idempotency",
            "train_caption_runs",
            ["owner_id", "idempotency_key"],
            unique=True,
            sqlite_where=sa.text("idempotency_key IS NOT NULL"),
            postgresql_where=sa.text("idempotency_key IS NOT NULL"),
        )


def downgrade():
    op.drop_table("train_caption_runs")
    op.drop_table("train_dataset_imports")
    op.drop_table("train_dataset_items")
    op.drop_table("train_datasets")
