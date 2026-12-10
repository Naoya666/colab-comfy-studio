"""Add LoRA training runs, checkpoints, and native Fizgig session tables."""

import sqlalchemy as sa
from alembic import op

revision = "0018_lora_training_runs"
down_revision = "0017_lora_datasets"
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

    if "train_runs" not in existing:
        op.create_table(
            "train_runs",
            *_common_columns(),
            sa.Column("dataset_id", sa.String(64), nullable=True, index=True),
            sa.Column("job_id", sa.String(64), nullable=True, index=True),
            sa.Column("parent_run_id", sa.String(64), nullable=True, index=True),
            sa.Column("idempotency_key", sa.String(200), nullable=True),
        )
        op.create_index("ix_train_runs_owner_created", "train_runs", ["owner_id", "created_at"])
        op.create_index("ix_train_runs_owner_state", "train_runs", ["owner_id", "state"])
        op.create_index(
            "uq_train_runs_owner_idempotency",
            "train_runs",
            ["owner_id", "idempotency_key"],
            unique=True,
            sqlite_where=sa.text("idempotency_key IS NOT NULL"),
            postgresql_where=sa.text("idempotency_key IS NOT NULL"),
        )

    if "train_checkpoints" not in existing:
        op.create_table(
            "train_checkpoints",
            *_common_columns(),
            sa.Column("run_id", sa.String(64), nullable=False, index=True),
            sa.Column("step", sa.Integer(), nullable=True, index=True),
        )
        op.create_index("ix_train_checkpoints_run_state", "train_checkpoints", ["run_id", "state"])
        op.create_index("ix_train_checkpoints_run_step", "train_checkpoints", ["run_id", "step"])

    if "fizgig_sessions" not in existing:
        op.create_table(
            "fizgig_sessions",
            *_common_columns(),
            sa.Column("run_id", sa.String(64), nullable=True, index=True),
            sa.Column("job_id", sa.String(64), nullable=True, index=True),
            sa.Column("instance_id", sa.String(64), nullable=True, index=True),
            sa.Column("lease_id", sa.String(64), nullable=True, index=True),
            sa.Column("idempotency_key", sa.String(200), nullable=True),
        )
        op.create_index("ix_fizgig_sessions_owner_state", "fizgig_sessions", ["owner_id", "state"])
        op.create_index(
            "uq_fizgig_sessions_owner_idempotency",
            "fizgig_sessions",
            ["owner_id", "idempotency_key"],
            unique=True,
            sqlite_where=sa.text("idempotency_key IS NOT NULL"),
            postgresql_where=sa.text("idempotency_key IS NOT NULL"),
        )


def downgrade():
    op.drop_table("fizgig_sessions")
    op.drop_table("train_checkpoints")
    op.drop_table("train_runs")
