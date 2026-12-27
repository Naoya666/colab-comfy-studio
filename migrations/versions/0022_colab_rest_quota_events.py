"""Add colab_rest_quota_events table for official Colab REST API quota ledger."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0022_colab_rest_quota_events"
down_revision = "0021_drive_account_migration"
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

    if "colab_rest_quota_events" not in existing:
        op.create_table(
            "colab_rest_quota_events",
            sa.Column("id", sa.String(64), primary_key=True),
            sa.Column("owner_id", sa.String(128), nullable=False),
            sa.Column("request_id", sa.String(64), nullable=False),
            sa.Column("lease_id", sa.String(64), nullable=False),
            sa.Column("job_id", sa.String(64), nullable=False),
            sa.Column("account_id", sa.String(64), nullable=False),
            sa.Column("google_sub", sa.String(128), nullable=False),
            sa.Column("gcp_project_key", sa.String(64), nullable=False),
            sa.Column("spec_id", sa.String(64), nullable=False),
            sa.Column("state", sa.String(32), nullable=False),
            sa.Column("reserved_at_epoch", sa.Double(), nullable=False),
            sa.Column("sent_at_epoch", sa.Double(), nullable=True),
            sa.Column("finished_at_epoch", sa.Double(), nullable=True),
            sa.Column("cooldown_until_epoch", sa.Double(), nullable=True),
            sa.UniqueConstraint("owner_id", "request_id", name="uq_colab_rest_quota_events_owner_request"),
        )
        if not offline:
            inspector = sa.inspect(bind)

    for idx_name, cols in (
        ("ix_colab_rest_quota_events_lease_id", ["lease_id"]),
        ("ix_colab_rest_quota_events_job_id", ["job_id"]),
        ("ix_colab_rest_quota_events_account_id", ["account_id"]),
        ("ix_colab_rest_quota_events_google_sub_reserved", ["owner_id", "google_sub", "reserved_at_epoch"]),
        ("ix_colab_rest_quota_events_project_reserved", ["owner_id", "gcp_project_key", "reserved_at_epoch"]),
        ("ix_colab_rest_quota_events_state", ["state"]),
        ("ix_colab_rest_quota_events_reserved_at", ["reserved_at_epoch"]),
        ("ix_colab_rest_quota_events_cooldown", ["owner_id", "cooldown_until_epoch"]),
    ):
        _ensure_index(inspector, "colab_rest_quota_events", idx_name, cols)


def downgrade() -> None:
    offline = bool(op.get_context().as_sql)
    bind = None if offline else op.get_bind()
    inspector = None if offline else sa.inspect(bind)
    existing = {"colab_rest_quota_events"} if inspector is None else set(inspector.get_table_names())

    if "colab_rest_quota_events" in existing:
        op.drop_table("colab_rest_quota_events")
