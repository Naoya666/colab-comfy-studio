"""Add nullable unique adopted_endpoint_key column to gpu_leases for external runtime adoption."""

import sqlalchemy as sa
from alembic import op

revision = "0019_native_external_adoption"
down_revision = "0018_lora_training_runs"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "gpu_leases" not in set(inspector.get_table_names()):
        return
    cols = {c["name"] for c in inspector.get_columns("gpu_leases")}
    if "adopted_endpoint_key" not in cols:
        op.add_column("gpu_leases", sa.Column("adopted_endpoint_key", sa.String(128), nullable=True))
    existing_indexes = {idx["name"] for idx in inspector.get_indexes("gpu_leases")}
    if "uq_gpu_leases_adopted_endpoint_key" not in existing_indexes:
        op.create_index(
            "uq_gpu_leases_adopted_endpoint_key",
            "gpu_leases",
            ["adopted_endpoint_key"],
            unique=True,
            sqlite_where=sa.text("adopted_endpoint_key IS NOT NULL"),
            postgresql_where=sa.text("adopted_endpoint_key IS NOT NULL"),
        )


def downgrade():
    bind = op.get_bind()
    inspector = sa.inspect(bind)
    if "gpu_leases" not in set(inspector.get_table_names()):
        return
    existing_indexes = {idx["name"] for idx in inspector.get_indexes("gpu_leases")}
    if "uq_gpu_leases_adopted_endpoint_key" in existing_indexes:
        op.drop_index("uq_gpu_leases_adopted_endpoint_key", table_name="gpu_leases")
    cols = {c["name"] for c in inspector.get_columns("gpu_leases")}
    if "adopted_endpoint_key" in cols:
        with op.batch_alter_table("gpu_leases") as batch_op:
            batch_op.drop_column("adopted_endpoint_key")
