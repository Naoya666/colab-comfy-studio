"""Archive historical closed zero-CU sessions with positive unallocated lease evidence."""

from alembic import op
from app.gpu.repository import ensure_unallocated_sessions_archived

revision = "0009_archive_unallocated_cu"
down_revision = "0008_telegram_notifications"
branch_labels = None
depends_on = None


def upgrade():
    connection = op.get_bind()
    ensure_unallocated_sessions_archived(connection)


def downgrade():
    # Historical discard archival is non-destructive (rows remain in gpu_instance_usage_segments with state='discarded').
    pass
