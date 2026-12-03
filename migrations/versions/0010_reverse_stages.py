"""Create private image reversal staging metadata."""

from alembic import op
from app.db import ReverseStageRow

revision = "0010_reverse_stages"
down_revision = "0009_archive_unallocated_cu"
branch_labels = None
depends_on = None


def upgrade():
    ReverseStageRow.__table__.create(op.get_bind(), checkfirst=True)


def downgrade():
    ReverseStageRow.__table__.drop(op.get_bind(), checkfirst=True)
