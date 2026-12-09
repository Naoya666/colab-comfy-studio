"""Remove retired multi-project management table (projects)."""

from alembic import op
from sqlalchemy import text

revision = "0014_remove_projects"
down_revision = "0013_remove_creation_mode"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    bind.execute(text("DROP TABLE IF EXISTS projects"))


def downgrade():
    raise RuntimeError("多项目数据表已在 v2 架构中移除；请恢复迁移前备份。")
