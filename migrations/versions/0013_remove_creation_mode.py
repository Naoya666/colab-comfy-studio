"""Remove retired Creation Mode tables (creation_api_keys, gpu_models, gpu_workflows, gpu_batches, gpu_presets)."""

from alembic import op
from sqlalchemy import text

revision = "0013_remove_creation_mode"
down_revision = "0012_llm_assistant"
branch_labels = None
depends_on = None

RETIRED_TABLES = (
    "creation_api_keys",
    "gpu_batches",
    "gpu_presets",
    "gpu_workflows",
    "gpu_models",
)


def upgrade():
    bind = op.get_bind()
    for table in RETIRED_TABLES:
        bind.execute(text(f"DROP TABLE IF EXISTS {table}"))


def downgrade():
    raise RuntimeError("旧创作模式数据表已在 v2 架构中移除；请恢复迁移前备份。")
