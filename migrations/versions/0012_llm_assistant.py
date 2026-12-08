"""Add built-in LLM prompt assistant tables."""

from alembic import op
from app.db import LlmGenerationRow, LlmPresetRow, LlmProviderRow, LlmStageRow

revision = "0012_llm_assistant"
down_revision = "0011_studio_auth"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    LlmProviderRow.__table__.create(bind, checkfirst=True)
    LlmPresetRow.__table__.create(bind, checkfirst=True)
    LlmGenerationRow.__table__.create(bind, checkfirst=True)
    LlmStageRow.__table__.create(bind, checkfirst=True)


def downgrade():
    bind = op.get_bind()
    LlmStageRow.__table__.drop(bind, checkfirst=True)
    LlmGenerationRow.__table__.drop(bind, checkfirst=True)
    LlmPresetRow.__table__.drop(bind, checkfirst=True)
    LlmProviderRow.__table__.drop(bind, checkfirst=True)
