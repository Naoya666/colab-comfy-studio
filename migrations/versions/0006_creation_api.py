"""Historical Creation API migration (retired in 0013_remove_creation_mode)."""

revision = "0006_creation_api"
down_revision = "0005_native_api"
branch_labels = None
depends_on = None


def upgrade():
    # Creation API keys were removed in 0013_remove_creation_mode.
    pass


def downgrade():
    raise RuntimeError("创作 API 密钥需保留；请回退应用或恢复备份")
