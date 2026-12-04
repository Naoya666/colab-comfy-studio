"""Persist Studio browser sessions and OIDC logout events."""

from alembic import op
from app.db import StudioOidcLogoutRow, StudioSessionRow

revision = "0011_studio_auth"
down_revision = "0010_reverse_stages"
branch_labels = None
depends_on = None


def upgrade():
    bind = op.get_bind()
    StudioSessionRow.__table__.create(bind, checkfirst=True)
    StudioOidcLogoutRow.__table__.create(bind, checkfirst=True)


def downgrade():
    bind = op.get_bind()
    StudioOidcLogoutRow.__table__.drop(bind, checkfirst=True)
    StudioSessionRow.__table__.drop(bind, checkfirst=True)
