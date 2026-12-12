"""Add durable per-detection human review and append-only history.

Revision ID: 20261207_0004
Revises: 20261130_0003
"""

from alembic import op

from app.models.entities import VisionDetectionReview, VisionDetectionReviewEvent

revision = "20261207_0004"
down_revision = "20261130_0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    bind = op.get_bind()
    VisionDetectionReview.__table__.create(bind=bind, checkfirst=True)
    VisionDetectionReviewEvent.__table__.create(bind=bind, checkfirst=True)


def downgrade() -> None:
    # Forward-only: keep human decisions and their audit trail on downgrade.
    pass
