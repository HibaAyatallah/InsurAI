"""Persist image analysis outputs without mislabeling COCO classes as damage.

Revision ID: 20261128_0002
Revises: 20261127_0001
"""

from alembic import op

from app import models  # noqa: F401 - register mappings before metadata create
from app.db.base import Base

revision = "20261128_0002"
down_revision = "20261127_0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    Base.metadata.create_all(bind=op.get_bind(), checkfirst=True)


def downgrade() -> None:
    # Keep persisted analysis evidence on downgrade.
    pass
