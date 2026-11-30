"""Persist structured NLP findings and AI review details on reports.

Revision ID: 20261130_0003
Revises: 20261128_0002
"""

from alembic import op
import sqlalchemy as sa


revision = "20261130_0003"
down_revision = "20261128_0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    columns = {column["name"] for column in sa.inspect(op.get_bind()).get_columns("analysis_reports")}
    if "analysis" not in columns:
        op.add_column("analysis_reports", sa.Column("analysis", sa.JSON(), nullable=True))


def downgrade() -> None:
    # Forward-only to avoid discarding saved review results.
    pass
