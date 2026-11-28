"""Add structured claim and AI-review output columns.

The project shipped a create_all-based prototype before migrations. This first
revision safely creates missing tables and adds only absent nullable columns to
an existing prototype database.
"""

from alembic import op
import sqlalchemy as sa

from app import models  # noqa: F401 - register mappings before metadata create
from app.db.base import Base

revision = "20261127_0001"
down_revision = None
branch_labels = None
depends_on = None


def _columns(table: str) -> set[str]:
    return {column["name"] for column in sa.inspect(op.get_bind()).get_columns(table)}


def upgrade() -> None:
    bind = op.get_bind()
    Base.metadata.create_all(bind=bind, checkfirst=True)
    additions = {
        "claims": [("insured_name", sa.String(length=160), True, None)],
        "documents": [("extraction_status", sa.String(length=30), False, "pending")],
        "damages": [("coordinates", sa.JSON(), True, None)],
        "analysis_reports": [("evidence", sa.JSON(), True, None)],
    }
    for table, fields in additions.items():
        existing = _columns(table)
        for name, column_type, nullable, default in fields:
            if name in existing:
                continue
            column = sa.Column(name, column_type, nullable=nullable,
                               server_default=default if default is not None else None)
            op.add_column(table, column)


def downgrade() -> None:
    # This baseline migration is intentionally forward-only: dropping the
    # introduced fields could discard insured or AI review data.
    pass
