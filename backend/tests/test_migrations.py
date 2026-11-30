from pathlib import Path

from sqlalchemy import create_engine, inspect

from app.core.config import settings
from app.db.migrations import migrate_database


def test_migration_is_idempotent_and_creates_reviewable_schema(tmp_path, monkeypatch):
    db_path = tmp_path / "migration.db"
    monkeypatch.setattr(settings, "database_url", f"sqlite:///{db_path.as_posix()}")
    migrate_database()
    migrate_database()
    engine = create_engine(settings.database_url)
    inspector = inspect(engine)
    assert {"users", "claims", "vehicles", "documents", "damages", "insurance_policies", "analysis_reports", "image_analyses"} <= set(inspector.get_table_names())
    assert {"insured_name"} <= {c["name"] for c in inspector.get_columns("claims")}
    assert {"extraction_status"} <= {c["name"] for c in inspector.get_columns("documents")}
    assert {"coordinates"} <= {c["name"] for c in inspector.get_columns("damages")}
    assert {"evidence"} <= {c["name"] for c in inspector.get_columns("analysis_reports")}
    assert {"analysis"} <= {c["name"] for c in inspector.get_columns("analysis_reports")}
    engine.dispose()
