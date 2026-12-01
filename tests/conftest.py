from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app import database as db_module
from app import main as main_module
from app import tasks as tasks_module
from app.config import settings
from app.database import Base


@pytest.fixture()
def test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_file = tmp_path / "test_pipeline.db"
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        f"sqlite:///{db_file}",
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    Base.metadata.create_all(bind=engine)
    # SQLite test adapter for the U3T01 document registry (production uses Alembic/pgvector).
    from sqlalchemy import text
    with engine.begin() as conn:
        conn.execute(text("""CREATE TABLE documents (
            id CHAR(32) PRIMARY KEY, job_id CHAR(32) UNIQUE NOT NULL, filename VARCHAR(512) NOT NULL,
            active BOOLEAN NOT NULL DEFAULT 1, index_status VARCHAR(24) NOT NULL DEFAULT 'PENDING',
            chunk_count INTEGER NOT NULL DEFAULT 0, error_message TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
            indexed_at DATETIME)"""))

    monkeypatch.setattr(settings, "UPLOAD_DIR", str(upload_dir))
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_BYTES", 10 * 1024 * 1024)
    monkeypatch.setattr(settings, "AUTO_CREATE_TABLES", False)
    monkeypatch.setattr(db_module, "engine", engine)
    monkeypatch.setattr(db_module, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(tasks_module, "SessionLocal", TestingSessionLocal)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    main_module.app.dependency_overrides[db_module.get_db] = override_get_db

    try:
        with TestClient(main_module.app) as client:
            yield {
                "client": client,
                "session_factory": TestingSessionLocal,
                "upload_dir": upload_dir,
                "engine": engine,
            }
    finally:
        main_module.app.dependency_overrides.clear()
        engine.dispose()
