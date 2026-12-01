"""Integration tests against a REAL PostgreSQL + pgvector (migrations, lifecycle, exact search).

A throw-away database is created for the run and dropped afterwards, so the project's data is never
touched. Needs TEST_DATABASE_URL or DATABASE_URL pointing at a server where the role can CREATE DATABASE
(inside docker compose: `docker compose exec api pytest tests/test_u3_pg.py`). Skipped otherwise.
Embeddings are deterministic hashed bag-of-words vectors, so no model download is needed.
"""
from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import numpy as np
import pytest

psycopg2 = pytest.importorskip("psycopg2")
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.orm import sessionmaker

BASE_URL = os.getenv("TEST_DATABASE_URL") or os.getenv("DATABASE_URL")
pytestmark = pytest.mark.skipif(
    not BASE_URL or not BASE_URL.startswith("postgres"), reason="needs a PostgreSQL server (TEST_DATABASE_URL)"
)


def fake_embed(texts, model_key, side):
    from app.u3_embeddings import MODEL_CONFIG, prepare_texts

    dim = MODEL_CONFIG[model_key]["dimension"]
    out = []
    for t in prepare_texts(texts, model_key, side):
        v = np.zeros(dim, dtype=np.float32)
        for w in t.lower().split():
            h = int(hashlib.md5(f"{model_key}:{w}".encode()).hexdigest(), 16)
            v[h % dim] += 1.0
        n = np.linalg.norm(v)
        out.append(v / n if n else v)
    return np.vstack(out)


@pytest.fixture()
def pg(tmp_path, monkeypatch):
    from alembic import command
    from alembic.config import Config

    import app.database as database
    import app.u3_api as u3_api
    import app.u3_store as u3_store
    from app.config import settings

    url = make_url(BASE_URL)
    name = f"u3t01_test_{uuid.uuid4().hex[:10]}"
    admin = psycopg2.connect(host=url.host, port=url.port, user=url.username, password=url.password, dbname="postgres")
    admin.autocommit = True
    admin.cursor().execute(f'CREATE DATABASE "{name}"')
    test_url = url.set(database=name).render_as_string(hide_password=False)
    engine = create_engine(test_url)
    Session = sessionmaker(bind=engine, autoflush=False)
    try:
        monkeypatch.setattr(settings, "DATABASE_URL", test_url)
        monkeypatch.setattr(settings, "INDEX_EVAL_CONFIGS", True)
        root = Path(__file__).resolve().parent.parent
        command.upgrade(Config(str(root / "alembic.ini")), "head")
        monkeypatch.setattr(database, "SessionLocal", Session)
        monkeypatch.setattr(u3_store, "SessionLocal", Session)
        monkeypatch.setattr(u3_api, "SessionLocal", Session)
        monkeypatch.setattr(u3_store, "embed_texts", fake_embed)
        yield {"engine": engine, "Session": Session, "tmp": tmp_path}
    finally:
        engine.dispose()
        admin.cursor().execute(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.close()


def add_doc(pg, filename, body, file_path=None):
    from app.models import Job, JobStatus
    from app.u3_store import register_document

    db = pg["Session"]()
    job = Job(filename=filename, file_path=str(file_path or pg["tmp"] / filename), status=JobStatus.COMPLETED, extracted_text=body)
    db.add(job)
    db.flush()
    register_document(db, job.id, filename)
    db.commit()
    jid = str(job.id)
    db.close()
    return jid


def q(pg, sql, **params):
    with pg["engine"].begin() as c:
        res = c.execute(text(sql), params)
        return res.all() if res.returns_rows else []


DOC_A = " ".join(["gatos", "mascotas", "felinos"] * 30) + " " + " ".join(f"relleno{i}" for i in range(40))
DOC_B = " ".join(["impuestos", "declaracion", "fiscal"] * 30) + " " + " ".join(f"otro{i}" for i in range(40))


def test_migrations_create_schema_and_enforce_dimension(pg):
    tables = {r[0] for r in q(pg, "SELECT tablename FROM pg_tables WHERE schemaname='public'")}
    assert {"jobs", "documents", "chunks", "chunk_embeddings"} <= tables
    a = add_doc(pg, "a.txt", DOC_A)
    from app.u3_store import index_job

    index_job(a)
    chunk_id = q(pg, "SELECT id FROM chunks LIMIT 1")[0][0]
    with pytest.raises(DBAPIError):  # 3 components cannot be stored as a 768-d embedding
        q(pg, "INSERT INTO chunk_embeddings(chunk_id,model_key,model_id,dimension,embedding) VALUES (:c,'x','m',768,'[1,2,3]')", c=chunk_id)


def test_indexing_stores_every_configuration_with_the_right_dimension(pg):
    from app.u3_store import index_job, models_to_index

    a = add_doc(pg, "a.txt", DOC_A)
    res = index_job(a)
    assert res["status"] == "COMPLETED" and res["chunks"] > 1
    rows = q(pg, "SELECT model_key, MIN(dimension), MAX(dimension), COUNT(*) FROM chunk_embeddings GROUP BY 1")
    assert {r[0] for r in rows} == set(models_to_index()) and len(rows) == 5
    dims = {r[0]: r[1] for r in rows}
    assert dims["multilingual_minilm"] == 384 and dims["own_simcse"] == 768
    assert all(r[3] == res["chunks"] for r in rows)
    status = q(pg, "SELECT index_status, index_stage, chunk_count FROM documents")[0]
    assert tuple(status) == ("COMPLETED", "ready", res["chunks"])


def test_eval_configs_can_be_disabled(pg, monkeypatch):
    from app.config import settings
    from app.u3_store import index_job

    monkeypatch.setattr(settings, "INDEX_EVAL_CONFIGS", False)
    index_job(add_doc(pg, "a.txt", DOC_A))
    assert {r[0] for r in q(pg, "SELECT DISTINCT model_key FROM chunk_embeddings")} == {"own_simcse", "multilingual_minilm", "e5_correct"}


def test_search_ranks_the_matching_document_first_with_source_and_score(pg):
    from app.u3_store import index_job, semantic_search

    index_job(add_doc(pg, "gatos.txt", DOC_A))
    index_job(add_doc(pg, "fiscal.txt", DOC_B))
    for model in ("own_simcse", "multilingual_minilm", "e5_correct"):
        hits = semantic_search("gatos mascotas", model, 3)
        assert hits[0]["filename"] == "gatos.txt"
        assert hits[0]["ref"].startswith("gatos.txt#") and 0 < hits[0]["similarity"] <= 1.0001
        assert [h["rank"] for h in hits] == [1, 2, 3]


def test_deactivated_document_is_not_returned_and_reactivation_does_not_reprocess(pg, monkeypatch):
    from fastapi.testclient import TestClient

    import app.u3_tasks as u3_tasks
    from app.main import app
    from app.u3_store import index_job, semantic_search

    a = add_doc(pg, "gatos.txt", DOC_A)
    index_job(a)
    index_job(add_doc(pg, "fiscal.txt", DOC_B))
    before_ids = q(pg, "SELECT id FROM chunks WHERE document_id=:d ORDER BY position", d=a)
    before_vec = q(pg, "SELECT md5(embedding::text) FROM chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id WHERE c.document_id=:d ORDER BY e.id", d=a)

    def boom(*args, **kwargs):  # any re-processing would enqueue indexing
        raise AssertionError("reactivation must not re-process the document")

    monkeypatch.setattr(u3_tasks.index_document, "delay", boom)
    client = TestClient(app)
    assert client.post(f"/api/u3/documents/{a}/deactivate").json()["active"] is False
    assert all(h["filename"] != "gatos.txt" for h in semantic_search("gatos mascotas", "e5_correct", 10))
    assert client.post(f"/api/u3/documents/{a}/reactivate").json()["active"] is True
    assert semantic_search("gatos mascotas", "e5_correct", 1)[0]["filename"] == "gatos.txt"
    assert q(pg, "SELECT id FROM chunks WHERE document_id=:d ORDER BY position", d=a) == before_ids
    assert q(pg, "SELECT md5(embedding::text) FROM chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id WHERE c.document_id=:d ORDER BY e.id", d=a) == before_vec


def test_search_via_api_filters_and_validates(pg):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.u3_store import index_job

    index_job(add_doc(pg, "gatos.txt", DOC_A))
    client = TestClient(app)
    ok = client.post("/api/u3/search", json={"query": "gatos", "model_key": "own_simcse", "top_k": 2})
    assert ok.status_code == 200 and len(ok.json()["results"]) == 2
    assert client.post("/api/u3/search", json={"query": "gatos", "model_key": "nope"}).status_code == 400
    assert client.post("/api/u3/search", json={"query": "", "model_key": "own_simcse"}).status_code == 422


def test_delete_removes_document_chunks_embeddings_and_file(pg):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.u3_store import index_job

    f = pg["tmp"] / "borrar.txt"
    f.write_text("x")
    a = add_doc(pg, "borrar.txt", DOC_A, file_path=f)
    index_job(a)
    keep = add_doc(pg, "fiscal.txt", DOC_B)
    index_job(keep)
    n_chunks = q(pg, "SELECT COUNT(*) FROM chunks WHERE document_id=:d", d=a)[0][0]
    res = TestClient(app).delete(f"/api/u3/documents/{a}").json()
    assert res["chunks_removed"] == n_chunks and res["vectors_removed"] == n_chunks * 5
    assert q(pg, "SELECT COUNT(*) FROM documents WHERE id=:d", d=a)[0][0] == 0
    assert q(pg, "SELECT COUNT(*) FROM chunks WHERE document_id=:d", d=a)[0][0] == 0
    assert q(pg, "SELECT COUNT(*) FROM chunk_embeddings e LEFT JOIN chunks c ON c.id=e.chunk_id WHERE c.id IS NULL")[0][0] == 0
    assert not f.exists()
    assert q(pg, "SELECT COUNT(*) FROM chunks WHERE document_id=:d", d=keep)[0][0] > 0  # other docs untouched
    assert TestClient(app).delete(f"/api/u3/documents/{a}").status_code == 404


def test_documents_still_being_indexed_are_not_searchable(pg):
    from app.u3_store import index_job, semantic_search

    a = add_doc(pg, "gatos.txt", DOC_A)
    index_job(a)
    q(pg, "UPDATE documents SET index_status='PROCESSING' WHERE id=:d", d=a)
    assert semantic_search("gatos", "e5_correct", 5) == []


def test_duplicate_delivery_is_ignored_and_force_reindexes(pg):
    from app.u3_store import index_job

    a = add_doc(pg, "gatos.txt", DOC_A)
    index_job(a)
    ids = q(pg, "SELECT id FROM chunks WHERE document_id=:d ORDER BY id", d=a)
    assert index_job(a)["status"] == "SKIPPED"
    assert q(pg, "SELECT id FROM chunks WHERE document_id=:d ORDER BY id", d=a) == ids
    assert index_job(a, force=True)["status"] == "COMPLETED"
    assert q(pg, "SELECT id FROM chunks WHERE document_id=:d ORDER BY id", d=a) != ids


def test_failed_indexing_is_recorded_and_can_be_retried(pg, monkeypatch):
    import app.u3_store as store

    a = add_doc(pg, "gatos.txt", DOC_A)
    monkeypatch.setattr(store, "embed_texts", lambda *a_, **k: (_ for _ in ()).throw(RuntimeError("modelo caído")))
    with pytest.raises(RuntimeError):
        store.index_job(a)
    row = q(pg, "SELECT index_status, error_message, index_attempts FROM documents WHERE id=:d", d=a)[0]
    assert row[0] == "FAILED" and "modelo caído" in row[1] and row[2] == 1
    monkeypatch.setattr(store, "embed_texts", fake_embed)
    assert store.index_job(a)["status"] == "COMPLETED"
    assert q(pg, "SELECT index_attempts FROM documents WHERE id=:d", d=a)[0][0] == 2


def test_blank_extraction_cannot_be_indexed(pg):
    from app.u3_store import index_job

    a = add_doc(pg, "vacio.txt", "   ")
    with pytest.raises(ValueError):
        index_job(a)
    assert q(pg, "SELECT index_status FROM documents WHERE id=:d", d=a)[0][0] == "FAILED"


def test_stale_indexing_is_requeued_then_failed_after_max_attempts(pg):
    from app.u3_store import recover_stale_indexing

    a = add_doc(pg, "a.txt", DOC_A)
    q(pg, "UPDATE documents SET index_status='PROCESSING', index_attempts=1, index_started_at=NOW()-interval '2 hours' WHERE id=:d", d=a)
    assert recover_stale_indexing(timeout_seconds=60)["requeued"] == [a]
    assert q(pg, "SELECT index_status FROM documents WHERE id=:d", d=a)[0][0] == "PENDING"
    q(pg, "UPDATE documents SET index_status='PROCESSING', index_attempts=3, index_started_at=NOW()-interval '2 hours' WHERE id=:d", d=a)
    assert recover_stale_indexing(timeout_seconds=60, max_attempts=3)["failed"] == [a]
    # a fresh PROCESSING document is left alone
    q(pg, "UPDATE documents SET index_status='PROCESSING', index_started_at=NOW() WHERE id=:d", d=a)
    assert recover_stale_indexing(timeout_seconds=600) == {"requeued": [], "failed": []}


def test_document_list_and_chunk_listing_and_storage_stats(pg):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.u3_store import index_job

    a = add_doc(pg, "gatos.txt", DOC_A)
    index_job(a)
    client = TestClient(app)
    doc = client.get("/api/u3/documents").json()[0]
    assert doc["pipeline_stage"] == "READY" and doc["progress"] == 1.0 and doc["active"] is True
    chunks = client.get(f"/api/u3/documents/{a}/chunks").json()["chunks"]
    assert [c["position"] for c in chunks] == list(range(len(chunks)))
    stats = client.get("/api/u3/analytics/storage").json()
    assert stats["vectors"] == len(chunks) * 5 and stats["chunks"] == len(chunks)
    assert {m["model_key"]: m["avg_vector_bytes"] for m in stats["per_model"]}["multilingual_minilm"] < \
        {m["model_key"]: m["avg_vector_bytes"] for m in stats["per_model"]}["own_simcse"]


def test_pipeline_stage_labels():
    from app.u3_store import pipeline_stage

    assert pipeline_stage("PENDING", "PENDING", None)[0].startswith("QUEUED")
    assert pipeline_stage("PROCESSING", "PENDING", None)[0] == "EXTRACTING TEXT"
    assert pipeline_stage("COMPLETED", "PENDING", None)[0].startswith("EXTRACTED")
    label, progress = pipeline_stage("COMPLETED", "PROCESSING", "embedding e5_correct (3/5)")
    assert "e5_correct" in label and 0.5 < progress < 1
    assert pipeline_stage("COMPLETED", "COMPLETED", "ready") == ("READY", 1.0)
    assert pipeline_stage("FAILED", "PENDING", None)[0] == "EXTRACTION_FAILED"
    assert pipeline_stage("COMPLETED", "FAILED", None)[0] == "INDEXING_FAILED"


def test_migration_downgrade_and_upgrade_cycle(pg):
    from alembic import command
    from alembic.config import Config

    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))
    command.downgrade(cfg, "0002_vector_search")
    cols = {r[0] for r in q(pg, "SELECT column_name FROM information_schema.columns WHERE table_name='documents'")}
    assert "index_stage" not in cols
    command.downgrade(cfg, "base")
    assert q(pg, "SELECT to_regclass('public.chunks')")[0][0] is None
    command.upgrade(cfg, "head")
    assert q(pg, "SELECT to_regclass('public.chunk_embeddings')")[0][0] is not None


def test_vectors_are_stored_inline_at_4_bytes_per_dimension_plus_header(pg):
    from app.u3_store import index_job

    index_job(add_doc(pg, "a.txt", DOC_A))
    rows = dict(q(pg, "SELECT model_key, MAX(pg_column_size(embedding)) FROM chunk_embeddings GROUP BY 1"))
    assert rows["own_simcse"] == 4 * 768 + 8 and rows["multilingual_minilm"] == 4 * 384 + 8
    assert q(pg, "SELECT attstorage FROM pg_attribute WHERE attrelid='chunk_embeddings'::regclass AND attname='embedding'")[0][0] == "p"
