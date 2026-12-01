"""Persistence and exact pgvector retrieval for U3T01."""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone

from sqlalchemy import text

from app.config import settings
from app.database import SessionLocal
from app.u3_chunking import chunk_text
from app.u3_embeddings import ALL_MODELS, EVAL_ONLY_MODELS, MODEL_CONFIG, PRODUCTION_MODELS, embed_texts

SEARCH_MODELS = list(ALL_MODELS)


def vector_literal(vec) -> str:
    return "[" + ",".join(f"{float(x):.8f}" for x in vec) + "]"


def models_to_index() -> list[str]:
    return PRODUCTION_MODELS + (EVAL_ONLY_MODELS if settings.INDEX_EVAL_CONFIGS else [])


def register_document(db, job_id, filename):
    db.execute(
        text(
            """INSERT INTO documents(id,job_id,filename,active,index_status)
               VALUES(:id,:job_id,:filename,TRUE,'PENDING')
               ON CONFLICT(job_id) DO UPDATE SET filename=EXCLUDED.filename"""
        ),
        {"id": str(job_id), "job_id": str(job_id), "filename": filename},
    )


class AlreadyClaimed(Exception):
    """Another worker is (or was) indexing this document; duplicate delivery is ignored."""


def _set_stage(db, doc_id, stage):
    db.execute(text("UPDATE documents SET index_stage=:s WHERE id=:id"), {"s": stage, "id": str(doc_id)})
    db.commit()


def claim_for_indexing(db, doc_id, force: bool = False) -> bool:
    """Atomically move PENDING/FAILED -> PROCESSING so a duplicate delivery cannot corrupt state."""
    states = "('PENDING','FAILED','COMPLETED')" if force else "('PENDING','FAILED')"
    row = db.execute(
        text(
            f"""UPDATE documents SET index_status='PROCESSING', index_stage='starting',
                  index_started_at=NOW(), index_attempts=index_attempts+1, error_message=NULL
                WHERE id=:id AND index_status IN {states} RETURNING id"""
        ),
        {"id": str(doc_id)},
    ).first()
    db.commit()
    return row is not None


def index_job(job_id: str, force: bool = False):
    """Chunk the extracted text and embed it with every configured model, then mark COMPLETED."""
    db = SessionLocal()
    doc_id = uuid.UUID(str(job_id))
    claimed = False
    try:
        job = db.execute(
            text("SELECT filename, extracted_text FROM jobs WHERE id=:id"), {"id": str(doc_id)}
        ).mappings().first()
        if not job:
            raise ValueError("Document not found")
        if not (job["extracted_text"] or "").strip():
            db.execute(
                text("UPDATE documents SET index_status='FAILED', error_message=:e, index_stage='failed' WHERE id=:id"),
                {"e": "No extracted text available for vector indexing", "id": str(doc_id)},
            )
            db.commit()
            raise ValueError("No extracted text available for vector indexing")
        if not claim_for_indexing(db, doc_id, force=force):
            return {"document_id": str(job_id), "status": "SKIPPED", "reason": "already claimed or completed"}
        claimed = True

        _set_stage(db, doc_id, "chunking")
        db.execute(text("DELETE FROM chunks WHERE document_id=:id"), {"id": str(doc_id)})
        pieces = chunk_text(job["extracted_text"])
        if not pieces:
            raise ValueError("Chunking produced no text")
        chunk_ids = []
        for pos, piece in enumerate(pieces):
            chunk_ids.append(
                db.execute(
                    text(
                        """INSERT INTO chunks(document_id,position,chunk_text,word_count)
                           VALUES(:doc,:pos,:body,:wc) RETURNING id"""
                    ),
                    {"doc": str(doc_id), "pos": pos, "body": piece, "wc": len(piece.split())},
                ).scalar_one()
            )
        db.commit()

        keys = models_to_index()
        for n, model_key in enumerate(keys, start=1):
            _set_stage(db, doc_id, f"embedding {model_key} ({n}/{len(keys)})")
            vectors = embed_texts(pieces, model_key, "document")
            cfg = MODEL_CONFIG[model_key]
            db.execute(
                text(
                    """INSERT INTO chunk_embeddings(chunk_id,model_key,model_id,dimension,embedding)
                       VALUES(:chunk,:key,:model,:dim,CAST(:vec AS vector))
                       ON CONFLICT(chunk_id,model_key) DO UPDATE SET model_id=EXCLUDED.model_id,
                       dimension=EXCLUDED.dimension,embedding=EXCLUDED.embedding"""
                ),
                [
                    {"chunk": cid, "key": model_key, "model": cfg["model_id"], "dim": cfg["dimension"], "vec": vector_literal(v)}
                    for cid, v in zip(chunk_ids, vectors)
                ],
            )
            db.commit()

        db.execute(
            text(
                """UPDATE documents SET index_status='COMPLETED', index_stage='ready', chunk_count=:n,
                   indexed_at=:now, error_message=NULL WHERE id=:id"""
            ),
            {"n": len(pieces), "now": datetime.now(timezone.utc), "id": str(doc_id)},
        )
        db.commit()
        return {"document_id": str(job_id), "chunks": len(pieces), "status": "COMPLETED"}
    except Exception as exc:
        db.rollback()
        if claimed:
            db.execute(
                text("UPDATE documents SET index_status='FAILED', index_stage='failed', error_message=:err WHERE id=:id"),
                {"err": str(exc)[:4000], "id": str(doc_id)},
            )
            db.commit()
        raise
    finally:
        db.close()


def recover_stale_indexing(timeout_seconds: int | None = None, max_attempts: int | None = None):
    """Re-queue documents whose indexing worker died (PROCESSING for too long)."""
    timeout = timeout_seconds if timeout_seconds is not None else settings.STALE_PROCESSING_TIMEOUT_SECONDS
    limit = max_attempts if max_attempts is not None else settings.INDEX_MAX_ATTEMPTS
    db = SessionLocal()
    try:
        requeue = db.execute(
            text(
                """UPDATE documents SET index_status='PENDING', index_stage='recovered (stale)'
                   WHERE index_status='PROCESSING' AND index_attempts < :lim
                     AND index_started_at < NOW() - (:t || ' seconds')::interval RETURNING id"""
            ),
            {"t": str(int(timeout)), "lim": limit},
        ).scalars().all()
        failed = db.execute(
            text(
                """UPDATE documents SET index_status='FAILED', index_stage='failed',
                   error_message='Indexing worker lost and attempts exhausted'
                   WHERE index_status='PROCESSING' AND index_attempts >= :lim
                     AND index_started_at < NOW() - (:t || ' seconds')::interval RETURNING id"""
            ),
            {"t": str(int(timeout)), "lim": limit},
        ).scalars().all()
        db.commit()
        return {"requeued": [str(i) for i in requeue], "failed": [str(i) for i in failed]}
    finally:
        db.close()


def make_ref(filename: str, position: int) -> str:
    """Stable chunk reference used for labels and citations (chunk ids change on re-indexing)."""
    return f"{filename}#{position}"


def semantic_search(query: str, model_key: str = "e5_correct", top_k: int = 5, active_only: bool = True):
    if model_key not in SEARCH_MODELS:
        raise ValueError(f"Unknown model_key: {model_key}")
    if not query.strip():
        return []
    qvec = embed_texts([query], model_key, "query")[0]
    literal = vector_literal(qvec)
    db = SessionLocal()
    try:
        filter_sql = "AND d.active=TRUE" if active_only else ""
        rows = db.execute(
            text(
                f"""SELECT c.id AS chunk_id, c.position, c.chunk_text, d.id AS document_id,
                    d.filename, d.active, 1-(e.embedding <=> CAST(:qvec AS vector)) AS similarity
                    FROM chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id
                    JOIN documents d ON d.id=c.document_id
                    WHERE e.model_key=:model AND d.index_status='COMPLETED' {filter_sql}
                    ORDER BY e.embedding <=> CAST(:qvec AS vector) ASC, c.id ASC LIMIT :k"""
            ),
            {"qvec": literal, "model": model_key, "k": top_k},
        ).mappings().all()
        out = []
        for rank, r in enumerate(rows, start=1):
            item = dict(r)
            item["similarity"] = float(item["similarity"])
            item["rank"] = rank
            item["ref"] = make_ref(item["filename"], item["position"])
            out.append(item)
        return out
    finally:
        db.close()


STAGE_RE = re.compile(r"\((\d+)/(\d+)\)")


def pipeline_stage(extraction_status: str, index_status: str, index_stage: str | None):
    """Human-readable position of a document on the road upload -> extract -> chunk -> embed -> ready."""
    if extraction_status == "FAILED":
        return "EXTRACTION_FAILED", 0.25
    if extraction_status == "PENDING":
        return "QUEUED (waiting for worker)", 0.05
    if extraction_status == "PROCESSING":
        return "EXTRACTING TEXT", 0.25
    if index_status == "FAILED":
        return "INDEXING_FAILED", 0.5
    if index_status == "PENDING":
        return "EXTRACTED (waiting for indexing)", 0.45
    if index_status == "PROCESSING":
        stage = index_stage or "indexing"
        m = STAGE_RE.search(stage)
        frac = int(m.group(1)) / int(m.group(2)) if m else 0.0
        return f"INDEXING: {stage}", round(0.5 + 0.5 * frac * 0.95, 2)
    return "READY", 1.0
