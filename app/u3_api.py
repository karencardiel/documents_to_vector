"""U3T01 document lifecycle, vector search, analytics and tool-calling RAG endpoints."""
from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy import text

from app.config import settings
from app.database import SessionLocal
from app.models import Job
from app.u3_embeddings import ALL_MODELS, MODEL_CONFIG, MODEL_LABELS, PRODUCTION_MODELS
from app.u3_store import pipeline_stage, semantic_search

router = APIRouter()


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    model_key: str = "e5_correct"
    top_k: int = Field(default=5, ge=1, le=50)


class AgentRequest(BaseModel):
    question: str = Field(min_length=1)
    model_key: str = "e5_correct"


@router.get("/models")
def models():
    return [
        {
            "model_key": k,
            "label": MODEL_LABELS[k],
            "model_id": MODEL_CONFIG[k]["model_id"],
            "dimension": MODEL_CONFIG[k]["dimension"],
            "max_seq_length": MODEL_CONFIG[k]["max_seq_length"],
            "production": k in PRODUCTION_MODELS,
        }
        for k in ALL_MODELS
    ]


@router.get("/documents")
def documents():
    db = SessionLocal()
    try:
        rows = db.execute(
            text(
                """SELECT d.id,d.job_id,d.filename,d.active,d.index_status,d.index_stage,d.chunk_count,
                   d.error_message,d.created_at,d.indexed_at,d.index_attempts,
                   j.status AS extraction_status,j.attempts,j.file_size_bytes,j.content_type,
                   j.metadata_info,j.error_code,j.error_message AS extraction_error
                   FROM documents d JOIN jobs j ON j.id=d.job_id ORDER BY d.created_at DESC"""
            )
        ).mappings().all()
        out = []
        for r in rows:
            item = dict(r)
            ext = str(item["extraction_status"]).replace("JobStatus.", "")
            item["extraction_status"] = ext
            stage, progress = pipeline_stage(ext, item["index_status"], item.get("index_stage"))
            item["pipeline_stage"], item["progress"] = stage, progress
            out.append(item)
        return out
    finally:
        db.close()


@router.get("/documents/{document_id}/chunks")
def document_chunks(document_id: uuid.UUID, limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0)):
    db = SessionLocal()
    try:
        doc = db.execute(text("SELECT filename FROM documents WHERE id=:id"), {"id": str(document_id)}).first()
        if not doc:
            raise HTTPException(404, "Document not found")
        rows = db.execute(
            text(
                """SELECT id AS chunk_id, position, chunk_text, word_count FROM chunks
                   WHERE document_id=:id ORDER BY position LIMIT :l OFFSET :o"""
            ),
            {"id": str(document_id), "l": limit, "o": offset},
        ).mappings().all()
        return {"document_id": str(document_id), "filename": doc[0], "chunks": [dict(r) for r in rows]}
    finally:
        db.close()


def _set_active(document_id, active: bool):
    db = SessionLocal()
    try:
        # Only the registry row changes: chunks and embeddings are untouched (no re-processing).
        result = db.execute(
            text(
                """UPDATE documents SET active=:active, active_changed_at=NOW() WHERE id=:id
                   RETURNING id,active,index_status"""
            ),
            {"active": active, "id": str(document_id)},
        ).mappings().first()
        if not result:
            raise HTTPException(404, "Document not found")
        db.commit()
        return dict(result)
    finally:
        db.close()


@router.post("/documents/{document_id}/deactivate")
def deactivate(document_id: uuid.UUID):
    return _set_active(document_id, False)


@router.post("/documents/{document_id}/reactivate")
def reactivate(document_id: uuid.UUID):
    return _set_active(document_id, True)


@router.delete("/documents/{document_id}")
def delete_document(document_id: uuid.UUID):
    db = SessionLocal()
    try:
        job = db.query(Job).filter(Job.id == document_id).first()
        if not job:
            raise HTTPException(404, "Document not found")
        counts = db.execute(
            text(
                """SELECT (SELECT COUNT(*) FROM chunks WHERE document_id=:id) AS chunks,
                   (SELECT COUNT(*) FROM chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id
                     WHERE c.document_id=:id) AS vectors"""
            ),
            {"id": str(document_id)},
        ).mappings().one()
        path = Path(job.file_path) if job.file_path else None
        db.delete(job)  # ON DELETE CASCADE: jobs -> documents -> chunks -> chunk_embeddings
        db.commit()
        if path and path.exists():
            try:
                path.unlink()
            except OSError:
                pass
        return {"deleted": str(document_id), "chunks_removed": counts["chunks"], "vectors_removed": counts["vectors"]}
    finally:
        db.close()


@router.post("/documents/reindex-pending")
def reindex_pending_documents():
    """Queue indexing for documents whose extraction finished but that are not indexed yet."""
    from app.u3_tasks import index_document

    db = SessionLocal()
    try:
        ids = db.execute(
            text(
                """SELECT d.id FROM documents d JOIN jobs j ON j.id=d.job_id
                   WHERE d.index_status IN ('PENDING','FAILED') AND j.status='COMPLETED'
                     AND j.extracted_text IS NOT NULL"""
            )
        ).scalars().all()
        for document_id in ids:
            index_document.delay(str(document_id))
        return {"queued_count": len(ids), "document_ids": [str(i) for i in ids]}
    finally:
        db.close()


@router.post("/search")
def search(req: SearchRequest):
    if req.model_key not in ALL_MODELS:
        raise HTTPException(400, f"Unknown model. Use one of: {', '.join(ALL_MODELS)}")
    try:
        results = semantic_search(req.query, req.model_key, req.top_k, active_only=True)
    except Exception as exc:  # model download / DB errors
        raise HTTPException(500, str(exc))
    return {"query": req.query, "model_key": req.model_key, "results": results}


@router.get("/analytics/storage")
def storage_analytics():
    db = SessionLocal()
    try:
        totals = db.execute(
            text(
                """SELECT (SELECT COUNT(*) FROM documents) AS documents,
                   (SELECT COUNT(*) FROM documents WHERE active) AS active_documents,
                   (SELECT COUNT(*) FROM chunks) AS chunks,
                   (SELECT COUNT(*) FROM chunk_embeddings) AS vectors,
                   pg_size_pretty(pg_total_relation_size('chunk_embeddings')) AS embedding_table_size,
                   pg_total_relation_size('chunk_embeddings') AS embedding_table_bytes,
                   pg_size_pretty(pg_relation_size('chunk_embeddings')) AS embedding_heap_size,
                   pg_size_pretty(pg_indexes_size('chunk_embeddings')) AS embedding_index_size,
                   pg_size_pretty(pg_total_relation_size('chunks')) AS chunks_table_size"""
            )
        ).mappings().one()
        per_model = db.execute(
            text(
                """SELECT model_key, MIN(dimension) AS dimension, COUNT(*) AS vectors,
                   ROUND(AVG(pg_column_size(embedding))) AS avg_vector_bytes
                   FROM chunk_embeddings GROUP BY model_key ORDER BY model_key"""
            )
        ).mappings().all()
        return {**dict(totals), "per_model": [dict(r) for r in per_model]}
    finally:
        db.close()


@router.get("/agent/config")
def agent_config():
    from app.u3_agent import SYSTEM_PROMPT

    return {
        "configured": bool(settings.LLM_API_KEY),
        "model": settings.LLM_MODEL,
        "base_url": settings.LLM_BASE_URL or "(provider default)",
        "temperature": settings.LLM_TEMPERATURE,
        "max_tool_calls": settings.AGENT_MAX_TOOL_CALLS,
        "top_k": settings.AGENT_TOP_K,
        "system_prompt": SYSTEM_PROMPT,
    }


@router.post("/agent")
def rag_agent(req: AgentRequest):
    from app.u3_agent import run_agent

    if not settings.LLM_API_KEY:
        raise HTTPException(503, "Set LLM_API_KEY in your local .env to enable the RAG agent")
    if req.model_key not in PRODUCTION_MODELS:
        raise HTTPException(400, f"Agent retrieval model must be one of: {', '.join(PRODUCTION_MODELS)}")
    try:
        return run_agent(req.question, req.model_key)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(502, f"LLM or retrieval error: {exc}")
