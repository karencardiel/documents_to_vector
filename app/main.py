from __future__ import annotations

import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

import redis
from fastapi import Depends, FastAPI, File, HTTPException, Query, Response, UploadFile, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.database import get_db, init_db
from app.models import Job, JobStatus
from app.schemas import (
    HealthResponse,
    JobDetailResponse,
    JobListResponse,
    JobResponse,
    RecoverStaleResponse,
)
from app.tasks import process_document, recover_stale_jobs
from app.u3_store import register_document
from app.u3_api import router as u3_router

logger = logging.getLogger(__name__)

ALLOWED_FORMATS: dict[str, str] = {
    "application/pdf": "pdf",
    "image/png": "png",
    "image/jpeg": "jpg",
    "text/plain": "txt",
}

EXTENSION_TO_MIME: dict[str, str] = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".txt": "text/plain",
}

CHUNK_SIZE = 64 * 1024  # 64 KB streaming chunks
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _ensure_upload_dir() -> Path:
    upload_dir = settings.upload_path
    upload_dir.mkdir(parents=True, exist_ok=True)
    return upload_dir


@asynccontextmanager
async def lifespan(_app: FastAPI):
    _ensure_upload_dir()
    if settings.AUTO_CREATE_TABLES:
        init_db()
    yield


app = FastAPI(
    title="Document Intelligence API",
    description="Asynchronous pipeline para procesamiento de documentos",
    version="1.1.0",
    lifespan=lifespan,
)
app.include_router(u3_router, prefix="/api/u3", tags=["U3T01 Vector Search"])


def _normalize_content_type(raw_content_type: Optional[str], filename: str) -> str:
    base = (raw_content_type or "").split(";", 1)[0].strip().lower()
    if base == "image/jpg":
        base = "image/jpeg"
    if base in ALLOWED_FORMATS:
        return base
    # Fallback for generic clients (e.g. curl sending application/octet-stream)
    if base in {"", "application/octet-stream"}:
        ext = Path(filename).suffix.lower()
        if ext in EXTENSION_TO_MIME:
            return EXTENSION_TO_MIME[ext]
    return base


def _sanitize_filename(raw_filename: Optional[str], default_ext: str) -> str:
    if not raw_filename:
        return f"unnamed.{default_ext}"
    # Strip any directory components (both POSIX and Windows separators)
    basename = raw_filename.replace("\\", "/").split("/")[-1].strip()
    basename = SAFE_FILENAME_RE.sub("_", basename).lstrip(".")
    if not basename:
        return f"unnamed.{default_ext}"
    return basename[:200]


def _validate_magic_bytes(content_type: str, header_bytes: bytes) -> bool:
    if content_type == "application/pdf":
        return header_bytes.startswith(b"%PDF-")
    if content_type == "image/png":
        return header_bytes.startswith(b"\x89PNG\r\n\x1a\n")
    if content_type == "image/jpeg":
        return header_bytes.startswith(b"\xff\xd8\xff")
    if content_type == "text/plain":
        if b"\x00" in header_bytes:
            return False
        for enc in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
            try:
                header_bytes.decode(enc)
                return True
            except UnicodeDecodeError:
                continue
        return False
    return False


def _remove_file_quietly(path: Path) -> None:
    try:
        if path.exists():
            path.unlink()
    except OSError as exc:
        logger.warning("No se pudo eliminar archivo temporal %s: %s", path, exc)


@app.get("/health", response_model=HealthResponse)
def health_check(response: Response, db: Session = Depends(get_db)):
    db_status = "ok"
    redis_status = "ok"

    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        logger.warning("Healthcheck DB error: %s", exc)
        db_status = "error"

    try:
        client = redis.Redis.from_url(
            settings.broker_url,
            socket_connect_timeout=2,
            socket_timeout=2,
        )
        client.ping()
        client.close()
    except Exception as exc:
        logger.warning("Healthcheck Redis error: %s", exc)
        redis_status = "error"

    overall = "ok" if (db_status == "ok" and redis_status == "ok") else "degraded"
    if overall != "ok":
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(status=overall, database=db_status, redis=redis_status)


@app.post("/upload", response_model=JobResponse, status_code=status.HTTP_202_ACCEPTED)
def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """
    Recibe un documento, valida formato/tamaño real en streaming, lo almacena
    físicamente (Claim-Check) y encola un trabajo asíncrono para su procesamiento.
    """
    raw_name = file.filename or ""
    content_type = _normalize_content_type(file.content_type, raw_name)
    if content_type not in ALLOWED_FORMATS:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Formato no soportado. Se permite: {list(ALLOWED_FORMATS.keys())}",
        )

    # Fast-path checks when Content-Length is available (real enforcement happens during streaming)
    if file.size is not None:
        if file.size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="El archivo está vacío (0 bytes)",
            )
        if file.size > settings.MAX_FILE_SIZE_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"El archivo excede el límite de {settings.MAX_FILE_SIZE_BYTES} bytes",
            )

    ext = ALLOWED_FORMATS[content_type]
    display_filename = _sanitize_filename(file.filename, ext)
    job_id = uuid.uuid4()
    upload_dir = _ensure_upload_dir()

    # Store safely inside UPLOAD_DIR and assert resolved path stays inside upload_dir
    disk_path = (upload_dir / f"{job_id}_{display_filename}").resolve()
    if upload_dir not in disk_path.parents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Nombre de archivo inválido",
        )

    # 1. Stream payload to disk while enforcing size and validating magic bytes
    total_bytes = 0
    header_sample = bytearray()
    try:
        with open(disk_path, "wb") as buffer:
            while True:
                chunk = file.file.read(CHUNK_SIZE)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > settings.MAX_FILE_SIZE_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"El archivo excede el límite de {settings.MAX_FILE_SIZE_BYTES} bytes",
                    )
                if len(header_sample) < 4096:
                    header_sample.extend(chunk[: 4096 - len(header_sample)])
                buffer.write(chunk)
    except HTTPException:
        _remove_file_quietly(disk_path)
        raise
    except Exception as exc:
        _remove_file_quietly(disk_path)
        logger.exception("Error guardando archivo en disco: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error guardando el archivo.",
        )

    if total_bytes == 0:
        _remove_file_quietly(disk_path)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="El archivo está vacío (0 bytes)",
        )

    if not _validate_magic_bytes(content_type, bytes(header_sample)):
        _remove_file_quietly(disk_path)
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"El contenido real del archivo no coincide con el tipo declarado ({content_type})",
        )

    # 2. Persist job reference in DB; clean up file on failure
    new_job = Job(
        id=job_id,
        filename=display_filename,
        file_path=str(disk_path),
        content_type=content_type,
        file_size_bytes=total_bytes,
        status=JobStatus.PENDING,
        attempts=0,
    )
    try:
        db.add(new_job)
        db.flush()
        register_document(db, job_id, display_filename)
        db.commit()
        db.refresh(new_job)
    except Exception as exc:
        db.rollback()
        _remove_file_quietly(disk_path)
        logger.exception("Error registrando job en BD: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Error registrando el trabajo en la base de datos.",
        )

    # 3. Enqueue Celery task; roll back DB record and remove file if broker fails
    try:
        process_document.delay(str(new_job.id), str(disk_path), content_type)
    except Exception as exc:
        logger.exception("Error encolando tarea en Celery/Redis: %s", exc)
        try:
            db.delete(new_job)
            db.commit()
        except Exception:
            db.rollback()
        _remove_file_quietly(disk_path)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="No se pudo encolar el trabajo; el broker no está disponible.",
        )

    return new_job


@app.post("/jobs/recover-stale", response_model=RecoverStaleResponse)
def trigger_stale_recovery(
    timeout_seconds: Optional[int] = Query(default=None, ge=1),
    db: Session = Depends(get_db),
):
    """Reconcilia trabajos atascados en estado PROCESSING."""
    result = recover_stale_jobs(db, timeout_seconds=timeout_seconds)
    return RecoverStaleResponse(**result)


@app.get("/jobs", response_model=JobListResponse)
def list_jobs(
    status_filter: Optional[JobStatus] = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
):
    """Lista los trabajos registrados, con filtro opcional por estado y paginación."""
    query = db.query(Job)
    if status_filter is not None:
        query = query.filter(Job.status == status_filter)

    total = query.count()
    items = (
        query.order_by(Job.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return JobListResponse(items=items, total=total)


@app.get("/jobs/{job_id}", response_model=JobDetailResponse)
def get_job_status(job_id: uuid.UUID, db: Session = Depends(get_db)):
    """
    Consulta el estado actual del procesamiento, timestamps, metadatos y texto extraído.
    """
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Trabajo no encontrado",
        )
    return job


@app.delete("/jobs/{job_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_job(job_id: uuid.UUID, db: Session = Depends(get_db)):
    """Elimina el registro del trabajo y su archivo físico en disco si existe."""
    job = db.query(Job).filter(Job.id == job_id).first()
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Trabajo no encontrado",
        )

    file_path = job.file_path
    db.delete(job)
    db.commit()

    if file_path and os.path.exists(file_path):
        _remove_file_quietly(Path(file_path))

    return Response(status_code=status.HTTP_204_NO_CONTENT)
