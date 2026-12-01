from __future__ import annotations

import logging
import os
import time
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import fitz  # PyMuPDF
import pytesseract
from celery import Celery
from celery.exceptions import Retry
from PIL import Image, ImageOps, UnidentifiedImageError
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import SessionLocal
from app.models import Job, JobStatus

logger = logging.getLogger(__name__)

celery_app = Celery("document_pipeline")

celery_app.conf.update(
    broker_url=settings.broker_url,
    result_backend=settings.result_backend,
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    result_expires=3600,
    worker_prefetch_multiplier=1,
    broker_transport_options={
        "visibility_timeout": 3600,
    },
    task_track_started=True,
    # Tolerancia a fallos de workers (redelivery)
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    beat_schedule={
        "recover-stale-processing-jobs": {
            "task": "app.tasks.recover_stale_processing_jobs",
            "schedule": 300.0,
        },
        "recover-stale-indexing": {
            "task": "app.u3_tasks.recover_stale_indexing",
            "schedule": 300.0,
        },
    },
)


class DocumentProcessingError(Exception):
    """Base error with a structured error_code."""

    def __init__(self, message: str, error_code: str = "PROCESSING_ERROR") -> None:
        super().__init__(message)
        self.error_code = error_code


class PermanentDocumentError(DocumentProcessingError):
    """Non-retryable error (corrupt input, unsupported format, empty text, missing file)."""


class TransientDocumentError(DocumentProcessingError):
    """Retryable error (temporary I/O, DB, or external runtime failure)."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _get_tesseract_version() -> str:
    try:
        return str(pytesseract.get_tesseract_version())
    except Exception:
        return "unknown"


def _normalize_content_type(content_type: Optional[str]) -> str:
    if not content_type:
        return ""
    base = content_type.split(";", 1)[0].strip().lower()
    if base == "image/jpg":
        return "image/jpeg"
    return base


def extract_text_from_pdf(file_path: str) -> tuple[str, dict[str, Any]]:
    page_texts: list[str] = []
    page_parsers: list[dict[str, Any]] = []
    native_pages = 0
    ocr_pages = 0

    try:
        with fitz.open(file_path) as doc:
            page_count = doc.page_count
            raw_meta = doc.metadata or {}

            for page_idx, page in enumerate(doc, start=1):
                native_text = (page.get_text("text") or "").strip()
                non_ws_chars = len("".join(native_text.split()))
                chosen_text = native_text
                page_parser = "PyMuPDF (native)"

                if non_ws_chars < settings.OCR_MIN_PAGE_TEXT_CHARS:
                    # Render at high DPI in strict RGB without alpha channel to avoid PIL errors
                    pix = page.get_pixmap(
                        dpi=settings.OCR_DPI,
                        colorspace=fitz.csRGB,
                        alpha=False,
                    )
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    try:
                        ocr_text = pytesseract.image_to_string(
                            img, lang=settings.OCR_LANG
                        ).strip()
                    finally:
                        img.close()

                    if len("".join(ocr_text.split())) > non_ws_chars:
                        chosen_text = ocr_text
                        page_parser = "PyTesseract (OCR)"

                if page_parser == "PyTesseract (OCR)":
                    ocr_pages += 1
                else:
                    native_pages += 1

                if chosen_text:
                    page_texts.append(chosen_text)

                page_parsers.append(
                    {
                        "page": page_idx,
                        "parser": page_parser,
                        "char_count": len(chosen_text),
                        "word_count": len(chosen_text.split()),
                    }
                )
    except (fitz.FileDataError, RuntimeError, ValueError) as exc:
        raise PermanentDocumentError(
            f"PDF corrupto o ilegible: {exc}",
            error_code="CORRUPT_PDF",
        ) from exc
    except pytesseract.TesseractNotFoundError as exc:
        raise TransientDocumentError(
            f"Tesseract no está disponible en el worker: {exc}",
            error_code="OCR_ENGINE_UNAVAILABLE",
        ) from exc
    except pytesseract.TesseractError as exc:
        raise PermanentDocumentError(
            f"Error de Tesseract al procesar PDF: {exc}",
            error_code="OCR_FAILED",
        ) from exc

    full_text = "\n\n".join(page_texts)

    pymupdf_version = getattr(fitz, "VersionBind", getattr(fitz, "__version__", "unknown"))
    if ocr_pages == 0:
        parser_used = "PyMuPDF (native)"
        parser_version = str(pymupdf_version)
    elif native_pages == 0:
        parser_used = "PyTesseract (OCR)"
        parser_version = f"pymupdf={pymupdf_version}; tesseract={_get_tesseract_version()}"
    else:
        parser_used = "PyMuPDF + PyTesseract (hybrid)"
        parser_version = f"pymupdf={pymupdf_version}; tesseract={_get_tesseract_version()}"

    metadata: dict[str, Any] = {
        "page_count": page_count,
        "native_pages_count": native_pages,
        "ocr_pages_count": ocr_pages,
        "page_parsers": page_parsers,
        "format": raw_meta.get("format") or "PDF",
        "title": raw_meta.get("title") or "",
        "author": raw_meta.get("author") or "",
        "parser_used": parser_used,
        "parser_version": parser_version,
        "ocr_lang": settings.OCR_LANG if ocr_pages > 0 else None,
        "ocr_dpi": settings.OCR_DPI if ocr_pages > 0 else None,
        "word_count": len(full_text.split()),
        "char_count": len(full_text),
    }
    return full_text, metadata


def extract_text_from_image(file_path: str) -> tuple[str, dict[str, Any]]:
    try:
        with Image.open(file_path) as raw_img:
            img_format = raw_img.format
            img_mode = raw_img.mode
            transposed = ImageOps.exif_transpose(raw_img)
            rgb_img = transposed.convert("RGB") if transposed.mode != "RGB" else transposed
            width, height = rgb_img.size
            try:
                text = pytesseract.image_to_string(rgb_img, lang=settings.OCR_LANG).strip()
            finally:
                if rgb_img is not raw_img:
                    rgb_img.close()
                if transposed is not raw_img and transposed is not rgb_img:
                    transposed.close()
    except (UnidentifiedImageError, ValueError) as exc:
        raise PermanentDocumentError(
            f"Imagen corrupta o formato inválido: {exc}",
            error_code="CORRUPT_IMAGE",
        ) from exc
    except pytesseract.TesseractNotFoundError as exc:
        raise TransientDocumentError(
            f"Tesseract no está disponible en el worker: {exc}",
            error_code="OCR_ENGINE_UNAVAILABLE",
        ) from exc
    except pytesseract.TesseractError as exc:
        raise PermanentDocumentError(
            f"Error de Tesseract al procesar imagen: {exc}",
            error_code="OCR_FAILED",
        ) from exc

    metadata: dict[str, Any] = {
        "width": width,
        "height": height,
        "format": img_format,
        "mode": img_mode,
        "parser_used": "PyTesseract",
        "parser_version": _get_tesseract_version(),
        "ocr_lang": settings.OCR_LANG,
        "word_count": len(text.split()),
        "char_count": len(text),
    }
    return text, metadata


def extract_text_from_txt(file_path: str) -> tuple[str, dict[str, Any]]:
    with open(file_path, "rb") as f:
        raw_bytes = f.read()

    decoded_text: Optional[str] = None
    detected_encoding = "utf-8"
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded_text = raw_bytes.decode(encoding)
            detected_encoding = encoding
            break
        except UnicodeDecodeError:
            continue

    if decoded_text is None:
        raise PermanentDocumentError(
            "No se pudo decodificar el archivo de texto",
            error_code="TEXT_DECODE_ERROR",
        )

    text = decoded_text.strip()
    metadata: dict[str, Any] = {
        "size_bytes": len(raw_bytes),
        "encoding": detected_encoding,
        "parser_used": "Python standard library",
        "parser_version": "stdlib",
        "word_count": len(text.split()),
        "char_count": len(text),
    }
    return text, metadata


def _safe_update_job_failure(
    db: Session,
    job_uuid: uuid.UUID,
    *,
    error_code: str,
    error_message: str,
    duration_ms: int,
    attempts: Optional[int] = None,
    mark_failed: bool = True,
) -> None:
    """Safely persist failure or retry state without masking the original error."""
    try:
        db.rollback()
        job = db.query(Job).filter(Job.id == job_uuid).first()
        if not job:
            return

        now = _utc_now()
        # Copy dict so SQLAlchemy always detects mutation on JSON columns
        updated_meta = dict(job.metadata_info or {})
        effective_attempts = attempts if attempts is not None else (job.attempts or 1)
        updated_meta["attempts"] = effective_attempts
        updated_meta["processing_duration_ms"] = duration_ms
        updated_meta["last_error_code"] = error_code

        job.metadata_info = updated_meta
        job.error_code = error_code
        job.error_message = error_message
        job.updated_at = now
        if mark_failed:
            # SAVEPOINT: if the registry update fails it must not discard the job's error_code above.
            try:
                from sqlalchemy import text as sql_text
                with db.begin_nested():
                    db.execute(sql_text("UPDATE documents SET index_status='FAILED', index_stage='failed', error_message=:err WHERE id=:id"),
                               {"err": error_message[:4000], "id": str(job_uuid)})
            except Exception:
                logger.warning("Could not mark document %s as FAILED in the registry", job_uuid)
        if mark_failed:
            job.status = JobStatus.FAILED
            job.failed_at = now
        else:
            job.status = JobStatus.PENDING

        db.commit()
    except SQLAlchemyError as db_exc:
        logger.exception(
            "No se pudo actualizar el estado del job %s en PostgreSQL: %s",
            job_uuid,
            db_exc,
        )
        try:
            db.rollback()
        except Exception:
            pass


@celery_app.task(
    bind=True,
    max_retries=settings.TASK_MAX_RETRIES,
    acks_late=True,
    name="app.tasks.process_document",
)
def process_document(self, job_id: str, file_path: str, content_type: str) -> dict[str, Any]:
    start_perf = time.perf_counter()
    db: Session = SessionLocal()

    try:
        try:
            job_uuid = uuid.UUID(str(job_id))
        except (TypeError, ValueError) as exc:
            raise PermanentDocumentError(
                f"job_id inválido: {job_id}",
                error_code="INVALID_JOB_ID",
            ) from exc

        job = db.query(Job).filter(Job.id == job_uuid).first()
        if not job:
            logger.warning("Job %s no encontrado en la base de datos", job_id)
            return {"status": "not_found", "job_id": str(job_uuid)}

        # Idempotency guard: if already completed, skip duplicate delivery
        if job.status == JobStatus.COMPLETED:
            logger.info("Job %s ya está COMPLETED; omitiendo entrega duplicada", job_uuid)
            return {"status": "already_completed", "job_id": str(job_uuid)}

        now = _utc_now()
        job.status = JobStatus.PROCESSING
        job.started_at = now
        job.updated_at = now
        job.failed_at = None
        job.error_code = None
        job.error_message = None
        job.attempts = (job.attempts or 0) + 1
        current_attempts = job.attempts
        db.commit()

        # Verify physical file exists and is non-empty
        if not os.path.isfile(file_path):
            raise PermanentDocumentError(
                f"Archivo no encontrado en disco: {file_path}",
                error_code="FILE_NOT_FOUND",
            )

        file_size = os.path.getsize(file_path)
        if file_size == 0:
            raise PermanentDocumentError(
                "El archivo subido está vacío (0 bytes)",
                error_code="EMPTY_FILE",
            )

        normalized_ct = _normalize_content_type(content_type)
        if normalized_ct == "application/pdf":
            extracted_text, metadata = extract_text_from_pdf(file_path)
        elif normalized_ct in {"image/png", "image/jpeg"}:
            extracted_text, metadata = extract_text_from_image(file_path)
        elif normalized_ct == "text/plain":
            extracted_text, metadata = extract_text_from_txt(file_path)
        else:
            raise PermanentDocumentError(
                f"Formato no soportado por el motor de extracción: {content_type}",
                error_code="UNSUPPORTED_FORMAT",
            )

        if not extracted_text.strip():
            raise PermanentDocumentError(
                "No se pudo extraer ningún texto legible del documento (archivo vacío o ruido)",
                error_code="EMPTY_EXTRACTED_TEXT",
            )

        duration_ms = int((time.perf_counter() - start_perf) * 1000)
        completed_at = _utc_now()

        final_metadata = dict(metadata)
        final_metadata.update(
            {
                "attempts": current_attempts,
                "file_size_bytes": file_size,
                "content_type": normalized_ct,
                "processing_duration_ms": duration_ms,
            }
        )

        job.extracted_text = extracted_text.replace("\x00", "").strip()
        job.file_size_bytes = file_size
        job.content_type = normalized_ct
        job.metadata_info = final_metadata
        job.status = JobStatus.COMPLETED
        job.completed_at = completed_at
        job.updated_at = completed_at
        db.commit()

        # U3T01: enqueue chunking + embedding after successful extraction.
        try:
            from app.u3_tasks import index_document
            index_document.delay(str(job_uuid))
        except Exception as enqueue_exc:
            logger.exception("Could not enqueue vector indexing for %s: %s", job_uuid, enqueue_exc)
            try:
                from sqlalchemy import text as sql_text
                db.execute(sql_text("UPDATE documents SET index_status='FAILED', error_message=:err WHERE id=:id"),
                           {"err": str(enqueue_exc)[:4000], "id": str(job_uuid)})
                db.commit()
            except Exception:
                db.rollback()

        return {"status": "success", "job_id": str(job_uuid)}

    except Retry:
        raise

    except PermanentDocumentError as exc:
        duration_ms = int((time.perf_counter() - start_perf) * 1000)
        if "job_uuid" in locals():
            _safe_update_job_failure(
                db,
                job_uuid,
                error_code=exc.error_code,
                error_message=str(exc),
                duration_ms=duration_ms,
                attempts=locals().get("current_attempts"),
                mark_failed=True,
            )
        # Re-raise so Celery & Flower record task state as FAILURE (not SUCCESS)
        raise

    except (TransientDocumentError, OperationalError, OSError) as exc:
        duration_ms = int((time.perf_counter() - start_perf) * 1000)
        error_code = getattr(exc, "error_code", "TRANSIENT_ERROR")
        retries_done = getattr(self.request, "retries", 0)
        max_retries = self.max_retries if self.max_retries is not None else settings.TASK_MAX_RETRIES

        if retries_done < max_retries:
            countdown = settings.TASK_RETRY_BACKOFF_SECONDS * (2 ** retries_done)
            if "job_uuid" in locals():
                _safe_update_job_failure(
                    db,
                    job_uuid,
                    error_code=error_code,
                    error_message=f"Error transitorio (reintento {retries_done + 1}/{max_retries}): {exc}",
                    duration_ms=duration_ms,
                    attempts=locals().get("current_attempts"),
                    mark_failed=False,
                )
            raise self.retry(exc=exc, countdown=countdown)

        if "job_uuid" in locals():
            _safe_update_job_failure(
                db,
                job_uuid,
                error_code=error_code,
                error_message=f"Error tras agotar {max_retries} reintentos: {exc}",
                duration_ms=duration_ms,
                attempts=locals().get("current_attempts"),
                mark_failed=True,
            )
        raise

    except Exception as exc:
        duration_ms = int((time.perf_counter() - start_perf) * 1000)
        if "job_uuid" in locals():
            _safe_update_job_failure(
                db,
                job_uuid,
                error_code="UNEXPECTED_ERROR",
                error_message=f"Error inesperado procesando documento: {exc}",
                duration_ms=duration_ms,
                attempts=locals().get("current_attempts"),
                mark_failed=True,
            )
        raise

    finally:
        db.close()


def recover_stale_jobs(
    db: Session,
    timeout_seconds: Optional[int] = None,
) -> dict[str, Any]:
    """
    Reconciles jobs stuck in PROCESSING longer than timeout_seconds.
    Requeues jobs below TASK_MAX_RETRIES and fails exhausted jobs.
    """
    effective_timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else settings.STALE_PROCESSING_TIMEOUT_SECONDS
    )
    now = _utc_now()
    cutoff = now - timedelta(seconds=effective_timeout)

    stale_jobs = (
        db.query(Job)
        .filter(Job.status == JobStatus.PROCESSING)
        .filter(Job.updated_at < cutoff)
        .all()
    )

    requeued: list[str] = []
    failed: list[str] = []

    for job in stale_jobs:
        if (job.attempts or 0) < settings.TASK_MAX_RETRIES:
            job.status = JobStatus.PENDING
            job.updated_at = now
            job.error_code = "STALE_REQUEUED"
            job.error_message = (
                f"Trabajo reencolado automáticamente tras exceder {effective_timeout}s en PROCESSING"
            )
            db.commit()
            try:
                process_document.delay(str(job.id), job.file_path, job.content_type or "")
                requeued.append(str(job.id))
            except Exception as exc:
                job.status = JobStatus.FAILED
                job.failed_at = _utc_now()
                job.error_code = "STALE_REQUEUE_FAILED"
                job.error_message = f"No se pudo reencolar trabajo atascado: {exc}"
                db.commit()
                failed.append(str(job.id))
        else:
            job.status = JobStatus.FAILED
            job.failed_at = now
            job.updated_at = now
            job.error_code = "STALE_PROCESSING_TIMEOUT"
            job.error_message = (
                f"Trabajo marcado como FAILED tras exceder {effective_timeout}s en PROCESSING "
                f"y alcanzar el máximo de intentos ({job.attempts})"
            )
            updated_meta = dict(job.metadata_info or {})
            updated_meta["attempts"] = job.attempts
            updated_meta["last_error_code"] = "STALE_PROCESSING_TIMEOUT"
            job.metadata_info = updated_meta
            db.commit()
            failed.append(str(job.id))

    return {
        "recovered_count": len(requeued) + len(failed),
        "requeued_job_ids": requeued,
        "failed_job_ids": failed,
    }


@celery_app.task(name="app.tasks.recover_stale_processing_jobs")
def recover_stale_processing_jobs(timeout_seconds: Optional[int] = None) -> dict[str, Any]:
    db: Session = SessionLocal()
    try:
        return recover_stale_jobs(db, timeout_seconds=timeout_seconds)
    finally:
        db.close()

# Register U3T01 Celery tasks when the worker imports this module.
try:
    import app.u3_tasks  # noqa: F401,E402
except Exception:
    logger.exception("Could not register U3T01 tasks")
