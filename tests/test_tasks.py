from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest
from celery.exceptions import Retry
from PIL import Image

from app import tasks as tasks_module
from app.config import settings
from app.models import Job, JobStatus
from app.tasks import (
    PermanentDocumentError,
    TransientDocumentError,
    extract_text_from_pdf,
    extract_text_from_txt,
    process_document,
)


def _create_job(db, file_path: Path, content_type: str, status: JobStatus = JobStatus.PENDING, **kwargs) -> Job:
    job = Job(
        id=uuid.uuid4(),
        filename=file_path.name,
        file_path=str(file_path),
        content_type=content_type,
        status=status,
        **kwargs,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def _make_mixed_pdf(path: Path) -> Path:
    """Page 1 has native text (>20 chars); Page 2 is an image-only scanned page."""
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text(
        (72, 72),
        "Esta es la pagina uno con texto nativo suficiente para PyMuPDF.",
    )
    page2 = doc.new_page()
    # Embed a blank white PNG so page 2 has no native text
    img = Image.new("RGBA", (200, 100), color=(255, 255, 255, 255))
    img_path = path.parent / "page2_scan.png"
    img.save(img_path)
    img.close()
    page2.insert_image(fitz.Rect(20, 20, 220, 120), filename=str(img_path))
    doc.save(path)
    doc.close()
    return path


def test_mixed_pdf_uses_per_page_ocr_and_preserves_both_pages(tmp_path: Path, monkeypatch):
    pdf_path = _make_mixed_pdf(tmp_path / "mixed.pdf")

    ocr_calls = []

    def fake_ocr(img, lang=None):
        ocr_calls.append((img.mode, lang))
        return "Texto escaneado recuperado de la pagina dos"

    monkeypatch.setattr(tasks_module.pytesseract, "image_to_string", fake_ocr)
    monkeypatch.setattr(tasks_module, "_get_tesseract_version", lambda: "5.3.0")

    text, meta = extract_text_from_pdf(str(pdf_path))

    assert "pagina uno con texto nativo" in text
    assert "Texto escaneado recuperado de la pagina dos" in text
    assert "\n\n" in text
    assert meta["page_count"] == 2
    assert meta["native_pages_count"] == 1
    assert meta["ocr_pages_count"] == 1
    assert meta["parser_used"] == "PyMuPDF + PyTesseract (hybrid)"
    assert len(meta["page_parsers"]) == 2
    assert meta["page_parsers"][0]["parser"] == "PyMuPDF (native)"
    assert meta["page_parsers"][1]["parser"] == "PyTesseract (OCR)"
    assert ocr_calls == [("RGB", settings.OCR_LANG)]


def test_txt_latin1_spanish_decoded_properly(tmp_path: Path):
    txt_path = tmp_path / "espanol.txt"
    txt_path.write_bytes("Información técnica: año 2026, niño y camión.".encode("cp1252"))

    text, meta = extract_text_from_txt(str(txt_path))
    assert "Información técnica: año 2026, niño y camión." == text
    assert meta["encoding"] == "cp1252"
    assert meta["word_count"] == 7


def test_process_document_whitespace_only_txt_fails_permanently(test_env):
    txt_path = test_env["upload_dir"] / "blank.txt"
    txt_path.write_text("   \n\t  \n", encoding="utf-8")

    db = test_env["session_factory"]()
    job = _create_job(db, txt_path, "text/plain")
    job_id = str(job.id)
    db.close()

    with pytest.raises(PermanentDocumentError) as exc_info:
        process_document.apply(args=(job_id, str(txt_path), "text/plain"), throw=True)
    assert exc_info.value.error_code == "EMPTY_EXTRACTED_TEXT"

    db = test_env["session_factory"]()
    refreshed = db.query(Job).filter(Job.id == job.id).first()
    assert refreshed.status == JobStatus.FAILED
    assert refreshed.error_code == "EMPTY_EXTRACTED_TEXT"
    assert refreshed.failed_at is not None
    assert refreshed.started_at is not None
    assert refreshed.attempts == 1
    assert refreshed.metadata_info["attempts"] == 1
    db.close()


def test_process_document_image_with_no_readable_text_fails(test_env, monkeypatch):
    img_path = test_env["upload_dir"] / "blank.png"
    img = Image.new("RGB", (100, 100), color=(255, 255, 255))
    img.save(img_path)
    img.close()

    monkeypatch.setattr(tasks_module.pytesseract, "image_to_string", lambda *_a, **_kw: "   \n")
    monkeypatch.setattr(tasks_module, "_get_tesseract_version", lambda: "5.3.0")

    db = test_env["session_factory"]()
    job = _create_job(db, img_path, "image/png")
    job_id = str(job.id)
    db.close()

    with pytest.raises(PermanentDocumentError) as exc_info:
        process_document.apply(args=(job_id, str(img_path), "image/png"), throw=True)
    assert exc_info.value.error_code == "EMPTY_EXTRACTED_TEXT"

    db = test_env["session_factory"]()
    refreshed = db.query(Job).filter(Job.id == job.id).first()
    assert refreshed.status == JobStatus.FAILED
    assert refreshed.error_code == "EMPTY_EXTRACTED_TEXT"
    db.close()


def test_process_document_pdf_with_no_extractable_text_or_ocr_fails(test_env, monkeypatch):
    pdf_path = test_env["upload_dir"] / "empty_scan.pdf"
    doc = fitz.open()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()

    monkeypatch.setattr(tasks_module.pytesseract, "image_to_string", lambda *_a, **_kw: "")
    monkeypatch.setattr(tasks_module, "_get_tesseract_version", lambda: "5.3.0")

    db = test_env["session_factory"]()
    job = _create_job(db, pdf_path, "application/pdf")
    job_id = str(job.id)
    db.close()

    with pytest.raises(PermanentDocumentError) as exc_info:
        process_document.apply(args=(job_id, str(pdf_path), "application/pdf"), throw=True)
    assert exc_info.value.error_code == "EMPTY_EXTRACTED_TEXT"

    db = test_env["session_factory"]()
    refreshed = db.query(Job).filter(Job.id == job.id).first()
    assert refreshed.status == JobStatus.FAILED
    assert refreshed.error_code == "EMPTY_EXTRACTED_TEXT"
    db.close()


def test_process_document_success_populates_timestamps_and_metadata(test_env):
    txt_path = test_env["upload_dir"] / "ok.txt"
    txt_path.write_text("Documento procesado correctamente", encoding="utf-8")

    db = test_env["session_factory"]()
    job = _create_job(db, txt_path, "text/plain")
    job_id = str(job.id)
    db.close()

    res = process_document.apply(args=(job_id, str(txt_path), "text/plain"), throw=True).get()
    assert res == {"status": "success", "job_id": job_id}

    db = test_env["session_factory"]()
    refreshed = db.query(Job).filter(Job.id == job.id).first()
    assert refreshed.status == JobStatus.COMPLETED
    assert refreshed.extracted_text == "Documento procesado correctamente"
    assert refreshed.started_at is not None
    assert refreshed.completed_at is not None
    assert refreshed.failed_at is None
    assert refreshed.attempts == 1
    assert refreshed.metadata_info["word_count"] == 3
    assert refreshed.metadata_info["file_size_bytes"] > 0
    assert "processing_duration_ms" in refreshed.metadata_info
    db.close()


def test_process_document_idempotent_when_already_completed(test_env, monkeypatch):
    txt_path = test_env["upload_dir"] / "done.txt"
    txt_path.write_text("Nuevo texto que NO debe sobrescribir", encoding="utf-8")

    db = test_env["session_factory"]()
    job = _create_job(
        db,
        txt_path,
        "text/plain",
        status=JobStatus.COMPLETED,
        extracted_text="Texto original preservado",
        attempts=1,
    )
    job_id = str(job.id)
    db.close()

    extractor_spy = MagicMock()
    monkeypatch.setattr(tasks_module, "extract_text_from_txt", extractor_spy)

    res = process_document.apply(args=(job_id, str(txt_path), "text/plain"), throw=True).get()
    assert res["status"] == "already_completed"
    extractor_spy.assert_not_called()

    db = test_env["session_factory"]()
    refreshed = db.query(Job).filter(Job.id == job.id).first()
    assert refreshed.extracted_text == "Texto original preservado"
    assert refreshed.attempts == 1
    db.close()


def test_transient_error_triggers_retry_and_preserves_json_metadata(test_env, monkeypatch):
    txt_path = test_env["upload_dir"] / "transient.txt"
    txt_path.write_text("Contenido válido", encoding="utf-8")

    db = test_env["session_factory"]()
    job = _create_job(
        db,
        txt_path,
        "text/plain",
        metadata_info={"initial_key": "preserved"},
    )
    job_id = str(job.id)
    db.close()

    monkeypatch.setattr(
        tasks_module,
        "extract_text_from_txt",
        MagicMock(side_effect=TransientDocumentError("disco ocupado", error_code="TEMP_IO")),
    )

    retry_calls = []

    def fake_retry(self, exc=None, countdown=None):
        retry_calls.append((type(exc), countdown))
        raise Retry(exc=exc)

    monkeypatch.setattr(process_document, "retry", fake_retry.__get__(process_document, type(process_document)))

    with pytest.raises(Retry):
        process_document.apply(args=(job_id, str(txt_path), "text/plain"), throw=True)

    assert len(retry_calls) == 1
    assert retry_calls[0] == (TransientDocumentError, settings.TASK_RETRY_BACKOFF_SECONDS)

    db = test_env["session_factory"]()
    refreshed = db.query(Job).filter(Job.id == job.id).first()
    # Back to PENDING awaiting retry, with JSON dict properly updated (no SQLAlchemy mutation loss)
    assert refreshed.status == JobStatus.PENDING
    assert refreshed.error_code == "TEMP_IO"
    assert refreshed.metadata_info["initial_key"] == "preserved"
    assert refreshed.metadata_info["attempts"] == 1
    assert refreshed.metadata_info["last_error_code"] == "TEMP_IO"
    db.close()


def test_transient_error_marks_failed_after_exhausting_retries(test_env, monkeypatch):
    txt_path = test_env["upload_dir"] / "exhausted.txt"
    txt_path.write_text("Contenido válido", encoding="utf-8")

    db = test_env["session_factory"]()
    job = _create_job(db, txt_path, "text/plain", attempts=settings.TASK_MAX_RETRIES)
    job_id = str(job.id)
    db.close()

    monkeypatch.setattr(
        tasks_module,
        "extract_text_from_txt",
        MagicMock(side_effect=TransientDocumentError("disco lleno", error_code="DISK_FULL")),
    )
    monkeypatch.setattr(process_document, "max_retries", 0)

    with pytest.raises(TransientDocumentError):
        process_document.apply(args=(job_id, str(txt_path), "text/plain"), throw=True)

    db = test_env["session_factory"]()
    refreshed = db.query(Job).filter(Job.id == job.id).first()
    assert refreshed.status == JobStatus.FAILED
    assert refreshed.failed_at is not None
    assert refreshed.error_code == "DISK_FULL"
    db.close()


def test_corrupt_pdf_fails_permanently_without_retry(test_env):
    pdf_path = test_env["upload_dir"] / "corrupt.pdf"
    pdf_path.write_bytes(b"%PDF-1.4\nnot actually a valid pdf structure")

    db = test_env["session_factory"]()
    job = _create_job(db, pdf_path, "application/pdf")
    job_id = str(job.id)
    db.close()

    with pytest.raises(PermanentDocumentError) as exc_info:
        process_document.apply(args=(job_id, str(pdf_path), "application/pdf"), throw=True)
    assert exc_info.value.error_code == "CORRUPT_PDF"

    db = test_env["session_factory"]()
    refreshed = db.query(Job).filter(Job.id == job.id).first()
    assert refreshed.status == JobStatus.FAILED
    assert refreshed.error_code == "CORRUPT_PDF"
    assert refreshed.failed_at is not None
    db.close()


def test_alembic_upgrade_and_downgrade_on_sqlite(tmp_path: Path, monkeypatch):
    from alembic import command
    from alembic.config import Config

    db_url = f"sqlite:///{tmp_path / 'alembic_test.db'}"
    monkeypatch.setattr(settings, "DATABASE_URL", db_url)

    cfg = Config(str(Path(__file__).resolve().parent.parent / "alembic.ini"))
    cfg.set_main_option("script_location", str(Path(__file__).resolve().parent.parent / "alembic"))
    cfg.set_main_option("sqlalchemy.url", db_url)

    # Revisions 0002+ need PostgreSQL/pgvector (covered in tests/test_u3_pg.py); 0001 is portable.
    command.upgrade(cfg, "0001_initial_jobs")
    command.downgrade(cfg, "base")
    command.upgrade(cfg, "0001_initial_jobs")
