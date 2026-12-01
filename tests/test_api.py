from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import fitz
import pytest
from PIL import Image

from app import main as main_module
from app import tasks as tasks_module
from app.config import settings
from app.models import Job, JobStatus


def _make_pdf_bytes(text: str = "Hola mundo PDF de prueba") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_png_bytes(tmp_path: Path) -> bytes:
    p = tmp_path / "img.png"
    img = Image.new("RGB", (60, 30), color=(255, 255, 255))
    img.save(p, format="PNG")
    img.close()
    return p.read_bytes()


def test_upload_valid_txt_with_charset_param(test_env, monkeypatch):
    enqueued = []
    monkeypatch.setattr(
        main_module.process_document,
        "delay",
        lambda job_id, path, ct: enqueued.append((job_id, path, ct)),
    )

    client = test_env["client"]
    resp = client.post(
        "/upload",
        files={"file": ("nota.txt", b"Contenido de prueba\n", "text/plain; charset=utf-8")},
    )
    assert resp.status_code == 202
    body = resp.json()
    assert body["status"] == "PENDING"
    assert body["filename"] == "nota.txt"
    assert body["content_type"] == "text/plain"
    assert body["file_size_bytes"] == len(b"Contenido de prueba\n")
    assert len(enqueued) == 1
    assert enqueued[0][2] == "text/plain"
    assert Path(enqueued[0][1]).exists()


def test_upload_zero_byte_file_rejected_even_without_size_attr(test_env, monkeypatch):
    monkeypatch.setattr(main_module.process_document, "delay", MagicMock())
    client = test_env["client"]
    resp = client.post(
        "/upload",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert resp.status_code == 400
    assert list(test_env["upload_dir"].iterdir()) == []


def test_upload_oversized_file_enforced_during_streaming_and_cleaned_up(test_env, monkeypatch):
    monkeypatch.setattr(settings, "MAX_FILE_SIZE_BYTES", 100)
    monkeypatch.setattr(main_module.process_document, "delay", MagicMock())

    # Simulate client where file.size is None so the streaming loop must enforce the limit
    from starlette.datastructures import UploadFile as StarletteUploadFile

    orig_init = StarletteUploadFile.__init__

    def init_without_size(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self.size = None

    monkeypatch.setattr(StarletteUploadFile, "__init__", init_without_size)

    client = test_env["client"]
    resp = client.post(
        "/upload",
        files={"file": ("big.txt", b"A" * 250, "text/plain")},
    )
    assert resp.status_code == 413
    assert list(test_env["upload_dir"].iterdir()) == []


def test_upload_spoofed_content_type_rejected(test_env, monkeypatch, tmp_path):
    monkeypatch.setattr(main_module.process_document, "delay", MagicMock())
    png_bytes = _make_png_bytes(tmp_path)

    client = test_env["client"]
    # Claims application/pdf, actually a PNG
    resp = client.post(
        "/upload",
        files={"file": ("fake.pdf", png_bytes, "application/pdf")},
    )
    assert resp.status_code == 415
    assert list(test_env["upload_dir"].iterdir()) == []


def test_upload_path_traversal_sanitized(test_env, monkeypatch):
    enqueued = []
    monkeypatch.setattr(
        main_module.process_document,
        "delay",
        lambda job_id, path, ct: enqueued.append((job_id, path, ct)),
    )

    client = test_env["client"]
    resp = client.post(
        "/upload",
        files={"file": ("../../etc/passwd.txt", b"texto seguro", "text/plain")},
    )
    assert resp.status_code == 202
    saved_path = Path(enqueued[0][1]).resolve()
    assert test_env["upload_dir"].resolve() in saved_path.parents
    assert ".." not in saved_path.name
    assert resp.json()["filename"] == "passwd.txt"


def test_upload_broker_failure_rolls_back_db_and_removes_file(test_env, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("Redis connection refused")

    monkeypatch.setattr(main_module.process_document, "delay", boom)

    client = test_env["client"]
    resp = client.post(
        "/upload",
        files={"file": ("doc.pdf", _make_pdf_bytes(), "application/pdf")},
    )
    assert resp.status_code == 503
    assert list(test_env["upload_dir"].iterdir()) == []

    db = test_env["session_factory"]()
    try:
        assert db.query(Job).count() == 0
    finally:
        db.close()


def test_list_get_and_delete_jobs(test_env, monkeypatch):
    monkeypatch.setattr(main_module.process_document, "delay", MagicMock())
    client = test_env["client"]

    r1 = client.post("/upload", files={"file": ("a.txt", b"uno", "text/plain")})
    r2 = client.post("/upload", files={"file": ("b.txt", b"dos", "text/plain")})
    assert r1.status_code == 202 and r2.status_code == 202
    job_id = r1.json()["id"]

    list_resp = client.get("/jobs?status=PENDING")
    assert list_resp.status_code == 200
    assert list_resp.json()["total"] == 2

    detail_resp = client.get(f"/jobs/{job_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["id"] == job_id

    del_resp = client.delete(f"/jobs/{job_id}")
    assert del_resp.status_code == 204

    assert client.get(f"/jobs/{job_id}").status_code == 404
    assert client.get("/jobs").json()["total"] == 1
    assert len(list(test_env["upload_dir"].iterdir())) == 1


def test_health_endpoint_ok_and_degraded(test_env, monkeypatch):
    fake_redis = MagicMock()
    fake_redis.ping.return_value = True
    monkeypatch.setattr(main_module.redis.Redis, "from_url", lambda *a, **kw: fake_redis)

    client = test_env["client"]
    ok_resp = client.get("/health")
    assert ok_resp.status_code == 200
    assert ok_resp.json() == {"status": "ok", "database": "ok", "redis": "ok"}

    fake_redis.ping.side_effect = ConnectionError("down")
    deg_resp = client.get("/health")
    assert deg_resp.status_code == 503
    assert deg_resp.json() == {"status": "degraded", "database": "ok", "redis": "error"}


def test_recover_stale_endpoint(test_env, monkeypatch):
    requeued = []
    monkeypatch.setattr(
        tasks_module.process_document,
        "delay",
        lambda jid, path, ct: requeued.append(jid),
    )

    db = test_env["session_factory"]()
    old_ts = datetime.now(timezone.utc) - timedelta(hours=2)
    stale_retryable = Job(
        id=uuid.uuid4(),
        filename="retryable.txt",
        file_path="/tmp/retryable.txt",
        content_type="text/plain",
        status=JobStatus.PROCESSING,
        attempts=1,
        updated_at=old_ts,
    )
    stale_exhausted = Job(
        id=uuid.uuid4(),
        filename="exhausted.txt",
        file_path="/tmp/exhausted.txt",
        content_type="text/plain",
        status=JobStatus.PROCESSING,
        attempts=settings.TASK_MAX_RETRIES,
        updated_at=old_ts,
    )
    db.add_all([stale_retryable, stale_exhausted])
    db.commit()
    retryable_id = str(stale_retryable.id)
    exhausted_id = str(stale_exhausted.id)
    db.close()

    client = test_env["client"]
    resp = client.post("/jobs/recover-stale?timeout_seconds=60")
    assert resp.status_code == 200
    data = resp.json()
    assert data["recovered_count"] == 2
    assert data["requeued_job_ids"] == [retryable_id]
    assert data["failed_job_ids"] == [exhausted_id]
    assert requeued == [retryable_id]
