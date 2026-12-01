from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional
from uuid import UUID
from pydantic import BaseModel, ConfigDict
from app.models import JobStatus


class JobResponse(BaseModel):
    id: UUID
    filename: str
    status: JobStatus
    content_type: Optional[str] = None
    file_size_bytes: Optional[int] = None
    attempts: int = 0
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class JobDetailResponse(JobResponse):
    extracted_text: Optional[str] = None
    metadata_info: Optional[Dict[str, Any]] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    failed_at: Optional[datetime] = None
    updated_at: datetime


class JobListResponse(BaseModel):
    items: List[JobResponse]
    total: int


class HealthResponse(BaseModel):
    status: str
    database: str
    redis: str


class RecoverStaleResponse(BaseModel):
    recovered_count: int
    requeued_job_ids: List[str]
    failed_job_ids: List[str]
