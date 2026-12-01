from __future__ import annotations

import enum
import uuid
from sqlalchemy import BigInteger, Column, DateTime, Enum as SAEnum, Integer, JSON, String, Text, Uuid
from sqlalchemy.sql import func
from app.database import Base


class JobStatus(str, enum.Enum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Job(Base):
    __tablename__ = "jobs"

    id = Column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4, index=True)
    filename = Column(String(512), index=True, nullable=False)
    file_path = Column(String(1024), nullable=False)
    content_type = Column(String(128), nullable=True)
    file_size_bytes = Column(BigInteger, nullable=True)

    # native_enum=False stores VARCHAR so future status additions don't require Postgres ALTER TYPE
    status = Column(
        SAEnum(JobStatus, native_enum=False, length=32),
        default=JobStatus.PENDING,
        nullable=False,
        index=True,
    )
    attempts = Column(Integer, default=0, nullable=False)

    extracted_text = Column(Text, nullable=True)
    metadata_info = Column(JSON, nullable=True)
    error_code = Column(String(64), nullable=True)
    error_message = Column(Text, nullable=True)

    # Lifecycle timestamps
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )
    started_at = Column(DateTime(timezone=True), nullable=True)
    completed_at = Column(DateTime(timezone=True), nullable=True)
    failed_at = Column(DateTime(timezone=True), nullable=True)
