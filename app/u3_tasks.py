"""Celery tasks for the U3T01 indexing stage (chunk + embed + insert into pgvector)."""
from app.config import settings
from app.tasks import celery_app
from app.u3_store import index_job, recover_stale_indexing

TRANSIENT_ERRORS = (OSError, ConnectionError, TimeoutError)  # e.g. Hugging Face download hiccups


@celery_app.task(name="app.u3_tasks.index_document", bind=True, acks_late=True)
def index_document(self, job_id: str, force: bool = False):
    try:
        return index_job(job_id, force=force)
    except TRANSIENT_ERRORS as exc:
        # index_job already marked the document FAILED; a retry re-claims FAILED -> PROCESSING.
        if self.request.retries < settings.INDEX_MAX_ATTEMPTS - 1:
            raise self.retry(exc=exc, countdown=settings.TASK_RETRY_BACKOFF_SECONDS * (self.request.retries + 1))
        raise


@celery_app.task(name="app.u3_tasks.recover_stale_indexing")
def recover_stale_indexing_task():
    result = recover_stale_indexing()
    for doc_id in result["requeued"]:
        index_document.delay(doc_id)
    return result
