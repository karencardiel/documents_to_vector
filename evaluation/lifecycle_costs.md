# Lifecycle operation costs (measured)

Probe document: 3000 words, 116 chunks, vectors per chunk: one per indexed configuration.

| Operation | Measured | What it does in PostgreSQL |
|---|---:|---|
| Upload (HTTP 202) | 483 ms | write file, INSERT job + documents row, enqueue Celery task |
| Upload -> READY (extract + chunk + embed all configs) | 35.1 s | dominated by embedding model inference; scales with chunks x configurations |
| Search (one query, exact scan) | 263 ms | embed query + sequential scan of the model's vectors |
| Deactivate | 8.0 ms | UPDATE one `documents` row; hidden from search: True |
| Reactivate | 3.9 ms | UPDATE one `documents` row; chunk ids unchanged (no re-processing): True |
| Delete | 25.7 ms | DELETE job -> cascade removes 116 chunks and 580 vectors |
