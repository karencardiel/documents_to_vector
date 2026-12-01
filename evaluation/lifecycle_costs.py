"""Measure the cost of each lifecycle operation through the real API and write evaluation/lifecycle_costs.md.

    docker compose exec api python evaluation/lifecycle_costs.py --api http://localhost:8000

Uploads a small generated TXT, waits for indexing, then times: indexing, search, deactivate, reactivate
(and proves chunk ids are unchanged = no re-processing), and delete (rows removed by the cascade).
"""
import argparse
import time
from pathlib import Path

import requests

p = argparse.ArgumentParser()
p.add_argument("--api", default="http://localhost:8001")
p.add_argument("--output", default="evaluation/lifecycle_costs.md")
p.add_argument("--words", type=int, default=3000, help="size of the generated test document")
p.add_argument("--timeout", type=int, default=900)
a = p.parse_args()


def timed(fn):
    t0 = time.perf_counter()
    r = fn()
    return r, (time.perf_counter() - t0) * 1000


body = " ".join(f"ciclo{i % 97} vida{i % 31} documento{i}" for i in range(a.words // 3))
t0 = time.perf_counter()
up = requests.post(a.api + "/upload", files={"file": ("lifecycle_probe.txt", body.encode(), "text/plain")}, timeout=60)
up.raise_for_status()
doc_id = up.json()["id"]
upload_ms = (time.perf_counter() - t0) * 1000

doc = None
while time.perf_counter() - t0 < a.timeout:
    doc = next(d for d in requests.get(a.api + "/api/u3/documents", timeout=60).json() if d["id"] == doc_id)
    if doc["pipeline_stage"] == "READY" or "FAILED" in doc["pipeline_stage"]:
        break
    time.sleep(2)
if not doc or doc["pipeline_stage"] != "READY":
    raise SystemExit(f"probe document did not become READY: {doc and doc['pipeline_stage']}")
end_to_end_s = time.perf_counter() - t0
chunks_before = requests.get(f"{a.api}/api/u3/documents/{doc_id}/chunks", params={"limit": 500}, timeout=60).json()["chunks"]
ids_before = [c["chunk_id"] for c in chunks_before]

_, search_ms = timed(lambda: requests.post(a.api + "/api/u3/search", json={"query": "documento ciclo", "model_key": "e5_correct", "top_k": 5}, timeout=120))
_, off_ms = timed(lambda: requests.post(f"{a.api}/api/u3/documents/{doc_id}/deactivate", timeout=60).raise_for_status())
hits = requests.post(a.api + "/api/u3/search", json={"query": "documento ciclo", "model_key": "e5_correct", "top_k": 50}, timeout=120).json()["results"]
hidden = all(h["filename"] != "lifecycle_probe.txt" for h in hits)
_, on_ms = timed(lambda: requests.post(f"{a.api}/api/u3/documents/{doc_id}/reactivate", timeout=60).raise_for_status())
ids_after = [c["chunk_id"] for c in requests.get(f"{a.api}/api/u3/documents/{doc_id}/chunks", params={"limit": 500}, timeout=60).json()["chunks"]]
res, del_ms = timed(lambda: requests.delete(f"{a.api}/api/u3/documents/{doc_id}", timeout=120).json())

md = f"""# Lifecycle operation costs (measured)

Probe document: {a.words} words, {len(chunks_before)} chunks, vectors per chunk: one per indexed configuration.

| Operation | Measured | What it does in PostgreSQL |
|---|---:|---|
| Upload (HTTP 202) | {upload_ms:.0f} ms | write file, INSERT job + documents row, enqueue Celery task |
| Upload -> READY (extract + chunk + embed all configs) | {end_to_end_s:.1f} s | dominated by embedding model inference; scales with chunks x configurations |
| Search (one query, exact scan) | {search_ms:.0f} ms | embed query + sequential scan of the model's vectors |
| Deactivate | {off_ms:.1f} ms | UPDATE one `documents` row; hidden from search: {hidden} |
| Reactivate | {on_ms:.1f} ms | UPDATE one `documents` row; chunk ids unchanged (no re-processing): {ids_before == ids_after} |
| Delete | {del_ms:.1f} ms | DELETE job -> cascade removes {res['chunks_removed']} chunks and {res['vectors_removed']} vectors |
"""
Path(a.output).write_text(md, encoding="utf-8")
print(md)
