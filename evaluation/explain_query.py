"""EXPLAIN (ANALYZE, BUFFERS) of one real query: normal vs active-only. Writes evaluation/explain_output.txt.

Run inside the stack:  docker compose exec api python evaluation/explain_query.py --query "..." --model e5_correct
"""
import argparse
import re
import time
from pathlib import Path

from sqlalchemy import text

from app.database import SessionLocal
from app.u3_embeddings import PRODUCTION_MODELS, embed_texts
from app.u3_store import vector_literal

p = argparse.ArgumentParser()
p.add_argument("--query", default="¿Cuál es el objetivo principal del documento?")
p.add_argument("--model", default="e5_correct", choices=PRODUCTION_MODELS)
p.add_argument("--output", default="evaluation/explain_output.txt")
a = p.parse_args()

literal = vector_literal(embed_texts([a.query], a.model, "query")[0])
db = SessionLocal()
lines = [f"query: {a.query}", f"model: {a.model}"]
try:
    for label, clause in [("NORMAL (no lifecycle filter)", ""), ("ACTIVE-ONLY (what the app runs)", "AND d.active=TRUE AND d.index_status='COMPLETED'")]:
        sql = f"""SELECT c.id, d.filename, 1-(e.embedding <=> CAST(:vec AS vector)) AS similarity
                  FROM chunk_embeddings e JOIN chunks c ON c.id=e.chunk_id JOIN documents d ON d.id=c.document_id
                  WHERE e.model_key=:model {clause}
                  ORDER BY e.embedding <=> CAST(:vec AS vector) LIMIT 5"""
        params = {"vec": literal, "model": a.model}
        plan = db.execute(text("EXPLAIN (ANALYZE, BUFFERS) " + sql), params).scalars().all()
        plan = [re.sub(r"'\[[-0-9.,eE+]+\]'::vector", "'[<query vector>]'::vector", line) for line in plan]
        t0 = time.perf_counter()
        for _ in range(20):
            db.execute(text(sql), params).all()
        avg_ms = (time.perf_counter() - t0) / 20 * 1000
        lines += ["", f"### {label}", *plan, f"avg wall time over 20 runs (incl. client round trip): {avg_ms:.2f} ms"]
    stats = db.execute(
        text(
            """SELECT (SELECT COUNT(*) FROM documents) documents, (SELECT COUNT(*) FROM chunks) chunks,
               (SELECT COUNT(*) FROM chunk_embeddings) vectors,
               (SELECT COUNT(*) FROM chunk_embeddings WHERE model_key=:m) vectors_this_model,
               pg_size_pretty(pg_total_relation_size('chunk_embeddings')) embedding_table_size,
               pg_total_relation_size('chunk_embeddings') embedding_table_bytes"""
        ),
        {"m": a.model},
    ).mappings().one()
    lines += ["", "### storage", str(dict(stats))]
finally:
    db.close()
out = "\n".join(lines)
print(out)
Path(a.output).parent.mkdir(parents=True, exist_ok=True)
Path(a.output).write_text(out, encoding="utf-8")
