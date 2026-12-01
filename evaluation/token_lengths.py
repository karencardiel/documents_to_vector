"""Report how many chunks each model truncates (the own SimCSE model reads at most 64 tokens).

    docker compose exec api python evaluation/token_lengths.py
"""
import statistics
from pathlib import Path

from sqlalchemy import text

from app.database import SessionLocal
from app.u3_embeddings import MODEL_CONFIG, PRODUCTION_MODELS, count_tokens

db = SessionLocal()
try:
    chunks = db.execute(text("SELECT chunk_text FROM chunks")).scalars().all()
finally:
    db.close()
if not chunks:
    raise SystemExit("No chunks indexed yet.")
lines = ["# Chunk token lengths per model (truncation check)", "", f"{len(chunks)} chunks.", "",
         "| Model | Max tokens | Mean | p95 | Max seen | Chunks truncated |", "|---|---:|---:|---:|---:|---:|"]
for key in PRODUCTION_MODELS:
    lengths = sorted(count_tokens(chunks, key))
    limit = MODEL_CONFIG[key]["max_seq_length"]
    over = sum(n > limit for n in lengths)
    lines.append(f"| {key} | {limit} | {statistics.mean(lengths):.1f} | {lengths[int(.95 * (len(lengths) - 1))]} | {lengths[-1]} | {over} ({over / len(lengths):.1%}) |")
out = "\n".join(lines)
print(out)
Path("evaluation/token_lengths.md").write_text(out + "\n", encoding="utf-8")
