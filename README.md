# U3T01 — From Documents to Vector Search

Asynchronous document pipeline (U1T02) turned into a semantic-search system with a web interface and a RAG agent.

```
Streamlit UI ─▶ FastAPI ─▶ Redis ─▶ Celery worker ─▶ extract text (PyMuPDF / Tesseract OCR spa+eng)
   (8501)        (8001)                 │                      │
                                        │                      ▼  second task: chunk + embed with every model
                                        └──────────▶ PostgreSQL + pgvector (jobs, documents, chunks, chunk_embeddings)
                                                         ▲
                              POST /api/u3/search ───────┘     POST /api/u3/agent = LLM + search tool (tool calling)
```

| Part | Where |
|---|---|
| 1 Chunking: 32-word windows, 6-word overlap | `app/u3_chunking.py` · defence in `REPORT.md` |
| 2 Store + async ingestion | `alembic/versions/`, `app/u3_store.py`, `app/u3_tasks.py`, `app/tasks.py` |
| 3 Interface (upload, status, deactivate/reactivate, delete, search) | `ui/streamlit_app.py` |
| 4 Three models + wrong E5 configurations | `app/u3_embeddings.py` |
| 5 Benchmark | `evaluation/` (`label_helper.py`, `run_benchmark.py`) |
| 6 Analysis | `evaluation/explain_query.py`, `sql_analysis.sql`, `lifecycle_costs.py`, `token_lengths.py`, `REPORT.md` |
| 7 Agent | `app/u3_agent.py`, `evaluation/collect_agent_comparison.py` |

Models: **own** `Perry-DLC/upy-u2t02-simcse` (768-d) · **symmetric** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-d) ·
**asymmetric** `intfloat/multilingual-e5-base` (768-d; stored chunks `passage: `, queries `query: `).
Two wrong E5 configurations (`e5_no_prefix`, `e5_swapped`) are stored only for the benchmark and are not selectable in the UI.

## Run it

```bash
cp .env.example .env          # edit if needed; this file is git/docker-ignored
docker compose up --build -d
docker compose ps
```
UI http://localhost:8501 · API docs http://localhost:8001/docs · Flower http://localhost:5555.
The API container runs `alembic upgrade head` on start. The first indexing downloads the three Hugging Face models into the
`hf_models` volume (large, CPU-only PyTorch). Do **not** run `docker compose down -v` unless you want to delete the database.
A document is searchable only when its stage shows **READY** (extraction *and* indexing finished).

### The agent and your API key (Part 7 requires it)
Part 7 asks for an LLM reached through an OpenAI-compatible API **on your own account**. Put `LLM_API_KEY` (and `LLM_BASE_URL`,
`LLM_MODEL`) in your local `.env`, then `docker compose up -d --force-recreate api`. The key is read only from the environment:
`.env` is in `.gitignore` and `.dockerignore`, `.env.example` has it empty, and `tests/test_repo_hygiene.py` fails if a key
pattern appears anywhere in the project. **Never put the key in the report or the zip you submit.** Without a key everything
else works and `/api/u3/agent` answers 503.

## Document lifecycle (semantics required by the assignment)
| Action | What happens | Cost |
|---|---|---|
| Deactivate / reactivate | `UPDATE documents SET active` (one row). Chunks and vectors are untouched, so reactivation never re-processes | O(1) |
| Delete | removes job → document → chunks → embeddings by `ON DELETE CASCADE`, plus the uploaded file | O(chunks × configurations) |
| Search | always filters `active = TRUE AND index_status = 'COMPLETED'` | exact scan |

## Reproducing the evaluation
The queries, labels, benchmark and agent comparison delivered with this project are in `evaluation/`
(`queries.csv`, `judging_sheet.csv`, `judging_summary.md`, `benchmark_results.csv`, `benchmark_table.md`,
`agent_comparison_results.csv`). The 10 PDFs they were built on are in `corpus/`; chunk references such as
`Neurociencia.pdf#0` depend on those exact files and on the chunking in `app/u3_chunking.py`.

The scripts marked *host* call the API with `requests`, which is not in the API image: run them from your machine
(`pip install -r ui/requirements.txt`; they default to `--api http://localhost:8001`). The scripts marked *container*
read the database directly.

1. Upload `corpus/*.pdf` through the UI and wait until every document is READY.
2. *host* `python3 evaluation/label_helper.py pool` builds `judging_sheet.csv`; grade the blind pairs in the sheet;
   then `python3 evaluation/label_helper.py merge` writes the labels and `judging_summary.md`.
3. *host* `python3 evaluation/run_benchmark.py` writes `benchmark_results.csv` and `benchmark_table.md`
   (the single table, plus per language, per length and the cost of the wrong E5 settings).
4. Part 6 measurements: *container* `docker compose exec api python evaluation/explain_query.py --query "<a real query>"`
   and `... token_lengths.py`; *host* `python3 evaluation/lifecycle_costs.py`; `evaluation/sql_analysis.sql` gives the
   same storage and EXPLAIN data in plain SQL.
5. *host* `python3 evaluation/collect_agent_comparison.py --input <questions.csv> --output <results.csv>` runs each
   question through direct search and through the agent (it needs `LLM_API_KEY` in `.env`); the two judgment columns
   are filled by hand afterwards.

## Tests
```bash
pip install -r requirements-dev.txt
pytest                                   # unit tests + SQLite U1T02 tests (no models downloaded)
TEST_DATABASE_URL=postgresql://user:password@localhost:5432/postgres pytest tests/test_u3_pg.py
docker compose exec api pytest           # inside the stack the Postgres tests run too (they use a throw-away database)
```
