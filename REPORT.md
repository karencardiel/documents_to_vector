# U3T01 — From Documents to Vector Search

**Team members:** Karen Cardiel Olea, Jorge Ramiro Chay Koyoc, Alejandra Cruz Legorreta, Diego Jesús Loría Campos, Brad Robles García

## 1. System overview
The U1T02 asynchronous pipeline (FastAPI + Redis + Celery, PyMuPDF/Tesseract extraction, claim-check pattern) now has a
second asynchronous stage: after extraction, a worker chunks the text, embeds the chunks with every configured model and
inserts them into PostgreSQL + pgvector (`pgvector/pgvector:pg15` in the compose stack). A Streamlit interface talks to the
API. Each document is visible on the road *queued → extracting → extracted → chunking → embedding (per model) → READY*.
Indexing is idempotent (an atomic `PENDING/FAILED → PROCESSING` claim ignores duplicate deliveries), transient errors are
retried, and a periodic Celery beat task re-queues indexing that was left `PROCESSING` by a dead worker.

**Corpus used:** 10 PDF documents (2,970 chunks total; 14,850 stored vectors across 5 configurations) in English (6 documents) and Spanish (4 documents):
- `A_Scopus-Based_Scoping_Review_of_Semantic_Web_Technologies_for_Transport_Decarbonisation.pdf` (647 chunks, EN)
- `Algorithms_for_constrained_optimal_transport.pdf` (244 chunks, EN)
- `Cloud_computing.pdf` (293 chunks, EN)
- `Cromosoma__computacio_n_evolutiva_.pdf` (112 chunks, ES)
- `Hierarchical_navigable_small_world.pdf` (47 chunks, EN)
- `Inteligencia_artificial.pdf` (713 chunks, ES)
- `Neurociencia.pdf` (135 chunks, ES)
- `Psicona_utica.pdf` (72 chunks, ES)
- `Spectral-Dimension_Obstructions_for_Operators_with_Superlinear_Counting_Laws.pdf` (293 chunks, EN)
- `Test_for_parameter_change_in_the_presence_of_outliers-_the_density_power_divergence_based_approach.pdf` (414 chunks, EN)

**Hardware:** Apple M1 (8-core CPU/GPU), 8 GB unified RAM (macOS, Docker Desktop).

## 2. Chunking declaration (Part 1)
**Strategy: overlapping word windows, 32 words per chunk with an overlap of 6 words (step 26). One configuration, not swept.**

Defence. The store only ever sees chunks, and the three models do not read the same amount of text: the own model
(`Perry-DLC/upy-u2t02-simcse`, unsupervised SimCSE on `bert-base-uncased`) has a 64-token maximum, MiniLM-multilingual 128 and
E5 512. If chunks were long (e.g., 150–250 words), the own model would silently discard most of every chunk and the comparison
would measure truncation rather than embedding quality. We therefore chose a small a priori window of **32 words** (targeting
roughly 40–60 BERT word-pieces on plain English prose, without sweeping parameters per Part 1) while still keeping one self-contained
idea per chunk. The same chunks are used by all models so that differences come from the model, not the chunking. A 6-word overlap
keeps a short answer that falls on a window boundary intact in at least one chunk, at a cost of about 23 % more chunks. Words (not
sentences or paragraphs) are used because text from PDFs and OCR does not preserve reliable sentence or paragraph boundaries, so word
windows are deterministic for every file type.

In practice, once measured on our bilingual mathematical/technical corpus (table below), WordPiece subword splitting on Spanish
accents, mathematical notation, and reference URLs pushed `own_simcse` to a mean of **67.4 tokens** (`p95 = 125`), so **43.1%**
of chunks still hit its 64-token ceiling (whereas MiniLM truncates only `3.5%` and E5 `0.0%`). Rather than tuning the window
post hoc, we kept this single declared configuration and account for that residual truncation in the Section 6 analysis, alongside
the known trade-off that short 32-word windows split multi-sentence explanations across adjacent chunks.

**Truncation actually measured (`evaluation/token_lengths.md`, 2,970 chunks):**

| Model | Max tokens | Mean | p95 | Max seen | Chunks truncated |
|---|---:|---:|---:|---:|---:|
| `own_simcse` | 64 | 67.4 | 125 | 285 | 1,281 (43.1%) |
| `multilingual_minilm` | 128 | 63.1 | 113 | 263 | 105 (3.5%) |
| `e5_correct` | 512 | 65.1 | 115 | 265 | 0 (0.0%) |

Even with 32-word chunks, `own_simcse` truncates **43.1%** of chunks due to WordPiece subword splitting on Spanish accents, mathematical symbols, and technical terms (`p95 = 125` tokens vs. its 64-token ceiling).

## 3. Store and schema design (Part 2)
jobs (U1T02)         id, filename, file_path, status, attempts, extracted_text, metadata_info, error_code, timestamps
documents            id = job id, filename, active, index_status, index_stage, index_attempts, chunk_count, indexed_at, active_changed_at
chunks               id, document_id → documents ON DELETE CASCADE, position, chunk_text, word_count, UNIQUE(document_id, position)
chunk_embeddings     id, chunk_id → chunks ON DELETE CASCADE, model_key, model_id, dimension, embedding VECTOR, UNIQUE(chunk_id, model_key)
CHECK (vector_dims(embedding) = dimension), index on (model_key, chunk_id)

For every chunk the store holds its text, the document and position it came from, and one embedding per configuration.
The document registry (`documents`) keeps the lifecycle state: `active` (searchable or not) and the indexing state.

**Dimension decision.** The models have different dimensions (768, 384, 768). We use one long table with one row per
(chunk, configuration) and a variable-dimension `vector` column, plus `model_key` and `dimension` columns and a CHECK that the
real number of components equals the declared dimension, so a wrong-sized vector is rejected by PostgreSQL exactly as a fixed
`vector(d)` would. Every query filters by `model_key`, so only equal-dimension vectors are ever compared. Alternatives considered:
one `vector(d)` column per model (strong typing and per-column ANN indexes, but a new column and migration for every added
configuration and many NULLs) and one table per model (duplicates chunk text and the cascade logic).

**Why `vector` (float32).** pgvector stores 4 bytes per dimension plus an 8-byte header: 768-d = 3,080 bytes, 384-d = 1,544 bytes
(verified with `pg_column_size`). The three production models take 3,080 + 1,544 + 3,080 = 7,704 bytes per chunk; the two evaluation-only
E5 configurations add 6,160. The models output float32, so `vector` loses nothing; `halfvec` (2 bytes/dim) would halve the size at
a precision cost that is not worth it at this corpus size. Because a 768-d vector exceeds PostgreSQL's ~2 kB TOAST threshold the
column is set to `STORAGE PLAIN` so vectors stay inline in the heap and exact scans avoid TOAST lookups and compression attempts.
No ANN index is built: the search is exact (sequential scan with `ORDER BY embedding <=> query`), which gives the true ranking the
benchmark must measure and is fast at this scale; HNSW/IVFFlat would need one index per model (partial indexes with a cast to a fixed `vector(d)`).

Lifecycle: deactivate/reactivate flip `documents.active` only; search joins `documents` and requires `active AND index_status = 'COMPLETED'`;
delete removes the job and the cascade removes document, chunks and vectors, and the uploaded file is deleted.

## 4. Interface (Part 3)
Streamlit (`ui/streamlit_app.py`): multi-file upload, document table with stage and progress bar (auto-refresh every 3 s), per-document
Deactivate / Reactivate / Delete (with confirmation) and an inline chunk viewer, semantic search with a model selector (three production models) showing source
document, chunk position and cosine similarity, a RAG agent tab, and a storage analytics tab.

- **Documents & Pipeline Progress:** `screenshots/01_documents.png`
- **Semantic Search:** `screenshots/02_semantic_search.png`
- **RAG Agent:** `screenshots/03_rag_agent.png` *(live UI run of `A02`; because LLM generation and tool-query phrasing vary slightly across runs even at `temperature = 0.1`, this screenshot shows a separate live run from the scripted run logged in `evaluation/agent_comparison_results.csv`)*
- **Vector Store & Storage Stats:** `screenshots/04_storage.png`

## 5. Models, E5 decision and benchmark (Parts 4–5)
| Configuration | Model | Dim | Stored chunks | Queries |
|---|---|---:|---|---|
| `own_simcse` | `Perry-DLC/upy-u2t02-simcse` | 768 | as is | as is |
| `multilingual_minilm` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | 384 | as is | as is |
| `e5_correct` | `intfloat/multilingual-e5-base` | 768 | `passage: ` | `query: ` |
| `e5_no_prefix` (wrong) | same | 768 | none | none |
| `e5_swapped` (wrong) | same | 768 | `query: ` | `passage: ` |

**E5 decision.** The E5 model card specifies the `query: ` prefix on the text expressing the information need and `passage: ` on
the texts to be retrieved. Here the stored document chunks are the retrievable passages and the user's search text is the query, so
chunks are embedded as `passage:` and queries as `query:`. Two wrong configurations are stored only for the benchmark (not in the UI).

**Benchmark protocol (`evaluation/judging_summary.md`):**
- **Queries:** 20 realistic labeled queries (drafted with 2 target queries per document—though `Q01` asks broadly about convergence proofs and validly matches chunks across three mathematical papers: `Algorithms`, `Spectral-Dimension`, and `Test_for_parameter_change`; 12 in English, 8 in Spanish; 10 short $\le 6$ words and 10 long; 10 factual and 10 paraphrase, with length and type decoupled: 7 short-factual, 3 short-paraphrase, 3 long-factual, 7 long-paraphrase) in `evaluation/queries.csv`; labels stored as `file#position:grade`.
- **Judges & protocol:** Single-pass blind graded adjudication across all **564 `(query, chunk)` pairs** (~28 pooled candidates per query from the top-10 of all 5 configurations plus 3 random control chunks, deduplicated and shuffled blindly so model identities and ranks were hidden). Blind grades (`judge1` / `final`) were generated with an AI assistant following a strict relevance rubric and reviewed with team member **Brad Robles García**. Because this was a verified single-pass blind adjudication rather than two independent human annotators, no inter-annotator Cohen's $\kappa$ is reported; borderline chunks (partial definitions cut at 32-word boundaries, bibliography-only matches vs. substantive answers) were resolved by re-reading the chunk text strictly against the query intent.
- **Grades:** `0` = does not answer / bibliography-only / unrelated (451 pairs), `1` = partially answers or gives relevant supporting context (71 pairs), `2` = directly and clearly answers the query (42 pairs); `relevant` = grade $\ge 1$ (113 relevant chunks total).

**Metrics:** Recall@5 (whether relevant chunks enter the top 5 read by the user/agent), MRR@10 (how early the first relevant chunk appears), and nDCG@10 (graded gains $2^g - 1$).

### Overall Benchmark Results (`evaluation/benchmark_table.md`)

| Configuration | all (n=20) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| U2T02 SimCSE (own) | 0.204 | 0.418 | 0.352 |
| Multilingual MiniLM (symmetric) | 0.497 | 0.892 | 0.719 |
| E5 correct (`passage:`/`query:`) | **0.570** | **0.925** | **0.775** |
| E5 WRONG: no prefixes | 0.559 | 0.912 | 0.740 |
| E5 WRONG: swapped prefixes | 0.489 | 0.772 | 0.622 |

## 6. Analysis (Part 6)
**Winner overall and by query type.**
- **Overall winner:** `E5 correct (passage:/query:)` wins cleanly across all three macro metrics (**R@5 = 0.570**, **MRR@10 = 0.925**, **nDCG@10 = 0.775**), followed by `Multilingual MiniLM (symmetric)` (**R@5 = 0.497**, **MRR@10 = 0.892**, **nDCG@10 = 0.719**) and `U2T02 SimCSE (own)` (**R@5 = 0.204**, **MRR@10 = 0.418**, **nDCG@10 = 0.352**). E5's asymmetric contrastive pretraining (`query:` $\rightarrow$ `passage:`) and 512-token context match question-to-chunk retrieval across both languages without truncation.
- **By query language (`en` n=12 vs `es` n=8):** `E5 correct` leads in both languages — **English** (**R@5 = 0.465**, **MRR@10 = 0.875**, **nDCG@10 = 0.709** vs. MiniLM **0.421 / 0.861 / 0.664**) and **Spanish** (**R@5 = 0.727**, **MRR@10 = 1.000**, **nDCG@10 = 0.874** vs. MiniLM **0.610 / 0.938 / 0.803**). Meanwhile `own_simcse` performs reasonably in English (**MRR@10 = 0.600**, **nDCG@10 = 0.499**) but collapses in Spanish (**R@5 = 0.062**, **MRR@10 = 0.146**, **nDCG@10 = 0.132**).
- **By query length (`short` $\le 6$ words, n=10 vs `long` n=10):** On **long** queries, `E5 correct` dominates every metric (**R@5 = 0.663**, **MRR@10 = 1.000**, **nDCG@10 = 0.823** vs. MiniLM **0.495 / 0.900 / 0.754**). On **short** queries, `Multilingual MiniLM` edges out `E5 correct` on **R@5 (0.499 vs. 0.476)** and **MRR@10 (0.883 vs. 0.850)**, while `E5 correct` still leads on **nDCG@10 (0.728 vs. 0.685)** because it ranks grade-2 answers higher inside the top 10.
- **By query type (`factual` n=10 vs `paraphrase` n=10):** `Multilingual MiniLM` slightly beats `E5 correct` on **factual R@5 (0.475 vs. 0.442)** where short lexical cues are strong, whereas `E5 correct` wins decisively on **paraphrase** queries (**R@5 = 0.697 vs. 0.519**, **nDCG@10 = 0.842 vs. 0.752**) and leads both types in MRR@10 and nDCG@10.

**Cost of the wrong E5 configurations.**
- *Macro level.* Compared to `E5 correct` (**R@5 = 0.570**, **MRR@10 = 0.925**, **nDCG@10 = 0.775**), omitting prefixes (`E5 no prefixes`) hurts all three metrics moderately (**R@5 = 0.559 [-0.011]**, **MRR@10 = 0.912 [-0.013]**, **nDCG@10 = 0.740 [-0.035]**). Swapping prefixes (`E5 swapped`) causes a severe drop across the board (**R@5 = 0.489 [-0.081]**, **MRR@10 = 0.772 [-0.153]**, **nDCG@10 = 0.622 [-0.153]**), pushing 768-d E5 **below** 384-d `Multilingual MiniLM`.
- *Does it cost the same on every query?* **No.** On nDCG@10 across the 20 queries:
  - `E5 no prefixes` is worse than `E5 correct` on **12 queries**, tied on **6**, and marginally higher on only **2** (`Q17` `-0.021`, `Q20` `-0.030`). Its largest penalties hit short/technical queries (`Q19` **+0.128**, `Q05` **+0.112**, `Q18` **+0.108**, `Q01` **+0.093**).
  - `E5 swapped` is worse than `E5 correct` on **18 of 20 queries**, tied on **1** (`Q06`, `1.000` vs `1.000`), and practically tied on **1** (`Q13`, `-0.004`). Its largest penalties fall mostly on **short factual/definitional questions** where query-vs-passage asymmetry is sharpest—`Q05` *"What is cloud computing?"* (**+0.446**, dropping from `0.505` to `0.058`), `Q01` (**+0.374**), `Q11` (**+0.342**), `Q07` (**+0.285**), and `Q03` (**+0.278**)—plus the long Spanish paraphrase `Q12` (**+0.423**). Conversely, on queries whose wording closely mirrors a single chunk (`Q06`, `Q08`, `Q10`, `Q16` among long paraphrases, and short paraphrase `Q13`), lexical overlap masks most of the prefix mismatch (cost $\le 0.031$).

**Own model vs pretrained.**
- `U2T02 SimCSE (own)` ranks last overall (**R@5 = 0.204**, **MRR@10 = 0.418**, **nDCG@10 = 0.352**). Three concrete factors explain this gap:
  1. **Language mismatch & Spanish hubness:** Per its Hugging Face model card (`https://huggingface.co/Perry-DLC/upy-u2t02-simcse`), it was trained with **unsupervised SimCSE** on `bert-base-uncased` (English-only WordPiece vocabulary) using 165,529 distinct unlabeled sentences extracted from a 100,000-row SNLI subset (without NLI class labels), whereas 40% of our queries and 4 of our 10 documents are in Spanish. On English it achieves **MRR@10 = 0.600 / nDCG@10 = 0.499**, but on Spanish it drops to **MRR@10 = 0.146 / nDCG@10 = 0.132** — scoring `0.000` on 6 of 8 Spanish queries (`Q07`, `Q11`–`Q15`), and returning `Neurociencia.pdf` question lists (`#28`, `#29`, `#31`, `#33`) at rank 1 on 7 of 8 Spanish queries (`sim 0.89–0.93`) because Spanish words fragment into rare subwords and punctuation (`¿...?`) turns question-heavy chunks into universal hubs.
  2. **Severe token truncation:** Because of its **64-token** maximum sequence length and subword fragmentation on Spanish/technical text, **43.1% of chunks (1,281 / 2,970)** are truncated (`p95 = 125` tokens), discarding the second half of those chunks.
  3. **Domain & objective mismatch:** Unsupervised SimCSE (dropout-noise self-contrast on short SNLI sentences) optimizes symmetric sentence-level similarity rather than asymmetric question-to-passage retrieval over academic definitions, formulas, and scoping reviews.
- **How to retrain for this corpus:** Start from a multilingual backbone (`xlm-roberta-base` or `bert-base-multilingual-cased`), increase `max_seq_length` to at least **128–256 tokens** (eliminating the 43.1% truncation), train with contrastive InfoNCE loss using in-domain `(query, passage)` pairs and BM25 hard negatives across both English and Spanish, and evaluate on a held-out document split.

**Size and cost of the store (`evaluation/sql_analysis_output.txt` & `evaluation/explain_output.txt`).**
- **Storage footprint:** 10 active documents, 2,970 chunks (`1,248 kB`), and 14,850 vectors (`50 MB` total: `47 MB` heap + `2,184 kB` index on `(model_key, chunk_id)` after `VACUUM ANALYZE`; `52 MB` / `2,272 kB` prior to vacuum in `screenshots/04_storage.png` right after the lifecycle probe).
- **Bytes per vector (`pg_column_size`):** `3,080 bytes` for 768-d models (`8,933 kB` raw per configuration) and `1,544 bytes` for 384-d `multilingual_minilm` (`4,478 kB` raw).
- **Exact query cost (`EXPLAIN (ANALYZE, BUFFERS)` on real embedded query `"¿Qué es la psiconáutica?"`, `evaluation/explain_output.txt`):**
  - *Normal query (no lifecycle filter):* `Bitmap Index Scan` on `ix_embeddings_model_chunk` (`model_key = 'e5_correct'`) + `Bitmap Heap Scan` (`2,970` rows, `1,488` heap blocks, `shared hit=1515`) + `Hash Join` with `chunks` (`shared hit=107`) and `documents` (`shared hit=1`) + `top-N heapsort` (`Memory: 26kB`), **total plan `shared hit=1626`**. Execution time: **2.713 ms** (`2.02 ms` warm client average over 20 runs; `sql_analysis_output.txt`: `4.255 ms`).
  - *Active-only query (production filter `d.active AND d.index_status = 'COMPLETED'`):* `Seq Scan` filtering `documents` (`10` rows, `shared hit=1`), `Hash Join` with `chunks` (`shared hit=107`), `Hash Join` against `Bitmap Index Scan` / `Bitmap Heap Scan` on `chunk_embeddings` (`2,970` rows, `shared hit=1515`) + `top-N heapsort` (`Memory: 26kB`), **total plan `shared hit=1623`**. Execution time: **2.050 ms** (`1.97 ms` warm client average over 20 runs; `sql_analysis_output.txt`: `3.696 ms`).
  - *With an inactive document (`sql_analysis_output.txt`, section 5):* Because the two plans above run with all 10 documents active (`2,970` rows in both), we also verified the active-only filter inside a rolled-back transaction after deactivating `Inteligencia_artificial.pdf` (`713` chunks). PostgreSQL filters out that document (`Rows Removed by Filter: 1`, `9` active docs), reduces the `chunks` hash table from `2,970` to **`2,257` rows**, and discards the `713` inactive vectors at the `Hash Join` before distance sorting—confirming that inactive chunks are excluded without adding any extra vector scan.

**Cost of each lifecycle operation (`evaluation/lifecycle_costs.md` — 3,000-word probe, 116 chunks, 5 configurations = 580 vectors):**

| Operation | Measured | Complexity & PostgreSQL work |
|---|---:|---|
| Upload (HTTP 202) | **483 ms** | $O(\text{file size})$: write file, `INSERT` into `jobs` + `documents`, enqueue Celery task |
| Upload $\rightarrow$ READY | **35.1 s** | $O(\text{chunks} \times \text{configs} \times \text{inference})$: dominated by CPU embedding inference across 5 configs |
| Search (1 query, exact scan) | **263 ms** | $O(\text{vectors of model})$: 1 query embedding inference + exact cosine scan (`~2.0 ms` in SQL) |
| Deactivate | **8.0 ms** | $O(1)$: single-row `UPDATE documents SET active = false`; immediately hidden from search |
| Reactivate | **3.9 ms** | $O(1)$: single-row `UPDATE documents SET active = true`; chunk IDs unchanged, zero re-embedding |
| Delete | **25.7 ms** | $O(\text{chunks} \times \text{configs})$: `DELETE` job cascades across 116 chunks and 580 vectors |

**Failure cases (`evaluation/benchmark_results.csv`, `evaluation/judging_sheet.csv`).**
1. **Failure Case 1 — `Q05`: `What is cloud computing?` (32-word boundary truncation + Wikipedia distractors, `Cloud_computing.pdf`)**
   - *Relevant chunks:* `Cloud_computing.pdf#1` (grade 2: ISO definition *"Cloud computing is defined by the International Organization for Standardization (ISO) as 'a paradigm for enabling network access..."*), plus `#3`, `#185`, `#186`, `#187` (grade 1).
   - *Rankings:* Here the symmetric models actually beat `E5 correct` on top-1—`Multilingual MiniLM` (**nDCG@10 = 0.667**) and `own_simcse` (**nDCG@10 = 0.606**) both place `#1` at **rank 1**—yet **all three production models stall at Recall@5 = 0.200**, missing `#3` and `#185`–`#187` in top-5. Our overall winner (`E5 correct`, **nDCG@10 = 0.505**) fares worse here, ranking `Cloud_computing.pdf#129` (*"cloud computing defines Software as a Service as..."*) **#1** (`sim 0.8693`) and pushing `#1` down to **#2** (while `E5 swapped` misses `#1` in top-5 completely, **nDCG@10 = 0.058**).
   - *Why it fails:* Two real pipeline causes combine: (a) the 32-word window cuts the ISO definition right at the end of `#1` (`"a paradigm for enabling network access"`), starving the embedding of the rest of the definition, while `#129` contains `"cloud computing defines..."` verbatim; (b) Wikipedia's *References* and *See also* sections (`#202`–`#207`, `#291`) repeat `"Cloud computing"` and `"The NIST Definition of Cloud Computing"` as titles without containing actual answers. Stripping reference sections at ingestion or using slightly longer windows (e.g., 64–96 words) would mitigate this.
2. **Failure Case 2 — `Q19`: `Why use Basu's density power divergence?` (symmetric-model failure on bibliography lexical traps, `Test_for_parameter_change...pdf`)**
   - *Relevant chunks:* `#2` (grade 2: *"To lessen the impact of outliers, we propose a robust test based on the density power divergence introduced by Basu et al."*) and `#22` (grade 2), plus `#21`, `#39`, `#164`, `#232`, `#234` (grade 1).
   - *Rankings:* While asymmetric `E5 correct` succeeds at **rank 1** (`#2`, **nDCG@10 = 0.669**), both symmetric models fail to retrieve an explanatory chunk at the top: `Multilingual MiniLM` ranks bibliography entry `#390` (*"on the density power divergence... Basu, A., Mandal, A., Martin, N. and Pardo, L. (2016)..."*) at **rank 1** (`sim 0.7777`), pushing its first relevant chunk to **rank 3** (**R@5 = 0.286, nDCG@10 = 0.292**), and `own_simcse` misses top-5 entirely (**first relevant rank 6, R@5 = 0.000, nDCG@10 = 0.146**).
   - *Why it fails:* Reference-list chunks pack the exact author surname (`Basu`) and key phrase (`density power divergence`) multiple times into 32 words. Symmetric sentence-similarity models (`MiniLM`, `SimCSE`) reward that dense lexical match over the causal explanation (`"To lessen the impact of outliers..."`), whereas asymmetric `E5` better distinguishes an explanatory passage from a citation list.
3. **Failure Case 3 — Spanish hubness collapse in `own_simcse` (`Q07`, `Q11`–`Q15`):**
   - *Observation:* For six distinct Spanish queries across four different documents (`Q07` genetic algorithms, `Q11`/`Q12` AI, `Q13`/`Q14` neuroscience, `Q15` psychonautics), `own_simcse` scores **0.000** and returns the exact same unrelated chunks (`Neurociencia.pdf#29`, `#31`, `#33`, lists of open research questions packed with `¿...?` marks) at **rank 1** with cosine similarity `0.89–0.93` (and even on `Q16`, `Neurociencia.pdf#28` is rank 1 at `sim 0.9025`).
   - *Why it fails:* Because `bert-base-uncased` lacks Spanish vocabulary, Spanish words split into rare subwords while the repeated `¿...?` punctuation tokens dominate the pooled vector, creating classic embedding **hubness** where any Spanish question maps onto the densest `¿...?` chunks in the store.

## 7. Agent (Part 7)
The agent is an OpenAI-compatible chat-completions loop (`app/u3_agent.py`) with one tool, `search_documents(query)`, which calls the same
exact active-only search as the interface. The model decides whether to search, with which query and when it has enough evidence; the loop
stops when it answers without a tool call or when the tool-call budget is spent (the last request is then sent without tools).
Citations use `[filename, chunk #N]` and every citation is checked against the chunks that were actually retrieved (invalid ones are flagged).

| Setting | Value |
|---|---|
| LLM / provider | `qwen/qwen3.8-27b` via Groq (`https://api.groq.com/openai/v1`) |
| Temperature | 0.1 (`LLM_TEMPERATURE`) |
| Max tool calls per question | 3 (`AGENT_MAX_TOOL_CALLS`) |
| Results returned by the tool | 5 (`AGENT_TOP_K`) |
| Retrieval model used by the tool | `e5_correct` (default; selectable) |

System prompt (verbatim from `app/u3_agent.py`):
You are a retrieval-grounded assistant for a private collection of documents. Use the search_documents tool for any question about the collection; you may call it several times with different focused queries if the first results are not enough, and you decide when you have enough evidence. Never invent facts, numbers, file names or chunk numbers. Cite EVERY claim that comes from the collection with the exact format [filename, chunk #N], for example [manual.pdf, chunk #3]; several sources are written as separate brackets. If the retrieved chunks do not contain the answer, say clearly that the collection does not contain enough information. Answer general questions that clearly have nothing to do with the collection without citations. Reply in the same language as the user's question.


**Direct search vs agent (`evaluation/agent_comparison_results.csv`):**

| ID | Question | Tool calls & citations | Direct search sufficient? | Agent added value |
|---|---|---|---|---|
| `A01` | ¿Qué es un cromosoma en computación evolutiva? | 2 calls, **5 valid**, 0 invalid | Partially (top-1 defines chromosome, misses variants) | Synthesizes base definition (`#1`), genes/phenotype (`#55`), binary vs tree representations (`#5`, `#70`), and control parameters (`#48`). |
| `A02` | Compara las diferencias entre los modelos de servicio en la nube y los paradigmas de aprendizaje en IA. | 3 calls, **7 valid**, 0 invalid | **No** (top-5 only returned `Inteligencia_artificial.pdf`) | Issued targeted sub-queries for Cloud (NIST IaaS/PaaS/SaaS) and AI (ML/DL), synthesizing definitions from both documents into a structured comparison while noting the corpus contains no explicit cross-comparison. *(Note: `screenshots/03_rag_agent.png` shows a separate live UI run of the same prompt; slight wording and retrieved-chunk variation occurs across runs even at `temperature = 0.1`.)* |
| `A03` | How do HNSW graphs and constrained optimal transport algorithms differ in their computational goals? | 3 calls, **8 valid**, 0 invalid | Partially (retrieves chunks from both papers, no synthesis) | Decomposed into separate queries per algorithm and contrasted approximate proximity-graph search vs constrained Sinkhorn-Knopp optimization. |
| `A04` | ¿De qué manera ayuda la web semántica a reducir emisiones en el transporte? | 3 calls, **4 valid**, 0 invalid | Partially (4 fragmented 32-word chunks) | Consolidated interoperability (`#425`), shared inference framework (`#44`), reasoning (`#11`), and cause-effect analysis (`#445`) into one coherent answer. |
| `A05` | ¿Cuál es la receta tradicional de los tacos de borrego en Mexicali según el corpus? | 3 calls, **0 valid**, 0 invalid | **No** (returned unrelated AI chunks with sim ~0.78) | **Out-of-corpus refusal:** verified across 3 searches that gastronomy/Mexicali is absent and explicitly refused to hallucinate. |
| `A06` | What is HNSW? | 3 calls, **9 valid**, 0 invalid | Partially (top-5 all from the right paper; `#0` defines HNSW, but layers and search steps are missing) | Adds the layer hierarchy and search procedure (`#19`, `#22`), graph structure (`#4`, `#16`), incremental construction (`#23`) and the foundational reference (`#33`) via 3 reformulated queries. |
| `A07` | ¿Qué es la neurociencia? | 1 call, **5 valid**, 0 invalid | **Yes**, for the definition (top-1 `#0`, similarity 0.894, contains it, though the 32-word window cuts the sentence and the list of aspects continues in `#1`) | Low: restates `#0` as a short structured answer and stitches the continuation across the chunk boundary (`#1`) plus scope (`#2`) and related branches (`#11`, `#110`). |

**Reading the comparison.** A plain search was enough for a short definitional question whose answer sits in one chunk (`A07`). The agent paid off when the answer is spread over several chunks or documents (`A02`, `A03`, `A04`, partly `A01` and `A06`) and when the corpus does not contain the answer (`A05`), where it refused instead of presenting the nearest unrelated chunk. Note on stopping behavior: while the model stopped early on `A01` (2 calls) and `A07` (1 call), it reached the configured `AGENT_MAX_TOOL_CALLS = 3` cap on 5 of the 7 questions (`A02`–`A06`), so on multi-part and out-of-corpus questions the budget limit—not solely the model's own judgment—ended tool calling.

## 8. Limitations
- **CPU-only inference on 8 GB RAM:** Running 5 embedding configurations on an Apple M1 without discrete GPU makes full ingestion (`35.1 s` for 116 chunks, ~12–15 minutes for all 2,970 chunks) the main bottleneck, alongside Docker memory pressure when loading multiple transformer models simultaneously.
- **Short 32-word chunk window:** Chosen a priori to target `own_simcse`'s 64-token ceiling without parameter sweeping, 32-word windows still truncated `43.1%` of chunks under `own_simcse` (due to Spanish/math WordPiece splitting) while simultaneously splitting multi-sentence explanations and equations across adjacent chunks (as seen in `Q05` and `A07`), requiring multi-step agent queries for synthesis questions.
- **Exact scan scaling:** At 14,850 vectors (`50 MB`), exact scan takes `~2.0 ms` warm (`2.05 ms` `EXPLAIN ANALYZE` active-only) in PostgreSQL after `VACUUM ANALYZE`, which is fast for a 10-document corpus, but scaling beyond ~100k vectors would require partial HNSW/IVFFlat indexes per `model_key`.
- **Single-pass AI-assisted judging & pool bias:** The 564 relevance grades were produced blindly in a single AI-assisted pass reviewed with team member Brad Robles García rather than by two independent human annotators, so no inter-annotator Cohen's $\kappa$ is reported. Candidate pooling included 3 random control chunks per query and blind shuffling, yet pooling still favors the systems that contributed to the pool.
