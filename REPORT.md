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
E5 512. If chunks were long, the own model would silently read only their first few sentences and the comparison would measure
truncation, not embedding quality. 32 words is roughly 40–60 BERT word-pieces in English and more in Spanish, so the own model's 64-token window is nearly full
(truncation is measured below) while a chunk still holds one idea (a requirement, a date, a step). The same chunks are used
by all models so that differences come from the model, not the chunking. A 6-word overlap keeps a short answer that falls on a
window boundary intact in at least one chunk, at a cost of about 23 % more chunks. Words (not sentences or paragraphs) are used
because text from PDFs and OCR does not preserve reliable sentence or paragraph boundaries, so word windows are deterministic
for every file type. Known cost: short windows lose surrounding context, which hurts questions whose answer spans several
sentences and favours models that match on local wording; this is discussed in Section 6.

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
- **RAG Agent:** `screenshots/03_rag_agent.png`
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
- **Queries:** 20 labeled queries (12 in English, 8 in Spanish; 10 short $\le 6$ words, 10 longer paraphrases) in `evaluation/queries.csv`; labels stored as `file#position:grade`.
- **Judges:** Karen Cardiel Olea (Judge 1) and Jorge Ramiro Chay Koyoc (Judge 2), through two judgment columns (`judge1`, `judge2`) in `evaluation/judging_sheet.csv`. The columns were filled with the help of an AI model that produced draft grades; the team was responsible for the final grades. We did not record how many pairs each person reviewed, so we cannot report the share of human-checked judgments.
- **Chunks seen:** each judgment column holds 609 graded `(query, chunk)` pairs (~30 pooled candidates per query from the top-N of all 5 configurations plus random control chunks, deduplicated and shuffled blindly).
- **Grades & Agreement:** `0` = does not answer, `1` = answers/relevant context, `2` = fully and directly answers (`relevant` = grade $\ge 1$). Binary agreement between the two judgment columns was **95.2%** over 609 pairs (**Cohen's $\kappa = 0.662$**); because the columns were AI-assisted, this is not agreement between independent human judges. The 29 disagreements were settled in a `final` grade column (the merge step requires one wherever the two columns differ).

**Metrics:** Recall@5 (whether relevant chunks enter the top 5 read by the user/agent), MRR@10 (how early the first relevant chunk appears), and nDCG@10 (graded gains $2^g - 1$).

### Overall Benchmark Results (`evaluation/benchmark_table.md`)

| Configuration | all (n=20) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| U2T02 SimCSE (own) | 0.283 | 0.312 | 0.339 |
| Multilingual MiniLM (symmetric) | **0.424** | **0.443** | **0.458** |
| E5 correct (`passage:`/`query:`) | 0.391 | 0.380 | 0.424 |
| E5 WRONG: no prefixes | 0.378 | 0.343 | 0.392 |
| E5 WRONG: swapped prefixes | 0.324 | 0.405 | 0.439 |

## 6. Analysis (Part 6)
**Winner overall and by query type.**
- **Overall winner:** `Multilingual MiniLM (symmetric)` leads across all three macro metrics (**R@5 = 0.424**, **MRR@10 = 0.443**, **nDCG@10 = 0.458**), followed closely by `E5 correct` (**R@5 = 0.391**, **nDCG@10 = 0.424**). Because chunks are short 32-word windows that resemble sentence-level paraphrases rather than full multi-paragraph passages, MiniLM's symmetric sentence-similarity training aligns naturally with 32-word snippets.
- **By query language (`en` n=12 vs `es` n=8):** In Spanish (`es`), both `Multilingual MiniLM` and `E5 correct` achieve **R@5 = 0.625** (with MiniLM reaching **nDCG@10 = 0.580** and E5 **0.539**), nearly doubling `own_simcse` (**R@5 = 0.333**, **nDCG@10 = 0.334**). In English (`en`), `Multilingual MiniLM` leads in **nDCG@10 (0.377)** and **MRR@10 (0.336)**, while `own_simcse` performs competitively on English factual queries (**nDCG@10 = 0.342**) because its pretraining is English-only.
- **By query length and type:** On short factual queries (6 words or fewer, `n=10`), `Multilingual MiniLM` (**R@5 = 0.482**, **nDCG@10 = 0.531**) beats `E5 correct` (**R@5 = 0.449**, **nDCG@10 = 0.430**). On longer paraphrase queries (`n=10`) the order flips on nDCG@10: `E5 correct` **0.417** vs MiniLM **0.386**, which is consistent with E5 being trained for query-to-passage matching. With only 10 queries per group this is suggestive, not conclusive.

**Cost of the wrong E5 configurations.**
- *Macro level.* Compared to `E5 correct` (**R@5 = 0.391**, **MRR@10 = 0.380**, **nDCG@10 = 0.424**), omitting prefixes (`E5 no prefixes`) lowers all three metrics (**R@5 = 0.378**, **MRR@10 = 0.343**, **nDCG@10 = 0.392**, a **-0.032** nDCG@10 loss). Swapping prefixes (`E5 swapped`) lowers **Recall@5** the most (**0.324 vs 0.391, -0.067**) but its **MRR@10 (0.405)** and **nDCG@10 (0.439)** are slightly *higher* than the correct configuration (**+0.015** nDCG@10). The wrong configuration is therefore not uniformly worse: it finds fewer relevant chunks in the top 5, yet on average places the first relevant one a little better.
- *Per query (nDCG@10, 20 queries).* `E5 no prefixes` is worse than `E5 correct` on 6 queries, better on 9 and equal on 5; `E5 swapped` is worse on 8, better on 9 and equal on 3. The largest losses are `Q03` and `Q08` (**-0.301**, no prefixes) and `Q15` (**-0.275**, no prefixes), and for swapped prefixes `Q02` (**-0.315**) and `Q12` (**-0.301**). The largest gains from a wrong configuration are `Q05` (**+0.381**) and `Q01` (**+0.308**), both with swapped prefixes.
- *Queries with no cost.* `Q19` and `Q20` score **0.000** under all three configurations, so they fail regardless of prefixes (see the failure cases), while `Q10` (**0.356**) and `Q16` (**0.820**) barely change.
- *Reading.* The per-query swings (up to about 0.38) are much larger than the macro difference, and with `n = 20` we do not claim that swapped prefixes are better. What the benchmark shows is that the prefix choice changes which queries succeed in an inconsistent way, and that the correct configuration wins on Recall@5, the metric closest to what a user or the agent sees (the top 5). We keep the correct configuration because the model card prescribes it.

**Own model vs pretrained.**
- `U2T02 SimCSE (own)` ranks last overall (**R@5 = 0.283**, **MRR@10 = 0.312**, **nDCG@10 = 0.339**). Three concrete factors explain this gap:
  1. **Language mismatch:** It was trained from `bert-base-uncased` (English-only WordPiece vocabulary) on 100,000 SNLI sentence pairs, whereas 40% of our queries and 4 of our 10 documents are in Spanish.
  2. **Severe token truncation:** Because of its **64-token** maximum sequence length and subword fragmentation on Spanish/technical text, **43.1% of chunks (1,281 / 2,970)** are truncated (`p95 = 125` tokens), discarding the second half of those chunks.
  3. **Domain & objective mismatch:** Unsupervised NLI sentence-pair training optimizes short single-sentence entailment, not asymmetric retrieval over academic definitions, formulas, and scoping reviews.
- **How to retrain for this corpus:** Start from a multilingual backbone (`xlm-roberta-base` or `bert-base-multilingual-cased`), increase `max_seq_length` to at least **128–256 tokens** (eliminating the 43.1% truncation), train with contrastive InfoNCE loss using in-domain `(query, passage)` pairs and BM25 hard negatives across both English and Spanish, and evaluate on a held-out document split.

**Size and cost of the store (`evaluation/sql_analysis_output.txt` & `evaluation/explain_output.txt`).**
- **Storage footprint:** 10 active documents, 2,970 chunks (`1,240 kB`), and 14,850 vectors (`50 MB` total: `47 MB` heap + `2,184 kB` index on `(model_key, chunk_id)`).
- **Bytes per vector (`pg_column_size`):** `3,080 bytes` for 768-d models (`8,933 kB` raw per configuration) and `1,544 bytes` for 384-d `multilingual_minilm` (`4,478 kB` raw).
- **Exact query cost (`EXPLAIN ANALYZE`):**
  - *Normal query (no lifecycle filter):* `Bitmap Index Scan` on `ix_embeddings_model_chunk` (`model_key = 'e5_correct'`) + `Bitmap Heap Scan` (`2,970` rows) + `Hash Join` with `chunks` and `documents` + `top-N heapsort` (`Memory: 27kB`). Execution time: **14.326 ms** (`4.30 ms` warm client average over 20 runs).
  - *Active-only query (production filter `d.active AND d.index_status = 'COMPLETED'`):* `Seq Scan` filtering `documents` first (`10` rows), `Hash Join` with `chunks`, and `Index Scan` into `chunk_embeddings_chunk_id_model_key_key` (`2,970` loops) + `top-N heapsort`. Execution time: **11.711 ms** (`5.58 ms` warm client average over 20 runs). The lifecycle filter adds only a 10-row document filter and requires **no extra vector scan**.

**Cost of each lifecycle operation (`evaluation/lifecycle_costs.md` — 3,000-word probe, 116 chunks, 5 configurations = 580 vectors):**

| Operation | Measured | Complexity & PostgreSQL work |
|---|---:|---|
| Upload (HTTP 202) | **483 ms** | $O(\text{file size})$: write file, `INSERT` into `jobs` + `documents`, enqueue Celery task |
| Upload $\rightarrow$ READY | **35.1 s** | $O(\text{chunks} \times \text{configs} \times \text{inference})$: dominated by CPU embedding inference across 5 configs |
| Search (1 query, exact scan) | **263 ms** | $O(\text{vectors of model})$: 1 query embedding inference + exact cosine scan (`~5.6 ms` in SQL) |
| Deactivate | **8.0 ms** | $O(1)$: single-row `UPDATE documents SET active = false`; immediately hidden from search |
| Reactivate | **3.9 ms** | $O(1)$: single-row `UPDATE documents SET active = true`; chunk IDs unchanged, zero re-embedding |
| Delete | **25.7 ms** | $O(\text{chunks} \times \text{configs})$: `DELETE` job cascades across 116 chunks and 580 vectors |

**Failure cases (`evaluation/benchmark_results.csv`, `evaluation/judging_sheet.csv`).**
1. **Failure Case 1 - `Q15`: `psiconautas ya que viajan` (Spanish fragment, `Psicona_utica.pdf`)**
   - *Labeled relevant chunk:* `Psicona_utica.pdf#46` (grade 1; the judges split 1 vs 0 and agreed on 1). It states that the author coined the term "psiconautas" (navigators of consciousness).
   - *Rankings:* `E5 correct` and `own_simcse` return `#46` at **rank 2**; `E5 no prefixes` at rank 6; `E5 swapped` at rank 7; `Multilingual MiniLM` **does not return it in the top 10** (its rank 1 is `Cromosoma__computacio_n_evolutiva_.pdf#37`, an unrelated document).
   - *Analysis:* the query is a fragment copied from `Psicona_utica.pdf#19`, which reads "...podrían considerarse psiconautas, ya que viajan a través de las fronteras de la muerte...". `E5` ranks that chunk first, which is a reasonable answer, but both judges graded it 0 for this query (it is relevant for `Q16`), so the benchmark counts it as a miss. Two different things are mixed here: for `E5` the "failure" is largely a labeling ambiguity (a fragment query does not say whether the user wants the definition or the passage it came from), whereas for `Multilingual MiniLM` it is a real retrieval failure, since it returns another document. We did not inspect why MiniLM fails; a plausible but untested explanation is that a 4-word fragment gives it too little context.
2. **Failure Case 2 - `Q20`: `we propose a robust test for parameter change using a divergence based method` (English, `Test_for_parameter_change...pdf`)**
   - *Labeled relevant chunk:* `...#298` (grade 1; Judge 1 graded 1, Judge 2 graded 0, resolved to 1): "...can be conveniently applied to various parametric models including time series models and multivariate models...".
   - *Rankings:* `own_simcse` returns `#298` at **rank 8**; `Multilingual MiniLM`, `E5 correct`, `E5 no prefixes` and `E5 swapped` **do not return it in the top 10**. All of them except `own_simcse` return `#19` as the first result.
   - *Analysis:* the query is the contribution sentence of the paper, and `#19` contains it almost word for word ("In this study, we propose a robust test for parameter change using a divergence based method"). The dense models correctly find the sentence the query was written from; the labeled chunk is a distant one (position 298, about the applicability of the procedure) that does not share the query's wording. Both judges graded `#19` as 0, so the benchmark scores this as a total failure. This is mostly a flaw in how the query and its label were made, not evidence that the models cannot retrieve.
3. **What we did and did not change.** We kept the labels exactly as judged, because relabeling after seeing the results would tune the benchmark to the models. As a consequence the benchmark table understates `E5` and `Multilingual MiniLM` on `Q15` and `Q20`: had `#19` counted as relevant for `Q20`, four of the five configurations would have it at rank 1. If we repeated the benchmark we would write queries as full questions rather than copying fragments from chunks, and judge relevance against the intent of the question, not against the wording.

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
| `A02` | Compara las diferencias entre los modelos de servicio en la nube y los paradigmas de aprendizaje en IA. | 3 calls, **7 valid**, 0 invalid | **No** (top-5 only returned `Inteligencia_artificial.pdf`) | Issued targeted sub-queries for Cloud (NIST IaaS/PaaS/SaaS) and AI (ML/DL), synthesizing a structured cross-document comparison. |
| `A03` | How do HNSW graphs and constrained optimal transport algorithms differ in their computational goals? | 3 calls, **8 valid**, 0 invalid | Partially (retrieves chunks from both papers, no synthesis) | Decomposed into separate queries per algorithm and contrasted approximate proximity-graph search vs constrained Sinkhorn-Knopp optimization. |
| `A04` | ¿De qué manera ayuda la web semántica a reducir emisiones en el transporte? | 3 calls, **4 valid**, 0 invalid | Partially (4 fragmented 32-word chunks) | Consolidated interoperability (`#425`), shared inference framework (`#44`), reasoning (`#11`), and cause-effect analysis (`#445`) into one coherent answer. |
| `A05` | ¿Cuál es la receta tradicional de los tacos de borrego en Mexicali según el corpus? | 3 calls, **0 valid**, 0 invalid | **No** (returned unrelated AI chunks with sim ~0.78) | **Out-of-corpus refusal:** verified across 3 searches that gastronomy/Mexicali is absent and explicitly refused to hallucinate. |
| `A06` | What is HNSW? | 3 calls, **7 valid**, 0 invalid | Partially (top-5 all from the right paper; `#0` defines HNSW, but layers and search steps are missing) | Adds the layer hierarchy and search procedure (`#19`, `#22`), incremental construction (`#23`) and the foundational reference (`#33`) via 3 reformulated queries. |
| `A07` | ¿Qué es la neurociencia? | 1 call, **5 valid**, 0 invalid | **Yes**, for the definition (top-1 `#0`, similarity 0.894, contains it, though the 32-word window cuts the sentence and the list of aspects continues in `#1`) | Low: restates `#0` as a short structured answer and stitches the continuation across the chunk boundary (`#1`) plus scope (`#2`) and related branches (`#11`, `#110`). |

**Reading the comparison.** A plain search was enough for a short definitional question whose answer sits in one chunk (`A07`). The agent paid off when the answer is spread over several chunks or documents (`A02`, `A03`, `A04`, partly `A01` and `A06`) and when the corpus does not contain the answer (`A05`), where it refused instead of presenting the nearest unrelated chunk.

## 8. Limitations
- **CPU-only inference on 8 GB RAM:** Running 5 embedding configurations on an Apple M1 without discrete GPU makes full ingestion (`35.1 s` for 116 chunks, ~15 minutes for all 2,970 chunks) the main bottleneck, alongside Docker memory pressure when loading multiple transformer models simultaneously.
- **Short 32-word chunk window:** Chosen to accommodate `own_simcse`'s 64-token ceiling, 32-word windows split multi-sentence explanations and equations across adjacent chunks, requiring multi-step agent queries for synthesis questions.
- **Exact sequential scan scaling:** At 14,850 vectors (`50 MB`), exact scan takes `~11.7 ms` in PostgreSQL, which is fast for a 10-document corpus, but scaling beyond ~100k vectors would require partial HNSW/IVFFlat indexes per `model_key`.
- **AI-assisted judging & pool bias:** The relevance grades were produced with the help of an AI model and reviewed by the team, but we did not log how much each person reviewed, so the labels are not a verified human gold standard. Candidate pooling included random control chunks and blind shuffling, yet pooling still favors the systems that contributed to the pool, and graders (human or AI) can favor lexical overlap on 32-word snippets. `Q15` and `Q20` show a concrete case where the labels disagree with what a reader would accept (see the failure cases).
