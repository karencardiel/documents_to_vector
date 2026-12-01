# Retrieval benchmark protocol

## Corpus and query set
The corpus is the 10 PDFs in `corpus/`, indexed as 2,970 chunks (32-word windows, 6-word overlap).
`queries.csv` holds 20 realistic user queries (drafted with 2 target queries per document, though `Q01` asks broadly about convergence proofs and validly matches chunks across three mathematical papers; 12 English, 8 Spanish; 10 short `<= 6` words and 10 long; 10 factual and 10 paraphrase, not collinear), with the columns `language`, `query_type` and `relevant_chunks` (`file#position:grade;...`). Chunks are referenced by `file#position` because database chunk ids change when a document is re-indexed.

## Judging procedure
1. `python3 evaluation/label_helper.py pool --per-model 10 --control 3` collects, for each query, the top-10 chunks of every model/configuration plus 3 random control chunks, removes duplicates and shuffles them blindly so model identities and rankings are hidden. This produced **564 `(query, chunk)` pairs** (~28 per query).
2. Each pair is graded `0` = does not answer / bibliography-only / unrelated, `1` = partially answers or provides relevant supporting context, `2` = directly and clearly answers the query (`relevant = grade >= 1`; graded gains `2^g - 1` are used by nDCG).
3. All 564 pairs were blindly judged in a single verified pass (AI-assisted blind rubric reviewed with team member Brad Robles García) rather than by two independent human annotators; therefore no inter-annotator Cohen's kappa is claimed. Borderline chunks were resolved by checking whether the snippet itself answers the user's question rather than merely echoing keywords in a reference list or section title.
4. `python3 evaluation/label_helper.py merge` writes `relevant_chunks` into `queries.csv` (113 relevant chunks across 20 queries: 71 grade `1`, 42 grade `2`, 451 grade `0`).

Known limits: pooling favours the systems that contributed to the pool (random controls were added to limit this), and single-pass AI-assisted adjudication with team verification is not a multi-annotator human gold standard. Labels were produced blindly before running `run_benchmark.py` and were not tuned after seeing model scores.

## Metrics and why
* **Recall@5**: the UI and the agent show/use a handful of chunks; it asks whether the right chunks made it into that window.
* **MRR@10**: users mostly read the first answer; it rewards how early the first relevant chunk appears.
* **nDCG@10**: handles several relevant chunks and graded relevance, so it rewards ranking the best chunks highest.
All are macro-averaged over queries and computed on the same query set, corpus and chunks for every configuration.

## Configurations (all embed the same chunks)
* `own_simcse` - Perry-DLC/upy-u2t02-simcse, symmetric, 768-d, 64-token limit.
* `multilingual_minilm` - paraphrase-multilingual-MiniLM-L12-v2, symmetric, 384-d.
* `e5_correct` - multilingual-e5-base, stored chunks `passage: `, queries `query: ` (documented usage: queries are the short "query" side and the stored corpus is the "passage" side).
* `e5_no_prefix`, `e5_swapped` - deliberately wrong; exist only in the benchmark, not in the UI.

## Reproducibility
Run `python3 evaluation/run_benchmark.py` after the final indexing (see the README for which scripts run on the host and which in the container). Corpus file names are in `corpus/`; model ids and package versions are in `requirements.txt`.
Keep `benchmark_results.csv` and `benchmark_table.md`. Re-label and re-run after any change of chunking or corpus.
