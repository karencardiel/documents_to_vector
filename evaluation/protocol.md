# Retrieval benchmark protocol

## Corpus and query set
The corpus is the 10 PDFs in `corpus/`, indexed as 2,970 chunks (32-word windows, 6-word overlap).
`queries.csv` holds 20 queries (12 English, 8 Spanish; 10 short, 6 words or fewer, and 10 longer paraphrases), with the
columns `language`, `query_type` and `relevant_chunks` (`file#position:grade;...`). Chunks are referenced by
`file#position` because database chunk ids change when a document is re-indexed.

## Judging procedure
1. `python3 evaluation/label_helper.py pool` collects, for each query, the top-10 chunks of every model/configuration
   plus 5 random control chunks, removes duplicates and shuffles them, so the grader does not know which model
   returned a chunk. This gave 609 (query, chunk) pairs, about 30 per query.
2. Each pair is graded 0 = does not answer, 1 = answers, 2 = fully and directly answers (relevant = grade 1 or 2;
   the graded values are used by nDCG), in two columns of `judging_sheet.csv` (`judge1`, `judge2`), named in
   `judging_summary.md` as Karen Cardiel Olea (judge 1) and Jorge Ramiro Chay Koyoc (judge 2).
3. The columns were filled with the help of an AI model that produced draft grades; the team was responsible for the
   final grades. We did not record how many pairs each person reviewed, so we do not report the share of
   human-checked judgments, and the agreement figure below is agreement between the two columns, not between
   independent human judges.
4. Wherever the two columns differ (29 pairs) a grade is set in the `final` column; the merge step requires it.
5. `python3 evaluation/label_helper.py merge` writes `relevant_chunks` into `queries.csv` and generates
   `judging_summary.md` (chunks per column, agreement 95.2%, Cohen's kappa 0.662, number of disagreements).

Known limits: pooling favors the systems that contributed to the pool (random controls were added to limit this), and
the labels are not a verified human gold standard. Labels were not changed after seeing benchmark results.

## Metrics and why
* **Recall@5**: the UI and the agent show/use a handful of chunks; it asks whether the right chunks made it into that window.
* **MRR@10**: users mostly read the first answer; it rewards how early the first relevant chunk appears.
* **nDCG@10**: handles several relevant chunks and graded relevance, so it rewards ranking the best chunks highest.
All are macro-averaged over queries and computed on the same query set, corpus and chunks for every configuration.

## Configurations (all embed the same chunks)
* `own_simcse` - Perry-DLC/upy-u2t02-simcse, symmetric, 768-d, 64-token limit.
* `multilingual_minilm` - paraphrase-multilingual-MiniLM-L12-v2, symmetric, 384-d.
* `e5_correct` - multilingual-e5-base, stored chunks `passage: `, queries `query: ` (documented usage: queries are the
  short "query" side and the stored corpus is the "passage" side).
* `e5_no_prefix`, `e5_swapped` - deliberately wrong; exist only in the benchmark, not in the UI.

## Reproducibility
Run `python3 evaluation/run_benchmark.py` after the final indexing (see the README for which scripts run on the host and
which in the container). Corpus file names are in `corpus/`; model ids and package versions are in `requirements.txt`.
Keep `benchmark_results.csv` and `benchmark_table.md`. Re-label and re-run after any change of chunking or corpus.
