# Judging protocol and outcome (generated)

* Queries: 20 (20 with at least one relevant chunk).
* Judges: **Karen Cardiel Olea (Judge 1) and Jorge Ramiro Chay Koyoc (Judge 2)**. Two judgment columns (`judge1`, `judge2`) in `judging_sheet.csv`, filled with the help of an AI model that produced draft grades; the team was responsible for the final grades. How many pairs each person reviewed was not recorded.
* Chunks seen: each judgment column holds 609 graded (query, chunk) pairs. Candidates were pooled from the top-N
  of every model/configuration plus random control chunks, de-duplicated and shuffled; judges did not know which model returned a chunk.
* Grades: 0 = does not answer, 1 = answers the query, 2 = fully and directly answers it. Relevant = grade >= 1.
* Agreement on relevant/not relevant between the two columns (AI-assisted, so not independent human judges): 95.2% over 609 pairs; Cohen's kappa = 0.662.
* Disagreements: 29. Resolution: each was settled by a grade in the `final` column (the merge step requires one wherever the two columns differ).
* Known bias: pooling favours systems that contributed to the pool; random controls were added to limit it.
