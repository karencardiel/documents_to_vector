# Corpus

The 10 PDF documents the system was evaluated on. Search, the benchmark (`evaluation/queries.csv`) and the agent
comparison all refer to these exact files.

| File | Language | Chunks |
|---|---|---:|
| `A_Scopus-Based_Scoping_Review_of_Semantic_Web_Technologies_for_Transport_Decarbonisation.pdf` | English | 647 |
| `Algorithms_for_constrained_optimal_transport.pdf` | English | 244 |
| `Cloud_computing.pdf` | English | 293 |
| `Cromosoma__computacio_n_evolutiva_.pdf` | Spanish | 112 |
| `Hierarchical_navigable_small_world.pdf` | English | 47 |
| `Inteligencia_artificial.pdf` | Spanish | 713 |
| `Neurociencia.pdf` | Spanish | 135 |
| `Psicona_utica.pdf` | Spanish | 72 |
| `Spectral-Dimension_Obstructions_for_Operators_with_Superlinear_Counting_Laws.pdf` | English | 293 |
| `Test_for_parameter_change_in_the_presence_of_outliers-_the_density_power_divergence_based_approach.pdf` | English | 414 |
| **Total** | | **2,970** |

## Language

- English: 6 documents, 1,938 chunks (65.3%).
- Spanish: 4 documents, 1,032 chunks (34.7%).
- The benchmark queries follow the same mix: 12 in English and 8 in Spanish.

The file names are the ones the system stored at upload time (accents were replaced by underscores). Keep them
unchanged: chunk references such as `Neurociencia.pdf#0` use them.

## Chunks

- Overlapping word windows of 32 words with an overlap of 6 words (step 26), implemented in `app/u3_chunking.py`.
  One configuration, not swept; the defence is in `REPORT.md`, section 2.
- A chunk is identified by `file#position`, the index of the chunk inside the document, starting at 0. Consecutive
  chunks share 6 words, so a sentence can be cut at a boundary and continue in the next chunk (for example
  `Neurociencia.pdf#0` and `#1`).
- Every chunk is embedded by five configurations (the own U2T02 model, multilingual MiniLM and three E5 settings),
  which gives 14,850 stored vectors.
- Positions depend on the text extraction (PyMuPDF, with Tesseract OCR as fallback) and on the chunking code. The same
  files with the same code give the same chunks; different files or a changed chunking would shift the references
  used in the labels.

## Origin and licenses

- Wikipedia articles: text under CC BY-SA 4.0 (attribution and the same license when redistributed).
- Scientific papers: each has its own license, which was not checked for this repository. See the page of each paper
  before redistributing the PDFs.
