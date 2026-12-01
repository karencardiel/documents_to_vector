# Benchmark results

20 labeled queries; metrics averaged over queries (macro).
Recall@5, MRR@10, nDCG@10 (graded gains 2^g-1).

## Overall (the one table)

| Configuration | all (n=20) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| U2T02 SimCSE (own) | 0.204 | 0.418 | 0.352 |
| Multilingual MiniLM (symmetric) | 0.497 | 0.892 | 0.719 |
| E5 correct (passage:/query:) | 0.570 | 0.925 | 0.775 |
| E5 WRONG: no prefixes | 0.559 | 0.912 | 0.740 |
| E5 WRONG: swapped prefixes | 0.489 | 0.772 | 0.622 |

## By query language

| Configuration | en (n=12) R@5 | MRR@10 | nDCG@10 | es (n=8) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| U2T02 SimCSE (own) | 0.298 | 0.600 | 0.499 | 0.062 | 0.146 | 0.132 |
| Multilingual MiniLM (symmetric) | 0.421 | 0.861 | 0.664 | 0.610 | 0.938 | 0.803 |
| E5 correct (passage:/query:) | 0.465 | 0.875 | 0.709 | 0.727 | 1.000 | 0.874 |
| E5 WRONG: no prefixes | 0.468 | 0.854 | 0.661 | 0.696 | 1.000 | 0.859 |
| E5 WRONG: swapped prefixes | 0.441 | 0.703 | 0.561 | 0.560 | 0.875 | 0.714 |

## By query length (short <= 6 words)

| Configuration | long (n=10) R@5 | MRR@10 | nDCG@10 | short (n=10) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| U2T02 SimCSE (own) | 0.313 | 0.592 | 0.509 | 0.094 | 0.244 | 0.195 |
| Multilingual MiniLM (symmetric) | 0.495 | 0.900 | 0.754 | 0.499 | 0.883 | 0.685 |
| E5 correct (passage:/query:) | 0.663 | 1.000 | 0.823 | 0.476 | 0.850 | 0.728 |
| E5 WRONG: no prefixes | 0.655 | 1.000 | 0.790 | 0.463 | 0.825 | 0.691 |
| E5 WRONG: swapped prefixes | 0.595 | 0.900 | 0.723 | 0.383 | 0.643 | 0.522 |

## By query type

| Configuration | factual (n=10) R@5 | MRR@10 | nDCG@10 | paraphrase (n=10) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| U2T02 SimCSE (own) | 0.137 | 0.292 | 0.226 | 0.271 | 0.544 | 0.478 |
| Multilingual MiniLM (symmetric) | 0.475 | 0.850 | 0.686 | 0.519 | 0.933 | 0.752 |
| E5 correct (passage:/query:) | 0.442 | 0.900 | 0.709 | 0.697 | 0.950 | 0.842 |
| E5 WRONG: no prefixes | 0.430 | 0.875 | 0.674 | 0.689 | 0.950 | 0.807 |
| E5 WRONG: swapped prefixes | 0.350 | 0.643 | 0.489 | 0.628 | 0.900 | 0.755 |

## Cost of the wrong E5 configurations, per query (nDCG@10 correct minus wrong)

| Query | E5 correct | no prefix | swapped | cost no-prefix | cost swapped |
|---|---:|---:|---:|---:|---:|
| Q01 | 0.700 | 0.607 | 0.326 | +0.093 | +0.374 |
| Q02 | 0.801 | 0.720 | 0.647 | +0.081 | +0.154 |
| Q03 | 0.907 | 0.907 | 0.629 | +0.000 | +0.278 |
| Q04 | 0.723 | 0.634 | 0.663 | +0.089 | +0.060 |
| Q05 | 0.505 | 0.392 | 0.058 | +0.112 | +0.446 |
| Q06 | 1.000 | 1.000 | 1.000 | +0.000 | +0.000 |
| Q07 | 0.782 | 0.743 | 0.497 | +0.039 | +0.285 |
| Q08 | 0.964 | 0.964 | 0.933 | +0.000 | +0.031 |
| Q09 | 0.724 | 0.720 | 0.673 | +0.004 | +0.051 |
| Q10 | 0.852 | 0.837 | 0.837 | +0.015 | +0.015 |
| Q11 | 0.697 | 0.697 | 0.355 | +0.000 | +0.342 |
| Q12 | 0.890 | 0.874 | 0.467 | +0.016 | +0.423 |
| Q13 | 0.906 | 0.890 | 0.910 | +0.015 | -0.004 |
| Q14 | 0.965 | 0.917 | 0.906 | +0.048 | +0.059 |
| Q15 | 0.901 | 0.901 | 0.776 | +0.000 | +0.126 |
| Q16 | 0.888 | 0.888 | 0.871 | +0.000 | +0.017 |
| Q17 | 0.486 | 0.507 | 0.444 | -0.021 | +0.042 |
| Q18 | 0.641 | 0.533 | 0.518 | +0.108 | +0.124 |
| Q19 | 0.669 | 0.541 | 0.553 | +0.128 | +0.115 |
| Q20 | 0.506 | 0.535 | 0.384 | -0.030 | +0.122 |

## Hardest queries for the best configuration (E5 correct (passage:/query:))

Candidates for the Part 6 failure cases: right chunk exists but is ranked low or missing.

| Query | First relevant rank | Top-1 returned | Query text |
|---|---:|---|---|
| Q17 | 2 | Spectral-Dimension_Obstructions_for_Operators_with_Superlinear_Counting_Laws.pdf#49 | What spectral dimension value is proved? |
| Q09 | 2 | Hierarchical_navigable_small_world.pdf#29 | How does HNSW search vector data? |
| Q05 | 2 | Cloud_computing.pdf#129 | What is cloud computing? |
| Q20 | 1 | Test_for_parameter_change_in_the_presence_of_outliers-_the_density_power_divergence_based_approach.pdf#19 | What robust parameter change test do the authors propose here? |
| Q19 | 1 | Test_for_parameter_change_in_the_presence_of_outliers-_the_density_power_divergence_based_approach.pdf#2 | Why use Basu's density power divergence? |
| Q18 | 1 | Spectral-Dimension_Obstructions_for_Operators_with_Superlinear_Counting_Laws.pdf#179 | What is the spectral dimension ds for these kernels? |
