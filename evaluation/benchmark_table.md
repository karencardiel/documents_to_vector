# Benchmark results

20 labeled queries; metrics averaged over queries (macro).
Recall@5, MRR@10, nDCG@10 (graded gains 2^g-1).

## Overall (the one table)

| Configuration | all (n=20) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|
| U2T02 SimCSE (own) | 0.283 | 0.312 | 0.339 |
| Multilingual MiniLM (symmetric) | 0.424 | 0.443 | 0.458 |
| E5 correct (passage:/query:) | 0.391 | 0.380 | 0.424 |
| E5 WRONG: no prefixes | 0.378 | 0.343 | 0.392 |
| E5 WRONG: swapped prefixes | 0.324 | 0.405 | 0.439 |

## By query language

| Configuration | en (n=12) R@5 | MRR@10 | nDCG@10 | es (n=8) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| U2T02 SimCSE (own) | 0.250 | 0.295 | 0.342 | 0.333 | 0.338 | 0.334 |
| Multilingual MiniLM (symmetric) | 0.291 | 0.336 | 0.377 | 0.625 | 0.604 | 0.580 |
| E5 correct (passage:/query:) | 0.235 | 0.321 | 0.347 | 0.625 | 0.469 | 0.539 |
| E5 WRONG: no prefixes | 0.353 | 0.317 | 0.337 | 0.417 | 0.384 | 0.475 |
| E5 WRONG: swapped prefixes | 0.248 | 0.375 | 0.391 | 0.438 | 0.450 | 0.509 |

## By query length (short <= 6 words)

| Configuration | long (n=10) R@5 | MRR@10 | nDCG@10 | short (n=10) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| U2T02 SimCSE (own) | 0.167 | 0.197 | 0.254 | 0.400 | 0.427 | 0.423 |
| Multilingual MiniLM (symmetric) | 0.367 | 0.360 | 0.386 | 0.482 | 0.526 | 0.531 |
| E5 correct (passage:/query:) | 0.333 | 0.346 | 0.417 | 0.449 | 0.414 | 0.430 |
| E5 WRONG: no prefixes | 0.467 | 0.352 | 0.407 | 0.290 | 0.334 | 0.377 |
| E5 WRONG: swapped prefixes | 0.400 | 0.367 | 0.426 | 0.247 | 0.443 | 0.451 |

## By query type

| Configuration | factual (n=10) R@5 | MRR@10 | nDCG@10 | paraphrase (n=10) R@5 | MRR@10 | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| U2T02 SimCSE (own) | 0.400 | 0.427 | 0.423 | 0.167 | 0.197 | 0.254 |
| Multilingual MiniLM (symmetric) | 0.482 | 0.526 | 0.531 | 0.367 | 0.360 | 0.386 |
| E5 correct (passage:/query:) | 0.449 | 0.414 | 0.430 | 0.333 | 0.346 | 0.417 |
| E5 WRONG: no prefixes | 0.290 | 0.334 | 0.377 | 0.467 | 0.352 | 0.407 |
| E5 WRONG: swapped prefixes | 0.247 | 0.443 | 0.451 | 0.400 | 0.367 | 0.426 |

## Cost of the wrong E5 configurations, per query (nDCG@10 correct minus wrong)

| Query | E5 correct | no prefix | swapped | cost no-prefix | cost swapped |
|---|---:|---:|---:|---:|---:|
| Q01 | 0.386 | 0.426 | 0.694 | -0.040 | -0.308 |
| Q02 | 0.315 | 0.387 | 0.000 | -0.071 | +0.315 |
| Q03 | 0.301 | 0.000 | 0.000 | +0.301 | +0.301 |
| Q04 | 0.431 | 0.387 | 0.356 | +0.044 | +0.074 |
| Q05 | 0.000 | 0.094 | 0.381 | -0.094 | -0.381 |
| Q06 | 0.803 | 0.847 | 0.973 | -0.045 | -0.170 |
| Q07 | 0.492 | 0.510 | 0.649 | -0.018 | -0.157 |
| Q08 | 0.301 | 0.000 | 0.500 | +0.301 | -0.199 |
| Q09 | 0.830 | 0.726 | 0.847 | +0.104 | -0.017 |
| Q10 | 0.356 | 0.356 | 0.356 | +0.000 | +0.000 |
| Q11 | 0.877 | 1.000 | 0.832 | -0.123 | +0.046 |
| Q12 | 0.301 | 0.315 | 0.000 | -0.014 | +0.301 |
| Q13 | 0.500 | 0.301 | 0.315 | +0.199 | +0.185 |
| Q14 | 0.387 | 0.500 | 0.631 | -0.113 | -0.244 |
| Q15 | 0.631 | 0.356 | 0.333 | +0.275 | +0.298 |
| Q16 | 0.820 | 0.820 | 0.812 | +0.000 | +0.007 |
| Q17 | 0.281 | 0.357 | 0.458 | -0.076 | -0.177 |
| Q18 | 0.458 | 0.458 | 0.632 | +0.000 | -0.174 |
| Q19 | 0.000 | 0.000 | 0.000 | +0.000 | +0.000 |
| Q20 | 0.000 | 0.000 | 0.000 | +0.000 | +0.000 |

## Hardest queries for the best configuration (Multilingual MiniLM (symmetric))

Candidates for the Part 6 failure cases: right chunk exists but is ranked low or missing.

| Query | First relevant rank | Top-1 returned | Query text |
|---|---:|---|---|
| Q20 | not in top 10 | Test_for_parameter_change_in_the_presence_of_outliers-_the_density_power_divergence_based_approach.pdf#19 | we propose a robust test for parameter change using a divergence based method |
| Q15 | not in top 10 | Cromosoma__computacio_n_evolutiva_.pdf#37 | psiconautas ya que viajan |
| Q12 | not in top 10 | Inteligencia_artificial.pdf#10 | ¿Qué tareas sintetiza y automatiza la inteligencia artificial según el texto? |
| Q02 | not in top 10 | Algorithms_for_constrained_optimal_transport.pdf#10 | What is the process of optimally adapting source data for a target domain? |
| Q18 | 8 | Spectral-Dimension_Obstructions_for_Operators_with_Superlinear_Counting_Laws.pdf#43 | What is the spectral dimension ds for these kernels? |
| Q19 | 7 | Test_for_parameter_change_in_the_presence_of_outliers-_the_density_power_divergence_based_approach.pdf#390 | density power divergence introduced by Basu |
