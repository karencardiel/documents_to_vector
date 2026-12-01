"""Retrieval metrics used by the benchmark (pure Python, no dependencies).

`relevant` maps a chunk reference ("file.pdf#3") to a graded relevance (1 = relevant, 2 = highly relevant).
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence


def parse_labels(cell: str) -> dict[str, int]:
    """'a.pdf#3:2;b.txt#1' -> {'a.pdf#3': 2, 'b.txt#1': 1}. Grade defaults to 1."""
    out: dict[str, int] = {}
    for part in (cell or "").split(";"):
        part = part.strip()
        if not part:
            continue
        ref, _, grade = part.rpartition(":")
        if ref and grade.strip().isdigit() and "#" in ref:
            out[ref.strip()] = int(grade)
        else:
            out[part] = 1
    return {r: g for r, g in out.items() if g > 0}


def recall_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    return len(set(ranked[:k]) & set(relevant)) / len(relevant) if relevant else 0.0


def mrr_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    for i, ref in enumerate(ranked[:k]):
        if ref in relevant:
            return 1.0 / (i + 1)
    return 0.0


def _dcg(gains: Sequence[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 2) for i, g in enumerate(gains))


def ndcg_at_k(ranked: Sequence[str], relevant: Mapping[str, int], k: int) -> float:
    ideal = _dcg(sorted(relevant.values(), reverse=True)[:k])
    return _dcg([relevant.get(r, 0) for r in ranked[:k]]) / ideal if ideal else 0.0


def first_relevant_rank(ranked: Sequence[str], relevant: Mapping[str, int]):
    for i, ref in enumerate(ranked):
        if ref in relevant:
            return i + 1
    return None


def length_bucket(query: str, short_max_words: int = 6) -> str:
    return "short" if len(query.split()) <= short_max_words else "long"
