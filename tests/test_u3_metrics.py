import math

from app.u3_metrics import first_relevant_rank, length_bucket, mrr_at_k, ndcg_at_k, parse_labels, recall_at_k

REL = {"a#1": 1, "b#2": 1}


def test_parse_labels():
    assert parse_labels("a.pdf#3:2; b.txt#1 ;c.pdf#7:0") == {"a.pdf#3": 2, "b.txt#1": 1}
    assert parse_labels("") == {}
    assert parse_labels("informe v2.pdf#10") == {"informe v2.pdf#10": 1}


def test_recall_at_k():
    assert recall_at_k(["x", "a#1", "y", "b#2"], REL, 2) == 0.5
    assert recall_at_k(["x", "a#1", "y", "b#2"], REL, 5) == 1.0
    assert recall_at_k(["x"], {}, 5) == 0.0


def test_mrr_at_k():
    assert mrr_at_k(["x", "y", "b#2"], REL, 10) == 1 / 3
    assert mrr_at_k(["x", "y", "b#2"], REL, 2) == 0.0


def test_ndcg_perfect_and_degraded():
    assert ndcg_at_k(["a#1", "b#2", "x"], REL, 10) == 1.0
    worse = ndcg_at_k(["x", "a#1", "b#2"], REL, 10)
    assert 0 < worse < 1
    expected = (1 / math.log2(3) + 1 / math.log2(4)) / (1 / math.log2(2) + 1 / math.log2(3))
    assert abs(worse - expected) < 1e-9


def test_graded_ndcg_prefers_high_grade_first():
    rel = {"a#1": 2, "b#2": 1}
    assert ndcg_at_k(["a#1", "b#2"], rel, 10) > ndcg_at_k(["b#2", "a#1"], rel, 10)


def test_first_rank_and_bucket():
    assert first_relevant_rank(["x", "a#1"], REL) == 2 and first_relevant_rank(["x"], REL) is None
    assert length_bucket("plazo del contrato") == "short"
    assert length_bucket("¿Qué ocurre con los datos si el proceso falla a la mitad de la carga?") == "long"
