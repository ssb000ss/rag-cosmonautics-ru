import math

import pytest

from rag import metrics as m


def test_hit_and_recall_basic():
    ranked = ["a", "b", "c", "d"]
    rel = {"c", "z"}
    assert m.hit_at_k(ranked, rel, 2) == 0.0
    assert m.hit_at_k(ranked, rel, 3) == 1.0
    assert m.recall_at_k(ranked, rel, 3) == 0.5
    assert m.recall_at_k(ranked, rel, 10) == 0.5


def test_precision_divides_by_k_even_if_short():
    assert m.precision_at_k(["a"], {"a"}, 5) == pytest.approx(0.2)
    assert m.precision_at_k(["a", "b"], {"a", "b"}, 2) == 1.0


def test_ndcg_perfect_and_worst():
    assert m.ndcg_at_k(["a", "b"], {"a", "b"}, 5) == pytest.approx(1.0)
    assert m.ndcg_at_k(["x", "y"], {"a"}, 5) == 0.0


def test_ndcg_value():
    # relevant at rank 2 only: dcg = 1/log2(3); ideal = 1
    assert m.ndcg_at_k(["x", "a"], {"a"}, 5) == pytest.approx(1 / math.log2(3))


def test_ndcg_ideal_capped_by_k():
    # 3 relevant, k=2, both slots relevant -> perfect
    assert m.ndcg_at_k(["a", "b"], {"a", "b", "c"}, 2) == pytest.approx(1.0)


def test_average_precision_and_mrr():
    ranked = ["x", "a", "y", "b"]
    rel = {"a", "b"}
    assert m.average_precision(ranked, rel) == pytest.approx((1 / 2 + 2 / 4) / 2)
    assert m.reciprocal_rank(ranked, rel) == pytest.approx(0.5)
    assert m.reciprocal_rank(["x"], rel) == 0.0


def test_empty_relevant_is_nan():
    for fn in (m.recall_at_k, m.precision_at_k, m.ndcg_at_k):
        assert math.isnan(fn(["a"], set(), 5))
    assert math.isnan(m.average_precision(["a"], set()))
    assert math.isnan(m.reciprocal_rank(["a"], set()))


def test_invalid_k():
    with pytest.raises(ValueError):
        m.hit_at_k(["a"], {"a"}, 0)


def test_to_doc_ranking_dedupes_in_order():
    mapping = {"c1": "d1", "c2": "d1", "c3": "d2"}
    assert m.to_doc_ranking(["c2", "c1", "c3"], mapping) == ["d1", "d2"]


def test_evaluate_run_by_type_and_negative_excluded():
    run = {"q1": ["a", "x"], "q2": ["x", "b"], "q3": ["x"]}
    qrels = {"q1": {"a"}, "q2": {"b"}, "q3": set()}
    qtypes = {"q1": "factual", "q2": "factual", "q3": "negative"}
    res = m.evaluate_run(run, qrels, qtypes, ks=(1, 2))
    assert res["n"] == {"queries": 3, "factual": 2, "negative": 1}
    assert res["overall"]["hit@1"] == pytest.approx(0.5)  # negative query ignored
    assert res["overall"]["mrr"] == pytest.approx(0.75)
    assert res["by_type"]["factual"]["recall@2"] == pytest.approx(1.0)
    assert math.isnan(res["by_type"]["negative"]["recall@2"])


def test_missing_query_scored_as_empty():
    res = m.evaluate_run({}, {"q": {"a"}}, ks=(5,))
    assert res["overall"]["recall@5"] == 0.0


def test_abstention_metrics():
    abstained = {"n1": True, "n2": False, "p1": False, "p2": True}
    qtypes = {"n1": "negative", "n2": "negative", "p1": "factual", "p2": "factual"}
    res = m.abstention_metrics(abstained, qtypes)
    assert res["neg_recall"] == 0.5
    assert res["false_abstain_rate"] == 0.5
    assert res["abstain_precision"] == 0.5
