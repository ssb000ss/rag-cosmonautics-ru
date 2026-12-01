"""Retrieval metrics: Hit@k, Recall@k, Precision@k, NDCG@k, MAP, MRR + breakdown by question type.

Conventions
-----------
* Relevance is binary and defined on ids (documents or chunks; the caller decides, the
  functions only compare strings). For chunk-level retrieval map chunks to documents with
  :func:`to_doc_ranking` first.
* Negative questions have an empty relevant set. Recall/NDCG/MAP/MRR are undefined for them,
  so :func:`evaluate_run` excludes them from the retrieval means (NaN) and reports the count in
  ``n``. How a system abstains on negatives is measured separately (see
  :func:`abstention_metrics`).
* ``precision_at_k`` divides by ``k`` even when fewer than ``k`` items were returned.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence

DEFAULT_KS: tuple[int, ...] = (1, 5, 10)

Ranking = Sequence[str]
Relevant = Iterable[str]


def to_doc_ranking(chunk_ids: Ranking, chunk_to_doc: Mapping[str, str]) -> list[str]:
    """Map a chunk ranking to a document ranking, keeping the first occurrence of each doc."""
    seen: set[str] = set()
    out: list[str] = []
    for cid in chunk_ids:
        doc = chunk_to_doc[cid]
        if doc not in seen:
            seen.add(doc)
            out.append(doc)
    return out


def _check_k(k: int) -> None:
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")


def hit_at_k(ranked: Ranking, relevant: Relevant, k: int) -> float:
    _check_k(k)
    rel = set(relevant)
    return float(any(r in rel for r in ranked[:k]))


def recall_at_k(ranked: Ranking, relevant: Relevant, k: int) -> float:
    _check_k(k)
    rel = set(relevant)
    if not rel:
        return math.nan
    found = len(rel & set(ranked[:k]))
    return found / len(rel)


def precision_at_k(ranked: Ranking, relevant: Relevant, k: int) -> float:
    _check_k(k)
    rel = set(relevant)
    if not rel:
        return math.nan
    hits = sum(1 for r in ranked[:k] if r in rel)
    return hits / k


def ndcg_at_k(ranked: Ranking, relevant: Relevant, k: int) -> float:
    """NDCG@k with binary gains and log2 discount."""
    _check_k(k)
    rel = set(relevant)
    if not rel:
        return math.nan
    dcg = sum(1.0 / math.log2(i + 2) for i, r in enumerate(ranked[:k]) if r in rel)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(rel), k)))
    return dcg / ideal


def average_precision(ranked: Ranking, relevant: Relevant, k: int | None = None) -> float:
    """AP over the (optionally truncated) ranking; normalised by the number of relevant items."""
    rel = set(relevant)
    if not rel:
        return math.nan
    top = ranked if k is None else ranked[:k]
    hits = 0
    total = 0.0
    for i, r in enumerate(top, start=1):
        if r in rel:
            hits += 1
            total += hits / i
    return total / len(rel)


def reciprocal_rank(ranked: Ranking, relevant: Relevant, k: int | None = None) -> float:
    rel = set(relevant)
    if not rel:
        return math.nan
    top = ranked if k is None else ranked[:k]
    for i, r in enumerate(top, start=1):
        if r in rel:
            return 1.0 / i
    return 0.0


def query_metrics(
    ranked: Ranking, relevant: Relevant, ks: Sequence[int] = DEFAULT_KS
) -> dict[str, float]:
    """All metrics for a single query."""
    rel = set(relevant)
    out: dict[str, float] = {}
    for k in ks:
        out[f"hit@{k}"] = hit_at_k(ranked, rel, k) if rel else math.nan
        out[f"recall@{k}"] = recall_at_k(ranked, rel, k)
        out[f"precision@{k}"] = precision_at_k(ranked, rel, k)
        out[f"ndcg@{k}"] = ndcg_at_k(ranked, rel, k)
    out["map"] = average_precision(ranked, rel)
    out["mrr"] = reciprocal_rank(ranked, rel)
    return out


def _nanmean(values: Sequence[float]) -> float:
    vals = [v for v in values if not math.isnan(v)]
    return sum(vals) / len(vals) if vals else math.nan


def aggregate(per_query: Sequence[Mapping[str, float]]) -> dict[str, float]:
    """Mean of each metric over queries, ignoring NaN (negative queries)."""
    if not per_query:
        return {}
    keys = per_query[0].keys()
    return {key: _nanmean([q[key] for q in per_query]) for key in keys}


def evaluate_run(
    run: Mapping[str, Ranking],
    qrels: Mapping[str, Relevant],
    qtypes: Mapping[str, str] | None = None,
    ks: Sequence[int] = DEFAULT_KS,
    qids: Iterable[str] | None = None,
) -> dict[str, dict]:
    """Evaluate a run (query id -> ranked ids).

    Returns ``{"overall": {...}, "by_type": {type: {...}}, "n": {...}}``. Queries missing from
    ``run`` are scored as empty rankings (a system that returned nothing), not skipped.
    """
    ids = list(qids) if qids is not None else list(qrels)
    per_query = {qid: query_metrics(run.get(qid, []), qrels[qid], ks) for qid in ids}
    result: dict[str, dict] = {
        "overall": aggregate(list(per_query.values())),
        "by_type": {},
        "n": {"queries": len(ids)},
    }
    if qtypes is not None:
        types = sorted({qtypes[q] for q in ids})
        for t in types:
            members = [per_query[q] for q in ids if qtypes[q] == t]
            result["by_type"][t] = aggregate(members)
            result["n"][t] = len(members)
    return result


def abstention_metrics(
    abstained: Mapping[str, bool],
    qtypes: Mapping[str, str],
    negative_type: str = "negative",
    qids: Iterable[str] | None = None,
) -> dict[str, float]:
    """How well a system says "no answer" on negative questions and answers on the rest.

    ``abstained[qid]`` is True when the system declined to answer. Reports the share of negative
    questions correctly declined (``neg_recall``), the share of answerable questions wrongly
    declined (``false_abstain_rate``) and the precision of the abstain decision.
    """
    ids = list(qids) if qids is not None else list(abstained)
    neg = [q for q in ids if qtypes[q] == negative_type]
    pos = [q for q in ids if qtypes[q] != negative_type]
    tp = sum(abstained[q] for q in neg)
    fp = sum(abstained[q] for q in pos)
    return {
        "neg_recall": tp / len(neg) if neg else math.nan,
        "false_abstain_rate": fp / len(pos) if pos else math.nan,
        "abstain_precision": tp / (tp + fp) if (tp + fp) else math.nan,
        "n_negative": float(len(neg)),
        "n_answerable": float(len(pos)),
    }


MetricFn = Callable[[Ranking, Relevant, int], float]
