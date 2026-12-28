"""Ranking metrics over relevance grades in ranked order.

Every single-query function takes ``relevances``: the relevance grade
of each returned item, in the order the system ranked them (best
first). Grades are non-negative numbers -- 0/1 for binary relevance,
0..3 or similar for graded judgements. Functions that need a
relevant/not-relevant split (precision, recall, hit rate, average
precision, reciprocal rank) count an item as relevant when its grade
is at least ``threshold`` (default 1, so any positive grade on an
integer scale counts).

Two ways in:

* Already ranked: pass the grades in ranked order.
* Scores: :func:`relevances_by_score` and
  :func:`ranking_metrics_from_scores` order items by descending score
  first. Ties keep their original input order (stable sort). That is
  deterministic, but it is a convention: when scores tie, the metrics
  depend on the order tied items were supplied in, and no tie-averaged
  value is computed. Systems that break ties arbitrarily should be
  judged over several tie orders, not one.

Honest limits:

* A query with no relevant items scores 0.0 on NDCG, average
  precision, reciprocal rank and recall here (the scikit-learn NDCG
  convention), even though "undefined" is arguably truer. That drags
  multi-query means down, so :func:`ranking_summary` also reports
  relevant-only means and how many queries had no relevant item.
  Which mean to quote is a reporting decision; both are shown.
* ``precision_at_k`` divides by k even when fewer than k items were
  returned. Returning a short list is a choice the metric penalises,
  matching standard P@k practice.
* Recall and average precision divide by the total number of relevant
  items for the query. When ``relevances`` is a truncated list, pass
  ``total_relevant`` from the full judgement set; otherwise the total
  is counted from the list given, which flatters recall if relevant
  items were cut off before the list was handed over.
* DCG gain defaults to exponential (2**grade - 1), the graded-relevance
  convention that rewards putting a grade-3 item first far more than a
  grade-1 item. ``gain="linear"`` uses the grade itself and matches
  scikit-learn's ``dcg_score`` / ``ndcg_score``. State which gain a
  reported NDCG used; the two are not comparable.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "dcg_at_k",
    "ideal_dcg_at_k",
    "ndcg_at_k",
    "precision_at_k",
    "recall_at_k",
    "hit_at_k",
    "average_precision",
    "reciprocal_rank",
    "mean_average_precision",
    "mean_reciprocal_rank",
    "mean_ndcg_at_k",
    "mean_precision_at_k",
    "mean_recall_at_k",
    "hit_rate_at_k",
    "order_by_score",
    "relevances_by_score",
    "ranking_metrics_from_scores",
    "ranking_summary",
]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _as_relevances(relevances, name="relevances"):
    if isinstance(relevances, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of grades, not a string")
    arr = np.asarray(relevances)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if len(arr) == 0:
        raise ValueError(f"{name} must not be empty")
    if arr.dtype.kind == "b":
        arr = arr.astype(float)  # True/False is binary relevance
    elif arr.dtype.kind in "iuf":
        arr = arr.astype(float)
    else:
        raise ValueError(f"{name} must contain numeric relevance grades")
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError(f"{name} must contain only finite grades")
    if (arr < 0).any():
        raise ValueError(f"{name} grades must be non-negative")
    return arr


def _validate_k(k, name="k"):
    if k is None:
        return None
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"{name} must be a positive int or None")
    if k < 1:
        raise ValueError(f"{name} must be at least 1")
    return int(k)


def _validate_threshold(threshold):
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("threshold must be a positive number")
    threshold = float(threshold)
    if not math.isfinite(threshold) or threshold <= 0:
        raise ValueError(
            "threshold must be positive; a threshold of 0 would count "
            "grade-0 (non-relevant) items as relevant"
        )
    return threshold


def _validate_gain(gain):
    if gain not in ("exponential", "linear"):
        raise ValueError('gain must be "exponential" or "linear"')
    return gain


def _validate_total_relevant(total_relevant, observed_relevant):
    if total_relevant is None:
        return observed_relevant
    if isinstance(total_relevant, bool) or not isinstance(
        total_relevant, (int, np.integer)
    ):
        raise ValueError("total_relevant must be a non-negative int or None")
    total_relevant = int(total_relevant)
    if total_relevant < 0:
        raise ValueError("total_relevant must be non-negative")
    if total_relevant < observed_relevant:
        raise ValueError(
            f"total_relevant={total_relevant} is less than the "
            f"{observed_relevant} relevant items in the list given"
        )
    return total_relevant


def _as_queries(queries):
    """Validate a multi-query input: a non-empty iterable of grade lists."""
    if isinstance(queries, (str, bytes)):
        raise ValueError("queries must be an iterable of relevance lists")
    try:
        query_list = list(queries)
    except TypeError:
        raise ValueError(
            "queries must be an iterable of relevance lists"
        ) from None
    if not query_list:
        raise ValueError("queries must not be empty")
    return [
        _as_relevances(q, name=f"queries[{i}]")
        for i, q in enumerate(query_list)
    ]


def _cut(arr, k):
    return arr if k is None else arr[:k]


# ---------------------------------------------------------------------------
# DCG / NDCG (graded)
# ---------------------------------------------------------------------------

def _dcg(grades, gain):
    if gain == "exponential":
        gains = np.power(2.0, grades) - 1.0
    else:
        gains = grades
    ranks = np.arange(1, len(grades) + 1, dtype=float)
    discounts = np.log2(ranks + 1.0)
    return float(np.sum(gains / discounts))


def dcg_at_k(relevances, k=None, gain="exponential"):
    """Discounted cumulative gain of the top k, grades in ranked order.

    DCG = sum over ranks i=1..k of gain(grade_i) / log2(i + 1), with
    gain exponential (2**grade - 1, default) or linear (the grade).
    ``k=None`` uses the whole list; k beyond the list length simply
    uses what is there.
    """
    grades = _as_relevances(relevances)
    k = _validate_k(k)
    gain = _validate_gain(gain)
    return _dcg(_cut(grades, k), gain)


def ideal_dcg_at_k(relevances, k=None, gain="exponential"):
    """DCG of the best possible ordering (grades sorted descending).

    Note the ideal is computed from the grades in the list given. If
    the list is a truncated result set and better items exist outside
    it, the true ideal is higher and NDCG computed against this ideal
    is flattered; pass the full judgement grades when that matters.
    """
    grades = _as_relevances(relevances)
    k = _validate_k(k)
    gain = _validate_gain(gain)
    ideal = np.sort(grades)[::-1]
    return _dcg(_cut(ideal, k), gain)


def ndcg_at_k(relevances, k=None, gain="exponential"):
    """Normalised DCG: DCG@k over ideal DCG@k, in [0, 1].

    1.0 means the top k is in ideal grade order. A list with no
    positive grades has ideal DCG 0 and returns 0.0 by convention
    (see the module docstring); it does not mean the ranking was bad,
    it means there was nothing to rank.
    """
    grades = _as_relevances(relevances)
    k = _validate_k(k)
    gain = _validate_gain(gain)
    ideal = _dcg(_cut(np.sort(grades)[::-1], k), gain)
    if ideal == 0.0:
        return 0.0
    return _dcg(_cut(grades, k), gain) / ideal


# ---------------------------------------------------------------------------
# Binary-relevance metrics at k (thresholded grades)
# ---------------------------------------------------------------------------

def precision_at_k(relevances, k, threshold=1):
    """Share of the top k that is relevant (grade >= threshold).

    Divides by k even if the list is shorter than k, so short lists
    are penalised rather than flattered.
    """
    grades = _as_relevances(relevances)
    k = _validate_k(k)
    if k is None:
        raise ValueError("precision_at_k requires an explicit k")
    threshold = _validate_threshold(threshold)
    hits = int(np.sum(_cut(grades, k) >= threshold))
    return hits / k


def recall_at_k(relevances, k, threshold=1, total_relevant=None):
    """Share of all relevant items found in the top k.

    ``total_relevant`` defaults to the relevant count in the full list
    given; pass it explicitly when the list is truncated. Returns 0.0
    when there are no relevant items at all.
    """
    grades = _as_relevances(relevances)
    k = _validate_k(k)
    if k is None:
        raise ValueError("recall_at_k requires an explicit k")
    threshold = _validate_threshold(threshold)
    observed = int(np.sum(grades >= threshold))
    total = _validate_total_relevant(total_relevant, observed)
    if total == 0:
        return 0.0
    hits = int(np.sum(_cut(grades, k) >= threshold))
    return hits / total


def hit_at_k(relevances, k, threshold=1):
    """1.0 if any of the top k is relevant, else 0.0 (single query)."""
    grades = _as_relevances(relevances)
    k = _validate_k(k)
    if k is None:
        raise ValueError("hit_at_k requires an explicit k")
    threshold = _validate_threshold(threshold)
    return 1.0 if np.any(_cut(grades, k) >= threshold) else 0.0


def average_precision(relevances, k=None, threshold=1, total_relevant=None):
    """Average precision: mean of precision@i over relevant ranks i.

    With ``k`` set this is AP@k: only relevant items inside the top k
    contribute, but the denominator is still the total relevant count,
    so relevant items below the cut (or never returned) cost score.
    Returns 0.0 when there are no relevant items.
    """
    grades = _as_relevances(relevances)
    k = _validate_k(k)
    threshold = _validate_threshold(threshold)
    observed = int(np.sum(grades >= threshold))
    total = _validate_total_relevant(total_relevant, observed)
    if total == 0:
        return 0.0
    relevant = (_cut(grades, k) >= threshold).astype(float)
    if relevant.sum() == 0:
        return 0.0
    precisions = np.cumsum(relevant) / np.arange(1, len(relevant) + 1)
    return float(np.sum(precisions * relevant) / total)


def reciprocal_rank(relevances, k=None, threshold=1):
    """1 / rank of the first relevant item, or 0.0 if none in the top k."""
    grades = _as_relevances(relevances)
    k = _validate_k(k)
    threshold = _validate_threshold(threshold)
    hits = np.flatnonzero(_cut(grades, k) >= threshold)
    if len(hits) == 0:
        return 0.0
    return 1.0 / float(hits[0] + 1)


# ---------------------------------------------------------------------------
# Multi-query means
# ---------------------------------------------------------------------------

def mean_average_precision(queries, k=None, threshold=1):
    """MAP: mean average precision over queries (0 for no-relevant ones)."""
    query_list = _as_queries(queries)
    return float(np.mean([
        average_precision(q, k=k, threshold=threshold) for q in query_list
    ]))


def mean_reciprocal_rank(queries, k=None, threshold=1):
    """MRR: mean reciprocal rank over queries."""
    query_list = _as_queries(queries)
    return float(np.mean([
        reciprocal_rank(q, k=k, threshold=threshold) for q in query_list
    ]))


def mean_ndcg_at_k(queries, k=None, gain="exponential"):
    """Mean NDCG@k over queries (no-positive-grade queries count 0)."""
    query_list = _as_queries(queries)
    return float(np.mean([
        ndcg_at_k(q, k=k, gain=gain) for q in query_list
    ]))


def mean_precision_at_k(queries, k, threshold=1):
    """Mean precision@k over queries."""
    query_list = _as_queries(queries)
    return float(np.mean([
        precision_at_k(q, k, threshold=threshold) for q in query_list
    ]))


def mean_recall_at_k(queries, k, threshold=1):
    """Mean recall@k over queries (no-relevant queries count 0)."""
    query_list = _as_queries(queries)
    return float(np.mean([
        recall_at_k(q, k, threshold=threshold) for q in query_list
    ]))


def hit_rate_at_k(queries, k, threshold=1):
    """Share of queries with at least one relevant item in the top k."""
    query_list = _as_queries(queries)
    return float(np.mean([
        hit_at_k(q, k, threshold=threshold) for q in query_list
    ]))


# ---------------------------------------------------------------------------
# Score-based ordering
# ---------------------------------------------------------------------------

def order_by_score(scores):
    """Indices that sort items by descending score, ties in input order.

    The stable tie-break makes the result deterministic for a given
    input order; it does not make tied scores distinguishable. See the
    module docstring on tie sensitivity.
    """
    if isinstance(scores, (str, bytes)):
        raise ValueError("scores must be a sequence of numbers, not a string")
    arr = np.asarray(scores)
    if arr.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {arr.shape}")
    if len(arr) == 0:
        raise ValueError("scores must not be empty")
    if arr.dtype.kind not in "iuf":
        raise ValueError("scores must be numeric")
    arr = arr.astype(float)
    if np.isnan(arr).any() or np.isinf(arr).any():
        raise ValueError("scores must contain only finite values")
    # Stable argsort of the negation: descending score, input order on ties.
    return np.argsort(-arr, kind="stable").tolist()


def relevances_by_score(scores, relevances):
    """Relevance grades reordered into ranked order by descending score."""
    grades = _as_relevances(relevances)
    order = order_by_score(scores)
    if len(order) != len(grades):
        raise ValueError("scores and relevances must have the same length")
    return grades[order].tolist()


def ranking_metrics_from_scores(
    scores, relevances, ks=(5, 10), threshold=1, gain="exponential"
):
    """Single-query metrics for items given by score and grade.

    Items are ranked by descending score (stable on ties), then the
    same metrics as :func:`ranking_summary` are computed for this one
    query. The ranked grades are included so the ordering behind the
    numbers can be inspected.
    """
    ranked = relevances_by_score(scores, relevances)
    summary = ranking_summary([ranked], ks=ks, threshold=threshold, gain=gain)
    summary["ranked_relevances"] = ranked
    return summary


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def _validate_ks(ks):
    if isinstance(ks, (int, np.integer)) and not isinstance(ks, bool):
        ks = (ks,)
    try:
        ks = tuple(ks)
    except TypeError:
        raise ValueError("ks must be an int or an iterable of ints") from None
    if not ks:
        raise ValueError("ks must not be empty")
    validated = [_validate_k(k, name="each k in ks") for k in ks]
    if any(k is None for k in validated):
        raise ValueError("each k in ks must be a positive int")
    # Deduplicate, keep ascending order for a stable report shape.
    return sorted(set(validated))


def ranking_summary(queries, ks=(5, 10), threshold=1, gain="exponential"):
    """One-call ranking report over a set of queries.

    ``queries`` is an iterable of relevance-grade lists, each already
    in ranked order. For every k in ``ks``: mean NDCG, precision,
    recall and hit rate. Plus MAP and MRR over the full lists. Each
    mean is reported twice where the distinction matters: over all
    queries (no-relevant queries scoring 0) and over only the queries
    that have at least one relevant item (``*_relevant_only``, None
    when no query qualifies), with the counts behind both.
    """
    query_list = _as_queries(queries)
    ks = _validate_ks(ks)
    threshold = _validate_threshold(threshold)
    gain = _validate_gain(gain)

    has_relevant = [bool(np.any(q >= threshold)) for q in query_list]
    n_relevant = int(sum(has_relevant))

    def mean_over(values, mask=None):
        if mask is None:
            return float(np.mean(values))
        selected = [v for v, keep in zip(values, mask) if keep]
        return float(np.mean(selected)) if selected else None

    aps = [average_precision(q, threshold=threshold) for q in query_list]
    rrs = [reciprocal_rank(q, threshold=threshold) for q in query_list]
    summary = {
        "n_queries": len(query_list),
        "queries_with_relevant": n_relevant,
        "queries_without_relevant": len(query_list) - n_relevant,
        "threshold": threshold,
        "gain": gain,
        "map": mean_over(aps),
        "map_relevant_only": mean_over(aps, has_relevant),
        "mrr": mean_over(rrs),
        "mrr_relevant_only": mean_over(rrs, has_relevant),
        "at_k": {},
    }
    for k in ks:
        ndcgs = [ndcg_at_k(q, k=k, gain=gain) for q in query_list]
        summary["at_k"][k] = {
            "ndcg": mean_over(ndcgs),
            "ndcg_relevant_only": mean_over(ndcgs, has_relevant),
            "precision": mean_over([
                precision_at_k(q, k, threshold=threshold) for q in query_list
            ]),
            "recall": mean_over([
                recall_at_k(q, k, threshold=threshold) for q in query_list
            ]),
            "recall_relevant_only": mean_over(
                [recall_at_k(q, k, threshold=threshold) for q in query_list],
                has_relevant,
            ),
            "hit_rate": mean_over([
                hit_at_k(q, k, threshold=threshold) for q in query_list
            ]),
        }
    return summary
