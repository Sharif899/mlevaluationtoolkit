"""Tests for ranking metrics: hand values and scikit-learn cross-checks."""

import math

import numpy as np
import pytest
from sklearn.metrics import dcg_score, ndcg_score

from ml_evaluation_toolkit import ranking

rng = np.random.default_rng(3)
GRADES = rng.integers(0, 4, size=40)  # graded relevance 0..3, ranked order


# ---------------------------------------------------------------------------
# DCG / NDCG
# ---------------------------------------------------------------------------

def test_dcg_known_values_both_gains():
    # Exponential gains 7, 0, 1 discounted by log2(2), log2(3), log2(4).
    assert ranking.dcg_at_k([3, 0, 1]) == pytest.approx(7.0 + 1.0 / 2.0)
    # Linear gains 3, 0, 1.
    assert ranking.dcg_at_k([3, 0, 1], gain="linear") == pytest.approx(3.5)
    assert ranking.dcg_at_k([3, 0, 1], k=1) == pytest.approx(7.0)
    assert ranking.dcg_at_k([0, 0, 0]) == pytest.approx(0.0)


def test_dcg_linear_matches_sklearn():
    # Scores strictly descending, so sklearn ranks in the order given.
    scores = -np.arange(len(GRADES), dtype=float)
    for k in (1, 5, 10, None):
        expected = dcg_score([GRADES], [scores], k=k)
        assert ranking.dcg_at_k(GRADES, k=k, gain="linear") == pytest.approx(
            expected
        )


def test_ndcg_linear_matches_sklearn():
    scores = -np.arange(len(GRADES), dtype=float)
    for k in (1, 5, 10, None):
        expected = ndcg_score([GRADES], [scores], k=k)
        assert ranking.ndcg_at_k(GRADES, k=k, gain="linear") == pytest.approx(
            expected
        )


def test_ndcg_perfect_and_reversed():
    grades = [3, 2, 3, 0, 1, 2]
    ideal_order = sorted(grades, reverse=True)
    assert ranking.ndcg_at_k(ideal_order) == pytest.approx(1.0)
    assert ranking.ndcg_at_k(ideal_order, gain="linear") == pytest.approx(1.0)
    reversed_order = sorted(grades)
    assert ranking.ndcg_at_k(reversed_order) < ranking.ndcg_at_k(grades) < 1.0
    assert ranking.ideal_dcg_at_k(grades) == pytest.approx(
        ranking.dcg_at_k(ideal_order)
    )


def test_ndcg_no_positive_grades_is_zero_by_convention():
    assert ranking.ndcg_at_k([0, 0, 0]) == 0.0
    assert ranking.ndcg_at_k([0, 0, 0], gain="linear") == 0.0


def test_ndcg_exponential_rewards_top_grade_more():
    # Swapping a grade 3 and a grade 1 at the top costs more under
    # exponential gain than under linear gain.
    good = [3, 1, 0, 0]
    bad = [1, 3, 0, 0]
    exp_drop = ranking.ndcg_at_k(good) - ranking.ndcg_at_k(bad)
    lin_drop = ranking.ndcg_at_k(good, gain="linear") - ranking.ndcg_at_k(
        bad, gain="linear"
    )
    assert exp_drop > lin_drop > 0


# ---------------------------------------------------------------------------
# Precision / recall / hit at k
# ---------------------------------------------------------------------------

def test_precision_at_k_known_values():
    grades = [1, 0, 1, 0, 1]
    assert ranking.precision_at_k(grades, 1) == pytest.approx(1.0)
    assert ranking.precision_at_k(grades, 2) == pytest.approx(0.5)
    assert ranking.precision_at_k(grades, 5) == pytest.approx(3 / 5)


def test_precision_at_k_short_list_divides_by_k():
    assert ranking.precision_at_k([1], 5) == pytest.approx(0.2)
    assert ranking.precision_at_k([1, 1], 5) == pytest.approx(0.4)


def test_recall_at_k_known_values_and_total_override():
    grades = [1, 0, 1, 0, 1]
    assert ranking.recall_at_k(grades, 1) == pytest.approx(1 / 3)
    assert ranking.recall_at_k(grades, 5) == pytest.approx(1.0)
    # Truncated list: 10 relevant exist in the full judgement set.
    assert ranking.recall_at_k(grades, 5, total_relevant=10) == pytest.approx(0.3)
    assert ranking.recall_at_k([0, 0], 2) == 0.0


def test_hit_at_k():
    assert ranking.hit_at_k([0, 0, 1], 2) == 0.0
    assert ranking.hit_at_k([0, 0, 1], 3) == 1.0
    assert ranking.hit_at_k([2, 0], 1) == 1.0


def test_threshold_defines_relevance_for_graded():
    grades = [2, 1, 0, 3]
    # Default threshold 1: three relevant.
    assert ranking.precision_at_k(grades, 4) == pytest.approx(3 / 4)
    # Threshold 2: only grades 2 and 3 count.
    assert ranking.precision_at_k(grades, 4, threshold=2) == pytest.approx(0.5)
    assert ranking.recall_at_k(grades, 1, threshold=2) == pytest.approx(0.5)
    assert ranking.hit_at_k([1, 1], 2, threshold=2) == 0.0


# ---------------------------------------------------------------------------
# Average precision and reciprocal rank
# ---------------------------------------------------------------------------

def test_average_precision_known_value():
    # Hits at ranks 1, 3, 5 with precisions 1, 2/3, 3/5; 3 relevant.
    expected = (1.0 + 2 / 3 + 3 / 5) / 3
    assert ranking.average_precision([1, 0, 1, 0, 1]) == pytest.approx(expected)
    assert ranking.average_precision([1, 1, 1]) == pytest.approx(1.0)
    assert ranking.average_precision([0, 0, 1]) == pytest.approx(1 / 3)
    assert ranking.average_precision([0, 0, 0]) == 0.0


def test_average_precision_at_k_keeps_full_denominator():
    # AP@2 sees only the rank-1 hit but still divides by 3 relevant.
    assert ranking.average_precision([1, 0, 1, 0, 1], k=2) == pytest.approx(1 / 3)
    # Truncated list with external total.
    assert ranking.average_precision(
        [1, 1], total_relevant=4
    ) == pytest.approx(0.5)


def test_reciprocal_rank_known_values():
    assert ranking.reciprocal_rank([1, 0, 0]) == pytest.approx(1.0)
    assert ranking.reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)
    assert ranking.reciprocal_rank([0, 0, 0]) == 0.0
    assert ranking.reciprocal_rank([0, 0, 1], k=2) == 0.0


# ---------------------------------------------------------------------------
# Multi-query means and summary
# ---------------------------------------------------------------------------

QUERIES = [[1, 0, 1], [0, 1, 0], [1, 1, 1], [0, 0, 0]]


def test_mean_metrics_known_values():
    # APs: (1 + 2/3)/2, 1/2, 1, 0 -> mean over 4 queries.
    expected_map = ((1 + 2 / 3) / 2 + 0.5 + 1.0 + 0.0) / 4
    assert ranking.mean_average_precision(QUERIES) == pytest.approx(expected_map)
    # RRs: 1, 1/2, 1, 0.
    assert ranking.mean_reciprocal_rank(QUERIES) == pytest.approx(2.5 / 4)
    assert ranking.hit_rate_at_k(QUERIES, 1) == pytest.approx(0.5)
    assert ranking.mean_precision_at_k(QUERIES, 2) == pytest.approx(
        (0.5 + 0.5 + 1.0 + 0.0) / 4
    )
    assert ranking.mean_recall_at_k(QUERIES, 3) == pytest.approx(3 / 4)


def test_mean_ndcg_matches_single_query_mean():
    expected = float(np.mean([ranking.ndcg_at_k(q, k=2) for q in QUERIES]))
    assert ranking.mean_ndcg_at_k(QUERIES, k=2) == pytest.approx(expected)


def test_ranking_summary_relevant_only_means():
    summary = ranking.ranking_summary(QUERIES, ks=(1, 3))
    assert summary["n_queries"] == 4
    assert summary["queries_with_relevant"] == 3
    assert summary["queries_without_relevant"] == 1
    # Relevant-only MAP excludes the all-zero query instead of scoring it 0.
    assert summary["map_relevant_only"] == pytest.approx(
        summary["map"] * 4 / 3
    )
    assert summary["mrr_relevant_only"] == pytest.approx(2.5 / 3)
    assert set(summary["at_k"]) == {1, 3}
    assert summary["at_k"][1]["hit_rate"] == pytest.approx(0.5)
    assert summary["at_k"][3]["recall_relevant_only"] == pytest.approx(1.0)


def test_ranking_summary_no_relevant_queries():
    summary = ranking.ranking_summary([[0, 0], [0]], ks=(2,))
    assert summary["map"] == 0.0
    assert summary["map_relevant_only"] is None
    assert summary["at_k"][2]["ndcg_relevant_only"] is None


def test_ranking_summary_ks_deduplicated_and_sorted():
    summary = ranking.ranking_summary(QUERIES, ks=(10, 5, 10))
    assert list(summary["at_k"]) == [5, 10]


# ---------------------------------------------------------------------------
# Score-based ordering
# ---------------------------------------------------------------------------

def test_order_by_score_descending_stable_on_ties():
    assert ranking.order_by_score([0.1, 0.9, 0.5]) == [1, 2, 0]
    # Ties keep input order: deterministic, documented convention.
    assert ranking.order_by_score([0.5, 0.5, 0.5]) == [0, 1, 2]
    assert ranking.relevances_by_score([0.5, 0.9, 0.5], [1, 2, 3]) == [2, 1, 3]


def test_ranking_metrics_from_scores():
    result = ranking.ranking_metrics_from_scores(
        scores=[0.9, 0.1, 0.8], relevances=[1, 1, 0], ks=(2,)
    )
    assert result["ranked_relevances"] == [1.0, 0.0, 1.0]
    assert result["at_k"][2]["precision"] == pytest.approx(0.5)
    assert result["mrr"] == pytest.approx(1.0)


def test_score_ordering_agrees_with_presorted_grades():
    scores = rng.random(50)
    grades = rng.integers(0, 3, size=50)
    ranked = ranking.relevances_by_score(scores, grades)
    assert ranking.ndcg_at_k(ranked, k=10) == pytest.approx(
        ranking.ranking_metrics_from_scores(scores, grades, ks=(10,))["at_k"][10][
            "ndcg"
        ]
    )


def test_ranking_is_deterministic():
    first = ranking.ranking_summary(QUERIES, ks=(2, 3))
    second = ranking.ranking_summary(QUERIES, ks=(2, 3))
    assert first == second


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "grades", [[], [-1, 0], [np.nan, 1], [np.inf, 1], [[1, 0]], ["a"], "101"]
)
def test_relevance_validation(grades):
    with pytest.raises(ValueError):
        ranking.ndcg_at_k(grades)


@pytest.mark.parametrize("k", [0, -1, 1.5, True, "5"])
def test_k_validation(k):
    with pytest.raises(ValueError):
        ranking.dcg_at_k([1, 0], k=k)


def test_k_required_where_meaningless_without_it():
    with pytest.raises(ValueError):
        ranking.precision_at_k([1, 0], None)
    with pytest.raises(ValueError):
        ranking.recall_at_k([1, 0], None)
    with pytest.raises(ValueError):
        ranking.hit_at_k([1, 0], None)


@pytest.mark.parametrize("threshold", [0, -1, np.nan, "x"])
def test_threshold_validation(threshold):
    with pytest.raises(ValueError):
        ranking.precision_at_k([1, 0], 2, threshold=threshold)


def test_gain_and_total_relevant_validation():
    with pytest.raises(ValueError):
        ranking.dcg_at_k([1, 0], gain="quadratic")
    with pytest.raises(ValueError):
        ranking.recall_at_k([1, 1], 2, total_relevant=1)
    with pytest.raises(ValueError):
        ranking.average_precision([1, 0], total_relevant=-1)


def test_query_and_score_validation():
    with pytest.raises(ValueError):
        ranking.mean_average_precision([])
    with pytest.raises(ValueError):
        ranking.mean_average_precision([[1, 0], []])
    with pytest.raises(ValueError):
        ranking.order_by_score([])
    with pytest.raises(ValueError):
        ranking.order_by_score([0.1, np.nan])
    with pytest.raises(ValueError):
        ranking.relevances_by_score([0.1, 0.2], [1])
    with pytest.raises(ValueError):
        ranking.ranking_summary(QUERIES, ks=())
    with pytest.raises(ValueError):
        ranking.ranking_summary(QUERIES, ks=(0,))


def test_boolean_grades_are_binary_relevance():
    assert ranking.precision_at_k([True, False, True], 3) == pytest.approx(2 / 3)
    assert math.isfinite(ranking.ndcg_at_k([True, False]))
