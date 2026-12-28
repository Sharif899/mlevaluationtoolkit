"""Tests for threshold choice, cross checked against scikit learn."""

import math

import numpy as np
import pytest
from sklearn.metrics import confusion_matrix, fbeta_score

from ml_evaluation_toolkit import threshold

Y_TRUE = [1, 1, 0, 0, 1, 0]
Y_SCORE = [0.9, 0.8, 0.7, 0.2, 0.4, 0.1]


def test_confusion_at_threshold_known_values():
    row = threshold.confusion_at_threshold(Y_TRUE, Y_SCORE, 0.4)
    assert (row["tp"], row["fp"], row["tn"], row["fn"]) == (3, 1, 2, 0)
    assert row["precision"] == pytest.approx(0.75)
    assert row["recall"] == pytest.approx(1.0)
    assert row["specificity"] == pytest.approx(2 / 3)
    assert row["lift"] == pytest.approx(1.5)


def test_score_equal_to_threshold_counts_positive():
    row = threshold.confusion_at_threshold([1, 0], [0.5, 0.5], 0.5)
    assert row["predicted_positive"] == 2


def test_infinity_threshold_flags_nothing_and_precision_undefined():
    row = threshold.confusion_at_threshold(Y_TRUE, Y_SCORE, math.inf)
    assert row["predicted_positive"] == 0
    assert row["precision"] is None
    assert row["lift"] is None
    assert row["recall"] == 0.0


def test_sweep_covers_distinct_scores_plus_infinity_ascending():
    rows = threshold.threshold_sweep(Y_TRUE, Y_SCORE)
    assert [row["threshold"] for row in rows] == [0.1, 0.2, 0.4, 0.7, 0.8, 0.9, math.inf]
    assert rows[0]["predicted_positive"] == 6
    assert rows[-1]["predicted_positive"] == 0


def test_sweep_matches_sklearn_confusion_at_every_row():
    rng = np.random.default_rng(2)
    y_true = rng.integers(0, 2, size=200)
    y_score = rng.random(200)
    for row in threshold.threshold_sweep(y_true, y_score):
        y_pred = (y_score >= row["threshold"]).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        assert (row["tp"], row["fp"], row["tn"], row["fn"]) == (tp, fp, tn, fn)


def test_sweep_with_tied_scores_flags_whole_tie_group():
    rows = threshold.threshold_sweep([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.1])
    assert [row["threshold"] for row in rows] == [0.1, 0.5, math.inf]
    tied = rows[1]
    assert tied["predicted_positive"] == 3
    assert (tied["tp"], tied["fp"]) == (2, 1)


def test_sweep_explicit_thresholds_deduplicated_and_sorted():
    rows = threshold.threshold_sweep(Y_TRUE, Y_SCORE, thresholds=[0.8, 0.3, 0.8])
    assert [row["threshold"] for row in rows] == [0.3, 0.8]


def test_best_threshold_cost_prefers_catching_positives_when_misses_cost_more():
    best = threshold.best_threshold_cost(Y_TRUE, Y_SCORE, cost_fp=1, cost_fn=5)
    assert best["threshold"] == pytest.approx(0.4)
    assert best["total_cost"] == pytest.approx(1.0)
    assert best["mean_cost"] == pytest.approx(1 / 6)


def test_best_threshold_cost_prefers_precision_when_false_alarms_cost_more():
    best = threshold.best_threshold_cost(Y_TRUE, Y_SCORE, cost_fp=5, cost_fn=1)
    assert best["threshold"] == pytest.approx(0.8)
    assert best["total_cost"] == pytest.approx(1.0)


def test_best_threshold_cost_can_charge_for_flagging():
    best = threshold.best_threshold_cost(
        Y_TRUE, Y_SCORE, cost_fp=0, cost_fn=1, cost_tp=10
    )
    assert best["threshold"] == math.inf
    assert best["total_cost"] == pytest.approx(3.0)


def test_best_threshold_youden_tie_goes_to_highest_threshold():
    best = threshold.best_threshold_youden(Y_TRUE, Y_SCORE)
    assert best["youden"] == pytest.approx(2 / 3)
    assert best["threshold"] == pytest.approx(0.8)


def test_best_threshold_fbeta_matches_sklearn_at_chosen_threshold():
    best = threshold.best_threshold_fbeta(Y_TRUE, Y_SCORE, beta=2.0)
    y_pred = (np.asarray(Y_SCORE) >= best["threshold"]).astype(int)
    assert best["fbeta"] == pytest.approx(
        fbeta_score(Y_TRUE, y_pred, beta=2.0, zero_division=0)
    )
    assert best["threshold"] == pytest.approx(0.4)


def test_fbeta_beta_shifts_the_choice():
    recall_first = threshold.best_threshold_fbeta(Y_TRUE, Y_SCORE, beta=5.0)
    precision_first = threshold.best_threshold_fbeta(Y_TRUE, Y_SCORE, beta=0.2)
    assert recall_first["recall"] >= precision_first["recall"]
    assert precision_first["precision"] >= recall_first["precision"]


def test_threshold_at_capacity_count():
    best = threshold.threshold_at_capacity(Y_TRUE, Y_SCORE, max_positives=2)
    assert best["threshold"] == pytest.approx(0.8)
    assert best["predicted_positive"] == 2
    assert best["unused_capacity"] == 0


def test_threshold_at_capacity_rate_and_zero():
    best = threshold.threshold_at_capacity(Y_TRUE, Y_SCORE, max_positive_rate=0.5)
    assert best["capacity"] == 3
    assert best["predicted_positive"] <= 3
    none = threshold.threshold_at_capacity(Y_TRUE, Y_SCORE, max_positives=0)
    assert none["threshold"] == math.inf
    assert none["predicted_positive"] == 0


def test_threshold_at_capacity_reports_tie_underuse():
    best = threshold.threshold_at_capacity(
        [1, 0, 1, 0], [0.9, 0.5, 0.5, 0.5], max_positives=3
    )
    assert best["predicted_positive"] == 1
    assert best["unused_capacity"] == 2


def test_top_k_selection_breaks_ties_by_row_order_and_reports_them():
    result = threshold.top_k_selection([0.5, 0.9, 0.5, 0.5, 0.1], 3)
    assert result["indices"] == [1, 0, 2]
    assert result["cutoff_score"] == pytest.approx(0.5)
    assert result["tied_unselected"] == 1


def test_cumulative_lift_known_values():
    rows = threshold.cumulative_lift(Y_TRUE, Y_SCORE, fractions=(0.5, 1.0))
    assert rows[0]["k"] == 3
    assert rows[0]["precision"] == pytest.approx(2 / 3)
    assert rows[0]["capture_rate"] == pytest.approx(2 / 3)
    assert rows[0]["lift"] == pytest.approx(4 / 3)
    assert rows[1]["lift"] == pytest.approx(1.0)
    assert rows[1]["capture_rate"] == pytest.approx(1.0)


def test_cumulative_lift_perfect_ranking():
    rows = threshold.cumulative_lift(
        [1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], fractions=(0.5,)
    )
    assert rows[0]["precision"] == 1.0
    assert rows[0]["lift"] == pytest.approx(2.0)


def test_single_class_inputs_have_undefined_rates_not_crashes():
    rows = threshold.threshold_sweep([1, 1], [0.9, 0.1])
    assert all(row["specificity"] is None for row in rows)
    assert all(row["youden"] is None for row in rows)
    with pytest.raises(ValueError):
        threshold.best_threshold_youden([1, 1], [0.9, 0.1])
    with pytest.raises(ValueError):
        threshold.best_threshold_fbeta([0, 0], [0.9, 0.1])
    with pytest.raises(ValueError):
        threshold.cumulative_lift([0, 0], [0.9, 0.1])


@pytest.mark.parametrize(
    "call",
    [
        lambda: threshold.threshold_sweep([0, 2], [0.1, 0.2]),
        lambda: threshold.threshold_sweep([0, 1], [0.1, 1.2]),
        lambda: threshold.threshold_sweep([0, 1], [0.1, float("nan")]),
        lambda: threshold.threshold_sweep([], []),
        lambda: threshold.threshold_sweep([0, 1], [0.1]),
        lambda: threshold.threshold_sweep(Y_TRUE, Y_SCORE, thresholds=[]),
        lambda: threshold.confusion_at_threshold(Y_TRUE, Y_SCORE, float("nan")),
        lambda: threshold.best_threshold_cost(Y_TRUE, Y_SCORE, 0, 0),
        lambda: threshold.best_threshold_cost(Y_TRUE, Y_SCORE, -1, 1),
        lambda: threshold.best_threshold_fbeta(Y_TRUE, Y_SCORE, beta=0),
        lambda: threshold.threshold_at_capacity(Y_TRUE, Y_SCORE),
        lambda: threshold.threshold_at_capacity(
            Y_TRUE, Y_SCORE, max_positives=2, max_positive_rate=0.5
        ),
        lambda: threshold.threshold_at_capacity(Y_TRUE, Y_SCORE, max_positives=-1),
        lambda: threshold.threshold_at_capacity(Y_TRUE, Y_SCORE, max_positive_rate=1.5),
        lambda: threshold.top_k_selection(Y_SCORE, 0),
        lambda: threshold.top_k_selection(Y_SCORE, 7),
        lambda: threshold.cumulative_lift(Y_TRUE, Y_SCORE, fractions=(0.0,)),
        lambda: threshold.cumulative_lift(Y_TRUE, Y_SCORE, fractions=(1.5,)),
        lambda: threshold.cumulative_lift(Y_TRUE, Y_SCORE, fractions=()),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()
