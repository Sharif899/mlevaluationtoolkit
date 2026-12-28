"""Tests for multilabel metrics: hand values and scikit-learn cross-checks."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    f1_score as sklearn_f1,
    hamming_loss as sklearn_hamming,
    jaccard_score as sklearn_jaccard,
    precision_score as sklearn_precision,
    recall_score as sklearn_recall,
)

from ml_evaluation_toolkit import multilabel

# Hand-worked example: 4 samples, 3 labels, one perfect-empty sample.
Y_TRUE = [[1, 0, 1], [0, 1, 0], [0, 0, 0], [1, 1, 0]]
Y_PRED = [[1, 0, 0], [0, 1, 1], [0, 0, 0], [1, 0, 0]]

rng = np.random.default_rng(11)
RAND_TRUE = (rng.random((120, 6)) < 0.35).astype(int)
RAND_PRED = (rng.random((120, 6)) < 0.35).astype(int)
# Guarantee every label has support and predictions, and no sample is
# empty on either side, so scikit-learn's zero-division conventions
# (which differ from this module's for empty samples) never engage.
for i in range(120):
    RAND_TRUE[i, i % 6] = 1
    RAND_PRED[i, (i + 1) % 6] = 1


# ---------------------------------------------------------------------------
# Hamming loss and subset accuracy
# ---------------------------------------------------------------------------

def test_hamming_and_subset_known_values():
    # 3 wrong cells of 12; only the empty sample matches exactly.
    assert multilabel.hamming_loss(Y_TRUE, Y_PRED) == pytest.approx(0.25)
    assert multilabel.subset_accuracy(Y_TRUE, Y_PRED) == pytest.approx(0.25)
    assert multilabel.hamming_loss(Y_TRUE, Y_TRUE) == 0.0
    assert multilabel.subset_accuracy(Y_TRUE, Y_TRUE) == 1.0


def test_hamming_and_subset_match_sklearn():
    assert multilabel.hamming_loss(RAND_TRUE, RAND_PRED) == pytest.approx(
        sklearn_hamming(RAND_TRUE, RAND_PRED)
    )
    assert multilabel.subset_accuracy(RAND_TRUE, RAND_PRED) == pytest.approx(
        accuracy_score(RAND_TRUE, RAND_PRED)
    )


def test_all_zero_prediction_hamming_equals_density():
    zeros = np.zeros_like(RAND_TRUE)
    assert multilabel.hamming_loss(RAND_TRUE, zeros) == pytest.approx(
        multilabel.label_density(RAND_TRUE)
    )
    # ...while finding nothing at all.
    assert multilabel.recall_score(RAND_TRUE, zeros) == 0.0


# ---------------------------------------------------------------------------
# Jaccard and precision/recall/F1 at each averaging
# ---------------------------------------------------------------------------

def test_known_values_all_averages():
    summary = multilabel.multilabel_summary(Y_TRUE, Y_PRED)
    assert summary["precision"]["micro"] == pytest.approx(0.75)
    assert summary["recall"]["micro"] == pytest.approx(0.6)
    assert summary["f1"]["micro"] == pytest.approx(2 / 3)
    assert summary["jaccard"]["micro"] == pytest.approx(0.5)
    assert summary["precision"]["macro"] == pytest.approx(2 / 3)
    assert summary["recall"]["macro"] == pytest.approx(0.5)
    assert summary["f1"]["macro"] == pytest.approx(5 / 9)
    # Samples: empty sample scores 1.0 by this module's convention.
    assert summary["jaccard"]["samples"] == pytest.approx(0.625)
    assert summary["f1"]["samples"] == pytest.approx(0.75)
    assert summary["precision"]["weighted"] == pytest.approx(0.8)


@pytest.mark.parametrize("average", ["micro", "macro", "samples", "weighted"])
def test_metrics_match_sklearn(average):
    assert multilabel.precision_score(
        RAND_TRUE, RAND_PRED, average=average
    ) == pytest.approx(
        sklearn_precision(RAND_TRUE, RAND_PRED, average=average, zero_division=0)
    )
    assert multilabel.recall_score(
        RAND_TRUE, RAND_PRED, average=average
    ) == pytest.approx(
        sklearn_recall(RAND_TRUE, RAND_PRED, average=average, zero_division=0)
    )
    assert multilabel.f1_score(
        RAND_TRUE, RAND_PRED, average=average
    ) == pytest.approx(
        sklearn_f1(RAND_TRUE, RAND_PRED, average=average, zero_division=0)
    )
    assert multilabel.jaccard_score(
        RAND_TRUE, RAND_PRED, average=average
    ) == pytest.approx(
        sklearn_jaccard(RAND_TRUE, RAND_PRED, average=average, zero_division=0)
    )


def test_perfect_prediction_scores_one_everywhere():
    for average in ("micro", "macro", "samples", "weighted"):
        assert multilabel.f1_score(Y_TRUE, Y_TRUE, average=average) == 1.0
        assert multilabel.jaccard_score(Y_TRUE, Y_TRUE, average=average) == 1.0


def test_empty_sample_conventions():
    # Perfect empty prediction: 1.0, agreeing with subset accuracy.
    assert multilabel.jaccard_score([[0, 0]], [[0, 0]]) == 1.0
    assert multilabel.f1_score([[0, 0]], [[0, 0]], average="samples") == 1.0
    assert multilabel.precision_score([[0, 0]], [[0, 0]], average="samples") == 1.0
    # Predicted labels where none are true: recall 0.
    assert multilabel.recall_score([[0, 0]], [[1, 0]], average="samples") == 0.0
    # Missed labels with no predictions: precision 0.
    assert multilabel.precision_score([[1, 0]], [[0, 0]], average="samples") == 0.0
    # All-empty problem at micro level is perfect, not undefined.
    assert multilabel.f1_score([[0, 0], [0, 0]], [[0, 0], [0, 0]]) == 1.0


# ---------------------------------------------------------------------------
# Cardinality, density, per-label report
# ---------------------------------------------------------------------------

def test_cardinality_and_density():
    assert multilabel.label_cardinality(Y_TRUE) == pytest.approx(1.25)
    assert multilabel.label_cardinality(Y_PRED) == pytest.approx(1.0)
    assert multilabel.label_density(Y_TRUE) == pytest.approx(1.25 / 3)
    assert multilabel.label_density([[1, 1], [1, 1]]) == 1.0
    assert multilabel.label_density([[0, 0], [0, 0]]) == 0.0


def test_per_label_report_known_rows():
    report = multilabel.per_label_report(Y_TRUE, Y_PRED, labels=["x", "y", "z"])
    assert [row["label"] for row in report] == ["x", "y", "z"]
    x, y, z = report
    assert (x["tp"], x["fp"], x["fn"], x["tn"]) == (2, 0, 0, 2)
    assert x["f1"] == 1.0
    assert y["support"] == 2 and y["predicted"] == 1
    assert y["precision"] == 1.0 and y["recall"] == pytest.approx(0.5)
    assert z["precision"] == 0.0 and z["recall"] == 0.0
    assert z["prevalence_true"] == pytest.approx(0.25)


def test_per_label_undefined_metrics_are_none():
    # Label 1 never predicted; label 2 absent from both matrices.
    y_true = [[1, 1, 0], [0, 1, 0]]
    y_pred = [[1, 0, 0], [1, 0, 0]]
    report = multilabel.per_label_report(y_true, y_pred)
    assert report[1]["precision"] is None
    assert report[1]["recall"] == 0.0
    assert report[2]["precision"] is None
    assert report[2]["recall"] is None
    assert report[2]["f1"] is None
    assert report[2]["jaccard"] is None


def test_macro_averages_over_defined_labels_only():
    y_true = [[1, 1, 0], [0, 1, 0]]
    y_pred = [[1, 0, 0], [1, 0, 0]]
    summary = multilabel.multilabel_summary(y_true, y_pred)
    assert summary["macro_defined_labels"]["precision"] == 1
    assert summary["macro_defined_labels"]["f1"] == 2
    # Macro precision is label 0's precision alone (1/2), not dragged
    # by the never-predicted or absent labels.
    assert summary["precision"]["macro"] == pytest.approx(0.5)


def test_dataframe_columns_become_labels():
    true_df = pd.DataFrame(Y_TRUE, columns=["cat", "dog", "bird"])
    pred_df = pd.DataFrame(Y_PRED, columns=["cat", "dog", "bird"])
    summary = multilabel.multilabel_summary(true_df, pred_df)
    assert summary["labels"] == ["cat", "dog", "bird"]
    assert summary["n_samples"] == 4
    assert summary["n_labels"] == 3
    assert summary["empty_true_samples"] == 1
    assert summary["empty_predicted_samples"] == 1


def test_boolean_input_accepted():
    y_true = [[True, False], [False, True]]
    y_pred = [[True, True], [False, True]]
    assert multilabel.hamming_loss(y_true, y_pred) == pytest.approx(0.25)
    assert multilabel.subset_accuracy(y_true, y_pred) == pytest.approx(0.5)


def test_summary_is_deterministic_and_complete():
    first = multilabel.multilabel_summary(RAND_TRUE, RAND_PRED)
    second = multilabel.multilabel_summary(RAND_TRUE, RAND_PRED)
    assert first == second
    for metric in ("precision", "recall", "f1", "jaccard"):
        assert set(first[metric]) == {"micro", "macro", "samples", "weighted"}
        assert all(0.0 <= v <= 1.0 for v in first[metric].values())


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "y_true,y_pred",
    [
        ([[1, 0]], [[1], [0]]),          # shape mismatch
        ([1, 0, 1], [1, 0, 1]),          # 1-D is ambiguous
        ([], []),                        # empty
        ([[0.7, 0.2]], [[1, 0]]),        # probabilities, not indicators
        ([[1, 2]], [[1, 0]]),            # values outside 0/1
        ([[1, np.nan]], [[1, 0]]),       # NaN
        ([["yes", "no"]], [[1, 0]]),     # strings
    ],
)
def test_matrix_validation(y_true, y_pred):
    with pytest.raises(ValueError):
        multilabel.hamming_loss(y_true, y_pred)


def test_label_and_average_validation():
    with pytest.raises(ValueError):
        multilabel.per_label_report(Y_TRUE, Y_PRED, labels=["only_one"])
    with pytest.raises(ValueError):
        multilabel.per_label_report(Y_TRUE, Y_PRED, labels=["a", "a", "b"])
    with pytest.raises(ValueError):
        multilabel.f1_score(Y_TRUE, Y_PRED, average="binary")
    true_df = pd.DataFrame(Y_TRUE, columns=["a", "b", "c"])
    pred_df = pd.DataFrame(Y_PRED, columns=["a", "c", "b"])
    with pytest.raises(ValueError):
        multilabel.hamming_loss(true_df, pred_df)
    with pytest.raises(ValueError):
        multilabel.label_cardinality([1, 0, 1])
