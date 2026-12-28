"""Multilabel evaluation over binary indicator matrices.

``y_true`` and ``y_pred`` are (n_samples, n_labels) matrices of 0/1
(or True/False): entry [i, j] says whether sample i carries label j.
Lists of lists, NumPy arrays and pandas DataFrames are accepted; a
DataFrame's columns become the label names unless ``labels`` is given.

Averaging, and why all of them are reported:

* micro -- pool every label decision into one confusion count. Dominated
  by frequent labels; a model can score well while never predicting a
  rare label.
* macro -- average the per-label metric, every label equal weight.
  Exposes rare-label failure, but a label with two examples swings it.
* samples -- average the per-sample metric, every sample equal weight.
  Answers "how good is a typical prediction set".
* weighted -- per-label metric weighted by support (true count).

Zero-division conventions, chosen once and applied everywhere:

* A sample with no true and no predicted labels is a perfect empty
  prediction: its precision, recall, F1 and Jaccard are 1.0. (This
  differs from scikit-learn, which scores such samples 0.0 by default;
  here subset accuracy counts them correct, so the other sample
  metrics agree with it.) A sample with predictions but no true labels
  has recall 0.0, and one with true labels but no predictions has
  precision 0.0.
* Per label, precision is None when the label was never predicted,
  recall is None when it never occurs in ``y_true``, and F1 / Jaccard
  are None when the label is absent from both. Macro averages run over
  the labels where the metric is defined, and the summary reports how
  many labels that was -- silently scoring an absent label 0 or 1
  would move the macro number for a reason that has nothing to do with
  the model.
* Micro precision/recall/F1 follow the empty-prediction rule above at
  the pooled level.

Honest limits: these metrics treat labels as independent decisions.
They say nothing about label correlations, about whether predicted
sets are plausible combinations, or about ranking quality within a
sample (that needs scores; see the ranking module). Hamming loss in
particular flatters sparse problems: predicting no labels at all on a
density-0.05 problem already gives Hamming loss 0.05, so read it next
to label density and subset accuracy, never alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = [
    "hamming_loss",
    "subset_accuracy",
    "jaccard_score",
    "precision_score",
    "recall_score",
    "f1_score",
    "label_cardinality",
    "label_density",
    "per_label_report",
    "multilabel_summary",
]

_AVERAGES = ("micro", "macro", "samples", "weighted")


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _as_indicator_matrix(values, name):
    """Return (int matrix, column labels or None) for one input.

    Rejects 1-D input (ambiguous: one sample or one label?), empty
    dimensions, NaN and any value that is not 0/1/True/False -- a
    probability matrix passed by mistake must fail loudly here, not be
    silently thresholded.
    """
    columns = None
    if isinstance(values, pd.DataFrame):
        columns = list(values.columns)
        raw = values.to_numpy()
    else:
        if isinstance(values, (str, bytes)):
            raise ValueError(f"{name} must be a 2-D indicator matrix")
        raw = np.asarray(values)
    if raw.ndim != 2:
        raise ValueError(
            f"{name} must be 2-D (n_samples, n_labels), got shape "
            f"{raw.shape}; reshape a single label column to (-1, 1)"
        )
    if raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"{name} must have at least one sample and one label")
    if raw.dtype.kind == "b":
        return raw.astype(int), columns
    if raw.dtype.kind in "iuf":
        numeric = raw.astype(float)
        if np.isnan(numeric).any():
            raise ValueError(f"{name} must not contain NaN")
        if not np.all((numeric == 0.0) | (numeric == 1.0)):
            raise ValueError(
                f"{name} must contain only 0/1 values; threshold "
                "probabilities or scores before evaluating"
            )
        return numeric.astype(int), columns
    # Object arrays: allow True/False/0/1 mixtures, reject the rest.
    out = np.empty(raw.shape, dtype=int)
    for index, value in np.ndenumerate(raw):
        if isinstance(value, (bool, np.bool_)):
            out[index] = int(value)
        elif isinstance(value, (int, float, np.integer, np.floating)) and (
            value == 0 or value == 1
        ):
            out[index] = int(value)
        else:
            raise ValueError(
                f"{name} must contain only 0/1 values, got {value!r}"
            )
    return out, columns


def _as_pair(y_true, y_pred, labels=None):
    """Validate both matrices and resolve label names."""
    true, true_columns = _as_indicator_matrix(y_true, "y_true")
    pred, pred_columns = _as_indicator_matrix(y_pred, "y_pred")
    if true.shape != pred.shape:
        raise ValueError(
            f"y_true and y_pred must have the same shape, got "
            f"{true.shape} and {pred.shape}"
        )
    if (
        true_columns is not None
        and pred_columns is not None
        and true_columns != pred_columns
    ):
        raise ValueError(
            "y_true and y_pred DataFrames must have the same columns "
            "in the same order"
        )
    if labels is None:
        labels = true_columns if true_columns is not None else pred_columns
    if labels is None:
        labels = list(range(true.shape[1]))
    labels = list(labels)
    if len(labels) != true.shape[1]:
        raise ValueError(
            f"labels has {len(labels)} entries but the matrices have "
            f"{true.shape[1]} label columns"
        )
    if len(set(labels)) != len(labels):
        raise ValueError("labels must not contain duplicates")
    return true, pred, labels


def _validate_average(average):
    if average not in _AVERAGES:
        raise ValueError(f"average must be one of {_AVERAGES}")
    return average


def _counts(true, pred):
    """Per-label and pooled TP/FP/FN/TN."""
    tp = np.sum((true == 1) & (pred == 1), axis=0)
    fp = np.sum((true == 0) & (pred == 1), axis=0)
    fn = np.sum((true == 1) & (pred == 0), axis=0)
    tn = np.sum((true == 0) & (pred == 0), axis=0)
    return tp, fp, fn, tn


def _ratio(numerator, denominator, empty_value):
    """numerator/denominator with an explicit value when denominator 0."""
    if denominator == 0:
        return empty_value
    return numerator / denominator


def _prf_from_counts(tp, fp, fn):
    """Precision/recall/F1 from scalar counts, module conventions.

    Precision is 1.0 when nothing was predicted and nothing was true
    (perfect empty), 0.0 when nothing was predicted but labels were
    missed. Recall mirrors it. F1 comes from the counts directly,
    2TP / (2TP + FP + FN), which is 1.0 only for the perfect-empty
    case and needs no special casing beyond it.
    """
    precision = _ratio(tp, tp + fp, 1.0 if fn == 0 else 0.0)
    recall = _ratio(tp, tp + fn, 1.0 if fp == 0 else 0.0)
    f1 = _ratio(2 * tp, 2 * tp + fp + fn, 1.0)
    return precision, recall, f1


def _per_label_metrics(true, pred):
    """Per-label precision/recall/F1/Jaccard with None where undefined."""
    tp, fp, fn, tn = _counts(true, pred)
    rows = []
    for j in range(true.shape[1]):
        precision = _ratio(tp[j], tp[j] + fp[j], None)
        recall = _ratio(tp[j], tp[j] + fn[j], None)
        f1 = _ratio(2 * tp[j], 2 * tp[j] + fp[j] + fn[j], None)
        jaccard = _ratio(tp[j], tp[j] + fp[j] + fn[j], None)
        rows.append({
            "tp": int(tp[j]), "fp": int(fp[j]),
            "fn": int(fn[j]), "tn": int(tn[j]),
            "precision": precision, "recall": recall,
            "f1": f1, "jaccard": jaccard,
        })
    return rows


def _averaged_metric(y_true, y_pred, metric, average):
    """Shared engine for precision/recall/F1/Jaccard at any averaging."""
    average = _validate_average(average)
    true, pred, _ = _as_pair(y_true, y_pred)
    if average == "micro":
        tp, fp, fn, _ = _counts(true, pred)
        tp, fp, fn = int(tp.sum()), int(fp.sum()), int(fn.sum())
        if metric == "jaccard":
            return float(_ratio(tp, tp + fp + fn, 1.0))
        precision, recall, f1 = _prf_from_counts(tp, fp, fn)
        return float({"precision": precision, "recall": recall, "f1": f1}[metric])
    if average == "samples":
        tp = np.sum((true == 1) & (pred == 1), axis=1)
        fp = np.sum((true == 0) & (pred == 1), axis=1)
        fn = np.sum((true == 1) & (pred == 0), axis=1)
        values = []
        for i in range(true.shape[0]):
            if metric == "jaccard":
                values.append(_ratio(tp[i], tp[i] + fp[i] + fn[i], 1.0))
            else:
                precision, recall, f1 = _prf_from_counts(
                    int(tp[i]), int(fp[i]), int(fn[i])
                )
                values.append(
                    {"precision": precision, "recall": recall, "f1": f1}[metric]
                )
        return float(np.mean(values))
    # macro / weighted: average per-label values over defined labels.
    rows = _per_label_metrics(true, pred)
    support = np.array([row["tp"] + row["fn"] for row in rows], dtype=float)
    defined = [row[metric] is not None for row in rows]
    if not any(defined):
        # Every label absent from both matrices: a perfect empty problem.
        return 1.0
    values = np.array(
        [row[metric] if row[metric] is not None else 0.0 for row in rows]
    )
    if average == "macro":
        return float(np.mean(values[defined]))
    weights = support.copy()
    weights[~np.array(defined)] = 0.0
    if weights.sum() == 0:
        # No support anywhere the metric is defined (e.g. precision for
        # labels predicted but never true): fall back to the plain mean
        # over defined labels rather than dividing by zero.
        return float(np.mean(values[defined]))
    return float(np.average(values, weights=weights))


# ---------------------------------------------------------------------------
# Headline metrics
# ---------------------------------------------------------------------------

def hamming_loss(y_true, y_pred):
    """Share of label decisions that are wrong, in [0, 1].

    Read next to label density: on sparse problems predicting nothing
    already scores a low Hamming loss while finding no label at all.
    """
    true, pred, _ = _as_pair(y_true, y_pred)
    return float(np.mean(true != pred))


def subset_accuracy(y_true, y_pred):
    """Share of samples whose predicted label set matches exactly.

    The strictest multilabel metric: one extra or missing label makes
    the whole sample wrong, so it falls fast as label count grows.
    """
    true, pred, _ = _as_pair(y_true, y_pred)
    return float(np.mean(np.all(true == pred, axis=1)))


def jaccard_score(y_true, y_pred, average="samples"):
    """Jaccard similarity |intersection| / |union| at the given averaging.

    Default ``samples`` (mean per-sample set overlap). A sample empty
    in both truth and prediction scores 1.0; see module docstring.
    """
    return _averaged_metric(y_true, y_pred, "jaccard", average)


def precision_score(y_true, y_pred, average="micro"):
    """Precision at the given averaging (micro/macro/samples/weighted)."""
    return _averaged_metric(y_true, y_pred, "precision", average)


def recall_score(y_true, y_pred, average="micro"):
    """Recall at the given averaging (micro/macro/samples/weighted)."""
    return _averaged_metric(y_true, y_pred, "recall", average)


def f1_score(y_true, y_pred, average="micro"):
    """F1 at the given averaging (micro/macro/samples/weighted)."""
    return _averaged_metric(y_true, y_pred, "f1", average)


# ---------------------------------------------------------------------------
# Cardinality and density
# ---------------------------------------------------------------------------

def label_cardinality(y):
    """Mean number of labels per sample in one indicator matrix.

    Compare true vs predicted cardinality before trusting set metrics:
    systematically over- or under-predicting set size caps precision or
    recall no matter how good the ranking underneath is.
    """
    matrix, _ = _as_indicator_matrix(y, "y")
    return float(np.mean(np.sum(matrix, axis=1)))


def label_density(y):
    """Label cardinality divided by the number of labels, in [0, 1].

    The base rate a trivial all-zero prediction exploits: Hamming loss
    of predicting nothing equals the true density.
    """
    matrix, _ = _as_indicator_matrix(y, "y")
    return float(np.mean(matrix))


# ---------------------------------------------------------------------------
# Per-label report and summary
# ---------------------------------------------------------------------------

def per_label_report(y_true, y_pred, labels=None):
    """One row per label: counts, prevalence and per-label metrics.

    Precision/recall/F1/Jaccard are None where undefined (label never
    predicted, never true, or absent from both) rather than a silent
    0.0 -- see the module docstring. Rows follow label order.
    """
    true, pred, labels = _as_pair(y_true, y_pred, labels)
    rows = _per_label_metrics(true, pred)
    n = true.shape[0]
    report = []
    for label, row in zip(labels, rows):
        support = row["tp"] + row["fn"]
        predicted = row["tp"] + row["fp"]
        report.append({
            "label": label,
            "support": int(support),
            "predicted": int(predicted),
            "tp": row["tp"], "fp": row["fp"],
            "fn": row["fn"], "tn": row["tn"],
            "prevalence_true": support / n,
            "prevalence_predicted": predicted / n,
            "precision": row["precision"],
            "recall": row["recall"],
            "f1": row["f1"],
            "jaccard": row["jaccard"],
        })
    return report


def multilabel_summary(y_true, y_pred, labels=None):
    """One-call multilabel report.

    Hamming loss, subset accuracy, Jaccard and precision/recall/F1 at
    micro/macro/samples/weighted averaging, true vs predicted
    cardinality and density, empty-sample counts, how many labels each
    macro average actually covered, and the per-label table. The
    spread between micro and macro F1 is the headline diagnostic: a
    large gap means frequent labels carry the score while rare labels
    fail.
    """
    true, pred, labels = _as_pair(y_true, y_pred, labels)
    per_label = per_label_report(true, pred, labels)
    defined = {
        metric: int(sum(1 for row in per_label if row[metric] is not None))
        for metric in ("precision", "recall", "f1", "jaccard")
    }
    summary = {
        "n_samples": int(true.shape[0]),
        "n_labels": int(true.shape[1]),
        "labels": labels,
        "hamming_loss": hamming_loss(true, pred),
        "subset_accuracy": subset_accuracy(true, pred),
        "cardinality_true": label_cardinality(true),
        "cardinality_predicted": label_cardinality(pred),
        "density_true": label_density(true),
        "density_predicted": label_density(pred),
        "empty_true_samples": int(np.sum(np.sum(true, axis=1) == 0)),
        "empty_predicted_samples": int(np.sum(np.sum(pred, axis=1) == 0)),
        "macro_defined_labels": defined,
        "per_label": per_label,
    }
    for metric, func in (
        ("precision", precision_score),
        ("recall", recall_score),
        ("f1", f1_score),
        ("jaccard", jaccard_score),
    ):
        summary[metric] = {
            average: func(true, pred, average=average)
            for average in _AVERAGES
        }
    return summary
