"""Choosing an operating threshold for scored binary predictions.

A score becomes a decision at a threshold: predict positive when the
score is at least the threshold. This module sweeps every distinct
threshold in one sorted pass, and picks thresholds by named criteria:
expected cost, the Youden index, the F beta score, or a hard capacity
on how many positives may be flagged. It also reports lift, which
compares precision in the flagged set with the base rate.

Honest limits. A threshold chosen on the same data used to report its
performance is optimistically biased, because the sweep picks the
threshold that happens to flatter this sample. Choose the threshold on
validation data and report it once on held out data. The sweep uses
only the ranking of the scores; it does not require or check that the
scores are calibrated probabilities, and a threshold that is right at
one prevalence can be wrong at another.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "confusion_at_threshold",
    "threshold_sweep",
    "best_threshold_cost",
    "best_threshold_youden",
    "best_threshold_fbeta",
    "threshold_at_capacity",
    "top_k_selection",
    "cumulative_lift",
]


def _validate_binary_scores(y_true, y_score):
    true = np.asarray(y_true)
    if true.ndim != 1:
        raise ValueError("y_true must be one dimensional")
    if true.dtype == bool:
        true = true.astype(int)
    if not np.all(np.isin(true, [0, 1])):
        raise ValueError("y_true must contain only 0 and 1")
    true = true.astype(int)
    try:
        score = np.asarray(y_score, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_score must be a one dimensional numeric array") from exc
    if score.ndim != 1:
        raise ValueError("y_score must be one dimensional")
    if len(true) != len(score):
        raise ValueError("y_true and y_score must have the same length")
    if len(true) == 0:
        raise ValueError("y_true and y_score must not be empty")
    if not np.all(np.isfinite(score)):
        raise ValueError("y_score must contain only finite values")
    if np.any((score < 0.0) | (score > 1.0)):
        raise ValueError("y_score values must lie between 0 and 1")
    return true, score


def _validate_threshold(threshold):
    if isinstance(threshold, bool) or not isinstance(
        threshold, (int, float, np.integer, np.floating)
    ):
        raise ValueError("threshold must be a number")
    threshold = float(threshold)
    if math.isnan(threshold):
        raise ValueError("threshold must not be nan")
    return threshold


def _validate_positive_number(value, name, allow_zero=False):
    if isinstance(value, bool) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if allow_zero and value < 0.0:
        raise ValueError(f"{name} must not be negative")
    if not allow_zero and value <= 0.0:
        raise ValueError(f"{name} must be positive")
    return value


def _row(threshold, tp, fp, tn, fn, prevalence):
    predicted_positive = tp + fp
    actual_positive = tp + fn
    actual_negative = tn + fp
    total = predicted_positive + tn + fn
    precision = tp / predicted_positive if predicted_positive else None
    recall = tp / actual_positive if actual_positive else None
    specificity = tn / actual_negative if actual_negative else None
    if precision is None or recall is None or precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    if recall is None or specificity is None:
        balanced_accuracy = None
        youden = None
    else:
        balanced_accuracy = (recall + specificity) / 2.0
        youden = recall + specificity - 1.0
    lift = None
    if precision is not None and prevalence > 0.0:
        lift = precision / prevalence
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "predicted_positive": int(predicted_positive),
        "predicted_positive_rate": float(predicted_positive / total),
        "precision": None if precision is None else float(precision),
        "recall": None if recall is None else float(recall),
        "specificity": None if specificity is None else float(specificity),
        "false_positive_rate": None
        if specificity is None
        else float(1.0 - specificity),
        "false_negative_rate": None if recall is None else float(1.0 - recall),
        "accuracy": float((tp + tn) / total),
        "balanced_accuracy": balanced_accuracy,
        "youden": youden,
        "f1": float(f1),
        "lift": None if lift is None else float(lift),
    }


def confusion_at_threshold(y_true, y_score, threshold):
    """Confusion counts and rates at one threshold.

    A score exactly equal to the threshold counts as positive. Rates
    with an empty denominator are ``None`` rather than 0, because a
    precision over no flagged examples is undefined, and reporting 0
    would punish a threshold for a quantity it never claimed. The
    threshold may lie outside [0, 1]; infinity flags nothing and a
    threshold at or below the smallest score flags everything.
    """
    true, score = _validate_binary_scores(y_true, y_score)
    threshold = _validate_threshold(threshold)
    predicted = score >= threshold
    tp = int(np.sum(predicted & (true == 1)))
    fp = int(np.sum(predicted & (true == 0)))
    fn = int(np.sum(~predicted & (true == 1)))
    tn = int(np.sum(~predicted & (true == 0)))
    return _row(threshold, tp, fp, tn, fn, float(np.mean(true)))


def threshold_sweep(y_true, y_score, thresholds=None):
    """Every candidate threshold with its confusion counts and rates.

    By default the candidates are the distinct score values plus
    infinity, the threshold that flags nothing. Rows are returned in
    ascending threshold order. The sweep sorts once and walks cumulative
    true and false positive counts, so it costs one sort rather than a
    fresh confusion matrix per threshold. Supplying ``thresholds``
    evaluates exactly those values instead, duplicates removed, still in
    ascending order.

    Only thresholds at observed scores can change the flagged set, so
    the default candidate set loses nothing on this data. It does not
    follow that the best of these thresholds generalises; see the module
    docstring on choosing and reporting on the same data.
    """
    true, score = _validate_binary_scores(y_true, y_score)
    prevalence = float(np.mean(true))
    if thresholds is not None:
        candidates = sorted({_validate_threshold(t) for t in thresholds})
        if not candidates:
            raise ValueError("thresholds must not be empty")
        return [confusion_at_threshold(true, score, t) for t in candidates]
    order = np.argsort(-score, kind="stable")
    sorted_score = score[order]
    sorted_true = true[order]
    cumulative_tp = np.cumsum(sorted_true == 1)
    cumulative_fp = np.cumsum(sorted_true == 0)
    total_positive = int(np.sum(true == 1))
    total_negative = int(np.sum(true == 0))
    rows = [_row(math.inf, 0, 0, total_negative, total_positive, prevalence)]
    # A threshold at a distinct score value flags every row down to the
    # last row holding that score, so only group ends are candidates.
    group_ends = np.flatnonzero(
        np.r_[sorted_score[:-1] != sorted_score[1:], True]
    )
    for end in group_ends:
        tp = int(cumulative_tp[end])
        fp = int(cumulative_fp[end])
        rows.append(
            _row(
                float(sorted_score[end]),
                tp,
                fp,
                total_negative - fp,
                total_positive - tp,
                prevalence,
            )
        )
    rows.sort(key=lambda row: row["threshold"])
    return rows


def _pick_best(rows, key, maximise=True):
    # Ties go to the highest threshold: among equally good operating
    # points it flags the fewest examples, which is the conservative
    # choice when flagging carries any unmodelled cost.
    best = None
    best_value = None
    for row in rows:
        value = key(row)
        if value is None:
            continue
        if best is None:
            best, best_value = row, value
            continue
        better = value > best_value if maximise else value < best_value
        tied = value == best_value and row["threshold"] > best["threshold"]
        if better or tied:
            best, best_value = row, value
    if best is None:
        raise ValueError("no threshold has a defined value for this criterion")
    return dict(best)


def best_threshold_cost(y_true, y_score, cost_fp, cost_fn, cost_tp=0.0, cost_tn=0.0):
    """Threshold minimising total cost under a stated cost matrix.

    Costs are per example and must not be negative; at least one of
    ``cost_fp`` and ``cost_fn`` must be positive, otherwise every
    threshold ties and the choice means nothing. ``cost_tp`` and
    ``cost_tn`` allow credit or charges for correct decisions, for
    example a review cost paid on every flagged example. The returned
    row adds ``total_cost`` and ``mean_cost``. The result is only as
    honest as the costs: if the real cost of a missed positive is not
    ten times a false alarm, do not pass ten.
    """
    cost_fp = _validate_positive_number(cost_fp, "cost_fp", allow_zero=True)
    cost_fn = _validate_positive_number(cost_fn, "cost_fn", allow_zero=True)
    cost_tp = _validate_positive_number(cost_tp, "cost_tp", allow_zero=True)
    cost_tn = _validate_positive_number(cost_tn, "cost_tn", allow_zero=True)
    if cost_fp == 0.0 and cost_fn == 0.0:
        raise ValueError("at least one of cost_fp and cost_fn must be positive")

    def total_cost(row):
        return (
            cost_fp * row["fp"]
            + cost_fn * row["fn"]
            + cost_tp * row["tp"]
            + cost_tn * row["tn"]
        )

    rows = threshold_sweep(y_true, y_score)
    best = _pick_best(rows, total_cost, maximise=False)
    total = best["tp"] + best["fp"] + best["tn"] + best["fn"]
    best["total_cost"] = float(total_cost(best))
    best["mean_cost"] = float(total_cost(best) / total)
    best["cost_fp"] = cost_fp
    best["cost_fn"] = cost_fn
    best["cost_tp"] = cost_tp
    best["cost_tn"] = cost_tn
    return best


def best_threshold_youden(y_true, y_score):
    """Threshold maximising the Youden index, recall plus specificity minus 1.

    This weights a false negative and a false positive by their rates
    within their own class, which suits balanced accuracy style goals.
    It ignores prevalence and real world costs, so under heavy class
    imbalance it can favour flagging far more examples than a cost based
    choice would. Both classes must be present.
    """
    true, _ = _validate_binary_scores(y_true, y_score)
    if len(np.unique(true)) < 2:
        raise ValueError("youden threshold needs both classes present")
    return _pick_best(threshold_sweep(y_true, y_score), lambda row: row["youden"])


def _fbeta(row, beta):
    precision = row["precision"]
    recall = row["recall"]
    if precision is None or recall is None:
        return 0.0
    denominator = beta * beta * precision + recall
    if denominator == 0.0:
        return 0.0
    return (1.0 + beta * beta) * precision * recall / denominator


def best_threshold_fbeta(y_true, y_score, beta=1.0):
    """Threshold maximising the F beta score.

    Beta above 1 weights recall over precision, beta below 1 the
    reverse, and beta equal to 1 is F1. The returned row adds ``fbeta``
    and ``beta``. F beta ignores true negatives entirely, so it is a
    poor criterion when correctly clearing negatives carries value.
    """
    beta = _validate_positive_number(beta, "beta")
    true, _ = _validate_binary_scores(y_true, y_score)
    if not np.any(true == 1):
        raise ValueError("fbeta threshold needs at least one positive example")
    best = _pick_best(
        threshold_sweep(y_true, y_score), lambda row: _fbeta(row, beta)
    )
    best["fbeta"] = float(_fbeta(best, beta))
    best["beta"] = beta
    return best


def threshold_at_capacity(y_true, y_score, max_positives=None, max_positive_rate=None):
    """Best threshold that flags at most a stated capacity.

    Exactly one of ``max_positives`` (a count) and ``max_positive_rate``
    (a fraction of all examples) must be given. Among thresholds within
    capacity the one catching the most true positives wins, then higher
    precision, then the higher threshold. Capacity zero returns the
    infinity threshold that flags nothing.

    Scores tie, and a threshold cannot split tied scores: if the cutoff
    score is shared by many rows, every feasible threshold either flags
    all of them or none, so the chosen threshold may flag well under
    capacity. :func:`top_k_selection` is the tool when exactly k rows
    must be taken and ties may be broken by row order.
    """
    if (max_positives is None) == (max_positive_rate is None):
        raise ValueError("give exactly one of max_positives and max_positive_rate")
    true, score = _validate_binary_scores(y_true, y_score)
    if max_positives is not None:
        if isinstance(max_positives, bool) or not isinstance(
            max_positives, (int, np.integer)
        ):
            raise ValueError("max_positives must be a nonnegative integer")
        capacity = int(max_positives)
        if capacity < 0:
            raise ValueError("max_positives must be a nonnegative integer")
    else:
        rate = _validate_positive_number(
            max_positive_rate, "max_positive_rate", allow_zero=True
        )
        if rate > 1.0:
            raise ValueError("max_positive_rate must not exceed 1")
        capacity = int(math.floor(rate * len(true)))
    feasible = [
        row
        for row in threshold_sweep(true, score)
        if row["predicted_positive"] <= capacity
    ]
    best = max(
        feasible,
        key=lambda row: (
            row["tp"],
            -1.0 if row["precision"] is None else row["precision"],
            row["threshold"],
        ),
    )
    result = dict(best)
    result["capacity"] = capacity
    result["unused_capacity"] = int(capacity - best["predicted_positive"])
    return result


def top_k_selection(y_score, k):
    """Indices of the k highest scores, ties broken by earlier row first.

    Returns the selected indices in descending score order, the cutoff
    score (the smallest selected score), and how many unselected rows
    share that cutoff score. That last number is the honesty check: when
    it is positive, exactly k rows were taken only by breaking a tie,
    and a threshold at the cutoff would flag more than k rows.
    """
    try:
        score = np.asarray(y_score, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError("y_score must be a one dimensional numeric array") from exc
    if score.ndim != 1 or len(score) == 0:
        raise ValueError("y_score must be a nonempty one dimensional array")
    if not np.all(np.isfinite(score)):
        raise ValueError("y_score must contain only finite values")
    if np.any((score < 0.0) | (score > 1.0)):
        raise ValueError("y_score values must lie between 0 and 1")
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)):
        raise ValueError("k must be an integer between 1 and the number of scores")
    k = int(k)
    if not 1 <= k <= len(score):
        raise ValueError("k must be an integer between 1 and the number of scores")
    order = np.lexsort((np.arange(len(score)), -score))
    selected = order[:k]
    cutoff = float(score[selected[-1]])
    tied_unselected = int(np.sum(score[order[k:]] == cutoff)) if k < len(score) else 0
    return {
        "indices": [int(i) for i in selected],
        "k": k,
        "cutoff_score": cutoff,
        "tied_unselected": tied_unselected,
    }


def cumulative_lift(y_true, y_score, fractions=(0.1, 0.2, 0.3, 0.5, 1.0)):
    """Precision, capture and lift in the top fraction of scored rows.

    Rows are ranked by descending score, ties broken by earlier row
    first, and each fraction takes the ceiling of fraction times n rows.
    ``capture_rate`` is the share of all positives found, which is recall
    at that depth, and ``lift`` is precision divided by prevalence: a
    lift of 3 means the top slice is three times as dense in positives
    as the whole population. At fraction 1 lift is 1 by construction.
    Lift flatters models on rare positives and says nothing about the
    cost of reviewing the slice; read it next to precision.
    """
    true, score = _validate_binary_scores(y_true, y_score)
    if not np.any(true == 1):
        raise ValueError("lift needs at least one positive example")
    try:
        fraction_list = list(fractions)
    except TypeError as exc:
        raise ValueError("fractions must be an iterable of numbers") from exc
    if not fraction_list:
        raise ValueError("fractions must not be empty")
    cleaned = []
    for fraction in fraction_list:
        value = _validate_positive_number(fraction, "fraction")
        if value > 1.0:
            raise ValueError("fractions must not exceed 1")
        cleaned.append(value)
    order = np.lexsort((np.arange(len(score)), -score))
    ranked_true = true[order]
    cumulative_tp = np.cumsum(ranked_true == 1)
    total_positive = int(np.sum(true == 1))
    prevalence = total_positive / len(true)
    rows = []
    for fraction in sorted(set(cleaned)):
        k = int(math.ceil(fraction * len(true)))
        tp = int(cumulative_tp[k - 1])
        precision = tp / k
        rows.append(
            {
                "fraction": float(fraction),
                "k": k,
                "tp": tp,
                "fp": int(k - tp),
                "precision": float(precision),
                "capture_rate": float(tp / total_positive),
                "lift": float(precision / prevalence),
                "cutoff_score": float(score[order[k - 1]]),
            }
        )
    return rows
