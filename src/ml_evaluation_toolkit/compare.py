"""Paired comparison of two models on the same examples.

Agreement and Cohen kappa describe how alike two prediction sets are.
Win and loss counts, the McNemar test and the paired bootstrap compare
them against the truth. Pairing matters: both models saw the same
rows, so resampling draws rows once and scores both models on that
draw. An unpaired test would throw away that structure and overstate
the uncertainty of the difference.

Honest limits: these tools compare predictions on one evaluation set.
They cannot say whether that set represents deployment, and a
statistically clear win on a biased set is still a win on a biased set.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd

__all__ = [
    "agreement",
    "cohens_kappa",
    "compare_models",
    "mcnemar_test",
    "paired_bootstrap",
    "win_loss",
]

_METRICS = ("accuracy", "balanced_accuracy", "macro_f1")


def _as_label_array(name, values):
    array = np.asarray(values, dtype=object)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one dimensional")
    if len(array) == 0:
        raise ValueError(f"{name} must not be empty")
    for value in array:
        try:
            missing = pd.isna(value)
        except (TypeError, ValueError):
            missing = False
        if isinstance(missing, (bool, np.bool_)) and missing:
            raise ValueError(f"{name} contains missing values")
        try:
            hash(value)
        except TypeError as exc:
            raise TypeError(f"{name} values must be hashable labels") from exc
    return array


def _validate_pair(first_name, first, second_name, second):
    first = _as_label_array(first_name, first)
    second = _as_label_array(second_name, second)
    if len(first) != len(second):
        raise ValueError(
            f"{first_name} and {second_name} must have the same length"
        )
    return first, second


def _validate_triple(y_true, y_pred_a, y_pred_b):
    y_true, y_pred_a = _validate_pair("y_true", y_true, "y_pred_a", y_pred_a)
    y_pred_b = _as_label_array("y_pred_b", y_pred_b)
    if len(y_pred_b) != len(y_true):
        raise ValueError("y_pred_b must have the same length as y_true")
    return y_true, y_pred_a, y_pred_b


def _sorted_labels(*arrays):
    labels = set()
    for array in arrays:
        labels.update(array.tolist())
    return sorted(labels, key=lambda v: (str(type(v)), str(v)))


def agreement(y_pred_a, y_pred_b):
    """How often two models predict the same label, with the breakdown.

    Returns the agreement rate, the count, and per label counts of
    rows where both models chose that label. High agreement says the
    models behave alike; it says nothing about either being right.
    """
    a, b = _validate_pair("y_pred_a", y_pred_a, "y_pred_b", y_pred_b)
    same = a == b
    labels = _sorted_labels(a, b)
    both = {
        str(label): int(((a == label) & (b == label)).sum()) for label in labels
    }
    return {
        "n": int(len(a)),
        "agree": int(same.sum()),
        "disagree": int((~same).sum()),
        "agreement_rate": float(same.mean()),
        "both_predicted": both,
    }


def cohens_kappa(y_pred_a, y_pred_b):
    """Cohen kappa between two prediction sets.

    Kappa corrects observed agreement for the agreement expected from
    each model label distribution alone. 1 is perfect agreement, 0 is
    chance level given those distributions, and negative values mean
    the models agree less than chance. When both models always predict
    one identical label the chance term is 1 and kappa is defined here
    as 1.0, since agreement is also perfect.
    """
    a, b = _validate_pair("y_pred_a", y_pred_a, "y_pred_b", y_pred_b)
    labels = _sorted_labels(a, b)
    observed = float((a == b).mean())
    expected = 0.0
    for label in labels:
        expected += float((a == label).mean()) * float((b == label).mean())
    if expected >= 1.0:
        return 1.0 if observed >= 1.0 else 0.0
    return float((observed - expected) / (1.0 - expected))


def win_loss(y_true, y_pred_a, y_pred_b):
    """Correctness breakdown of model A against model B on shared rows.

    ``a_only_correct`` and ``b_only_correct`` are the discordant rows
    the McNemar test uses. ``accuracy_difference`` is B minus A, the
    same sign convention as the paired bootstrap.
    """
    y_true, a, b = _validate_triple(y_true, y_pred_a, y_pred_b)
    a_correct = a == y_true
    b_correct = b == y_true
    accuracy_a = float(a_correct.mean())
    accuracy_b = float(b_correct.mean())
    return {
        "n": int(len(y_true)),
        "both_correct": int((a_correct & b_correct).sum()),
        "a_only_correct": int((a_correct & ~b_correct).sum()),
        "b_only_correct": int((~a_correct & b_correct).sum()),
        "both_wrong": int((~a_correct & ~b_correct).sum()),
        "accuracy_a": accuracy_a,
        "accuracy_b": accuracy_b,
        "accuracy_difference": float(accuracy_b - accuracy_a),
    }


def _exact_binomial_p_value(discordant, smaller):
    """Two sided exact McNemar p value under a fair coin null."""
    if discordant == 0:
        return 1.0
    log_half = discordant * math.log(0.5)
    tail = 0.0
    for i in range(smaller + 1):
        log_term = (
            math.lgamma(discordant + 1)
            - math.lgamma(i + 1)
            - math.lgamma(discordant - i + 1)
            + log_half
        )
        tail += math.exp(log_term)
    return float(min(1.0, 2.0 * tail))


def mcnemar_test(y_true, y_pred_a, y_pred_b, *, method="auto"):
    """McNemar test on the rows where exactly one model is correct.

    The null is that, on discordant rows, each model is equally likely
    to be the correct one. ``method`` is ``exact`` for the binomial
    test, ``chi2`` or ``chi2_continuity`` for the chi square forms, or
    ``auto`` which uses the exact test below 25 discordant rows and
    the continuity corrected chi square otherwise. All three p values
    are reported so the choice is visible rather than hidden.
    """
    if method not in ("auto", "exact", "chi2", "chi2_continuity"):
        raise ValueError(
            "method must be one of auto, exact, chi2, chi2_continuity"
        )
    counts = win_loss(y_true, y_pred_a, y_pred_b)
    a_only = counts["a_only_correct"]
    b_only = counts["b_only_correct"]
    discordant = a_only + b_only
    if discordant == 0:
        statistic = 0.0
        statistic_continuity = 0.0
    else:
        statistic = float((a_only - b_only) ** 2 / discordant)
        statistic_continuity = float(
            (abs(a_only - b_only) - 1) ** 2 / discordant
        )
    p_exact = _exact_binomial_p_value(discordant, min(a_only, b_only))
    p_chi2 = float(math.erfc(math.sqrt(statistic / 2.0)))
    p_chi2_continuity = float(math.erfc(math.sqrt(statistic_continuity / 2.0)))
    if method == "auto":
        chosen = "exact" if discordant < 25 else "chi2_continuity"
    else:
        chosen = method
    chosen_p = {
        "exact": p_exact,
        "chi2": p_chi2,
        "chi2_continuity": p_chi2_continuity,
    }[chosen]
    chosen_statistic = {
        "exact": float(min(a_only, b_only)),
        "chi2": statistic,
        "chi2_continuity": statistic_continuity,
    }[chosen]
    return {
        "a_only_correct": a_only,
        "b_only_correct": b_only,
        "discordant": discordant,
        "method": chosen,
        "statistic": chosen_statistic,
        "p_value": float(chosen_p),
        "p_value_exact": float(p_exact),
        "p_value_chi2": float(p_chi2),
        "p_value_chi2_continuity": float(p_chi2_continuity),
        "chi2_statistic": statistic,
        "chi2_statistic_continuity": statistic_continuity,
    }


def _metric_score(metric, y_true, y_pred, labels):
    if metric == "accuracy":
        return float((y_true == y_pred).mean())
    if metric == "balanced_accuracy":
        recalls = []
        for label in labels:
            mask = y_true == label
            if mask.any():
                recalls.append(float((y_pred[mask] == label).mean()))
        return float(np.mean(recalls)) if recalls else 0.0
    if metric == "macro_f1":
        f1_values = []
        for label in labels:
            tp = int(((y_true == label) & (y_pred == label)).sum())
            fp = int(((y_true != label) & (y_pred == label)).sum())
            fn = int(((y_true == label) & (y_pred != label)).sum())
            denominator = 2 * tp + fp + fn
            f1_values.append(2 * tp / denominator if denominator else 0.0)
        return float(np.mean(f1_values))
    raise ValueError(f"unknown metric {metric!r}")


def _callable_score(metric, y_true, y_pred):
    value = metric(y_true.copy(), y_pred.copy())
    numeric = (int, float, np.floating, np.integer)
    if isinstance(value, bool) or not isinstance(value, numeric):
        raise TypeError("callable metric must return a single number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("callable metric returned a non finite score")
    return value


def paired_bootstrap(
    y_true,
    y_pred_a,
    y_pred_b,
    *,
    metric="accuracy",
    n_resamples=2000,
    confidence=0.95,
    seed=None,
):
    """Paired bootstrap confidence interval for the score difference.

    The difference is score of B minus score of A on each resample of
    rows drawn with replacement, scored for both models on the same
    draw. ``metric`` is ``accuracy``, ``balanced_accuracy``,
    ``macro_f1`` or a callable taking ``(y_true, y_pred)`` arrays and
    returning one finite number where higher is better. For a loss
    where lower is better, pass a callable returning its negation so
    the sign reading stays consistent.

    The interval is the percentile interval. The p value is the
    two sided bootstrap sign probability with a plus one correction,
    so it never reports exactly zero from finite resampling. At least
    10 rows are required; with very few rows the interval is honest
    about resampling noise but cannot repair a tiny evaluation set.
    """
    y_true, a, b = _validate_triple(y_true, y_pred_a, y_pred_b)
    n = len(y_true)
    if n < 10:
        raise ValueError("paired bootstrap needs at least 10 rows")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int):
        raise TypeError("n_resamples must be an integer")
    if not 100 <= n_resamples <= 50_000:
        raise ValueError("n_resamples must be between 100 and 50000")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise TypeError("confidence must be a number")
    confidence = float(confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")
    if isinstance(metric, str):
        if metric not in _METRICS:
            raise ValueError(
                "metric must be one of " + ", ".join(_METRICS) + " or a callable"
            )
        metric_name = metric
    elif isinstance(metric, Callable):
        metric_name = getattr(metric, "__name__", "callable")
    else:
        raise TypeError("metric must be a metric name or a callable")

    labels = _sorted_labels(y_true, a, b)

    def score(pred):
        if isinstance(metric, str):
            return _metric_score(metric, y_true, pred, labels)
        return _callable_score(metric, y_true, pred)

    score_a = score(a)
    score_b = score(b)
    observed = float(score_b - score_a)

    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples, dtype=float)
    if metric == "accuracy":
        per_row = (b == y_true).astype(float) - (a == y_true).astype(float)
        chunk = 256
        for start in range(0, n_resamples, chunk):
            stop = min(start + chunk, n_resamples)
            indices = rng.integers(0, n, size=(stop - start, n))
            differences[start:stop] = per_row[indices].mean(axis=1)
    else:
        for i in range(n_resamples):
            indices = rng.integers(0, n, size=n)
            sampled_true = y_true[indices]
            if isinstance(metric, str):
                sampled_a = _metric_score(metric, sampled_true, a[indices], labels)
                sampled_b = _metric_score(metric, sampled_true, b[indices], labels)
            else:
                sampled_a = _callable_score(metric, sampled_true, a[indices])
                sampled_b = _callable_score(metric, sampled_true, b[indices])
            differences[i] = sampled_b - sampled_a

    tail = (1.0 - confidence) / 2.0
    lower, upper = np.quantile(differences, [tail, 1.0 - tail])
    below = int((differences <= 0.0).sum())
    above = int((differences >= 0.0).sum())
    p_value = min(
        1.0, 2.0 * (min(below, above) + 1) / (n_resamples + 1)
    )
    return {
        "metric": metric_name,
        "n": int(n),
        "score_a": float(score_a),
        "score_b": float(score_b),
        "difference": observed,
        "confidence": confidence,
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "standard_error": float(differences.std(ddof=1)),
        "p_value": float(p_value),
        "n_resamples": int(n_resamples),
        "seed": seed,
        "difference_excludes_zero": bool(lower > 0.0 or upper < 0.0),
    }


def compare_models(
    y_true,
    y_pred_a,
    y_pred_b,
    *,
    metric="accuracy",
    n_resamples=1000,
    confidence=0.95,
    seed=None,
):
    """Full paired comparison summary in one dictionary.

    ``n_resamples`` of 0 skips the bootstrap, which is the right choice
    for very small sets where the bootstrap requirement of 10 rows is
    not met; the summary then carries ``bootstrap`` as None instead of
    inventing an interval.
    """
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int):
        raise TypeError("n_resamples must be an integer")
    if n_resamples != 0 and not 100 <= n_resamples <= 50_000:
        raise ValueError("n_resamples must be 0 or between 100 and 50000")
    y_true, a, b = _validate_triple(y_true, y_pred_a, y_pred_b)
    bootstrap = None
    if n_resamples:
        bootstrap = paired_bootstrap(
            y_true,
            a,
            b,
            metric=metric,
            n_resamples=n_resamples,
            confidence=confidence,
            seed=seed,
        )
    return {
        "n": int(len(y_true)),
        "agreement": agreement(a, b),
        "cohens_kappa": cohens_kappa(a, b),
        "win_loss": win_loss(y_true, a, b),
        "mcnemar": mcnemar_test(y_true, a, b),
        "bootstrap": bootstrap,
        "limits": [
            "comparison is paired on this evaluation set only and cannot "
            "show the set represents deployment",
            "kappa measures agreement between models, not correctness",
        ],
    }
