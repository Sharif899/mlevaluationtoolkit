"""Split conformal prediction for regression intervals and APS sets.

Calibration uses a held out set the model did not train on. The
finite sample quantile of the calibration scores then gives intervals
or label sets whose marginal coverage is at least ``1 - alpha`` when
calibration and future rows are exchangeable.

Honest limits: coverage is marginal over the whole population, not
guaranteed inside any subgroup, and it breaks under distribution
shift between calibration and deployment. Deterministic APS is
conservative and its sets can be larger than a randomised version.
The classifier therefore uses randomised APS by default, which can
return an empty set for a row; that is part of how the randomised
construction hits the target instead of always over covering, and
the empty rate is reported. When the calibration set is too small
for the requested alpha the quantile is infinite and the
prediction is the whole range or every label. That is the honest
answer, and the report says so instead of quietly capping coverage.
"""

from __future__ import annotations

import math

import numpy as np

from .quality import validate_probabilities

__all__ = [
    "SplitConformalClassifier",
    "SplitConformalRegressor",
    "aps_scores",
    "conformal_quantile",
    "interval_metrics",
]


def _validate_alpha(alpha):
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError("alpha must be a number")
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1")
    return alpha


def _as_finite_vector(name, values):
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be numeric") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be one dimensional")
    if len(array) == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _validate_pair(first_name, first, second_name, second):
    first = _as_finite_vector(first_name, first)
    second = _as_finite_vector(second_name, second)
    if len(first) != len(second):
        raise ValueError(f"{first_name} and {second_name} must have the same length")
    return first, second


def conformal_quantile(scores, alpha):
    """Finite sample conformal quantile of calibration scores.

    Returns ``(qhat, rank, n)`` where rank is
    ``ceil((n + 1) * (1 - alpha))``. When rank exceeds n the
    calibration set is too small for this alpha and qhat is infinity.
    """
    alpha = _validate_alpha(alpha)
    scores = _as_finite_vector("scores", scores)
    if np.any(scores < 0):
        raise ValueError("conformal scores must not be negative")
    n = len(scores)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    if rank > n:
        return float("inf"), rank, n
    ordered = np.sort(scores)
    return float(ordered[rank - 1]), rank, n


def interval_metrics(y_true, lower, upper, *, alpha=None):
    """Coverage, width and interval score of prediction intervals.

    The interval score at level alpha rewards narrow intervals and
    penalises misses in proportion to distance outside, so it can
    compare interval methods at the same alpha. It is only reported
    when alpha is given.
    """
    y_true, lower = _validate_pair("y_true", y_true, "lower", lower)
    upper = np.asarray(upper, dtype=float)
    if upper.ndim != 1 or len(upper) != len(y_true):
        raise ValueError("upper must be one dimensional with the length of y_true")
    if np.any(np.isnan(upper)) or np.any(np.isnan(lower)):
        raise ValueError("interval bounds must not be NaN")
    if np.any(upper < lower):
        raise ValueError("every upper bound must be at least its lower bound")
    covered = (y_true >= lower) & (y_true <= upper)
    widths = upper - lower
    result = {
        "n": int(len(y_true)),
        "coverage": float(covered.mean()),
        "covered": int(covered.sum()),
        "mean_width": float(widths.mean()),
        "median_width": float(np.median(widths)),
        "min_width": float(widths.min()),
        "max_width": float(widths.max()),
        "below_rate": float((y_true < lower).mean()),
        "above_rate": float((y_true > upper).mean()),
        "interval_score": None,
        "alpha": None,
        "target_coverage": None,
        "coverage_gap": None,
    }
    if alpha is not None:
        alpha = _validate_alpha(alpha)
        below_distance = np.where(y_true < lower, lower - y_true, 0.0)
        above_distance = np.where(y_true > upper, y_true - upper, 0.0)
        scores = widths + (2.0 / alpha) * (below_distance + above_distance)
        result.update(
            {
                "interval_score": float(scores.mean()),
                "alpha": alpha,
                "target_coverage": float(1.0 - alpha),
                "coverage_gap": float(covered.mean() - (1.0 - alpha)),
            }
        )
    return result


class SplitConformalRegressor:
    """Split conformal intervals around point predictions.

    Calibrate on held out rows, then predict intervals for new point
    predictions. An optional positive ``scale`` per row makes the
    interval width follow predicted uncertainty: scores become
    absolute residuals divided by scale and intervals widen by scale.
    Calibration and prediction must agree on whether scale is used.
    """

    def __init__(self, alpha=0.1):
        self.alpha = _validate_alpha(alpha)
        self.qhat_ = None
        self.n_calibration_ = 0
        self.quantile_rank_ = None
        self.uses_scale_ = False

    @property
    def is_calibrated(self):
        return self.qhat_ is not None

    def calibrate(self, y_true, y_pred, *, scale=None):
        y_true, y_pred = _validate_pair("y_true", y_true, "y_pred", y_pred)
        residuals = np.abs(y_true - y_pred)
        if scale is not None:
            scale = _as_finite_vector("scale", scale)
            if len(scale) != len(y_true):
                raise ValueError("scale must have the same length as y_true")
            if np.any(scale <= 0):
                raise ValueError("scale values must be positive")
            scores = residuals / scale
        else:
            scores = residuals
        qhat, rank, n = conformal_quantile(scores, self.alpha)
        self.qhat_ = qhat
        self.quantile_rank_ = rank
        self.n_calibration_ = n
        self.uses_scale_ = scale is not None
        return self

    def _require_calibrated(self):
        if not self.is_calibrated:
            raise RuntimeError(
                "calibrate must be called before predicting intervals"
            )

    def predict_interval(self, y_pred, *, scale=None):
        """Return ``(lower, upper)`` arrays around point predictions."""
        self._require_calibrated()
        y_pred = _as_finite_vector("y_pred", y_pred)
        if self.uses_scale_:
            if scale is None:
                raise ValueError(
                    "this regressor was calibrated with scale, so prediction "
                    "needs scale values too"
                )
            scale = _as_finite_vector("scale", scale)
            if len(scale) != len(y_pred):
                raise ValueError("scale must have the same length as y_pred")
            if np.any(scale <= 0):
                raise ValueError("scale values must be positive")
            half_width = self.qhat_ * scale
        else:
            if scale is not None:
                raise ValueError(
                    "this regressor was calibrated without scale; recalibrate "
                    "with scale before using scaled intervals"
                )
            half_width = np.full(len(y_pred), self.qhat_, dtype=float)
        return y_pred - half_width, y_pred + half_width

    def evaluate(self, y_true, y_pred, *, scale=None):
        """Interval metrics on labelled rows, with calibration context."""
        y_true, y_pred = _validate_pair("y_true", y_true, "y_pred", y_pred)
        lower, upper = self.predict_interval(y_pred, scale=scale)
        result = interval_metrics(y_true, lower, upper, alpha=self.alpha)
        result.update(
            {
                "qhat": float(self.qhat_),
                "n_calibration": int(self.n_calibration_),
                "uses_scale": bool(self.uses_scale_),
                "calibration_too_small": bool(math.isinf(self.qhat_)),
                "limits": [
                    "coverage is marginal and assumes calibration and "
                    "evaluation rows are exchangeable",
                    "coverage inside subgroups is not guaranteed",
                ],
            }
        )
        return result


def _validate_labels(labels, n_classes):
    labels = list(labels)
    if len(labels) != n_classes:
        raise ValueError(
            f"labels has {len(labels)} entries but proba has {n_classes} columns"
        )
    seen = set()
    for label in labels:
        try:
            hash(label)
        except TypeError as exc:
            raise TypeError("labels must be hashable") from exc
        if label in seen:
            raise ValueError("labels must be unique")
        seen.add(label)
    return labels


def _label_indices(y_true, labels, n_rows):
    y_true = list(y_true)
    if len(y_true) != n_rows:
        raise ValueError("y_true must have one entry per proba row")
    index = {label: i for i, label in enumerate(labels)}
    indices = []
    for value in y_true:
        try:
            indices.append(index[value])
        except (KeyError, TypeError) as exc:
            raise ValueError(
                f"y_true contains a label not in labels: {value!r}"
            ) from exc
    return np.array(indices, dtype=int)


def aps_scores(y_true, proba, labels, *, randomized=False, seed=None):
    """Adaptive prediction set score for each calibration row.

    The deterministic score is the cumulative probability of classes
    ranked at or above the true class, including the true class
    itself. The randomised score replaces the full true class
    probability with a uniform fraction of it, which is the standard
    APS construction and removes the deterministic over coverage.
    Ranking ties break toward the earlier label in ``labels`` order.
    """
    array = np.asarray(proba, dtype=float)
    validate_probabilities(array)
    if array.ndim != 2:
        raise ValueError("proba must be two dimensional for APS scores")
    labels = _validate_labels(labels, array.shape[1])
    true_idx = _label_indices(y_true, labels, array.shape[0])
    order = np.argsort(-array, axis=1, kind="stable")
    sorted_proba = np.take_along_axis(array, order, axis=1)
    cumulative = np.cumsum(sorted_proba, axis=1)
    positions = np.argmax(order == true_idx[:, None], axis=1)
    rows = np.arange(len(true_idx))
    if not randomized:
        return cumulative[rows, positions]
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError("seed must be an integer or None")
    before = np.where(
        positions == 0, 0.0, cumulative[rows, np.maximum(positions - 1, 0)]
    )
    true_proba = array[rows, true_idx]
    uniform = np.random.default_rng(seed).random(len(true_idx))
    return before + uniform * true_proba


class SplitConformalClassifier:
    """Split conformal APS label sets from class probabilities.

    Calibrate on held out rows with the label order matching the
    probability columns. With ``randomized`` true, the default, this
    is standard APS: calibration scores use a uniform fraction of the
    true class probability and a label joins the set when the
    cumulative probability before it plus the same uniform fraction
    of its own probability stays within qhat. A set can then be
    empty, and the empty rate is reported in evaluation. With
    ``randomized`` false, sets add labels until cumulative probability
    reaches qhat and always keep the most likely label; that version
    is deterministic and conservative, so coverage sits above target.
    ``seed`` makes calibration reproducible; pass a seed to
    ``predict_sets`` or ``evaluate`` to reproduce a given draw there.
    """

    def __init__(self, alpha=0.1, *, randomized=True, seed=None):
        self.alpha = _validate_alpha(alpha)
        if not isinstance(randomized, bool):
            raise TypeError("randomized must be a boolean")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("seed must be an integer or None")
        self.randomized = randomized
        self.seed = seed
        self.qhat_ = None
        self.n_calibration_ = 0
        self.quantile_rank_ = None
        self.labels_ = None

    @property
    def is_calibrated(self):
        return self.qhat_ is not None

    def calibrate(self, y_true, proba, labels):
        array = np.asarray(proba, dtype=float)
        scores = aps_scores(
            y_true, array, labels, randomized=self.randomized, seed=self.seed
        )
        qhat, rank, n = conformal_quantile(scores, self.alpha)
        self.qhat_ = qhat
        self.quantile_rank_ = rank
        self.n_calibration_ = n
        self.labels_ = list(labels)
        return self

    def _require_calibrated(self):
        if not self.is_calibrated:
            raise RuntimeError("calibrate must be called before predicting sets")

    def predict_sets(self, proba, *, seed=None):
        """Return one list of labels per row, most likely label first."""
        self._require_calibrated()
        array = np.asarray(proba, dtype=float)
        validate_probabilities(array, labels=self.labels_)
        if array.ndim != 2:
            raise ValueError("proba must be two dimensional")
        order = np.argsort(-array, axis=1, kind="stable")
        sorted_proba = np.take_along_axis(array, order, axis=1)
        cumulative = np.cumsum(sorted_proba, axis=1)
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("seed must be an integer or None")
        uniform = (
            np.random.default_rng(seed).random(array.shape[0])
            if self.randomized
            else None
        )
        sets = []
        for row in range(array.shape[0]):
            if math.isinf(self.qhat_):
                size = array.shape[1]
            elif self.randomized:
                before = np.concatenate(([0.0], cumulative[row, :-1]))
                included = before + uniform[row] * sorted_proba[row] <= self.qhat_
                size = int(included.sum())
            else:
                reached = np.flatnonzero(cumulative[row] >= self.qhat_)
                size = int(reached[0]) + 1 if len(reached) else array.shape[1]
                size = max(size, 1)
            sets.append([self.labels_[int(order[row, j])] for j in range(size)])
        return sets

    def evaluate(self, y_true, proba, *, seed=None):
        """Coverage and set size metrics on labelled rows."""
        self._require_calibrated()
        array = np.asarray(proba, dtype=float)
        validate_probabilities(array, labels=self.labels_)
        if array.ndim != 2:
            raise ValueError("proba must be two dimensional")
        y_true = list(y_true)
        _label_indices(y_true, self.labels_, array.shape[0])
        sets = self.predict_sets(array, seed=seed)
        sizes = np.array([len(s) for s in sets], dtype=float)
        covered = np.array(
            [truth in predicted for truth, predicted in zip(y_true, sets)],
            dtype=bool,
        )
        per_class = []
        for label in self.labels_:
            mask = np.array([truth == label for truth in y_true], dtype=bool)
            per_class.append(
                {
                    "label": (
                        label
                        if isinstance(label, (str, int, float))
                        else str(label)
                    ),
                    "n": int(mask.sum()),
                    "coverage": float(covered[mask].mean()) if mask.any() else None,
                    "mean_set_size": (
                        float(sizes[mask].mean()) if mask.any() else None
                    ),
                }
            )
        return {
            "n": int(len(y_true)),
            "alpha": float(self.alpha),
            "target_coverage": float(1.0 - self.alpha),
            "coverage": float(covered.mean()),
            "coverage_gap": float(covered.mean() - (1.0 - self.alpha)),
            "mean_set_size": float(sizes.mean()),
            "median_set_size": float(np.median(sizes)),
            "singleton_rate": float((sizes == 1).mean()),
            "empty_rate": float((sizes == 0).mean()),
            "full_set_rate": float((sizes == array.shape[1]).mean()),
            "per_class": per_class,
            "qhat": float(self.qhat_),
            "n_calibration": int(self.n_calibration_),
            "calibration_too_small": bool(math.isinf(self.qhat_)),
            "randomized": bool(self.randomized),
            "limits": [
                "coverage is marginal and assumes calibration and "
                "evaluation rows are exchangeable",
                "randomised APS can return empty sets; deterministic APS "
                "is conservative and can over cover",
                "per class coverage is reported for inspection and is not "
                "guaranteed by the marginal result",
            ],
        }
