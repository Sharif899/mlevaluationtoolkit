"""Distribution drift between a reference sample and a current sample.

Compares two samples of the *same* feature: a reference (training data,
last month, the control group) and a current sample (production, today).
Numeric features get PSI, the Kolmogorov-Smirnov statistic,
Jensen-Shannon divergence on shared bins, and the 1-D Wasserstein
distance. Categorical features get total variation distance, categorical
PSI / Jensen-Shannon, and the categories that appeared or disappeared.
Both get the missing-rate shift, because a feature quietly going null
is drift too.

Honest limits, stated up front:

* These are descriptive distances between two samples, not proof that a
  model got worse. A large PSI on a feature the model ignores is
  harmless; a small shift on a decisive feature can matter.
* No p-values are reported. The KS p-value needs distributional
  assumptions (and breaks under ties, which real features have), so this
  module reports the statistic D and the sample sizes and lets the
  caller judge. SciPy is not a dependency of this package, so nothing
  here imports it; KS and Wasserstein are computed exactly from the
  empirical CDFs with NumPy.
* PSI binning is a choice, not a fact. Bins come from reference
  quantiles (or midpoints between distinct values for low-cardinality
  reference data), so PSI values are only comparable across runs when
  the binning rule and bin count stay fixed.
* Missing values (NaN / None / NaT / pd.NA) are excluded from the
  numeric distances and reported separately as a missing-rate shift.
  Infinite values are rejected: they are data errors, not drift.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = [
    "population_stability_index",
    "population_stability_index_detail",
    "categorical_population_stability_index",
    "kolmogorov_smirnov",
    "ks_statistic",
    "jensen_shannon_divergence",
    "jensen_shannon_distance",
    "jensen_shannon_divergence_samples",
    "jensen_shannon_divergence_categorical",
    "wasserstein_distance",
    "total_variation_distance",
    "missing_rate_shift",
    "numeric_drift_summary",
    "categorical_drift_summary",
]


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

def _is_missing(value):
    """True for None, NaN, NaT and pd.NA scalars; False otherwise."""
    if value is None:
        return True
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    # pd.isna on a list-like returns an array; only scalars count here.
    return bool(result) if np.isscalar(result) else False


def _as_1d(values, name):
    """Return `values` as a 1-D object/float array, rejecting bad shapes."""
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of values, not a string")
    arr = np.asarray(values)
    if arr.ndim == 0:
        raise ValueError(f"{name} must be a 1-D sequence, got a scalar")
    if arr.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {arr.shape}")
    if len(arr) == 0:
        raise ValueError(f"{name} must not be empty")
    return arr


def _as_object_list(values, name):
    """Return values as a list without NumPy string coercion.

    ``np.asarray(["a", np.nan])`` produces a unicode array holding the
    literal string ``"nan"``, which would turn missing categorical
    values into a fake category. Preserving the original objects keeps
    None, NaN, NaT and pd.NA recognisable as missing.
    """
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{name} must be a sequence of values, not a string")
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be 1-D, got shape {values.shape}")
        result = values.tolist()
    elif isinstance(values, pd.Series):
        result = values.tolist()
    else:
        try:
            result = list(values)
        except TypeError:
            raise ValueError(
                f"{name} must be a 1-D sequence, got a scalar"
            ) from None
    if len(result) == 0:
        raise ValueError(f"{name} must not be empty")
    return result


def _as_numeric_sample(values, name):
    """Return (finite_values, n_missing, n_total) for a numeric sample.

    Missing entries are dropped and counted. Booleans, strings,
    datetimes and infinities are rejected: a boolean or string feature
    is categorical (use the categorical functions), and an infinity is
    a data error that would poison every distance below.
    """
    arr = _as_1d(values, name)
    if arr.dtype.kind == "b":
        raise ValueError(
            f"{name} is boolean; treat it as categorical, not numeric"
        )
    if arr.dtype.kind not in "iuf":
        # Object arrays may still hold numbers mixed with None/pd.NA.
        cleaned = []
        n_missing = 0
        for value in arr.tolist():
            if _is_missing(value):
                n_missing += 1
            elif isinstance(value, bool) or not isinstance(
                value, (int, float, np.integer, np.floating)
            ):
                raise ValueError(
                    f"{name} contains a non-numeric value {value!r}; "
                    "use the categorical drift functions for such features"
                )
            else:
                cleaned.append(float(value))
        numeric = np.asarray(cleaned, dtype=float)
    else:
        numeric = arr.astype(float)
        n_missing = int(np.isnan(numeric).sum())
        numeric = numeric[~np.isnan(numeric)]
    if np.isinf(numeric).any():
        raise ValueError(f"{name} contains infinite values")
    if len(numeric) == 0:
        raise ValueError(f"{name} has no non-missing values")
    return numeric, n_missing, len(arr)


def _as_categorical_sample(values, name):
    """Return (values_without_missing, n_missing, n_total).

    Values must be hashable. Missing entries are dropped and counted;
    they are reported through the missing-rate shift, not treated as a
    category of their own, so a null-rate change cannot hide inside a
    category proportion.
    """
    values_list = _as_object_list(values, name)
    kept = []
    n_missing = 0
    for value in values_list:
        if _is_missing(value):
            n_missing += 1
        else:
            try:
                hash(value)
            except TypeError:
                raise ValueError(
                    f"{name} contains an unhashable value {value!r}"
                ) from None
            kept.append(value)
    if not kept:
        raise ValueError(f"{name} has no non-missing values")
    return kept, n_missing, len(values_list)


def _validate_bins(bins):
    """Validate a bin count (positive int >= 2) or explicit edges."""
    if isinstance(bins, bool):
        raise ValueError("bins must be an int >= 2 or a sequence of edges")
    if isinstance(bins, (int, np.integer)):
        if bins < 2:
            raise ValueError("bins must be at least 2")
        return int(bins)
    edges = np.asarray(bins, dtype=float)
    if edges.ndim != 1 or len(edges) < 3:
        raise ValueError("explicit bin edges need at least 3 values (2 bins)")
    if np.isnan(edges).any():
        raise ValueError("bin edges must not contain NaN")
    if not np.all(np.diff(edges) > 0):
        raise ValueError("bin edges must be strictly increasing")
    return edges


def _validate_epsilon(epsilon):
    if isinstance(epsilon, bool) or not isinstance(
        epsilon, (int, float, np.integer, np.floating)
    ):
        raise ValueError("epsilon must be a number in (0, 1)")
    epsilon = float(epsilon)
    if not 0.0 < epsilon < 1.0:
        raise ValueError("epsilon must be in (0, 1)")
    return epsilon


def _bin_edges(reference, bins):
    """Deterministic bin edges derived from the reference sample.

    Explicit finite edges gain overflow bins on both sides, so values
    outside them are counted instead of dropped by ``np.histogram``.
    An integer bin count uses
    reference quantiles, except when the reference has no more distinct
    values than bins: then midpoints between distinct values are the
    edges, so a binary or low-cardinality feature gets one bin per
    value instead of one useless bin spanning its whole range. The
    outermost edges are extended to -inf/+inf so current values outside
    the reference range land in the outer bins rather than vanishing.
    A constant reference returns None: no interval split can separate
    "equal to the constant" from values on both sides of it, so
    _bin_proportions handles that case with an equality split.
    """
    if isinstance(bins, np.ndarray):
        edges = bins.astype(float)
        if np.isfinite(edges[0]):
            edges = np.concatenate([[-np.inf], edges])
        if np.isfinite(edges[-1]):
            edges = np.concatenate([edges, [np.inf]])
        return edges
    unique = np.unique(reference)
    if len(unique) == 1:
        return None  # constant reference: equality split, see below
    if len(unique) <= bins:
        midpoints = (unique[:-1] + unique[1:]) / 2.0
        return np.concatenate([[-np.inf], midpoints, [np.inf]])
    quantiles = np.quantile(reference, np.linspace(0.0, 1.0, bins + 1))
    edges = np.unique(quantiles)
    if len(edges) < 3:
        # Heavy ties collapsed the quantile edges; fall back to
        # midpoints between the distinct values that remain.
        midpoints = (unique[:-1] + unique[1:]) / 2.0
        return np.concatenate([[-np.inf], midpoints, [np.inf]])
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    return edges


def _bin_proportions(reference, current, bins):
    """Return (edges, reference_proportions, current_proportions).

    For a constant reference the two bins are "equal to the constant"
    and "not equal", with edges reported as [-inf, constant, +inf] for
    display; the proportions are computed by equality, not by interval,
    so a shift to either side of the constant is visible.
    """
    edges = _bin_edges(reference, bins)
    if edges is None:
        constant = float(reference[0])
        ref_props = np.array([1.0, 0.0])
        equal = float(np.mean(current == constant))
        cur_props = np.array([equal, 1.0 - equal])
        return np.array([-np.inf, constant, np.inf]), ref_props, cur_props
    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)
    return edges, ref_counts / len(reference), cur_counts / len(current)


def _smoothed(props, epsilon):
    """Clip proportions at epsilon and renormalise (PSI convention)."""
    clipped = np.clip(props, epsilon, None)
    return clipped / clipped.sum()


def _psi_from_proportions(ref_props, cur_props, epsilon):
    ref_s = _smoothed(ref_props, epsilon)
    cur_s = _smoothed(cur_props, epsilon)
    contributions = (cur_s - ref_s) * np.log(cur_s / ref_s)
    return float(contributions.sum()), contributions


def _category_proportions(reference, current, labels=None):
    """Aligned (labels, ref_props, cur_props) over the union of categories.

    Label order is deterministic: the caller's `labels` order if given
    (it must cover every observed category), otherwise sorted by
    (type name, string form) so mixed-type categories still order the
    same way on every run.
    """
    if labels is None:
        observed = set(reference) | set(current)
        labels = sorted(observed, key=lambda v: (str(type(v)), str(v)))
    else:
        labels = list(labels)
        if len(set(labels)) != len(labels):
            raise ValueError("labels must not contain duplicates")
        unknown = (set(reference) | set(current)) - set(labels)
        if unknown:
            raise ValueError(
                f"labels do not cover observed categories: "
                f"{sorted(map(str, unknown))}"
            )
    index = {label: i for i, label in enumerate(labels)}
    ref_counts = np.zeros(len(labels), dtype=float)
    cur_counts = np.zeros(len(labels), dtype=float)
    for value in reference:
        ref_counts[index[value]] += 1
    for value in current:
        cur_counts[index[value]] += 1
    return labels, ref_counts / len(reference), cur_counts / len(current)


# ---------------------------------------------------------------------------
# Population Stability Index
# ---------------------------------------------------------------------------

def population_stability_index_detail(reference, current, bins=10, epsilon=1e-4):
    """PSI with the per-bin table behind it.

    PSI = sum over bins of (cur% - ref%) * ln(cur% / ref%), with each
    proportion clipped at `epsilon` (and renormalised) so empty bins
    give a large but finite contribution instead of infinity. The
    conventional reading -- under 0.1 little change, 0.1 to 0.25
    moderate, over 0.25 large -- comes from credit scoring practice; it
    is a rule of thumb, not a significance test, and it moves with the
    bin count. Missing values are excluded from both samples; check
    :func:`missing_rate_shift` alongside.
    """
    bins = _validate_bins(bins)
    epsilon = _validate_epsilon(epsilon)
    ref, ref_missing, ref_total = _as_numeric_sample(reference, "reference")
    cur, cur_missing, cur_total = _as_numeric_sample(current, "current")
    edges, ref_props, cur_props = _bin_proportions(ref, cur, bins)
    psi, contributions = _psi_from_proportions(ref_props, cur_props, epsilon)
    bin_rows = [
        {
            "lower": float(edges[i]),
            "upper": float(edges[i + 1]),
            "reference_proportion": float(ref_props[i]),
            "current_proportion": float(cur_props[i]),
            "contribution": float(contributions[i]),
        }
        for i in range(len(ref_props))
    ]
    return {
        "psi": psi,
        "bins": bin_rows,
        "n_bins": len(ref_props),
        "epsilon": epsilon,
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
        "missing_reference": ref_missing,
        "missing_current": cur_missing,
        "total_reference": ref_total,
        "total_current": cur_total,
    }


def population_stability_index(reference, current, bins=10, epsilon=1e-4):
    """Population Stability Index between two numeric samples.

    See :func:`population_stability_index_detail` for the definition,
    binning rule and the conventional (not statistical) thresholds.
    Identical distributions give 0.0; larger means more shift.
    """
    return population_stability_index_detail(
        reference, current, bins=bins, epsilon=epsilon
    )["psi"]


def categorical_population_stability_index(
    reference, current, labels=None, epsilon=1e-4
):
    """PSI over category proportions (one bin per category).

    Categories present in only one sample are kept, with the epsilon
    clip turning their contribution into a large finite penalty rather
    than dropping the most interesting part of the drift.
    """
    epsilon = _validate_epsilon(epsilon)
    ref, _, _ = _as_categorical_sample(reference, "reference")
    cur, _, _ = _as_categorical_sample(current, "current")
    _, ref_props, cur_props = _category_proportions(ref, cur, labels)
    psi, _ = _psi_from_proportions(ref_props, cur_props, epsilon)
    return psi


# ---------------------------------------------------------------------------
# Kolmogorov-Smirnov
# ---------------------------------------------------------------------------

def kolmogorov_smirnov(reference, current):
    """Two-sample KS statistic D = sup |F_reference(x) - F_current(x)|.

    Computed exactly from the empirical CDFs over the pooled sample
    points. Returns D, the smallest x where the maximum gap occurs, and
    both CDF values there. No p-value: with ties (any discrete or
    rounded feature) the standard p-value is not valid, and this
    package does not carry SciPy for the exact computation. D is in
    [0, 1]; judge it against the sample sizes, which are reported.
    """
    ref, ref_missing, _ = _as_numeric_sample(reference, "reference")
    cur, cur_missing, _ = _as_numeric_sample(current, "current")
    ref_sorted = np.sort(ref)
    cur_sorted = np.sort(cur)
    points = np.unique(np.concatenate([ref_sorted, cur_sorted]))
    ref_cdf = np.searchsorted(ref_sorted, points, side="right") / len(ref)
    cur_cdf = np.searchsorted(cur_sorted, points, side="right") / len(cur)
    gaps = np.abs(ref_cdf - cur_cdf)
    # First point attaining the maximum (within float tolerance, since
    # equal rational gaps can differ in the last bit): deterministic.
    worst = int(np.flatnonzero(gaps >= gaps.max() - 1e-12)[0])
    return {
        "statistic": float(gaps[worst]),
        "location": float(points[worst]),
        "reference_cdf": float(ref_cdf[worst]),
        "current_cdf": float(cur_cdf[worst]),
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
        "missing_reference": ref_missing,
        "missing_current": cur_missing,
    }


def ks_statistic(reference, current):
    """Just the KS statistic D. See :func:`kolmogorov_smirnov`."""
    return kolmogorov_smirnov(reference, current)["statistic"]


# ---------------------------------------------------------------------------
# Jensen-Shannon
# ---------------------------------------------------------------------------

def _as_distribution(values, name):
    arr = _as_1d(values, name)
    if arr.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a numeric probability vector")
    probs = arr.astype(float)
    if np.isnan(probs).any() or np.isinf(probs).any():
        raise ValueError(f"{name} must contain only finite values")
    if (probs < 0).any():
        raise ValueError(f"{name} must not contain negative probabilities")
    total = probs.sum()
    if total <= 0:
        raise ValueError(f"{name} must have a positive total")
    return probs / total


def _validate_base(base):
    if isinstance(base, bool) or not isinstance(
        base, (int, float, np.integer, np.floating)
    ):
        raise ValueError("base must be a number greater than 0 and not 1")
    base = float(base)
    if base <= 0 or base == 1.0 or math.isinf(base) or math.isnan(base):
        raise ValueError("base must be greater than 0 and not equal to 1")
    return base


def _js_divergence_from_props(p, q, base):
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0  # 0 * log(0 / b) is defined as 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    divergence_nats = 0.5 * kl(p, m) + 0.5 * kl(q, m)
    return divergence_nats / math.log(base)


def jensen_shannon_divergence(p, q, base=2.0):
    """Jensen-Shannon divergence between two probability vectors.

    Inputs are normalised to sum to 1, so counts work too. With the
    default base 2 the result is in [0, 1]: 0 for identical
    distributions, 1 for disjoint support. Unlike KL divergence it is
    symmetric and finite even when one side has zeros.
    """
    base = _validate_base(base)
    p = _as_distribution(p, "p")
    q = _as_distribution(q, "q")
    if len(p) != len(q):
        raise ValueError("p and q must have the same length")
    return _js_divergence_from_props(p, q, base)


def jensen_shannon_distance(p, q, base=2.0):
    """Jensen-Shannon distance: sqrt of the divergence (a true metric)."""
    return math.sqrt(jensen_shannon_divergence(p, q, base=base))


def jensen_shannon_divergence_samples(reference, current, bins=10, base=2.0):
    """Jensen-Shannon divergence between two numeric samples, binned.

    Uses the same reference-derived bins as PSI, so the two numbers in
    a drift summary describe the same partition of the feature. The
    result depends on the binning; it is not a bin-free distance like
    KS or Wasserstein.
    """
    bins = _validate_bins(bins)
    base = _validate_base(base)
    ref, _, _ = _as_numeric_sample(reference, "reference")
    cur, _, _ = _as_numeric_sample(current, "current")
    _, ref_props, cur_props = _bin_proportions(ref, cur, bins)
    return _js_divergence_from_props(ref_props, cur_props, base)


def jensen_shannon_divergence_categorical(
    reference, current, labels=None, base=2.0
):
    """Jensen-Shannon divergence between two categorical samples."""
    base = _validate_base(base)
    ref, _, _ = _as_categorical_sample(reference, "reference")
    cur, _, _ = _as_categorical_sample(current, "current")
    _, ref_props, cur_props = _category_proportions(ref, cur, labels)
    return _js_divergence_from_props(ref_props, cur_props, base)


# ---------------------------------------------------------------------------
# Wasserstein and total variation
# ---------------------------------------------------------------------------

def wasserstein_distance(reference, current):
    """1-D Wasserstein-1 (earth mover) distance between two samples.

    Exact integral of |F_reference(x) - F_current(x)| over x, computed
    on the pooled sample points. The unit is the feature's own unit --
    a distance of 2.5 means mass moved 2.5 units on average -- so it is
    only comparable across features after normalising by a reference
    scale (see ``wasserstein_over_reference_iqr`` in the summary). For
    two point masses it is simply the distance between them.
    """
    ref, _, _ = _as_numeric_sample(reference, "reference")
    cur, _, _ = _as_numeric_sample(current, "current")
    ref_sorted = np.sort(ref)
    cur_sorted = np.sort(cur)
    points = np.unique(np.concatenate([ref_sorted, cur_sorted]))
    if len(points) == 1:
        return 0.0
    ref_cdf = np.searchsorted(ref_sorted, points, side="right") / len(ref)
    cur_cdf = np.searchsorted(cur_sorted, points, side="right") / len(cur)
    widths = np.diff(points)
    return float(np.sum(np.abs(ref_cdf[:-1] - cur_cdf[:-1]) * widths))


def total_variation_distance(reference, current, labels=None):
    """Total variation distance between two categorical samples.

    Half the L1 distance between the category proportions, in [0, 1]:
    the share of the current sample that would have to change category
    to match the reference mix. Categories seen in only one sample
    count in full.
    """
    ref, _, _ = _as_categorical_sample(reference, "reference")
    cur, _, _ = _as_categorical_sample(current, "current")
    _, ref_props, cur_props = _category_proportions(ref, cur, labels)
    return float(0.5 * np.abs(ref_props - cur_props).sum())


# ---------------------------------------------------------------------------
# Missing-rate shift and summaries
# ---------------------------------------------------------------------------

def missing_rate_shift(reference, current):
    """Missing-rate change between two samples of any type.

    Missing means None, NaN, NaT or pd.NA. Returns both rates, the
    signed difference (current - reference), its absolute value, and
    the counts behind them. ``ratio`` is current/reference, or None
    when the reference rate is 0 (a feature that starts going missing
    has no finite ratio; the difference is the honest number there).
    """
    ref = _as_object_list(reference, "reference")
    cur = _as_object_list(current, "current")
    ref_missing = sum(1 for v in ref if _is_missing(v))
    cur_missing = sum(1 for v in cur if _is_missing(v))
    ref_rate = ref_missing / len(ref)
    cur_rate = cur_missing / len(cur)
    return {
        "reference_rate": float(ref_rate),
        "current_rate": float(cur_rate),
        "difference": float(cur_rate - ref_rate),
        "absolute_difference": float(abs(cur_rate - ref_rate)),
        "ratio": float(cur_rate / ref_rate) if ref_rate > 0 else None,
        "missing_reference": int(ref_missing),
        "missing_current": int(cur_missing),
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
    }


def _describe(sample):
    q1, median, q3 = np.quantile(sample, [0.25, 0.5, 0.75])
    return {
        "mean": float(sample.mean()),
        "std": float(sample.std(ddof=1)) if len(sample) > 1 else 0.0,
        "min": float(sample.min()),
        "q1": float(q1),
        "median": float(median),
        "q3": float(q3),
        "max": float(sample.max()),
    }


def numeric_drift_summary(reference, current, bins=10, epsilon=1e-4):
    """One-call numeric drift report: PSI, KS, Jensen-Shannon,
    Wasserstein, missing shift and both samples' descriptive stats.

    ``mean_shift_over_reference_std`` and
    ``wasserstein_over_reference_iqr`` put the shift on the reference
    feature's own scale; each is None when that scale is zero (constant
    reference), where a ratio would be meaningless. No verdict field is
    included on purpose: whether a given PSI matters depends on the
    model and the feature, and this module does not know either.
    """
    bins = _validate_bins(bins)
    epsilon = _validate_epsilon(epsilon)
    ref, ref_missing, ref_total = _as_numeric_sample(reference, "reference")
    cur, cur_missing, cur_total = _as_numeric_sample(current, "current")
    psi_detail = population_stability_index_detail(
        ref, cur, bins=bins, epsilon=epsilon
    )
    ks = kolmogorov_smirnov(ref, cur)
    wasserstein = wasserstein_distance(ref, cur)
    ref_stats = _describe(ref)
    cur_stats = _describe(cur)
    ref_iqr = ref_stats["q3"] - ref_stats["q1"]
    return {
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
        "total_reference": ref_total,
        "total_current": cur_total,
        "missing": missing_rate_shift(reference, current),
        "reference_stats": ref_stats,
        "current_stats": cur_stats,
        "psi": psi_detail["psi"],
        "psi_bins": psi_detail["bins"],
        "ks_statistic": ks["statistic"],
        "ks_location": ks["location"],
        "jensen_shannon_divergence": jensen_shannon_divergence_samples(
            ref, cur, bins=bins
        ),
        "wasserstein_distance": wasserstein,
        "wasserstein_over_reference_iqr": (
            wasserstein / ref_iqr if ref_iqr > 0 else None
        ),
        "mean_shift": cur_stats["mean"] - ref_stats["mean"],
        "mean_shift_over_reference_std": (
            (cur_stats["mean"] - ref_stats["mean"]) / ref_stats["std"]
            if ref_stats["std"] > 0
            else None
        ),
    }


def categorical_drift_summary(reference, current, labels=None, epsilon=1e-4):
    """One-call categorical drift report.

    Total variation distance, categorical PSI and Jensen-Shannon, the
    missing-rate shift, a per-category table sorted by absolute
    proportion change (largest first, label order breaking ties), and
    the categories that are new in current or gone from it. A new
    category is often the real story -- a new product code, a new
    country -- so it is named, not just folded into a distance.
    """
    epsilon = _validate_epsilon(epsilon)
    ref, ref_missing, ref_total = _as_categorical_sample(reference, "reference")
    cur, cur_missing, cur_total = _as_categorical_sample(current, "current")
    cats, ref_props, cur_props = _category_proportions(ref, cur, labels)
    psi, _ = _psi_from_proportions(ref_props, cur_props, epsilon)
    rows = [
        {
            "category": cats[i],
            "reference_proportion": float(ref_props[i]),
            "current_proportion": float(cur_props[i]),
            "difference": float(cur_props[i] - ref_props[i]),
            "reference_count": int(round(ref_props[i] * len(ref))),
            "current_count": int(round(cur_props[i] * len(cur))),
        }
        for i in range(len(cats))
    ]
    rows.sort(key=lambda r: (-abs(r["difference"]), str(r["category"])))
    ref_set, cur_set = set(ref), set(cur)
    sort_key = lambda v: (str(type(v)), str(v))  # noqa: E731
    return {
        "n_reference": int(len(ref)),
        "n_current": int(len(cur)),
        "total_reference": ref_total,
        "total_current": cur_total,
        "missing": missing_rate_shift(reference, current),
        "total_variation_distance": float(
            0.5 * np.abs(ref_props - cur_props).sum()
        ),
        "psi": psi,
        "jensen_shannon_divergence": _js_divergence_from_props(
            ref_props, cur_props, 2.0
        ),
        "categories": rows,
        "new_categories": sorted(cur_set - ref_set, key=sort_key),
        "disappeared_categories": sorted(ref_set - cur_set, key=sort_key),
    }
