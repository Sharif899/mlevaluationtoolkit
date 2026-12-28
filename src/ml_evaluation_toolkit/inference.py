"""Statistical inference for evaluation results.

Point estimates from a test set are samples, not facts about the
population the test set came from. This module quantifies that sampling
uncertainty with bootstrap confidence intervals, the Wilson interval for
a proportion, the exact McNemar test for two classifiers on the same
examples, a paired permutation test, and Cohen effect sizes.

Honest limits. Every method here assumes the examples are independent
draws from the population of interest. None of them repairs a biased
test set, clustered or time ordered data, leakage between training and
test data, or a metric chosen after looking at many alternatives. A
confidence interval is a statement about the procedure over repeated
samples, not a probability that this one interval contains the truth.
"""

from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np

__all__ = [
    "bootstrap_ci",
    "bootstrap_metric_ci",
    "bootstrap_difference_ci",
    "wilson_interval",
    "mcnemar_exact",
    "mcnemar_from_counts",
    "paired_permutation_test",
    "cohen_h",
    "cohen_d",
]


def _validate_confidence(confidence):
    if isinstance(confidence, bool) or not isinstance(
        confidence, (int, float, np.integer, np.floating)
    ):
        raise ValueError("confidence must be a number strictly between 0 and 1")
    confidence = float(confidence)
    if not math.isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be strictly between 0 and 1")
    return confidence


def _validate_seed(seed):
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise ValueError("seed must be a nonnegative integer")
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    return seed


def _validate_count(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    value = int(value)
    if value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}")
    return value


def _as_finite_1d(values, name, minimum=2):
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a one dimensional numeric array") from exc
    if array.ndim != 1:
        raise ValueError(f"{name} must be one dimensional")
    if len(array) < minimum:
        raise ValueError(f"{name} must contain at least {minimum} values")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _statistic_function(statistic):
    if callable(statistic):
        return statistic
    named = {
        "mean": lambda values: float(np.mean(values)),
        "median": lambda values: float(np.median(values)),
        "std": lambda values: float(np.std(values, ddof=1)),
    }
    if isinstance(statistic, str) and statistic in named:
        return named[statistic]
    raise ValueError("statistic must be mean, median, std or a callable")


def _scalar_statistic(function, values):
    result = function(values)
    try:
        result = float(result)
    except (TypeError, ValueError) as exc:
        raise ValueError("statistic must return a single finite number") from exc
    if not math.isfinite(result):
        raise ValueError("statistic must return a single finite number")
    return result


def _interval_from_replicates(estimate, replicates, confidence, method):
    alpha = 1.0 - confidence
    low_q, high_q = np.quantile(replicates, [alpha / 2.0, 1.0 - alpha / 2.0])
    if method == "percentile":
        lower, upper = float(low_q), float(high_q)
    elif method == "basic":
        lower = float(2.0 * estimate - high_q)
        upper = float(2.0 * estimate - low_q)
    else:
        raise ValueError("method must be percentile or basic")
    return lower, upper


def bootstrap_ci(
    values,
    statistic="mean",
    confidence=0.95,
    n_resamples=2000,
    seed=0,
    method="percentile",
):
    """Bootstrap confidence interval for a statistic of one sample.

    Rows are resampled with replacement at the original sample size.
    ``statistic`` is ``mean``, ``median``, ``std`` or a callable taking a
    one dimensional array and returning one finite number. ``method`` is
    ``percentile`` (quantiles of the resampled statistics) or ``basic``
    (the percentile interval reflected around the estimate, which can
    correct a skewed resampling distribution but may produce bounds
    outside the range the statistic can take). The seed makes the result
    exactly reproducible for the same inputs.

    Limits: the ordinary bootstrap understates uncertainty for very
    small samples and for statistics driven by extremes, and it assumes
    independent rows. Resample whole clusters or time blocks instead
    when rows are not independent; this function does not do that.
    """
    array = _as_finite_1d(values, "values")
    confidence = _validate_confidence(confidence)
    n_resamples = _validate_count(n_resamples, "n_resamples", 100)
    seed = _validate_seed(seed)
    function = _statistic_function(statistic)
    estimate = _scalar_statistic(function, array)
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        sample = array[rng.integers(0, len(array), size=len(array))]
        replicates[i] = _scalar_statistic(function, sample)
    lower, upper = _interval_from_replicates(estimate, replicates, confidence, method)
    return {
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "confidence": confidence,
        "method": method,
        "n": int(len(array)),
        "n_resamples": n_resamples,
        "seed": seed,
        "standard_error": float(np.std(replicates, ddof=1)),
        "bias": float(np.mean(replicates) - estimate),
    }


def _as_paired_arrays(*arrays, names):
    converted = []
    for array, name in zip(arrays, names):
        values = np.asarray(array)
        if values.ndim != 1:
            raise ValueError(f"{name} must be one dimensional")
        converted.append(values)
    lengths = {len(values) for values in converted}
    if len(lengths) != 1 or 0 in lengths:
        raise ValueError("paired inputs must have the same nonzero length")
    return converted


def bootstrap_metric_ci(
    y_true,
    y_pred,
    metric,
    confidence=0.95,
    n_resamples=2000,
    seed=0,
    method="percentile",
):
    """Bootstrap confidence interval for a metric over paired rows.

    ``metric(y_true, y_pred)`` must return one finite number for any
    resample, including resamples where a class is absent. That last
    point matters: a metric that is undefined on a resample raises here
    rather than silently dropping the resample, because dropping
    resamples biases the interval. Choose a metric definition that is
    total, for example with an explicit zero division convention.
    """
    y_true, y_pred = _as_paired_arrays(y_true, y_pred, names=("y_true", "y_pred"))
    if len(y_true) < 2:
        raise ValueError("at least two examples are required")
    if not callable(metric):
        raise ValueError("metric must be callable")
    confidence = _validate_confidence(confidence)
    n_resamples = _validate_count(n_resamples, "n_resamples", 100)
    seed = _validate_seed(seed)
    estimate = _scalar_statistic(lambda pair: metric(pair[0], pair[1]), (y_true, y_pred))
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        index = rng.integers(0, len(y_true), size=len(y_true))
        replicates[i] = _scalar_statistic(
            lambda pair: metric(pair[0], pair[1]), (y_true[index], y_pred[index])
        )
    lower, upper = _interval_from_replicates(estimate, replicates, confidence, method)
    return {
        "estimate": estimate,
        "lower": lower,
        "upper": upper,
        "confidence": confidence,
        "method": method,
        "n": int(len(y_true)),
        "n_resamples": n_resamples,
        "seed": seed,
        "standard_error": float(np.std(replicates, ddof=1)),
        "bias": float(np.mean(replicates) - estimate),
    }


def bootstrap_difference_ci(
    y_true,
    y_pred_a,
    y_pred_b,
    metric,
    confidence=0.95,
    n_resamples=2000,
    seed=0,
    method="percentile",
):
    """Paired bootstrap interval for metric A minus metric B.

    Both models are scored on the same resampled rows in every
    replicate. That pairing is the point: models evaluated on identical
    examples share the easy and hard cases, and resampling them
    independently would invent extra variance and hide real differences.
    ``excludes_zero`` reports whether the interval lies entirely on one
    side of zero at the stated confidence level. It is a summary of the
    interval, not a separate significance test.
    """
    y_true, y_pred_a, y_pred_b = _as_paired_arrays(
        y_true, y_pred_a, y_pred_b, names=("y_true", "y_pred_a", "y_pred_b")
    )
    if len(y_true) < 2:
        raise ValueError("at least two examples are required")
    if not callable(metric):
        raise ValueError("metric must be callable")
    confidence = _validate_confidence(confidence)
    n_resamples = _validate_count(n_resamples, "n_resamples", 100)
    seed = _validate_seed(seed)

    def difference(true_values, pred_a, pred_b):
        return _scalar_statistic(
            lambda pair: metric(pair[0], pair[1]), (true_values, pred_a)
        ) - _scalar_statistic(lambda pair: metric(pair[0], pair[1]), (true_values, pred_b))

    estimate = difference(y_true, y_pred_a, y_pred_b)
    rng = np.random.default_rng(seed)
    replicates = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        index = rng.integers(0, len(y_true), size=len(y_true))
        replicates[i] = difference(y_true[index], y_pred_a[index], y_pred_b[index])
    lower, upper = _interval_from_replicates(estimate, replicates, confidence, method)
    return {
        "estimate": float(estimate),
        "lower": lower,
        "upper": upper,
        "confidence": confidence,
        "method": method,
        "n": int(len(y_true)),
        "n_resamples": n_resamples,
        "seed": seed,
        "standard_error": float(np.std(replicates, ddof=1)),
        "bias": float(np.mean(replicates) - estimate),
        "excludes_zero": bool(lower > 0.0 or upper < 0.0),
        "fraction_replicates_above_zero": float(np.mean(replicates > 0.0)),
    }


def wilson_interval(successes, trials, confidence=0.95):
    """Wilson score interval for a binomial proportion.

    Preferred over the textbook normal approximation for evaluation
    rates such as accuracy, because it stays inside [0, 1] and behaves
    sensibly when the rate is near 0 or 1 or the sample is small. It
    still assumes independent trials with one shared success rate, so it
    does not capture variation between subgroups or data sources.
    """
    successes = _validate_count(successes, "successes", 0)
    trials = _validate_count(trials, "trials", 1)
    if successes > trials:
        raise ValueError("successes must not exceed trials")
    confidence = _validate_confidence(confidence)
    z = NormalDist().inv_cdf(0.5 + confidence / 2.0)
    proportion = successes / trials
    denominator = 1.0 + z * z / trials
    centre = (proportion + z * z / (2.0 * trials)) / denominator
    margin = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / trials
            + z * z / (4.0 * trials * trials)
        )
        / denominator
    )
    return {
        "estimate": float(proportion),
        "lower": float(max(0.0, centre - margin)),
        "upper": float(min(1.0, centre + margin)),
        "confidence": confidence,
        "successes": successes,
        "trials": trials,
    }


def _binomial_log_pmf(k, n, p=0.5):
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log1p(-p)
    )


def mcnemar_from_counts(b, c, alternative="two_sided"):
    """Exact McNemar test from the two discordant counts.

    ``b`` counts examples model A got right and model B got wrong, and
    ``c`` counts the reverse. Under the null hypothesis that the models
    are equally accurate, each discordant example is a fair coin, so the
    exact p value comes from a binomial distribution with probability
    one half. No large sample approximation is used, which keeps the
    test valid when discordant examples are few, at the price of low
    power in exactly that situation.

    ``alternative`` is ``two_sided``, ``greater`` (A more accurate than
    B, meaning b tends to exceed c) or ``less``.
    """
    b = _validate_count(b, "b", 0)
    c = _validate_count(c, "c", 0)
    if alternative not in ("two_sided", "greater", "less"):
        raise ValueError("alternative must be two_sided, greater or less")
    n = b + c
    if n == 0:
        p_value = 1.0
    elif alternative == "greater":
        p_value = sum(math.exp(_binomial_log_pmf(k, n)) for k in range(b, n + 1))
    elif alternative == "less":
        p_value = sum(math.exp(_binomial_log_pmf(k, n)) for k in range(0, b + 1))
    else:
        smaller = min(b, c)
        tail = sum(math.exp(_binomial_log_pmf(k, n)) for k in range(0, smaller + 1))
        p_value = min(1.0, 2.0 * tail)
    return {
        "b": b,
        "c": c,
        "discordant": n,
        "p_value": float(min(1.0, max(0.0, p_value))),
        "alternative": alternative,
        "odds_ratio": float(b / c) if c else None,
        "difference_in_discordant_share": float((b - c) / n) if n else 0.0,
    }


def mcnemar_exact(y_true, y_pred_a, y_pred_b, alternative="two_sided"):
    """Exact McNemar test comparing two classifiers on the same examples.

    Only examples where exactly one model is correct carry information
    about which model is more accurate, so examples both models get
    right or both get wrong do not enter the test. The result adds the
    two accuracies and their difference to the counts based result.
    The test says nothing about probability quality, calibration or
    cost weighted errors; it is purely about correctness.
    """
    y_true, y_pred_a, y_pred_b = _as_paired_arrays(
        y_true, y_pred_a, y_pred_b, names=("y_true", "y_pred_a", "y_pred_b")
    )
    correct_a = y_pred_a == y_true
    correct_b = y_pred_b == y_true
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    result = mcnemar_from_counts(b, c, alternative=alternative)
    result["n"] = int(len(y_true))
    result["accuracy_a"] = float(np.mean(correct_a))
    result["accuracy_b"] = float(np.mean(correct_b))
    result["accuracy_difference"] = float(np.mean(correct_a) - np.mean(correct_b))
    return result


def paired_permutation_test(
    values_a,
    values_b,
    alternative="two_sided",
    n_resamples=10000,
    seed=0,
    exact="auto",
):
    """Paired permutation test on the mean of paired differences.

    The statistic is mean(A minus B). Under the null hypothesis the sign
    of each paired difference is exchangeable, so signs are flipped at
    random. With ``exact`` set to ``auto`` all sign assignments are
    enumerated when there are at most 20 pairs, giving an exact p value;
    otherwise ``n_resamples`` random assignments are drawn with the given
    seed and the p value uses the standard plus one correction so it is
    never reported as exactly zero from finite simulation. Pass
    ``exact=True`` to force enumeration (refused above 24 pairs, where
    the enumeration stops being cheap) or ``exact=False`` to force
    simulation.

    Limits: sign flipping assumes the distribution of differences is
    symmetric around zero under the null. Heavy skew with few pairs can
    make that assumption doubtful, and zero differences add no evidence
    either way.
    """
    a = _as_finite_1d(values_a, "values_a", minimum=1)
    b = _as_finite_1d(values_b, "values_b", minimum=1)
    if len(a) != len(b):
        raise ValueError("values_a and values_b must have the same length")
    if alternative not in ("two_sided", "greater", "less"):
        raise ValueError("alternative must be two_sided, greater or less")
    if exact not in ("auto", True, False):
        raise ValueError("exact must be auto, True or False")
    seed = _validate_seed(seed)
    differences = a - b
    observed = float(np.mean(differences))
    n = len(differences)

    def extreme(statistic):
        if alternative == "greater":
            return statistic >= observed - 1e-12
        if alternative == "less":
            return statistic <= observed + 1e-12
        return abs(statistic) >= abs(observed) - 1e-12

    use_exact = exact is True or (exact == "auto" and n <= 20)
    if use_exact:
        if n > 24:
            raise ValueError("exact enumeration is refused above 24 pairs")
        total = 0
        hits = 0
        for signs in itertools.product((1.0, -1.0), repeat=n):
            statistic = float(np.mean(differences * np.asarray(signs)))
            total += 1
            hits += int(extreme(statistic))
        return {
            "observed_mean_difference": observed,
            "p_value": float(hits / total),
            "alternative": alternative,
            "n_pairs": int(n),
            "n_permutations": int(total),
            "exact": True,
            "seed": seed,
        }
    n_resamples = _validate_count(n_resamples, "n_resamples", 100)
    rng = np.random.default_rng(seed)
    hits = 0
    remaining = n_resamples
    while remaining > 0:
        chunk = min(remaining, 2000)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(chunk, n))
        statistics = signs @ differences / n
        if alternative == "greater":
            hits += int(np.sum(statistics >= observed - 1e-12))
        elif alternative == "less":
            hits += int(np.sum(statistics <= observed + 1e-12))
        else:
            hits += int(np.sum(np.abs(statistics) >= abs(observed) - 1e-12))
        remaining -= chunk
    return {
        "observed_mean_difference": observed,
        "p_value": float((hits + 1) / (n_resamples + 1)),
        "alternative": alternative,
        "n_pairs": int(n),
        "n_permutations": int(n_resamples),
        "exact": False,
        "seed": seed,
    }


def cohen_h(p_a, p_b):
    """Cohen h effect size between two proportions, signed A minus B.

    The arcsine transformation stabilises variance near 0 and 1, so h
    compares rates near the boundaries more fairly than a raw
    difference. Rough conventions call 0.2 small, 0.5 medium and 0.8
    large, but those labels are generic; whether an effect matters
    depends on the cost of the errors behind the rates.
    """
    proportions = []
    for name, value in (("p_a", p_a), ("p_b", p_b)):
        if isinstance(value, bool) or not isinstance(
            value, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"{name} must be a proportion between 0 and 1")
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be a proportion between 0 and 1")
        proportions.append(value)
    return float(
        2.0 * math.asin(math.sqrt(proportions[0]))
        - 2.0 * math.asin(math.sqrt(proportions[1]))
    )


def cohen_d(values_a, values_b, paired=False):
    """Cohen d effect size, signed A minus B.

    With ``paired=False`` the mean difference is divided by the pooled
    within group standard deviation, which assumes the two groups have
    similar spread. With ``paired=True`` the mean paired difference is
    divided by the standard deviation of the differences (often written
    dz), which is the right scale for the same examples scored by two
    models. Returns ``None`` when the relevant standard deviation is
    zero, because a standardised effect is then undefined rather than
    infinite. The same generic 0.2, 0.5 and 0.8 conventions apply, with
    the same warning as in :func:`cohen_h`.
    """
    a = _as_finite_1d(values_a, "values_a")
    b = _as_finite_1d(values_b, "values_b")
    if paired:
        if len(a) != len(b):
            raise ValueError("paired values must have the same length")
        differences = a - b
        spread = float(np.std(differences, ddof=1))
        if spread == 0.0:
            return None
        return float(np.mean(differences) / spread)
    pooled_variance = (
        (len(a) - 1) * float(np.var(a, ddof=1))
        + (len(b) - 1) * float(np.var(b, ddof=1))
    ) / (len(a) + len(b) - 2)
    spread = math.sqrt(pooled_variance)
    if spread == 0.0:
        return None
    return float((np.mean(a) - np.mean(b)) / spread)
