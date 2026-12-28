"""Tests for drift metrics: hand values, brute force, validation."""

import math

import numpy as np
import pandas as pd
import pytest

from ml_evaluation_toolkit import drift

rng = np.random.default_rng(7)
REF = rng.normal(0.0, 1.0, size=800)
CUR_SHIFTED = rng.normal(0.8, 1.3, size=600)


# ---------------------------------------------------------------------------
# PSI
# ---------------------------------------------------------------------------

def test_psi_identical_samples_is_zero():
    assert drift.population_stability_index(REF, REF.copy()) == pytest.approx(0.0)


def test_psi_known_binary_value():
    # Reference 50/50, current 90/10 over the two values.
    reference = [0] * 50 + [1] * 50
    current = [0] * 90 + [1] * 10
    expected = 0.4 * math.log(0.9 / 0.5) + 0.4 * math.log(0.5 / 0.1)
    assert drift.population_stability_index(reference, current) == pytest.approx(
        expected
    )


def test_psi_explicit_edges_match_binary_case():
    reference = [0.0] * 50 + [10.0] * 50
    current = [0.0] * 90 + [10.0] * 10
    expected = 0.4 * math.log(1.8) + 0.4 * math.log(5.0)
    psi = drift.population_stability_index(
        reference, current, bins=[-np.inf, 5.0, np.inf]
    )
    assert psi == pytest.approx(expected)


def test_psi_detail_bins_sum_and_contributions():
    detail = drift.population_stability_index_detail(REF, CUR_SHIFTED, bins=10)
    assert detail["n_bins"] == 10
    assert sum(b["reference_proportion"] for b in detail["bins"]) == pytest.approx(1.0)
    assert sum(b["current_proportion"] for b in detail["bins"]) == pytest.approx(1.0)
    assert sum(b["contribution"] for b in detail["bins"]) == pytest.approx(
        detail["psi"]
    )
    assert detail["psi"] > 0.1  # a 0.8 sigma shift is not subtle


def test_psi_out_of_range_current_lands_in_outer_bins():
    # Current values far outside the reference range must be counted,
    # not dropped: PSI must be large, and proportions must still sum to 1.
    detail = drift.population_stability_index_detail(
        REF, np.full(100, 50.0), bins=10
    )
    assert sum(b["current_proportion"] for b in detail["bins"]) == pytest.approx(1.0)
    assert detail["bins"][-1]["current_proportion"] == pytest.approx(1.0)
    assert detail["psi"] > 1.0


def test_psi_constant_reference_detects_shift_both_ways():
    reference = [5.0] * 100
    assert drift.population_stability_index(reference, [5.0] * 100) == pytest.approx(0.0)
    above = drift.population_stability_index(reference, [5.0] * 50 + [9.0] * 50)
    below = drift.population_stability_index(reference, [5.0] * 50 + [1.0] * 50)
    assert above > 0.25
    assert above == pytest.approx(below)


def test_psi_ignores_missing_but_counts_them():
    detail = drift.population_stability_index_detail(
        [1.0, 2.0, 3.0, np.nan], [1.0, 2.0, 3.0, None]
    )
    assert detail["psi"] == pytest.approx(0.0)
    assert detail["missing_reference"] == 1
    assert detail["missing_current"] == 1
    assert detail["n_reference"] == 3


def test_categorical_psi_known_value():
    reference = ["a"] * 50 + ["b"] * 50
    current = ["a"] * 90 + ["b"] * 10
    expected = 0.4 * math.log(1.8) + 0.4 * math.log(5.0)
    assert drift.categorical_population_stability_index(
        reference, current
    ) == pytest.approx(expected)


def test_categorical_psi_new_category_is_penalised_not_dropped():
    reference = ["a"] * 100
    current = ["a"] * 50 + ["brand_new"] * 50
    psi = drift.categorical_population_stability_index(reference, current)
    assert psi > 1.0
    assert math.isfinite(psi)


# ---------------------------------------------------------------------------
# KS and Wasserstein, checked against brute force
# ---------------------------------------------------------------------------

def _brute_ks(reference, current):
    points = sorted(set(reference) | set(current))
    return max(
        abs(
            np.mean(np.asarray(reference) <= x)
            - np.mean(np.asarray(current) <= x)
        )
        for x in points
    )


def test_ks_known_value_and_location():
    result = drift.kolmogorov_smirnov([1, 2, 3], [2, 3, 4])
    assert result["statistic"] == pytest.approx(1 / 3)
    assert result["location"] == pytest.approx(1.0)  # first maximum
    assert result["reference_cdf"] == pytest.approx(1 / 3)
    assert result["current_cdf"] == pytest.approx(0.0)


def test_ks_matches_brute_force_and_bounds():
    assert drift.ks_statistic(REF, CUR_SHIFTED) == pytest.approx(
        _brute_ks(REF, CUR_SHIFTED)
    )
    assert drift.ks_statistic(REF, REF) == pytest.approx(0.0)
    assert drift.ks_statistic([0.0] * 10, [1.0] * 10) == pytest.approx(1.0)


def test_wasserstein_point_masses_and_identity():
    assert drift.wasserstein_distance([0, 0, 0], [3, 3]) == pytest.approx(3.0)
    assert drift.wasserstein_distance(REF, REF) == pytest.approx(0.0)
    assert drift.wasserstein_distance([5.0], [5.0]) == pytest.approx(0.0)


def test_wasserstein_known_unequal_sizes():
    # Reference all at 0; current half at 0, half at 10: CDF gap 0.5
    # over [0, 10] integrates to 5.
    assert drift.wasserstein_distance([0.0], [0.0, 10.0]) == pytest.approx(5.0)


def test_wasserstein_matches_sorted_pairing_for_equal_sizes():
    # For equal sample sizes W1 is the mean absolute difference of the
    # sorted samples: an independent computation of the same quantity.
    a = rng.normal(0, 1, size=300)
    b = rng.normal(1, 2, size=300)
    expected = float(np.mean(np.abs(np.sort(a) - np.sort(b))))
    assert drift.wasserstein_distance(a, b) == pytest.approx(expected)
    assert drift.wasserstein_distance(a, b) == pytest.approx(
        drift.wasserstein_distance(b, a)
    )


# ---------------------------------------------------------------------------
# Jensen-Shannon and total variation
# ---------------------------------------------------------------------------

def test_jensen_shannon_bounds_and_symmetry():
    assert drift.jensen_shannon_divergence([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0.0)
    assert drift.jensen_shannon_divergence([1, 0], [0, 1]) == pytest.approx(1.0)
    p, q = [0.2, 0.3, 0.5], [0.6, 0.1, 0.3]
    assert drift.jensen_shannon_divergence(p, q) == pytest.approx(
        drift.jensen_shannon_divergence(q, p)
    )
    assert drift.jensen_shannon_distance(p, q) == pytest.approx(
        math.sqrt(drift.jensen_shannon_divergence(p, q))
    )


def test_jensen_shannon_known_value():
    # p=(.5,.5), q=(1,0), m=(.75,.25), base 2.
    kl_p = 0.5 * math.log2(0.5 / 0.75) + 0.5 * math.log2(0.5 / 0.25)
    kl_q = math.log2(1.0 / 0.75)
    expected = 0.5 * kl_p + 0.5 * kl_q
    assert drift.jensen_shannon_divergence([0.5, 0.5], [1, 0]) == pytest.approx(
        expected
    )
    # Counts are normalised, so they give the same answer.
    assert drift.jensen_shannon_divergence([50, 50], [100, 0]) == pytest.approx(
        expected
    )


def test_jensen_shannon_samples_and_categorical():
    assert drift.jensen_shannon_divergence_samples(REF, REF) == pytest.approx(0.0)
    shifted = drift.jensen_shannon_divergence_samples(REF, CUR_SHIFTED)
    assert 0.0 < shifted < 1.0
    assert drift.jensen_shannon_divergence_categorical(
        ["a", "b"], ["a", "b"]
    ) == pytest.approx(0.0)
    assert drift.jensen_shannon_divergence_categorical(
        ["a", "a"], ["b", "b"]
    ) == pytest.approx(1.0)


def test_total_variation_known_value():
    # ref a=2/3 b=1/3; cur a=1/4 b=1/2 c=1/4; half L1 = 5/12.
    tvd = drift.total_variation_distance(["a", "a", "b"], ["a", "b", "b", "c"])
    assert tvd == pytest.approx(5 / 12)
    assert drift.total_variation_distance(["a", "b"], ["b", "a"]) == pytest.approx(0.0)
    assert drift.total_variation_distance(["a"], ["b"]) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Missing shift and summaries
# ---------------------------------------------------------------------------

def test_missing_rate_shift_known_values():
    result = drift.missing_rate_shift([1, None, 2, np.nan], [None, None, 3, 4])
    assert result["reference_rate"] == pytest.approx(0.5)
    assert result["current_rate"] == pytest.approx(0.5)
    assert result["difference"] == pytest.approx(0.0)
    assert result["ratio"] == pytest.approx(1.0)


def test_missing_rate_shift_from_zero_has_no_ratio():
    result = drift.missing_rate_shift([1, 2, 3], [1, None, pd.NA])
    assert result["reference_rate"] == 0.0
    assert result["current_rate"] == pytest.approx(2 / 3)
    assert result["difference"] == pytest.approx(2 / 3)
    assert result["ratio"] is None


def test_missing_rate_shift_nat_and_strings():
    result = drift.missing_rate_shift(
        ["a", "b"], [pd.NaT, "b"]
    )
    assert result["current_rate"] == pytest.approx(0.5)


def test_numeric_drift_summary_shape_and_direction():
    summary = drift.numeric_drift_summary(REF, CUR_SHIFTED)
    assert summary["n_reference"] == 800
    assert summary["n_current"] == 600
    assert summary["mean_shift"] > 0.5
    assert summary["mean_shift_over_reference_std"] > 0.5
    assert 0.0 < summary["ks_statistic"] < 1.0
    assert summary["wasserstein_distance"] > 0.5
    assert summary["wasserstein_over_reference_iqr"] is not None
    assert summary["missing"]["difference"] == pytest.approx(0.0)
    same = drift.numeric_drift_summary(REF, REF)
    assert same["psi"] == pytest.approx(0.0)
    assert same["ks_statistic"] == pytest.approx(0.0)
    assert same["wasserstein_distance"] == pytest.approx(0.0)


def test_numeric_summary_constant_reference_ratios_are_none():
    summary = drift.numeric_drift_summary([5.0] * 50, [5.0] * 25 + [6.0] * 25)
    assert summary["mean_shift_over_reference_std"] is None
    assert summary["wasserstein_over_reference_iqr"] is None
    assert summary["wasserstein_distance"] == pytest.approx(0.5)


def test_categorical_drift_summary_new_and_disappeared():
    summary = drift.categorical_drift_summary(
        ["a", "a", "b", "gone"], ["a", "b", "b", "new"]
    )
    assert summary["new_categories"] == ["new"]
    assert summary["disappeared_categories"] == ["gone"]
    assert 0.0 < summary["total_variation_distance"] <= 1.0
    rows = {r["category"]: r for r in summary["categories"]}
    assert rows["a"]["reference_proportion"] == pytest.approx(0.5)
    assert rows["a"]["current_proportion"] == pytest.approx(0.25)
    assert rows["new"]["reference_count"] == 0
    # Sorted by absolute difference, largest first.
    diffs = [abs(r["difference"]) for r in summary["categories"]]
    assert diffs == sorted(diffs, reverse=True)


def test_drift_is_deterministic():
    first = drift.numeric_drift_summary(REF, CUR_SHIFTED)
    second = drift.numeric_drift_summary(REF, CUR_SHIFTED)
    assert first["psi"] == second["psi"]
    assert first["ks_location"] == second["ks_location"]
    cat_first = drift.categorical_drift_summary(["b", "a", 1], ["a", 2, "b"])
    cat_second = drift.categorical_drift_summary(["b", "a", 1], ["a", 2, "b"])
    assert [r["category"] for r in cat_first["categories"]] == [
        r["category"] for r in cat_second["categories"]
    ]


def test_pandas_series_input():
    reference = pd.Series([1.0, 2.0, 3.0, np.nan])
    current = pd.Series([1.0, 2.0, 3.0, 4.0])
    assert drift.ks_statistic(reference, current) == pytest.approx(
        drift.ks_statistic([1.0, 2.0, 3.0], [1.0, 2.0, 3.0, 4.0])
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "reference,current",
    [
        ([], [1.0]),
        ([1.0], []),
        ([[1.0, 2.0]], [1.0]),
        (["a", "b"], [1.0, 2.0]),
        ([True, False], [True, True]),
        ([1.0, np.inf], [1.0, 2.0]),
        ([np.nan, None], [1.0, 2.0]),
        ("abc", [1.0]),
    ],
)
def test_numeric_validation(reference, current):
    with pytest.raises(ValueError):
        drift.population_stability_index(reference, current)


@pytest.mark.parametrize("bins", [1, 0, -3, True, [0.0, 1.0], [0.0, 0.0, 1.0],
                                  [0.0, np.nan, 1.0]])
def test_bins_validation(bins):
    with pytest.raises(ValueError):
        drift.population_stability_index([1.0, 2.0], [1.0, 3.0], bins=bins)


@pytest.mark.parametrize("epsilon", [0.0, 1.0, -0.1, "x"])
def test_epsilon_validation(epsilon):
    with pytest.raises(ValueError):
        drift.population_stability_index([1.0, 2.0], [1.0, 3.0], epsilon=epsilon)


@pytest.mark.parametrize(
    "p,q", [([0.5, 0.5], [1.0]), ([-0.1, 1.1], [0.5, 0.5]),
            ([0.0, 0.0], [0.5, 0.5]), ([np.nan, 1.0], [0.5, 0.5])]
)
def test_jensen_shannon_validation(p, q):
    with pytest.raises(ValueError):
        drift.jensen_shannon_divergence(p, q)


def test_categorical_validation():
    with pytest.raises(ValueError):
        drift.total_variation_distance([], ["a"])
    with pytest.raises(ValueError):
        drift.total_variation_distance([["unhashable"]], ["a"])
    with pytest.raises(ValueError):
        drift.total_variation_distance(["a", "b"], ["a"], labels=["a"])
    with pytest.raises(ValueError):
        drift.total_variation_distance(["a"], ["a"], labels=["a", "a"])
    with pytest.raises(ValueError):
        drift.jensen_shannon_divergence([0.5, 0.5], [0.5, 0.5], base=1)


def test_psi_explicit_finite_edges_keep_overflow_observations():
    # Codex PR1 flag: values outside finite explicit edges were dropped
    # by np.histogram, so a current sample entirely above the edges
    # scored near zero PSI. Overflow bins must count them.
    reference = np.linspace(0.0, 2.0, 101)
    current = np.full(100, 5.0)
    detail = drift.population_stability_index_detail(
        reference, current, bins=[0.0, 1.0, 2.0]
    )
    assert detail["n_bins"] == 4  # two explicit bins plus two overflow
    assert sum(b["reference_proportion"] for b in detail["bins"]) == pytest.approx(1.0)
    assert sum(b["current_proportion"] for b in detail["bins"]) == pytest.approx(1.0)
    assert detail["bins"][-1]["current_proportion"] == pytest.approx(1.0)
    assert detail["psi"] > 1.0
    below = drift.population_stability_index(
        reference, np.full(100, -5.0), bins=[0.0, 1.0, 2.0]
    )
    assert below > 1.0
    js = drift.jensen_shannon_divergence_samples(
        reference, current, bins=[0.0, 1.0, 2.0]
    )
    assert js > 0.4
