"""Tests for statistical inference, checked against known values."""

import math

import numpy as np
import pytest

from ml_evaluation_toolkit import inference

VALUES = np.arange(1.0, 101.0)


def accuracy(y_true, y_pred):
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def test_bootstrap_mean_interval_brackets_estimate():
    result = inference.bootstrap_ci(VALUES, n_resamples=1000, seed=7)
    assert result["estimate"] == pytest.approx(50.5)
    assert result["lower"] < 50.5 < result["upper"]
    assert result["n"] == 100
    assert result["standard_error"] == pytest.approx(2.87, abs=0.25)


def test_bootstrap_is_deterministic_for_a_seed():
    first = inference.bootstrap_ci(VALUES, n_resamples=500, seed=42)
    second = inference.bootstrap_ci(VALUES, n_resamples=500, seed=42)
    assert first == second
    other = inference.bootstrap_ci(VALUES, n_resamples=500, seed=43)
    assert (first["lower"], first["upper"]) != (other["lower"], other["upper"])


def test_bootstrap_higher_confidence_is_wider():
    narrow = inference.bootstrap_ci(VALUES, confidence=0.80, n_resamples=1000, seed=1)
    wide = inference.bootstrap_ci(VALUES, confidence=0.99, n_resamples=1000, seed=1)
    assert wide["lower"] < narrow["lower"]
    assert wide["upper"] > narrow["upper"]


def test_bootstrap_basic_method_reflects_percentile_interval():
    percentile = inference.bootstrap_ci(VALUES, n_resamples=1000, seed=3)
    basic = inference.bootstrap_ci(VALUES, n_resamples=1000, seed=3, method="basic")
    assert basic["lower"] == pytest.approx(2 * 50.5 - percentile["upper"])
    assert basic["upper"] == pytest.approx(2 * 50.5 - percentile["lower"])


def test_bootstrap_callable_and_named_statistics():
    median = inference.bootstrap_ci(VALUES, statistic="median", n_resamples=500, seed=0)
    assert median["estimate"] == pytest.approx(50.5)
    trimmed = inference.bootstrap_ci(
        VALUES,
        statistic=lambda values: float(np.mean(np.sort(values)[5:-5])),
        n_resamples=500,
        seed=0,
    )
    assert trimmed["estimate"] == pytest.approx(50.5)
    assert trimmed["lower"] < trimmed["upper"]


def test_bootstrap_constant_values_give_point_interval():
    result = inference.bootstrap_ci([4.0] * 20, n_resamples=200, seed=0)
    assert result["lower"] == result["upper"] == 4.0
    assert result["standard_error"] == 0.0


def test_bootstrap_metric_ci_for_accuracy():
    y_true = [0, 1] * 50
    y_pred = [0, 1] * 40 + [1, 0] * 10
    result = inference.bootstrap_metric_ci(y_true, y_pred, accuracy, n_resamples=500, seed=5)
    assert result["estimate"] == pytest.approx(0.8)
    assert result["lower"] < 0.8 < result["upper"]


def test_bootstrap_difference_ci_paired_identical_models():
    y_true = [0, 1, 1, 0, 1, 0] * 10
    y_pred = [0, 1, 0, 0, 1, 1] * 10
    result = inference.bootstrap_difference_ci(
        y_true, y_pred, y_pred, accuracy, n_resamples=500, seed=5
    )
    assert result["estimate"] == 0.0
    assert result["lower"] == result["upper"] == 0.0
    assert result["excludes_zero"] is False


def test_bootstrap_difference_ci_clear_winner_excludes_zero():
    y_true = [0, 1] * 100
    perfect = list(y_true)
    coin = [0, 0, 1, 1] * 50
    result = inference.bootstrap_difference_ci(
        y_true, perfect, coin, accuracy, n_resamples=500, seed=5
    )
    assert result["estimate"] == pytest.approx(0.5)
    assert result["lower"] > 0.0
    assert result["excludes_zero"] is True


def test_wilson_interval_known_values():
    result = inference.wilson_interval(40, 100)
    assert result["estimate"] == pytest.approx(0.4)
    assert result["lower"] == pytest.approx(0.3094, abs=1e-4)
    assert result["upper"] == pytest.approx(0.4980, abs=1e-4)


def test_wilson_interval_at_boundaries_stays_in_range():
    zero = inference.wilson_interval(0, 10)
    assert zero["lower"] == pytest.approx(0.0, abs=1e-9)
    assert zero["upper"] == pytest.approx(0.2775, abs=1e-4)
    full = inference.wilson_interval(10, 10)
    assert full["upper"] == pytest.approx(1.0, abs=1e-9)
    assert 0.0 < full["lower"] < 1.0


def test_wilson_interval_narrows_with_more_trials():
    small = inference.wilson_interval(40, 100)
    large = inference.wilson_interval(400, 1000)
    assert large["upper"] - large["lower"] < small["upper"] - small["lower"]


def test_mcnemar_exact_known_p_value():
    result = inference.mcnemar_from_counts(9, 1)
    assert result["discordant"] == 10
    assert result["p_value"] == pytest.approx(22 / 1024)
    assert result["odds_ratio"] == pytest.approx(9.0)


def test_mcnemar_one_sided_alternatives():
    greater = inference.mcnemar_from_counts(9, 1, alternative="greater")
    less = inference.mcnemar_from_counts(9, 1, alternative="less")
    assert greater["p_value"] == pytest.approx(11 / 1024)
    assert less["p_value"] == pytest.approx(1023 / 1024)


def test_mcnemar_no_discordant_pairs():
    result = inference.mcnemar_from_counts(0, 0)
    assert result["p_value"] == 1.0
    assert result["odds_ratio"] is None


def test_mcnemar_from_predictions_counts_only_discordant():
    y_true = [1] * 20
    pred_a = [1] * 18 + [0] * 2
    pred_b = [1] * 10 + [0] * 10
    result = inference.mcnemar_exact(y_true, pred_a, pred_b)
    assert result["b"] == 8
    assert result["c"] == 0
    assert result["accuracy_a"] == pytest.approx(0.9)
    assert result["accuracy_difference"] == pytest.approx(0.4)
    assert result["p_value"] == pytest.approx(2 / 256)


def test_mcnemar_large_counts_stay_stable():
    result = inference.mcnemar_from_counts(600, 400)
    assert 0.0 < result["p_value"] < 0.001


def test_paired_permutation_exact_known_p_value():
    result = inference.paired_permutation_test([2, 3, 4], [1, 1, 1])
    assert result["exact"] is True
    assert result["n_permutations"] == 8
    assert result["observed_mean_difference"] == pytest.approx(2.0)
    assert result["p_value"] == pytest.approx(0.25)


def test_paired_permutation_one_sided_and_zero_difference():
    greater = inference.paired_permutation_test(
        [2, 3, 4], [1, 1, 1], alternative="greater"
    )
    assert greater["p_value"] == pytest.approx(0.125)
    identical = inference.paired_permutation_test([1, 2, 3], [1, 2, 3])
    assert identical["p_value"] == 1.0


def test_paired_permutation_simulated_is_deterministic_and_never_zero():
    rng = np.random.default_rng(0)
    a = rng.normal(1.0, 0.1, size=40)
    b = rng.normal(0.0, 0.1, size=40)
    first = inference.paired_permutation_test(a, b, n_resamples=1000, seed=9)
    second = inference.paired_permutation_test(a, b, n_resamples=1000, seed=9)
    assert first == second
    assert first["exact"] is False
    assert first["p_value"] == pytest.approx(1 / 1001)


def test_cohen_h_known_values():
    assert inference.cohen_h(0.5, 0.5) == 0.0
    assert inference.cohen_h(0.6, 0.4) == pytest.approx(0.4027, abs=1e-4)
    assert inference.cohen_h(0.4, 0.6) == pytest.approx(-0.4027, abs=1e-4)
    assert inference.cohen_h(1.0, 0.0) == pytest.approx(math.pi)


def test_cohen_d_pooled_known_value():
    assert inference.cohen_d([2, 4, 6], [1, 2, 3]) == pytest.approx(1.2649, abs=1e-4)
    assert inference.cohen_d([1, 2, 3], [2, 4, 6]) == pytest.approx(-1.2649, abs=1e-4)


def test_cohen_d_paired_uses_difference_spread():
    assert inference.cohen_d([3, 5], [1, 2], paired=True) == pytest.approx(
        3.5355, abs=1e-4
    )


def test_cohen_d_zero_spread_returns_none():
    assert inference.cohen_d([2, 2, 2], [2, 2, 2]) is None
    assert inference.cohen_d([3, 3], [1, 1], paired=True) is None


@pytest.mark.parametrize(
    "call",
    [
        lambda: inference.bootstrap_ci([1.0]),
        lambda: inference.bootstrap_ci([1.0, float("nan")]),
        lambda: inference.bootstrap_ci(VALUES, confidence=1.0),
        lambda: inference.bootstrap_ci(VALUES, confidence=0.0),
        lambda: inference.bootstrap_ci(VALUES, n_resamples=10),
        lambda: inference.bootstrap_ci(VALUES, seed=-1),
        lambda: inference.bootstrap_ci(VALUES, statistic="mode"),
        lambda: inference.bootstrap_ci(VALUES, method="studentised"),
        lambda: inference.bootstrap_metric_ci([0, 1], [0], accuracy),
        lambda: inference.bootstrap_metric_ci([0, 1], [0, 1], "accuracy"),
        lambda: inference.wilson_interval(11, 10),
        lambda: inference.wilson_interval(1.5, 10),
        lambda: inference.wilson_interval(0, 0),
        lambda: inference.mcnemar_from_counts(-1, 2),
        lambda: inference.mcnemar_from_counts(1, 2, alternative="sideways"),
        lambda: inference.mcnemar_exact([0, 1], [0], [0, 1]),
        lambda: inference.paired_permutation_test([1, 2], [1]),
        lambda: inference.paired_permutation_test([1, float("inf")], [1, 2]),
        lambda: inference.paired_permutation_test(list(range(25)), [0] * 25, exact=True),
        lambda: inference.cohen_h(1.2, 0.5),
        lambda: inference.cohen_h(0.5, -0.1),
        lambda: inference.cohen_d([1], [1, 2]),
        lambda: inference.cohen_d([1, 2], [1, 2, 3], paired=True),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()
