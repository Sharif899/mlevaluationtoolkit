"""Tests for paired model comparison, cross checked with scikit learn."""

import numpy as np
import pytest
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
)

from ml_evaluation_toolkit import compare

rng = np.random.default_rng(7)
Y_TRUE = rng.integers(0, 3, size=300)
PRED_A = np.where(rng.random(300) < 0.75, Y_TRUE, rng.integers(0, 3, size=300))
PRED_B = np.where(rng.random(300) < 0.85, Y_TRUE, rng.integers(0, 3, size=300))


def test_agreement_known_values():
    result = compare.agreement([0, 1, 1, 0], [0, 1, 0, 0])
    assert result["agree"] == 3
    assert result["agreement_rate"] == pytest.approx(0.75)
    assert result["both_predicted"] == {"0": 2, "1": 1}


def test_kappa_matches_sklearn():
    assert compare.cohens_kappa(PRED_A, PRED_B) == pytest.approx(
        cohen_kappa_score(PRED_A, PRED_B)
    )
    assert compare.cohens_kappa(PRED_A, PRED_A) == pytest.approx(1.0)


def test_kappa_single_identical_label():
    assert compare.cohens_kappa([1, 1, 1], [1, 1, 1]) == 1.0


def test_win_loss_counts_and_accuracies():
    y_true = [0, 0, 1, 1, 1]
    a = [0, 1, 1, 0, 1]
    b = [0, 0, 1, 1, 0]
    result = compare.win_loss(y_true, a, b)
    assert result["both_correct"] == 2
    assert result["a_only_correct"] == 1
    assert result["b_only_correct"] == 2
    assert result["both_wrong"] == 0
    assert result["accuracy_a"] == pytest.approx(accuracy_score(y_true, a))
    assert result["accuracy_b"] == pytest.approx(accuracy_score(y_true, b))
    assert result["accuracy_difference"] == pytest.approx(0.2)


def test_mcnemar_exact_known_value():
    # 9 discordant rows favour B and 1 favours A.
    y_true = [0] * 20
    a = [0] * 10 + [1] * 9 + [0]
    b = [0] * 10 + [0] * 9 + [1]
    result = compare.mcnemar_test(y_true, a, b)
    assert result["a_only_correct"] == 1
    assert result["b_only_correct"] == 9
    assert result["method"] == "exact"
    # Two sided binomial: 2 * (C(10,0) + C(10,1)) / 2**10 = 22/1024.
    assert result["p_value"] == pytest.approx(22 / 1024)


def test_mcnemar_no_discordant_rows():
    result = compare.mcnemar_test([0, 1], [0, 0], [0, 0])
    assert result["discordant"] == 0
    assert result["p_value"] == 1.0


def test_mcnemar_large_sample_uses_chi2_continuity():
    y_true = np.zeros(200, dtype=int)
    a = np.array([0] * 100 + [1] * 80 + [0] * 20)
    b = np.array([0] * 100 + [0] * 80 + [1] * 20)
    result = compare.mcnemar_test(y_true, a, b)
    assert result["method"] == "chi2_continuity"
    assert result["p_value"] < 0.001
    assert result["p_value_exact"] < 0.001
    forced = compare.mcnemar_test(y_true, a, b, method="chi2")
    assert forced["chi2_statistic"] == pytest.approx(36.0)


def test_paired_bootstrap_accuracy_difference_and_reproducibility():
    first = compare.paired_bootstrap(
        Y_TRUE, PRED_A, PRED_B, n_resamples=1000, seed=42
    )
    second = compare.paired_bootstrap(
        Y_TRUE, PRED_A, PRED_B, n_resamples=1000, seed=42
    )
    assert first == second
    assert first["score_a"] == pytest.approx(accuracy_score(Y_TRUE, PRED_A))
    assert first["score_b"] == pytest.approx(accuracy_score(Y_TRUE, PRED_B))
    assert first["difference"] == pytest.approx(first["score_b"] - first["score_a"])
    assert first["ci_lower"] <= first["difference"] <= first["ci_upper"]
    assert first["standard_error"] > 0
    assert 0 < first["p_value"] <= 1


def test_paired_bootstrap_identical_models():
    result = compare.paired_bootstrap(
        Y_TRUE, PRED_A, PRED_A, n_resamples=500, seed=1
    )
    assert result["difference"] == 0.0
    assert result["ci_lower"] == 0.0
    assert result["ci_upper"] == 0.0
    assert result["p_value"] == 1.0
    assert result["difference_excludes_zero"] is False


def test_paired_bootstrap_clear_winner_excludes_zero():
    y_true = np.tile([0, 1], 100)
    weak = np.zeros(200, dtype=int)
    strong = y_true.copy()
    strong[:10] = 1 - strong[:10]
    result = compare.paired_bootstrap(
        y_true, weak, strong, n_resamples=1000, seed=5
    )
    assert result["difference"] == pytest.approx(0.45)
    assert result["ci_lower"] > 0
    assert result["difference_excludes_zero"] is True


def test_paired_bootstrap_other_metrics_match_sklearn():
    balanced = compare.paired_bootstrap(
        Y_TRUE, PRED_A, PRED_B, metric="balanced_accuracy",
        n_resamples=200, seed=3,
    )
    assert balanced["score_a"] == pytest.approx(
        balanced_accuracy_score(Y_TRUE, PRED_A)
    )
    macro = compare.paired_bootstrap(
        Y_TRUE, PRED_A, PRED_B, metric="macro_f1", n_resamples=200, seed=3
    )
    assert macro["score_b"] == pytest.approx(
        f1_score(Y_TRUE, PRED_B, average="macro")
    )


def test_paired_bootstrap_callable_metric():
    def negative_error_rate(y_true, y_pred):
        return -float((y_true != y_pred).mean())

    result = compare.paired_bootstrap(
        Y_TRUE, PRED_A, PRED_B, metric=negative_error_rate,
        n_resamples=200, seed=9,
    )
    assert result["metric"] == "negative_error_rate"
    assert result["difference"] == pytest.approx(
        accuracy_score(Y_TRUE, PRED_B) - accuracy_score(Y_TRUE, PRED_A)
    )


def test_compare_models_summary_and_skip_bootstrap():
    summary = compare.compare_models(
        Y_TRUE, PRED_A, PRED_B, n_resamples=500, seed=11
    )
    assert summary["n"] == 300
    assert summary["cohens_kappa"] == pytest.approx(
        cohen_kappa_score(PRED_A, PRED_B)
    )
    assert summary["bootstrap"]["difference"] == pytest.approx(
        summary["win_loss"]["accuracy_difference"]
    )
    small = compare.compare_models([0, 1, 1], [0, 1, 0], [0, 1, 1],
                                   n_resamples=0)
    assert small["bootstrap"] is None


def test_compare_validation():
    with pytest.raises(ValueError):
        compare.agreement([0, 1], [0])
    with pytest.raises(ValueError):
        compare.win_loss([], [], [])
    with pytest.raises(ValueError, match="missing"):
        compare.win_loss([0, None], [0, 1], [0, 1])
    with pytest.raises(ValueError, match="method"):
        compare.mcnemar_test([0, 1], [0, 1], [0, 0], method="t_test")
    with pytest.raises(ValueError, match="at least 10"):
        compare.paired_bootstrap([0, 1], [0, 1], [0, 0])
    with pytest.raises(ValueError, match="n_resamples"):
        compare.paired_bootstrap(Y_TRUE, PRED_A, PRED_B, n_resamples=50)
    with pytest.raises(ValueError, match="confidence"):
        compare.paired_bootstrap(Y_TRUE, PRED_A, PRED_B, confidence=1.0)
    with pytest.raises(ValueError, match="metric"):
        compare.paired_bootstrap(Y_TRUE, PRED_A, PRED_B, metric="roc_auc")
    with pytest.raises(TypeError):
        compare.paired_bootstrap(Y_TRUE, PRED_A, PRED_B, metric=3)
