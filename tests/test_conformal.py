"""Tests for split conformal intervals and APS sets with real models."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import train_test_split

from ml_evaluation_toolkit import conformal


def test_conformal_quantile_finite_sample_rank():
    scores = np.arange(1, 101, dtype=float)
    qhat, rank, n = conformal.conformal_quantile(scores, 0.1)
    assert n == 100
    assert rank == 91  # ceil(101 * 0.9)
    assert qhat == 91.0


def test_conformal_quantile_too_small_calibration_is_infinite():
    qhat, rank, n = conformal.conformal_quantile([0.1, 0.2, 0.3], 0.1)
    assert rank == 4
    assert n == 3
    assert np.isinf(qhat)


def test_regression_intervals_known_width_and_coverage():
    rng = np.random.default_rng(0)
    y_cal = rng.normal(0, 1, size=500)
    model = conformal.SplitConformalRegressor(alpha=0.1)
    model.calibrate(y_cal, np.zeros(500))
    lower, upper = model.predict_interval(np.zeros(4))
    assert np.allclose(upper - lower, 2 * model.qhat_)
    assert np.allclose(lower, -model.qhat_)
    y_test = rng.normal(0, 1, size=2000)
    result = model.evaluate(y_test, np.zeros(2000))
    # Marginal coverage should sit near the 90 percent target.
    assert 0.86 < result["coverage"] < 0.94
    assert result["mean_width"] == pytest.approx(2 * model.qhat_)
    assert result["target_coverage"] == pytest.approx(0.9)
    assert result["interval_score"] > result["mean_width"]


def test_regression_with_real_ridge_model():
    x, y = make_regression(n_samples=900, n_features=5, noise=10.0,
                           random_state=2)
    x_train, x_rest, y_train, y_rest = train_test_split(
        x, y, test_size=0.6, random_state=2
    )
    x_cal, x_test, y_cal, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=3
    )
    ridge = Ridge().fit(x_train, y_train)
    model = conformal.SplitConformalRegressor(alpha=0.1)
    model.calibrate(y_cal, ridge.predict(x_cal))
    result = model.evaluate(y_test, ridge.predict(x_test))
    assert result["n"] == len(y_test)
    assert 0.82 < result["coverage"] < 0.97
    assert result["mean_width"] > 0
    assert result["calibration_too_small"] is False


def test_scaled_regression_intervals_follow_scale():
    model = conformal.SplitConformalRegressor(alpha=0.2)
    y_cal = np.array([1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 1.5, -1.5, 0.0, 3.0])
    scale_cal = np.ones(10)
    model.calibrate(y_cal, np.zeros(10), scale=scale_cal)
    lower, upper = model.predict_interval(
        np.array([0.0, 0.0]), scale=np.array([1.0, 3.0])
    )
    widths = upper - lower
    assert widths[1] == pytest.approx(3 * widths[0])
    with pytest.raises(ValueError, match="scale"):
        model.predict_interval(np.array([0.0]))


def test_unscaled_regressor_rejects_scale_at_prediction():
    model = conformal.SplitConformalRegressor(alpha=0.5)
    model.calibrate([0.0, 1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="without scale"):
        model.predict_interval([0.0], scale=[1.0])


def test_interval_metrics_known_values():
    result = conformal.interval_metrics(
        [0.0, 5.0, 10.0], [-1.0, 0.0, 0.0], [1.0, 4.0, 12.0], alpha=0.1
    )
    assert result["coverage"] == pytest.approx(2 / 3)
    assert result["mean_width"] == pytest.approx((2 + 4 + 12) / 3)
    assert result["above_rate"] == pytest.approx(1 / 3)
    # Miss by 1 at alpha 0.1 adds (2 / 0.1) * 1 = 20 to that row score.
    assert result["interval_score"] == pytest.approx((2 + 24 + 12) / 3)


def test_aps_scores_known_values():
    proba = np.array([[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]])
    scores = conformal.aps_scores(["a", "c"], proba, ["a", "b", "c"])
    assert scores[0] == pytest.approx(0.7)
    assert scores[1] == pytest.approx(0.5 + 0.3)


def test_classifier_sets_and_coverage_with_real_model():
    x, y = make_classification(
        n_samples=1200, n_features=8, n_informative=5, n_classes=3,
        n_clusters_per_class=1, random_state=4,
    )
    labels = [0, 1, 2]
    x_train, x_rest, y_train, y_rest = train_test_split(
        x, y, test_size=0.6, random_state=4
    )
    x_cal, x_test, y_cal, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=5
    )
    clf = LogisticRegression(max_iter=1000).fit(x_train, y_train)
    assert list(clf.classes_) == labels
    model = conformal.SplitConformalClassifier(alpha=0.1, seed=6)
    model.calibrate(y_cal, clf.predict_proba(x_cal), labels)
    sets = model.predict_sets(clf.predict_proba(x_test), seed=7)
    assert len(sets) == len(y_test)
    assert all(0 <= len(s) <= 3 for s in sets)
    result = model.evaluate(y_test, clf.predict_proba(x_test), seed=7)
    assert 0.84 < result["coverage"] < 0.97
    assert 0.0 <= result["empty_rate"] < 0.2
    assert 0.5 <= result["mean_set_size"] <= 3.0
    assert result["randomized"] is True
    assert len(result["per_class"]) == 3
    assert sum(entry["n"] for entry in result["per_class"]) == len(y_test)


def test_classifier_confident_model_gives_singletons():
    proba_cal = np.tile([0.98, 0.01, 0.01], (200, 1))
    y_cal = ["a"] * 200
    model = conformal.SplitConformalClassifier(alpha=0.1, randomized=False)
    model.calibrate(y_cal, proba_cal, ["a", "b", "c"])
    sets = model.predict_sets(np.array([[0.99, 0.005, 0.005],
                                        [0.34, 0.33, 0.33]]))
    assert sets[0] == ["a"]
    assert sets[1] == ["a", "b", "c"]


def test_classifier_too_small_calibration_returns_full_sets():
    model = conformal.SplitConformalClassifier(alpha=0.05)
    model.calibrate([0, 1], [[0.8, 0.2], [0.3, 0.7]], [0, 1])
    assert np.isinf(model.qhat_)
    assert model.predict_sets([[0.99, 0.01]]) == [[0, 1]]
    result = model.evaluate([0], [[0.99, 0.01]])
    assert result["calibration_too_small"] is True
    assert result["full_set_rate"] == 1.0


def test_conformal_validation():
    with pytest.raises(ValueError, match="alpha"):
        conformal.SplitConformalRegressor(alpha=0.0)
    with pytest.raises(ValueError, match="alpha"):
        conformal.SplitConformalClassifier(alpha=1.0)
    model = conformal.SplitConformalRegressor()
    with pytest.raises(RuntimeError, match="calibrate"):
        model.predict_interval([1.0])
    with pytest.raises(ValueError, match="finite"):
        model.calibrate([1.0, np.nan], [1.0, 1.0])
    with pytest.raises(ValueError, match="positive"):
        model.calibrate([1.0, 2.0], [1.0, 2.0], scale=[1.0, 0.0])
    clf = conformal.SplitConformalClassifier()
    with pytest.raises(RuntimeError, match="calibrate"):
        clf.predict_sets([[0.5, 0.5]])
    with pytest.raises(ValueError, match="invalid probabilities"):
        clf.calibrate([0, 1], [[0.9, 0.9], [0.2, 0.8]], [0, 1])
    with pytest.raises(ValueError, match="not in labels"):
        clf.calibrate([0, 2], [[0.9, 0.1], [0.2, 0.8]], [0, 1])
    with pytest.raises(ValueError, match="upper"):
        conformal.interval_metrics([1.0], [2.0], [1.0])
