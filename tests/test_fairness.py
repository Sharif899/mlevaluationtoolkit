"""Tests for group fairness metrics against hand built counts."""

import pytest

from ml_evaluation_toolkit import fairness


def expand(group, tp, fn, fp, tn):
    y_true = [1] * (tp + fn) + [0] * (fp + tn)
    y_pred = [1] * tp + [0] * fn + [1] * fp + [0] * tn
    return y_true, y_pred, [group] * (tp + fn + fp + tn)


def build(*parts):
    y_true, y_pred, groups = [], [], []
    for part in parts:
        true_part, pred_part, group_part = expand(*part)
        y_true += true_part
        y_pred += pred_part
        groups += group_part
    return y_true, y_pred, groups


# Group a: selection 0.50, true positive rate 0.80, false positive rate
# 0.20, precision 0.80. Group b: selection 0.25, true positive rate
# 0.50, false positive rate 5/60, precision 0.80. Group c is tiny.
Y_TRUE, Y_PRED, GROUPS = build(
    ("a", 40, 10, 10, 40),
    ("b", 20, 20, 5, 55),
    ("c", 1, 0, 0, 1),
)


def test_group_metrics_known_rates():
    report = fairness.group_metrics(Y_TRUE, Y_PRED, GROUPS, min_support=30)
    by_group = {row["group"]: row for row in report["groups"]}
    a = by_group["a"]
    assert a["n"] == 100
    assert (a["tp"], a["fn"], a["fp"], a["tn"]) == (40, 10, 10, 40)
    assert a["prevalence"] == pytest.approx(0.5)
    assert a["selection_rate"] == pytest.approx(0.5)
    assert a["true_positive_rate"] == pytest.approx(0.8)
    assert a["false_positive_rate"] == pytest.approx(0.2)
    assert a["precision"] == pytest.approx(0.8)
    assert a["meets_min_support"] is True
    assert by_group["c"]["meets_min_support"] is False
    assert report["n"] == 202


def test_group_metrics_sorted_and_overall():
    report = fairness.group_metrics(Y_TRUE, Y_PRED, GROUPS, min_support=1)
    assert [row["group"] for row in report["groups"]] == ["a", "b", "c"]
    assert report["overall"]["selection_rate"] == pytest.approx(76 / 202)


def test_undefined_rates_are_none_not_zero():
    y_true, y_pred, groups = build(("a", 0, 0, 5, 5), ("b", 5, 5, 0, 0))
    report = fairness.group_metrics(y_true, y_pred, groups, min_support=1)
    by_group = {row["group"]: row for row in report["groups"]}
    assert by_group["a"]["true_positive_rate"] is None
    assert by_group["b"]["false_positive_rate"] is None
    assert by_group["b"]["negative_predictive_value"] == pytest.approx(0.0)


def test_demographic_parity_difference_ratio_and_exclusion():
    result = fairness.demographic_parity(Y_TRUE, Y_PRED, GROUPS, min_support=30)
    assert result["difference"] == pytest.approx(0.25)
    assert result["ratio"] == pytest.approx(0.5)
    assert result["below_four_fifths"] is True
    assert result["eligible_groups"] == ["a", "b"]
    assert result["excluded_groups"] == ["c"]


def test_equal_opportunity_difference():
    result = fairness.equal_opportunity(Y_TRUE, Y_PRED, GROUPS, min_support=30)
    assert result["difference"] == pytest.approx(0.3)
    assert result["values"]["b"] == pytest.approx(0.5)


def test_equalized_odds_reports_both_components():
    result = fairness.equalized_odds(Y_TRUE, Y_PRED, GROUPS, min_support=30)
    assert result["true_positive_rate"]["difference"] == pytest.approx(0.3)
    assert result["false_positive_rate"]["difference"] == pytest.approx(0.2 - 5 / 60)
    assert result["difference"] == pytest.approx(0.3)


def test_predictive_parity_can_hold_while_other_criteria_fail():
    result = fairness.predictive_parity(Y_TRUE, Y_PRED, GROUPS, min_support=30)
    assert result["difference"] == pytest.approx(0.0)
    assert result["ratio"] == pytest.approx(1.0)


def test_min_support_one_includes_small_group():
    result = fairness.demographic_parity(Y_TRUE, Y_PRED, GROUPS, min_support=1)
    assert result["excluded_groups"] == []
    assert result["values"]["c"] == pytest.approx(0.5)
    assert result["difference"] == pytest.approx(0.25)


def test_fewer_than_two_eligible_groups_reports_no_disparity():
    result = fairness.demographic_parity(Y_TRUE, Y_PRED, GROUPS, min_support=1000)
    assert result["difference"] is None
    assert result["ratio"] is None
    assert result["below_four_fifths"] is None
    assert set(result["excluded_groups"]) == {"a", "b", "c"}


def test_group_with_no_positives_excluded_from_equal_opportunity_by_name():
    y_true, y_pred, groups = build(("a", 40, 10, 10, 40), ("b", 0, 0, 5, 45))
    result = fairness.equal_opportunity(y_true, y_pred, groups, min_support=30)
    assert result["difference"] is None
    assert result["excluded_groups"] == ["b"]


def test_group_disparities_against_reference():
    result = fairness.group_disparities(
        Y_TRUE, Y_PRED, GROUPS, reference_group="a", min_support=30
    )
    by_group = {row["group"]: row for row in result["groups"]}
    b_selection = by_group["b"]["comparisons"]["selection_rate"]
    assert b_selection["value"] == pytest.approx(0.25)
    assert b_selection["reference_value"] == pytest.approx(0.5)
    assert b_selection["difference"] == pytest.approx(-0.25)
    assert b_selection["ratio"] == pytest.approx(0.5)
    assert by_group["c"]["meets_min_support"] is False
    a_tpr = by_group["a"]["comparisons"]["true_positive_rate"]
    assert a_tpr["ratio"] == pytest.approx(1.0)


def test_group_disparities_reference_must_exist_and_meet_support():
    with pytest.raises(ValueError):
        fairness.group_disparities(Y_TRUE, Y_PRED, GROUPS, reference_group="z")
    with pytest.raises(ValueError):
        fairness.group_disparities(
            Y_TRUE, Y_PRED, GROUPS, reference_group="c", min_support=30
        )


def test_intersectional_tuple_groups():
    y_true = [1, 0, 1, 0, 1, 0]
    y_pred = [1, 0, 0, 0, 1, 1]
    groups = [("north", "young")] * 3 + [("south", "old")] * 3
    report = fairness.group_metrics(y_true, y_pred, groups, min_support=1)
    assert {row["group"] for row in report["groups"]} == {
        ("north", "young"),
        ("south", "old"),
    }


def test_fairness_summary_contains_every_criterion():
    summary = fairness.fairness_summary(
        Y_TRUE, Y_PRED, GROUPS, min_support=30, reference_group="a"
    )
    assert set(summary) == {
        "group_metrics",
        "demographic_parity",
        "equal_opportunity",
        "equalized_odds",
        "predictive_parity",
        "group_disparities",
    }
    assert summary["demographic_parity"]["difference"] == pytest.approx(0.25)


def test_identical_groups_have_zero_disparity_everywhere():
    y_true, y_pred, groups = build(("a", 40, 10, 10, 40), ("b", 40, 10, 10, 40))
    summary = fairness.fairness_summary(y_true, y_pred, groups, min_support=30)
    assert summary["demographic_parity"]["difference"] == 0.0
    assert summary["equal_opportunity"]["difference"] == 0.0
    assert summary["equalized_odds"]["difference"] == 0.0
    assert summary["predictive_parity"]["difference"] == 0.0


@pytest.mark.parametrize(
    "call",
    [
        lambda: fairness.group_metrics([0, 2], [0, 1], ["a", "b"]),
        lambda: fairness.group_metrics([0, 1], [0, 1], ["a"]),
        lambda: fairness.group_metrics([], [], []),
        lambda: fairness.group_metrics([0, 1], [0, 1], ["a", None]),
        lambda: fairness.group_metrics([0, 1], [0, 1], ["a", float("nan")]),
        lambda: fairness.group_metrics([0, 1], [0, 1], ["a", ["b"]]),
        lambda: fairness.group_metrics(Y_TRUE, Y_PRED, GROUPS, min_support=0),
        lambda: fairness.group_metrics(Y_TRUE, Y_PRED, GROUPS, min_support=2.5),
        lambda: fairness.demographic_parity([0, 1], [0], ["a", "b"]),
    ],
)
def test_invalid_inputs_raise(call):
    with pytest.raises(ValueError):
        call()
