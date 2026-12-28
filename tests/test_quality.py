"""Tests for the data quality audit on crafted real frames."""

import numpy as np
import pandas as pd
import pytest

from ml_evaluation_toolkit import quality


def make_frame():
    return pd.DataFrame(
        {
            "age": [30, 41, 30, 41, 55, 55, 55, 55, 55, 55],
            "age_copy": [30.0, 41.0, 30.0, 41.0, 55.0, 55.0, 55.0, 55.0, 55.0, 55.0],
            "city": ["Lagos", "Abuja", "Lagos", "Abuja", "Kano", "Kano",
                     "Kano", "Kano", "Kano", "Kano"],
            "constant": [7] * 10,
            "mostly_missing": [1.0] + [None] * 9,
            "label": [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
            "label_copy": [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
        }
    )


def test_audit_reports_duplicates_missing_and_constant():
    report = quality.audit_dataframe(make_frame(), target="label")
    assert report["n_rows"] == 10
    # Rows 4 to 9 share every value except none differ, so they form a set.
    assert report["duplicates"]["rows_in_duplicate_sets"] >= 6
    assert report["duplicates"]["extra_copies"] >= 5
    profiles = {p["column"]: p for p in report["columns"]}
    assert profiles["mostly_missing"]["missing"] == 9
    assert profiles["mostly_missing"]["missing_rate"] == pytest.approx(0.9)
    assert profiles["constant"]["is_constant"] is True
    assert "constant" in report["constant_columns"]
    codes = {f["code"] for f in report["findings"]}
    assert {"duplicate_rows", "missing_values", "constant_column"} <= codes


def test_audit_flags_correlated_pair_and_leakage_suspect():
    report = quality.audit_dataframe(make_frame(), target="label")
    pairs = {(p["left"], p["right"]) for p in report["correlation"]["pairs"]}
    assert ("age", "age_copy") in pairs
    age_pair = next(p for p in report["correlation"]["pairs"] if p["left"] == "age")
    assert age_pair["correlation"] == pytest.approx(1.0)
    suspects = {s["column"] for s in report["leakage_suspects"]}
    assert "label_copy" in suspects
    suspect = next(s for s in report["leakage_suspects"] if s["column"] == "label_copy")
    assert suspect["target_match_rate"] == pytest.approx(1.0)
    assert any(f["code"] == "leakage_suspect" for f in report["findings"])


def test_audit_conflicting_duplicates():
    frame = pd.DataFrame(
        {
            "x": [1, 1, 2, 3],
            "z": ["a", "a", "b", "c"],
            "y": [0, 1, 1, 0],
        }
    )
    report = quality.audit_dataframe(frame, target="y")
    conflict = report["conflicting_duplicates"]
    assert conflict["checked"] is True
    assert conflict["groups"] == 1
    assert conflict["rows_involved"] == 2
    assert conflict["examples"][0]["features"] == {"x": 1, "z": "a"}
    assert sorted(conflict["examples"][0]["targets"]) == [0, 1]
    assert any(f["code"] == "conflicting_duplicates" for f in report["findings"])


def test_audit_without_target_says_what_was_not_checked():
    report = quality.audit_dataframe(make_frame().drop(columns=["label"]))
    assert report["imbalance"] is None
    assert report["conflicting_duplicates"]["checked"] is False
    assert report["leakage_suspects"] == []
    assert report["limits"]


def test_audit_imbalance_and_near_constant_and_infinite():
    frame = pd.DataFrame(
        {
            "score": [1.0, np.inf, 3.0, 4.0] + [5.0] * 96,
            "flag": ["yes"] * 99 + ["no"],
            "y": [0] * 95 + [1] * 5,
        }
    )
    report = quality.audit_dataframe(frame, target="y")
    imbalance = report["imbalance"]
    assert imbalance["majority_to_minority_ratio"] == pytest.approx(19.0)
    assert imbalance["minority_share"] == pytest.approx(0.05)
    assert imbalance["is_imbalanced"] is True
    assert "flag" in report["near_constant_columns"]
    profiles = {p["column"]: p for p in report["columns"]}
    assert profiles["score"]["infinite"] == 1


def test_class_imbalance_balanced_and_missing():
    result = quality.class_imbalance(["a", "b", "a", "b", None])
    assert result["n"] == 4
    assert result["missing"] == 1
    assert result["majority_to_minority_ratio"] == pytest.approx(1.0)
    assert result["normalised_entropy"] == pytest.approx(1.0)
    assert result["is_imbalanced"] is False


def test_class_imbalance_single_class():
    result = quality.class_imbalance([1, 1, 1])
    assert result["n_classes"] == 1
    assert result["normalised_entropy"] == 0.0


def test_probability_report_valid_multiclass():
    proba = np.array([[0.7, 0.3], [0.1, 0.9], [0.5, 0.5]])
    report = quality.probability_report(proba, labels=["no", "yes"])
    assert report["valid"] is True
    assert report["issues"] == []
    assert report["max_row_sum_deviation"] == pytest.approx(0.0)
    assert quality.validate_probabilities(proba)["valid"] is True


def test_probability_report_collects_value_problems():
    proba = np.array([[0.7, 0.7], [np.nan, 0.5], [1.2, -0.2], [0.0, 0.0]])
    report = quality.probability_report(proba)
    assert report["valid"] is False
    assert report["nonfinite_entries"] == 1
    assert report["entries_above_one"] == 1
    assert report["entries_below_zero"] == 1
    assert report["rows_with_bad_sum"] >= 2
    assert report["all_zero_rows"] == 1
    with pytest.raises(ValueError, match="invalid probabilities"):
        quality.validate_probabilities(proba)


def test_probability_report_one_dimensional():
    report = quality.probability_report([0.2, 0.8, 1.0])
    assert report["valid"] is True
    assert report["n_classes"] == 2
    bad = quality.probability_report([0.2, 1.4])
    assert bad["valid"] is False


def test_probability_structural_errors_raise():
    with pytest.raises(ValueError):
        quality.probability_report([])
    with pytest.raises(ValueError):
        quality.probability_report(np.zeros((3, 1)))
    with pytest.raises(ValueError):
        quality.probability_report(np.zeros((3, 2)), labels=["only"])
    with pytest.raises(ValueError):
        quality.probability_report(np.zeros((3, 3)), labels=["a", "a", "b"])


def test_audit_input_validation():
    with pytest.raises(TypeError):
        quality.audit_dataframe([[1, 2]])
    with pytest.raises(ValueError):
        quality.audit_dataframe(pd.DataFrame({"a": []}))
    with pytest.raises(ValueError, match="target"):
        quality.audit_dataframe(make_frame(), target="missing_column")
    duplicated = pd.DataFrame([[1, 2]], columns=["a", "a"])
    with pytest.raises(ValueError, match="duplicated column"):
        quality.audit_dataframe(duplicated)
    with pytest.raises(ValueError):
        quality.audit_dataframe(make_frame(), correlation_threshold=1.5)
    with pytest.raises(ValueError):
        quality.audit_dataframe(make_frame(), near_constant_threshold=0.2)


def test_audit_correlation_scan_skips_above_column_limit():
    frame = pd.DataFrame({f"x{i}": [float(i), float(i + 1), float(i + 2)]
                          for i in range(6)})
    report = quality.audit_dataframe(frame, max_correlation_columns=3)
    assert report["correlation"]["checked"] is False
    assert "skipped" in report["correlation"]["note"]


def test_audit_clean_frame_has_no_error_findings():
    rng = np.random.default_rng(3)
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=200),
            "z": rng.normal(size=200),
            "y": rng.integers(0, 2, size=200),
        }
    )
    report = quality.audit_dataframe(frame, target="y")
    assert [f for f in report["findings"] if f["severity"] == "error"] == []
    assert report["duplicates"]["extra_copies"] == 0


def test_audit_exclude_from_leakage_validation():
    df = pd.DataFrame({"y": [0, 1] * 10, "pred": [0, 1] * 10})
    report = quality.audit_dataframe(df, target="y", exclude_from_leakage=["pred"])
    assert report["leakage_suspects"] == []
    assert report["leakage_excluded_columns"] == ["pred"]
    with pytest.raises(ValueError):
        quality.audit_dataframe(df, target="y", exclude_from_leakage="pred")
    with pytest.raises(ValueError):
        quality.audit_dataframe(df, target="y", exclude_from_leakage=["nope"])
    with pytest.raises(ValueError):
        quality.audit_dataframe(df, target="y", exclude_from_leakage=["y"])
