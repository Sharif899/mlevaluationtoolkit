"""Tests for the mleval CLI, including end-to-end runs on the example data."""

import json
from pathlib import Path

import pytest

from ml_evaluation_toolkit import cli

EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"
BINARY = str(EXAMPLES / "binary_predictions.csv")
MULTICLASS = str(EXAMPLES / "multiclass_predictions.csv")
REGRESSION = str(EXAMPLES / "regression_predictions.csv")


def test_classify_text_output(capsys):
    cli.main(["classify", BINARY])
    out = capsys.readouterr().out
    assert "accuracy" in out
    assert "Confusion matrix" in out
    assert "0.840" in out  # accuracy on the binary example


def test_classify_json_output(capsys):
    cli.main(["classify", MULTICLASS, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["accuracy"] == pytest.approx(0.683, abs=0.001)
    assert payload["macro"]["f1"] == pytest.approx(0.623, abs=0.001)
    assert len(payload["per_class"]) == 3
    assert payload["labels"] == [0, 1, 2]


def test_classify_reports_low_recall_class(capsys):
    cli.main(["classify", MULTICLASS, "--json"])
    payload = json.loads(capsys.readouterr().out)
    by_label = {r["label"]: r for r in payload["per_class"]}
    assert by_label[2]["recall"] == pytest.approx(0.359, abs=0.001)


def test_calibrate_text_output(capsys):
    cli.main(["calibrate", BINARY])
    out = capsys.readouterr().out
    assert "ECE" in out
    assert "Brier" in out
    assert "temperature" in out
    assert "over-confident" in out


def test_calibrate_json_output(capsys):
    cli.main(["calibrate", BINARY, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["ece"] == pytest.approx(0.091, abs=0.001)
    assert payload["calibrated_ece"] < payload["ece"]
    assert payload["temperature"] > 1.0


def test_calibrate_without_proba_exits_2(tmp_path, capsys):
    path = tmp_path / "p.csv"
    path.write_text("y_true,y_pred\n0,0\n1,1\n")
    with pytest.raises(SystemExit) as exc:
        cli.main(["calibrate", str(path)])
    assert exc.value.code == 2


def test_calibrate_no_temp_flag(capsys):
    cli.main(["calibrate", BINARY, "--json", "--no-temp"])
    payload = json.loads(capsys.readouterr().out)
    assert "temperature" not in payload


def test_errors_text_output(capsys):
    cli.main(["errors", BINARY, "--slice-col", "group"])
    out = capsys.readouterr().out
    assert "1 -> 0: 16" in out
    assert "south" in out
    assert "north" in out


def test_errors_slice_shows_subgroup_gap(capsys):
    cli.main(["errors", BINARY, "--slice-col", "group", "--json"])
    payload = json.loads(capsys.readouterr().out)
    slices = {r["slice"]: r for r in payload["slices"]["slices"]}
    assert slices["south"]["error_rate"] > slices["north"]["error_rate"]
    assert slices["south"]["error_rate"] == pytest.approx(0.257, abs=0.001)


def test_errors_hard_examples_present(capsys):
    cli.main(["errors", MULTICLASS, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["hard_examples"]
    assert payload["confusion_pairs"][0]["true"] == 2
    assert payload["confusion_pairs"][0]["predicted"] == 1
    assert payload["confusion_pairs"][0]["count"] == 18


def test_report_binary_full(capsys):
    cli.main(["report", BINARY, "--slice-col", "group"])
    out = capsys.readouterr().out
    assert "Classification report" in out
    assert "Error analysis" in out
    assert "Calibration report" in out


def test_report_json_structure(capsys):
    cli.main(["report", MULTICLASS, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert set(payload) == {"classification", "errors", "calibration"}
    assert payload["errors"]["error_rate"] == pytest.approx(0.317, abs=0.001)


def test_regress_text_output(capsys):
    cli.main(["regress", REGRESSION, "--slice-col", "group"])
    out = capsys.readouterr().out
    assert "MAE" in out
    assert "R2" in out
    assert "rural" in out
    assert "urban" in out


def test_regress_json_values(capsys):
    cli.main(["regress", REGRESSION, "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["mae"] == pytest.approx(10.396, abs=0.001)
    assert payload["rmse"] == pytest.approx(14.143, abs=0.001)
    assert payload["r2"] == pytest.approx(0.989, abs=0.001)
    assert payload["mape_excluded_zero_true"] == 2


def test_report_auto_detects_regression(capsys):
    cli.main(["report", REGRESSION, "--slice-col", "group"])
    out = capsys.readouterr().out
    assert "Regression report" in out
    assert "Classification report" not in out


def test_report_jsonl_input(tmp_path, capsys):
    path = tmp_path / "p.jsonl"
    path.write_text(
        '{"y_true": 0, "y_pred": 0, "y_proba": 0.2}\n'
        '{"y_true": 1, "y_pred": 1, "y_proba": 0.9}\n'
        '{"y_true": 1, "y_pred": 0, "y_proba": 0.4}\n'
    )
    cli.main(["classify", str(path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["accuracy"] == pytest.approx(2 / 3)

def test_threshold_fairness_quality_commands(capsys):
    cli.main(["threshold", str(BINARY), "--json"]); assert '"youden"' in capsys.readouterr().out
    cli.main(["fairness", str(BINARY), "--slice-col", "group", "--json"]); assert '"demographic_parity"' in capsys.readouterr().out
    cli.main(["quality", str(BINARY), "--json"]); assert '"n_rows": 150' in capsys.readouterr().out

def test_compare_and_drift_commands(capsys):
    cli.main(["compare", str(BINARY), str(BINARY), "--bootstrap", "100", "--json"]); assert '"agreement"' in capsys.readouterr().out
    cli.main(["drift", str(BINARY), str(BINARY), "--column", "y_proba", "--json"]); assert '"wasserstein_distance"' in capsys.readouterr().out


def test_quality_command_excludes_prediction_outputs_from_leakage(tmp_path, capsys):
    # Codex PR1 flag: a perfect y_pred is a model output, not leakage.
    rows = []
    for i in range(100):
        y = i % 2
        rows.append(
            {"y_true": y, "y_pred": y, "y_proba": 0.1 + 0.8 * y,
             "proba_0": 0.9 - 0.8 * y, "proba_1": 0.1 + 0.8 * y,
             "leaky_feature": y, "group": "a"}
        )
    path = tmp_path / "perfect.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    cli.main(["quality", str(path), "--json"])
    payload = json.loads(capsys.readouterr().out)
    suspects = [s["column"] for s in payload["leakage_suspects"]]
    assert "y_pred" not in suspects
    assert "y_proba" not in suspects
    assert "proba_0" not in suspects and "proba_1" not in suspects
    assert "leaky_feature" in suspects  # real leakage still caught
    assert payload["leakage_excluded_columns"] == [
        "y_pred", "y_proba", "proba_0", "proba_1"
    ]


def test_drift_command_preserves_categorical_nulls(tmp_path, capsys):
    # Codex PR1 flag: astype(str) turned nulls into "nan"/"<NA>"
    # categories and hid the missing rate shift.
    def write(name, groups):
        path = tmp_path / name
        path.write_text(
            "\n".join(
                json.dumps({"y_true": i % 2, "y_pred": i % 2, "group": g})
                for i, g in enumerate(groups)
            ) + "\n"
        )
        return str(path)

    ref = write("ref.jsonl", ["a", "b", "a", "b"])
    cur = write("cur.jsonl", ["a", None, None, "b"])
    cli.main(["drift", ref, cur, "--column", "group", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["missing"]["missing_reference"] == 0
    assert payload["missing"]["missing_current"] == 2
    assert payload["missing"]["current_rate"] == pytest.approx(0.5)
    categories = [row["category"] for row in payload["categories"]]
    assert "nan" not in categories and "<NA>" not in categories
    assert "None" not in categories
