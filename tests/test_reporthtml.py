"""Tests for the escaped light HTML report renderer."""

import pytest

from ml_evaluation_toolkit import reporthtml


def sample_sections():
    return [
        {
            "heading": "Model comparison",
            "summary": "Model B was compared with model A on shared rows.",
            "metrics": {
                "Accuracy A": 0.812345,
                "Accuracy B": 0.85,
                "Difference excludes zero": True,
                "Notes recorded": None,
            },
            "findings": [
                {"severity": "success", "message": "Coverage met the target"},
                {"severity": "warning", "message": "Minority class is small",
                 "detail": "Only 12 rows carry the minority label"},
                "Plain string finding",
            ],
            "notes": ["Coverage is marginal, not per subgroup."],
        },
        {
            "heading": "Per class results",
            "table": {
                "caption": "Precision and recall by class",
                "columns": ["Class", "Precision", "Recall", "Support"],
                "rows": [["cat", 0.9, 0.8, 40], ["dog", 0.75, 0.88, 35]],
            },
        },
    ]


def test_render_full_report_light_and_self_contained():
    document = reporthtml.render_html_report(
        "Evaluation report",
        sample_sections(),
        subtitle="Shared rows, paired comparison",
        generated_at="2026-12-28 04:30 WAT",
    )
    assert document.startswith("<!DOCTYPE html>")
    assert "Evaluation report" in document
    assert "0.812345" in document
    assert "Not available" in document
    assert "severity-warning" in document
    assert "Plain string finding" in document
    assert "<caption>Precision and recall by class</caption>" in document
    # Light only, no scripts, no external assets.
    assert "color-scheme: light" in document
    assert "background: #f4f6f9" in document
    assert "<script" not in document
    assert "http://" not in document and "https://" not in document
    assert "prefers-color-scheme: dark" not in document


def test_render_escapes_markup_everywhere():
    payload = '<script>alert("x")</script>'
    document = reporthtml.render_html_report(
        payload,
        [
            {
                "heading": payload,
                "summary": payload,
                "metrics": {payload: payload},
                "table": {"columns": [payload], "rows": [[payload]],
                          "caption": payload},
                "findings": [{"severity": "error", "message": payload,
                              "detail": payload}],
                "notes": [payload],
            }
        ],
        subtitle=payload,
        generated_at=payload,
    )
    assert "<script>" not in document
    assert "&lt;script&gt;" in document
    assert 'alert("x")' not in document
    assert "&quot;x&quot;" in document


def test_format_value_variants():
    assert reporthtml.format_value(None) == "Not available"
    assert reporthtml.format_value(True) == "Yes"
    assert reporthtml.format_value(False) == "No"
    assert reporthtml.format_value(0.123456789) == "0.123457"
    assert reporthtml.format_value(float("inf")) == "Infinity"
    assert reporthtml.format_value(float("nan")) == "Not available"
    assert reporthtml.format_value([1, "a"]) == "1, a"
    assert reporthtml.format_value([]) == "None recorded"
    assert reporthtml.format_value({"a": 1}) == "a: 1"


def test_heading_only_section_still_renders():
    document = reporthtml.render_html_report(
        "Report", [{"heading": "Nothing measured yet"}]
    )
    assert "Nothing measured yet" in document


def test_render_validation():
    with pytest.raises(ValueError, match="title"):
        reporthtml.render_html_report("", sample_sections())
    with pytest.raises(ValueError, match="sections"):
        reporthtml.render_html_report("Report", [])
    with pytest.raises(ValueError, match="unknown keys"):
        reporthtml.render_html_report(
            "Report", [{"heading": "H", "metric": {"a": 1}}]
        )
    with pytest.raises(ValueError, match="heading"):
        reporthtml.render_html_report("Report", [{"summary": "no heading"}])
    with pytest.raises(ValueError, match="severity"):
        reporthtml.render_html_report(
            "Report",
            [{"heading": "H",
              "findings": [{"severity": "fatal", "message": "boom"}]}],
        )
    with pytest.raises(ValueError, match="cells"):
        reporthtml.render_html_report(
            "Report",
            [{"heading": "H",
              "table": {"columns": ["a", "b"], "rows": [[1]]}}],
        )
    with pytest.raises(TypeError, match="metrics"):
        reporthtml.render_html_report(
            "Report", [{"heading": "H", "metrics": [("a", 1)]}]
        )


def test_write_html_report_and_overwrite_guard(tmp_path):
    destination = tmp_path / "nested" / "report.html"
    written = reporthtml.write_html_report(
        destination, "Evaluation report", sample_sections()
    )
    assert written == destination
    assert destination.read_text(encoding="utf-8").startswith("<!DOCTYPE html>")
    with pytest.raises(FileExistsError):
        reporthtml.write_html_report(
            destination, "Evaluation report", sample_sections()
        )
    reporthtml.write_html_report(
        destination, "Updated report", sample_sections(), overwrite=True
    )
    assert "Updated report" in destination.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match=".html"):
        reporthtml.write_html_report(
            tmp_path / "report.txt", "Report", sample_sections()
        )
