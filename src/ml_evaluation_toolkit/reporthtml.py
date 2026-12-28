"""Escaped, light only HTML rendering of evaluation report sections.

The renderer takes plain dictionaries, typically assembled from the
other toolkit modules, and produces one self contained HTML document
with inline styles. There is no JavaScript and no external asset, so
the file opens offline and cannot run code from report content. Every
caller supplied string is escaped, including headings, labels, table
cells and finding text, so a label containing markup renders as text.

Honest limits: this module renders supplied values. It does not
recompute metrics, check that numbers came from the named model, or
judge whether a result is good. Unknown section keys raise instead of
being silently dropped, so a typo cannot hide part of a report.
"""

from __future__ import annotations

import html
import math
from pathlib import Path

__all__ = ["format_value", "render_html_report", "write_html_report"]

_SECTION_KEYS = {"heading", "summary", "metrics", "table", "findings", "notes"}
_TABLE_KEYS = {"columns", "rows", "caption"}
_FINDING_KEYS = {"severity", "message", "detail"}
_SEVERITIES = ("info", "success", "warning", "error")
_MAX_SECTIONS = 100
_MAX_TABLE_ROWS = 5000
_MAX_METRICS = 500
_MAX_FINDINGS = 1000

_STYLE = """
:root { color-scheme: light; }
* { box-sizing: border-box; }
body { margin: 0; background: #f4f6f9; color: #17202a;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
  Helvetica, Arial, sans-serif; line-height: 1.55; }
main { max-width: 960px; margin: 0 auto; padding: 32px 20px 48px; }
header { margin-bottom: 24px; }
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 8px; }
.subtitle { color: #4a5a6a; font-size: 17px; margin: 0; }
.generated { color: #6b7a89; font-size: 14px; margin: 8px 0 0; }
section { background: #ffffff; border: 1px solid #dbe2ea;
  border-radius: 14px; padding: 22px 24px; margin: 0 0 18px;
  box-shadow: 0 1px 3px rgba(23, 32, 42, 0.06); }
h2 { font-size: 21px; margin: 0 0 10px; }
.summary { color: #33465a; margin: 0 0 14px; }
table { border-collapse: collapse; width: 100%; margin: 12px 0; }
caption { caption-side: top; text-align: left; font-weight: 600;
  padding: 0 0 8px; }
th, td { border: 1px solid #dbe2ea; padding: 8px 10px;
  text-align: left; vertical-align: top; overflow-wrap: anywhere; }
th { background: #eaf0f7; }
tbody tr:nth-child(even) td { background: #f8fafc; }
.metrics th { width: 42%; background: #f2f6fb; }
.findings { list-style: none; margin: 12px 0; padding: 0; }
.findings li { border-radius: 10px; padding: 10px 12px; margin: 0 0 8px;
  border: 1px solid #dbe2ea; }
.severity { display: inline-block; font-size: 12px; font-weight: 700;
  letter-spacing: 0.04em; text-transform: uppercase; border-radius: 999px;
  padding: 2px 9px; margin-right: 8px; vertical-align: 1px; }
.severity-info { background: #e3edfb; color: #14508f; }
.severity-success { background: #dff3e4; color: #176b35; }
.severity-warning { background: #fdf0d3; color: #8a5a00; }
.severity-error { background: #fbe3e0; color: #9c2418; }
.detail { display: block; color: #4a5a6a; margin-top: 4px; }
.notes { color: #4a5a6a; margin: 12px 0 0; padding-left: 20px; }
footer { color: #6b7a89; font-size: 14px; margin-top: 8px; }
@media (max-width: 640px) {
  main { padding: 20px 12px 32px; }
  section { padding: 16px; }
  h1 { font-size: 24px; }
}
""".strip()


def _escape(value):
    return html.escape(str(value), quote=True)


def format_value(value):
    """Format one report value as plain text before escaping.

    Floats use six significant digits, which keeps small rates visible
    without printing binary noise. Booleans read as Yes and No, and a
    missing value reads as Not available rather than a blank cell that
    could be mistaken for zero.
    """
    if value is None:
        return "Not available"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, float):
        if math.isnan(value):
            return "Not available"
        if math.isinf(value):
            return "Infinity" if value > 0 else "Negative infinity"
        return f"{value:.6g}"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, tuple)):
        if not value:
            return "None recorded"
        return ", ".join(format_value(item) for item in value)
    if isinstance(value, dict):
        if not value:
            return "None recorded"
        return "; ".join(
            f"{key}: {format_value(item)}" for key, item in value.items()
        )
    return str(value)


def _require_text(name, value, *, required=True):
    if value is None and not required:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non empty string")
    return value


def _render_metrics(metrics):
    if not isinstance(metrics, dict):
        raise TypeError("section metrics must be a dictionary")
    if len(metrics) > _MAX_METRICS:
        raise ValueError(f"a section holds at most {_MAX_METRICS} metrics")
    if not metrics:
        return ""
    rows = []
    for label, value in metrics.items():
        if not isinstance(label, str) or not label.strip():
            raise ValueError("metric labels must be non empty strings")
        rows.append(
            f"<tr><th scope=\"row\">{_escape(label)}</th>"
            f"<td>{_escape(format_value(value))}</td></tr>"
        )
    return (
        '<table class="metrics"><tbody>' + "".join(rows) + "</tbody></table>"
    )


def _render_table(table, row_budget):
    if not isinstance(table, dict):
        raise TypeError("section table must be a dictionary")
    unknown = set(table) - _TABLE_KEYS
    if unknown:
        raise ValueError(
            "unknown table keys: " + ", ".join(sorted(map(str, unknown)))
        )
    columns = table.get("columns")
    rows = table.get("rows")
    if not isinstance(columns, (list, tuple)) or not columns:
        raise ValueError("table columns must be a non empty list")
    if not isinstance(rows, (list, tuple)):
        raise TypeError("table rows must be a list of rows")
    if len(rows) > row_budget:
        raise ValueError(
            f"report tables hold at most {_MAX_TABLE_ROWS} rows in total"
        )
    caption = table.get("caption")
    if caption is not None:
        _require_text("table caption", caption)
    head = "".join(
        f'<th scope="col">{_escape(format_value(column))}</th>'
        for column in columns
    )
    body_rows = []
    for position, row in enumerate(rows):
        if not isinstance(row, (list, tuple)):
            raise TypeError(f"table row {position} must be a list of cells")
        if len(row) != len(columns):
            raise ValueError(
                f"table row {position} has {len(row)} cells but the table "
                f"has {len(columns)} columns"
            )
        cells = "".join(
            f"<td>{_escape(format_value(cell))}</td>" for cell in row
        )
        body_rows.append(f"<tr>{cells}</tr>")
    caption_html = (
        f"<caption>{_escape(caption)}</caption>" if caption is not None else ""
    )
    return (
        f"<table>{caption_html}<thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(body_rows)}</tbody></table>"
    )


def _render_findings(findings):
    if not isinstance(findings, (list, tuple)):
        raise TypeError("section findings must be a list")
    if len(findings) > _MAX_FINDINGS:
        raise ValueError(f"a section holds at most {_MAX_FINDINGS} findings")
    if not findings:
        return ""
    items = []
    for finding in findings:
        if isinstance(finding, str):
            severity, message, detail = "info", finding, None
        elif isinstance(finding, dict):
            unknown = set(finding) - _FINDING_KEYS
            if unknown:
                raise ValueError(
                    "unknown finding keys: "
                    + ", ".join(sorted(map(str, unknown)))
                )
            severity = finding.get("severity", "info")
            message = finding.get("message")
            detail = finding.get("detail")
        else:
            raise TypeError("each finding must be a string or a dictionary")
        if severity not in _SEVERITIES:
            raise ValueError(
                "finding severity must be one of " + ", ".join(_SEVERITIES)
            )
        _require_text("finding message", message)
        if detail is not None:
            _require_text("finding detail", detail)
        detail_html = (
            f'<span class="detail">{_escape(detail)}</span>'
            if detail is not None
            else ""
        )
        items.append(
            f'<li><span class="severity severity-{severity}">'
            f"{_escape(severity)}</span>{_escape(message)}{detail_html}</li>"
        )
    return '<ul class="findings">' + "".join(items) + "</ul>"


def _render_notes(notes):
    if isinstance(notes, str):
        notes = [notes]
    if not isinstance(notes, (list, tuple)):
        raise TypeError("section notes must be a string or a list of strings")
    if not notes:
        return ""
    items = []
    for note in notes:
        _require_text("section note", note)
        items.append(f"<li>{_escape(note)}</li>")
    return '<ul class="notes">' + "".join(items) + "</ul>"


def render_html_report(title, sections, *, subtitle=None, generated_at=None):
    """Render report sections to one light HTML document string.

    Each section is a dictionary with a required ``heading`` and any
    of ``summary`` text, ``metrics`` as a label to value dictionary,
    ``table`` with ``columns`` and ``rows``, ``findings`` as strings
    or severity dictionaries, and ``notes`` as strings. A section
    with a heading and nothing else still renders, which keeps empty
    results visible instead of dropping them.
    """
    _require_text("title", title)
    subtitle = _require_text("subtitle", subtitle, required=False)
    generated_at = _require_text("generated_at", generated_at, required=False)
    if not isinstance(sections, (list, tuple)) or not sections:
        raise ValueError("sections must be a non empty list")
    if len(sections) > _MAX_SECTIONS:
        raise ValueError(f"a report holds at most {_MAX_SECTIONS} sections")

    rendered_sections = []
    rows_used = 0
    for position, section in enumerate(sections):
        if not isinstance(section, dict):
            raise TypeError(f"section {position} must be a dictionary")
        unknown = set(section) - _SECTION_KEYS
        if unknown:
            raise ValueError(
                f"section {position} has unknown keys: "
                + ", ".join(sorted(map(str, unknown)))
            )
        heading = _require_text(f"section {position} heading", section.get("heading"))
        parts = [f"<h2>{_escape(heading)}</h2>"]
        summary = section.get("summary")
        if summary is not None:
            _require_text("section summary", summary)
            parts.append(f'<p class="summary">{_escape(summary)}</p>')
        if "metrics" in section:
            parts.append(_render_metrics(section["metrics"]))
        if "table" in section:
            table = section["table"]
            rows = table.get("rows") if isinstance(table, dict) else None
            budget = _MAX_TABLE_ROWS - rows_used
            parts.append(_render_table(table, budget))
            rows_used += len(rows) if isinstance(rows, (list, tuple)) else 0
        if "findings" in section:
            parts.append(_render_findings(section["findings"]))
        if "notes" in section:
            parts.append(_render_notes(section["notes"]))
        rendered_sections.append("<section>" + "".join(parts) + "</section>")

    subtitle_html = (
        f'<p class="subtitle">{_escape(subtitle)}</p>' if subtitle else ""
    )
    generated_html = (
        f'<p class="generated">Generated at {_escape(generated_at)}</p>'
        if generated_at
        else ""
    )
    return (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>{_escape(title)}</title>\n"
        f"<style>\n{_STYLE}\n</style>\n</head>\n<body>\n<main>\n"
        f"<header><h1>{_escape(title)}</h1>{subtitle_html}{generated_html}"
        "</header>\n"
        + "\n".join(rendered_sections)
        + "\n<footer>Values are rendered as supplied. This report does not "
        "recompute metrics or judge whether a result is good.</footer>\n"
        "</main>\n</body>\n</html>\n"
    )


def write_html_report(path, title, sections, *, subtitle=None,
                      generated_at=None, overwrite=False):
    """Render a report and write it as UTF 8 HTML, returning the path.

    Parent folders are created. An existing file is only replaced
    when ``overwrite`` is true, so a report is not lost by accident.
    The suffix must be .html or .htm.
    """
    destination = Path(path)
    if destination.suffix.lower() not in (".html", ".htm"):
        raise ValueError("report path must end in .html or .htm")
    if destination.exists() and not overwrite:
        raise FileExistsError(
            f"{destination} already exists; pass overwrite=True to replace it"
        )
    document = render_html_report(
        title, sections, subtitle=subtitle, generated_at=generated_at
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(document, encoding="utf-8")
    return destination
