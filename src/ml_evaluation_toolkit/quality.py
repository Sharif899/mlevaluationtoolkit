"""Data quality audit for evaluation datasets and predicted probabilities.

The audit reports what is measurably wrong or risky in a frame before
metrics are trusted: exact and conflicting duplicates, missing and
infinite values, constant and near constant columns, strongly
correlated feature pairs, target leakage suspects, class imbalance and
invalid probability rows.

Honest limits: correlation and exact match checks can only flag
leakage suspects, never prove leakage. A feature can be legitimately
almost identical to the target, and a leaking feature can evade both
checks. Findings are prompts for a human decision, not verdicts.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

__all__ = [
    "audit_dataframe",
    "class_imbalance",
    "probability_report",
    "validate_probabilities",
]


def _jsonable(value):
    """Convert a cell value to a plain JSON friendly Python value."""
    if value is None:
        return None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (str, int)):
        return value
    return str(value)


def _check_threshold(name, value, low, high, *, low_open=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if low_open:
        if not low < value <= high:
            raise ValueError(f"{name} must be in ({low}, {high}]")
    elif not low <= value <= high:
        raise ValueError(f"{name} must be in [{low}, {high}]")
    return value


def _check_positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def class_imbalance(y, *, ratio_threshold=4.0):
    """Class distribution and imbalance summary for a target vector.

    Missing values are counted separately and excluded from the shares.
    ``is_imbalanced`` is true when the majority to minority count ratio
    reaches ``ratio_threshold``. The threshold is a reporting line, not
    a law: whether a ratio matters depends on the cost of minority
    class errors, which this function cannot know.
    """
    ratio_threshold = _check_threshold(
        "ratio_threshold", ratio_threshold, 1.0, float("inf")
    )
    if isinstance(y, pd.Series):
        series = y.reset_index(drop=True)
    else:
        series = pd.Series(list(y))
    if len(series) == 0:
        raise ValueError("y must not be empty")
    missing = int(series.isna().sum())
    present = series.dropna()
    if len(present) == 0:
        raise ValueError("y contains no non missing values")
    try:
        counts = present.value_counts()
    except TypeError as exc:
        raise TypeError("y values must be hashable") from exc
    total = int(counts.sum())
    classes = [
        {
            "label": _jsonable(label),
            "count": int(count),
            "share": float(count / total),
        }
        for label, count in counts.items()
    ]
    shares = np.array([entry["share"] for entry in classes], dtype=float)
    entropy = float(-np.sum(shares * np.log(shares))) if len(shares) > 1 else 0.0
    normalised_entropy = (
        float(entropy / math.log(len(shares))) if len(shares) > 1 else 0.0
    )
    ratio = float(counts.iloc[0] / counts.iloc[-1])
    return {
        "n": total,
        "missing": missing,
        "n_classes": int(len(classes)),
        "classes": classes,
        "majority_label": classes[0]["label"],
        "minority_label": classes[-1]["label"],
        "majority_share": classes[0]["share"],
        "minority_share": classes[-1]["share"],
        "majority_to_minority_ratio": ratio,
        "normalised_entropy": normalised_entropy,
        "is_imbalanced": bool(ratio >= ratio_threshold),
        "ratio_threshold": float(ratio_threshold),
    }


def probability_report(proba, *, labels=None, sum_tolerance=1e-4):
    """Check predicted probabilities and report every value problem.

    A one dimensional input is read as the probability of the positive
    class. A two dimensional input must have at least two columns, one
    per class, and each row should sum to 1 within ``sum_tolerance``.

    Structural problems (wrong shape, empty input, label count
    mismatch) raise. Value problems (non finite entries, entries
    outside [0, 1], row sums off) are reported with ``valid`` false so
    a caller can inspect all of them at once instead of fixing one
    error at a time.
    """
    sum_tolerance = _check_threshold("sum_tolerance", sum_tolerance, 0.0, 0.5)
    try:
        array = np.asarray(proba, dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("proba must be a numeric array") from exc
    if array.ndim not in (1, 2):
        raise ValueError("proba must be one or two dimensional")
    if array.size == 0 or array.shape[0] == 0:
        raise ValueError("proba must not be empty")
    if array.ndim == 2 and array.shape[1] < 2:
        raise ValueError(
            "two dimensional proba needs at least two class columns; "
            "pass a one dimensional array for a single positive class"
        )
    n_classes = 2 if array.ndim == 1 else int(array.shape[1])
    if labels is not None:
        labels = list(labels)
        if len(labels) != n_classes:
            raise ValueError(
                f"labels has {len(labels)} entries but proba implies "
                f"{n_classes} classes"
            )
        if len(set(map(str, labels))) != len(labels):
            raise ValueError("labels must be unique")

    issues = []
    nonfinite = int((~np.isfinite(array)).sum())
    if nonfinite:
        issues.append(f"{nonfinite} entries are not finite")
    finite = array[np.isfinite(array)]
    below = int((finite < 0.0).sum()) if finite.size else 0
    above = int((finite > 1.0).sum()) if finite.size else 0
    if below:
        issues.append(f"{below} entries are below 0")
    if above:
        issues.append(f"{above} entries are above 1")

    report = {
        "valid": True,
        "issues": issues,
        "n_rows": int(array.shape[0]),
        "n_classes": n_classes,
        "labels": [_jsonable(label) for label in labels] if labels else None,
        "nonfinite_entries": nonfinite,
        "entries_below_zero": below,
        "entries_above_one": above,
        "min_probability": float(finite.min()) if finite.size else None,
        "max_probability": float(finite.max()) if finite.size else None,
        "sum_tolerance": float(sum_tolerance),
    }
    if array.ndim == 2:
        with np.errstate(invalid="ignore"):
            row_sums = array.sum(axis=1)
        finite_sums = row_sums[np.isfinite(row_sums)]
        deviation = (
            np.abs(finite_sums - 1.0) if finite_sums.size else np.array([])
        )
        bad_rows = int((deviation > sum_tolerance).sum())
        zero_rows = int((finite_sums == 0.0).sum())
        if bad_rows:
            issues.append(
                f"{bad_rows} rows do not sum to 1 within {sum_tolerance:g}"
            )
        report.update(
            {
                "row_sum_min": float(finite_sums.min()) if finite_sums.size else None,
                "row_sum_max": float(finite_sums.max()) if finite_sums.size else None,
                "max_row_sum_deviation": (
                    float(deviation.max()) if deviation.size else None
                ),
                "rows_with_bad_sum": bad_rows,
                "all_zero_rows": zero_rows,
            }
        )
    else:
        report.update(
            {
                "row_sum_min": None,
                "row_sum_max": None,
                "max_row_sum_deviation": None,
                "rows_with_bad_sum": 0,
                "all_zero_rows": int((finite == 0.0).sum()) if finite.size else 0,
            }
        )
    report["valid"] = not issues
    return report


def validate_probabilities(proba, *, labels=None, sum_tolerance=1e-4):
    """Return the probability report, raising ValueError if invalid."""
    report = probability_report(
        proba, labels=labels, sum_tolerance=sum_tolerance
    )
    if not report["valid"]:
        raise ValueError(
            "invalid probabilities: " + "; ".join(report["issues"])
        )
    return report


def _column_profile(frame, column, near_constant_threshold):
    series = frame[column]
    missing = int(series.isna().sum())
    present = series.dropna()
    try:
        unique = int(present.nunique())
    except TypeError as exc:
        raise TypeError(
            f"column {column!r} holds unhashable values and cannot be audited"
        ) from exc
    top_value = None
    top_share = None
    if len(present):
        top = present.value_counts(normalize=True)
        top_value = _jsonable(top.index[0])
        top_share = float(top.iloc[0])
    infinite = 0
    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        infinite = int(np.isinf(values).sum())
    return {
        "column": str(column),
        "dtype": str(series.dtype),
        "missing": missing,
        "missing_rate": float(missing / len(frame)),
        "unique": unique,
        "is_constant": bool(unique <= 1),
        "is_all_missing": bool(missing == len(frame)),
        "top_value": top_value,
        "top_value_share": top_share,
        "is_near_constant": bool(
            unique > 1
            and top_share is not None
            and top_share >= near_constant_threshold
        ),
        "infinite": infinite,
    }


def _conflicting_duplicates(frame, target, feature_columns, max_examples):
    """Rows sharing every feature value but carrying different targets."""
    if not feature_columns:
        return {
            "checked": False,
            "reason": "no feature columns besides the target",
            "groups": 0,
            "rows_involved": 0,
            "examples": [],
        }
    try:
        grouped = frame.groupby(feature_columns, dropna=False, sort=False)
        target_counts = grouped[target].nunique(dropna=True)
        sizes = grouped.size()
    except TypeError as exc:
        raise TypeError(
            "feature columns hold unhashable values and cannot be grouped"
        ) from exc
    conflicting_keys = target_counts[target_counts > 1].index
    rows_involved = (
        int(sizes.loc[conflicting_keys].sum()) if len(conflicting_keys) else 0
    )
    examples = []
    for key in list(conflicting_keys)[:max_examples]:
        key_tuple = key if isinstance(key, tuple) else (key,)
        mask = pd.Series(True, index=frame.index)
        for column, value in zip(feature_columns, key_tuple):
            if pd.isna(value):
                mask &= frame[column].isna()
            else:
                mask &= frame[column] == value
        targets = frame.loc[mask, target].dropna().unique()
        examples.append(
            {
                "features": {
                    str(column): _jsonable(value)
                    for column, value in zip(feature_columns, key_tuple)
                },
                "targets": [_jsonable(value) for value in targets],
                "rows": int(mask.sum()),
            }
        )
    return {
        "checked": True,
        "reason": None,
        "groups": int(len(conflicting_keys)),
        "rows_involved": rows_involved,
        "examples": examples,
    }


def _pearson(left, right):
    """Pearson correlation over pairwise complete finite rows, or None."""
    pair = pd.DataFrame({"left": left, "right": right}).replace(
        [np.inf, -np.inf], np.nan
    ).dropna()
    if len(pair) < 3:
        return None, int(len(pair))
    if pair["left"].nunique() <= 1 or pair["right"].nunique() <= 1:
        return None, int(len(pair))
    value = float(pair["left"].corr(pair["right"], method="pearson"))
    if not math.isfinite(value):
        return None, int(len(pair))
    return value, int(len(pair))


def _leakage_suspects(frame, target, feature_columns, threshold):
    suspects = []
    target_series = frame[target]
    numeric_target = None
    target_method = None
    if pd.api.types.is_numeric_dtype(target_series) and not pd.api.types.is_bool_dtype(
        target_series
    ):
        numeric_target = pd.to_numeric(target_series, errors="coerce")
        target_method = "pearson"
    else:
        classes = target_series.dropna().unique()
        if len(classes) == 2:
            mapping = {classes[0]: 0.0, classes[1]: 1.0}
            numeric_target = target_series.map(mapping).astype(float)
            target_method = "point biserial"
    for column in feature_columns:
        series = frame[column]
        both_present = series.notna() & target_series.notna()
        match_rate = None
        if int(both_present.sum()):
            try:
                matches = (series[both_present] == target_series[both_present])
                match_rate = float(matches.mean())
            except (TypeError, ValueError):
                match_rate = None
        correlation = None
        pairs = 0
        if numeric_target is not None and pd.api.types.is_numeric_dtype(series):
            correlation, pairs = _pearson(
                pd.to_numeric(series, errors="coerce"), numeric_target
            )
        reasons = []
        if match_rate is not None and match_rate >= 0.999:
            reasons.append("values match the target on at least 99.9 percent of rows")
        if correlation is not None and abs(correlation) >= threshold:
            reasons.append(
                f"absolute correlation with the target reaches {threshold:g}"
            )
        if reasons:
            suspects.append(
                {
                    "column": str(column),
                    "reasons": reasons,
                    "target_match_rate": match_rate,
                    "target_correlation": correlation,
                    "correlation_method": (
                        target_method if correlation is not None else None
                    ),
                    "paired_rows": pairs,
                }
            )
    return suspects


def audit_dataframe(
    df,
    target=None,
    *,
    correlation_threshold=0.95,
    leakage_correlation_threshold=0.98,
    near_constant_threshold=0.99,
    imbalance_ratio_threshold=4.0,
    max_correlation_columns=200,
    max_examples=5,
    exclude_from_leakage=(),
):
    """Audit a dataset frame and return a plain dictionary report.

    ``target`` names the label column when there is one. It enables the
    imbalance summary, conflicting duplicate detection and leakage
    suspect checks. Without it those sections report that they were
    not checked instead of silently passing.

    Correlation pairs are Pearson over pairwise complete finite rows
    and need at least three paired rows. When more than
    ``max_correlation_columns`` numeric feature columns are present the
    pair scan is skipped and the report says so, because the pair count
    grows with the square of the column count.

    ``exclude_from_leakage`` names columns that are known model outputs
    rather than input features, such as ``y_pred`` and probability
    columns in a prediction file. They are still profiled, but matching
    the target is their job, so they are not leakage suspects.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame")
    if len(df) == 0:
        raise ValueError("df must contain at least one row")
    if len(df.columns) == 0:
        raise ValueError("df must contain at least one column")
    if df.columns.duplicated().any():
        duplicated = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
        raise ValueError(
            "df has duplicated column names, which make the audit ambiguous: "
            + ", ".join(duplicated)
        )
    if target is not None and target not in df.columns:
        raise ValueError(f"target column {target!r} is not in df")
    if isinstance(exclude_from_leakage, (str, bytes)):
        raise ValueError("exclude_from_leakage must be a sequence of column names")
    exclude_from_leakage = list(exclude_from_leakage)
    unknown_excluded = [c for c in exclude_from_leakage if c not in df.columns]
    if unknown_excluded:
        raise ValueError(
            f"exclude_from_leakage columns are not in df: {unknown_excluded}"
        )
    if target is not None and target in exclude_from_leakage:
        raise ValueError("exclude_from_leakage must not contain the target")
    correlation_threshold = _check_threshold(
        "correlation_threshold", correlation_threshold, 0.0, 1.0, low_open=True
    )
    leakage_correlation_threshold = _check_threshold(
        "leakage_correlation_threshold",
        leakage_correlation_threshold,
        0.0,
        1.0,
        low_open=True,
    )
    near_constant_threshold = _check_threshold(
        "near_constant_threshold", near_constant_threshold, 0.5, 1.0, low_open=True
    )
    if (
        isinstance(imbalance_ratio_threshold, bool)
        or not isinstance(imbalance_ratio_threshold, (int, float))
        or not math.isfinite(float(imbalance_ratio_threshold))
        or float(imbalance_ratio_threshold) < 1.0
    ):
        raise ValueError("imbalance_ratio_threshold must be finite and at least 1.0")
    max_correlation_columns = _check_positive_int(
        "max_correlation_columns", max_correlation_columns
    )
    max_examples = _check_positive_int("max_examples", max_examples)

    findings = []

    def add(severity, code, message, column=None):
        findings.append(
            {
                "severity": severity,
                "code": code,
                "message": message,
                "column": str(column) if column is not None else None,
            }
        )

    try:
        duplicate_mask = df.duplicated(keep=False)
        extra_copies = int(df.duplicated(keep="first").sum())
    except TypeError as exc:
        raise TypeError(
            "df holds unhashable values and duplicate rows cannot be checked"
        ) from exc
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows:
        add(
            "warning",
            "duplicate_rows",
            f"{duplicate_rows} rows belong to an exact duplicate set and "
            f"{extra_copies} are extra copies beyond the first occurrence",
        )

    profiles = [
        _column_profile(df, column, near_constant_threshold)
        for column in df.columns
    ]
    for profile in profiles:
        column = profile["column"]
        if profile["is_all_missing"]:
            add("error", "all_missing", "every value is missing", column)
        elif profile["missing"]:
            severity = "error" if profile["missing_rate"] > 0.5 else "warning"
            add(
                severity,
                "missing_values",
                f"{profile['missing']} of {len(df)} values are missing",
                column,
            )
        if profile["infinite"]:
            add(
                "warning",
                "infinite_values",
                f"{profile['infinite']} values are infinite",
                column,
            )
        if profile["is_constant"] and not profile["is_all_missing"]:
            add(
                "warning",
                "constant_column",
                "column holds a single distinct value and carries no signal",
                column,
            )
        elif profile["is_near_constant"]:
            add(
                "warning",
                "near_constant_column",
                "the most common value covers at least "
                f"{near_constant_threshold:.1%} of present values",
                column,
            )

    feature_columns = [c for c in df.columns if c != target]

    numeric_features = [
        c
        for c in feature_columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
    ]
    correlation_pairs = []
    correlation_checked = len(numeric_features) <= max_correlation_columns
    correlation_note = None
    if not correlation_checked:
        correlation_note = (
            f"skipped: {len(numeric_features)} numeric feature columns exceed "
            f"the limit of {max_correlation_columns}"
        )
        add("info", "correlation_skipped", correlation_note)
    elif len(numeric_features) >= 2:
        numeric_frame = df[numeric_features].apply(
            pd.to_numeric, errors="coerce"
        ).replace([np.inf, -np.inf], np.nan)
        matrix = numeric_frame.corr(method="pearson", min_periods=3)
        for i, left in enumerate(numeric_features):
            for right in numeric_features[i + 1 :]:
                value = matrix.loc[left, right]
                if pd.isna(value) or abs(float(value)) < correlation_threshold:
                    continue
                paired = int(
                    (numeric_frame[left].notna() & numeric_frame[right].notna()).sum()
                )
                correlation_pairs.append(
                    {
                        "left": str(left),
                        "right": str(right),
                        "correlation": float(value),
                        "paired_rows": paired,
                    }
                )
        correlation_pairs.sort(
            key=lambda pair: (-abs(pair["correlation"]), pair["left"], pair["right"])
        )
        for pair in correlation_pairs:
            add(
                "warning",
                "high_correlation",
                f"columns {pair['left']} and {pair['right']} correlate at "
                f"{pair['correlation']:.3f} over {pair['paired_rows']} paired rows",
            )

    imbalance = None
    conflicting = {
        "checked": False,
        "reason": "no target column was given",
        "groups": 0,
        "rows_involved": 0,
        "examples": [],
    }
    leakage = []
    if target is not None:
        if df[target].notna().any():
            imbalance = class_imbalance(
                df[target], ratio_threshold=float(imbalance_ratio_threshold)
            )
            if imbalance["n_classes"] == 1:
                add(
                    "error",
                    "single_class_target",
                    "the target holds one class, so classification metrics "
                    "cannot show discrimination",
                    target,
                )
            elif imbalance["is_imbalanced"]:
                add(
                    "warning",
                    "class_imbalance",
                    "majority to minority ratio is "
                    f"{imbalance['majority_to_minority_ratio']:.2f} and the "
                    f"minority share is {imbalance['minority_share']:.1%}",
                    target,
                )
        else:
            add("error", "all_missing", "every target value is missing", target)
        conflicting = _conflicting_duplicates(
            df, target, feature_columns, max_examples
        )
        if conflicting["groups"]:
            add(
                "error",
                "conflicting_duplicates",
                f"{conflicting['groups']} feature combinations carry more "
                f"than one target across {conflicting['rows_involved']} rows, "
                "so no model can fit all of them",
            )
        leakage_columns = [
            c for c in feature_columns if c not in exclude_from_leakage
        ]
        leakage = _leakage_suspects(
            df, target, leakage_columns, leakage_correlation_threshold
        )
        for suspect in leakage:
            add(
                "error",
                "leakage_suspect",
                "possible target leakage: " + "; ".join(suspect["reasons"]),
                suspect["column"],
            )

    rows_with_missing = int(df.isna().any(axis=1).sum())
    return {
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "target": str(target) if target is not None else None,
        "duplicates": {
            "rows_in_duplicate_sets": duplicate_rows,
            "extra_copies": extra_copies,
            "duplicate_rate": float(duplicate_rows / len(df)),
        },
        "missing": {
            "rows_with_any_missing": rows_with_missing,
            "rows_with_any_missing_rate": float(rows_with_missing / len(df)),
            "total_missing_cells": int(df.isna().sum().sum()),
        },
        "columns": profiles,
        "constant_columns": [p["column"] for p in profiles if p["is_constant"]],
        "near_constant_columns": [
            p["column"] for p in profiles if p["is_near_constant"]
        ],
        "correlation": {
            "checked": bool(correlation_checked),
            "note": correlation_note,
            "threshold": float(correlation_threshold),
            "numeric_feature_columns": [str(c) for c in numeric_features],
            "pairs": correlation_pairs,
        },
        "conflicting_duplicates": conflicting,
        "leakage_suspects": leakage,
        "leakage_excluded_columns": [str(c) for c in exclude_from_leakage],
        "imbalance": imbalance,
        "findings": findings,
        "limits": [
            "correlation and exact match checks flag leakage suspects only "
            "and cannot prove or rule out leakage",
            "Pearson correlation sees linear association only",
            "duplicate checks compare stored values exactly, so near "
            "duplicates with small edits are not caught",
        ],
    }
