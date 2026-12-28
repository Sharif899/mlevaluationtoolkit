"""Group fairness metrics for binary predictions.

Overall metrics can hide a model that works well for one group and
badly for another. This module reports per group rates and the standard
parity summaries built from them: demographic parity (selection rates),
equal opportunity (true positive rates), equalized odds (true and false
positive rates together) and predictive parity (precision).

Honest limits. These criteria generally cannot all hold at once when
group base rates differ, except in special cases such as perfect
prediction, so a gap on one criterion is a fact to weigh, not automatic
proof of a defective model. The metrics also inherit whatever bias the
labels carry: equal true positive rates against biased labels can still
mean unequal treatment against the truth. Nothing here is causal, and
nothing here is a legal test. The four fifths ratio is reported as a
descriptive reference point from employment screening practice, not as
a verdict. Small groups give noisy rates, which is why groups under
``min_support`` are reported but excluded from disparity summaries, with
the exclusion named in the result rather than hidden.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "group_metrics",
    "demographic_parity",
    "equal_opportunity",
    "equalized_odds",
    "predictive_parity",
    "group_disparities",
    "fairness_summary",
]


def _validate_inputs(y_true, y_pred, groups, min_support):
    true = np.asarray(y_true)
    pred = np.asarray(y_pred)
    for name, values in (("y_true", true), ("y_pred", pred)):
        if values.ndim != 1:
            raise ValueError(f"{name} must be one dimensional")
        if values.dtype == bool:
            values = values.astype(int)
        if not np.all(np.isin(values, [0, 1])):
            raise ValueError(f"{name} must contain only 0 and 1")
        if name == "y_true":
            true = values.astype(int)
        else:
            pred = values.astype(int)
    try:
        group_list = list(groups)
    except TypeError as exc:
        raise ValueError("groups must be an iterable of group labels") from exc
    if len(true) != len(pred) or len(true) != len(group_list):
        raise ValueError("y_true, y_pred and groups must have the same length")
    if len(true) == 0:
        raise ValueError("inputs must not be empty")
    for group in group_list:
        if group is None:
            raise ValueError("groups must not contain None")
        if isinstance(group, float) and math.isnan(group):
            raise ValueError("groups must not contain nan")
        try:
            hash(group)
        except TypeError as exc:
            raise ValueError("group labels must be hashable") from exc
    if isinstance(min_support, bool) or not isinstance(
        min_support, (int, np.integer)
    ):
        raise ValueError("min_support must be a positive integer")
    min_support = int(min_support)
    if min_support < 1:
        raise ValueError("min_support must be a positive integer")
    return true, pred, group_list, min_support


def _rate(numerator, denominator):
    if denominator == 0:
        return None
    return float(numerator / denominator)


def group_metrics(y_true, y_pred, groups, min_support=30):
    """Per group confusion counts and rates for binary predictions.

    ``groups`` holds one hashable label per example; pass tuples for
    intersectional groups, for example ``("north", "young")``. Groups
    appear in sorted order by their string form so output is stable.
    Rates with an empty denominator are ``None``: a group with no actual
    positives has no true positive rate, and inventing 0 would fabricate
    a disparity. ``meets_min_support`` flags groups with at least
    ``min_support`` examples. The default of 30 is a noise guard, not a
    guarantee; a rate from 30 examples still carries a wide interval,
    and intersectional groups shrink fast.
    """
    true, pred, group_list, min_support = _validate_inputs(
        y_true, y_pred, groups, min_support
    )
    labels = sorted(set(group_list), key=lambda value: (str(type(value)), str(value)))
    rows = []
    for label in labels:
        # A plain comparison loop, because numpy would turn a list of
        # tuple labels into a two dimensional array.
        mask = np.array([group == label for group in group_list], dtype=bool)
        group_true = true[mask]
        group_pred = pred[mask]
        tp = int(np.sum((group_true == 1) & (group_pred == 1)))
        fp = int(np.sum((group_true == 0) & (group_pred == 1)))
        tn = int(np.sum((group_true == 0) & (group_pred == 0)))
        fn = int(np.sum((group_true == 1) & (group_pred == 0)))
        n = int(mask.sum())
        rows.append(
            {
                "group": label,
                "n": n,
                "support_positive": tp + fn,
                "support_negative": tn + fp,
                "predicted_positive": tp + fp,
                "tp": tp,
                "fp": fp,
                "tn": tn,
                "fn": fn,
                "prevalence": _rate(tp + fn, n),
                "selection_rate": _rate(tp + fp, n),
                "accuracy": _rate(tp + tn, n),
                "true_positive_rate": _rate(tp, tp + fn),
                "false_negative_rate": _rate(fn, tp + fn),
                "false_positive_rate": _rate(fp, fp + tn),
                "true_negative_rate": _rate(tn, tn + fp),
                "precision": _rate(tp, tp + fp),
                "negative_predictive_value": _rate(tn, tn + fn),
                "meets_min_support": bool(n >= min_support),
            }
        )
    return {
        "groups": rows,
        "min_support": min_support,
        "n": int(len(true)),
        "overall": {
            "prevalence": float(np.mean(true)),
            "selection_rate": float(np.mean(pred)),
            "accuracy": float(np.mean(true == pred)),
        },
    }


def _eligible_rows(y_true, y_pred, groups, min_support, rate_key):
    report = group_metrics(y_true, y_pred, groups, min_support=min_support)
    eligible = []
    excluded = []
    for row in report["groups"]:
        if row["meets_min_support"] and row[rate_key] is not None:
            eligible.append(row)
        else:
            excluded.append(row["group"])
    return report, eligible, excluded


def _range_summary(criterion, rate_key, eligible, excluded, min_support):
    values = {row["group"]: row[rate_key] for row in eligible}
    if len(eligible) < 2:
        return {
            "criterion": criterion,
            "rate": rate_key,
            "difference": None,
            "ratio": None,
            "values": values,
            "eligible_groups": [row["group"] for row in eligible],
            "excluded_groups": excluded,
            "min_support": min_support,
            "note": "fewer than two eligible groups, so no disparity is reported",
        }
    rates = list(values.values())
    highest = max(rates)
    lowest = min(rates)
    return {
        "criterion": criterion,
        "rate": rate_key,
        "difference": float(highest - lowest),
        "ratio": float(lowest / highest) if highest > 0.0 else None,
        "values": values,
        "eligible_groups": [row["group"] for row in eligible],
        "excluded_groups": excluded,
        "min_support": min_support,
    }


def demographic_parity(y_true, y_pred, groups, min_support=30):
    """Selection rate gap across groups, as a difference and a ratio.

    ``difference`` is the highest selection rate minus the lowest among
    eligible groups and ``ratio`` is lowest divided by highest. A ratio
    under 0.8 is the old four fifths screening reference; it is included
    in the result as ``below_four_fifths`` for orientation only.
    Demographic parity ignores whether selection was deserved, so it
    conflicts with accuracy based criteria whenever base rates differ.
    """
    _, eligible, excluded = _eligible_rows(
        y_true, y_pred, groups, min_support, "selection_rate"
    )
    result = _range_summary(
        "demographic_parity", "selection_rate", eligible, excluded, min_support
    )
    result["below_four_fifths"] = (
        None if result["ratio"] is None else bool(result["ratio"] < 0.8)
    )
    return result


def equal_opportunity(y_true, y_pred, groups, min_support=30):
    """True positive rate gap across groups.

    Among examples that truly are positive, each group should be caught
    at the same rate. Groups with no actual positives have no true
    positive rate and are excluded by name. This criterion says nothing
    about false positives, so a model can satisfy it while flagging one
    group far more often than another.
    """
    _, eligible, excluded = _eligible_rows(
        y_true, y_pred, groups, min_support, "true_positive_rate"
    )
    return _range_summary(
        "equal_opportunity", "true_positive_rate", eligible, excluded, min_support
    )


def equalized_odds(y_true, y_pred, groups, min_support=30):
    """True and false positive rate gaps across groups, reported together.

    ``difference`` is the larger of the two rate ranges, the usual single
    summary, but both components are returned because they call for
    different remedies: a true positive gap is missed positives, a false
    positive gap is wrongful flags. A group needs both actual positives
    and actual negatives to be eligible.
    """
    report = group_metrics(y_true, y_pred, groups, min_support=min_support)
    eligible = []
    excluded = []
    for row in report["groups"]:
        if (
            row["meets_min_support"]
            and row["true_positive_rate"] is not None
            and row["false_positive_rate"] is not None
        ):
            eligible.append(row)
        else:
            excluded.append(row["group"])
    tpr = _range_summary(
        "equalized_odds_true_positive_rate",
        "true_positive_rate",
        eligible,
        excluded,
        min_support,
    )
    fpr = _range_summary(
        "equalized_odds_false_positive_rate",
        "false_positive_rate",
        eligible,
        excluded,
        min_support,
    )
    if tpr["difference"] is None or fpr["difference"] is None:
        difference = None
    else:
        difference = float(max(tpr["difference"], fpr["difference"]))
    return {
        "criterion": "equalized_odds",
        "difference": difference,
        "true_positive_rate": tpr,
        "false_positive_rate": fpr,
        "eligible_groups": [row["group"] for row in eligible],
        "excluded_groups": excluded,
        "min_support": min_support,
    }


def predictive_parity(y_true, y_pred, groups, min_support=30):
    """Precision gap across groups.

    Among flagged examples, the share that truly are positive should be
    similar across groups. Groups with no flagged examples have no
    precision and are excluded by name. Predictive parity can hold while
    true positive rates differ sharply, because it conditions on the
    prediction rather than on the truth.
    """
    _, eligible, excluded = _eligible_rows(
        y_true, y_pred, groups, min_support, "precision"
    )
    return _range_summary(
        "predictive_parity", "precision", eligible, excluded, min_support
    )


_DISPARITY_RATES = (
    "selection_rate",
    "true_positive_rate",
    "false_positive_rate",
    "precision",
)


def group_disparities(y_true, y_pred, groups, reference_group, min_support=30):
    """Each group compared with a named reference group, rate by rate.

    For every rate in selection, true positive, false positive and
    precision, the result gives the group value, the reference value,
    their difference and their ratio. A ratio is ``None`` when the
    reference rate is 0 or either rate is undefined. The reference group
    must exist and meet ``min_support``; comparing against a tiny
    reference group would make every ratio noise. Groups under
    ``min_support`` are still listed with ``meets_min_support`` false so
    the reader can discount them, rather than being silently dropped.
    Choosing the reference is a substantive decision; the largest group
    is a common default, not a neutral one.
    """
    report = group_metrics(y_true, y_pred, groups, min_support=min_support)
    by_group = {row["group"]: row for row in report["groups"]}
    if reference_group not in by_group:
        raise ValueError("reference_group is not present in groups")
    reference = by_group[reference_group]
    if not reference["meets_min_support"]:
        raise ValueError("reference_group does not meet min_support")
    rows = []
    for row in report["groups"]:
        comparisons = {}
        for rate_key in _DISPARITY_RATES:
            value = row[rate_key]
            reference_value = reference[rate_key]
            if value is None or reference_value is None:
                difference = None
                ratio = None
            else:
                difference = float(value - reference_value)
                ratio = (
                    float(value / reference_value) if reference_value > 0.0 else None
                )
            comparisons[rate_key] = {
                "value": value,
                "reference_value": reference_value,
                "difference": difference,
                "ratio": ratio,
            }
        rows.append(
            {
                "group": row["group"],
                "n": row["n"],
                "meets_min_support": row["meets_min_support"],
                "comparisons": comparisons,
            }
        )
    return {
        "reference_group": reference_group,
        "min_support": min_support,
        "groups": rows,
    }


def fairness_summary(y_true, y_pred, groups, min_support=30, reference_group=None):
    """One call summary of group metrics and every parity criterion.

    Pass ``reference_group`` to include per group disparities against
    that group. Read the criteria together and against the per group
    prevalence values: when base rates differ, some gap on some
    criterion is mathematically expected, and the useful question is
    which errors fall on which group and at what cost.
    """
    summary = {
        "group_metrics": group_metrics(
            y_true, y_pred, groups, min_support=min_support
        ),
        "demographic_parity": demographic_parity(
            y_true, y_pred, groups, min_support=min_support
        ),
        "equal_opportunity": equal_opportunity(
            y_true, y_pred, groups, min_support=min_support
        ),
        "equalized_odds": equalized_odds(
            y_true, y_pred, groups, min_support=min_support
        ),
        "predictive_parity": predictive_parity(
            y_true, y_pred, groups, min_support=min_support
        ),
    }
    if reference_group is not None:
        summary["group_disparities"] = group_disparities(
            y_true,
            y_pred,
            groups,
            reference_group=reference_group,
            min_support=min_support,
        )
    return summary
