"""MLEvaluationToolkit: evaluate saved model predictions.

Classification, calibration, errors, regression, inference, thresholds,
fairness, drift, ranking, multilabel, quality, comparison, conformal
prediction and light HTML reports. It evaluates predictions; it does
not train models.
"""

from . import (calibration, compare, conformal, drift, errors, fairness,
               inference, metrics, multilabel, quality, ranking,
               regression, reporthtml, threshold)

__all__ = ["calibration", "compare", "conformal", "drift", "errors",
           "fairness", "inference", "metrics", "multilabel", "quality",
           "ranking", "regression", "reporthtml", "threshold"]
__version__ = "0.2.0"
