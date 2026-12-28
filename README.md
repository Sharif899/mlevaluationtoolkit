# MLEvaluationToolkit

![MLEvaluationToolkit](assets/cover.webp)

Senior evaluation for saved model predictions. It does not train models. It proves whether predictions are accurate, calibrated, fair across groups, stable under drift, useful at a real threshold, and better than another model beyond noise.

Live console: https://sharif899.github.io/mlevaluationtoolkit/

## Proof

| Measure | Value |
|---|---:|
| Production lines | 6034 |
| Tests | 369 passed |
| Example rows | 150 |
| Accuracy | 0.840 |
| Bootstrap 95 percent interval | 0.787 to 0.893 |
| ROC AUC | 0.880 |
| ECE before temperature | 0.091 |
| ECE after temperature | 0.046 |
| Youden threshold | 0.247 |
| Accuracy at Youden threshold | 0.873 |
| Demographic parity difference | 0.153 |
| Demographic parity ratio | 0.527 |

Example data is synthetic and labelled in `data/examples/README.md`. Numbers above were measured locally on that file.

## Modules

Classification, calibration, error analysis and regression remain the core. Version 0.2 adds inference with bootstrap intervals Wilson McNemar permutation and effect sizes, threshold cost Youden Fbeta capacity and lift, fairness parity equal opportunity equalized odds and predictive parity, drift PSI KS Jensen Shannon Wasserstein and missing shift, ranking NDCG MAP MRR precision and recall at k, multilabel metrics, data quality and leakage audit, paired model comparison, split conformal regression and classification, and escaped light HTML reports.

## Install

```bash
pip install -e .
```

Python 3.10 or newer, NumPy, pandas and scikit learn.

## Commands

```bash
mleval classify data/examples/binary_predictions.csv
mleval calibrate data/examples/binary_predictions.csv --bins 10
mleval errors data/examples/binary_predictions.csv --slice-col group
mleval threshold data/examples/binary_predictions.csv --cost-fn 5 --json
mleval fairness data/examples/binary_predictions.csv --slice-col group --json
mleval quality data/examples/binary_predictions.csv --json
mleval compare data/examples/binary_predictions.csv data/examples/binary_predictions.csv --json
mleval drift data/examples/binary_predictions.csv data/examples/binary_predictions.csv --column y_proba --json
mleval regress data/examples/regression_predictions.csv --slice-col group
mleval report data/examples/multiclass_predictions.csv --slice-col group
```

## Honest limits

Bootstrap assumes rows are exchangeable. Thresholds chosen and judged on the same rows are optimistic. Fairness criteria can conflict when base rates differ and none proves causality or legal compliance. Drift distances describe change, not harm. Conformal coverage is marginal under exchangeability, not conditional for every subgroup. Calibration temperature fitted and measured on the same rows flatters the result. Small groups are named and excluded from disparity summaries below minimum support.

## Tests

```bash
python -m pytest -q
```

369 tests cross check hand computed metrics against scikit learn, hand values, brute force references, real model conformal splits and CLI runs. No mocks.

## License

MIT. Copyright 2026 Sherif Olabode.
