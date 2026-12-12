# SurveyDet Specification

## 1. Overview
`SurveyDet` is a Python library for statistical analysis and detection of anomalous, careless, or unreliable responses in survey datasets.
It combines statistical heuristics, rule-based consistency checks, and multivariate outlier detection via `Isolation Forest` (without Mahalanobis distance, which is unsuitable for ordinal survey scales).

## 2. Target Input Data Format
The primary input is a `pandas.DataFrame` where each row represents a respondent:
- `respondent_id` (optional; if omitted, row index is used).
- `duration_sec` (optional non-negative numeric column representing survey completion time in seconds).
- Survey item columns (ordinal/numeric/categorical columns containing respondent answers).

## 3. Package Architecture
- `surveydet/exceptions.py` — custom exception hierarchy (`SurveyDetError`, `InvalidInputError`, `ConfigurationError`).
- `surveydet/validators.py` — input validation helpers and decorators (`validate_dataframe`, `validate_positive_number`) raising explicit exceptions on invalid inputs.
- `surveydet/timing.py` — detection of suspiciously fast responses based on minimum threshold and/or lower quantile/MAD statistics.
- `surveydet/patterns.py` — detection of straight-lining (consecutive identical answers) and cyclic/repeating response patterns (e.g., `1-2-3-4-5` or period-k sequences), including a custom generator helper for sliding windows/cycles.
- `surveydet/consistency.py` — evaluation of logical consistency rules across semantically related survey items (e.g., contradictions between general and specific questions).
- `surveydet/ml_detector.py` — preprocessing and `sklearn.ensemble.IsolationForest` anomaly scoring for multivariate response profiles.
- `surveydet/scoring.py` — aggregation of anomaly signals into a `Quality Score` (`0.0` to `100.0`, where `100.0` indicates no detected anomalies) and human-readable suspicion reasons per respondent.
- `surveydet/pipeline.py` — `SurveyAuditor` class orchestrating validation, detectors, and report generation.

## 4. Engineering and Style Requirements
- Pythonic style (PEP 8, clear type annotations, modular design).
- Combination of OOP (`SurveyAuditor`, detector/result classes) and functional programming (pure functions, custom generators, decorators).
- Core scientific/ML stack: `numpy`, `pandas`, `scipy`, `scikit-learn`.
- Every public class, method, and function must include a full docstring with usage examples; internal/private helpers may use a single-line summary docstring.
- All public objects must have documented examples in `README.md` or `examples/`, plus a real/realistic dataset demonstration in `examples/survey_anomaly_demo.ipynb`.
