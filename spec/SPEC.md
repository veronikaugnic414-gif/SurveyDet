# SurveyDet Specification

## 1. Overview and Problem Context
`SurveyDet` is a Python library for statistical analysis and detection of anomalous, careless, or unreliable responses — known in survey methodology as Insufficient Effort Responding (IER) / Careless Responding — in survey datasets.
Because careless respondents exhibit diverse behaviors (speeding, straight-lining, cyclic/repetitive answering, logical contradictions, or atypical multivariate response profiles), `SurveyDet` combines multiple complementary signals rather than relying on a single heuristic:
- Input schema and value validation with explicit exceptions.
- Response-time anomaly detection (total duration and per-item completion speed against fixed and sample-based lower bounds).
- Response-pattern analysis (straight-lining / longest identical streak, cyclic/repeating sequences such as `1-2-3-4-5`, monotonic ladders, and low response variability).
- Logical consistency rule evaluation across semantically related items.
- Multivariate outlier detection on ordinal/numeric items via `Isolation Forest` (without Mahalanobis distance, which is unsuitable for ordinal scales).
- Composite `Quality Score` (`0.0` to `100.0`) with capped per-detector penalties, suspicion flags, and human-readable reasons per respondent.

## 2. Target Input Data Format
The primary input is a `pandas.DataFrame` where each row represents a respondent:
- `respondent_id` (optional identifier column; if absent, row index is used).
- `duration_sec` (optional non-negative numeric column representing completion time in seconds).
- Survey item columns (ordinal/numeric/categorical columns representing answers).

## 3. Package Architecture and Modules
- `surveydet/__init__.py` — public package API exports and metadata.
- `surveydet/exceptions.py` — custom exception hierarchy (`SurveyDetError`, `InvalidInputError`, `ConfigurationError`).
- `surveydet/validators.py` — input validation functions, custom generators/iterators for sliding windows, and validation decorators raising explicit exceptions on invalid inputs.
- `surveydet/timing.py` — detection of suspiciously fast completion based on minimum per-item/total time and lower quantile/MAD thresholds.
- `surveydet/patterns.py` — detection of straight-lining streaks, cyclic/repeating patterns (including `1-2-3-4-5` and k-step cycles), and low variability/entropy.
- `surveydet/consistency.py` — evaluation of user-defined logical consistency rules across related survey items and collection of violated rule descriptions.
- `surveydet/ml_detector.py` — ordinal/numeric preprocessing and `sklearn.ensemble.IsolationForest` anomaly detection for multivariate response profiles.
- `surveydet/scoring.py` — calculation of `quality_score` (`0.0`–`100.0`, where `100.0` is clean), capped signal contributions, boolean flags, and human-readable suspicion `reasons`.
- `surveydet/pipeline.py` — `SurveyAuditor` class combining OOP orchestration with functional scoring/detection helpers.

## 4. Quality Score and Capped Penalty Logic
- Base score starts at `100.0` (`0.0` = heavily anomalous / unreliable, `100.0` = no anomalies detected).
- Each signal (`timing`, `patterns`, `consistency`, `isolation_forest`) has a configurable weight and maximum penalty cap so a single signal does not distort the entire score while multiple combined signals push the score sharply down.
- Output per respondent includes `quality_score`, `is_suspicious`, `flags`, and `reasons`.

## 5. Engineering, Documentation, and Deliverable Requirements
- Pythonic code (PEP 8, type hints, clear modularity) combining OOP and functional programming, using `numpy`, `pandas`, `scipy`, and `scikit-learn`.
- Every public class, method, and function must have a full docstring with usage examples; internal/private helpers may use a single-line summary docstring.
- All code, docstrings, comments, tests, examples, notebooks, and `README.md` body content (except the Ukrainian header block of `README.md`) must be written in English.
- Include `LICENSE`, `README.md`, public usage examples, `examples/survey_anomaly_demo.ipynb` on realistic/real survey data, and unit tests in `tests/`.
