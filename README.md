# Предмет: Спеціальні мови програмування
# Тема РР: SurveyDet — Python-бібліотека для статистичного аналізу та виявлення аномальних і недостовірних відповідей у соцопитуваннях
# Виконавці: Угніч Вероніка Ігорівна (СА-23), Волосник (СА-22)

# SurveyDet

`SurveyDet` is a Python library for statistical analysis and detection of anomalous, careless, or unreliable responses (Insufficient Effort Responding / Careless Responding) in survey datasets.

## Key Features
- **Input Validation & Safety:** Schema checks, parameter validation with custom exceptions (`SurveyDetError`, `InvalidInputError`, `ConfigurationError`), a DataFrame validation decorator (`validate_non_empty_df`), and a sliding-window generator (`iter_sliding_windows`).
- **Response-Time Analysis (`surveydet.timing`):** Detects suspiciously fast completion using per-item duration, total duration, and sample lower-quantile thresholds.
- **Response-Pattern Analysis (`surveydet.patterns`):** Detects straight-lining (long streaks of identical answers), repeating cyclic sequences (such as `1-2-3-4-5`), and low answer variability.
- **Logical Consistency Checks (`surveydet.consistency`):** Evaluates declarative `ConsistencyRule` predicates across semantically related questions.
- **Multivariate Anomaly Detection (`surveydet.ml_detector`):** Applies `IsolationForest` on encoded ordinal/numeric survey items (without Mahalanobis distance, which is unsuitable for ordinal scales).
- **Composite Quality Score (`surveydet.scoring` & `surveydet.pipeline`):** Produces a `0.0`–`100.0` `quality_score` per respondent (`100.0` = clean), `is_suspicious` flags, active detector `flags`, and human-readable `reasons`.

## Installation

Install in editable mode from the repository root:

```bash
pip install -e .
import pandas as pd
from surveydet import ConsistencyRule, SurveyAuditor

survey_df = pd.DataFrame(
    {
        "respondent_id": ["R01", "R02", "R03", "R04", "R05", "R06"],
        "duration_sec": [8.0, 95.0, 88.0, 102.0, 76.0, 91.0],
        "uses_online_shop": [0, 1, 1, 1, 0, 1],
        "online_rating": [5, 4, 3, 4, 2, 5],
        "q1": [1, 4, 3, 4, 2, 5],
        "q2": [2, 3, 4, 3, 2, 4],
        "q3": [3, 4, 3, 5, 3, 4],
        "q4": [4, 3, 4, 4, 2, 5],
        "q5": [5, 4, 3, 3, 3, 4],
    }
)

rules = [
    ConsistencyRule(
        name="non_user_high_rating",
        predicate=lambda row: row["uses_online_shop"] == 0 and row["online_rating"] >= 4,
        description="Respondent rated online shopping high despite not using it",
    )
]

auditor = SurveyAuditor(
    item_columns=["online_rating", "q1", "q2", "q3", "q4", "q5"],
    duration_col="duration_sec",
    id_column="respondent_id",
    consistency_rules=rules,
)

result = auditor.audit(survey_df)
print(result.report[["respondent_id", "quality_score", "is_suspicious", "flags", "reasons"]])
print(result.summary())
