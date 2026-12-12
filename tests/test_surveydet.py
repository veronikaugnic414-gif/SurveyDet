"""Unit tests for SurveyDet modules and SurveyAuditor pipeline."""

import pandas as pd
import pytest

from surveydet import (
    ConfigurationError,
    ConsistencyRule,
    InvalidInputError,
    SurveyAuditor,
    iter_sliding_windows,
)


def test_iter_sliding_windows_and_invalid_size() -> None:
    """Verify sliding window generator output and invalid window size error."""
    assert list(iter_sliding_windows([1, 2, 3, 4, 5], 3)) == [(1, 2, 3), (2, 3, 4), (3, 4, 5)]
    with pytest.raises(ConfigurationError):
        list(iter_sliding_windows([1, 2, 3], 0))


def test_invalid_dataframe_raises_error() -> None:
    """Ensure empty or non-DataFrame inputs raise InvalidInputError."""
    auditor = SurveyAuditor(item_columns=["q1", "q2"], duration_col=None)
    with pytest.raises(InvalidInputError):
        auditor.audit(pd.DataFrame())


def test_end_to_end_survey_audit_detects_anomalies() -> None:
    """Verify timing, pattern, and logical inconsistency detection in SurveyAuditor."""
    rows = []
    for i in range(12):
        rows.append(
            {
                "respondent_id": f"ok_{i}",
                "duration_sec": 90.0 + i,
                "used_service": 1,
                "service_rating": 4,
                "q1": 4,
                "q2": 3,
                "q3": 5,
                "q4": 3,
                "q5": 4,
            }
        )
    rows.append(
        {
            "respondent_id": "bad_fast_logic",
            "duration_sec": 3.0,
            "used_service": 0,
            "service_rating": 5,
            "q1": 3,
            "q2": 4,
            "q3": 2,
            "q4": 4,
            "q5": 3,
        }
    )
    rows.append(
        {
            "respondent_id": "bad_straight",
            "duration_sec": 85.0,
            "used_service": 1,
            "service_rating": 2,
            "q1": 2,
            "q2": 2,
            "q3": 2,
            "q4": 2,
            "q5": 2,
        }
    )

    df = pd.DataFrame(rows)
    rules = [
        ConsistencyRule(
            name="unused_service_rated",
            predicate=lambda r: r["used_service"] == 0 and r["service_rating"] >= 4,
            description="Rated service without using it",
        )
    ]
    auditor = SurveyAuditor(
        item_columns=["service_rating", "q1", "q2", "q3", "q4", "q5"],
        duration_col="duration_sec",
        id_column="respondent_id",
        consistency_rules=rules,
    )
    res = auditor.audit(df)
    flagged_ids = set(res.suspicious_respondents()["respondent_id"])
    assert "bad_fast_logic" in flagged_ids
    assert "bad_straight" in flagged_ids
    assert "ok_0" not in flagged_ids
