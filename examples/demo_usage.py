"""Standalone usage example for the SurveyDet package."""

import pandas as pd

from surveydet import ConsistencyRule, SurveyAuditor


def main() -> None:
    """Run a sample survey audit and display flagged respondents."""
    df = pd.DataFrame(
        {
            "respondent_id": [f"resp_{i}" for i in range(1, 16)],
            "duration_sec": [
                7.0, 85.0, 92.0, 78.0, 105.0,
                14.0, 88.0, 94.0, 81.0, 99.0,
                75.0, 89.0, 91.0, 84.0, 96.0,
            ],
            "has_pet": [0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1],
            "pet_care_score": [5, 4, 5, 2, 4, 3, 4, 1, 5, 4, 2, 3, 4, 2, 5],
            "q1": [1, 4, 3, 4, 5, 3, 4, 2, 4, 3, 5, 4, 3, 2, 4],
            "q2": [2, 3, 4, 3, 4, 3, 4, 3, 3, 4, 4, 3, 4, 3, 3],
            "q3": [3, 4, 3, 4, 5, 3, 3, 2, 4, 4, 3, 4, 3, 3, 4],
            "q4": [4, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4, 4, 3, 2, 4],
            "q5": [5, 4, 4, 3, 5, 3, 4, 3, 3, 4, 4, 3, 4, 3, 5],
        }
    )

    rules = [
        ConsistencyRule(
            name="no_pet_high_care_score",
            predicate=lambda r: r["has_pet"] == 0 and r["pet_care_score"] >= 4,
            description="High pet care score reported without owning a pet",
        )
    ]

    auditor = SurveyAuditor(
        item_columns=["pet_care_score", "q1", "q2", "q3", "q4", "q5"],
        duration_col="duration_sec",
        id_column="respondent_id",
        consistency_rules=rules,
    )
    audit_result = auditor.audit(df)

    print("Summary:", audit_result.summary())
    print("\nSuspicious respondents:")
    print(audit_result.suspicious_respondents()[["respondent_id", "quality_score", "flags", "reasons"]])


if __name__ == "__main__":
    main()
