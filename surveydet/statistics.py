
"""Descriptive statistical analysis for survey datasets."""

import pandas as pd

from .validators import validate_dataframe


def describe_survey(df: pd.DataFrame) -> dict:
    """Calculate general descriptive statistics."""
    validate_dataframe(df)

    numeric_data = df.select_dtypes(include="number")

    return {
        "respondents": len(df),
        "columns": len(df.columns),
        "numeric_statistics": numeric_data.describe()
    }


def analyze_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze missing values in a survey dataset."""
    validate_dataframe(df)

    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100

    result = pd.DataFrame({
        "missing_count": missing_count,
        "missing_percent": missing_percent
    })

    return result


def analyze_response_distribution(
    df: pd.DataFrame,
    column: str
) -> pd.DataFrame:
    """Calculate counts and percentages of responses."""
    validate_dataframe(df, required_columns=[column])

    counts = df[column].value_counts(dropna=False)

    percentages = df[column].value_counts(
        normalize=True,
        dropna=False
    ) * 100

    result = pd.DataFrame({
        "count": counts,
        "percentage": percentages
    })

    return result
