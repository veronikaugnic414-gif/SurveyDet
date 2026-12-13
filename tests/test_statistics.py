
import pandas as pd
import pytest

from surveydet import (
    InvalidInputError,
    describe_survey,
    analyze_missing_values,
    analyze_response_distribution
)


def test_describe_survey():
    df = pd.DataFrame({
        "age": [18, 20, 22],
        "rating": [3, 4, 5],
        "gender": ["F", "M", "F"]
    })

    result = describe_survey(df)

    assert result["respondents"] == 3
    assert result["columns"] == 3
    assert result["numeric_statistics"].loc["mean", "age"] == 20


def test_analyze_missing_values():
    df = pd.DataFrame({
        "age": [18, None, 22, 24],
        "rating": [5, 4, None, 3]
    })

    result = analyze_missing_values(df)

    assert result.loc["age", "missing_count"] == 1
    assert result.loc["age", "missing_percent"] == 25
    assert result.loc["rating", "missing_count"] == 1


def test_analyze_response_distribution():
    df = pd.DataFrame({
        "satisfaction": [5, 4, 5, 3, 5]
    })

    result = analyze_response_distribution(df, "satisfaction")

    assert result.loc[5, "count"] == 3
    assert result.loc[5, "percentage"] == 60
    assert result.loc[4, "count"] == 1


def test_invalid_input():
    df = pd.DataFrame({
        "age": [18, 20, 22]
    })

    with pytest.raises(InvalidInputError):
        analyze_response_distribution(df, "unknown_column")
