"""SurveyDet: Statistical and ML anomaly detection for survey responses."""

from .consistency import ConsistencyRule, check_logical_consistency
from .exceptions import ConfigurationError, InvalidInputError, SurveyDetError
from .ml_detector import IsolationForestConfig, detect_isolation_forest_anomalies
from .patterns import PatternConfig, detect_response_patterns
from .pipeline import AuditResult, SurveyAuditor
from .scoring import ScoringConfig, build_quality_report, compute_row_quality
from .timing import TimingConfig, detect_fast_completion
from .validators import iter_sliding_windows, validate_dataframe, validate_non_empty_df


from .statistics import (
    describe_survey,
    analyze_missing_values,
    analyze_response_distribution
)


__all__ = [
    "AuditResult",
    "ConfigurationError",
    "ConsistencyRule",
    "InvalidInputError",
    "IsolationForestConfig",
    "PatternConfig",
    "ScoringConfig",
    "SurveyAuditor",
    "SurveyDetError",
    "TimingConfig",
    "build_quality_report",
    "check_logical_consistency",
    "compute_row_quality",
    "detect_fast_completion",
    "detect_isolation_forest_anomalies",
    "detect_response_patterns",
    "iter_sliding_windows",
    "validate_dataframe",
    "validate_non_empty_df",
    "analyze_missing_values",
    "analyze_response_distribution",
    "describe_survey",
]
