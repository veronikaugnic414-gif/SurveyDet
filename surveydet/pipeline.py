"""End-to-end OOP orchestration pipeline for auditing survey data quality."""

from dataclasses import dataclass
from typing import Sequence

import pandas as pd

from .consistency import ConsistencyRule, check_logical_consistency
from .exceptions import InvalidInputError
from .ml_detector import IsolationForestConfig, detect_isolation_forest_anomalies
from .patterns import PatternConfig, detect_response_patterns
from .scoring import ScoringConfig, build_quality_report
from .timing import TimingConfig, detect_fast_completion
from .validators import validate_dataframe, validate_non_empty_df


@dataclass
class AuditResult:
    """Container holding the unified quality report and individual detector outputs."""

    report: pd.DataFrame
    timing: pd.DataFrame | None
    patterns: pd.DataFrame
    consistency: pd.DataFrame
    ml: pd.DataFrame

    def suspicious_respondents(self) -> pd.DataFrame:
        """Return subset of respondents flagged as suspicious."""
        return self.report[self.report["is_suspicious"]].copy()

    def summary(self) -> dict[str, float | int]:
        """Return aggregate quality metrics across the audited survey sample."""
        total = int(len(self.report))
        suspicious = int(self.report["is_suspicious"].sum())
        scores = self.report["quality_score"]
        return {
            "total_respondents": total,
            "suspicious_count": suspicious,
            "suspicious_rate": round(suspicious / total, 4) if total > 0 else 0.0,
            "mean_quality_score": round(float(scores.mean()), 2) if total > 0 else 0.0,
            "median_quality_score": round(float(scores.median()), 2) if total > 0 else 0.0,
        }


class SurveyAuditor:
    """Configurable audit pipeline combining statistical, rule-based, and ML detectors."""

    def __init__(
        self,
        item_columns: Sequence[str],
        duration_col: str | None = "duration_sec",
        id_column: str | None = "respondent_id",
        consistency_rules: Sequence[ConsistencyRule] | None = None,
        timing_config: TimingConfig | None = None,
        pattern_config: PatternConfig | None = None,
        ml_config: IsolationForestConfig | None = None,
        scoring_config: ScoringConfig | None = None,
    ) -> None:
        items = list(item_columns)
        if not items:
            raise InvalidInputError("SurveyAuditor requires at least one item column.")
        self.item_columns: list[str] = items
        self.duration_col: str | None = duration_col
        self.id_column: str | None = id_column
        self.consistency_rules: list[ConsistencyRule] = (
            list(consistency_rules) if consistency_rules is not None else []
        )
        self.timing_config: TimingConfig = timing_config or TimingConfig()
        self.pattern_config: PatternConfig = pattern_config or PatternConfig()
        self.ml_config: IsolationForestConfig = ml_config or IsolationForestConfig()
        self.scoring_config: ScoringConfig = scoring_config or ScoringConfig()

    @validate_non_empty_df
    def audit(self, df: pd.DataFrame) -> AuditResult:
        """Run all configured detectors and produce an ``AuditResult``."""
        required = list(self.item_columns)
        if self.duration_col:
            required.append(self.duration_col)
        validate_dataframe(df, required_columns=required)

        timing_df: pd.DataFrame | None = None
        if self.duration_col:
            timing_df = detect_fast_completion(
                df,
                item_columns=self.item_columns,
                duration_col=self.duration_col,
                config=self.timing_config,
            )

        patterns_df = detect_response_patterns(
            df,
            item_columns=self.item_columns,
            config=self.pattern_config,
        )
        consistency_df = check_logical_consistency(
            df,
            rules=self.consistency_rules,
        )
        ml_df = detect_isolation_forest_anomalies(
            df,
            item_columns=self.item_columns,
            config=self.ml_config,
        )
        report_df = build_quality_report(
            base_df=df,
            timing_df=timing_df,
            patterns_df=patterns_df,
            consistency_df=consistency_df,
            ml_df=ml_df,
            id_column=self.id_column,
            config=self.scoring_config,
        )

        return AuditResult(
            report=report_df,
            timing=timing_df,
            patterns=patterns_df,
            consistency=consistency_df,
            ml=ml_df,
        )
