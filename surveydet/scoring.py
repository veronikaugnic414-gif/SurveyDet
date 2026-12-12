"""Quality score calculation and diagnostic summary builders for SurveyDet."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .exceptions import ConfigurationError, InvalidInputError
from .validators import validate_dataframe, validate_non_empty_df, validate_positive_number


@dataclass(frozen=True)
class ScoringConfig:
    """Weights, caps, and suspicion threshold for computing respondent Quality Score."""

    timing_penalty: float = 25.0
    pattern_penalty: float = 25.0
    consistency_penalty_per_rule: float = 20.0
    max_consistency_penalty: float = 40.0
    ml_penalty: float = 30.0
    suspicious_threshold: float = 65.0

    def __post_init__(self) -> None:
        validate_positive_number(self.timing_penalty, "timing_penalty", allow_zero=True)
        validate_positive_number(self.pattern_penalty, "pattern_penalty", allow_zero=True)
        validate_positive_number(
            self.consistency_penalty_per_rule, "consistency_penalty_per_rule", allow_zero=True
        )
        validate_positive_number(
            self.max_consistency_penalty, "max_consistency_penalty", allow_zero=True
        )
        validate_positive_number(self.ml_penalty, "ml_penalty", allow_zero=True)
        if not (0.0 <= self.suspicious_threshold <= 100.0):
            raise ConfigurationError(
                f"Parameter 'suspicious_threshold' must be in [0.0, 100.0], got {self.suspicious_threshold}."
            )


def compute_row_quality(
    fast_timing: bool,
    pattern_anomaly: bool,
    contradiction_count: int,
    ml_anomaly: bool,
    reasons: Sequence[str],
    config: ScoringConfig | None = None,
) -> tuple[float, bool, list[str], str]:
    """Compute quality score, suspicion flag, active flags, and reason string for one row."""
    cfg = config if config is not None else ScoringConfig()
    if isinstance(contradiction_count, bool) or contradiction_count < 0:
        raise InvalidInputError(
            f"Parameter 'contradiction_count' must be a non-negative integer, got {contradiction_count!r}."
        )

    penalty = 0.0
    flags: list[str] = []

    if fast_timing:
        penalty += cfg.timing_penalty
        flags.append("fast_timing")
    if pattern_anomaly:
        penalty += cfg.pattern_penalty
        flags.append("pattern_anomaly")
    if contradiction_count > 0:
        c_pen = min(contradiction_count * cfg.consistency_penalty_per_rule, cfg.max_consistency_penalty)
        penalty += c_pen
        flags.append("logical_inconsistency")
    if ml_anomaly:
        penalty += cfg.ml_penalty
        flags.append("ml_outlier")

    quality_score = round(float(np.clip(100.0 - penalty, 0.0, 100.0)), 2)
    is_suspicious = bool(quality_score < cfg.suspicious_threshold or len(flags) >= 2)
    clean_reasons = [r.strip() for r in reasons if r and r.strip()]
    combined_reason = " | ".join(clean_reasons)
    return quality_score, is_suspicious, flags, combined_reason


@validate_non_empty_df
def build_quality_report(
    base_df: pd.DataFrame,
    timing_df: pd.DataFrame | None = None,
    patterns_df: pd.DataFrame | None = None,
    consistency_df: pd.DataFrame | None = None,
    ml_df: pd.DataFrame | None = None,
    id_column: str | None = "respondent_id",
    config: ScoringConfig | None = None,
) -> pd.DataFrame:
    """Combine detector outputs into a unified respondent quality table."""
    validate_dataframe(base_df)
    cfg = config if config is not None else ScoringConfig()
    n_rows = len(base_df)

    fast_arr = (
        timing_df["is_fast_timing"].to_numpy(dtype=bool)
        if timing_df is not None and "is_fast_timing" in timing_df.columns
        else np.zeros(n_rows, dtype=bool)
    )
    timing_reasons = (
        timing_df["timing_reason"].tolist()
        if timing_df is not None and "timing_reason" in timing_df.columns
        else [""] * n_rows
    )

    pat_arr = (
        patterns_df["is_pattern_anomaly"].to_numpy(dtype=bool)
        if patterns_df is not None and "is_pattern_anomaly" in patterns_df.columns
        else np.zeros(n_rows, dtype=bool)
    )
    pat_reasons = (
        patterns_df["pattern_reason"].tolist()
        if patterns_df is not None and "pattern_reason" in patterns_df.columns
        else [""] * n_rows
    )

    contra_arr = (
        consistency_df["contradiction_count"].to_numpy(dtype=int)
        if consistency_df is not None and "contradiction_count" in consistency_df.columns
        else np.zeros(n_rows, dtype=int)
    )
    cons_reasons = (
        consistency_df["consistency_reason"].tolist()
        if consistency_df is not None and "consistency_reason" in consistency_df.columns
        else [""] * n_rows
    )

    ml_arr = (
        ml_df["is_ml_anomaly"].to_numpy(dtype=bool)
        if ml_df is not None and "is_ml_anomaly" in ml_df.columns
        else np.zeros(n_rows, dtype=bool)
    )
    ml_reasons = (
        ml_df["ml_reason"].tolist()
        if ml_df is not None and "ml_reason" in ml_df.columns
        else [""] * n_rows
    )

    scores: list[float] = []
    suspicious_flags: list[bool] = []
    all_flags: list[list[str]] = []
    all_reasons: list[str] = []

    for idx in range(n_rows):
        row_reasons = [timing_reasons[idx], pat_reasons[idx], cons_reasons[idx], ml_reasons[idx]]
        q_score, is_susp, flags, reason_str = compute_row_quality(
            fast_timing=bool(fast_arr[idx]),
            pattern_anomaly=bool(pat_arr[idx]),
            contradiction_count=int(contra_arr[idx]),
            ml_anomaly=bool(ml_arr[idx]),
            reasons=row_reasons,
            config=cfg,
        )
        scores.append(q_score)
        suspicious_flags.append(is_susp)
        all_flags.append(flags)
        all_reasons.append(reason_str)

    result = pd.DataFrame(
        {
            "quality_score": np.array(scores, dtype=float),
            "is_suspicious": np.array(suspicious_flags, dtype=bool),
            "flags": all_flags,
            "reasons": all_reasons,
        },
        index=base_df.index,
    )

    if id_column and id_column in base_df.columns:
        result.insert(0, id_column, base_df[id_column].values)

    return result
