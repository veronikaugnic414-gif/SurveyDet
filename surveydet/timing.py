"""Response-time anomaly detection for SurveyDet."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .exceptions import InvalidInputError
from .validators import validate_dataframe, validate_non_empty_df, validate_positive_number


@dataclass(frozen=True)
class TimingConfig:
    """Configuration thresholds for detecting suspiciously fast survey completion.

    Parameters
    ----------
    min_sec_per_item : float, default=2.0
        Minimum acceptable average completion time in seconds per survey item.
    min_total_sec : float, default=10.0
        Minimum acceptable total survey duration in seconds.
    lower_quantile : float, default=0.05
        Sample quantile below which durations are treated as statistically fast.
    """

    min_sec_per_item: float = 2.0
    min_total_sec: float = 10.0
    lower_quantile: float = 0.05

    def __post_init__(self) -> None:
        validate_positive_number(self.min_sec_per_item, "min_sec_per_item", allow_zero=False)
        validate_positive_number(self.min_total_sec, "min_total_sec", allow_zero=True)
        if not (0.0 < self.lower_quantile < 0.5):
            raise InvalidInputError(
                f"Parameter 'lower_quantile' must be in (0.0, 0.5), got {self.lower_quantile}."
            )


@validate_non_empty_df
def detect_fast_completion(
    df: pd.DataFrame,
    item_columns: Sequence[str],
    duration_col: str = "duration_sec",
    config: TimingConfig | None = None,
) -> pd.DataFrame:
    """Flag respondents who complete the survey suspiciously fast.

    Parameters
    ----------
    df : pd.DataFrame
        Survey dataset containing response durations.
    item_columns : Sequence[str]
        Names of columns representing survey questions.
    duration_col : str, default="duration_sec"
        Column containing completion time in seconds.
    config : TimingConfig | None, optional
        Thresholds for timing anomaly detection. Uses defaults if omitted.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``sec_per_item``, ``is_fast_timing``, and ``timing_reason`` columns.

    Raises
    ------
    InvalidInputError
        If ``item_columns`` is empty, missing from ``df``, or ``duration_col`` is missing/invalid.

    Examples
    --------
    >>> import pandas as pd
    >>> data = pd.DataFrame({
    ...     "duration_sec": [4.0, 65.0, 58.0, 70.0],
    ...     "q1": [1, 3, 2, 4],
    ...     "q2": [1, 4, 3, 5],
    ... })
    >>> out = detect_fast_completion(data, item_columns=["q1", "q2"])
    >>> bool(out.loc[0, "is_fast_timing"])
    True
    """
    cfg = config if config is not None else TimingConfig()
    items = list(item_columns)
    if not items:
        raise InvalidInputError("Parameter 'item_columns' must not be empty.")
    validate_dataframe(df, required_columns=[*items, duration_col])

    durations = pd.to_numeric(df[duration_col], errors="coerce")
    if durations.isna().any() or (durations < 0).any():
        raise InvalidInputError(
            f"Column '{duration_col}' must contain non-negative numeric values without NaNs."
        )

    sec_per_item = durations / float(len(items))
    valid_durations = durations.to_numpy(dtype=float)
    quantile_cutoff = float(np.quantile(valid_durations, cfg.lower_quantile))

    is_fast = (
        (durations < cfg.min_total_sec)
        | (sec_per_item < cfg.min_sec_per_item)
        | (durations <= quantile_cutoff)
    )

    reasons: list[str] = []
    for total_sec, per_item, flagged in zip(durations, sec_per_item, is_fast):
        if not flagged:
            reasons.append("")
        else:
            reasons.append(
                f"Fast completion: {total_sec:.1f}s total ({per_item:.2f}s/item)."
            )

    return pd.DataFrame(
        {
            "sec_per_item": sec_per_item,
            "is_fast_timing": is_fast.astype(bool),
            "timing_reason": reasons,
        },
        index=df.index,
    )
