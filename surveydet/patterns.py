"""Response-pattern and straight-lining detection for SurveyDet."""

from collections import Counter
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .exceptions import InvalidInputError
from .validators import _is_missing_scalar, iter_sliding_windows, validate_dataframe, validate_non_empty_df, validate_positive_number


@dataclass(frozen=True)
class PatternConfig:
    """Thresholds for detecting straight-lining, cycles, and low answer diversity.

    Parameters
    ----------
    max_identical_streak : int, default=5
        Minimum consecutive identical answers treated as straight-lining.
    min_cycle_repeats : int, default=2
        Minimum consecutive repetitions of a sequence window to flag a cyclic pattern.
    min_unique_ratio : float, default=0.2
        Minimum ratio of unique answers to non-missing answers before flagging low variability.
    """

    max_identical_streak: int = 5
    min_cycle_repeats: int = 2
    min_unique_ratio: float = 0.2

    def __post_init__(self) -> None:
        validate_positive_number(self.max_identical_streak, "max_identical_streak", allow_zero=False)
        validate_positive_number(self.min_cycle_repeats, "min_cycle_repeats", allow_zero=False)
        if not (0.0 <= self.min_unique_ratio <= 1.0):
            raise InvalidInputError(
                f"Parameter 'min_unique_ratio' must be in [0.0, 1.0], got {self.min_unique_ratio}."
            )


def _longest_identical_streak(values: Sequence[Any]) -> int:
    """Return the maximum number of consecutive equal non-missing values."""
    best = 0
    current = 0
    prev: Any = object()
    for val in values:
        if _is_missing_scalar(val):
            current = 0
            prev = object()
            continue
        if val == prev:
            current += 1
        else:
            current = 1
            prev = val
        if current > best:
            best = current
    return best


def _has_repeating_cycle(values: Sequence[Any], min_repeats: int) -> tuple[bool, tuple[Any, ...] | None]:
    """Detect adjacent repeating blocks of length 2..5 (such as 1-2-3-4-5)."""
    clean = [v for v in values if not _is_missing_scalar(v)]
    n_items = len(clean)
    for win_size in range(2, 6):
        needed = win_size * min_repeats
        if n_items < needed:
            continue
        windows = list(iter_sliding_windows(clean, win_size))
        for start_idx in range(0, len(windows) - (min_repeats - 1) * win_size):
            pattern = windows[start_idx]
            if len(set(pattern)) == 1:
                continue
            matched = True
            for rep in range(1, min_repeats):
                next_window = windows[start_idx + rep * win_size]
                if next_window != pattern:
                    matched = False
                    break
            if matched:
                return True, pattern
    return False, None


def _unique_ratio(values: Sequence[Any]) -> float:
    """Compute ratio of distinct non-missing answers to total non-missing answers."""
    clean = [v for v in values if not _is_missing_scalar(v)]
    if not clean:
        return 0.0
    return len(set(clean)) / float(len(clean))


@validate_non_empty_df
def detect_response_patterns(
    df: pd.DataFrame,
    item_columns: Sequence[str],
    config: PatternConfig | None = None,
) -> pd.DataFrame:
    """Detect straight-lining, repeating cycles, and low variability in survey answers.

    Parameters
    ----------
    df : pd.DataFrame
        Survey dataset containing answer columns.
    item_columns : Sequence[str]
        Names of columns representing survey items in answering order.
    config : PatternConfig | None, optional
        Pattern detection thresholds. Uses defaults if omitted.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``max_streak``, ``has_cycle``, ``unique_ratio``,
        ``is_pattern_anomaly``, and ``pattern_reason`` columns.

    Raises
    ------
    InvalidInputError
        If ``item_columns`` is empty or missing from ``df``.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({
    ...     "q1": [1, 3, 1],
    ...     "q2": [2, 3, 2],
    ...     "q3": [3, 3, 3],
    ...     "q4": [4, 3, 4],
    ...     "q5": [5, 3, 5],
    ...     "q6": [1, 3, 1],
    ...     "q7": [2, 3, 2],
    ...     "q8": [3, 3, 3],
    ...     "q9": [4, 3, 4],
    ...     "q10": [5, 3, 5],
    ... })
    >>> res = detect_response_patterns(frame, item_columns=list(frame.columns))
    >>> bool(res.loc[0, "has_cycle"]) and bool(res.loc[1, "is_pattern_anomaly"])
    True
    """
    cfg = config if config is not None else PatternConfig()
    items = list(item_columns)
    if not items:
        raise InvalidInputError("Parameter 'item_columns' must not be empty.")
    validate_dataframe(df, required_columns=items)

    streaks: list[int] = []
    cycles: list[bool] = []
    ratios: list[float] = []
    flagged_list: list[bool] = []
    reasons: list[str] = []

    for row in df[items].itertuples(index=False, name=None):
        streak = _longest_identical_streak(row)
        has_cyc, cyc_pat = _has_repeating_cycle(row, cfg.min_cycle_repeats)
        ratio = _unique_ratio(row)

        row_reasons: list[str] = []
        if streak >= int(cfg.max_identical_streak):
            row_reasons.append(f"identical streak of {streak} items")
        if has_cyc and cyc_pat is not None:
            pat_str = "-".join(str(x) for x in cyc_pat)
            row_reasons.append(f"repeating pattern ({pat_str})")
        if len([v for v in row if not _is_missing_scalar(v)]) >= 4 and ratio < cfg.min_unique_ratio:
            row_reasons.append(f"low answer diversity (unique ratio={ratio:.2f})")

        streaks.append(streak)
        cycles.append(has_cyc)
        ratios.append(ratio)
        flagged_list.append(bool(row_reasons))
        reasons.append("; ".join(row_reasons))

    return pd.DataFrame(
        {
            "max_streak": np.array(streaks, dtype=int),
            "has_cycle": np.array(cycles, dtype=bool),
            "unique_ratio": np.array(ratios, dtype=float),
            "is_pattern_anomaly": np.array(flagged_list, dtype=bool),
            "pattern_reason": reasons,
        },
        index=df.index,
    )
