"""Input validation utilities, decorators, and generators for SurveyDet."""

from functools import wraps
from typing import Any, Callable, Iterable, Iterator, Sequence, TypeVar

import numpy as np
import pandas as pd

from .exceptions import ConfigurationError, InvalidInputError

F = TypeVar("F", bound=Callable[..., Any])


def _is_missing_scalar(value: Any) -> bool:
    """Return True if a scalar value represents a missing entry."""
    return value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value)


def validate_dataframe(
    df: pd.DataFrame,
    required_columns: Sequence[str] | None = None,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Validate that an object is a non-empty pandas DataFrame with required columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input survey dataset to validate.
    required_columns : Sequence[str] | None, optional
        Column names that must exist in ``df``.
    allow_empty : bool, default=False
        Whether an empty DataFrame is permitted.

    Returns
    -------
    pd.DataFrame
        The validated DataFrame instance.

    Raises
    ------
    InvalidInputError
        If ``df`` is not a DataFrame, is empty when disallowed, or misses columns.

    Examples
    --------
    >>> import pandas as pd
    >>> frame = pd.DataFrame({"q1": [1, 2], "q2": [3, 4]})
    >>> validate_dataframe(frame, required_columns=["q1"]).shape
    (2, 2)
    """
    if not isinstance(df, pd.DataFrame):
        raise InvalidInputError(f"Expected a pandas.DataFrame, got {type(df).__name__}.")
    if not allow_empty and df.empty:
        raise InvalidInputError("Input survey DataFrame must not be empty.")
    if required_columns:
        missing = [col for col in required_columns if col not in df.columns]
        if missing:
            raise InvalidInputError(f"Missing required column(s): {missing}.")
    return df


def validate_positive_number(
    value: float | int,
    name: str,
    allow_zero: bool = False,
) -> float:
    """Validate that a numeric parameter is finite and positive (or non-negative).

    Parameters
    ----------
    value : float | int
        Numeric value to check.
    name : str
        Parameter name used in error reporting.
    allow_zero : bool, default=False
        If True, zero is accepted; otherwise strictly greater than zero is required.

    Returns
    -------
    float
        Validated floating-point number.

    Raises
    ------
    ConfigurationError
        If ``value`` is boolean, non-numeric, NaN/Inf, or outside the allowed range.

    Examples
    --------
    >>> validate_positive_number(2.5, "min_sec_per_item")
    2.5
    >>> validate_positive_number(0, "offset", allow_zero=True)
    0.0
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ConfigurationError(f"Parameter '{name}' must be numeric, got {type(value).__name__}.")
    numeric_val = float(value)
    if not np.isfinite(numeric_val):
        raise ConfigurationError(f"Parameter '{name}' must be finite, got {value}.")
    if allow_zero and numeric_val < 0.0:
        raise ConfigurationError(f"Parameter '{name}' must be >= 0, got {numeric_val}.")
    if not allow_zero and numeric_val <= 0.0:
        raise ConfigurationError(f"Parameter '{name}' must be > 0, got {numeric_val}.")
    return numeric_val


def validate_non_empty_df(func: F) -> F:
    """Decorator ensuring the first positional or ``df`` keyword argument is a valid DataFrame.

    Parameters
    ----------
    func : Callable
        Function or method whose first data argument is a ``pandas.DataFrame``.

    Returns
    -------
    Callable
        Wrapped callable performing DataFrame validation before execution.

    Examples
    --------
    >>> import pandas as pd
    >>> @validate_non_empty_df
    ... def count_rows(df: pd.DataFrame) -> int:
    ...     return len(df)
    >>> count_rows(pd.DataFrame({"a": [1, 2, 3]}))
    3
    """

    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if "df" in kwargs:
            validate_dataframe(kwargs["df"])
        elif len(args) >= 2 and isinstance(args[1], pd.DataFrame):
            validate_dataframe(args[1])
        elif len(args) >= 1 and isinstance(args[0], pd.DataFrame):
            validate_dataframe(args[0])
        return func(*args, **kwargs)

    return wrapper  # type: ignore[return-value]


def iter_sliding_windows(sequence: Iterable[Any], window_size: int) -> Iterator[tuple[Any, ...]]:
    """Yield consecutive sliding windows of fixed size from an iterable sequence.

    Parameters
    ----------
    sequence : Iterable[Any]
        Input sequence of survey answers or tokens.
    window_size : int
        Positive integer specifying the window length.

    Yields
    ------
    tuple[Any, ...]
        Successive overlapping tuples of length ``window_size``.

    Raises
    ------
    ConfigurationError
        If ``window_size`` is not a positive integer.

    Examples
    --------
    >>> list(iter_sliding_windows([1, 2, 3, 4], 2))
    [(1, 2), (2, 3), (3, 4)]
    """
    if isinstance(window_size, bool) or not isinstance(window_size, int) or window_size <= 0:
        raise ConfigurationError(f"window_size must be a positive integer, got {window_size!r}.")
    items = list(sequence)
    for idx in range(len(items) - window_size + 1):
        yield tuple(items[idx : idx + window_size])
