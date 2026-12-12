"""Multivariate anomaly detection on survey responses using Isolation Forest."""

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer

from .exceptions import ConfigurationError, InvalidInputError
from .validators import validate_dataframe, validate_non_empty_df, validate_positive_number


@dataclass(frozen=True)
class IsolationForestConfig:
    """Configuration parameters for Isolation Forest multivariate anomaly detection.

    Parameters
    ----------
    contamination : float | str, default="auto"
        Expected proportion of outliers in the dataset passed to ``IsolationForest``.
    n_estimators : int, default=150
        Number of base isolation trees in the ensemble.
    random_state : int, default=42
        Random seed for reproducibility.
    min_samples_for_fit : int, default=10
        Minimum number of rows required to fit ``IsolationForest`` reliably.
    """

    contamination: float | str = "auto"
    n_estimators: int = 150
    random_state: int = 42
    min_samples_for_fit: int = 10

    def __post_init__(self) -> None:
        validate_positive_number(self.n_estimators, "n_estimators", allow_zero=False)
        validate_positive_number(self.min_samples_for_fit, "min_samples_for_fit", allow_zero=False)
        if isinstance(self.contamination, str):
            if self.contamination != "auto":
                raise ConfigurationError(
                    f"String 'contamination' must be 'auto', got {self.contamination!r}."
                )
        else:
            val = validate_positive_number(self.contamination, "contamination", allow_zero=False)
            if not (0.0 < val < 0.5):
                raise ConfigurationError(
                    f"Numeric 'contamination' must be in (0.0, 0.5), got {val}."
                )


def _encode_ordinal_matrix(df: pd.DataFrame, item_columns: Sequence[str]) -> np.ndarray:
    """Encode ordinal/numeric survey items into a numeric matrix with median imputation."""
    encoded = pd.DataFrame(index=df.index)
    for col in item_columns:
        numeric_series = pd.to_numeric(df[col], errors="coerce")
        if numeric_series.notna().sum() == 0:
            codes, _ = pd.factorize(df[col], sort=True)
            col_values = np.where(codes < 0, np.nan, codes.astype(float))
            encoded[col] = col_values
        else:
            encoded[col] = numeric_series.astype(float)

    imputer = SimpleImputer(strategy="median")
    matrix = imputer.fit_transform(encoded.to_numpy(dtype=float))
    return matrix


@validate_non_empty_df
def detect_isolation_forest_anomalies(
    df: pd.DataFrame,
    item_columns: Sequence[str],
    config: IsolationForestConfig | None = None,
) -> pd.DataFrame:
    """Detect multivariate response anomalies on ordinal/numeric items via Isolation Forest.

    Parameters
    ----------
    df : pd.DataFrame
        Survey dataset containing response columns.
    item_columns : Sequence[str]
        Names of ordinal or numeric columns used as features.
    config : IsolationForestConfig | None, optional
        Model configuration. Uses defaults if omitted.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``if_anomaly_score``, ``is_ml_anomaly``, and ``ml_reason`` columns.

    Raises
    ------
    InvalidInputError
        If ``item_columns`` is empty or missing from ``df``.

    Examples
    --------
    >>> import pandas as pd
    >>> normal = [[3, 3, 4, 3, 4] for _ in range(14)]
    >>> outlier = [[1, 5, 1, 5, 1]]
    >>> frame = pd.DataFrame(normal + outlier, columns=["q1", "q2", "q3", "q4", "q5"])
    >>> res = detect_isolation_forest_anomalies(frame, item_columns=list(frame.columns))
    >>> len(res) == 15 and "if_anomaly_score" in res.columns
    True
    """
    cfg = config if config is not None else IsolationForestConfig()
    items = list(item_columns)
    if not items:
        raise InvalidInputError("Parameter 'item_columns' must not be empty.")
    validate_dataframe(df, required_columns=items)

    if len(df) < int(cfg.min_samples_for_fit):
        return pd.DataFrame(
            {
                "if_anomaly_score": np.zeros(len(df), dtype=float),
                "is_ml_anomaly": np.zeros(len(df), dtype=bool),
                "ml_reason": ["" for _ in range(len(df))],
            },
            index=df.index,
        )

    matrix = _encode_ordinal_matrix(df, items)
    model = IsolationForest(
        contamination=cfg.contamination,
        n_estimators=int(cfg.n_estimators),
        random_state=int(cfg.random_state),
    )
    preds = model.fit_predict(matrix)
    # decision_function > 0 indicates normal points; < 0 indicates anomalies
    normality = model.decision_function(matrix)
    anomaly_strength = np.clip(-normality, 0.0, None)

    is_anom = preds == -1
    reasons = [
        f"Isolation Forest multivariate outlier (anomaly strength={strength:.3f})."
        if flag
        else ""
        for strength, flag in zip(anomaly_strength, is_anom)
    ]

    return pd.DataFrame(
        {
            "if_anomaly_score": anomaly_strength.astype(float),
            "is_ml_anomaly": is_anom.astype(bool),
            "ml_reason": reasons,
        },
        index=df.index,
    )
