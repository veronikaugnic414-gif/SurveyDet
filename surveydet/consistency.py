"""Logical consistency rule evaluation across related survey items."""

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .exceptions import ConfigurationError, InvalidInputError
from .validators import validate_dataframe, validate_non_empty_df


@dataclass(frozen=True)
class ConsistencyRule:
    """Declarative rule checking logical agreement between survey answers.

    Parameters
    ----------
    name : str
        Unique rule identifier used in flags and diagnostic reasons.
    predicate : Callable[[pd.Series], bool]
        Function taking a single respondent row (``pd.Series``) and returning
        ``True`` when a logical contradiction is detected.
    description : str, default=""
        Human-readable explanation of the contradiction.
    """

    name: str
    predicate: Callable[[pd.Series], bool]
    description: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ConfigurationError("ConsistencyRule 'name' must be a non-empty string.")
        if not callable(self.predicate):
            raise ConfigurationError("ConsistencyRule 'predicate' must be callable.")


@validate_non_empty_df
def check_logical_consistency(
    df: pd.DataFrame,
    rules: Sequence[ConsistencyRule] | None = None,
) -> pd.DataFrame:
    """Evaluate logical consistency rules across each respondent's answers.

    Parameters
    ----------
    df : pd.DataFrame
        Survey dataset where each row represents one respondent.
    rules : Sequence[ConsistencyRule] | None, optional
        Collection of ``ConsistencyRule`` objects to evaluate. If empty or ``None``,
        no contradictions are reported.

    Returns
    -------
    pd.DataFrame
        DataFrame with ``contradiction_count``, ``violated_rules``,
        ``has_inconsistency``, and ``consistency_reason`` columns.

    Raises
    ------
    InvalidInputError
        If ``df`` is invalid or ``rules`` contains non-``ConsistencyRule`` items.

    Examples
    --------
    >>> import pandas as pd
    >>> survey = pd.DataFrame({
    ...     "uses_delivery": [0, 1],
    ...     "delivery_rating": [5, 4],
    ... })
    >>> rule = ConsistencyRule(
    ...     name="no_delivery_but_rated",
    ...     predicate=lambda r: r["uses_delivery"] == 0 and r["delivery_rating"] >= 4,
    ...     description="Rated delivery despite not using it",
    ... )
    >>> res = check_logical_consistency(survey, rules=[rule])
    >>> bool(res.loc[0, "has_inconsistency"]) and not bool(res.loc[1, "has_inconsistency"])
    True
    """
    validate_dataframe(df)
    rule_list = list(rules) if rules is not None else []
    for item in rule_list:
        if not isinstance(item, ConsistencyRule):
            raise InvalidInputError(
                f"Expected ConsistencyRule instance, got {type(item).__name__}."
            )

    counts: list[int] = []
    violated_all: list[list[str]] = []
    flagged: list[bool] = []
    reasons: list[str] = []

    for _, row in df.iterrows():
        triggered_names: list[str] = []
        triggered_texts: list[str] = []
        for rule in rule_list:
            try:
                is_violated = bool(rule.predicate(row))
            except Exception as exc:
                raise InvalidInputError(
                    f"Failed evaluating consistency rule '{rule.name}': {exc}"
                ) from exc
            if is_violated:
                triggered_names.append(rule.name)
                label = rule.description.strip() if rule.description.strip() else rule.name
                triggered_texts.append(f"{rule.name} ({label})")

        counts.append(len(triggered_names))
        violated_all.append(triggered_names)
        flagged.append(bool(triggered_names))
        reasons.append(
            f"Logical inconsistency: {'; '.join(triggered_texts)}." if triggered_texts else ""
        )

    return pd.DataFrame(
        {
            "contradiction_count": np.array(counts, dtype=int),
            "violated_rules": violated_all,
            "has_inconsistency": np.array(flagged, dtype=bool),
            "consistency_reason": reasons,
        },
        index=df.index,
    )
