"""Custom exception hierarchy for the SurveyDet package."""


class SurveyDetError(Exception):
    """Base exception class for all SurveyDet-related errors.

    Examples
    --------
    >>> try:
    ...     raise SurveyDetError("General survey audit failure.")
    ... except SurveyDetError as exc:
    ...     str(exc)
    'General survey audit failure.'
    """


class InvalidInputError(SurveyDetError, ValueError):
    """Raised when input survey data or parameters have invalid structure or values.

    Examples
    --------
    >>> try:
    ...     raise InvalidInputError("Survey DataFrame cannot be empty.")
    ... except ValueError as exc:
    ...     isinstance(exc, SurveyDetError)
    True
    """


class ConfigurationError(SurveyDetError, ValueError):
    """Raised when detector thresholds, rules, or scoring weights are misconfigured.

    Examples
    --------
    >>> try:
    ...     raise ConfigurationError("Penalty weight must be non-negative.")
    ... except ConfigurationError as exc:
    ...     "non-negative" in str(exc)
    True
    """
