"""Dataset validation helpers."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd

EXPECTED_COLUMNS = {
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
    "Revenue",
}


def validate_dataset(
    data: pd.DataFrame,
    target: str,
    expected_columns: Iterable[str] = EXPECTED_COLUMNS,
) -> None:
    """Validate raw or processed input data."""
    if data.empty:
        msg = "Dataset is empty."
        raise ValueError(msg)
    if target not in data.columns:
        msg = f"Target column '{target}' not found."
        raise ValueError(msg)
    missing_columns = sorted(set(expected_columns) - set(data.columns))
    if missing_columns:
        msg = f"Dataset is missing expected columns: {missing_columns}"
        raise ValueError(msg)


def validate_prediction_input(
    data: pd.DataFrame,
    required_columns: Iterable[str],
) -> None:
    """Validate a prediction input dataframe."""
    if data.empty:
        msg = "Prediction input is empty."
        raise ValueError(msg)
    missing_columns = sorted(set(required_columns) - set(data.columns))
    if missing_columns:
        msg = f"Prediction input is missing columns: {missing_columns}"
        raise ValueError(msg)
