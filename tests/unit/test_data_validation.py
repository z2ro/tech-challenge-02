"""Dataset validation tests."""

from __future__ import annotations

import pandas as pd
import pytest

from purchase_propensity.data.validation import validate_dataset


def test_validate_dataset_accepts_valid_data(sample_dataset: pd.DataFrame) -> None:
    validate_dataset(sample_dataset, target="Revenue")


def test_validate_dataset_rejects_missing_target(sample_dataset: pd.DataFrame) -> None:
    invalid = sample_dataset.drop(columns=["Revenue"])

    with pytest.raises(ValueError, match="Target column"):
        validate_dataset(invalid, target="Revenue", expected_columns=invalid.columns)


def test_validate_dataset_rejects_empty_data(sample_dataset: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(sample_dataset.iloc[0:0], target="Revenue")
