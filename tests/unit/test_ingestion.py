"""Ingestion tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from purchase_propensity.data.ingestion import normalize_column_names, read_raw_dataset


def test_read_raw_dataset(sample_dataset: pd.DataFrame, tmp_path: Path) -> None:
    path = tmp_path / "raw.csv"
    sample_dataset.to_csv(path, index=False)

    data = read_raw_dataset(path, target="Revenue")

    assert data.shape == sample_dataset.shape


def test_read_raw_dataset_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Raw dataset not found"):
        read_raw_dataset(tmp_path / "missing.csv", target="Revenue")


def test_normalize_column_names_strips_whitespace() -> None:
    data = normalize_column_names(pd.DataFrame({" Revenue ": [True]}))

    assert "Revenue" in data.columns
