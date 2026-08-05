"""Raw dataset ingestion."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from purchase_propensity.data.validation import validate_dataset

LOGGER = logging.getLogger(__name__)


def read_raw_dataset(path: Path, target: str) -> pd.DataFrame:
    """Read and validate the raw online shoppers dataset."""
    if not path.exists():
        msg = f"Raw dataset not found: {path}"
        raise FileNotFoundError(msg)

    data = pd.read_csv(path)
    data = normalize_column_names(data)
    validate_dataset(data, target=target)
    LOGGER.info("Loaded dataset from %s with shape %s", path, data.shape)
    LOGGER.info("Target distribution: %s", data[target].value_counts().to_dict())
    return data


def normalize_column_names(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize known accidental whitespace in column names."""
    renamed = {column: column.strip() for column in data.columns}
    return data.rename(columns=renamed)
