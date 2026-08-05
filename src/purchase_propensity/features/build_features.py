"""Feature-building command for the DVC and CLI pipeline."""

from __future__ import annotations

import logging
from pathlib import Path

from purchase_propensity.config import load_params, project_path
from purchase_propensity.data.ingestion import read_raw_dataset
from purchase_propensity.data.preprocessing import (
    save_processed_splits,
    split_train_test,
)

LOGGER = logging.getLogger(__name__)


def preprocess_dataset(
    raw_path: Path | None = None,
    output_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Read raw data, validate it, split it and save processed CSV files."""
    params = load_params()
    data_params = params["data"]
    target = str(data_params["target"])
    input_path = raw_path or project_path(
        "data",
        "raw",
        str(data_params["raw_filename"]),
    )
    processed_dir = output_dir or project_path("data", "processed")

    data = read_raw_dataset(input_path, target=target)
    train, test = split_train_test(
        data=data,
        target=target,
        test_size=float(data_params["test_size"]),
        random_state=int(data_params["random_state"]),
    )
    save_processed_splits(train, test, processed_dir)
    LOGGER.info("Saved processed train/test splits to %s", processed_dir)
    return processed_dir / "train.csv", processed_dir / "test.csv"
