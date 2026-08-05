"""Feature building tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from purchase_propensity.features.build_features import preprocess_dataset


def test_preprocess_dataset_writes_splits(
    sample_dataset: pd.DataFrame,
    tmp_path: Path,
) -> None:
    raw_path = tmp_path / "raw.csv"
    output_dir = tmp_path / "processed"
    sample_dataset.to_csv(raw_path, index=False)

    train_path, test_path = preprocess_dataset(raw_path=raw_path, output_dir=output_dir)

    assert train_path.exists()
    assert test_path.exists()
