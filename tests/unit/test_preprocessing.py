"""Preprocessing tests."""

from __future__ import annotations

import pandas as pd

from purchase_propensity.data.preprocessing import (
    build_preprocessor,
    identify_feature_columns,
    split_features_target,
    split_train_test,
)


def test_identify_feature_columns(sample_dataset: pd.DataFrame) -> None:
    columns = identify_feature_columns(sample_dataset, target="Revenue")

    assert "Administrative" in columns["numeric"]
    assert "Month" in columns["categorical"]
    assert "Weekend" in columns["boolean"]


def test_build_preprocessor_transforms_data(sample_dataset: pd.DataFrame) -> None:
    features, _ = split_features_target(sample_dataset, target="Revenue")
    preprocessor = build_preprocessor(scale_numeric=True)

    transformed = preprocessor.fit_transform(features)

    assert transformed.shape[0] == len(sample_dataset)


def test_split_train_test_keeps_target_distribution(
    sample_dataset: pd.DataFrame,
) -> None:
    train, test = split_train_test(
        sample_dataset,
        "Revenue",
        test_size=0.5,
        random_state=42,
    )

    assert set(train["Revenue"].unique()) == {False, True}
    assert set(test["Revenue"].unique()) == {False, True}
