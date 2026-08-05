"""Preprocessing and train/test splitting utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC_COLUMNS = [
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
]
CATEGORICAL_COLUMNS = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
]
BOOLEAN_COLUMNS = ["Weekend"]


def split_features_target(
    data: pd.DataFrame,
    target: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Split a dataframe into features and binary target."""
    features = data.drop(columns=[target])
    labels = data[target].astype(int)
    return features, labels


def split_train_test(
    data: pd.DataFrame,
    target: str,
    test_size: float,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a stratified train/test split before learned transformations."""
    train, test = train_test_split(
        data,
        test_size=test_size,
        random_state=random_state,
        stratify=data[target],
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def save_processed_splits(
    train: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path,
) -> None:
    """Save train and test splits to the processed data directory."""
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "train.csv", index=False)
    test.to_csv(output_dir / "test.csv", index=False)


def identify_feature_columns(data: pd.DataFrame, target: str) -> dict[str, list[str]]:
    """Identify model feature columns by semantic type."""
    available = set(data.drop(columns=[target]).columns)
    return {
        "numeric": [column for column in NUMERIC_COLUMNS if column in available],
        "categorical": [
            column for column in CATEGORICAL_COLUMNS if column in available
        ],
        "boolean": [column for column in BOOLEAN_COLUMNS if column in available],
    }


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build a scikit-learn preprocessing transformer."""
    numeric_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median"))
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    numeric_pipeline = Pipeline(steps=numeric_steps)
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    boolean_pipeline = Pipeline(
        steps=[
            ("to_int", FunctionTransformer(_cast_boolean_to_int)),
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, NUMERIC_COLUMNS),
            ("categorical", categorical_pipeline, CATEGORICAL_COLUMNS),
            ("boolean", boolean_pipeline, BOOLEAN_COLUMNS),
        ],
        remainder="drop",
    )


def _cast_boolean_to_int(data: pd.DataFrame) -> pd.DataFrame:
    return data.astype(int)
