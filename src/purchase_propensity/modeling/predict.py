"""Batch prediction utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from purchase_propensity.data.preprocessing import (
    BOOLEAN_COLUMNS,
    CATEGORICAL_COLUMNS,
    NUMERIC_COLUMNS,
)
from purchase_propensity.data.validation import validate_prediction_input

REQUIRED_FEATURES = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS + BOOLEAN_COLUMNS


def predict_csv(
    model_path: Path,
    input_path: Path,
    output_path: Path | None,
) -> pd.DataFrame:
    """Load a model and score a CSV file."""
    if not model_path.exists():
        msg = f"Model file not found: {model_path}"
        raise FileNotFoundError(msg)
    data = pd.read_csv(input_path)
    validate_prediction_input(data, REQUIRED_FEATURES)
    model: Any = joblib.load(model_path)
    probabilities = model.predict_proba(data[REQUIRED_FEATURES])[:, 1]
    predictions = model.predict(data[REQUIRED_FEATURES])
    output = data.copy()
    output["prediction"] = predictions.astype(int)
    output["purchase_probability"] = probabilities
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output.to_csv(output_path, index=False)
    return output
