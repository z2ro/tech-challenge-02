"""Modeling unit tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from purchase_propensity.data.preprocessing import split_features_target
from purchase_propensity.modeling.evaluate import calculate_metrics
from purchase_propensity.modeling.predict import predict_csv
from purchase_propensity.modeling.train import build_model_pipeline


def test_calculate_metrics_returns_expected_keys() -> None:
    metrics = calculate_metrics(
        pd.Series([0, 1, 0, 1]),
        [0.1, 0.9, 0.2, 0.8],
        threshold=0.5,
    )

    assert set(metrics) == {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "pr_auc",
    }
    assert metrics["pr_auc"] == 1.0


def test_build_model_pipeline_can_fit(sample_dataset: pd.DataFrame) -> None:
    features, target = split_features_target(sample_dataset, "Revenue")
    pipeline = build_model_pipeline("logistic_regression", random_state=42)

    pipeline.fit(features, target)

    assert pipeline.predict_proba(features).shape == (len(features), 2)


def test_model_serialization_and_prediction(
    sample_dataset: pd.DataFrame,
    tmp_path: Path,
) -> None:
    features, target = split_features_target(sample_dataset, "Revenue")
    pipeline = build_model_pipeline("random_forest", random_state=42)
    pipeline.fit(features, target)
    model_path = tmp_path / "model.joblib"
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "predictions.csv"
    joblib.dump(pipeline, model_path)
    features.to_csv(input_path, index=False)

    predictions = predict_csv(model_path, input_path, output_path)

    assert output_path.exists()
    assert "purchase_probability" in predictions.columns
