"""Modeling unit tests."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from purchase_propensity.data.preprocessing import split_features_target
from purchase_propensity.modeling.evaluate import calculate_metrics
from purchase_propensity.modeling.predict import REQUIRED_FEATURES, predict_csv
from purchase_propensity.modeling.train import (
    _artifact_paths,
    _build_classifier,
    _comparison_payload,
    _fit_candidates,
    _mlflow_tags,
    _positive_scores,
    _select_best,
    _signature_example,
    _sklearn_scorer,
    _track_and_register,
    build_model_pipeline,
)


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


def test_predict_csv_raises_when_model_file_is_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Model file not found"):
        predict_csv(tmp_path / "missing.joblib", tmp_path / "input.csv", None)


def test_predict_csv_returns_predictions_without_output_file(
    sample_dataset: pd.DataFrame,
    tmp_path: Path,
) -> None:
    features = sample_dataset[REQUIRED_FEATURES].copy()
    model_path = tmp_path / "model.joblib"
    input_path = tmp_path / "input.csv"
    features["extra"] = "kept"
    features.to_csv(input_path, index=False)
    joblib.dump(_FakeModel(), model_path)

    predictions = predict_csv(model_path, input_path, None)

    assert predictions["prediction"].tolist() == [0, 1] * 6
    assert predictions["purchase_probability"].between(0, 1).all()
    assert "extra" in predictions.columns


def test_predict_csv_rejects_missing_required_columns(
    sample_dataset: pd.DataFrame,
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.joblib"
    input_path = tmp_path / "input.csv"
    joblib.dump(_FakeModel(), model_path)
    sample_dataset.drop(columns=["Administrative"]).to_csv(input_path, index=False)

    with pytest.raises(ValueError, match="Administrative"):
        predict_csv(model_path, input_path, None)


def test_private_training_helpers_cover_selection_payloads_and_errors(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    best = _select_best(
        [
            {"name": "low", "metrics": {"pr_auc": 0.2}},
            {"name": "high", "metrics": {"pr_auc": 0.9}},
        ],
        "pr_auc",
    )
    assert best["name"] == "high"
    assert _sklearn_scorer("pr_auc") == "average_precision"
    assert _sklearn_scorer("roc_auc") == "roc_auc"
    with pytest.raises(ValueError, match="Unsupported model"):
        _build_classifier("unknown", 42)
    assert _positive_scores(_FakeModel(), pd.DataFrame({"x": [1, 2]})) == [0.25, 0.75]
    payload = _comparison_payload(
        [{"name": "m", "metrics": {"f1": 1.0}, "search": _Search()}]
    )
    assert payload == {"m": {"metrics": {"f1": 1.0}, "best_params": {"p": 1}}}
    params = {
        "data": {"dataset_name": "ds", "target": "Revenue", "random_state": 42},
        "training": {"pipeline_version": "v1"},
    }
    assert _mlflow_tags("rf", params)["model_type"] == "rf"
    integer_example = _signature_example(
        pd.DataFrame({"a": pd.Series([1], dtype="int64")})
    )
    assert str(integer_example["a"].dtype) == "float64"
    monkeypatch.setattr(
        "purchase_propensity.modeling.train.project_path",
        lambda *parts: tmp_path.joinpath(*parts),
    )
    assert _artifact_paths()["model"] == tmp_path / "models" / "model.joblib"


def test_fit_candidates_skips_disabled_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fitted_models: list[str] = []

    class FakeGridSearch:
        def __init__(self, estimator: str, **_kwargs: object) -> None:
            self.best_estimator_ = f"best-{estimator}"
            self.best_params_ = {"classifier__C": 1.0}
            self.estimator = estimator

        def fit(self, _x_train: pd.DataFrame, _y_train: pd.Series) -> None:
            fitted_models.append(self.estimator)

    params = {
        "training": {
            "cv_folds": 2,
            "primary_metric": "pr_auc",
            "n_jobs": 1,
            "models": {
                "disabled": {"enabled": False, "params": {}},
                "enabled": {"enabled": True, "params": {"classifier__C": [1.0]}},
            },
        }
    }
    monkeypatch.setattr(
        "purchase_propensity.modeling.train.build_model_pipeline",
        lambda name, _random_state: name,
    )
    monkeypatch.setattr(
        "purchase_propensity.modeling.train.GridSearchCV",
        FakeGridSearch,
    )

    candidates = _fit_candidates(
        params,
        random_state=42,
        x_train=pd.DataFrame({"x": [0, 1, 2, 3]}),
        y_train=pd.Series([0, 1, 0, 1]),
    )

    assert fitted_models == ["enabled"]
    assert candidates == [
        {
            "name": "enabled",
            "model": "best-enabled",
            "search": candidates[0]["search"],
        }
    ]


def test_track_and_register_registers_best_run_from_logged_models(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    logged_examples: list[pd.DataFrame] = []
    registered = {}

    def fake_log_model_run(**kwargs: object) -> str:
        logged_examples.append(kwargs["input_example"])
        return f"run-{kwargs['model_name']}"

    def fake_register_model_version(_settings: object, run_id: str) -> str:
        registered["run_id"] = run_id
        return "7"

    monkeypatch.setattr(
        "purchase_propensity.modeling.train.log_model_run",
        fake_log_model_run,
    )
    monkeypatch.setattr(
        "purchase_propensity.modeling.train.register_model_version",
        fake_register_model_version,
    )
    monkeypatch.setattr(
        "purchase_propensity.modeling.train.load_settings",
        lambda: object(),
    )
    paths = {
        "metrics": tmp_path / "metrics.json",
        "comparison": tmp_path / "comparison.json",
        "report": tmp_path / "report.json",
        "matrix": tmp_path / "matrix.png",
    }
    comparison = [
        {
            "name": "low",
            "model": object(),
            "metrics": {"pr_auc": 0.1},
            "search": _Search(),
        },
        {
            "name": "high",
            "model": object(),
            "metrics": {"pr_auc": 0.9},
            "search": _Search(),
        },
    ]

    version = _track_and_register(
        best=comparison[1],
        comparison=comparison,
        params=_params(),
        paths=paths,
        register=True,
        training_features=pd.DataFrame({"feature": pd.Series([1], dtype="int64")}),
    )

    assert version == "7"
    assert registered == {"run_id": "run-high"}
    assert logged_examples[0]["feature"].dtype == "float64"


class _Search:
    best_params_ = {"p": 1}


def _params() -> dict[str, object]:
    return {
        "data": {
            "dataset_name": "test",
            "target": "Revenue",
            "random_state": 42,
        },
        "training": {"pipeline_version": "v1"},
    }


class _FakeModel:
    def predict_proba(self, features: pd.DataFrame) -> np.ndarray:
        rows = len(features)
        values = np.array([0.25, 0.75] * ((rows + 1) // 2))[:rows]
        return np.column_stack([1 - values, values])

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(int)
