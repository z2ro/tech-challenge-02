"""Training pipeline integration tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import purchase_propensity.config as config
import purchase_propensity.modeling.train as train_module
from purchase_propensity.modeling.train import train_models


def test_train_models_with_synthetic_processed_data(
    sample_dataset: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    _write_test_params(tmp_path)
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    train = pd.concat([sample_dataset, sample_dataset], ignore_index=True)
    test = sample_dataset.copy()
    train.to_csv(processed_dir / "train.csv", index=False)
    test.to_csv(processed_dir / "test.csv", index=False)

    result = train_models(register=False)

    assert result.model_path.exists()
    assert result.metrics_path.exists()


def test_mlflow_input_example_uses_training_features(
    sample_dataset: pd.DataFrame,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    _write_test_params(tmp_path)
    processed_dir = tmp_path / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    train = pd.concat([sample_dataset, sample_dataset], ignore_index=True)
    test = sample_dataset.copy()
    train["Administrative"] = range(100, 100 + len(train))
    test["Administrative"] = range(900, 900 + len(test))
    train.to_csv(processed_dir / "train.csv", index=False)
    test.to_csv(processed_dir / "test.csv", index=False)
    captured_examples: list[pd.DataFrame] = []

    def fake_log_model_run(
        model: object,
        model_name: str,
        metrics: dict[str, float],
        params: dict[str, object],
        tags: dict[str, str],
        artifacts: list[Path],
        input_example: pd.DataFrame | None = None,
    ) -> str:
        _ = (model, metrics, params, tags, artifacts)
        assert input_example is not None
        captured_examples.append(input_example.copy())
        return model_name

    monkeypatch.setattr(train_module, "configure_mlflow", lambda _settings: None)
    monkeypatch.setattr(train_module, "log_model_run", fake_log_model_run)

    train_models(register=False)

    assert captured_examples
    for example in captured_examples:
        assert "Revenue" not in example.columns
        assert example["Administrative"].between(100, 899).all()


def _write_test_params(project_root: Path) -> None:
    project_root.joinpath("params.yaml").write_text(
        """
data:
  dataset_name: test
  raw_filename: raw.csv
  processed_train_filename: train.csv
  processed_test_filename: test.csv
  target: Revenue
  test_size: 0.2
  random_state: 42
training:
  primary_metric: pr_auc
  classification_threshold: 0.5
  cv_folds: 3
  n_jobs: 1
  pipeline_version: "test"
  models:
    logistic_regression:
      enabled: true
      params:
        classifier__C: [1.0]
        classifier__solver: ["liblinear"]
    random_forest:
      enabled: true
      params:
        classifier__n_estimators: [10]
        classifier__max_depth: [4]
        classifier__min_samples_leaf: [1]
""",
        encoding="utf-8",
    )
