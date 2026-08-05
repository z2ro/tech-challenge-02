"""Model training pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from purchase_propensity.config import load_params, load_settings, project_path
from purchase_propensity.data.preprocessing import (
    build_preprocessor,
    split_features_target,
)
from purchase_propensity.modeling.evaluate import (
    build_classification_report,
    calculate_metrics,
    save_confusion_matrix,
    save_json,
)
from purchase_propensity.modeling.registry import (
    configure_mlflow,
    log_model_run,
    register_model_version,
)

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed training execution."""

    best_model_name: str
    best_metric: float
    model_path: Path
    metrics_path: Path
    model_version: str | None


def train_models(register: bool = False) -> TrainingResult:
    """Train configured models, track runs and persist the best pipeline."""
    params = load_params()
    settings = load_settings()
    paths = _artifact_paths()
    train_data = pd.read_csv(project_path("data", "processed", "train.csv"))
    test_data = pd.read_csv(project_path("data", "processed", "test.csv"))
    x_train, y_train = split_features_target(train_data, params["data"]["target"])
    x_test, y_test = split_features_target(test_data, params["data"]["target"])

    configure_mlflow(settings)
    results = _fit_candidates(params, settings.random_state, x_train, y_train)
    comparison = _evaluate_candidates(results, x_test, y_test, params, paths)
    best = _select_best(comparison, str(params["training"]["primary_metric"]))
    paths["model"].parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], paths["model"])
    model_version = _track_and_register(
        best, comparison, params, paths, register, x_train
    )
    return TrainingResult(
        best_model_name=str(best["name"]),
        best_metric=float(best["metrics"][params["training"]["primary_metric"]]),
        model_path=paths["model"],
        metrics_path=paths["metrics"],
        model_version=model_version,
    )


def build_model_pipeline(model_name: str, random_state: int) -> Pipeline:
    """Build a full preprocessing and classifier pipeline."""
    scale_numeric = model_name == "logistic_regression"
    classifier = _build_classifier(model_name, random_state)
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("classifier", classifier),
        ]
    )


def _fit_candidates(
    params: dict[str, Any],
    random_state: int,
    x_train: pd.DataFrame,
    y_train: pd.Series,
) -> list[dict[str, Any]]:
    cv = StratifiedKFold(
        n_splits=int(params["training"]["cv_folds"]),
        shuffle=True,
        random_state=random_state,
    )
    candidates = []
    for name, config in params["training"]["models"].items():
        if not bool(config["enabled"]):
            continue
        search = GridSearchCV(
            estimator=build_model_pipeline(name, random_state),
            param_grid=config["params"],
            scoring=_sklearn_scorer(str(params["training"]["primary_metric"])),
            cv=cv,
            n_jobs=int(params["training"]["n_jobs"]),
        )
        search.fit(x_train, y_train)
        candidates.append(
            {"name": name, "model": search.best_estimator_, "search": search}
        )
    return candidates


def _evaluate_candidates(
    candidates: list[dict[str, Any]],
    x_test: pd.DataFrame,
    y_test: pd.Series,
    params: dict[str, Any],
    paths: dict[str, Path],
) -> list[dict[str, Any]]:
    threshold = float(params["training"]["classification_threshold"])
    comparison = []
    for candidate in candidates:
        scores = _positive_scores(candidate["model"], x_test)
        metrics = calculate_metrics(y_test, scores, threshold)
        candidate.update({"metrics": metrics, "scores": scores})
        comparison.append(candidate)
    best = _select_best(comparison, str(params["training"]["primary_metric"]))
    _save_training_artifacts(best, comparison, y_test, threshold, paths)
    return comparison


def _track_and_register(
    best: dict[str, Any],
    comparison: list[dict[str, Any]],
    params: dict[str, Any],
    paths: dict[str, Path],
    register: bool,
    training_features: pd.DataFrame,
) -> str | None:
    input_example = _signature_example(training_features).head(5)
    run_ids = {}
    for item in comparison:
        run_ids[item["name"]] = log_model_run(
            model=item["model"],
            model_name=item["name"],
            metrics=item["metrics"],
            params=item["search"].best_params_,
            tags=_mlflow_tags(item["name"], params),
            artifacts=[
                paths["metrics"],
                paths["comparison"],
                paths["report"],
                paths["matrix"],
            ],
            input_example=input_example.head(5),
        )
    if not register:
        return None
    return register_model_version(load_settings(), run_ids[best["name"]])


def _build_classifier(model_name: str, random_state: int) -> object:
    if model_name == "logistic_regression":
        return LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        )
    if model_name == "random_forest":
        return RandomForestClassifier(
            class_weight="balanced",
            random_state=random_state,
        )
    msg = f"Unsupported model configured: {model_name}"
    raise ValueError(msg)


def _sklearn_scorer(metric_name: str) -> str:
    if metric_name == "pr_auc":
        return "average_precision"
    return metric_name


def _positive_scores(model: Pipeline, features: pd.DataFrame) -> list[float]:
    probabilities = model.predict_proba(features)
    return [float(value) for value in probabilities[:, 1]]


def _select_best(comparison: list[dict[str, Any]], metric_name: str) -> dict[str, Any]:
    return max(comparison, key=lambda item: item["metrics"][metric_name])


def _save_training_artifacts(
    best: dict[str, Any],
    comparison: list[dict[str, Any]],
    y_test: pd.Series,
    threshold: float,
    paths: dict[str, Path],
) -> None:
    save_json(best["metrics"], paths["metrics"])
    report = build_classification_report(y_test, best["scores"], threshold)
    save_json(report, paths["report"])
    save_confusion_matrix(y_test, best["scores"], threshold, paths["matrix"])
    save_json(_comparison_payload(comparison), paths["comparison"])


def _comparison_payload(comparison: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        item["name"]: {
            "metrics": item["metrics"],
            "best_params": item["search"].best_params_,
        }
        for item in comparison
    }


def _artifact_paths() -> dict[str, Path]:
    return {
        "metrics": project_path("reports", "metrics", "metrics.json"),
        "comparison": project_path("reports", "metrics", "model_comparison.json"),
        "report": project_path("reports", "classification_report.json"),
        "matrix": project_path("reports", "figures", "confusion_matrix.png"),
        "model": project_path("models", "model.joblib"),
    }


def _mlflow_tags(model_name: str, params: dict[str, Any]) -> dict[str, str]:
    return {
        "model_type": model_name,
        "dataset_name": str(params["data"]["dataset_name"]),
        "target": str(params["data"]["target"]),
        "random_state": str(params["data"]["random_state"]),
        "pipeline_version": str(params["training"]["pipeline_version"]),
    }


def _signature_example(features: pd.DataFrame) -> pd.DataFrame:
    example = features.copy()
    integer_columns = example.select_dtypes(include=["integer"]).columns
    example[integer_columns] = example[integer_columns].astype("float64")
    return example
