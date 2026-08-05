"""MLflow tracking and model registry helpers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Protocol

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.pipeline import Pipeline

from purchase_propensity.config import Settings

LOGGER = logging.getLogger(__name__)


class ModelVersionLike(Protocol):
    """Subset of MLflow model version attributes used by registry status."""

    @property
    def version(self) -> str | int: ...

    @property
    def run_id(self) -> str | None: ...

    @property
    def status(self) -> str | None: ...

    @property
    def aliases(self) -> list[str]: ...


def configure_mlflow(settings: Settings) -> None:
    """Configure MLflow tracking and experiment."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    mlflow.set_experiment(settings.mlflow_experiment_name)


def log_model_run(
    model: Pipeline,
    model_name: str,
    metrics: dict[str, float],
    params: dict[str, object],
    tags: dict[str, str],
    artifacts: list[Path],
    input_example: pd.DataFrame | None = None,
) -> str:
    """Log one model training run to MLflow and return the run ID."""
    with mlflow.start_run(run_name=model_name) as run:
        mlflow.log_params(_flatten_params(params))
        mlflow.log_metrics(metrics)
        mlflow.set_tags(tags)
        for artifact in artifacts:
            if artifact.exists():
                mlflow.log_artifact(str(artifact))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            input_example=input_example,
        )
        return str(run.info.run_id)


def register_model_version(
    settings: Settings,
    run_id: str,
    alias: str = "champion",
) -> str:
    """Register a model version and set the champion alias."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    try:
        client = MlflowClient()
        model_uri = f"runs:/{run_id}/model"
        _ensure_registered_model(client, settings.mlflow_registered_model_name)
        version = client.create_model_version(
            name=settings.mlflow_registered_model_name,
            source=model_uri,
            run_id=run_id,
        )
        client.set_registered_model_alias(
            settings.mlflow_registered_model_name,
            alias,
            version.version,
        )
    except mlflow.exceptions.MlflowException as error:
        msg = (
            "Unable to access MLflow Model Registry at "
            f"{settings.mlflow_tracking_uri}: {error}"
        )
        raise RuntimeError(msg) from error
    LOGGER.info(
        "Registered model %s version %s with alias %s",
        settings.mlflow_registered_model_name,
        version.version,
        alias,
    )
    return str(version.version)


def get_registry_status(
    settings: Settings,
    alias: str = "champion",
) -> dict[str, object]:
    """Return registered model versions and the version assigned to an alias."""
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    try:
        client = MlflowClient()
        model_name = settings.mlflow_registered_model_name
        client.get_registered_model(model_name)
        versions = client.search_model_versions(f"name = '{model_name}'")
        champion = _get_model_version_by_alias(client, model_name, alias)
    except mlflow.exceptions.MlflowException as error:
        msg = (
            "Unable to access MLflow Model Registry at "
            f"{settings.mlflow_tracking_uri}: {error}"
        )
        raise RuntimeError(msg) from error

    return {
        "registered_model_name": model_name,
        "versions": [_model_version_payload(version) for version in versions],
        "champion": _model_version_payload(champion) if champion is not None else None,
    }


def _get_model_version_by_alias(
    client: MlflowClient,
    model_name: str,
    alias: str,
) -> ModelVersionLike | None:
    try:
        return client.get_model_version_by_alias(model_name, alias)
    except mlflow.exceptions.MlflowException:
        return None


def _model_version_payload(version: ModelVersionLike) -> dict[str, object]:
    return {
        "version": str(version.version),
        "run_id": version.run_id,
        "status": version.status,
        "aliases": list(version.aliases),
    }


def _ensure_registered_model(client: MlflowClient, name: str) -> None:
    try:
        client.get_registered_model(name)
    except mlflow.exceptions.MlflowException:
        client.create_registered_model(name)


def _flatten_params(params: dict[str, object]) -> dict[str, str | int | float | bool]:
    flattened: dict[str, str | int | float | bool] = {}
    for key, value in params.items():
        if isinstance(value, str | int | float | bool):
            flattened[key] = value
        else:
            flattened[key] = str(value)
    return flattened
