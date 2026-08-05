"""Central project configuration utilities."""

from __future__ import annotations

from dataclasses import dataclass
from os import getenv
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Runtime settings loaded from environment variables."""

    project_root: Path
    mlflow_tracking_uri: str
    mlflow_experiment_name: str
    mlflow_registered_model_name: str
    random_state: int


def load_settings() -> Settings:
    """Load runtime settings from `.env` and environment variables."""
    load_dotenv(PROJECT_ROOT / ".env")
    return Settings(
        project_root=PROJECT_ROOT,
        mlflow_tracking_uri=getenv("MLFLOW_TRACKING_URI", "file:./mlruns"),
        mlflow_experiment_name=getenv("MLFLOW_EXPERIMENT_NAME", "purchase-propensity"),
        mlflow_registered_model_name=getenv(
            "MLFLOW_REGISTERED_MODEL_NAME", "purchase-propensity-classifier"
        ),
        random_state=int(getenv("RANDOM_STATE", "42")),
    )


def load_params(path: Path | None = None) -> dict[str, Any]:
    """Load project parameters from YAML."""
    params_path = path or PROJECT_ROOT / "params.yaml"
    if not params_path.exists():
        msg = f"Parameters file not found: {params_path}"
        raise FileNotFoundError(msg)
    with params_path.open(encoding="utf-8") as file:
        params = yaml.safe_load(file)
    if not isinstance(params, dict):
        msg = f"Invalid parameters file: {params_path}"
        raise ValueError(msg)
    return params


def project_path(*parts: str) -> Path:
    """Build a path relative to the project root."""
    return PROJECT_ROOT.joinpath(*parts)
