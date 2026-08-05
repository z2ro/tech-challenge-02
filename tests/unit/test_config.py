"""Configuration tests."""

from __future__ import annotations

from pathlib import Path

import pytest

import purchase_propensity.config as config
from purchase_propensity.config import load_params, load_settings, project_path


def test_load_settings_defaults() -> None:
    settings = load_settings()

    assert settings.random_state == 42
    assert settings.mlflow_experiment_name == "purchase-propensity"


def test_load_settings_reads_environment_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "experiment")
    monkeypatch.setenv("MLFLOW_REGISTERED_MODEL_NAME", "registered")
    monkeypatch.setenv("RANDOM_STATE", "123")

    settings = load_settings()

    assert settings.mlflow_tracking_uri == "http://mlflow:5000"
    assert settings.mlflow_experiment_name == "experiment"
    assert settings.mlflow_registered_model_name == "registered"
    assert settings.random_state == 123


def test_load_settings_raises_for_invalid_random_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RANDOM_STATE", "not-an-int")

    with pytest.raises(ValueError, match="invalid literal"):
        load_settings()


def test_load_params_reads_target() -> None:
    params = load_params()

    assert params["data"]["target"] == "Revenue"


def test_load_params_raises_when_file_is_missing(tmp_path: Path) -> None:
    missing = tmp_path / "params.yaml"

    with pytest.raises(FileNotFoundError, match="Parameters file not found"):
        load_params(missing)


def test_load_params_raises_when_yaml_is_not_mapping(tmp_path: Path) -> None:
    params_path = tmp_path / "params.yaml"
    params_path.write_text("- invalid\n- yaml\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid parameters file"):
        load_params(params_path)


def test_project_path_builds_path_from_project_root(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)

    assert project_path("data", "raw") == tmp_path / "data" / "raw"
