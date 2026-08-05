"""Configuration tests."""

from __future__ import annotations

from purchase_propensity.config import load_params, load_settings


def test_load_settings_defaults() -> None:
    settings = load_settings()

    assert settings.random_state == 42
    assert settings.mlflow_experiment_name == "purchase-propensity"


def test_load_params_reads_target() -> None:
    params = load_params()

    assert params["data"]["target"] == "Revenue"
