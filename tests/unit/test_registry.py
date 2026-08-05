"""MLflow registry helper tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import mlflow
import pandas as pd
import pytest

from purchase_propensity.config import Settings
from purchase_propensity.modeling import registry


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    """Return isolated MLflow settings for registry tests."""
    return Settings(
        project_root=tmp_path,
        mlflow_tracking_uri=f"file:{tmp_path / 'mlruns'}",
        mlflow_experiment_name="test-experiment",
        mlflow_registered_model_name="purchase-model",
        random_state=42,
    )


class FakeClient:
    """Small MlflowClient fake with explicit calls and configurable failures."""

    def __init__(self, exists: bool = True, alias_exists: bool = True) -> None:
        self.exists = exists
        self.alias_exists = alias_exists
        self.calls: list[tuple[str, tuple[object, ...]]] = []
        self.versions = [
            _version("2", "run-2", "READY", []),
            _version("1", "run-1", "READY", ["old"]),
        ]

    def get_registered_model(self, name: str) -> object:
        self.calls.append(("get_registered_model", (name,)))
        if not self.exists:
            raise mlflow.exceptions.MlflowException("missing model")
        return SimpleNamespace(name=name)

    def create_registered_model(self, name: str) -> object:
        self.calls.append(("create_registered_model", (name,)))
        self.exists = True
        return SimpleNamespace(name=name)

    def create_model_version(self, name: str, source: str, run_id: str) -> object:
        self.calls.append(("create_model_version", (name, source, run_id)))
        return _version("3", run_id, "READY", [])

    def set_registered_model_alias(
        self,
        name: str,
        alias: str,
        version: str,
    ) -> None:
        self.calls.append(("set_registered_model_alias", (name, alias, version)))

    def search_model_versions(self, filter_string: str) -> list[object]:
        self.calls.append(("search_model_versions", (filter_string,)))
        return self.versions

    def get_model_version_by_alias(self, name: str, alias: str) -> object:
        self.calls.append(("get_model_version_by_alias", (name, alias)))
        if not self.alias_exists:
            raise mlflow.exceptions.MlflowException("alias missing")
        return _version("2", "run-2", "READY", [alias])


def test_configure_mlflow_sets_tracking_uri_and_experiment(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(
        mlflow,
        "set_tracking_uri",
        lambda uri: calls.append(("uri", uri)),
    )
    monkeypatch.setattr(
        mlflow,
        "set_experiment",
        lambda name: calls.append(("experiment", name)),
    )

    registry.configure_mlflow(settings)

    assert calls == [
        ("uri", settings.mlflow_tracking_uri),
        ("experiment", settings.mlflow_experiment_name),
    ]


def test_log_model_run_logs_params_metrics_tags_existing_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    existing = tmp_path / "metrics.json"
    missing = tmp_path / "missing.json"
    existing.write_text("{}", encoding="utf-8")
    calls: list[tuple[str, object]] = []
    run = SimpleNamespace(info=SimpleNamespace(run_id="run-1"))

    def fake_start_run(run_name: str) -> Context:
        assert run_name == "random_forest"
        return Context(run)

    monkeypatch.setattr(registry.mlflow, "start_run", fake_start_run)
    monkeypatch.setattr(
        registry.mlflow,
        "log_params",
        lambda params: calls.append(("params", params)),
    )
    monkeypatch.setattr(
        registry.mlflow,
        "log_metrics",
        lambda metrics: calls.append(("metrics", metrics)),
    )
    monkeypatch.setattr(
        registry.mlflow,
        "set_tags",
        lambda tags: calls.append(("tags", tags)),
    )
    monkeypatch.setattr(
        registry.mlflow,
        "log_artifact",
        lambda artifact: calls.append(("artifact", artifact)),
    )
    monkeypatch.setattr(
        registry.mlflow.sklearn,
        "log_model",
        lambda **kwargs: calls.append(("model", kwargs)),
    )

    run_id = registry.log_model_run(
        model=SimpleNamespace(),
        model_name="random_forest",
        metrics={"pr_auc": 0.7},
        params={"nested": {"a": 1}},
        tags={"model_type": "random_forest"},
        artifacts=[existing, missing],
        input_example=pd.DataFrame({"x": [1.0]}),
    )

    assert run_id == "run-1"
    assert ("artifact", str(existing)) in calls
    assert ("artifact", str(missing)) not in calls
    assert ("params", {"nested": "{'a': 1}"}) in calls
    assert any(name == "model" for name, _payload in calls)


def test_register_model_version_reuses_existing_model_and_sets_alias(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient(exists=True)
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)

    version = registry.register_model_version(settings, "run-123")

    assert version == "3"
    assert client.calls == [
        ("get_registered_model", ("purchase-model",)),
        ("create_model_version", ("purchase-model", "runs:/run-123/model", "run-123")),
        ("set_registered_model_alias", ("purchase-model", "champion", "3")),
    ]


def test_register_model_version_creates_missing_registered_model(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient(exists=False)
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)

    registry.register_model_version(settings, "run-123", alias="candidate")

    assert ("create_registered_model", ("purchase-model",)) in client.calls
    assert client.calls[-1] == (
        "set_registered_model_alias",
        ("purchase-model", "candidate", "3"),
    )


@pytest.mark.parametrize(
    "method_name",
    ["create_model_version", "set_registered_model_alias"],
)
def test_register_model_version_raises_runtime_error_with_uri_when_mlflow_fails(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
) -> None:
    client = FakeClient(exists=True)

    def fail(*_args: object, **_kwargs: object) -> None:
        raise mlflow.exceptions.MlflowException("backend down")

    monkeypatch.setattr(client, method_name, fail)
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)

    with pytest.raises(RuntimeError, match="file:.*backend down"):
        registry.register_model_version(settings, "run-123")


def test_get_registry_status_returns_versions_and_champion(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient(alias_exists=True)
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)

    status = registry.get_registry_status(settings)

    assert status == {
        "registered_model_name": "purchase-model",
        "versions": [
            {"version": "2", "run_id": "run-2", "status": "READY", "aliases": []},
            {"version": "1", "run_id": "run-1", "status": "READY", "aliases": ["old"]},
        ],
        "champion": {
            "version": "2",
            "run_id": "run-2",
            "status": "READY",
            "aliases": ["champion"],
        },
    }


def test_get_registry_status_returns_none_when_champion_alias_is_missing(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient(alias_exists=False)
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)

    status = registry.get_registry_status(settings)

    assert status["champion"] is None


def test_get_registry_status_raises_runtime_error_when_model_lookup_fails(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = FakeClient(exists=False)
    monkeypatch.setattr(registry, "MlflowClient", lambda: client)

    with pytest.raises(RuntimeError, match="file:.*missing model"):
        registry.get_registry_status(settings)


def test_flatten_params_preserves_primitives_and_stringifies_complex_values() -> None:
    flattened = registry._flatten_params(
        {"text": "x", "integer": 1, "float": 0.2, "bool": True, "list": [1, 2]}
    )

    assert flattened == {
        "text": "x",
        "integer": 1,
        "float": 0.2,
        "bool": True,
        "list": "[1, 2]",
    }


def _version(
    version: str,
    run_id: str,
    status: str,
    aliases: list[str],
) -> SimpleNamespace:
    return SimpleNamespace(
        version=version,
        run_id=run_id,
        status=status,
        aliases=aliases,
    )


class Context:
    def __init__(self, value: object) -> None:
        self.value = value

    def __enter__(self) -> object:
        return self.value

    def __exit__(self, *_args: object) -> None:
        return None
