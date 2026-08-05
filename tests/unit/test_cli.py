"""CLI tests."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from purchase_propensity import cli


def test_cli_download(monkeypatch: pytest.MonkeyPatch) -> None:
    called = {}
    monkeypatch.setattr(sys, "argv", ["purchase-propensity", "download"])

    def fake_download(path: Path) -> Path:
        called["path"] = path
        return path

    monkeypatch.setattr(cli, "download_dataset", fake_download)

    cli.main()

    assert called["path"].parts[-2:] == ("data", "raw")


def test_cli_predict_prints_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "input.csv"
    model_path = tmp_path / "model.joblib"
    input_path.write_text("x\n1\n", encoding="utf-8")
    model_path.write_text("model", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "purchase-propensity",
            "predict",
            "--input",
            str(input_path),
            "--model",
            str(model_path),
        ],
    )

    def fake_predict_csv(
        model_path: Path,
        input_file: Path,
        output_path: Path | None,
    ) -> pd.DataFrame:
        assert model_path.exists()
        assert input_file.exists()
        assert output_path is None
        return pd.DataFrame({"prediction": [1]})

    monkeypatch.setattr(cli, "predict_csv", fake_predict_csv)

    cli.main()

    assert "prediction" in capsys.readouterr().out


def test_cli_train_does_not_register_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = {}
    monkeypatch.setattr(sys, "argv", ["purchase-propensity", "train"])

    def fake_train_models(register: bool = False) -> None:
        called["register"] = register

    monkeypatch.setattr(cli, "train_models", fake_train_models)

    cli.main()

    assert called["register"] is False


def test_cli_train_registers_with_explicit_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = {}
    monkeypatch.setattr(sys, "argv", ["purchase-propensity", "train", "--register"])

    def fake_train_models(register: bool = False) -> None:
        called["register"] = register

    monkeypatch.setattr(cli, "train_models", fake_train_models)

    cli.main()

    assert called["register"] is True


def test_cli_registry_status_prints_model_status(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", ["purchase-propensity", "registry-status"])
    settings = object()
    monkeypatch.setattr(cli, "load_settings", lambda: settings)

    def fake_get_registry_status(_settings: object) -> dict[str, object]:
        return {
            "registered_model_name": "purchase-propensity-classifier",
            "versions": [{"version": "1", "run_id": "abc", "aliases": ["champion"]}],
            "champion": {"version": "1", "run_id": "abc", "aliases": ["champion"]},
        }

    monkeypatch.setattr(cli, "get_registry_status", fake_get_registry_status)

    cli.main()

    output = capsys.readouterr().out
    assert "purchase-propensity-classifier" in output
    assert "champion" in output


@pytest.mark.parametrize(
    ("argv", "expected_register"),
    [
        (["purchase-propensity", "evaluate"], False),
        (["purchase-propensity", "register"], True),
    ],
)
def test_cli_training_aliases_call_train_with_expected_register_flag(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expected_register: bool,
) -> None:
    called = {}
    monkeypatch.setattr(sys, "argv", argv)

    def fake_train_models(register: bool = False) -> None:
        called["register"] = register

    monkeypatch.setattr(cli, "train_models", fake_train_models)

    cli.main()

    assert called == {"register": expected_register}


def test_cli_preprocess_calls_preprocess_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = {"count": 0}
    monkeypatch.setattr(sys, "argv", ["purchase-propensity", "preprocess"])
    monkeypatch.setattr(
        cli,
        "preprocess_dataset",
        lambda: called.update({"count": called["count"] + 1}),
    )

    cli.main()

    assert called == {"count": 1}


@pytest.mark.parametrize(
    ("argv", "expected_register"),
    [
        (["purchase-propensity", "pipeline"], False),
        (["purchase-propensity", "pipeline", "--register"], True),
    ],
)
def test_cli_pipeline_runs_download_preprocess_and_train_in_order(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expected_register: bool,
) -> None:
    calls: list[tuple[str, Any]] = []
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(
        cli,
        "download_dataset",
        lambda path: calls.append(("download", path)),
    )
    monkeypatch.setattr(
        cli,
        "preprocess_dataset",
        lambda: calls.append(("preprocess", None)),
    )
    monkeypatch.setattr(
        cli,
        "train_models",
        lambda register=False: calls.append(("train", register)),
    )

    cli.main()

    assert calls[0][0] == "download"
    assert calls[1:] == [("preprocess", None), ("train", expected_register)]


def test_cli_predict_writes_output_without_printing_json(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    input_path = tmp_path / "input.csv"
    output_path = tmp_path / "predictions.csv"
    model_path = tmp_path / "model.joblib"
    input_path.write_text("x\n1\n", encoding="utf-8")
    model_path.write_text("model", encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "purchase-propensity",
            "predict",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
            "--model",
            str(model_path),
        ],
    )

    def fake_predict_csv(
        _model: Path,
        _input_file: Path,
        _output: Path | None,
    ) -> pd.DataFrame:
        return pd.DataFrame({"prediction": [1]})

    monkeypatch.setattr(cli, "predict_csv", fake_predict_csv)

    cli.main()

    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    "argv",
    [
        ["purchase-propensity"],
        ["purchase-propensity", "unknown"],
        ["purchase-propensity", "predict"],
    ],
)
def test_cli_invalid_arguments_exit_with_usage(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit):
        cli.main()

    assert "usage:" in capsys.readouterr().err
