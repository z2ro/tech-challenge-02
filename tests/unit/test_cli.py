"""CLI tests."""

from __future__ import annotations

import sys
from pathlib import Path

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
