"""Download utility tests."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.error import URLError

import pytest

from purchase_propensity.data import download


def test_download_dataset_reuses_existing_file(tmp_path: Path) -> None:
    existing = tmp_path / download.DATASET_FILE
    existing.write_text("Revenue\nTrue\n", encoding="utf-8")

    result = download.download_dataset(tmp_path)

    assert result == existing


def test_download_dataset_raises_clear_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_urlopen(_url: str, timeout: int) -> None:
        assert timeout == 60
        raise URLError("network down")

    monkeypatch.setattr(download, "urlopen", fail_urlopen)

    with pytest.raises(RuntimeError, match="Unable to download"):
        download.download_dataset(tmp_path)


def test_download_dataset_downloads_extracts_and_removes_archive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    zip_bytes = _zip_bytes({download.DATASET_FILE: "Revenue\nTrue\n"})

    def fake_urlopen(_url: str, timeout: int) -> Response:
        assert timeout == 60
        return Response(zip_bytes)

    monkeypatch.setattr(download, "urlopen", fake_urlopen)

    result = download.download_dataset(tmp_path / "raw")

    assert result == tmp_path / "raw" / download.DATASET_FILE
    assert result.read_text(encoding="utf-8") == "Revenue\nTrue\n"
    assert not (tmp_path / "raw" / "online_shoppers_dataset.zip").exists()


def test_download_dataset_raises_when_archive_is_invalid(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(_url: str, timeout: int) -> Response:
        assert timeout == 60
        return Response(b"bad zip")

    monkeypatch.setattr(download, "urlopen", fake_urlopen)

    with pytest.raises(zipfile.BadZipFile):
        download.download_dataset(tmp_path)


def test_download_dataset_raises_when_expected_csv_is_absent(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_urlopen(_url: str, timeout: int) -> Response:
        assert timeout == 60
        return Response(_zip_bytes({"other.csv": "x\n1\n"}))

    monkeypatch.setattr(download, "urlopen", fake_urlopen)

    with pytest.raises(KeyError, match=download.DATASET_FILE):
        download.download_dataset(tmp_path)


def _zip_bytes(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


class Response:
    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __enter__(self) -> Response:
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def read(self) -> bytes:
        return self.payload
