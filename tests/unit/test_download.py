"""Download utility tests."""

from __future__ import annotations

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
