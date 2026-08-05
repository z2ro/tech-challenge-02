"""Dataset download utilities."""

from __future__ import annotations

import logging
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

LOGGER = logging.getLogger(__name__)
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)
DATASET_FILE = "online_shoppers_intention.csv"


def download_dataset(output_dir: Path) -> Path:
    """Download and extract the raw CSV dataset."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / DATASET_FILE
    if output_path.exists():
        LOGGER.info("Raw dataset already exists at %s", output_path)
        return output_path

    archive_path = output_dir / "online_shoppers_dataset.zip"
    LOGGER.info("Downloading dataset from %s", DATASET_URL)
    try:
        with urlopen(DATASET_URL, timeout=60) as response:  # noqa: S310
            archive_path.write_bytes(response.read())
    except URLError as error:
        msg = (
            "Unable to download the UCI dataset. Check your network connection "
            f"or download {DATASET_FILE} manually into {output_dir}."
        )
        raise RuntimeError(msg) from error
    _extract_dataset(archive_path, output_dir)
    archive_path.unlink(missing_ok=True)
    LOGGER.info("Dataset saved to %s", output_path)
    return output_path


def _extract_dataset(archive_path: Path, output_dir: Path) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        archive.extract(DATASET_FILE, path=output_dir)
