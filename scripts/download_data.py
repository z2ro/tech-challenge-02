"""Download the UCI Online Shoppers Purchasing Intention dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

from purchase_propensity.config import project_path
from purchase_propensity.data.download import download_dataset
from purchase_propensity.logging_config import configure_logging


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_path("data", "raw"),
        help="Directory where the raw CSV will be stored.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the dataset downloader."""
    configure_logging()
    args = parse_args()
    download_dataset(args.output_dir)


if __name__ == "__main__":
    main()
