"""Command-line interface for the purchase propensity project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from purchase_propensity.config import load_settings, project_path
from purchase_propensity.data.download import download_dataset
from purchase_propensity.features.build_features import preprocess_dataset
from purchase_propensity.logging_config import configure_logging
from purchase_propensity.modeling.predict import predict_csv
from purchase_propensity.modeling.registry import get_registry_status
from purchase_propensity.modeling.train import train_models


def main() -> None:
    """Run the CLI."""
    configure_logging()
    args = _parse_args()
    if args.command == "download":
        download_dataset(project_path("data", "raw"))
    if args.command == "preprocess":
        preprocess_dataset()
    if args.command == "train":
        train_models(register=args.register)
    if args.command == "evaluate":
        train_models(register=False)
    if args.command == "register":
        train_models(register=True)
    if args.command == "registry-status":
        status = get_registry_status(load_settings())
        print(json.dumps(status, indent=2, sort_keys=True))
    if args.command == "predict":
        output = predict_csv(args.model, args.input, args.output)
        if args.output is None:
            print(output.to_json(orient="records"))
    if args.command == "pipeline":
        download_dataset(project_path("data", "raw"))
        preprocess_dataset()
        train_models(register=args.register)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("download")
    subparsers.add_parser("preprocess")
    _add_train_parser(subparsers, "train")
    _add_train_parser(subparsers, "evaluate")
    subparsers.add_parser("register")
    subparsers.add_parser("registry-status")
    predict = subparsers.add_parser("predict")
    predict.add_argument("--input", type=Path, required=True)
    predict.add_argument("--output", type=Path)
    predict.add_argument(
        "--model",
        type=Path,
        default=project_path("models", "model.joblib"),
    )
    _add_train_parser(subparsers, "pipeline")
    return parser.parse_args()


def _add_train_parser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
    name: str,
) -> None:
    parser = subparsers.add_parser(name)
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--no-register", action="store_true", help=argparse.SUPPRESS)


__all__ = ["main"]
