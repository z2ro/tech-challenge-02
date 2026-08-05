"""Model evaluation utilities."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")  # noqa: S108
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")  # noqa: S108

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def calculate_metrics(
    y_true: pd.Series,
    y_score: list[float],
    threshold: float,
) -> dict[str, float]:
    """Calculate binary classification metrics."""
    y_pred = [int(score >= threshold) for score in y_score]
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_score),
        "pr_auc": average_precision_score(y_true, y_score),
    }


def build_classification_report(
    y_true: pd.Series,
    y_score: list[float],
    threshold: float,
) -> dict[str, Any]:
    """Build a JSON-serializable classification report."""
    y_pred = [int(score >= threshold) for score in y_score]
    report: dict[str, Any] = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0
    )
    return report


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Persist a dictionary as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def save_confusion_matrix(
    y_true: pd.Series,
    y_score: list[float],
    threshold: float,
    path: Path,
) -> None:
    """Save a confusion matrix figure."""
    y_pred = [int(score >= threshold) for score in y_score]
    matrix = confusion_matrix(y_true, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix)
    display.plot(cmap="Blues", values_format="d")
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
