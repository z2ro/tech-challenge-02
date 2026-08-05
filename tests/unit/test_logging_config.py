"""Logging configuration tests."""

from __future__ import annotations

import logging

from purchase_propensity.logging_config import configure_logging


def test_configure_logging_sets_root_level() -> None:
    configure_logging(logging.DEBUG)

    assert logging.getLogger().level == logging.DEBUG
