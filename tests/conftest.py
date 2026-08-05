"""Shared test fixtures."""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def sample_dataset() -> pd.DataFrame:
    """Return a small valid synthetic dataset for tests only."""
    return pd.DataFrame(
        {
            "Administrative": list(range(12)),
            "Administrative_Duration": [float(value) for value in range(12)],
            "Informational": [value % 3 for value in range(12)],
            "Informational_Duration": [value / 10 for value in range(12)],
            "ProductRelated": [value + 1 for value in range(12)],
            "ProductRelated_Duration": [float((value + 1) * 10) for value in range(12)],
            "BounceRates": [0.1, 0.2, 0.1, 0.3] * 3,
            "ExitRates": [0.2, 0.3, 0.2, 0.4] * 3,
            "PageValues": [0.0, 1.0, 0.0, 2.0] * 3,
            "SpecialDay": [0.0, 0.0, 0.2, 0.0] * 3,
            "Month": ["Feb", "Mar", "May", "June", "Nov", "Dec"] * 2,
            "OperatingSystems": [1, 2, 1, 3] * 3,
            "Browser": [1, 1, 2, 2] * 3,
            "Region": [1, 2, 3, 1] * 3,
            "TrafficType": [1, 2, 3, 4] * 3,
            "VisitorType": ["Returning_Visitor", "New_Visitor", "Other"] * 4,
            "Weekend": [False, True] * 6,
            "Revenue": [False, True] * 6,
        }
    )
