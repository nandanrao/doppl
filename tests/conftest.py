"""Shared pytest fixtures for doppl tests."""
from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def fixture_personas_df() -> pd.DataFrame:
    """A 10-row persona fixture used across module tests."""
    rows = []
    for i in range(10):
        rows.append({
            "respondent_id": f"R{i:03d}",
            "age": 20 + i * 3,
            "gender": "F" if i % 2 == 0 else "M",
            "race": ["white", "black", "asian", "hispanic"][i % 4],
            "education": ["HS", "BA", "MA", "PhD"][i % 4],
            "wave1_3_answers": [
                {"q": "How often do you use the internet?", "a": "Daily"},
                {"q": "Do you trust mainstream media?", "a": "Sometimes"},
            ],
        })
    return pd.DataFrame(rows)
