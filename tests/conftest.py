"""Shared fixtures of the tests."""

from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
import pytest


def _make_dataframe(
    region: np.ndarray, years: Sequence[int] = (2000, 2001), seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = [(year, month) for year in years for month in range(1, 13)]
    rows = [
        {
            "year": year,
            "month": month,
            "x": 600_000.0 + 8_000.0 * col,
            "y": 2_300_000.0 + 8_000.0 * row,
            "lat": 48.0 + 0.07 * row,
            "tas": 100.0 * month_index + 10.0 * row + col,
            "pr": rng.normal(),
            "swi": rng.uniform(),
            "scenario": "historical",
            "region": "Test",
        }
        for month_index, (year, month) in enumerate(dates)
        for row, col in zip(*np.nonzero(region), strict=True)
    ]
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


@pytest.fixture
def region() -> np.ndarray:
    """A 3x4 grid whose region of interest misses two corners."""
    region = np.ones((3, 4), dtype=bool)
    region[0, 0] = region[2, 3] = False
    return region


@pytest.fixture
def make_dataframe() -> Callable[..., pd.DataFrame]:
    """Build a dataset with one row per pixel of a region and month, in random order.

    The features are "tas" and "pr", and the target is "swi". The value of "tas" is
    100 * month_index + 10 * row + col, so that the month and the pixel of each value
    can be checked in the rasters. The rows of the grid follow increasing y.
    """
    return _make_dataframe
