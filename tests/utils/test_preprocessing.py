"""Tests of the preprocessing of the datasets."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from swigan.utils.preprocessing import (
    dataframe_to_rasters,
    fill_all_missing_pixels,
    load_dataset_rasters,
)

HEIGHT, WIDTH = 3, 4
NUM_MONTHS = 24
FULL_GRID = np.ones((HEIGHT, WIDTH), dtype=bool)
MONTH_INDEX, ROW, COL = np.meshgrid(
    np.arange(NUM_MONTHS), np.arange(HEIGHT), np.arange(WIDTH), indexing="ij"
)
ENCODED_FEATURE = 100.0 * MONTH_INDEX + 10.0 * ROW + COL


def _dataset_config(filepath: Path, **overrides: Any) -> dict[str, Any]:
    return {
        "filepath": str(filepath),
        "fill_missing_pixels": True,
        "input_columns": ["tas", "pr"],
        "target_column": "swi",
        "map_dimensions": f"({HEIGHT}, {WIDTH})",
        "x_dim_column": None,
        "y_dim_column": None,
        **overrides,
    }


def _write(dataframe: pd.DataFrame, path: Path) -> None:
    if path.suffix == ".parquet":
        dataframe.to_parquet(path)
    else:
        dataframe.to_csv(path, sep="\t" if path.suffix == ".tsv" else ",", index=False)


def test_rasters_place_each_value_at_its_month_and_pixel(
    make_dataframe: Callable[..., pd.DataFrame],
) -> None:
    dataframe = make_dataframe(FULL_GRID)
    dataframe["mask"] = 1.0

    feature_maps, target_maps, timestamps, mask = dataframe_to_rasters(
        dataframe, "swi", ["tas", "pr"], HEIGHT, WIDTH
    )

    assert feature_maps.shape == (NUM_MONTHS, 2, HEIGHT, WIDTH)
    assert target_maps.shape == (NUM_MONTHS, 1, HEIGHT, WIDTH)
    assert mask.shape == (1, HEIGHT, WIDTH)
    np.testing.assert_array_equal(feature_maps[:, 0], ENCODED_FEATURE)
    swi_by_feature = dict(zip(dataframe["tas"], dataframe["swi"], strict=True))
    expected_targets = np.vectorize(swi_by_feature.get)(feature_maps[:, 0])
    np.testing.assert_allclose(target_maps[:, 0], expected_targets, rtol=1e-6)
    np.testing.assert_array_equal(timestamps[:, 0], np.tile(np.arange(12), 2))


def _end_in_june_2001(dataframe: pd.DataFrame) -> pd.DataFrame:
    return dataframe[(dataframe["year"] == 2000) | (dataframe["month"] <= 6)]


def _miss_a_pixel_in_december_2001(dataframe: pd.DataFrame) -> pd.DataFrame:
    december = dataframe.index[(dataframe["year"] == 2001) & (dataframe["month"] == 12)]
    return dataframe.drop(december[:1])


@pytest.mark.xfail(
    raises=ValueError,
    strict=True,
    reason="The mask is read from the last year and month of the loop, which may be missing.",
)
@pytest.mark.parametrize(
    ("cut", "expected_timestamps"),
    [
        (_end_in_june_2001, np.r_[np.arange(12), np.arange(6)]),
        (_miss_a_pixel_in_december_2001, np.r_[np.arange(12), np.arange(11)]),
    ],
)
def test_rasters_read_the_mask_of_a_complete_month(
    make_dataframe: Callable[..., pd.DataFrame],
    cut: Callable[[pd.DataFrame], pd.DataFrame],
    expected_timestamps: np.ndarray,
) -> None:
    dataframe = make_dataframe(FULL_GRID)
    dataframe["mask"] = 1.0

    _, _, timestamps, mask = dataframe_to_rasters(
        cut(dataframe), "swi", ["tas", "pr"], HEIGHT, WIDTH
    )

    np.testing.assert_array_equal(timestamps[:, 0], expected_timestamps)
    np.testing.assert_array_equal(mask, np.ones((1, HEIGHT, WIDTH)))


def test_rasters_skip_the_months_with_missing_pixels(
    make_dataframe: Callable[..., pd.DataFrame],
) -> None:
    dataframe = make_dataframe(FULL_GRID)
    dataframe["mask"] = 1.0
    march_2000 = dataframe.index[(dataframe["year"] == 2000) & (dataframe["month"] == 3)]

    feature_maps, _, timestamps, _ = dataframe_to_rasters(
        dataframe.drop(march_2000[:1]), "swi", ["tas", "pr"], HEIGHT, WIDTH
    )

    assert len(feature_maps) == NUM_MONTHS - 1
    np.testing.assert_array_equal(timestamps[:11, 0], [0, 1, *range(3, 12)])


def test_filling_adds_the_missing_pixels_of_each_month(
    make_dataframe: Callable[..., pd.DataFrame], region: np.ndarray
) -> None:
    dataframe = make_dataframe(region)

    filled = fill_all_missing_pixels(dataframe, fill_value=-1.0)

    assert (filled.groupby(["year", "month"]).size() == HEIGHT * WIDTH).all()
    rows = ((filled["y"] - filled["y"].min()) / 8_000).astype(int)
    cols = ((filled["x"] - filled["x"].min()) / 8_000).astype(int)
    added = ~region[rows, cols]
    assert added.sum() == NUM_MONTHS * (~region).sum()
    value_columns = ["lat", "tas", "pr", "swi", "scenario", "region"]
    assert (filled.loc[added, value_columns] == -1.0).all().all()
    kept = filled[~added].merge(dataframe, on=["year", "month", "x", "y"], suffixes=("", "_input"))
    np.testing.assert_array_equal(kept["tas"], kept["tas_input"])
    keys = list(filled[["year", "month", "y", "x"]].itertuples(index=False))
    assert keys == sorted(keys)


def test_filling_keeps_a_complete_dataset(make_dataframe: Callable[..., pd.DataFrame]) -> None:
    dataframe = make_dataframe(FULL_GRID)

    filled = fill_all_missing_pixels(dataframe)

    expected = dataframe.sort_values(["year", "month", "y", "x"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(filled, expected)


def test_filling_uses_the_given_coordinate_columns(
    make_dataframe: Callable[..., pd.DataFrame], region: np.ndarray
) -> None:
    dataframe = make_dataframe(region)
    names = {"x": "easting", "y": "northing"}

    filled = fill_all_missing_pixels(
        dataframe.rename(columns=names), x_dim_col="easting", y_dim_col="northing"
    )

    pd.testing.assert_frame_equal(filled, fill_all_missing_pixels(dataframe).rename(columns=names))


@pytest.mark.parametrize("suffix", [".parquet", ".csv", ".tsv"])
def test_loading_builds_the_rasters_and_the_mask(
    make_dataframe: Callable[..., pd.DataFrame], region: np.ndarray, tmp_path: Path, suffix: str
) -> None:
    path = tmp_path / f"dataset{suffix}"
    _write(make_dataframe(region), path)

    feature_maps, target_maps, timestamps, mask = load_dataset_rasters(_dataset_config(path))

    np.testing.assert_array_equal(mask[0], region)
    np.testing.assert_array_equal(feature_maps[:, 0], np.where(region, ENCODED_FEATURE, 0.0))
    assert target_maps.shape == (NUM_MONTHS, 1, HEIGHT, WIDTH)
    np.testing.assert_array_equal(timestamps[:, 0], np.tile(np.arange(12), 2))


def test_loading_uses_the_configured_coordinate_columns(
    make_dataframe: Callable[..., pd.DataFrame], region: np.ndarray, tmp_path: Path
) -> None:
    dataframe = make_dataframe(region)
    _write(dataframe, tmp_path / "default.parquet")
    _write(
        dataframe.rename(columns={"x": "easting", "y": "northing"}), tmp_path / "renamed.parquet"
    )

    rasters = load_dataset_rasters(
        _dataset_config(
            tmp_path / "renamed.parquet", x_dim_column="easting", y_dim_column="northing"
        )
    )

    for array, expected in zip(
        rasters, load_dataset_rasters(_dataset_config(tmp_path / "default.parquet")), strict=True
    ):
        np.testing.assert_array_equal(array, expected)


def test_loading_rejects_an_unsupported_file_format(tmp_path: Path) -> None:
    with pytest.raises(NotImplementedError, match="Unsupported file format"):
        load_dataset_rasters(_dataset_config(tmp_path / "dataset.xlsx"))
