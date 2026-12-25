"""Module containing preprocessing methods."""

import ast
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__file__)


def dataframe_to_rasters(
    input_df: pd.DataFrame,
    target_cols: str,
    input_cols: list[str],
    height: int,
    width: int,
    x_dim_col: str = "x",
    y_dim_col: str = "y",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract the maps and the timestamps from the input dataset.

    The months with missing pixels are skipped. The rows of the maps follow the
    ascending order of the y coordinates.

    Args:
    ----
        input_df: The dataset, with a row per pixel and month, and the "year", "month"
            and "mask" columns.
        target_cols: The column of the target variable.
        input_cols: The columns of the input features.
        height: The height of the maps.
        width: The width of the maps.
        x_dim_col: The column of the x coordinates.
        y_dim_col: The column of the y coordinates.

    Returns:
    -------
        The feature maps of shape (T, C, H, W), the target maps of shape (T, 1, H, W),
        the month indices (0 to 11) of shape (T, 1), and the mask of shape (1, H, W).

    """
    months = sorted(input_df["month"].unique())
    years = sorted(input_df["year"].unique())
    input_df = input_df.sort_values(["year", "month", y_dim_col, x_dim_col])

    input_maps, target_maps, timestamps = [], [], []

    input_df.sort_values(["year", "month", y_dim_col, x_dim_col], inplace=True)

    for y in years:
        for m in months:
            sub_df = input_df[(input_df["year"] == y) & (input_df["month"] == m)]
            if len(sub_df) != height * width:
                continue  # Skip incomplete months

            x_i = np.stack(
                [sub_df[var].values.reshape(height, width) for var in input_cols], axis=0
            )
            y_i = sub_df[target_cols].values.reshape(1, height, width)

            t_vec = [m - 1]

            input_maps.append(x_i.astype(np.float32))
            target_maps.append(y_i.astype(np.float32))
            timestamps.append(t_vec)

    input_maps = np.stack(input_maps, axis=0)
    target_maps = np.stack(target_maps, axis=0)
    timestamps = np.stack(timestamps, axis=0).astype(np.float32)
    mask = sub_df["mask"].values.reshape(1, height, width)

    return input_maps, target_maps, timestamps, mask


def fill_all_missing_pixels(
    input_df: pd.DataFrame, y_dim_col: str = "y", x_dim_col: str = "x", fill_value: float = 0.0
) -> pd.DataFrame:
    """Fill missing (x, y) combinations for all (year, month) in the dataframe.

    Adds rows with `fill_value` for all the columns other than the coordinates, the
    year and the month.

    Args:
    ----
        input_df: The dataset, with a row per pixel and month.
        y_dim_col: The column of the y coordinates.
        x_dim_col: The column of the x coordinates.
        fill_value: The value of the added rows.

    Returns:
    -------
        The filled dataset, sorted by year, month, y and x.

    """
    # Get unique x and y positions
    unique_x = input_df[x_dim_col].unique()
    unique_y = input_df[y_dim_col].unique()

    # Create full grid of x and y
    full_grid = pd.MultiIndex.from_product(
        [unique_x, unique_y], names=[x_dim_col, y_dim_col]
    ).to_frame(index=False)

    # Get all year/month combinations
    unique_dates = input_df[["year", "month"]].drop_duplicates()

    # Get other columns (to fill with default value)
    value_cols = [
        col for col in input_df.columns if col not in [x_dim_col, y_dim_col, "year", "month"]
    ]

    # Accumulator for new rows
    filled_parts = []

    for _, row in unique_dates.iterrows():
        yr, mo = row["year"], row["month"]

        # Filter original data
        df_subset = input_df[(input_df["year"] == yr) & (input_df["month"] == mo)]

        # Merge with full grid to find missing positions
        merged = full_grid.merge(df_subset, on=[x_dim_col, y_dim_col], how="left", indicator=True)
        missing = merged[merged["_merge"] == "left_only"][[x_dim_col, y_dim_col]]

        if not missing.empty:
            missing["year"] = yr
            missing["month"] = mo
            for col in value_cols:
                missing[col] = fill_value
            filled_parts.append(missing)

    # Combine original data with all filled parts
    if filled_parts:
        df_filled = pd.concat([input_df] + filled_parts, ignore_index=True)
    else:
        df_filled = input_df.copy()

    # Optional: sort and reset index
    return df_filled.sort_values(by=["year", "month", y_dim_col, x_dim_col]).reset_index(drop=True)


def load_dataset_rasters(
    dataset_cfg: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Read the dataset file and extract its rasters, as for the training.

    Args:
    ----
        dataset_cfg: The dataset section of the train config.

    Returns:
    -------
        The feature maps, the target maps, the month indices and the mask, as returned
        by dataframe_to_rasters.

    """
    input_df: pd.DataFrame
    filepath = dataset_cfg["filepath"]
    if Path(filepath).suffix == ".csv":
        input_df = pd.read_csv(filepath)
    elif Path(filepath).suffix == ".tsv":
        input_df = pd.read_csv(filepath, sep="\t")
    elif Path(filepath).suffix == ".parquet":
        input_df = pd.read_parquet(filepath)
    else:
        raise NotImplementedError(
            "Unsupported file format for the input dataset. Please provide one of"
            " the following formats: .csv, .tsv, .parquet."
        )

    x_dim_col = dataset_cfg["x_dim_column"] if dataset_cfg["x_dim_column"] else "x"
    y_dim_col = dataset_cfg["y_dim_column"] if dataset_cfg["y_dim_column"] else "y"

    if dataset_cfg["fill_missing_pixels"]:
        logger.info("Filling missing pixels in the maps...")
        input_df = fill_all_missing_pixels(
            input_df,
            x_dim_col=x_dim_col,
            y_dim_col=y_dim_col,
        )
    # Create a mask column of the pixels of interest.
    input_df["mask"] = 1.0 * (input_df.loc[:, "scenario"] != 0)

    # Drop unnecessary columns
    feature_columns = dataset_cfg["input_columns"]
    target_column = dataset_cfg["target_column"]
    useful_columns = feature_columns + [
        "year",
        "month",
        x_dim_col,
        y_dim_col,
        target_column,
        "mask",
    ]
    columns_to_drop = [col for col in input_df.columns if col not in useful_columns]
    input_df = input_df.drop(columns=columns_to_drop)

    # Extract features and targets
    map_height, map_width = ast.literal_eval(dataset_cfg["map_dimensions"])
    return dataframe_to_rasters(
        input_df,
        dataset_cfg["target_column"],
        feature_columns,
        map_height,
        map_width,
        x_dim_col=x_dim_col,
        y_dim_col=y_dim_col,
    )
