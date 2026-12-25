"""Shared fixtures of the tests."""

from collections.abc import Callable, Sequence
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch

from swigan.datasets.swi_dataset import SWIDataset, build_train_val_test_datasets
from swigan.engines.swigan import SWIGAN
from swigan.models.utils import ModelFlavour

# The callback draws with pyplot: no window, even when a display is available.
matplotlib.use("Agg")

MAP_DIMS = (37, 44)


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


def _make_model(**overrides: Any) -> SWIGAN:
    flavour = ModelFlavour.Small
    arguments: dict[str, Any] = {
        "input_channels": 5,
        "output_channels": 1,
        "input_map_dims": list(MAP_DIMS),
        "encoder_channels": flavour.encoder_channels,
        "decoder_channels": flavour.decoder_channels,
        "timestamps_dim": 5,
        "spatial_dropout": 0.0,
        "apply_center_block": True,
        "z_dim": 8,
        "lr": 1e-4,
        "weight_decay": 0.1,
        "loss_fn": "l1",
        "optim": torch.optim.AdamW,
        "normalization": "batchnorm",
        "max_epochs": 10,
        "min_lr": 1e-7,
    }
    model = SWIGAN(**(arguments | overrides))
    model.input_statistics = {
        "targets_mean": np.full((1, 1, 1, 1), 0.6, dtype=np.float32),
        "targets_std": np.full((1, 1, 1, 1), 0.3, dtype=np.float32),
    }
    return model


def _make_batch(model: SWIGAN, batch_size: int = 4) -> dict[str, torch.Tensor]:
    mask = torch.ones(batch_size, 1, *MAP_DIMS)
    mask[:, :, :6, :8] = 0.0
    return {
        "input_maps": torch.randn(batch_size, model.hparams.input_channels, *MAP_DIMS) * mask,
        "target_maps": torch.randn(batch_size, 1, *MAP_DIMS) * mask,
        "timestamps": torch.arange(batch_size) % 12,
        "mask": mask,
    }


def _make_splits() -> tuple[dict[str, SWIDataset], dict[str, np.ndarray]]:
    rng = np.random.default_rng(0)
    num_months = 36
    mask = np.ones((1, *MAP_DIMS), dtype=np.float32)
    mask[:, :6, :8] = 0.0
    return build_train_val_test_datasets(
        input_maps=rng.normal(size=(num_months, 3, *MAP_DIMS)).astype(np.float32),
        target_maps=rng.uniform(size=(num_months, 1, *MAP_DIMS)).astype(np.float32),
        timesteps=(np.arange(num_months) % 12)[:, None].astype(np.float32),
        mask=mask,
        train_ratio=0.5,
        val_ratio=0.25,
        num_input_steps=2,
    )


@pytest.fixture(autouse=True)
def _seed() -> None:
    np.random.seed(0)
    torch.manual_seed(0)


@pytest.fixture
def region() -> np.ndarray:
    """A 3x4 grid whose region of interest misses two corners."""
    region = np.ones((3, 4), dtype=bool)
    region[0, 0] = region[2, 3] = False
    return region


@pytest.fixture(scope="session")
def make_dataframe() -> Callable[..., pd.DataFrame]:
    """Build a dataset with one row per pixel of a region and month, in random order.

    The features are "tas" and "pr", and the target is "swi". The value of "tas" is
    100 * month_index + 10 * row + col, so that the month and the pixel of each value
    can be checked in the rasters. The rows of the grid follow increasing y.
    """
    return _make_dataframe


@pytest.fixture
def make_model() -> Callable[..., SWIGAN]:
    """Build a small SWIGAN for 37x44 maps, with 5 input channels and a noise of size 8.

    Keyword arguments override those of the model. The targets' statistics are set, with a
    mean of 0.6 and a std of 0.3.
    """
    return _make_model


@pytest.fixture
def make_batch() -> Callable[..., dict[str, torch.Tensor]]:
    """Build a random standardized batch for a model, masked on its top-left corner."""
    return _make_batch


@pytest.fixture
def splits() -> tuple[dict[str, SWIDataset], dict[str, np.ndarray]]:
    """Split 36 random months into datasets of 16, 7 and 7 samples, with their statistics.

    The datasets fit the model of make_model: 3 features and 2 input steps. The
    mask is the one of make_batch. The validation samples are the months from August
    to March, and the test samples the months from June to December.
    """
    return _make_splits()
