"""Tests of the training callbacks."""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pytest
from lightning import Trainer

from swigan.datasets.swi_dataset import SWIDataset
from swigan.engines.swigan import SWIGAN
from swigan.utils.callbacks import MONTHS, RandomTimeStepMapCallback

MakeModel = Callable[..., SWIGAN]
Splits = tuple[dict[str, SWIDataset], dict[str, np.ndarray]]


@pytest.fixture(autouse=True)
def _close_figures() -> Iterator[None]:
    yield
    plt.close("all")


def _run_callback(model: SWIGAN, splits: Splits, save_dir: Path, **kwargs: Any) -> None:
    datasets, statistics = splits
    callback = RandomTimeStepMapCallback(
        str(save_dir), statistics, datasets["train"], datasets["val"], **kwargs
    )
    trainer = Trainer(logger=False, enable_checkpointing=False, enable_progress_bar=False)
    # The model is in eval mode at the end of a validation epoch.
    callback.on_validation_epoch_end(trainer, model.eval())


def test_callback_saves_the_maps_of_both_datasets(
    make_model: MakeModel, splits: Splits, tmp_path: Path
) -> None:
    save_dir = tmp_path / "maps" / "run"

    _run_callback(make_model(), splits, save_dir, print_every_n_epochs=1, num_months_per_plot=2)

    assert sorted(path.name for path in save_dir.iterdir()) == [
        "Train_predictions_epoch0000.png",
        "Validation_predictions_epoch0000.png",
    ]


def test_callback_skips_the_other_epochs(
    make_model: MakeModel, splits: Splits, tmp_path: Path
) -> None:
    _run_callback(make_model(), splits, tmp_path, print_every_n_epochs=2, num_months_per_plot=2)

    assert list(tmp_path.iterdir()) == []


def test_callback_plots_the_targets_in_swi_units(
    make_model: MakeModel, splits: Splits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plt, "savefig", lambda *args, **kwargs: None)
    datasets, statistics = splits
    val_dataset = datasets["val"]

    _run_callback(make_model(), splits, tmp_path, print_every_n_epochs=1, num_months_per_plot=20)

    figures = {plt.figure(num).get_suptitle(): plt.figure(num) for num in plt.get_fignums()}
    axes = figures["Validation maps epoch 0"].axes
    target_axes = [ax for ax in axes if ax.get_title().startswith("GT Month ")]
    prediction_axes = [ax for ax in axes if ax.get_title().startswith("Prediction Month ")]
    assert len(target_axes) == len(prediction_axes) == len(val_dataset)

    samples = {
        MONTHS[int(sample["timestamps"])]: sample
        for sample in (val_dataset[idx] for idx in range(len(val_dataset)))
    }
    mask = val_dataset.mask[0].numpy().astype(bool)
    mean, std = statistics["targets_mean"].squeeze(), statistics["targets_std"].squeeze()
    for target_ax, prediction_ax in zip(target_axes, prediction_axes, strict=True):
        sample = samples[target_ax.get_title().removeprefix("GT Month ")]
        expected = np.where(mask, sample["target_maps"][0].numpy() * std + mean, np.nan)
        target_map = np.ma.filled(target_ax.get_images()[0].get_array(), np.nan)
        np.testing.assert_allclose(target_map, expected, rtol=1e-6)
        prediction_map = np.ma.filled(prediction_ax.get_images()[0].get_array(), np.nan)
        assert np.isnan(prediction_map[~mask]).all()
        assert np.isfinite(prediction_map[mask]).all()
