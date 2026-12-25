"""Tests of the evaluation of a trained model."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from swigan.datasets.swi_dataset import SWIDataset
from swigan.engines.swigan import SWIGAN
from swigan.evaluate import (
    PeriodPredictions,
    compute_period_metrics,
    compute_period_trajectories,
    save_figures,
    select_pixel,
)

MakeModel = Callable[..., SWIGAN]
Splits = tuple[dict[str, SWIDataset], dict[str, np.ndarray]]

MASK = np.array([[False, True, True], [True, True, True]])


def _without_pixel_noise(model: SWIGAN) -> SWIGAN:
    # The generator also adds random pixel noise, even in eval mode. Without it, the
    # inputs and the noise vector alone set a prediction.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "noise_weights" in name:
                parameter.zero_()
    return model.eval()


def test_period_trajectories_start_from_the_observed_months(
    make_model: MakeModel, splits: Splits
) -> None:
    dataset = splits[0]["test"]
    model = _without_pixel_noise(make_model())

    observations, month_indices, trajectories = compute_period_trajectories(
        model, dataset, torch.randn(3, 8), batch_size=2, device="cpu"
    )

    expected_observations = [dataset[idx]["target_maps"][0] for idx in range(len(dataset))]
    np.testing.assert_array_equal(observations, torch.stack(expected_observations).numpy())
    np.testing.assert_array_equal(month_indices, np.arange(5, 12))
    one_step, rollout = trajectories["one-step"], trajectories["rollout"]
    assert one_step.shape == rollout.shape == (3, 7, 37, 44)
    assert not np.allclose(rollout[0], rollout[1])
    np.testing.assert_allclose(rollout[:, 0], one_step[:, 0], atol=1e-6)
    assert not np.allclose(rollout[:, 1:], one_step[:, 1:])


def test_period_trajectories_do_not_depend_on_the_batch_size(
    make_model: MakeModel, splits: Splits
) -> None:
    dataset = splits[0]["val"]
    model = _without_pixel_noise(make_model())
    z = torch.randn(5, 8)

    _, _, small_batches = compute_period_trajectories(model, dataset, z, 2, "cpu")
    _, _, one_batch = compute_period_trajectories(model, dataset, z, 8, "cpu")

    for mode, mode_trajectories in small_batches.items():
        np.testing.assert_allclose(mode_trajectories, one_batch[mode], atol=1e-5)


def test_period_metrics_of_trajectories_around_the_observations() -> None:
    offsets = np.array([0.1, 0.2, 0.3])
    observations = np.full((3, *MASK.shape), 0.5)
    observations[:, 0, 0] = 9.0
    trajectories = np.stack(
        [observations + offsets[:, None, None], observations - offsets[:, None, None]]
    )

    summary, per_month = compute_period_metrics(
        observations, trajectories, MASK, (0.05, 0.95), (0.05, 0.5, 0.95)
    )

    pixel_smapes = [100 * offsets / (0.5 + offsets / 2), 100 * offsets / (0.5 - offsets / 2)]
    expected_summary = {
        "rmse_mean": 0.2,
        "rmse_std": np.std(np.tile(offsets, 2)),
        "smape_mean": np.mean(pixel_smapes),
        "ensemble_variance": np.mean(offsets**2),
        "ensemble_std": 0.2,
        "interval_width": 0.36,
        "interval_coverage": 1.0,
        "nominal_coverage": 0.9,
    }
    assert summary.keys() == expected_summary.keys()
    for key, value in expected_summary.items():
        np.testing.assert_allclose(summary[key], value, rtol=1e-6, err_msg=key)
    expected_per_month = {
        "rmse_mean": offsets,
        "smape_mean": np.mean(pixel_smapes, axis=0),
        "ensemble_variance": offsets**2,
        "interval_width": 1.8 * offsets,
        "interval_coverage": np.ones(3),
        "observed_domain_mean": np.full(3, 0.5),
        "domain_mean_q05": 0.5 - 0.9 * offsets,
        "domain_mean_q50": np.full(3, 0.5),
        "domain_mean_q95": 0.5 + 0.9 * offsets,
    }
    assert per_month.keys() == expected_per_month.keys()
    for key, values in expected_per_month.items():
        np.testing.assert_allclose(per_month[key], values, rtol=1e-6, err_msg=key)


def test_select_pixel_keeps_a_pixel_of_the_mask() -> None:
    assert select_pixel(MASK, [1, 2], seed=0) == (1, 2)


@pytest.mark.parametrize("pixel", [(0, 0), (-1, 1), (2, 1), (1, 3)])
def test_select_pixel_rejects_a_pixel_outside_the_mask(pixel: tuple[int, int]) -> None:
    with pytest.raises(ValueError, match="isn't inside the mask"):
        select_pixel(MASK, pixel, seed=0)


def test_select_pixel_picks_a_pixel_of_the_mask_with_the_seed() -> None:
    single_pixel = np.zeros((4, 5), dtype=bool)
    single_pixel[2, 3] = True

    assert select_pixel(single_pixel, None, seed=0) == (2, 3)
    picks = [select_pixel(MASK, None, seed) for seed in range(10)]
    assert all(MASK[pick] for pick in picks)
    assert picks == [select_pixel(MASK, None, seed) for seed in range(10)]


def test_save_figures_writes_every_figure(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    months = ["June", "July", "August", "September"]
    periods, tables = {}, []
    for split in ["validation", "test"]:
        observations = rng.uniform(size=(len(months), *MASK.shape))
        trajectories = {
            mode: observations + rng.normal(scale=0.1, size=(5, len(months), *MASK.shape))
            for mode in ["one-step", "rollout"]
        }
        periods[split] = PeriodPredictions(observations, trajectories, months)
        for mode, mode_trajectories in trajectories.items():
            _, per_month = compute_period_metrics(
                observations, mode_trajectories, MASK, (0.05, 0.95), (0.05, 0.5, 0.95)
            )
            tables.append(
                pd.DataFrame(
                    {"split": split, "mode": mode, "step": range(4), "month": months, **per_month}
                )
            )

    save_figures(
        pd.concat(tables),
        periods,
        MASK,
        (1, 2),
        (0.05, 0.95),
        (0.05, 0.5, 0.95),
        tmp_path / "figures",
        "svg",
    )

    assert sorted(path.name for path in (tmp_path / "figures").iterdir()) == [
        "ensemble_spread_one-step.svg",
        "ensemble_spread_rollout.svg",
        "ensemble_variance_maps_one-step.svg",
        "ensemble_variance_maps_rollout.svg",
        "metrics_per_month.svg",
        "pixel_rollout_test.svg",
    ]
