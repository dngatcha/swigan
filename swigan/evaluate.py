"""Script to evaluate a trained model on the validation and test periods."""

import calendar
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import hydra
import numpy as np
import pandas as pd
import torch
from lightning import LightningModule
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader

from swigan.datasets.swi_dataset import SWIDataset, build_train_val_test_datasets
from swigan.engines.swigan import SWIGAN
from swigan.train import find_training_files
from swigan.utils import metrics, plots
from swigan.utils.preprocessing import load_dataset_rasters
from swigan.utils.trajectories import compute_one_step_trajectories, compute_rollout_trajectories

logger = logging.getLogger(__file__)

SPLIT_NAMES = {"val": "validation", "test": "test"}


class PeriodPredictions(NamedTuple):
    """The observations and the trajectories of each mode over a period, in SWI units."""

    observations: np.ndarray
    trajectories: dict[str, np.ndarray]
    months: list[str]


def compute_period_trajectories(
    model: LightningModule,
    dataset: SWIDataset,
    z: torch.Tensor,
    batch_size: int,
    device: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Predict the months of a period with the one-step ensemble and the rollout.

    Both predict the months after the first num_input_steps months of the period. The
    rollout starts from these observed months, then feeds on its own predictions.

    Args:
    ----
        model: The trained model, in eval mode.
        dataset: The dataset of the period.
        z: The noise vectors, one per trajectory, of shape (num_trajectories, z_dim).
        batch_size: The batch size of the predictions.
        device: The device of the model.

    Returns:
    -------
        The observed SWI maps of shape (num_months, height, width), the month indices of
        shape (num_months,), and the trajectories of each mode, of shape
        (num_trajectories, num_months, height, width). All the maps are standardized.

    """
    num_features = model.hparams.input_channels - dataset.num_input_steps
    samples = [dataset[idx] for idx in range(len(dataset))]
    observations = torch.stack([sample["target_maps"][0] for sample in samples]).numpy()
    month_indices = torch.stack([sample["timestamps"] for sample in samples])

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    one_step = compute_one_step_trajectories(model, loader, z.to(device))

    feature_maps = torch.stack([sample["input_maps"][:num_features] for sample in samples])
    rollout = np.concatenate(
        [
            compute_rollout_trajectories(
                model,
                feature_maps=feature_maps.to(device),
                starting_target_maps=samples[0]["input_maps"][num_features:].to(device),
                timestamps=month_indices.to(device),
                mask=dataset.mask.to(device),
                z=z[idx : idx + batch_size].to(device),
            )[:, :, 0]
            for idx in range(0, len(z), batch_size)
        ],
        axis=0,
    )
    return observations, month_indices.numpy(), {"one-step": one_step, "rollout": rollout}


def compute_period_metrics(
    observations: np.ndarray,
    trajectories: np.ndarray,
    mask: np.ndarray,
    interval_quantiles: tuple[float, float],
    domain_mean_quantiles: tuple[float, ...],
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Compute the metrics of the trajectories of a period, in SWI units.

    Args:
    ----
        observations: The observed SWI maps, of shape (num_months, height, width).
        trajectories: The trajectories, of shape
            (num_trajectories, num_months, height, width).
        mask: The mask of the pixels of interest, of shape (height, width).
        interval_quantiles: The quantiles of the bounds of the prediction interval.
        domain_mean_quantiles: The quantiles of the domain-mean SWI.

    Returns:
    -------
        The metrics averaged over the period, and the metrics of each month.

    """
    rmse = metrics.compute_rmse(observations, trajectories, mask)
    smape = metrics.compute_smape(observations, trajectories, mask)
    variance = metrics.compute_spatial_mean(metrics.compute_ensemble_variance(trajectories), mask)
    lower, upper = metrics.compute_prediction_interval(trajectories, interval_quantiles)
    width = metrics.compute_spatial_mean(upper - lower, mask)
    coverage = metrics.compute_interval_coverage(observations, lower, upper, mask)
    quantiles = metrics.compute_domain_mean_quantiles(trajectories, mask, domain_mean_quantiles)

    summary = {
        "rmse_mean": rmse.mean(),
        "rmse_std": rmse.std(),
        "smape_mean": smape.mean(),
        "ensemble_variance": variance.mean(),
        "ensemble_std": np.sqrt(variance).mean(),
        "interval_width": width.mean(),
        "interval_coverage": coverage.mean(),
        "nominal_coverage": interval_quantiles[1] - interval_quantiles[0],
    }
    per_month = {
        "rmse_mean": rmse.mean(axis=0),
        "smape_mean": smape.mean(axis=0),
        "ensemble_variance": variance,
        "interval_width": width,
        "interval_coverage": coverage,
        "observed_domain_mean": metrics.compute_spatial_mean(observations, mask),
    }
    for q, values in zip(domain_mean_quantiles, quantiles, strict=True):
        per_month[f"domain_mean_q{round(100 * q):02d}"] = values
    return summary, per_month


def select_pixel(mask: np.ndarray, pixel: Sequence[int] | None, seed: int) -> tuple[int, int]:
    """Check that a pixel is inside the mask, or pick one at random if none is given.

    Args:
    ----
        mask: The mask of the pixels of interest, of shape (height, width).
        pixel: The row and the column of the pixel, or None.
        seed: The seed of the random pick.

    Returns:
    -------
        The row and the column of the pixel.

    Raises:
    ------
        ValueError: If the pixel is outside the mask.

    """
    if pixel is None:
        rows, cols = np.nonzero(mask)
        idx = np.random.default_rng(seed).integers(len(rows))
        return int(rows[idx]), int(cols[idx])

    row, col = pixel
    height, width = mask.shape
    if not (0 <= row < height and 0 <= col < width and mask[row, col]):
        raise ValueError(f"The pixel (row {row}, column {col}) isn't inside the mask.")
    return row, col


def load_model_and_datasets(
    checkpoint_path: Path, dataset_filepath: str | None, device: str
) -> tuple[SWIGAN, dict[str, SWIDataset], dict[str, np.ndarray], np.ndarray]:
    """Load a checkpoint and rebuild the datasets of the periods it was trained on.

    The split is chronological and fixed by the ratios of the train config, so this
    rebuilds the training's periods.

    Args:
    ----
        checkpoint_path: The checkpoint, next to the train config and the train dataset
            statistics saved by the training.
        dataset_filepath: The dataset the model was trained on. None reads the filepath
            of the train config.
        device: The device of the model.

    Returns:
    -------
        The model in eval mode, the train, validation and test datasets, the saved train
        dataset statistics and the boolean mask of shape (height, width).

    Raises:
    ------
        ValueError: If the dataset isn't the one the model was trained on.

    """
    train_config_path, statistics_path = find_training_files(checkpoint_path)
    train_cfg = OmegaConf.load(train_config_path)
    saved_statistics = dict(np.load(statistics_path))

    dataset_cfg = train_cfg["dataset"]
    if dataset_filepath:
        dataset_cfg["filepath"] = dataset_filepath

    logger.info(f"Loading the model from '{checkpoint_path}'...")
    model = SWIGAN.load_from_checkpoint(
        checkpoint_path, map_location=device, loss_fn=train_cfg["train"]["loss_fn"]
    )
    model.eval()

    logger.info(f"Loading the dataset from '{dataset_cfg['filepath']}'...")
    feature_maps, targets, timestamps, mask = load_dataset_rasters(dataset_cfg)
    splits, statistics = build_train_val_test_datasets(
        input_maps=feature_maps,
        target_maps=targets,
        timesteps=timestamps,
        mask=mask,
        train_ratio=train_cfg["train"]["train_ratio"],
        val_ratio=train_cfg["train"]["val_ratio"],
        num_input_steps=train_cfg["train"]["input_steps"],
    )
    for key, value in statistics.items():
        if not np.allclose(value, saved_statistics[key]):
            raise ValueError(
                f"The train dataset statistics of '{dataset_cfg['filepath']}' differ from the"
                f" ones saved with the checkpoint ({key}): it isn't the dataset the model was"
                " trained on."
            )
    return model, splits, saved_statistics, mask.squeeze().astype(bool)


def save_figures(
    per_month: pd.DataFrame,
    periods: dict[str, PeriodPredictions],
    mask: np.ndarray,
    pixel: tuple[int, int],
    interval_quantiles: tuple[float, float],
    quantiles: tuple[float, ...],
    directory: Path,
    figure_format: str,
) -> None:
    """Save the figures of the metrics, of the ensemble spread and of a pixel's rollout."""
    row, col = pixel
    test_period = periods["test"]
    figures = {
        "metrics_per_month": plots.plot_metrics_per_month(per_month),
        "pixel_rollout_test": plots.plot_pixel_trajectories(
            test_period.observations[:, row, col],
            test_period.trajectories["rollout"][:, :, row, col],
            test_period.months,
            quantiles,
            title=f"Rollout over the test period at pixel (row {row}, column {col})",
        ),
    }
    for mode in per_month["mode"].unique():
        figures[f"ensemble_spread_{mode}"] = plots.plot_ensemble_spread(
            per_month[per_month["mode"] == mode], interval_quantiles
        )
        variance_maps = {
            split_name: np.where(
                mask,
                metrics.compute_ensemble_variance(period.trajectories[mode]).mean(axis=0),
                np.nan,
            )
            for split_name, period in periods.items()
        }
        figures[f"ensemble_variance_maps_{mode}"] = plots.plot_variance_maps(variance_maps)

    directory.mkdir(parents=True, exist_ok=True)
    for name, figure in figures.items():
        figure.savefig(directory / f"{name}.{figure_format}", dpi=200)


@hydra.main(config_path="../config", config_name="evaluate_swigan", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Evaluate a trained model on the validation and test periods."""
    model_cfg = cfg["model"]
    eval_cfg = cfg["evaluation"]
    figures_cfg = cfg["figures"]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model, splits, saved_statistics, mask_2d = load_model_and_datasets(
        Path(model_cfg["checkpoint_path"]), cfg["dataset"]["filepath"], device
    )

    torch.manual_seed(eval_cfg["seed"])
    z = torch.randn(eval_cfg["num_trajectories"], model.hparams.z_dim) * eval_cfg["noise_std"]
    targets_mean = saved_statistics["targets_mean"].squeeze()
    targets_std = saved_statistics["targets_std"].squeeze()
    pixel = select_pixel(mask_2d, figures_cfg["pixel"], eval_cfg["seed"])
    interval_quantiles = tuple(eval_cfg["interval_quantiles"])
    domain_mean_quantiles = tuple(eval_cfg["domain_mean_quantiles"])

    summary_rows, per_month_tables = [], []
    periods: dict[str, PeriodPredictions] = {}
    for split, split_name in SPLIT_NAMES.items():
        logger.info(
            f"Generating {eval_cfg['num_trajectories']} trajectories over the {split_name}"
            " period..."
        )
        observations, month_indices, trajectories = compute_period_trajectories(
            model, splits[split], z, eval_cfg["batch_size"], device
        )
        period = PeriodPredictions(
            observations=observations * targets_std + targets_mean,
            trajectories={
                mode: mode_trajectories * targets_std + targets_mean
                for mode, mode_trajectories in trajectories.items()
            },
            months=[calendar.month_name[int(month) + 1] for month in month_indices],
        )
        periods[split_name] = period
        for mode, mode_trajectories in period.trajectories.items():
            summary, per_month = compute_period_metrics(
                period.observations,
                mode_trajectories,
                mask_2d,
                interval_quantiles,
                domain_mean_quantiles,
            )
            summary_rows.append({"split": split_name, "mode": mode, **summary})
            per_month_tables.append(
                pd.DataFrame(
                    {
                        "split": split_name,
                        "mode": mode,
                        "step": np.arange(len(period.months)),
                        "month": period.months,
                        **per_month,
                    }
                )
            )

    output_directory = Path(eval_cfg["output_directory"])
    output_directory.mkdir(parents=True, exist_ok=True)
    summary_table = pd.DataFrame(summary_rows)
    summary_table.to_csv(output_directory / "summary.csv", index=False)
    per_month_table = pd.concat(per_month_tables)
    per_month_table.to_csv(output_directory / "per_month.csv", index=False)
    logger.info(f"Evaluation summary:\n{summary_table.round(4).to_string(index=False)}")
    logger.info(f"Saved the metrics to '{output_directory}'.")

    if figures_cfg["save"]:
        figures_directory = output_directory / "figures"
        save_figures(
            per_month_table,
            periods,
            mask_2d,
            pixel,
            interval_quantiles,
            domain_mean_quantiles,
            figures_directory,
            figures_cfg["format"],
        )
        logger.info(f"Saved the figures to '{figures_directory}'.")


if __name__ == "__main__":
    main()
