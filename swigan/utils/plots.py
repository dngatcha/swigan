"""Figures of the evaluation of the model's trajectories."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure

ENSEMBLE_COLOR = "#257de0"
OBSERVED_COLOR = "#f47230"
MODE_COLORS = {"one-step": "#257de0", "rollout": "#00b894"}
SECONDARY_TEXT_COLOR = "#666666"
GRID_COLOR = "#e6e6e6"


def _style_axes(ax: Axes) -> None:
    """Keep the axes and the grid recessive."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(SECONDARY_TEXT_COLOR)
    ax.grid(color=GRID_COLOR, linewidth=0.5)
    ax.set_axisbelow(True)
    ax.tick_params(colors=SECONDARY_TEXT_COLOR, labelsize=8)


def _set_month_ticks(ax: Axes, months: Sequence[str]) -> None:
    """Label every third predicted month with its abbreviated name."""
    steps = np.arange(len(months))[::3]
    ax.set_xticks(steps, [months[step][:3] for step in steps], rotation=45)
    ax.set_xlabel("Predicted month")


def _plot_fan(ax: Axes, quantile_values: np.ndarray, quantiles: Sequence[float]) -> None:
    """Shade the bands between symmetric quantiles and draw the median, if there is one."""
    steps = np.arange(quantile_values.shape[-1])
    num_bands = len(quantiles) // 2
    for idx in range(num_bands):
        low, high = quantiles[idx], quantiles[-1 - idx]
        ax.fill_between(
            steps,
            quantile_values[idx],
            quantile_values[-1 - idx],
            color=ENSEMBLE_COLOR,
            alpha=min(0.2 * (idx + 1), 0.6),
            linewidth=0,
            label=f"{100 * low:g}–{100 * high:g} %",
        )
    if len(quantiles) % 2:
        ax.plot(steps, quantile_values[num_bands], color=ENSEMBLE_COLOR, lw=1.5, label="Median")


def plot_ensemble_spread(per_month: pd.DataFrame, interval_quantiles: Sequence[float]) -> Figure:
    """Plot the domain-mean SWI, the ensemble variance and the interval width of each month.

    Args:
    ----
        per_month: The metrics of each predicted month of one mode, with the columns that
            the evaluation script writes, one column of plots per split.
        interval_quantiles: The quantiles bounding the prediction interval.

    Returns:
    -------
        The figure.

    """
    splits = list(per_month["split"].unique())
    quantile_columns = sorted(col for col in per_month.columns if col.startswith("domain_mean_q"))
    quantiles = [int(col.removeprefix("domain_mean_q")) / 100 for col in quantile_columns]
    nominal_coverage = 100 * (interval_quantiles[1] - interval_quantiles[0])

    fig = Figure(figsize=(3.5 * len(splits), 7.5), layout="constrained")
    axes = fig.subplots(3, len(splits), sharex="col", sharey="row", squeeze=False)
    for col, split in enumerate(splits):
        split_metrics = per_month[per_month["split"] == split]
        steps = np.arange(len(split_metrics))

        ax = axes[0, col]
        _plot_fan(ax, split_metrics[quantile_columns].to_numpy().T, quantiles)
        ax.plot(
            steps,
            split_metrics["observed_domain_mean"],
            color=OBSERVED_COLOR,
            lw=1.5,
            ls="--",
            label="Observed",
        )
        ax.set_title(f"{split.capitalize()}\nDomain-mean SWI", loc="left", fontsize=10)

        axes[1, col].plot(steps, split_metrics["ensemble_variance"], color=ENSEMBLE_COLOR, lw=1.5)
        axes[1, col].set_title("Mean pixel ensemble variance", loc="left", fontsize=10)

        axes[2, col].plot(steps, split_metrics["interval_width"], color=ENSEMBLE_COLOR, lw=1.5)
        axes[2, col].set_title(
            f"Mean pixel width of the {nominal_coverage:g} % interval", loc="left", fontsize=10
        )
        _set_month_ticks(axes[2, col], list(split_metrics["month"]))

    axes[0, 0].set_ylabel("SWI")
    axes[1, 0].set_ylabel("Variance")
    axes[2, 0].set_ylabel("Interval width")
    for ax in axes.flat:
        _style_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False)
    return fig


def plot_variance_maps(variance_maps: dict[str, np.ndarray]) -> Figure:
    """Plot the ensemble variance of each pixel, averaged over the months of each split.

    The rows of the maps go from south to north, so they're drawn from the bottom up.

    Args:
    ----
        variance_maps: The map of shape (height, width) of each split, NaN outside the mask.

    Returns:
    -------
        The figure.

    """
    vmax = max(np.nanmax(variance_map) for variance_map in variance_maps.values())
    fig = Figure(figsize=(3.5 * len(variance_maps), 3.2), layout="constrained")
    axes = fig.subplots(1, len(variance_maps), squeeze=False)[0]
    for ax, (split, variance_map) in zip(axes, variance_maps.items(), strict=True):
        image = ax.imshow(variance_map, cmap="Blues", vmin=0, vmax=vmax, origin="lower")
        ax.set_title(split.capitalize(), loc="left", fontsize=10)
        ax.set_axis_off()
    colorbar = fig.colorbar(image, ax=axes, shrink=0.8)
    colorbar.set_label("Ensemble variance", color=SECONDARY_TEXT_COLOR)
    colorbar.ax.tick_params(colors=SECONDARY_TEXT_COLOR, labelsize=8)
    colorbar.outline.set_visible(False)
    return fig


def plot_pixel_trajectories(
    observations: np.ndarray,
    trajectories: np.ndarray,
    months: Sequence[str],
    quantiles: Sequence[float],
    title: str,
) -> Figure:
    """Plot the trajectories of a pixel, their quantiles and the observations.

    Args:
    ----
        observations: The observed SWI of the pixel, of shape (num_months,).
        trajectories: The predicted SWI of the pixel, of shape (num_trajectories, num_months).
        months: The name of each month.
        quantiles: The quantiles across the trajectories to shade, in increasing order.
        title: The title of the figure.

    Returns:
    -------
        The figure.

    """
    steps = np.arange(len(months))
    fig = Figure(figsize=(8, 3.5), layout="constrained")
    ax = fig.subplots()
    member_lines = ax.plot(steps, trajectories.T, color=ENSEMBLE_COLOR, lw=0.5, alpha=0.3)
    member_lines[0].set_label("Trajectories")
    _plot_fan(ax, np.quantile(trajectories, quantiles, axis=0), quantiles)
    ax.plot(
        steps,
        observations,
        color=OBSERVED_COLOR,
        lw=1.5,
        ls="--",
        marker="o",
        markersize=4,
        label="Observed",
    )
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel("SWI")
    _set_month_ticks(ax, months)
    _style_axes(ax)
    fig.legend(loc="outside upper center", ncol=len(quantiles) // 2 + 3, frameon=False)
    return fig


def plot_metrics_per_month(per_month: pd.DataFrame) -> Figure:
    """Plot the RMSE and the SMAPE of each predicted month, one line per mode.

    Args:
    ----
        per_month: The metrics of each predicted month, with the columns that the
            evaluation script writes, one column of plots per split.

    Returns:
    -------
        The figure.

    """
    splits = list(per_month["split"].unique())
    fig = Figure(figsize=(3.5 * len(splits), 5.5), layout="constrained")
    axes = fig.subplots(2, len(splits), sharex="col", sharey="row", squeeze=False)
    for col, split in enumerate(splits):
        split_metrics = per_month[per_month["split"] == split]
        months = list(split_metrics.drop_duplicates("step")["month"])
        for mode, mode_metrics in split_metrics.groupby("mode", sort=False):
            steps = np.arange(len(mode_metrics))
            for row, metric in enumerate(["rmse_mean", "smape_mean"]):
                axes[row, col].plot(
                    steps, mode_metrics[metric], color=MODE_COLORS[str(mode)], lw=1.5, label=mode
                )
        axes[0, col].set_title(f"{split.capitalize()}\nRMSE", loc="left", fontsize=10)
        axes[1, col].set_title("SMAPE", loc="left", fontsize=10)
        _set_month_ticks(axes[1, col], months)

    axes[0, 0].set_ylabel("SWI")
    axes[1, 0].set_ylabel("%")
    for ax in axes.flat:
        _style_axes(ax)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=len(labels), frameon=False)
    return fig
