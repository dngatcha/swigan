"""Tests of the figures of the evaluation."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from swigan.utils import plots

SPLITS = ["validation", "test"]
MODES = ["one-step", "rollout"]
MONTHS = ["March", "April", "May", "June", "July", "August", "September"]


@pytest.fixture
def per_month() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    num_months = len(MONTHS)
    tables = []
    for split in SPLITS:
        for mode in MODES:
            domain_mean = rng.uniform(0.4, 0.6, size=num_months)
            tables.append(
                pd.DataFrame(
                    {
                        "split": split,
                        "mode": mode,
                        "step": range(num_months),
                        "month": MONTHS,
                        "rmse_mean": rng.uniform(size=num_months),
                        "smape_mean": rng.uniform(0, 50, size=num_months),
                        "ensemble_variance": rng.uniform(size=num_months),
                        "interval_width": rng.uniform(size=num_months),
                        "observed_domain_mean": rng.uniform(size=num_months),
                        "domain_mean_q05": domain_mean - 0.1,
                        "domain_mean_q25": domain_mean - 0.05,
                        "domain_mean_q50": domain_mean,
                        "domain_mean_q75": domain_mean + 0.05,
                        "domain_mean_q95": domain_mean + 0.1,
                    }
                )
            )
    return pd.concat(tables, ignore_index=True)


def _legend_labels(figure: Figure) -> list[str]:
    return [text.get_text() for text in figure.legends[0].get_texts()]


def test_ensemble_spread_has_a_column_per_split(per_month: pd.DataFrame) -> None:
    one_step = per_month[per_month["mode"] == "one-step"]

    figure = plots.plot_ensemble_spread(one_step, (0.05, 0.95))

    axes = np.array(figure.axes).reshape(3, len(SPLITS))
    assert [ax.get_title(loc="left") for ax in axes[0]] == [
        "Validation\nDomain-mean SWI",
        "Test\nDomain-mean SWI",
    ]
    assert axes[2, 0].get_title(loc="left") == "Mean pixel width of the 90 % interval"
    assert _legend_labels(figure) == ["5–95 %", "25–75 %", "Median", "Observed"]
    test_metrics = one_step[one_step["split"] == "test"]
    median, observed = axes[0, 1].get_lines()
    np.testing.assert_array_equal(median.get_ydata(), test_metrics["domain_mean_q50"])
    np.testing.assert_array_equal(observed.get_ydata(), test_metrics["observed_domain_mean"])
    for row, column in [(1, "ensemble_variance"), (2, "interval_width")]:
        (line,) = axes[row, 1].get_lines()
        np.testing.assert_array_equal(line.get_ydata(), test_metrics[column])


def test_metrics_per_month_draw_a_line_per_mode(per_month: pd.DataFrame) -> None:
    figure = plots.plot_metrics_per_month(per_month)

    axes = np.array(figure.axes).reshape(2, len(SPLITS))
    for col, split in enumerate(SPLITS):
        for row, metric in enumerate(["rmse_mean", "smape_mean"]):
            lines = axes[row, col].get_lines()
            assert [line.get_label() for line in lines] == MODES
            for line, mode in zip(lines, MODES, strict=True):
                expected = per_month[(per_month["split"] == split) & (per_month["mode"] == mode)]
                np.testing.assert_array_equal(line.get_ydata(), expected[metric])
                assert line.get_color() == plots.MODE_COLORS[mode]
    assert [label.get_text() for label in axes[1, 0].get_xticklabels()] == ["Mar", "Jun", "Sep"]
    assert _legend_labels(figure) == MODES


def test_variance_maps_share_the_color_scale() -> None:
    variance_maps = {
        "validation": np.array([[np.nan, 0.1], [0.2, 0.3]]),
        "test": np.array([[np.nan, 0.5], [0.1, 0.2]]),
    }

    figure = plots.plot_variance_maps(variance_maps)

    images = [image for ax in figure.axes for image in ax.get_images()]
    assert len(images) == len(variance_maps)
    for image, variance_map in zip(images, variance_maps.values(), strict=True):
        assert image.get_clim() == (0, 0.5)
        assert image.origin == "lower"
        np.testing.assert_array_equal(np.ma.filled(image.get_array(), np.nan), variance_map)


@pytest.mark.parametrize(
    ("quantiles", "labels"),
    [
        ((0.05, 0.5, 0.95), ["Trajectories", "5–95 %", "Median", "Observed"]),
        ((0.05, 0.25, 0.75, 0.95), ["Trajectories", "5–95 %", "25–75 %", "Observed"]),
    ],
)
def test_pixel_trajectories_show_every_member_and_the_observations(
    quantiles: Sequence[float], labels: list[str]
) -> None:
    rng = np.random.default_rng(0)
    trajectories = rng.uniform(size=(6, len(MONTHS)))
    observations = rng.uniform(size=len(MONTHS))

    figure = plots.plot_pixel_trajectories(observations, trajectories, MONTHS, quantiles, "Pixel")

    lines = figure.axes[0].get_lines()
    assert len(lines) == len(trajectories) + 1 + len(quantiles) % 2
    for line, trajectory in zip(lines, trajectories, strict=False):
        np.testing.assert_array_equal(line.get_ydata(), trajectory)
    np.testing.assert_array_equal(lines[-1].get_ydata(), observations)
    assert _legend_labels(figure) == labels
