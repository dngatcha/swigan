"""Tests of the evaluation metrics."""

import numpy as np
import pytest

from swigan.utils import metrics

MASK = np.array([[True, True], [True, False]])


@pytest.mark.parametrize("mask", [MASK, MASK.astype(float)])
def test_spatial_mean_ignores_the_pixels_outside_the_mask(mask: np.ndarray) -> None:
    values = np.array([[[1.0, 2.0], [3.0, np.nan]], [[0.0, 0.0], [6.0, 100.0]]])

    np.testing.assert_allclose(metrics.compute_spatial_mean(values, mask), [2.0, 2.0])


def test_rmse_of_each_map() -> None:
    y_true = np.zeros((2, 2, 2))
    y_pred = np.array([[[3.0, 0.0], [0.0, 50.0]], [[1.0, 1.0], [1.0, 1.0]]])

    np.testing.assert_allclose(metrics.compute_rmse(y_true, y_pred, MASK), [np.sqrt(3.0), 1.0])


def test_rmse_broadcasts_the_ensemble_members_against_the_observations() -> None:
    observations = np.zeros((2, 2, 2))
    members = np.arange(3.0)[:, None, None, None] * np.ones((3, 2, 2, 2))

    rmse = metrics.compute_rmse(observations, members, MASK)

    np.testing.assert_allclose(rmse, [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])


@pytest.mark.parametrize(
    ("y_true", "y_pred", "expected"),
    [(0.5, 0.5, 0.0), (1.0, 3.0, 100.0), (3.0, 1.0, 100.0), (0.0, 0.4, 200.0)],
)
def test_pixel_smape(y_true: float, y_pred: float, expected: float) -> None:
    smape = metrics.compute_pixel_smape(np.full((2, 2), y_true), np.full((2, 2), y_pred), MASK)

    np.testing.assert_allclose(smape[MASK], expected)
    assert np.isnan(smape[~MASK]).all()


def test_smape_averages_the_pixels_of_the_mask() -> None:
    y_true = np.ones((2, 2))
    y_pred = np.array([[3.0, 1.0], [1.0, 7.0]])

    np.testing.assert_allclose(metrics.compute_smape(y_true, y_pred, MASK), 100.0 / 3)


def test_ensemble_variance_of_each_pixel() -> None:
    members = np.stack([np.zeros((2, 2)), np.full((2, 2), 2.0)])

    np.testing.assert_allclose(metrics.compute_ensemble_variance(members), np.ones((2, 2)))


def test_prediction_interval_bounds() -> None:
    members = np.arange(101.0)[:, None, None] * np.ones((101, 2, 2))

    lower, upper = metrics.compute_prediction_interval(members, (0.05, 0.95))

    np.testing.assert_allclose(lower, 5.0)
    np.testing.assert_allclose(upper, 95.0)


def test_interval_coverage_includes_the_bounds() -> None:
    lower, upper = np.zeros((2, 2)), np.ones((2, 2))
    observations = np.array([[0.0, 1.0], [1.5, -3.0]])

    coverage = metrics.compute_interval_coverage(observations, lower, upper, MASK)

    np.testing.assert_allclose(coverage, 2 / 3)


def test_domain_mean_quantiles_across_the_members() -> None:
    members = np.arange(5.0)[:, None, None, None] * np.ones((5, 3, 2, 2))
    members[:, :, 1, 1] = 1000.0

    quantiles = metrics.compute_domain_mean_quantiles(members, MASK, (0.0, 0.5, 1.0))

    np.testing.assert_allclose(quantiles, [[0.0] * 3, [2.0] * 3, [4.0] * 3])
