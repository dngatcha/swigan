"""Module containing methods to compute evaluation metrics.

The maps are expected in SWI units, with the height and width as the last two
dimensions. The mask is broadcastable to the maps and is 1 (or True) on the pixels of
interest: the values outside of it, NaN included, are ignored. Ensemble metrics take
the members on the first dimension.
"""

import numpy as np


def compute_spatial_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Average each map over the pixels of the mask.

    Args:
    ----
        values: The maps to average.
        mask: The mask of the pixels of interest.

    Returns:
    -------
        An array of shape values.shape[:-2].

    """
    mask = np.broadcast_to(mask.astype(bool), values.shape)
    masked_values = np.where(mask, values, 0.0)
    return masked_values.sum(axis=(-2, -1)) / mask.sum(axis=(-2, -1))


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute the RMSE of each map over the pixels of the mask.

    Args:
    ----
        y_true: The observed maps.
        y_pred: The predicted maps.
        mask: The mask of the pixels of interest.

    Returns:
    -------
        An array of the shape of y_true and y_pred broadcast together, without the
        last two dimensions.

    """
    return np.sqrt(compute_spatial_mean((y_true - y_pred) ** 2, mask))


def compute_pixel_smape(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute the symmetric mean absolute percentage error of each pixel.

    Args:
    ----
        y_true: The observed maps.
        y_pred: The predicted maps.
        mask: The mask of the pixels of interest.

    Returns:
    -------
        An array of the shape of y_true and y_pred broadcast together, in percent, set
        to NaN outside the mask.

    """
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    smape = 100 * np.abs(y_true - y_pred) / (denominator + 1e-8)
    return np.where(np.broadcast_to(mask.astype(bool), smape.shape), smape, np.nan)


def compute_smape(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Compute the symmetric mean absolute percentage error of each map over the mask.

    Args:
    ----
        y_true: The observed maps.
        y_pred: The predicted maps.
        mask: The mask of the pixels of interest.

    Returns:
    -------
        An array of the shape of y_true and y_pred broadcast together, without the
        last two dimensions, in percent.

    """
    return compute_spatial_mean(compute_pixel_smape(y_true, y_pred, mask), mask)


def compute_ensemble_variance(members: np.ndarray) -> np.ndarray:
    """Compute the variance of each pixel across the ensemble members.

    Args:
    ----
        members: The ensemble members.

    Returns:
    -------
        An array of shape members.shape[1:].

    """
    return np.var(members, axis=0)


def compute_prediction_interval(
    members: np.ndarray, quantiles: tuple[float, float] = (0.05, 0.95)
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the lower and upper bounds of each pixel across the ensemble members.

    Args:
    ----
        members: The ensemble members.
        quantiles: The quantiles of the lower and upper bounds.

    Returns:
    -------
        The lower and upper bounds, each of shape members.shape[1:].

    """
    lower, upper = np.quantile(members, quantiles, axis=0)
    return lower, upper


def compute_interval_coverage(
    observations: np.ndarray, lower: np.ndarray, upper: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Compute the share of the pixels of the mask whose observation is in the interval.

    Args:
    ----
        observations: The observed maps.
        lower: The lower bounds of the interval.
        upper: The upper bounds of the interval.
        mask: The mask of the pixels of interest.

    Returns:
    -------
        An array of shape observations.shape[:-2], between 0 and 1.

    """
    inside = (observations >= lower) & (observations <= upper)
    return compute_spatial_mean(inside.astype(float), mask)


def compute_domain_mean_quantiles(
    members: np.ndarray,
    mask: np.ndarray,
    quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95),
) -> np.ndarray:
    """Compute quantiles across the ensemble members of the SWI averaged over the mask.

    Args:
    ----
        members: The ensemble members.
        mask: The mask of the pixels of interest.
        quantiles: The quantiles to compute.

    Returns:
    -------
        An array of shape (len(quantiles), *members.shape[1:-2]).

    """
    return np.quantile(compute_spatial_mean(members, mask), quantiles, axis=0)
