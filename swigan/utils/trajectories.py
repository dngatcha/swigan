"""Module containing methods to generate SWI trajectories with a trained model.

The trajectories are standardized like the model's targets: multiply them by the
targets' std and add their mean to get SWI units. The model should be in eval mode.
"""

import numpy as np
import torch
from lightning import LightningModule
from torch.utils.data import DataLoader


def compute_rollout_trajectories(
    model: LightningModule,
    feature_maps: torch.Tensor,
    starting_target_maps: torch.Tensor,
    timestamps: torch.Tensor,
    mask: torch.Tensor,
    z: torch.Tensor,
) -> np.ndarray:
    """Predict a trajectory per noise vector, month by month.

    Each month is predicted from its feature maps and the SWI maps of the previous
    months: the observed starting maps first, then the trajectory's own predictions.

    Args:
    ----
        model: The trained model.
        feature_maps: The standardized feature maps of the months to predict, of shape
            (num_months, num_features, height, width).
        starting_target_maps: The standardized SWI maps of the months before the first
            month to predict, of shape (num_input_steps, height, width).
        timestamps: The month indices of the months to predict, of shape (num_months,).
        mask: The mask, of shape (1, height, width).
        z: The noise vectors, one per trajectory, of shape (num_trajectories, z_dim).

    Returns:
    -------
        The trajectories, of shape (num_trajectories, num_months, 1, height, width).

    """
    target_maps = starting_target_maps.unsqueeze(0).repeat(len(z), 1, 1, 1)
    outputs = []
    with torch.no_grad():
        for idx in range(0, len(feature_maps)):
            inputs = torch.cat(
                [feature_maps[idx].unsqueeze(0).repeat(len(z), 1, 1, 1), target_maps], dim=1
            )
            month_indices = timestamps[idx].unsqueeze(0).repeat(len(z))

            current_output = model(
                inputs.to(feature_maps.device),
                month_indices.to(feature_maps.device),
                mask.unsqueeze(0).to(feature_maps.device),
                z.to(feature_maps.device),
            )
            target_maps = torch.cat([target_maps, current_output], dim=1)[:, 1:]
            outputs.append(current_output.unsqueeze(1))

    return torch.cat(outputs, dim=1).detach().cpu().numpy()


def compute_one_step_trajectories(
    model: LightningModule, loader: DataLoader, z: torch.Tensor
) -> np.ndarray:
    """Predict every sample of a dataset once per noise vector, from its observed inputs.

    Args:
    ----
        model: The trained model.
        loader: A DataLoader over a SWIDataset, without shuffling.
        z: The noise vectors, one per trajectory, of shape (num_trajectories, z_dim).

    Returns:
    -------
        The predictions, of shape (num_trajectories, num_samples, height, width).

    """
    trajectories = []
    with torch.no_grad():
        for noise_vector in z:
            predictions = []
            for batch in loader:
                input_maps = batch["input_maps"].to(model.device)
                z_batch = noise_vector[None, ...].repeat((len(input_maps), 1)).to(model.device)
                predictions.append(
                    model(
                        input_maps,
                        batch["timestamps"].to(model.device),
                        batch["mask"].to(model.device),
                        z_batch,
                    )
                )
            trajectories.append(torch.cat(predictions, dim=0))

    return torch.stack(trajectories, dim=0).detach().cpu().numpy().squeeze(axis=-3)
