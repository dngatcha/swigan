"""Script to launch inference of a trained model."""

import logging
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from lightning import LightningModule
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from swigan.datasets.preprocessing import dataframe_to_rasters, fill_all_missing_pixels
from swigan.engines.swigan_lit import TTTSWIGAN
from swigan.train import TRAIN_CONFIG_FILENAME, TRAIN_DATASET_STATISTICS_FILENAME

logger = logging.getLogger(__file__)


def compute_trajectory_iterative(
    model: LightningModule,
    inputs_maps: torch.Tensor,
    starting_target_maps: torch.Tensor,
    input_timestamps: torch.Tensor,
    mask: torch.Tensor,
    z: torch.Tensor,
    dtype: np.dtype,
) -> np.ndarray:
    """Predict iteratively n timestamps k timesteps at a time."""
    target_maps = starting_target_maps.unsqueeze(0).repeat(len(z), 1, 1, 1)
    outputs = []
    with torch.no_grad():
        for idx in range(0, len(inputs_maps)):
            inputs = torch.cat(
                [inputs_maps[idx].unsqueeze(0).repeat(len(z), 1, 1, 1), target_maps], dim=1
            )
            timestamps = input_timestamps[idx].unsqueeze(0).repeat(len(z))

            current_output = model(
                inputs.to(inputs_maps.device),
                timestamps.to(inputs_maps.device),
                mask.unsqueeze(0).to(inputs_maps.device),
                z.to(inputs_maps.device),
            )
            target_maps = torch.cat([target_maps, current_output], dim=1)[:, 1:]
            outputs.append(current_output.unsqueeze(1))

    outputs = torch.cat(outputs, dim=1).detach().cpu().numpy()

    # Unnormalize the predictions
    mean_v, std_v = model.statistics["targets_mean"], model.statistics["targets_std"]
    outputs = outputs * std_v + mean_v

    # Apply the mask one final time
    outputs = outputs * mask.cpu().numpy()
    return outputs.astype(dtype)


@hydra.main(config_path="../config", config_name="inference_swigan", version_base="1.3")
def main(cfg: DictConfig) -> None:
    """Generate SWI trajectories with a trained model."""
    dataset_cfg = cfg["dataset"]
    model_cfg = cfg["model"]

    checkpoint_path = Path(model_cfg["checkpoint_path"])
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"No checkpoint found at '{checkpoint_path}'.")

    # The train config and the train dataset statistics must be next to the checkpoint,
    # where the training saves them.
    train_config_path = checkpoint_path.parent / TRAIN_CONFIG_FILENAME
    statistics_path = checkpoint_path.parent / TRAIN_DATASET_STATISTICS_FILENAME
    missing_files = [
        f"'{path}'" for path in (train_config_path, statistics_path) if not path.is_file()
    ]
    if missing_files:
        raise FileNotFoundError(
            f"Missing {' and '.join(missing_files)}: the train config and the train dataset"
            " statistics must be in the same directory as the checkpoint."
        )

    # The input and target columns, the number of input steps and the loss come from the
    # config the model was trained with.
    train_cfg = OmegaConf.load(train_config_path)
    feature_columns = list(train_cfg["dataset"]["input_columns"])
    target_column = train_cfg["dataset"]["target_column"]
    num_input_steps = train_cfg["train"]["input_steps"]

    device = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Load the model before the data so that a mismatch with the train config fails early.
    logger.info(f"Loading the model from '{checkpoint_path}'...")
    model = TTTSWIGAN.load_from_checkpoint(
        checkpoint_path, map_location=device, loss_fn=train_cfg["train"]["loss_fn"]
    )
    model.eval()
    if model.hparams.input_channels != len(feature_columns) + num_input_steps:
        raise ValueError(
            f"The train config at '{train_config_path}' does not match the checkpoint:"
            f" {len(feature_columns)} input columns + {num_input_steps} input steps instead"
            f" of {model.hparams.input_channels} input channels."
        )
    model.statistics = np.load(statistics_path)

    input_df: pd.DataFrame
    filepath = dataset_cfg["filepath"]
    if Path(filepath).suffix == ".csv":
        input_df = pd.read_csv(filepath)
    elif Path(filepath).suffix == ".tsv":
        input_df = pd.read_csv(filepath, sep="/t")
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

    # Get the index of the row corresponding to the starting date
    starting_year = dataset_cfg["starting_year"]
    starting_month = dataset_cfg["starting_month"]
    all_indices = input_df.loc[
        (input_df["year"] == float(starting_year)) & (input_df["month"] == float(starting_month))
    ].index.tolist()
    idx = sorted(all_indices)[0]

    # Split the dataset to retrieve all months after this starting date
    starting_dataset, input_dataset = input_df.iloc[:idx], input_df.iloc[idx:]

    # Drop unnecessary columns
    useful_columns = feature_columns + [
        "year",
        "month",
        x_dim_col,
        y_dim_col,
        target_column,
        "mask",
    ]
    columns_to_drop = [col for col in input_dataset.columns if col not in useful_columns]
    input_dataset = input_dataset.drop(columns=columns_to_drop)
    starting_dataset = starting_dataset.drop(columns=columns_to_drop)

    # Extract features
    map_height, map_width = model.hparams.input_map_dims
    feature_maps, _, timestamps, mask = dataframe_to_rasters(
        input_dataset, target_column, feature_columns, map_height, map_width
    )
    _, starting_targets, _, _ = dataframe_to_rasters(
        starting_dataset, target_column, feature_columns, map_height, map_width
    )

    # Extract initial target maps
    starting_target_maps = starting_targets[-num_input_steps:].squeeze(
        1
    )  # the first targets are the initial ones

    # Prepare dataset
    mean_value, std_value = model.statistics["feats_mean"], model.statistics["feats_std"]
    feature_maps = (feature_maps - mean_value) / std_value
    feature_maps = np.where(mask.squeeze(), feature_maps, 0.0)

    # Compute the trajectories
    z = torch.randn(model_cfg["num_trajectories"], model.hparams.z_dim) * model_cfg["noise_std"]

    trajectories = []
    batch_size = model_cfg["num_trajectories_per_batch"]
    logger.info(f"Running inference for {model_cfg['num_trajectories']} trajectories...")
    for idx in tqdm(range(0, len(z), batch_size)):
        z_vec = z[idx : idx + batch_size].to(device)
        traj = compute_trajectory_iterative(
            model=model,
            inputs_maps=torch.tensor(feature_maps * mask.squeeze(), device=device).float(),
            starting_target_maps=torch.tensor(
                starting_target_maps * mask.squeeze(), device=device
            ).float(),
            input_timestamps=torch.tensor(timestamps.squeeze(), device=device).long(),
            mask=torch.tensor(mask, device=device).float(),
            z=z_vec,
            dtype=np.dtype(model_cfg["dtype"]),
        )
        trajectories.append(traj)

    trajectories = np.concat(trajectories, axis=0)
    np.save(model_cfg["saving_path"], trajectories)
    logger.info(f"Saved outputs to '{model_cfg['saving_path']}' .")


if __name__ == "__main__":
    main()
