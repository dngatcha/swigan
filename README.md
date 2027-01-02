# SwiGAN

SwiGAN generates monthly maps of the Soil Wetness Index (SWI) from climate variables. Running it
month after month produces SWI trajectories under a climate scenario, and its noise vector gives as
many plausible trajectories as needed.

This repository is the official implementation of the paper:

> **A Wasserstein GAN-based climate scenario generator for risk management and insurance: the case
> of soil subsidence**\
> Antoine Heranval, Olivier Lopez, Didier Ngatcha, Daniel Nkameni\
> [arXiv:2605.06678](https://arxiv.org/abs/2605.06678), 2026

## Contents

- [The model](#the-model)
- [Installation](#installation)
- [Input data](#input-data)
- [Training](#training)
- [Evaluation](#evaluation)
- [Inference](#inference)
- [Analysis](#analysis)
- [Repository layout](#repository-layout)
- [Contributing](#contributing)
- [Citation](#citation)

## The model

SwiGAN is a conditional Wasserstein GAN with gradient penalty (WGAN-GP). It predicts the SWI map of
a month from:

- the climate variables of that month,
- the SWI maps of the previous months (8 by default),
- the month of the year,
- a noise vector, which makes the predictions stochastic.

The generator is a U-Net with residual blocks, scSE attention and noise injection. Two critics,
which share their first layers, score the generated maps: a PatchGAN critic on patches and a frame
critic on whole maps. The generator's loss adds an L1 reconstruction term and a feature matching
term to the Wasserstein loss. The weights of the trained models which can be used for inference are available in the `train_data_and_model_swigan` folder of the repository (https://doi.org/10.5281/zenodo.25695410).

A trajectory starts from observed SWI maps. Each predicted month then becomes an input of the next
ones.

## Installation

The project needs Python 3.11 or 3.12. It's managed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/dngatcha/swigan.git
cd swigan
uv sync                 # to use the model
uv sync --extra dev     # to contribute or run the SHAP notebook
```

`uv sync` creates a virtual environment in `.venv` and installs the package with its dependencies,
PyTorch 2.6 included. Prefix the commands with `uv run`, or activate the environment with
`source .venv/bin/activate`.

With pip instead: `pip install -e .`, or `pip install -e ".[dev]"`.

Training, evaluation and inference use a GPU when PyTorch finds one, and the CPU otherwise. A GPU is
recommended for training.

## Input data

The datasets aren't distributed with this repository. The dataset used to train the SwiGAN model as well as the train configuration file and the train dataset statistics are available in the `train_data_and_model_swigan` folder of the repository (https://doi.org/10.5281/zenodo.25695410). A detailed description of the contents of this folder is provided in the repository's README file. The paper uses SWI maps produced by
Météo-France over the Grand Est region of France, on an 8 km grid of 37 × 44 pixels.

A dataset is a CSV, TSV or Parquet file with one row per pixel and month, and these columns:

| Column            | Content                                                                                      |
| ----------------- | -------------------------------------------------------------------------------------------- |
| `year`, `month`   | The date. The month goes from 1 to 12.                                                       |
| `x`, `y`          | The coordinates of the pixel. Other names can be set with `x_dim_column` and `y_dim_column`. |
| The input columns | The climate variables. The default config lists 11 of them in `dataset.input_columns`.       |
| The target column | The SWI, `swi_u` by default (`dataset.target_column`).                                       |
| `scenario`        | The climate scenario of the row, e.g. `historical` or `rcp85`. See the mask below.           |

**Grid and mask.** The maps are rasters of `map_dimensions` = (number of `y` values, number of `x`
values). The file only needs the pixels of the region. With `fill_missing_pixels: true`, the other
pixels of the grid are added with 0 in every column. The pixels whose `scenario` is 0 form the
outside of the mask: the model ignores them, and its outputs are 0 there. A month that misses pixels
is skipped, so keep `fill_missing_pixels: true` unless the file already holds the full grid, sorted
by date.

**Orientation.** The rows of the maps follow increasing `y`. With a northing as `y`, the first row
is the south of the region: draw the maps with `origin="lower"`.

## Training

Set the path of the dataset and launch the training:

```bash
uv run python -m swigan.train dataset.filepath=/path/to/train_dataset.parquet
```

The settings are in [config/train_swigan.yaml](config/train_swigan.yaml). [Hydra](https://hydra.cc/)
lets you override any of them on the command line, e.g. `train.num_epochs=500 train.batch_size=32`.
The main ones:

| Setting                                | Default    | Meaning                                                                                                                         |
| -------------------------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------- |
| `train.input_steps`                    | 8          | Number of previous SWI maps given as inputs.                                                                                    |
| `train.model_flavour`                  | `medium`   | Width of the generator: `small`, `medium` or `large`.                                                                           |
| `train.noise_dim`                      | 32         | Dimension of the noise vector.                                                                                                  |
| `train.train_ratio`, `train.val_ratio` | 0.92, 0.04 | The months are split in chronological order: the first 92 % for training, the next 4 % for validation and the rest for testing. |
| `train.num_epochs`                     | 1500       | Number of epochs. The learning rate follows a cosine schedule from `start_lr` to `end_lr` over these epochs.                    |
| `train.checkpoint_path`                | `null`     | Start from the weights of a checkpoint. The epoch count and the optimizer state start over.                                     |
| `logging.save_directory`               | `null`     | Where to write the run. `null` uses the `experiment_name` directory.                                                            |

Each run writes to `<save_directory or experiment_name>/<date_time>/`, relative to the directory you
launch it from:

| Output                                     | Content                                                                                                                                     |
| ------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `checkpoints/*.ckpt`                       | The best checkpoints on the validation RMSE (`save_top_k_checkpoints`, saved every `save_checkpoint_every_n_epoch` epochs) and `last.ckpt`. |
| `checkpoints/train_config.yaml`            | The config of the run.                                                                                                                      |
| `checkpoints/train_dataset_statistics.npz` | The means and standard deviations used to standardize the inputs and the SWI.                                                               |
| `figures/`                                 | Predicted and observed maps of random training and validation months, every `log_figures_every_n_epochs` epochs.                            |
| `lightning_logs/`                          | TensorBoard logs of the losses, RMSE and SMAPE: `uv run tensorboard --logdir <run directory>`.                                              |

Keep a checkpoint in the same directory as `train_config.yaml` and `train_dataset_statistics.npz`:
the evaluation and the inference need all three. At the end of the training, the model is also
scored on the test months.

Hydra writes its own log and the resolved config to `outputs/<date>/<time>/` in the launch
directory, for every script.

## Evaluation

The evaluation generates ensembles of trajectories over the validation and test periods of a run,
and scores them against the observed SWI:

```bash
uv run python -m swigan.evaluate model.checkpoint_path=/path/to/run/checkpoints/last.ckpt
```

It rebuilds the periods from the train config next to the checkpoint. If the dataset has moved since
the training, give its new path with `dataset.filepath=...`. The script checks that it's the dataset
the model was trained on.

It evaluates two modes, with `evaluation.num_trajectories` noise vectors (100 by default):

- **one-step:** each month is predicted from the observed SWI of the previous months. This measures
  the skill one month ahead.
- **rollout:** each trajectory starts from the observed months at the start of the period, then
  feeds on its own predictions, as in inference. This measures the behaviour over a long horizon.

The first `input_steps` months of each period only serve as inputs. The settings are in
[config/evaluate_swigan.yaml](config/evaluate_swigan.yaml). The outputs go to
`evaluation.output_directory` (`evaluation/` by default):

| Output          | Content                                                                                                                                                                                                                                                        |
| --------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `summary.csv`   | One row per period and mode: the RMSE (in SWI units) and the SMAPE (in %) over the mask, the ensemble variance and standard deviation, and the width and coverage of the prediction interval (5 % to 95 % by default), next to its nominal coverage.           |
| `per_month.csv` | The same metrics for each predicted month, with the observed domain-mean SWI and the quantiles of the predicted one.                                                                                                                                           |
| `figures/`      | The metrics per month; fan charts of the domain-mean SWI, with the ensemble variance and the interval width of each month; maps of the ensemble variance; and the rollout trajectories at one pixel (`figures.pixel`, random by default) over the test period. |

The notebook [notebooks/shap_analysis.ipynb](notebooks/shap_analysis.ipynb) explains the predictions
of a trained model with SHAP. It needs the `dev` extra.

## Inference

The inference generates SWI trajectories from a starting date, e.g. under a climate projection:

```bash
uv run python -m swigan.inference \
    model.checkpoint_path=/path/to/run/checkpoints/last.ckpt \
    dataset.filepath=/path/to/inference_dataset.parquet \
    dataset.starting_year=2025 dataset.starting_month=1 \
    model.num_trajectories=1000
```

The weights of the trained models which can be used for inference are available in the `train_data_and_model_swigan` folder of the repository (https://doi.org/10.5281/zenodo.25695410). This folder also contains the training dataset. The inference datasets for scenarios RCP 4.5 and RCP 8.5 are found in the folder `analysis_data_swigan/raw/swi` of the same repository. 

The settings are in [config/inference_swigan.yaml](config/inference_swigan.yaml). The input file has
the format of the training dataset. The input columns, the target column and the number of input
steps are read from the train config next to the checkpoint. The file must hold:

- **before the starting month:** at least `input_steps` months of observed SWI. The last ones are
  the starting point of every trajectory.
- **from the starting month on:** the climate variables of every month to predict. The target column
  must exist, but its values are ignored and can be empty.

`model.num_trajectories_per_batch` sets how many trajectories run at once: lower it if memory runs
short. `model.noise_std` scales the noise vectors.

The output is a NumPy file, `<model.saving_path>.npy`. It holds an array of shape
`(num_trajectories, num_months, 1, height, width)`:

- one map per month, from the starting month to the last month of the file, in chronological order;
- values in SWI units, and 0 outside the mask;
- type `float16` by default (`model.dtype`).

For example:

```python
import numpy as np

trajectories = np.load("testing_inference.npy")[:, :, 0]  # (num_trajectories, num_months, height, width)
median_maps = np.median(trajectories, axis=0)
```

## Analysis
The analysis part of the study primarily focuses on using the SWI maps generated by SwiGAN to assess the model's performance and estimate the future costs of soil subsidence in the Grand Est region of France.

To reproduce this analysis, follow these three steps:

1. Download the contents of the `analysis_data_swigan` folder from the online repository (https://doi.org/10.5281/zenodo.25695410) and copy them into the `data` folder of this repository. The resulting `data` folder should contain two subfolders, namely `raw` and `processed`.
2. Run the `houses_extract.ipynb` notebook to perform the necessary data processing, extraction, and calculations to determine the number of residential buildings per pixel and per municipality (commune).
3. Run the `forecasts_analysis.ipynb` notebook to analyze the results generated by the SwiGAN model and estimate the future costs of soil subsidence in the Grand Est region of France.

## Repository layout

```text
config/                          Hydra configs of the training, the evaluation and the inference
notebooks/              
├── shap_analysis.ipynb          SHAP analysis of a trained model
├── houses_extract.ipynb         Extraction of information on residential buildings
├── forecasts_analysis.ipynb     Analysis of SwiGAN results and forecasting of furture costs of soil subsidence
swigan/
├── train.py                     training script
├── evaluate.py                  evaluation script
├── inference.py                 inference script
├── engines/                     Lightning module: the losses and the training steps
├── models/                      the U-Net generator and the critics
├── datasets/                    the dataset and the chronological split
└── utils/                       preprocessing, metrics, trajectories, figures and training callbacks
```

## Contributing

To set up the environment and the git hooks:

```bash
uv sync --extra dev
uv run pre-commit install
```

1. Create a branch from `main`, with one topic per branch.
2. Write the commit messages as [Conventional Commits](https://www.conventionalcommits.org/), e.g.
   `fix: ...`, `feat: ...` or `docs: ...`. A commit-msg hook checks them.
3. Before each commit, the hooks run ruff (lint, Google-style docstrings, lines of at most 100
   characters), ruff-format, mypy and prettier. To run them on the whole repository:
   `uv run pre-commit run --all-files`.
4. Run the tests with `uv run pytest`, and add tests for the code you change. They're in `tests/`,
   which follows the layout of the package. `uv run pytest --cov=swigan` also reports the coverage.
5. Open a pull request against `main`. Describe the change and how you checked it, e.g. with a short
   training run or the evaluation of a checkpoint.

## Citation

If you use this code, please cite the paper:

```bibtex
@misc{heranval2026swigan,
  title         = {A Wasserstein GAN-based climate scenario generator for risk management and insurance: the case of soil subsidence},
  author        = {Heranval, Antoine and Lopez, Olivier and Ngatcha, Didier and Nkameni, Daniel},
  year          = {2026},
  eprint        = {2605.06678},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  doi           = {10.48550/arXiv.2605.06678},
  url           = {https://arxiv.org/abs/2605.06678}
}
```
