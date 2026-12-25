"""End-to-end tests of the training, evaluation and inference scripts."""

import calendar
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from swigan import evaluate, inference, train
from swigan.engines.swigan import SWIGAN
from swigan.evaluate import load_model_and_datasets
from swigan.models.utils import ModelFlavour
from swigan.utils.trajectories import compute_rollout_trajectories

pytestmark = [
    pytest.mark.slow,
    pytest.mark.filterwarnings("ignore:The '.*_dataloader' does not have many workers"),
    # The training saves its config and statistics in the checkpoint directory first.
    pytest.mark.filterwarnings("ignore:Checkpoint directory .* exists and is not empty"),
]

REPOSITORY = Path(__file__).parents[1]
SAVED_MODEL_DIR = REPOSITORY / "saved_model"
MAP_DIMS = (37, 44)
# 36 months split into 18 training, 4 validation and 14 test months: with 2 input steps,
# the test samples are the 12 months of 2002.
YEARS = (2000, 2001, 2002)
NUM_FEATURES = 2

MakeDataframe = Callable[..., pd.DataFrame]


def _compose(config_name: str, overrides: list[str]) -> DictConfig:
    with initialize_config_dir(config_dir=str(REPOSITORY / "config"), version_base="1.3"):
        return compose(config_name, overrides=overrides)


def _train(dataset_path: Path, save_directory: Path, *overrides: str) -> Path:
    train.main(
        _compose(
            "train_swigan",
            [
                f"dataset.filepath='{dataset_path}'",
                "dataset.input_columns=[tas,pr]",
                "dataset.target_column=swi",
                "train.train_ratio=0.5",
                "train.val_ratio=0.12",
                "train.batch_size=16",
                "train.input_steps=2",
                "train.num_epochs=1",
                "train.noise_dim=8",
                "train.model_flavour=small",
                "train.num_critic_iterations_per_epoch=1",
                "train.num_workers=0",
                f"logging.save_directory='{save_directory}'",
                "logging.save_checkpoint_every_n_epoch=1",
                "logging.log_figures_every_n_epochs=1",
                "logging.num_months_per_plots=2",
                *overrides,
            ],
        )
    )
    (checkpoint,) = save_directory.glob("*/checkpoints/last.ckpt")
    return checkpoint


def _load(checkpoint: Path) -> SWIGAN:
    return SWIGAN.load_from_checkpoint(checkpoint, loss_fn="l1")


def _infer(checkpoint: Path, dataset_path: Path, saving_path: Path, *overrides: str) -> np.ndarray:
    inference.main(
        _compose(
            "inference_swigan",
            [
                f"dataset.filepath='{dataset_path}'",
                "dataset.starting_year=2002",
                "dataset.starting_month=1",
                f"model.checkpoint_path='{checkpoint}'",
                f"model.saving_path='{saving_path}'",
                "model.num_trajectories=4",
                "model.num_trajectories_per_batch=2",
                *overrides,
            ],
        )
    )
    return np.load(saving_path.with_suffix(".npy"))


@pytest.fixture(scope="module")
def dataset_path(make_dataframe: MakeDataframe, tmp_path_factory: pytest.TempPathFactory) -> Path:
    region = np.ones(MAP_DIMS, dtype=bool)
    region[:5, :6] = False
    path = tmp_path_factory.mktemp("data") / "dataset.parquet"
    make_dataframe(region, years=YEARS).to_parquet(path)
    return path


@pytest.fixture(scope="module")
def checkpoint(dataset_path: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    return _train(dataset_path, tmp_path_factory.mktemp("training"))


def test_training_saves_the_checkpoints_and_the_training_files(
    checkpoint: Path, dataset_path: Path
) -> None:
    checkpoint_directory = checkpoint.parent
    assert len(list(checkpoint_directory.glob("epoch=0-step=*.ckpt"))) == 1
    train_cfg = OmegaConf.load(checkpoint_directory / train.TRAIN_CONFIG_FILENAME)
    assert train_cfg["dataset"]["filepath"] == str(dataset_path)
    assert train_cfg["train"]["model_flavour"] == "small"
    statistics = np.load(checkpoint_directory / train.TRAIN_DATASET_STATISTICS_FILENAME)
    assert sorted(statistics.keys()) == ["feats_mean", "feats_std", "targets_mean", "targets_std"]
    assert statistics["feats_mean"].shape == (1, NUM_FEATURES, 1, 1)
    figures = sorted(path.name for path in (checkpoint_directory.parent / "figures").iterdir())
    assert figures == ["Train_predictions_epoch0000.png", "Validation_predictions_epoch0000.png"]

    model = _load(checkpoint)
    assert model.hparams.input_channels == NUM_FEATURES + 2
    assert list(model.hparams.input_map_dims) == list(MAP_DIMS)
    assert model.hparams.encoder_channels == ModelFlavour.Small.encoder_channels


def test_training_resumes_from_a_checkpoint(
    checkpoint: Path, dataset_path: Path, tmp_path: Path
) -> None:
    resumed = _train(dataset_path, tmp_path, f"train.checkpoint_path='{checkpoint}'")

    before = dict(_load(checkpoint).named_parameters())
    after = dict(_load(resumed).named_parameters())
    assert before.keys() == after.keys()
    assert any(not torch.equal(after[name], before[name]) for name in before)
    for name, parameter in after.items():
        torch.testing.assert_close(parameter, before[name], atol=1e-3, rtol=0, msg=name)


def test_evaluation_writes_the_metrics_and_the_figures(checkpoint: Path, tmp_path: Path) -> None:
    evaluate.main(
        _compose(
            "evaluate_swigan",
            [
                f"model.checkpoint_path='{checkpoint}'",
                "evaluation.num_trajectories=4",
                "evaluation.batch_size=2",
                f"evaluation.output_directory='{tmp_path}'",
            ],
        )
    )

    summary = pd.read_csv(tmp_path / "summary.csv")
    expected_rows = [
        (split, mode) for split in ["validation", "test"] for mode in ["one-step", "rollout"]
    ]
    assert list(zip(summary["split"], summary["mode"], strict=True)) == expected_rows
    assert np.isfinite(summary.drop(columns=["split", "mode"]).to_numpy()).all()
    per_month = pd.read_csv(tmp_path / "per_month.csv")
    sizes = per_month.groupby(["split", "mode"], sort=False).size()
    assert sizes.to_dict() == {
        ("validation", "one-step"): 2,
        ("validation", "rollout"): 2,
        ("test", "one-step"): 12,
        ("test", "rollout"): 12,
    }
    test_months = per_month[(per_month["split"] == "test") & (per_month["mode"] == "rollout")]
    assert list(test_months["month"]) == list(calendar.month_name[1:])
    assert sorted(path.name for path in (tmp_path / "figures").iterdir()) == [
        "ensemble_spread_one-step.png",
        "ensemble_spread_rollout.png",
        "ensemble_variance_maps_one-step.png",
        "ensemble_variance_maps_rollout.png",
        "metrics_per_month.png",
        "pixel_rollout_test.png",
    ]


def test_evaluation_rejects_another_dataset(
    checkpoint: Path, make_dataframe: MakeDataframe, tmp_path: Path
) -> None:
    region = np.ones(MAP_DIMS, dtype=bool)
    other_dataset = tmp_path / "other.parquet"
    make_dataframe(region, years=YEARS, seed=1).to_parquet(other_dataset)

    with pytest.raises(ValueError, match="isn't the dataset the model was trained on"):
        load_model_and_datasets(checkpoint, str(other_dataset), "cpu")


def test_inference_prepares_the_inputs_like_the_evaluation(
    checkpoint: Path, dataset_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []

    def recording_rollout(**kwargs: Any) -> np.ndarray:
        outputs = compute_rollout_trajectories(**kwargs)
        calls.append({**kwargs, "outputs": outputs})
        return outputs

    monkeypatch.setattr(inference, "compute_rollout_trajectories", recording_rollout)

    trajectories = _infer(checkpoint, dataset_path, tmp_path / "trajectories")

    _, splits, statistics, mask = load_model_and_datasets(checkpoint, None, "cpu")
    test_dataset = splits["test"]
    samples = [test_dataset[idx] for idx in range(len(test_dataset))]
    assert len(calls) == 2
    for call in calls:
        torch.testing.assert_close(
            call["feature_maps"],
            torch.stack([sample["input_maps"][:NUM_FEATURES] for sample in samples]),
        )
        torch.testing.assert_close(
            call["starting_target_maps"], samples[0]["input_maps"][NUM_FEATURES:]
        )
        torch.testing.assert_close(
            call["timestamps"], torch.stack([sample["timestamps"] for sample in samples])
        )
        torch.testing.assert_close(call["mask"], test_dataset.mask)
        assert call["z"].shape == (2, 8)

    assert trajectories.shape == (4, 12, 1, *MAP_DIMS)
    assert trajectories.dtype == np.float16
    rollout = np.concatenate([call["outputs"] for call in calls])
    expected = (rollout * statistics["targets_std"] + statistics["targets_mean"]) * mask
    np.testing.assert_allclose(trajectories, expected, rtol=1e-3, atol=1e-3)
    assert (trajectories[..., ~mask] == 0).all()


@pytest.mark.xfail(
    raises=ValueError,
    strict=True,
    reason="The rasters' mask is read from December 2002, which the months before July lack.",
)
def test_inference_starts_at_any_month(
    checkpoint: Path, dataset_path: Path, tmp_path: Path
) -> None:
    trajectories = _infer(
        checkpoint, dataset_path, tmp_path / "trajectories", "dataset.starting_month=7"
    )

    assert trajectories.shape == (4, 6, 1, *MAP_DIMS)


@pytest.mark.xfail(
    raises=ValueError,
    strict=True,
    reason="The rows are split at the starting date by position, which needs rows sorted by date.",
)
def test_inference_does_not_depend_on_the_order_of_the_rows(
    checkpoint: Path, make_dataframe: MakeDataframe, tmp_path: Path
) -> None:
    shuffled = make_dataframe(np.ones(MAP_DIMS, dtype=bool), years=YEARS)
    by_date = shuffled.sort_values(["year", "month", "y", "x"], ignore_index=True)
    trajectories = []
    for name, dataframe in [("by_date", by_date), ("shuffled", shuffled)]:
        dataframe.to_parquet(tmp_path / f"{name}.parquet")
        torch.manual_seed(0)
        trajectories.append(
            _infer(
                checkpoint,
                tmp_path / f"{name}.parquet",
                tmp_path / name,
                "dataset.fill_missing_pixels=false",
            )
        )

    np.testing.assert_array_equal(trajectories[0], trajectories[1])


@pytest.mark.skipif(
    not (SAVED_MODEL_DIR / "swigan_15M_params.ckpt").is_file()
    or not (SAVED_MODEL_DIR / "data_train.parquet").is_file(),
    reason="No saved model and dataset in saved_model/.",
)
def test_saved_model_keeps_its_scores_on_the_real_data(tmp_path: Path) -> None:
    evaluate.main(
        _compose(
            "evaluate_swigan",
            [
                f"model.checkpoint_path='{SAVED_MODEL_DIR / 'swigan_15M_params.ckpt'}'",
                f"dataset.filepath='{SAVED_MODEL_DIR / 'data_train.parquet'}'",
                "evaluation.num_trajectories=4",
                "evaluation.batch_size=4",
                f"evaluation.output_directory='{tmp_path}'",
                "figures.save=false",
            ],
        )
    )

    summary = pd.read_csv(tmp_path / "summary.csv")
    rmse = summary.set_index(["split", "mode"])["rmse_mean"]
    # About 10 % above the scores of the checkpoint: 0.11 one step ahead, 0.14 in rollout.
    assert (rmse.xs("one-step", level="mode") < 0.125).all()
    assert (rmse.xs("rollout", level="mode") < 0.155).all()
