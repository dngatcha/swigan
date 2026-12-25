"""Tests of the files saved next to a checkpoint by the training."""

from pathlib import Path

import pytest

from swigan.train import (
    TRAIN_CONFIG_FILENAME,
    TRAIN_DATASET_STATISTICS_FILENAME,
    find_training_files,
)

TRAINING_FILES = [TRAIN_CONFIG_FILENAME, TRAIN_DATASET_STATISTICS_FILENAME]


def test_find_training_files_next_to_the_checkpoint(tmp_path: Path) -> None:
    for name in ["model.ckpt", *TRAINING_FILES]:
        (tmp_path / name).touch()

    assert find_training_files(tmp_path / "model.ckpt") == (
        tmp_path / TRAIN_CONFIG_FILENAME,
        tmp_path / TRAIN_DATASET_STATISTICS_FILENAME,
    )


def test_find_training_files_requires_the_checkpoint(tmp_path: Path) -> None:
    for name in TRAINING_FILES:
        (tmp_path / name).touch()

    with pytest.raises(FileNotFoundError, match="No checkpoint found"):
        find_training_files(tmp_path / "model.ckpt")


@pytest.mark.parametrize(
    "missing", [[TRAIN_CONFIG_FILENAME], [TRAIN_DATASET_STATISTICS_FILENAME], TRAINING_FILES]
)
def test_find_training_files_names_the_missing_files(tmp_path: Path, missing: list[str]) -> None:
    for name in ["model.ckpt", *TRAINING_FILES]:
        if name not in missing:
            (tmp_path / name).touch()

    with pytest.raises(FileNotFoundError, match="must be in the same directory") as error:
        find_training_files(tmp_path / "model.ckpt")

    for name in TRAINING_FILES:
        assert (name in str(error.value)) == (name in missing)
