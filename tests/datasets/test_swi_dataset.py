"""Tests of the dataset and of the train, validation and test split."""

import numpy as np
import pytest

from swigan.datasets.swi_dataset import SWIDataset, build_train_val_test_datasets

NUM_MONTHS, NUM_FEATURES, HEIGHT, WIDTH = 40, 3, 5, 6
NUM_INPUT_STEPS = 4
TRAIN_RATIO, VAL_RATIO = 0.5, 0.25
TRAIN_MONTHS, VAL_MONTHS = 20, 10

Rasters = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


@pytest.fixture
def rasters() -> Rasters:
    rng = np.random.default_rng(0)
    feature_maps = rng.normal(5.0, 2.0, size=(NUM_MONTHS, NUM_FEATURES, HEIGHT, WIDTH))
    target_maps = rng.uniform(size=(NUM_MONTHS, 1, HEIGHT, WIDTH))
    mask = np.ones((1, HEIGHT, WIDTH), dtype=np.float32)
    mask[0, 0, :2] = 0.0
    feature_maps[:, :, 0, :2] = target_maps[:, :, 0, :2] = 1_000.0
    timestamps = (np.arange(NUM_MONTHS) % 12)[:, None]
    return (
        feature_maps.astype(np.float32),
        target_maps.astype(np.float32),
        timestamps.astype(np.float32),
        mask,
    )


def _build(
    rasters: Rasters, train_ratio: float = TRAIN_RATIO, val_ratio: float = VAL_RATIO
) -> tuple[dict[str, SWIDataset], dict[str, np.ndarray]]:
    feature_maps, target_maps, timestamps, mask = rasters
    return build_train_val_test_datasets(
        input_maps=feature_maps,
        target_maps=target_maps,
        timesteps=timestamps,
        mask=mask,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        num_input_steps=NUM_INPUT_STEPS,
    )


def test_sample_holds_the_features_and_the_previous_targets(rasters: Rasters) -> None:
    feature_maps, target_maps, timestamps, mask = rasters
    dataset = SWIDataset(
        maps_feats=feature_maps,
        target_maps=target_maps,
        mask=mask,
        timestamps=timestamps,
        num_input_steps=NUM_INPUT_STEPS,
    )
    month = 3 + NUM_INPUT_STEPS

    sample = dataset[3]

    assert len(dataset) == NUM_MONTHS - NUM_INPUT_STEPS
    expected_inputs = np.concatenate(
        [feature_maps[month], target_maps[month - NUM_INPUT_STEPS : month, 0]]
    )
    np.testing.assert_allclose(sample["input_maps"].numpy(), expected_inputs * mask)
    np.testing.assert_allclose(sample["target_maps"].numpy(), target_maps[month] * mask)
    assert sample["timestamps"].item() == month % 12
    np.testing.assert_array_equal(sample["mask"].numpy(), mask)


def test_split_is_chronological(rasters: Rasters) -> None:
    _, target_maps, _, mask = rasters

    splits, statistics = _build(rasters)

    test_months = NUM_MONTHS - TRAIN_MONTHS - VAL_MONTHS
    assert {name: len(dataset) for name, dataset in splits.items()} == {
        "train": TRAIN_MONTHS - NUM_INPUT_STEPS,
        "val": VAL_MONTHS - NUM_INPUT_STEPS,
        "test": test_months - NUM_INPUT_STEPS,
    }
    mean, std = statistics["targets_mean"][0], statistics["targets_std"][0]
    for name, first_start in [
        ("train", 0),
        ("val", TRAIN_MONTHS),
        ("test", TRAIN_MONTHS + VAL_MONTHS),
    ]:
        first_month = first_start + NUM_INPUT_STEPS
        sample = splits[name][0]
        expected = np.where(mask, (target_maps[first_month] - mean) / std, 0.0)
        np.testing.assert_allclose(sample["target_maps"].numpy(), expected, rtol=1e-5, atol=1e-6)
        assert sample["timestamps"].item() == first_month % 12


def test_statistics_come_from_the_training_months_inside_the_mask(rasters: Rasters) -> None:
    feature_maps, target_maps, _, mask = rasters

    _, statistics = _build(rasters)

    inside = mask[0].astype(bool)
    train_features = feature_maps[:TRAIN_MONTHS][:, :, inside]
    train_targets = target_maps[:TRAIN_MONTHS, 0][:, inside]
    np.testing.assert_allclose(
        statistics["feats_mean"].squeeze(), train_features.mean(axis=(0, 2)), rtol=1e-5
    )
    np.testing.assert_allclose(
        statistics["feats_std"].squeeze(), train_features.std(axis=(0, 2)), rtol=1e-5
    )
    np.testing.assert_allclose(
        statistics["targets_mean"].squeeze(), train_targets.mean(), rtol=1e-5
    )
    np.testing.assert_allclose(statistics["targets_std"].squeeze(), train_targets.std(), rtol=1e-5)


def test_maps_are_zero_outside_the_mask(rasters: Rasters) -> None:
    outside = ~rasters[3][0].astype(bool)

    splits, _ = _build(rasters)

    for dataset in splits.values():
        for idx in range(len(dataset)):
            sample = dataset[idx]
            assert (sample["input_maps"].numpy()[:, outside] == 0.0).all()
            assert (sample["target_maps"].numpy()[:, outside] == 0.0).all()


def test_split_accepts_ratios_summing_to_one(rasters: Rasters) -> None:
    splits, _ = _build(rasters, train_ratio=0.75, val_ratio=0.25)

    assert len(splits["test"]) == 0


def test_split_rejects_ratios_above_one(rasters: Rasters) -> None:
    with pytest.raises(ValueError, match=r"train_ratio \+ val_ratio <= 1\.0"):
        _build(rasters, train_ratio=0.8, val_ratio=0.3)
