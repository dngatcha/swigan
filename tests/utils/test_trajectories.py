"""Tests of the trajectories generated with a model."""

import torch
from lightning import LightningModule
from torch.utils.data import DataLoader

from swigan.utils.trajectories import compute_one_step_trajectories, compute_rollout_trajectories

NUM_FEATURES, HEIGHT, WIDTH = 2, 3, 4


class RecordingModel(LightningModule):
    """Predict the latest SWI map plus the first feature, the month and the noise."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, torch.Tensor]] = []

    def forward(
        self,
        input_maps: torch.Tensor,
        timestamps: torch.Tensor,
        mask: torch.Tensor,
        noise_vector: torch.Tensor,
    ) -> torch.Tensor:
        self.calls.append(
            {"input_maps": input_maps, "timestamps": timestamps, "mask": mask, "z": noise_vector}
        )
        increment = (
            input_maps[:, :1] + timestamps[:, None, None, None] + noise_vector[:, :1, None, None]
        )
        return (input_maps[:, -1:] + increment) * mask


def _mask() -> torch.Tensor:
    mask = torch.ones(1, HEIGHT, WIDTH)
    mask[0, 0, 0] = 0.0
    return mask


def test_rollout_feeds_on_its_own_predictions() -> None:
    model = RecordingModel()
    feature_maps = torch.randn(3, NUM_FEATURES, HEIGHT, WIDTH)
    feature_maps[:, 0] = torch.tensor([1.0, 2.0, 3.0])[:, None, None]
    starting_maps = torch.randn(2, HEIGHT, WIDTH)
    timestamps = torch.tensor([10, 11, 0])
    mask = _mask()
    z = torch.randn(4, 5)

    trajectories = compute_rollout_trajectories(
        model, feature_maps, starting_maps, timestamps, mask, z
    )

    assert trajectories.shape == (4, 3, 1, HEIGHT, WIDTH)
    increments = torch.tensor([1.0, 2.0, 3.0]) + timestamps + z[:, :1]
    expected = (starting_maps[-1] + increments.cumsum(dim=1)[..., None, None]) * mask
    torch.testing.assert_close(torch.from_numpy(trajectories[:, :, 0]), expected)

    outputs = torch.from_numpy(trajectories[:, :, 0])
    expected_windows = [
        starting_maps.expand(4, -1, -1, -1),
        torch.stack([starting_maps[1].expand(4, -1, -1), outputs[:, 0]], dim=1),
        outputs[:, :2],
    ]
    assert len(model.calls) == 3
    for month, (call, window) in enumerate(zip(model.calls, expected_windows, strict=True)):
        torch.testing.assert_close(
            call["input_maps"][:, :NUM_FEATURES], feature_maps[month].expand(4, -1, -1, -1)
        )
        torch.testing.assert_close(call["input_maps"][:, NUM_FEATURES:], window)
        torch.testing.assert_close(call["timestamps"], timestamps[month].expand(4))
        torch.testing.assert_close(call["mask"], mask[None])
        torch.testing.assert_close(call["z"], z)


def test_one_step_predicts_every_sample_once_per_noise_vector() -> None:
    model = RecordingModel()
    mask = _mask()
    samples = [
        {
            "input_maps": torch.randn(NUM_FEATURES + 2, HEIGHT, WIDTH),
            "timestamps": torch.tensor(month),
            "mask": mask,
        }
        for month in range(5)
    ]
    z = torch.randn(3, 5)

    trajectories = compute_one_step_trajectories(model, DataLoader(samples, batch_size=2), z)

    assert trajectories.shape == (3, 5, HEIGHT, WIDTH)
    input_maps = torch.stack([sample["input_maps"] for sample in samples])
    increments = input_maps[:, 0] + torch.arange(5)[:, None, None] + z[:, :1, None, None]
    expected = (input_maps[:, -1] + increments) * mask
    torch.testing.assert_close(torch.from_numpy(trajectories), expected)
    assert len(model.calls) == 3 * 3
    for idx, call in enumerate(model.calls):
        torch.testing.assert_close(call["z"], z[idx // 3].expand(len(call["z"]), -1))
