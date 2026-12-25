"""Tests of the SWIGAN Lightning module."""

from collections.abc import Callable

import numpy as np
import pytest
import torch
from lightning import Trainer
from torch import nn
from torch.utils.data import DataLoader

from swigan.engines.swigan import SWIGAN
from swigan.utils import metrics

MakeModel = Callable[..., SWIGAN]
MakeBatch = Callable[..., dict[str, torch.Tensor]]


def _forward(model: SWIGAN, batch: dict[str, torch.Tensor], z: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        return model(batch["input_maps"], batch["timestamps"], batch["mask"], z)


def test_forward_output_is_masked(make_model: MakeModel, make_batch: MakeBatch) -> None:
    model = make_model().eval()
    batch = make_batch(model)

    outputs = _forward(model, batch, torch.randn(4, model.hparams.z_dim))

    assert outputs.shape == (4, 1, 37, 44)
    assert (outputs[batch["mask"] == 0] == 0).all()
    assert (outputs[batch["mask"] == 1] != 0).any()


def test_forward_is_reproducible_with_a_seed(make_model: MakeModel, make_batch: MakeBatch) -> None:
    model = make_model().eval()
    batch = make_batch(model)
    z = torch.randn(4, model.hparams.z_dim)

    torch.manual_seed(1)
    first = _forward(model, batch, z)
    torch.manual_seed(1)
    second = _forward(model, batch, z)

    torch.testing.assert_close(first, second)


def test_forward_depends_on_the_noise_vector(make_model: MakeModel, make_batch: MakeBatch) -> None:
    model = make_model().eval()
    batch = make_batch(model)

    torch.manual_seed(1)
    first = _forward(model, batch, torch.zeros(4, model.hparams.z_dim))
    torch.manual_seed(1)
    second = _forward(model, batch, torch.ones(4, model.hparams.z_dim))

    assert not torch.allclose(first, second)


def test_forward_draws_a_noise_vector_when_none_is_given(
    make_model: MakeModel, make_batch: MakeBatch
) -> None:
    model = make_model().eval()
    batch = make_batch(model)

    with torch.no_grad():
        outputs = model(batch["input_maps"], batch["timestamps"], batch["mask"])

    assert outputs.shape == (4, 1, 37, 44)


@pytest.mark.parametrize(
    ("loss_fn", "loss_type"),
    [("l1", nn.L1Loss), ("mse", nn.MSELoss), (nn.SmoothL1Loss, nn.SmoothL1Loss)],
)
def test_pixel_loss_choice(
    make_model: MakeModel, loss_fn: str | type[nn.Module], loss_type: type[nn.Module]
) -> None:
    assert type(make_model(loss_fn=loss_fn).loss_fn) is loss_type


def test_unknown_pixel_loss_is_rejected(make_model: MakeModel) -> None:
    with pytest.raises(NotImplementedError, match="Unknown loss function"):
        make_model(loss_fn="huber")


@pytest.mark.parametrize("critic_type", ["patch", "frame"])
def test_gradient_penalty_is_a_non_negative_scalar(
    make_model: MakeModel, make_batch: MakeBatch, critic_type: str
) -> None:
    model = make_model()
    batch = make_batch(model)

    penalty = model.gradient_penalty(
        batch["target_maps"],
        torch.randn_like(batch["target_maps"]),
        critic_type=critic_type,
        alpha=torch.rand(4, 1, 1, 1),
    )

    assert penalty.ndim == 0
    assert penalty >= 0
    assert penalty.requires_grad


def test_gradient_penalty_rejects_an_unknown_critic(
    make_model: MakeModel, make_batch: MakeBatch
) -> None:
    model = make_model()
    maps = make_batch(model)["target_maps"]

    with pytest.raises(RuntimeError, match="Unknown critic type"):
        model.gradient_penalty(maps, maps, critic_type="global", alpha=torch.rand(4, 1, 1, 1))


@pytest.mark.parametrize("training", [True, False])
def test_steps_return_finite_losses(
    make_model: MakeModel, make_batch: MakeBatch, training: bool
) -> None:
    model = make_model().train(training)
    batch = make_batch(model)
    z = torch.randn(4, model.hparams.z_dim)

    generator_outputs = model.generator_step(batch, z)
    critic_outputs = model.critic_step(batch, z)

    assert set(generator_outputs) == {
        "loss_generator",
        "pixel_distance_loss",
        "smape",
        "rmse",
        "feature_loss",
    }
    assert set(critic_outputs) == {
        "total_loss_critic",
        "loss_patch_critic",
        "loss_frame_critic",
        "gradient_penalty",
    }
    for value in [*generator_outputs.values(), *critic_outputs.values()]:
        assert value.ndim == 0
        assert torch.isfinite(value)
    assert (critic_outputs["gradient_penalty"] > 0) == training


def test_training_metrics_match_the_evaluation_metrics(
    make_model: MakeModel, make_batch: MakeBatch
) -> None:
    model = make_model()
    batch = make_batch(model)
    y_true, mask = batch["target_maps"], batch["mask"]
    y_pred = torch.randn_like(y_true) * mask

    def to_swi(maps: torch.Tensor) -> np.ndarray:
        return maps.numpy() * 0.3 + 0.6

    expected_rmse = metrics.compute_rmse(to_swi(y_true), to_swi(y_pred), mask.numpy()).mean()
    expected_smape = metrics.compute_smape(to_swi(y_true), to_swi(y_pred), mask.numpy()).mean()
    np.testing.assert_allclose(model._compute_rmse(y_true, y_pred, mask), expected_rmse, rtol=1e-5)
    np.testing.assert_allclose(
        model._compute_smape(y_true, y_pred, mask), expected_smape, rtol=1e-5
    )


def test_optimizers_split_the_generator_and_the_critics(make_model: MakeModel) -> None:
    model = make_model(lr=3e-4, max_epochs=7, min_lr=1e-6)

    (optimizer_generator, optimizer_critic), schedulers = model.configure_optimizers()

    def parameter_ids(optimizer: torch.optim.Optimizer) -> set[int]:
        return {id(p) for group in optimizer.param_groups for p in group["params"]}

    critics = [model.base_critic, model.patch_critic, model.frame_critic]
    generator_parameters = [*model.generator.parameters(), model.timestamps_embedding.weight]
    assert parameter_ids(optimizer_generator) == {id(p) for p in generator_parameters}
    assert parameter_ids(optimizer_critic) == {
        id(p) for critic in critics for p in critic.parameters()
    }
    for optimizer, scheduler in zip(
        [optimizer_generator, optimizer_critic], schedulers, strict=True
    ):
        assert optimizer.param_groups[0]["lr"] == 3e-4
        assert optimizer.param_groups[0]["betas"] == (0.5, 0.999)
        assert isinstance(scheduler, torch.optim.lr_scheduler.CosineAnnealingLR)
        assert (scheduler.T_max, scheduler.eta_min) == (7, 1e-6)


@pytest.mark.filterwarnings("ignore:The '.*_dataloader' does not have many workers")
def test_training_step_updates_the_generator_and_the_critics(
    make_model: MakeModel, make_batch: MakeBatch
) -> None:
    model = make_model()
    batches = [make_batch(model) for _ in range(2)]
    samples = [
        {key: values[idx] for key, values in batch.items()} for batch in batches for idx in range(4)
    ]
    before = {name: p.detach().clone() for name, p in model.named_parameters()}

    trainer = Trainer(
        fast_dev_run=1,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, DataLoader(samples[:4], batch_size=4), DataLoader(samples[4:], batch_size=4))

    changed = {name for name, p in model.named_parameters() if not torch.equal(p, before[name])}
    for prefix in [
        "generator.",
        "timestamps_embedding.",
        "base_critic.",
        "patch_critic.",
        "frame_critic.",
    ]:
        assert any(name.startswith(prefix) for name in changed), prefix
    assert all(torch.isfinite(p).all() for p in model.parameters())
    for scheduler in model.lr_schedulers():
        assert scheduler.last_epoch == 1
