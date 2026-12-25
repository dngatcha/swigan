"""Tests of the generator, the critics and their building blocks."""

from collections.abc import Callable

import pytest
import torch
from torch import nn

from swigan.models.base_conv_blocks import single_conv_block, single_discriminator_conv_block
from swigan.models.diff_augment import DiffAugment, rand_cutout, rand_translation
from swigan.models.discriminator.base_discriminator import BaseDiscriminator
from swigan.models.discriminator.frame_discriminator import FrameDiscriminator
from swigan.models.discriminator.minibatch_discrimination import MiniBatchDiscrimination
from swigan.models.discriminator.patch_gan_discriminator import PatchGANDiscriminator
from swigan.models.generator.unet_generator import UNetGenerator
from swigan.models.scse import SCSEModule
from swigan.models.utils import ModelFlavour, glorot_init

BATCH_SIZE = 2
PADDED_DIMS = (48, 48)
MAP_DIMS = (37, 44)


@pytest.mark.parametrize("flavour", list(ModelFlavour))
@pytest.mark.parametrize("apply_center_block", [True, False])
def test_generator_shapes(flavour: ModelFlavour, apply_center_block: bool) -> None:
    generator = UNetGenerator(
        input_dim=7,
        output_dim=1,
        noise_dim=8,
        encoder_channels=flavour.encoder_channels,
        decoder_channels=flavour.decoder_channels,
        dropout=0.0,
        apply_center_block=apply_center_block,
    ).eval()
    inputs = torch.randn(BATCH_SIZE, 7, *PADDED_DIMS)

    with torch.no_grad():
        features = generator.encoder(inputs)
        outputs = generator(inputs, torch.randn(BATCH_SIZE, 8))

    sizes = [48, 24, 12, 6, 3, 1]
    expected = [
        (BATCH_SIZE, channels, size, size)
        for channels, size in zip(
            [*flavour.encoder_channels, flavour.encoder_channels[-1]], sizes, strict=True
        )
    ]
    assert [tuple(feature.shape) for feature in features] == expected
    assert outputs.shape == (BATCH_SIZE, 1, *PADDED_DIMS)


def test_critics_shapes() -> None:
    base_critic = BaseDiscriminator(
        input_channels=1, output_channels=[32, 64, 128], mbd_output_channels=64
    )
    maps = torch.randn(BATCH_SIZE, 1, *MAP_DIMS)

    base_output, base_features = base_critic(maps)
    patch_scores, patch_features = PatchGANDiscriminator(input_channels=192)(base_output)
    frame_scores, frame_features = FrameDiscriminator(input_channels=192)(base_output)

    assert base_output.shape == (BATCH_SIZE, 192, 5, 6)
    assert [tuple(feature.shape[1:]) for feature in base_features] == [
        (32, 19, 22),
        (64, 10, 11),
        (128, 5, 6),
    ]
    assert patch_scores.shape == (BATCH_SIZE, 1, 4, 5)
    assert [tuple(feature.shape[1:]) for feature in patch_features] == [(384, 4, 5)]
    assert frame_scores.shape == (BATCH_SIZE, 1)
    assert [tuple(feature.shape[1:]) for feature in frame_features] == [(384, 4, 5), (384, 2, 2)]


def test_base_critic_rejects_maps_of_another_size() -> None:
    base_critic = BaseDiscriminator(input_channels=1, output_channels=[32, 64, 128])

    with pytest.raises(RuntimeError, match=r"Output shape should be \(B, C, 5, 6\)"):
        base_critic(torch.randn(BATCH_SIZE, 1, 64, 64))


def test_minibatch_discrimination_appends_the_similarity_to_the_other_samples() -> None:
    module = MiniBatchDiscrimination(in_features=4, out_features=3, kernel_dims=5)
    inputs = torch.randn(1, 4, 5, 6).repeat(3, 1, 1, 1)

    outputs = module(inputs)

    assert outputs.shape == (3, 7, 5, 6)
    torch.testing.assert_close(outputs[:, :4], inputs)
    torch.testing.assert_close(outputs[:, 4:], torch.full((3, 3, 5, 6), 2.0))


def test_scse_keeps_the_shape() -> None:
    inputs = torch.randn(BATCH_SIZE, 16, 6, 7)

    assert SCSEModule(in_channels=16)(inputs).shape == inputs.shape


@pytest.mark.parametrize("block", [single_conv_block, single_discriminator_conv_block])
@pytest.mark.parametrize(
    ("normalization", "norm_type"),
    [("batchnorm", nn.BatchNorm2d), ("instancenorm", nn.InstanceNorm2d), (None, None)],
)
def test_conv_block_layers(
    block: Callable[..., nn.Module],
    normalization: str | None,
    norm_type: type[nn.Module] | None,
) -> None:
    layers = list(block(3, 8, kernel_size=3, normalization=normalization, dropout=0.1))

    expected = [nn.Conv2d, *([norm_type] if norm_type else []), nn.LeakyReLU, nn.Dropout]
    assert [type(layer) for layer in layers] == expected
    assert hasattr(layers[0], "weight_orig") == (block is single_discriminator_conv_block)


def test_conv_block_without_activation() -> None:
    layers = list(single_conv_block(3, 8, kernel_size=1, normalization=None, activation=False))

    assert [type(layer) for layer in layers] == [nn.Conv2d, nn.Dropout]


@pytest.mark.parametrize("block", [single_conv_block, single_discriminator_conv_block])
def test_conv_block_rejects_an_unknown_normalization(block: Callable[..., nn.Module]) -> None:
    with pytest.raises(NotImplementedError, match="Unknown normalization"):
        block(3, 8, kernel_size=3, normalization="layernorm")


def test_diff_augment_keeps_the_shape() -> None:
    maps = torch.randn(BATCH_SIZE, 1, *MAP_DIMS)

    assert DiffAugment(maps, policy="translation,cutout").shape == maps.shape


def test_diff_augment_without_policy_returns_the_input() -> None:
    maps = torch.randn(BATCH_SIZE, 1, *MAP_DIMS)

    assert DiffAugment(maps, policy="") is maps


def test_diff_augment_requires_channels_first() -> None:
    with pytest.raises(NotImplementedError, match="channels_first"):
        DiffAugment(torch.randn(BATCH_SIZE, *MAP_DIMS, 1), policy="cutout", channels_first=False)


def test_translation_moves_all_the_channels_together() -> None:
    first = torch.randn(BATCH_SIZE, 1, *MAP_DIMS)
    maps = torch.cat([first, 2 * first], dim=1)

    translated = rand_translation(maps)

    torch.testing.assert_close(translated[:, 1], 2 * translated[:, 0])
    torch.testing.assert_close(rand_translation(maps, ratio=0.0), maps)


def test_cutout_zeroes_the_same_rectangle_in_all_the_channels() -> None:
    maps = torch.ones(BATCH_SIZE, 2, *MAP_DIMS)

    cut = rand_cutout(maps)

    zeros = cut == 0
    assert zeros.any(dim=(1, 2, 3)).all()
    torch.testing.assert_close(zeros[:, 0], zeros[:, 1])
    assert zeros[:, 0].sum(dim=(1, 2)).max() <= 11 * 13


@pytest.mark.parametrize("name", ["small", "Medium", "LARGE"])
def test_flavour_from_name_ignores_the_case(name: str) -> None:
    assert ModelFlavour.from_name(name) is ModelFlavour[name.capitalize()]


def test_flavour_from_name_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError, match="Expected one of: small, medium, large"):
        ModelFlavour.from_name("peta")


def test_glorot_init_resets_the_biases_of_the_conv_and_linear_layers() -> None:
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.Linear(4, 2))
    for parameter in model.parameters():
        nn.init.constant_(parameter, 1.0)

    model.apply(glorot_init)

    assert (model[0].bias == 0).all()
    assert (model[2].bias == 0).all()
    assert not (model[0].weight == 1).all()
    assert (model[1].weight == 1).all()
    assert (model[1].bias == 1).all()
