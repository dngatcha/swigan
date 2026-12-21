"""Module containing the model presets and the weights initialization."""

from __future__ import annotations

from enum import Enum
from typing import TypeAlias

from torch import nn

Channels: TypeAlias = list[int]


class ModelFlavour(Enum):
    """Presets of the output channels of the encoder and decoder blocks.

    Each value is a pair of lists: the encoder channels, then the decoder channels.
    """

    Small: tuple[Channels, Channels] = ([32, 32, 64, 64, 128], [128, 64, 64, 32, 32])
    Medium: tuple[Channels, Channels] = ([64, 128, 256, 256, 256], [256, 256, 256, 128, 64])
    Large: tuple[Channels, Channels] = ([128, 128, 256, 256, 512], [512, 256, 256, 128, 128])

    @classmethod
    def from_name(cls, name: str) -> ModelFlavour:
        """Get a flavour from its name, ignoring case (e.g. "medium").

        Args:
        ----
            name: The name of the flavour: "small", "medium" or "large".

        Raises:
        ------
            ValueError: If no flavour has this name.

        """
        for flavour in cls:
            if flavour.name.lower() == name.lower():
                return flavour
        valid_names = ", ".join(flavour.name.lower() for flavour in cls)
        raise ValueError(f"Unknown model flavour '{name}'. Expected one of: {valid_names}.")

    @property
    def encoder_channels(self) -> Channels:
        """The output channels of the encoder blocks."""
        return list(self.value[0])

    @property
    def decoder_channels(self) -> Channels:
        """The output channels of the decoder blocks."""
        return list(self.value[1])


def glorot_init(m: nn.Module) -> None:
    """Initialize the convolution and linear layers with Glorot (Xavier) uniform weights.

    Their biases are set to 0. To use with nn.Module.apply.

    Args:
    ----
        m: The module to initialize, left unchanged if it isn't such a layer.

    """
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d, nn.Linear)):  # noqa
        nn.init.xavier_uniform_(m.weight)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
