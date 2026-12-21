"""Module containing the center block of the UNet encoder."""

from __future__ import annotations

from torch import nn

from swigan.models.base_conv_blocks import single_conv_block


class CenterBlock(nn.Sequential):
    """Center convolutional block to apply at the end of the UNet downsampling stage."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        dropout: float,
        normalization: str | None,
    ) -> None:
        """Initialize the module.

        Args:
        ----
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            dropout: Dropout rate.
            normalization: The type of normalization to apply.
                If None, no normalization is applied. Supported normalizations are
                "instancenorm" for InstanceNorm2d, "batchnorm" for BatchNorm2d.

        """
        conv1 = single_conv_block(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            normalization=normalization,
            activation=True,
            dropout=dropout,
        )
        conv2 = single_conv_block(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            normalization=normalization,
            activation=False,
            dropout=dropout,
        )
        super().__init__(conv1, conv2)
