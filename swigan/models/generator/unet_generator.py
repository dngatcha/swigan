"""Module containing the UNet generator."""

import torch
from torch import nn

from swigan.models.generator.unet_frame_decoder import UNetFrameDecoder
from swigan.models.generator.unet_frame_encoder import UNetFrameEncoder


class UNetGenerator(nn.Module):
    """The UNet generator.

    The noise vector is appended as constant channels to the deepest features of the
    encoder.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        noise_dim: int,
        encoder_channels: list[int],
        decoder_channels: list[int],
        dropout: float,
        normalization: str | None = "batchnorm",
        apply_center_block: bool = False,
    ) -> None:
        """Initialize the input arguments.

        Args:
        ----
            input_dim: Number of channels of the input maps.
            output_dim: Number of channels of the generated maps.
            noise_dim: The dimension of the noise vector.
            encoder_channels: The output channels of the encoder blocks.
            decoder_channels: The output channels of the decoder blocks.
            dropout: The dropout rate.
            normalization: The type of normalization to apply.
                If None, no normalization is applied. Supported normalizations are
                "instancenorm" for InstanceNorm2d, "batchnorm" for BatchNorm2d.
            apply_center_block: Whether to apply the center block at the end of the
                encoding.

        """
        super().__init__()
        self.encoder = UNetFrameEncoder(
            in_channels=input_dim,
            out_channels=encoder_channels,
            dropout=dropout,
            normalization=normalization,
            apply_center_block=apply_center_block,
        )

        self.decoder = UNetFrameDecoder(
            output_dim=output_dim,
            head_channels=encoder_channels[-1] + noise_dim,
            encoder_channels=encoder_channels,
            decoder_channels=decoder_channels,
            dropout=dropout,
            normalization=normalization,
        )
        self.noise_dim = noise_dim

    def forward(
        self, inputs: torch.Tensor, noise_vector: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward pass.

        Args:
        ----
            inputs: The input maps. Of shape (batch_size, input_dim, height, width).
            noise_vector: The noise vector. Of shape (batch_size, noise_dim). If None,
                a vector is drawn from the standard normal distribution.

        Returns:
        -------
            The generated maps. Of shape (batch_size, output_dim, height, width).

        """
        features = self.encoder(inputs)
        if noise_vector is None:
            noise_vector = torch.randn((inputs.shape[0], self.noise_dim), device=inputs.device)
        noise_vector = noise_vector[..., None, None].expand(
            -1, -1, features[-1].shape[-2], features[-1].shape[-1]
        )
        features[-1] = torch.concat([features[-1], noise_vector], dim=1)
        return self.decoder(features)
