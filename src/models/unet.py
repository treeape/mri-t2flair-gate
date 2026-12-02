"""2D U-Net backbone for the v1.0 T2w-to-FLAIR contract."""

import torch
from torch import nn


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.SiLU(),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, out_channels),
        nn.SiLU(),
    )


class UNet(nn.Module):
    """Map a 2.5D input to per-pixel outputs at the same resolution."""

    def __init__(self, in_channels: int = 3, out_channels: int = 2) -> None:
        super().__init__()
        channels = (32, 64, 128, 256, 512)
        self.encoders = nn.ModuleList(
            double_conv(previous, current)
            for previous, current in zip((in_channels, *channels), channels)
        )
        self.pool = nn.MaxPool2d(2)
        self.upsamplers = nn.ModuleList(
            nn.ConvTranspose2d(previous, current, 2, stride=2)
            for previous, current in zip(reversed(channels[1:]), reversed(channels[:-1]))
        )
        self.decoders = nn.ModuleList(
            nn.Sequential(double_conv(2 * width, width), nn.Dropout(p=0.1))
            for width in reversed(channels[:-1])
        )
        self.output = nn.Conv2d(channels[0], out_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for encoder in self.encoders[:-1]:
            x = encoder(x)
            skips.append(x)
            x = self.pool(x)
        x = self.encoders[-1](x)

        for upsample, decoder, skip in zip(self.upsamplers, self.decoders, reversed(skips)):
            x = decoder(torch.cat((upsample(x), skip), dim=1))
        return self.output(x)
