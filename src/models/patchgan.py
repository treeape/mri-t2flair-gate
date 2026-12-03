"""Conditional PatchGAN with a 70x70 convolutional receptive field."""

import torch
from torch import nn


class PatchGAN(nn.Module):
    """Score local patches of a candidate FLAIR slice conditioned on its input."""

    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels + 1, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        for previous, current, stride in ((64, 128, 2), (128, 256, 2), (256, 512, 1)):
            layers.extend((
                nn.Conv2d(previous, current, kernel_size=4, stride=stride, padding=1, bias=False),
                nn.InstanceNorm2d(current, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ))
        layers.append(nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1))
        self.features = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor, flair: torch.Tensor) -> torch.Tensor:
        return self.features(torch.cat((inputs, flair), dim=1))
