"""
CycleGAN model architectures.

Generator: ResNet-based with reflection padding and instance normalization
Discriminator: PatchGAN (70x70 receptive field)

Reference: https://arxiv.org/abs/1703.10593
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class ResidualBlock(nn.Module):
    """
    Residual block with reflection padding and instance normalization.

    Architecture:
        ReflectionPad -> Conv -> InstanceNorm -> ReLU ->
        ReflectionPad -> Conv -> InstanceNorm -> Add input

    Args:
        channels: Number of input/output channels
    """

    def __init__(self, channels: int):
        super().__init__()

        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, padding=0, bias=True),
            nn.InstanceNorm2d(channels, affine=True),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3, padding=0, bias=True),
            nn.InstanceNorm2d(channels, affine=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class ResNetGenerator(nn.Module):
    """
    ResNet-based Generator for CycleGAN.

    Architecture:
        c7s1-64 -> d128 -> d256 -> R256 x n_blocks -> u128 -> u64 -> c7s1-3

    Where:
        c7s1-k: 7x7 Conv, k filters, stride 1, reflection padding
        dk: 3x3 Conv, k filters, stride 2, reflection padding
        Rk: Residual block with k filters
        uk: 3x3 TransConv, k filters, stride 2

    Args:
        input_channels: Number of input image channels (default: 3)
        output_channels: Number of output image channels (default: 3)
        ngf: Number of filters in first layer (default: 64)
        n_residual: Number of residual blocks (default: 9 for 256px, 6 for 128px)
    """

    def __init__(
        self,
        input_channels: int = 3,
        output_channels: int = 3,
        ngf: int = 64,
        n_residual: int = 9
    ):
        super().__init__()

        # c7s1-64: Initial convolution
        self.initial = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, ngf, kernel_size=7, padding=0, bias=True),
            nn.InstanceNorm2d(ngf, affine=True),
            nn.ReLU(inplace=True)
        )

        # Downsampling: d128, d256
        self.downsample = nn.Sequential(
            # d128
            nn.Conv2d(ngf, ngf * 2, kernel_size=3, stride=2, padding=1, bias=True),
            nn.InstanceNorm2d(ngf * 2, affine=True),
            nn.ReLU(inplace=True),
            # d256
            nn.Conv2d(ngf * 2, ngf * 4, kernel_size=3, stride=2, padding=1, bias=True),
            nn.InstanceNorm2d(ngf * 4, affine=True),
            nn.ReLU(inplace=True)
        )

        # Residual blocks: R256 x n_residual
        self.residual = nn.Sequential(
            *[ResidualBlock(ngf * 4) for _ in range(n_residual)]
        )

        # Upsampling: u128, u64
        self.upsample = nn.Sequential(
            # u128
            nn.ConvTranspose2d(ngf * 4, ngf * 2, kernel_size=3, stride=2,
                               padding=1, output_padding=1, bias=True),
            nn.InstanceNorm2d(ngf * 2, affine=True),
            nn.ReLU(inplace=True),
            # u64
            nn.ConvTranspose2d(ngf * 2, ngf, kernel_size=3, stride=2,
                               padding=1, output_padding=1, bias=True),
            nn.InstanceNorm2d(ngf, affine=True),
            nn.ReLU(inplace=True)
        )

        # c7s1-3: Final convolution
        self.final = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(ngf, output_channels, kernel_size=7, padding=0),
            nn.Tanh()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.initial(x)
        x = self.downsample(x)
        x = self.residual(x)
        x = self.upsample(x)
        x = self.final(x)
        return x


class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN Discriminator with 70x70 receptive field.

    Architecture:
        C64 -> C128 -> C256 -> C512 -> output

    Where:
        Ck: 4x4 Conv, k filters, stride 2, InstanceNorm, LeakyReLU
        (No InstanceNorm on first layer, stride 1 on last two layers)

    Output is an NxN grid of predictions (each predicting real/fake for a patch).

    Args:
        input_channels: Number of input image channels (default: 3)
        ndf: Number of filters in first layer (default: 64)
        n_layers: Number of layers (default: 3)
    """

    def __init__(
        self,
        input_channels: int = 3,
        ndf: int = 64,
        n_layers: int = 3
    ):
        super().__init__()

        layers: List[nn.Module] = []

        # C64: First layer without InstanceNorm
        layers.append(nn.Conv2d(input_channels, ndf, kernel_size=4, stride=2, padding=1))
        layers.append(nn.LeakyReLU(0.2, inplace=True))

        # C128, C256: Intermediate layers
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers.extend([
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=2, padding=1, bias=True),
                nn.InstanceNorm2d(ndf * nf_mult, affine=True),
                nn.LeakyReLU(0.2, inplace=True)
            ])

        # C512: Layer with stride 1
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** n_layers, 8)
        layers.extend([
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=4, stride=1, padding=1, bias=True),
            nn.InstanceNorm2d(ndf * nf_mult, affine=True),
            nn.LeakyReLU(0.2, inplace=True)
        ])

        # Output: 1-channel prediction map
        layers.append(nn.Conv2d(ndf * nf_mult, 1, kernel_size=4, stride=1, padding=1))

        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def create_generator(args) -> ResNetGenerator:
    """
    Create a generator based on configuration.

    Args:
        args: Configuration namespace with ngf and n_residual

    Returns:
        Initialized ResNetGenerator
    """
    return ResNetGenerator(
        input_channels=3,
        output_channels=3,
        ngf=args.ngf,
        n_residual=args.n_residual
    )


def create_discriminator(args) -> PatchGANDiscriminator:
    """
    Create a discriminator based on configuration.

    Args:
        args: Configuration namespace with ndf

    Returns:
        Initialized PatchGANDiscriminator
    """
    return PatchGANDiscriminator(
        input_channels=3,
        ndf=args.ndf,
        n_layers=3
    )


if __name__ == '__main__':
    # Test models
    import sys
    sys.path.append('.')

    # Create test input
    x = torch.randn(1, 3, 256, 256)

    # Test Generator
    G = ResNetGenerator(n_residual=9)
    out = G(x)
    print(f"Generator input: {x.shape}")
    print(f"Generator output: {out.shape}")
    print(f"Generator parameters: {sum(p.numel() for p in G.parameters()):,}")

    # Test Discriminator
    D = PatchGANDiscriminator()
    out = D(x)
    print(f"\nDiscriminator input: {x.shape}")
    print(f"Discriminator output: {out.shape}")
    print(f"Discriminator parameters: {sum(p.numel() for p in D.parameters()):,}")
