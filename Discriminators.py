"""
Discriminators.py
-----------------
Available discriminators:
  - Discriminator: DCGAN-style discriminator using strided convolutions.
  - SNDiscriminator: SNGAN-style discriminator with spectral normalization on every layer.
  - AttnDiscriminator: SAGAN-style discriminator that inserts a Self-Attention layer mid-network.
  - ResDiscriminator: ResGAN-style discriminator using residual blocks (ResBlockD) for downsampling.
  - SNResDiscriminator: Like ResDiscriminator but with spectral normalization applied in both convs and residual blocks.
  - AttnResDiscriminator: BIGGAN-style discriminator that combines stride-2 convolutions, residual blocks, and Self-Attention.
  - AttnResDiscriminatorV2: Variant that uses pre-activation residual blocks (PreActResBlockD) along with Self-Attention.
  - SNAttnDiscriminator: SAGAN-style discriminator with spectral normalization and Self-Attention.
  - SNAttnResDiscriminator: BIGGAN-like discriminator with spectral normalization, Self-Attention, and residual blocks.
  - StyleGAN2Discriminator: A simplified discriminator inspired by StyleGAN2-ADA; uses spectral normalization and inserts Self-Attention mid-network.
  - BigGANDiscriminator: A simplified BIGGAN-style discriminator using residual downsampling blocks.
  - StableDiscriminator: A robust discriminator inspired by StyleGAN2-ADA; it uses standard residual downsampling (ResBlockDown) with a mid-network Self-Attention.
  - EBigGANDiscriminator: An efficient BIGGAN-style discriminator that uses depthwise separable convolutions in its downsampling blocks.

"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.nn.utils import spectral_norm
from Layers import maybe_dropout, SelfAttn, ResBlockD, ResBlockDown, EResBlockDown, PreActResBlockD

class Discriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.25):
        super(Discriminator, self).__init__()
        num_layers = int(np.log2(image_size)) - 3
        layers = [
            nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=False),
            maybe_dropout(dropout),
        ]
        current_ndf = ndf
        for _ in range(num_layers):
            layers.extend([
                nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(current_ndf * 2),
                nn.LeakyReLU(0.2, inplace=False),
                maybe_dropout(dropout),
            ])
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        out = self.model(x)
        return out.view(-1)

class SNDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.0):
        super(SNDiscriminator, self).__init__()
        # For a 256x256 image, this yields 5 downsampling steps instead of 6.
        num_layers = int(np.log2(image_size)) - 3
        layers = [
            nn.utils.spectral_norm(nn.Conv2d(nc, ndf, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=False),
            maybe_dropout(dropout),
        ]
        current_ndf = ndf
        for _ in range(num_layers):
            layers.extend([
                nn.utils.spectral_norm(nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1)),
                nn.LeakyReLU(0.2, inplace=False),
                maybe_dropout(dropout),
            ])
            current_ndf *= 2
        layers.append(nn.utils.spectral_norm(nn.Conv2d(current_ndf, 1, 4, 1, 0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.model(x).view(-1)

class AttnDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.0):
        super(AttnDiscriminator, self).__init__()
        num_layers = int(np.log2(image_size)) - 3
        layers = []
        current_ndf = ndf
        layers.append(nn.Conv2d(nc, current_ndf, 4, 2, 1, bias=False))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        layers.append(maybe_dropout(dropout))
        for i in range(num_layers):
            if i == num_layers // 2:
                layers.append(SelfAttn(current_ndf))
            layers.append(nn.utils.spectral_norm(nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1, bias=False)))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            layers.append(maybe_dropout(dropout))
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, 4, 1, 0, bias=False))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x).view(-1)


class ResDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.0):
        super(ResDiscriminator, self).__init__()
        num_layers = int(np.log2(image_size)) - 3
        layers = [
            nn.Conv2d(nc, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=False),
            maybe_dropout(dropout),
        ]
        current_ndf = ndf
        for _ in range(num_layers):
            layers.extend([
                nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=False),
                maybe_dropout(dropout),
                # Residual block at the same resolution.
                ResBlockD(current_ndf * 2, current_ndf * 2, negative_slope=0.2, use_spectral_norm=False),
            ])
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, 4, 1, 0))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        out = self.model(x)
        return out.view(out.size(0), -1).mean(dim=1)


class SNResDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.0):
        super(SNResDiscriminator, self).__init__()
        num_layers = int(np.log2(image_size)) - 2
        layers = [
            nn.utils.spectral_norm(nn.Conv2d(nc, ndf, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=False),
            maybe_dropout(dropout),
        ]
        current_ndf = ndf
        for _ in range(num_layers):
            layers.extend([
                nn.utils.spectral_norm(nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1)),
                nn.LeakyReLU(0.2, inplace=False),
                maybe_dropout(dropout),
                ResBlockD(current_ndf * 2, current_ndf * 2, negative_slope=0.2, use_spectral_norm=True),
            ])
            current_ndf *= 2
        layers.append(nn.utils.spectral_norm(nn.Conv2d(current_ndf, 1, 4, 1, 0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

class AttnResDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.0):
        super(AttnResDiscriminator, self).__init__()
        num_layers = int(np.log2(image_size)) - 3
        layers = [
            nn.Conv2d(nc, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=False),
            maybe_dropout(dropout),
        ]
        current_ndf = ndf
        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=False),
                maybe_dropout(dropout),
            ])
            if i >= num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            layers.append(ResBlockD(current_ndf * 2, current_ndf * 2, negative_slope=0.2, use_spectral_norm=False))
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, 4, 1, 0))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

class AttnResDiscriminatorV2(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.25):
        super(AttnResDiscriminatorV2, self).__init__()
        num_layers = int(np.log2(image_size)) - 3
        layers = [
            nn.Conv2d(nc, ndf, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=False),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        ]
        current_ndf = ndf
        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1),
                nn.LeakyReLU(0.2, inplace=False),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            ])
            if i >= num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            layers.append(PreActResBlockD(current_ndf * 2, current_ndf * 2, negative_slope=0.2, use_spectral_norm=False))
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, 4, 1, 0))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

class SNAttnDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.0):
        super(SNAttnDiscriminator, self).__init__()
        num_layers = int(np.log2(image_size)) - 2
        layers = [
            nn.utils.spectral_norm(nn.Conv2d(nc, ndf, 4, 2, 1)),
            nn.LeakyReLU(0.2, inplace=False),
            maybe_dropout(dropout),
        ]
        current_ndf = ndf
        for i in range(num_layers):
            layers.extend([
                nn.utils.spectral_norm(nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1)),
                nn.LeakyReLU(0.2, inplace=False),
                maybe_dropout(dropout),
            ])
            if i == num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            current_ndf *= 2
        layers.append(nn.utils.spectral_norm(nn.Conv2d(current_ndf, 1, 4, 1, 0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

class SNAttnResDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True, dropout=0.0):
        super(SNAttnResDiscriminator, self).__init__()
        current_ndf = ndf
        layers = [
            nn.utils.spectral_norm(nn.Conv2d(nc, current_ndf, 3, 1, 1)),
            nn.LeakyReLU(0.2, inplace=False),
            maybe_dropout(dropout),
        ]
        num_layers = int(np.log2(image_size)) - 2
        for i in range(num_layers):
            layers.extend([
                nn.utils.spectral_norm(nn.Conv2d(current_ndf, current_ndf * 2, 4, 2, 1)),
                nn.LeakyReLU(0.2, inplace=False),
                maybe_dropout(dropout),
            ])
            if i >= num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            layers.append(ResBlockD(current_ndf * 2, current_ndf * 2, negative_slope=0.2, use_spectral_norm=True))
            current_ndf *= 2
        layers.append(nn.utils.spectral_norm(nn.Conv2d(current_ndf, 1, 4, 1, 0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)
    def forward(self, x):
        return self.model(x).view(-1)

class StyleGAN2Discriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(StyleGAN2Discriminator, self).__init__()
        num_layers = int(np.log2(image_size)) - 3
        layers = []
        layers.append(spectral_norm(nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1)))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        current_ndf = ndf
        for i in range(num_layers):
            layers.append(spectral_norm(nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1)))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            if i == num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            current_ndf *= 2
        layers.append(spectral_norm(nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

            
    def forward(self, x):
        out = self.model(x)
        return out.view(out.size(0), -1).mean(dim=1)


class BigGANDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(BigGANDiscriminator, self).__init__()
        num_downsamples = int(np.log2(image_size)) - 2  # For 256: 6 blocks.
        layers = []
        layers.append(nn.Conv2d(nc, ndf, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.2, inplace=False))
        in_channels = ndf
        for i in range(num_downsamples):
            out_channels = in_channels * 2
            layers.append(ResBlockDown(in_channels, out_channels))
            if i == num_downsamples // 2:
                layers.append(SelfAttn(out_channels))
            in_channels = out_channels
        self.blocks = nn.Sequential(*layers)
        self.fc = nn.Linear(in_channels * 4 * 4, 1)
        self.use_sigmoid = use_sigmoid
        if self.use_sigmoid:
            self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = self.blocks(x)
        x = F.relu(x, inplace=False)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        if self.use_sigmoid:
            x = self.sigmoid(x)
        return x.view(-1)

# ------------------------------
# StableDiscriminator (StyleGAN2-ADA Inspired)
# ------------------------------
class StableDiscriminator(nn.Module):
    """
    A robust discriminator inspired by StyleGAN2-ADA.
    Uses standard residual downsampling (ResBlockDown) and a mid-network Self-Attention layer.
    """
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(StableDiscriminator, self).__init__()
        num_blocks = int(np.log2(image_size)) - 2  # e.g., for 256: 6 blocks.
        layers = []
        layers.append(nn.Conv2d(nc, ndf, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.2, inplace=False))
        in_channels = ndf
        for i in range(num_blocks):
            out_channels = in_channels * 2
            layers.append(ResBlockDown(in_channels, out_channels))
            if i == num_blocks // 2:
                layers.append(SelfAttn(out_channels))
            in_channels = out_channels
        self.blocks = nn.Sequential(*layers)
        self.fc = nn.Linear(in_channels * 4 * 4, 1)
        self.use_sigmoid = use_sigmoid
        if self.use_sigmoid:
            self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = self.blocks(x)
        x = F.relu(x, inplace=False)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        if self.use_sigmoid:
            x = self.sigmoid(x)
        return x.view(-1)

# ------------------------------
# EBigGANDiscriminator (Efficient BIGGAN-style)
# ------------------------------
class EBigGANDiscriminator(nn.Module):
    """
    Efficient BIGGAN-style discriminator using depthwise separable convolutions.
    """
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(EBigGANDiscriminator, self).__init__()
        num_blocks = int(np.log2(image_size)) - 2  # e.g., for 256: 6 blocks.
        layers = []
        layers.append(nn.Conv2d(nc, ndf, kernel_size=3, padding=1))
        layers.append(nn.LeakyReLU(0.2, inplace=False))
        in_channels = ndf
        for i in range(num_blocks):
            out_channels = in_channels * 2
            layers.append(EResBlockDown(in_channels, out_channels))
            if i == num_blocks // 2:
                layers.append(SelfAttn(out_channels))
            in_channels = out_channels
        self.blocks = nn.Sequential(*layers)
        self.fc = nn.Linear(in_channels * 4 * 4, 1)
        self.use_sigmoid = use_sigmoid
        if self.use_sigmoid:
            self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        x = self.blocks(x)
        x = F.relu(x, inplace=False)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        if self.use_sigmoid:
            x = self.sigmoid(x)
        return x.view(-1)
