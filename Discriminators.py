"""
- Discriminator: (DCGAN)
- SNDiscriminator: (SNGAN)
- AttnDiscriminator: (SAGAN)
- SNAttnDiscriminator: (SNSAGAN)
- ResDiscriminator: (ResGAN)
- SNResDiscriminator: (SNResGAN)
- AttnResDiscriminator: (BIGGAN)
- SNAttnResDiscriminator: (SNBIGGAN)

Notes:
    use_sigmoid: Whether to use sigmoid activation in the final layer of the discriminator.
    This might be useful to set to False when using various loss functions (BCEWithLogitsLoss), types of data or for different models (WGAN, LSGAN).
"""

import torch
import torch.nn as nn
from Layers import SelfAttn, ResBlockD

# Basic DCGAN discriminator (DCGAN)
class Discriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(Discriminator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Dropout(0.25),
        ]
        current_ndf = ndf
        for _ in range(num_layers):
            layers.extend([
                nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(current_ndf * 2),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout(0.25),
            ])
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0, bias=False))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

# Incorporates Spectral Normalization for training stability (SNGAN)
class SNDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(SNDiscriminator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.utils.spectral_norm(
                nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        current_ndf = ndf
        for _ in range(num_layers):
            layers.extend([
                nn.utils.spectral_norm(
                    nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            current_ndf *= 2
        layers.append(nn.utils.spectral_norm(
            nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

# Integrates Self-Attention for capturing global dependencies (SAGAN).
class AttnDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(AttnDiscriminator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        current_ndf = ndf
        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            if i == num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

# Utilizes Residual Blocks for deeper architectures (ResGAN).
class ResDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(ResDiscriminator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        current_ndf = ndf
        for _ in range(num_layers):
            layers.extend([
                nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                ResBlockD(current_ndf * 2, current_ndf * 2),
            ])
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

# Combines Self-Attention and Residual Blocks (BIGGAN)
class AttnResDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(AttnResDiscriminator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        current_ndf = ndf
        for i in range(num_layers):
            layers.extend([
                nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            if i >= num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            layers.append(ResBlockD(current_ndf * 2, current_ndf * 2))
            current_ndf *= 2
        layers.append(nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

# Combines Spectral Normalization and Residual Blocks.
class SNResDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(SNResDiscriminator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.utils.spectral_norm(
                nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        current_ndf = ndf
        for _ in range(num_layers):
            layers.extend([
                nn.utils.spectral_norm(
                    nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
                ResBlockD(current_ndf * 2, current_ndf * 2, use_spectral_norm=True),
            ])
            current_ndf *= 2
        layers.append(nn.utils.spectral_norm(
            nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

# Combines Spectral Normalization and Self-Attention (SN-SAGAN).
class SNAttnDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(SNAttnDiscriminator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.utils.spectral_norm(
                nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        current_ndf = ndf
        for i in range(num_layers):
            layers.extend([
                nn.utils.spectral_norm(
                    nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            if i == num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            current_ndf *= 2
        layers.append(nn.utils.spectral_norm(
            nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)

# Integrates Spectral Normalization, Self-Attention, and Residual Blocks (SN-BIGGAN).
class SNAttnResDiscriminator(nn.Module):
    def __init__(self, image_size, ndf, nc, use_sigmoid=True):
        super(SNAttnResDiscriminator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.utils.spectral_norm(
                nn.Conv2d(nc, ndf, kernel_size=4, stride=2, padding=1)),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        current_ndf = ndf
        for i in range(num_layers):
            layers.extend([
                nn.utils.spectral_norm(
                    nn.Conv2d(current_ndf, current_ndf * 2, kernel_size=4, stride=2, padding=1)),
                nn.LeakyReLU(0.2, inplace=True),
            ])
            if i >= num_layers // 2:
                layers.append(SelfAttn(current_ndf * 2))
            layers.append(ResBlockD(current_ndf * 2, current_ndf * 2, use_spectral_norm=True))
            current_ndf *= 2
        layers.append(nn.utils.spectral_norm(
            nn.Conv2d(current_ndf, 1, kernel_size=4, stride=1, padding=0)))
        if use_sigmoid:
            layers.append(nn.Sigmoid())
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).view(-1)
