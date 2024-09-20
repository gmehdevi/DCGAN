"""
- Generator: (DCGAN)
- UpsampleGenerator: DCGAN))
- SNGenerator: the discriminator
- AttnGenerator: (SAGAN)
- ResGenerator: (ResGAN)
- UpsampleResGenerator: (ResGAN)
- AttnResGenerator: (BIGGAN)
- SNAttnResGenerator: (SNBIGGAN)

Notes:
    use_tanh: Whether to use tanh activation in the final layer of the generator.
    This might be useful to set to False when using various loss functions (BCEWithLogitsLoss), types of data or for different models (WGAN, LSGAN).
"""

import torch
import torch.nn as nn
from Layers import SelfAttn, ResBlockG

# Basic generator (DCGAN)
class Generator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(Generator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.extend([
                nn.ConvTranspose2d(current_ngf, current_ngf // 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
            ])
            current_ngf //= 2
        layers.append(nn.ConvTranspose2d(current_ngf, nc, 4, 2, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

# Reduces artifacts using upsampling (DCGAN)
class UpsampleGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(UpsampleGenerator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.extend([
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
            ])
            current_ngf //= 2
        layers.append(nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

# Upsample with Spectral Normalization for training stability (SNGAN)
class SNGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(SNGenerator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.utils.spectral_norm(
                nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False)),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.extend([
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.utils.spectral_norm(
                    nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False)),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
            ])
            current_ngf //= 2
        layers.append(nn.utils.spectral_norm(
            nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False)))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

# Integrates Self-Attention for capturing global dependencies (SAGAN)
class AttnGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(AttnGenerator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for i in range(num_layers):
            layers.extend([
                nn.ConvTranspose2d(current_ngf, current_ngf // 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
            ])
            if i == num_layers // 2:
                layers.append(SelfAttn(current_ngf // 2))
            current_ngf //= 2
        layers.append(nn.ConvTranspose2d(current_ngf, nc, 4, 2, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

# Residual Blocks for deeper architectures and skip connections (ResGAN)
class ResGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(ResGenerator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.extend([
                nn.ConvTranspose2d(current_ngf, current_ngf // 2, 4, 2, 1, bias=False),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
                ResBlockG(current_ngf // 2, current_ngf // 2),
            ])
            current_ngf //= 2
        layers.append(nn.ConvTranspose2d(current_ngf, nc, 4, 2, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

# Combines Self-Attention and Residual Blocks (BIGGAN)
class AttnResGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(AttnResGenerator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for i in range(num_layers):
            layers.extend([
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
            ])
            if i >= num_layers // 2:
                layers.append(SelfAttn(current_ngf // 2))
            layers.append(ResBlockG(current_ngf // 2, current_ngf // 2))
            current_ngf //= 2
        layers.append(nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

# Integrates Spectral Normalization, Self-Attention, and Residual Blocks (SN-BIGGAN)
class SNAttnResGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(SNAttnResGenerator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.utils.spectral_norm(
                nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0)),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for i in range(num_layers):
            layers.extend([
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.utils.spectral_norm(
                    nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False)),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
            ])
            if i >= num_layers // 2:
                layers.append(SelfAttn(current_ngf // 2))
            layers.append(ResBlockG(current_ngf // 2, current_ngf // 2))
            current_ngf //= 2
        layers.append(nn.utils.spectral_norm(
            nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False)))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

# To adress checkerboard artifacts, combines Residual Blocks and Upsampling (RESGAN)
class UpsampleResGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(UpsampleResGenerator, self).__init__()
        num_layers = int(torch.log2(torch.tensor(image_size)).item()) - 3
        layers = [
            nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.extend([
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
                ResBlockG(current_ngf // 2, current_ngf // 2),
            ])
            current_ngf //= 2
        layers.append(nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)
