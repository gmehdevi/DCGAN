"""
Generators.py
--------------
Available generators:
  - Generator: DCGAN-style generator using ConvTranspose2d.
  - UpsampleGenerator: Generator using nearest-neighbor upsampling + Conv2d.
  - SNGenerator: Generator with spectral normalization.
  - AttnGenerator: SAGAN-style generator with self-attention.
  - ResGenerator: ResGAN-style generator using standard residual blocks.
  - AttnResGenerator: BIGGAN-style generator with self-attention mid-network.
  - AttnResGeneratorV2: Variant using ConvTranspose2d on coarse scales and bilinear upsampling on fine scales.
  - UpsampleResGenerator: Generator with nearest-neighbor upsampling and residual blocks.
  - StyleGAN2Generator: Simplified StyleGAN2-ADA–inspired generator.
  - EfficientBigGANGenerator: Efficient BigGAN-style generator using depthwise separable convolutions.
  - ResUpAttnGenerator: NEW generator that mirrors the ResDownAttnDiscriminator,
        using residual upsampling blocks and self-attention (see ResBlockUp below).
  - ResBlockUp: Residual block with upsampling used in ResUpAttnGenerator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from Layers import SelfAttn, ResBlockG, PreActResBlockG, NoiseInjection, StyleGANBlock, ResBlockUp, EResBlockUp

# ------------------------------
# Basic Generators (existing definitions)
# ------------------------------

class Generator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(Generator, self).__init__()
        num_layers = int(np.log2(image_size)) - 3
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

class UpsampleGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(UpsampleGenerator, self).__init__()
        num_layers = int(np.log2(image_size)) - 2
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

class SNGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(SNGenerator, self).__init__()
        num_layers = int(np.log2(image_size)) - 2
        layers = [
            nn.utils.spectral_norm(nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False)),
            nn.BatchNorm2d(ngf * 8),
            nn.ReLU(True),
        ]
        current_ngf = ngf * 8
        for _ in range(num_layers):
            layers.extend([
                nn.Upsample(scale_factor=2, mode='nearest'),
                nn.utils.spectral_norm(nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False)),
                nn.BatchNorm2d(current_ngf // 2),
                nn.ReLU(True),
            ])
            current_ngf //= 2
        layers.append(nn.utils.spectral_norm(nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False)))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

class AttnGenerator(nn.Module):
    """SAGAN-style generator with self-attention."""
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(AttnGenerator, self).__init__()
        num_layers = int(np.log2(image_size)) - 3
        layers = []
        current_ngf = ngf * 8
        layers.append(nn.ConvTranspose2d(nz, current_ngf, 4, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(current_ngf))
        layers.append(nn.ReLU(inplace=True))
        for i in range(num_layers):
            if i == num_layers // 2:
                layers.append(SelfAttn(current_ngf))
            layers.append(nn.ConvTranspose2d(current_ngf, current_ngf // 2, 4, 2, 1, bias=False))
            layers.append(nn.BatchNorm2d(current_ngf // 2))
            layers.append(nn.ReLU(inplace=True))
            current_ngf //= 2
        layers.append(nn.ConvTranspose2d(current_ngf, nc, 4, 2, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.main = nn.Sequential(*layers)

    def forward(self, z):
        return self.main(z)

class ResGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(ResGenerator, self).__init__()
        num_layers = int(np.log2(image_size)) - 2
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

class AttnResGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(AttnResGenerator, self).__init__()
        num_layers = int(np.log2(image_size)) - 2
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
            if i == num_layers // 2:
                layers.append(SelfAttn(current_ngf // 2))
            if i == num_layers - 1:
                layers.append(ResBlockG(current_ngf // 2, current_ngf // 2))
            current_ngf //= 2
        layers.append(nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

class AttnResGeneratorV2(nn.Module):
    """Variant using ConvTranspose2d on coarse scales and bilinear upsampling on fine scales."""
    def __init__(self, image_size, nz, ngf, nc, fine_layers=1, use_tanh=True):
        super(AttnResGeneratorV2, self).__init__()
        num_layers = int(np.log2(image_size)) - 2
        layers = []
        noise_injections = 3
        layers.append(nn.ConvTranspose2d(nz, ngf * 8, 4, 1, 0, bias=False))
        layers.append(nn.BatchNorm2d(ngf * 8))
        layers.append(nn.ReLU(True))
        current_ngf = ngf * 8
        coarse_layers = num_layers - fine_layers
        for i in range(coarse_layers):
            layers.append(nn.ConvTranspose2d(current_ngf, current_ngf // 2, 4, 2, 1, bias=False))
            layers.append(nn.BatchNorm2d(current_ngf // 2))
            layers.append(nn.ReLU(True))
            if i == coarse_layers // 2:
                layers.append(SelfAttn(current_ngf // 2))
            current_ngf //= 2
        for i in range(fine_layers):
            layers.append(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False))
            layers.append(nn.Conv2d(current_ngf, current_ngf // 2, 3, 1, 1, bias=False))
            layers.append(nn.BatchNorm2d(current_ngf // 2))
            layers.append(nn.ReLU(True))
            for _ in range(noise_injections):
                layers.append(NoiseInjection(current_ngf // 2))
            if i == fine_layers - 1:
                layers.append(PreActResBlockG(current_ngf // 2, current_ngf // 2))
            current_ngf //= 2
        layers.append(nn.Conv2d(current_ngf, nc, 3, 1, 1, bias=False))
        if use_tanh:
            layers.append(nn.Tanh())
        self.model = nn.Sequential(*layers)

    def forward(self, z):
        return self.model(z)

class UpsampleResGenerator(nn.Module):
    """Generator with nearest-neighbor upsampling and residual blocks."""
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(UpsampleResGenerator, self).__init__()
        num_layers = int(np.log2(image_size)) - 2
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

# ------------------------------
# New: ResUpAttnGenerator and its helper ResBlockUp
# ------------------------------

class ResUpAttnGenerator(nn.Module):
    """
    Generator that mirrors ResDownAttnDiscriminator.
    Projects the latent vector to a small spatial resolution, then upsamples using ResBlockUp blocks.
    A SelfAttn layer is inserted in the middle.
    """
    def __init__(self, image_size, nz, ngf, nc, use_tanh=True):
        super(ResUpAttnGenerator, self).__init__()
        num_blocks = int(np.log2(image_size)) - 2
        # Project latent vector to (ngf*8, 4, 4)
        self.fc = nn.Linear(nz, ngf * 8 * 4 * 4)
        layers = []
        current_channels = ngf * 8
        for i in range(num_blocks):
            out_channels = current_channels // 2
            layers.append(ResBlockUp(current_channels, out_channels))
            if i == num_blocks // 2:
                layers.append(SelfAttn(out_channels))
            current_channels = out_channels
        self.model = nn.Sequential(*layers)
        self.conv_final = nn.Conv2d(current_channels, nc, kernel_size=3, padding=1)
        self.use_tanh = use_tanh
        if use_tanh:
            self.tanh = nn.Tanh()

    def forward(self, z):
        batch_size = z.size(0)
        x = self.fc(z.view(batch_size, -1))
        x = x.view(batch_size, -1, 4, 4)
        x = self.model(x)
        x = self.conv_final(x)
        if self.use_tanh:
            x = self.tanh(x)
        return x

# ------------------------------
# StyleGAN2-ADA Inspired Generator
# ------------------------------

class StyleGAN2Generator(nn.Module):
    """Simplified StyleGAN2-ADA inspired generator."""
    def __init__(self, image_size, nz, ngf, nc, style_dim=512, use_tanh=True):
        super(StyleGAN2Generator, self).__init__()
        self.mapping = nn.Sequential(
            nn.Linear(nz, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim)
        )
        self.constant_input = nn.Parameter(torch.ones(1, ngf * 8, 4, 4))
        num_blocks = int(np.log2(image_size)) - 2
        blocks = []
        in_channels = ngf * 8
        for i in range(num_blocks):
            out_channels = in_channels // 2
            blocks.append(StyleGANBlock(in_channels, out_channels, style_dim))
            if i == num_blocks // 2:
                blocks.append(SelfAttn(out_channels))
            in_channels = out_channels
        self.synthesis = nn.Sequential(*blocks)
        self.to_rgb = nn.Conv2d(in_channels, nc, kernel_size=1, bias=False)
        self.use_tanh = use_tanh
        
    def forward(self, z):
        z = z.view(z.size(0), -1)
        style = self.mapping(z)
        batch_size = z.size(0)
        x = self.constant_input.expand(batch_size, -1, -1, -1)
        for block in self.synthesis:
            if isinstance(block, StyleGANBlock):
                x = block(x, style)
            else:
                x = block(x)
        x = self.to_rgb(x)
        if self.use_tanh:
            x = torch.tanh(x)
        return x

class EBigGANGenerator(nn.Module):
    def __init__(self, image_size, nz, ngf, nc, style_dim=512, use_tanh=True):
        super(EBigGANGenerator, self).__init__()
        self.init_size = 4
        self.fc = nn.Linear(nz, ngf * 8 * self.init_size * self.init_size)
        self.mapping = nn.Sequential(
            nn.Linear(nz, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim),
            nn.ReLU(),
            nn.Linear(style_dim, style_dim)
        )
        num_blocks = int(np.log2(image_size)) - 2
        blocks = []
        in_channels = ngf * 8
        for i in range(num_blocks):
            out_channels = in_channels // 2
            blocks.append(EResBlockUp(in_channels, out_channels, style_dim))
            if i == num_blocks // 2:
                blocks.append(SelfAttn(out_channels))
            in_channels = out_channels
        self.blocks = nn.Sequential(*blocks)
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv_final = nn.Conv2d(in_channels, nc, kernel_size=3, padding=1)
        self.use_tanh = use_tanh
        if self.use_tanh:
            self.tanh = nn.Tanh()

    def forward(self, z):
        batch_size = z.size(0)
        z = z.view(batch_size, -1)
        style = self.mapping(z)
        x = self.fc(z)
        x = x.view(batch_size, -1, self.init_size, self.init_size)
        for layer in self.blocks:
            if isinstance(layer, EResBlockUp):
                x = layer(x, style)
            else:
                x = layer(x)
        x = self.bn(x)
        x = F.relu(x, inplace=False)
        x = self.conv_final(x)
        if self.use_tanh:
            x = self.tanh(x)
        return x
