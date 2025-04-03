"""
Layers.py
---------
  - SelfAttn: Self-Attention layer with scaling for stability.
  - ResBlockG: Standard residual block for the generator.
  - ResBlockD: Standard residual block for the discriminator.
  - PreActResBlockG: Pre-activation residual block for the generator.
  - PreActResBlockD: Pre-activation residual block for the discriminator.
  - NoiseInjection: Module to add per-pixel noise with a learnable scaling factor.
  - AdaptiveInstanceNorm: Adaptive Instance Normalization for style modulation.
  - DepthwiseSeparableConv2d: A depthwise separable convolution (depthwise + pointwise).
  - StyleGANBlock: A synthesis block used in StyleGAN2 generator.
  - ResBlockDown: Standard residual block for downsampling.
  - ResBlockUp: Standard residual block for upsampling.
  - EResBlockDown: Efficient residual block for downsampling (using depthwise separable convolutions).
  - EResBlockUp: Efficient residual block for upsampling (using depthwise separable convolutions).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def maybe_dropout(p):
    return nn.Dropout(p) if p > 0 else nn.Identity()
class SelfAttn(nn.Module):
    """Self-Attention layer (as in SAGAN) with scaling.
    """
    def __init__(self, in_dim):
        super(SelfAttn, self).__init__()
        self.query_conv = nn.Conv2d(in_dim, in_dim // 8, kernel_size=1)
        self.key_conv   = nn.Conv2d(in_dim, in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)
        self.gamma = nn.Parameter(torch.zeros(1))
        self.scale = (in_dim // 8) ** -0.5

    def forward(self, x):
        B, C, W, H = x.size()
        N = W * H
        proj_query = self.query_conv(x).view(B, -1, N)
        proj_key   = self.key_conv(x).view(B, -1, N)
        energy = torch.bmm(proj_query.permute(0, 2, 1), proj_key) * self.scale
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(B, -1, N)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(B, C, W, H)
        return self.gamma * out + x

class ResBlockG(nn.Module):
    """Standard residual block for the generator (DCGAN-style).
    Provides a shortcut connection to ease gradient flow during upsampling.
    """
    def __init__(self, in_channels, out_channels, num_groups=4):
        super(ResBlockG, self).__init__()
        self.main_path = nn.Sequential(
            nn.GroupNorm(num_groups, in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, out_channels)
        )
    def forward(self, x):
        return self.main_path(x) + self.skip(x)

class ResBlockD(nn.Module):
    """Standard residual block for the discriminator (without downsampling).
    Uses a shortcut connection with optional spectral normalization.
    """
    def __init__(self, in_channels, out_channels, negative_slope=0.2, use_spectral_norm=False):
        super(ResBlockD, self).__init__()
        def s_conv(c_in, c_out, k=3, p=1, bias=True):
            conv = nn.Conv2d(c_in, c_out, kernel_size=k, stride=1, padding=p, bias=bias)
            return nn.utils.spectral_norm(conv) if use_spectral_norm else conv
        self.main_path = nn.Sequential(
            nn.LeakyReLU(0.2, inplace=False),
            s_conv(in_channels, in_channels, 3, 1, bias=True),
            nn.LeakyReLU(0.2, inplace=False),
            s_conv(in_channels, out_channels, 3, 1, bias=True)
        )
        self.skip = s_conv(in_channels, out_channels, 1, 0, bias=False) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        return self.main_path(x) + self.skip(x)

class PreActResBlockG(nn.Module):
    """Pre-activation residual block for the generator.
    Applies normalization and activation before each convolution.
    """
    def __init__(self, in_channels, out_channels, num_groups=4):
        super(PreActResBlockG, self).__init__()
        self.norm1 = nn.GroupNorm(num_groups, in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(num_groups, out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.skip = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.GroupNorm(num_groups, out_channels)
        ) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        out = self.relu1(self.norm1(x))
        out = self.conv1(out)
        out = self.relu2(self.norm2(out))
        out = self.conv2(out)
        return out + self.skip(x)

class PreActResBlockD(nn.Module):
    """Pre-activation residual block for the discriminator.
    Uses instance normalization and LeakyReLU before convolutions.
    """
    def __init__(self, in_channels, out_channels, negative_slope=0.2, use_spectral_norm=False):
        super(PreActResBlockD, self).__init__()
        def s_conv(c_in, c_out, kernel_size=3, padding=1, bias=True):
            conv = nn.Conv2d(c_in, c_out, kernel_size=kernel_size, stride=1, padding=padding, bias=bias)
            return nn.utils.spectral_norm(conv) if use_spectral_norm else conv
        self.norm1 = nn.InstanceNorm2d(in_channels, affine=True)
        self.relu1 = lambda x: F.leaky_relu(x, negative_slope, inplace=True)
        self.conv1 = s_conv(in_channels, out_channels, kernel_size=3, padding=1)
        self.norm2 = nn.InstanceNorm2d(out_channels, affine=True)
        self.relu2 = lambda x: F.leaky_relu(x, negative_slope, inplace=True)
        self.conv2 = s_conv(out_channels, out_channels, kernel_size=3, padding=1)
        self.skip = s_conv(in_channels, out_channels, kernel_size=1, padding=0, bias=False) if in_channels != out_channels else nn.Identity()
    def forward(self, x):
        out = self.relu1(self.norm1(x))
        out = self.conv1(out)
        out = self.relu2(self.norm2(out))
        out = self.conv2(out)
        return out + self.skip(x)

class NoiseInjection(nn.Module):
    """Add per-pixel noise with a learnable scaling factor."""
    def __init__(self, channels):
        super(NoiseInjection, self).__init__()
        self.weight = nn.Parameter(torch.zeros(1, channels, 1, 1))
    def forward(self, x, noise=None):
        if noise is None:
            noise = torch.randn(x.size(0), 1, x.size(2), x.size(3), device=x.device)
        return x + self.weight * noise

class AdaptiveInstanceNorm(nn.Module):
    """Adaptive Instance Normalization (AdaIN) for style modulation.
    Normalizes the input feature map and applies learned scale and shift from a style vector.
    """
    def __init__(self, num_features, style_dim):
        super(AdaptiveInstanceNorm, self).__init__()
        self.norm = nn.InstanceNorm2d(num_features, affine=False)
        self.style_scale = nn.Linear(style_dim, num_features)
        self.style_shift = nn.Linear(style_dim, num_features)
    def forward(self, x, style):
        normalized = self.norm(x)
        scale = self.style_scale(style).unsqueeze(2).unsqueeze(3)
        shift = self.style_shift(style).unsqueeze(2).unsqueeze(3)
        return normalized * scale + shift
    
    
class DepthwiseSeparableConv2d(nn.Module):
    """Depthwise separable convolution: performs a depthwise convolution followed by a pointwise convolution.
    Reduces parameter count and computational cost compared to standard convolutions.
    """
    def __init__(self, in_channels, out_channels, kernel_size, padding=0, bias=False):
        super(DepthwiseSeparableConv2d, self).__init__()
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, 
                                   padding=padding, groups=in_channels, bias=bias)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)
    
    def forward(self, x):
        return self.pointwise(self.depthwise(x))
    
    @property
    def weight(self):
        return self.pointwise.weight

    @property
    def bias(self):
        return self.pointwise.bias



class StyleGANBlock(nn.Module):
    """Synthesis block for StyleGAN2-inspired generators.
    Upsamples the input, applies convolution, per-pixel noise injection, AdaIN, and non-linear activation.
    """
    def __init__(self, in_channels, out_channels, style_dim):
        super(StyleGANBlock, self).__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.noise = NoiseInjection(out_channels)
        self.adain = AdaptiveInstanceNorm(out_channels, style_dim)
        self.activation = nn.LeakyReLU(0.2, inplace=True)
    def forward(self, x, style):
        x = self.upsample(x)
        x = self.conv(x)
        x = self.noise(x)
        x = self.adain(x, style)
        x = self.activation(x)
        return x

# Standard residual block for downsampling.
class ResBlockDown(nn.Module):
    """Standard residual block for downsampling.
    
    Uses two convolution layers with average pooling for spatial downsampling.
    """
    def __init__(self, in_channels, out_channels):
        super(ResBlockDown, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv_sc = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.downsample = nn.AvgPool2d(2)
    def forward(self, x):
        out = self.relu(x)
        out = self.conv1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.downsample(out)
        sc = self.downsample(x)
        sc = self.conv_sc(sc)
        return out + sc

class EResBlockDown(nn.Module):
    """Efficient residual block for downsampling.
    Replaces standard convolutions with depthwise separable convolutions to reduce computation.
    """
    def __init__(self, in_channels, out_channels):
        super(EResBlockDown, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        self.conv1 = DepthwiseSeparableConv2d(in_channels, in_channels, kernel_size=3, padding=1)
        self.conv2 = DepthwiseSeparableConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv_sc = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.downsample = nn.AvgPool2d(2)
    def forward(self, x):
        out = self.relu(x)
        out = self.conv1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.downsample(out)
        sc = self.downsample(x)
        sc = self.conv_sc(sc)
        return out + sc

class ResBlockUp(nn.Module):
    """Standard residual block for upsampling.
    Uses nearest-neighbor upsampling followed by convolution and a skip connection.
    """
    def __init__(self, in_channels, out_channels):
        super(ResBlockUp, self).__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv_sc = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
    def forward(self, x):
        x_up = self.upsample(x)
        out = self.conv1(x_up)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)
        out = self.conv2(out)
        out = self.bn2(out)
        sc = self.conv_sc(x_up)
        return F.relu(out + sc, inplace=True)

class EResBlockUp(nn.Module):
    """Efficient residual block for upsampling using depthwise separable convolutions,
    with optional style modulation.
    """
    def __init__(self, in_channels, out_channels, style_dim):
        super(EResBlockUp, self).__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = DepthwiseSeparableConv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = DepthwiseSeparableConv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv_sc = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        # Add style modulation: noise injection and AdaIN
        self.noise = NoiseInjection(out_channels)
        self.adain = AdaptiveInstanceNorm(out_channels, style_dim)
        self.activation = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x, style):
        x_up = self.upsample(x)
        out = self.conv1(x_up)
        out = self.bn1(out)
        out = self.noise(out)
        out = self.adain(out, style)
        out = self.activation(out)
        out = self.conv2(out)
        out = self.bn2(out)
        sc = self.conv_sc(x_up)
        return self.activation(out + sc)

