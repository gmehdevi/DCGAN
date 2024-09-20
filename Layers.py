import torch
import torch.nn as nn
import torch.nn.functional as F

class SelfAttn(nn.Module):
    """
    Self-Attention Layer as described in the SAGAN paper.
    """
    def __init__(self, in_dim):
        super(SelfAttn, self).__init__()

        out_channels = max(1, in_dim // 8)

        self.query_conv = nn.Conv2d(in_dim, out_channels, kernel_size=1)
        self.key_conv = nn.Conv2d(in_dim, out_channels, kernel_size=1)
        self.value_conv = nn.Conv2d(in_dim, in_dim, kernel_size=1)

        self.gamma = nn.Parameter(torch.zeros(1))

        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        B, C, W, H = x.size()
        N = W * H

        proj_query = self.query_conv(x).view(B, -1, N).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(B, -1, N)
        proj_value = self.value_conv(x).view(B, -1, N)

        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)

        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(B, C, W, H)

        out = self.gamma * out + x
        return out


class ResBlockG(nn.Module):
    '''
        Residual block for the generator.
    '''
    def __init__(self, in_channels, out_channels, num_groups=8):
        super(ResBlockG, self).__init__()

        self.main_path = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.GroupNorm(num_groups, in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups, out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        )

        self.skip = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='nearest'),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=False),
            nn.GroupNorm(num_groups, out_channels)
        )

    def forward(self, x):
        return self.main_path(x) + self.skip(x)

class ResBlockD(nn.Module):
    '''
        Residual block for the discriminator.
    '''
    def __init__(self, in_channels, out_channels, negative_slope=0.2):
        super(ResBlockD, self).__init__()

        self.main_path = nn.Sequential(
            nn.LeakyReLU(negative_slope, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(in_channels, in_channels, kernel_size=3, padding=1)),
            nn.LeakyReLU(negative_slope, inplace=True),
            nn.utils.spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)),
            nn.AvgPool2d(2)
        )

        self.skip = nn.Sequential(
            nn.utils.spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size=1, padding=0, bias=False)),
            nn.AvgPool2d(2)
        )

    def forward(self, x):
        return self.main_path(x) + self.skip(x)
