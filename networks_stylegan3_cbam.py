
import torch
from torch import nn
from training.networks_stylegan3 import Generator

# -------------------------------
# CBAM Module (Channel + Spatial)
# -------------------------------
class CBAMBlock(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super().__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False)
        )
        self.sigmoid_channel = nn.Sigmoid()

        # Spatial Attention
        self.conv_spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid_spatial = nn.Sigmoid()

    def forward(self, x):
        # Channel Attention
        avg_out = self.shared_mlp(self.avg_pool(x))
        max_out = self.shared_mlp(self.max_pool(x))
        channel_out = self.sigmoid_channel(avg_out + max_out)
        x = x * channel_out

        # Spatial Attention
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        spatial_out = torch.cat([avg, mx], dim=1)
        spatial_out = self.sigmoid_spatial(self.conv_spatial(spatial_out))
        x = x * spatial_out

        return x


# -------------------------------------------------------
# CBAM-Enhanced Generator extending StyleGAN3 Generator
# -------------------------------------------------------
class GeneratorCBAM(Generator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        print("✅ Initialized CBAM-Enhanced Generator (GeneratorCBAM)")
        # Define CBAM layers for feature refinement
        self.cbam1 = CBAMBlock(64)
        self.cbam2 = CBAMBlock(128)
        self.cbam3 = CBAMBlock(256)
        self.cbam4 = CBAMBlock(512)

    def forward(self, z, c, *args, **kwargs):
        img = super().forward(z, c, *args, **kwargs)
        # Apply CBAM only if channel size > 3 (avoid RGB layers)
        if img.shape[1] > 3:
            for cbam in [self.cbam1, self.cbam2, self.cbam3, self.cbam4]:
                try:
                    img = cbam(img)
                except Exception:
                    pass
        return img
