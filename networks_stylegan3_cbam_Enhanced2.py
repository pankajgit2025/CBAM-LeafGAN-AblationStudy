# training/networks_stylegan3_cbam.py
# ---------------------------------------------------------------------------
# CBAM-enhanced StyleGAN3 Generator. Lives inside the `training/` package
# alongside networks_stylegan3.py, and is referenced from train.py as
# 'training.networks_stylegan3_cbam.Generator'.
#
# Supports an `attn_mode` switch so the SAME file drives your full ablation
# sweep (Reviewer #1 comment 2 / Reviewer #2 comment 4) without code edits:
#   attn_mode='none'    -> behaves exactly like vanilla StyleGAN3
#   attn_mode='channel' -> channel-attention only
#   attn_mode='spatial' -> spatial-attention only
#   attn_mode='cbam'    -> full CBAM (channel -> spatial), proposed method
# ---------------------------------------------------------------------------

import numpy as np
import torch
import torch.nn as nn
from torch_utils import persistence, misc

from training.networks_stylegan3 import (
    FullyConnectedLayer,
    MappingNetwork,
    SynthesisInput,
    SynthesisLayer,
)

#----------------------------------------------------------------------------
# CBAM building blocks
#----------------------------------------------------------------------------

@persistence.persistent_class
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=True),
        )

    def forward(self, x):
        dtype = x.dtype
        x32 = x.to(torch.float32)
        avg_out = self.mlp(self.avg_pool(x32))
        max_out = self.mlp(self.max_pool(x32))
        return torch.sigmoid(avg_out + max_out).to(dtype)


@persistence.persistent_class
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        dtype = x.dtype
        x32 = x.to(torch.float32)
        avg_out = torch.mean(x32, dim=1, keepdim=True)
        max_out, _ = torch.max(x32, dim=1, keepdim=True)
        cat = torch.cat([avg_out, max_out], dim=1)
        return torch.sigmoid(self.conv(cat)).to(dtype)


@persistence.persistent_class
class CBAM(nn.Module):
    """
    attn_mode controls which gates are active:
      'channel' -> only channel attention
      'spatial' -> only spatial attention
      'cbam'    -> channel then spatial (full CBAM)
    Zero-initialized `gamma` -> starts as a no-op, learns how much to use.
    """
    def __init__(self, channels, attn_mode='cbam', reduction=8, spatial_kernel=7, max_strength=1.0):
        super().__init__()
        assert attn_mode in ('channel', 'spatial', 'cbam')
        assert 0.0 < max_strength <= 1.0
        self.attn_mode = attn_mode
        self.max_strength = max_strength
        self.channel_attn = ChannelAttention(channels, reduction) if attn_mode in ('channel', 'cbam') else None
        self.spatial_attn = SpatialAttention(spatial_kernel) if attn_mode in ('spatial', 'cbam') else None
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        # Apply the selected attention gate(s) sequentially to get the
        # refined feature map, then blend it back with a learned residual
        # weight so training starts as a no-op (gamma == 0) and only
        # deviates from vanilla StyleGAN3 as far as it proves useful.
        #
        # gamma is passed through tanh so its effective influence is always
        # bounded in [-1, 1], then further scaled by `max_strength` (<=1),
        # giving a genuine intensity dial rather than just an on/off switch:
        # even if a block's gamma fully saturates during training, its
        # maximum possible contribution is capped at max_strength of the
        # full refined signal. This is useful when CBAM's full-strength
        # behavior is found to introduce unwanted structural artifacts
        # (e.g. multi-lobed branching from spatial attention) but some
        # reduced-intensity version of the same mechanism is still desired,
        # rather than removing the component entirely via attn_mode.
        refined = x
        if self.channel_attn is not None:
            refined = refined * self.channel_attn(refined)
        if self.spatial_attn is not None:
            refined = refined * self.spatial_attn(refined)
        bounded_gamma = self.max_strength * torch.tanh(self.gamma)
        return x + bounded_gamma * (refined - x)

    def gamma_value(self):
        """Read out the learned residual weight (post-tanh, in [-1, 1]) --
        useful diagnostic for the ablation study: a value near 0 at
        convergence means this block's attention wasn't found useful at
        that resolution; a value near 1 means it's fully engaged."""
        return float(torch.tanh(self.gamma).detach().cpu().item())


#----------------------------------------------------------------------------
# CBAM-aware Synthesis Network
#----------------------------------------------------------------------------

@persistence.persistent_class
class SynthesisNetwork(nn.Module):
    def __init__(self,
        w_dim,
        img_resolution,
        img_channels,
        channel_base=32768,
        channel_max=512,
        num_layers=14,
        num_critical=2,
        first_cutoff=2,
        first_stopband=2**2.1,
        last_stopband_rel=2**0.3,
        margin_size=10,
        output_scale=0.25,
        num_fp16_res=4,
        attn_mode='cbam',              # 'none' | 'channel' | 'spatial' | 'cbam'
        cbam_channels=None,            # match layers by out_channels (use when channel width varies across layers)
        cbam_resolutions=(84, 148, 276),  # match layers by out_size (use when channel_max is small/uniform, e.g. 64)
        cbam_reduction=8,
        cbam_spatial_kernel=7,
        cbam_max_strength=1.0,         # cap on CBAM's max influence (0 < x <= 1); lower = more toned-down
        cbam_allow_critical=False,     # allow CBAM on the final critically-sampled layers? (default: no)
        **layer_kwargs,
    ):
        super().__init__()
        assert attn_mode in ('none', 'channel', 'spatial', 'cbam')
        self.w_dim = w_dim
        self.num_ws = num_layers + 2
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.num_layers = num_layers
        self.num_critical = num_critical
        self.margin_size = margin_size
        self.output_scale = output_scale
        self.num_fp16_res = num_fp16_res
        self.attn_mode = attn_mode

        last_cutoff = self.img_resolution / 2
        last_stopband = last_cutoff * last_stopband_rel
        exponents = np.minimum(np.arange(self.num_layers + 1) / (self.num_layers - self.num_critical), 1)
        cutoffs = first_cutoff * (last_cutoff / first_cutoff) ** exponents
        stopbands = first_stopband * (last_stopband / first_stopband) ** exponents

        sampling_rates = np.exp2(np.ceil(np.log2(np.minimum(stopbands * 2, self.img_resolution))))
        half_widths = np.maximum(stopbands, sampling_rates / 2) - cutoffs
        sizes = sampling_rates + self.margin_size * 2
        sizes[-2:] = self.img_resolution
        channels = np.rint(np.minimum((channel_base / 2) / cutoffs, channel_max))
        channels[-1] = self.img_channels

        self.input = SynthesisInput(
            w_dim=self.w_dim, channels=int(channels[0]), size=int(sizes[0]),
            sampling_rate=sampling_rates[0], bandwidth=cutoffs[0])

        self.layer_names = []
        self.cbam_names = {}

        for idx in range(self.num_layers + 1):
            prev = max(idx - 1, 0)
            is_torgb = (idx == self.num_layers)
            is_critically_sampled = (idx >= self.num_layers - self.num_critical)
            use_fp16 = (sampling_rates[idx] * (2 ** self.num_fp16_res) > self.img_resolution)

            layer = SynthesisLayer(
                w_dim=self.w_dim, is_torgb=is_torgb, is_critically_sampled=is_critically_sampled, use_fp16=use_fp16,
                in_channels=int(channels[prev]), out_channels=int(channels[idx]),
                in_size=int(sizes[prev]), out_size=int(sizes[idx]),
                in_sampling_rate=int(sampling_rates[prev]), out_sampling_rate=int(sampling_rates[idx]),
                in_cutoff=cutoffs[prev], out_cutoff=cutoffs[idx],
                in_half_width=half_widths[prev], out_half_width=half_widths[idx],
                **layer_kwargs)
            name = f'L{idx}_{layer.out_size[0]}_{layer.out_channels}'
            setattr(self, name, layer)
            self.layer_names.append(name)

            # --- CBAM insertion point ---
            # Two matching modes are supported, because whether channel
            # width or resolution is the meaningful selector depends on your
            # config:
            #   - cbam_channels: use when channel width actually VARIES
            #     across layers (typical of larger channel_max configs).
            #   - cbam_resolutions: use when channel_max is small/uniform
            #     (e.g. channel_max=64, as in memory-constrained Colab runs)
            #     -- in that case every layer has the same channel count, so
            #     filtering by out_size (resolution) is what actually
            #     achieves selective mid-network placement.
            # If both are set, a layer matches if EITHER condition is true.
            # Critically-sampled final layers and ToRGB stay excluded by
            # default regardless of which selector is used, for the same
            # reasons discussed earlier (preserving StyleGAN3's alias-free
            # strength where it matters most).
            layer_out_size = int(layer.out_size[0])
            matches_channels = (cbam_channels is not None) and (int(channels[idx]) in cbam_channels)
            matches_resolution = (cbam_resolutions is not None) and (layer_out_size in cbam_resolutions)
            attach_cbam = (
                self.attn_mode != 'none'
                and (not is_torgb)
                and (not is_critically_sampled or cbam_allow_critical)
                and (matches_channels or matches_resolution)
            )
            if attach_cbam:
                cbam_name = f'CBAM_{name}'
                setattr(self, cbam_name, CBAM(
                    int(channels[idx]), attn_mode=self.attn_mode,
                    reduction=cbam_reduction, spatial_kernel=cbam_spatial_kernel,
                    max_strength=cbam_max_strength))
                self.cbam_names[name] = cbam_name
            else:
                self.cbam_names[name] = None

    def forward(self, ws, **layer_kwargs):
        misc.assert_shape(ws, [None, self.num_ws, self.w_dim])
        ws = ws.to(torch.float32).unbind(dim=1)
        x = self.input(ws[0])
        for name, w in zip(self.layer_names, ws[1:]):
            x = getattr(self, name)(x, w, **layer_kwargs)
            cbam_name = self.cbam_names[name]
            if cbam_name is not None:
                x = getattr(self, cbam_name)(x)
        if self.output_scale != 1:
            x = x * self.output_scale
        misc.assert_shape(x, [None, self.img_channels, self.img_resolution, self.img_resolution])
        x = x.to(torch.float32)
        return x

    def cbam_gammas(self):
        """Returns {layer_name: gamma_value} for logging/diagnostics."""
        out = {}
        for name, cbam_name in self.cbam_names.items():
            if cbam_name is not None:
                out[cbam_name] = getattr(self, cbam_name).gamma_value()
        return out

    def extra_repr(self):
        return '\n'.join([
            f'w_dim={self.w_dim:d}, num_ws={self.num_ws:d},',
            f'img_resolution={self.img_resolution:d}, img_channels={self.img_channels:d},',
            f'num_layers={self.num_layers:d}, num_critical={self.num_critical:d},',
            f'attn_mode={self.attn_mode}'])


#----------------------------------------------------------------------------
# Generator (this is what train.py actually instantiates)
#----------------------------------------------------------------------------

@persistence.persistent_class
class Generator(nn.Module):
    def __init__(self,
        z_dim,
        c_dim,
        w_dim,
        img_resolution,
        img_channels,
        mapping_kwargs={},
        **synthesis_kwargs,   # includes attn_mode, cbam_channels, cbam_reduction, channel_base, etc.
    ):
        super().__init__()
        self.z_dim = z_dim
        self.c_dim = c_dim
        self.w_dim = w_dim
        self.img_resolution = img_resolution
        self.img_channels = img_channels
        self.synthesis = SynthesisNetwork(
            w_dim=w_dim, img_resolution=img_resolution, img_channels=img_channels, **synthesis_kwargs)
        self.num_ws = self.synthesis.num_ws
        self.mapping = MappingNetwork(z_dim=z_dim, c_dim=c_dim, w_dim=w_dim, num_ws=self.num_ws, **mapping_kwargs)

    def forward(self, z, c, truncation_psi=1, truncation_cutoff=None, update_emas=False, **synthesis_kwargs):
        ws = self.mapping(z, c, truncation_psi=truncation_psi, truncation_cutoff=truncation_cutoff, update_emas=update_emas)
        img = self.synthesis(ws, update_emas=update_emas, **synthesis_kwargs)
        return img
