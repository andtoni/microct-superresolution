#!/usr/bin/env python3
"""
sr_baselines.py -- baseline 3D SR networks trained under the identical protocol as SR3DNet
(pre-upsampled input on the HR grid, global residual, same loss, sampler, splits).

  srcnn  3D SRCNN (Dong 2016 style, 5-1-3 kernels in 3D, residual)
  edsr   3D EDSR (16 residual blocks, 64 ch, residual scaling 0.1, no attention)
  unet   3D U-Net SR (MONAI BasicUNet, residual)
  swin   3D Swin transformer SR (MONAI SwinUNETR, residual). Stands in for the 2.5D SwinIR
         baseline in the plan; it is a true 3D transformer, so no slice-stacking artefacts.
  gan    ESRGAN-style: SR3DNet generator + 3D PatchGAN discriminator (adversarial + L1 + edge).
         No perceptual (VGG) term: no pretrained 3D feature network exists for micro-CT.
"""
from __future__ import annotations
import torch
import torch.nn as nn

from sr_model import SR3DNet


class SRCNN3D(nn.Module):
    def __init__(self, c1=64, c2=32):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(1, c1, 5, padding=2), nn.ReLU(inplace=True),
            nn.Conv3d(c1, c2, 1), nn.ReLU(inplace=True),
            nn.Conv3d(c2, 1, 3, padding=1))

    def forward(self, x):
        return x + self.body(x)


class _ResBlock(nn.Module):
    def __init__(self, c, scale=0.1):
        super().__init__()
        self.body = nn.Sequential(nn.Conv3d(c, c, 3, padding=1), nn.ReLU(inplace=True),
                                  nn.Conv3d(c, c, 3, padding=1))
        self.scale = scale

    def forward(self, x):
        return x + self.scale * self.body(x)


class EDSR3D(nn.Module):
    def __init__(self, c=64, n_blocks=16):
        super().__init__()
        self.head = nn.Conv3d(1, c, 3, padding=1)
        self.body = nn.Sequential(*[_ResBlock(c) for _ in range(n_blocks)],
                                  nn.Conv3d(c, c, 3, padding=1))
        self.tail = nn.Conv3d(c, 1, 3, padding=1)

    def forward(self, x):
        f = self.head(x)
        return x + self.tail(self.body(f) + f)


class UNetSR(nn.Module):
    def __init__(self):
        super().__init__()
        from monai.networks.nets import BasicUNet
        self.net = BasicUNet(spatial_dims=3, in_channels=1, out_channels=1,
                             features=(32, 32, 64, 128, 256, 32))

    def forward(self, x):
        return x + self.net(x)


class SwinSR(nn.Module):
    def __init__(self, feature_size=24):
        super().__init__()
        from monai.networks.nets import SwinUNETR
        try:
            self.net = SwinUNETR(in_channels=1, out_channels=1, feature_size=feature_size,
                                 spatial_dims=3, use_checkpoint=True)
        except TypeError:   # older MONAI needs img_size
            self.net = SwinUNETR(img_size=(64, 64, 64), in_channels=1, out_channels=1,
                                 feature_size=feature_size, spatial_dims=3, use_checkpoint=True)

    def forward(self, x):
        return x + self.net(x)


class PatchDisc3D(nn.Module):
    """3D PatchGAN discriminator (spectral norm for stability)."""
    def __init__(self, c=32):
        super().__init__()
        sn = nn.utils.spectral_norm
        layers, cin = [], 1
        for i, cout in enumerate([c, 2 * c, 4 * c, 8 * c]):
            layers += [sn(nn.Conv3d(cin, cout, 4, stride=2 if i < 3 else 1, padding=1)),
                       nn.LeakyReLU(0.2, inplace=True)]
            cin = cout
        layers += [sn(nn.Conv3d(cin, 1, 3, padding=1))]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build(name, channels=64, groups=4, blocks=4):
    name = name.lower()
    if name in ("rcan", "sr3dnet", "gan"):
        return SR3DNet(channels, groups, blocks)
    if name == "srcnn":
        return SRCNN3D()
    if name == "edsr":
        return EDSR3D()
    if name == "unet":
        return UNetSR()
    if name == "swin":
        return SwinSR()
    raise ValueError(f"unknown model {name}")


def param_count(net):
    return sum(p.numel() for p in net.parameters())


if __name__ == "__main__":
    x = torch.randn(1, 1, 64, 64, 64)
    for n in ["srcnn", "edsr", "unet", "swin", "rcan"]:
        net = build(n)
        print(n, param_count(net), tuple(net(x).shape))
    print("disc", tuple(PatchDisc3D()(x).shape))
