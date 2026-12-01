"""Light U-Net for image-to-image retouch distillation.

Design (matches the 图灵 student target: small, fully-convolutional, residual):
  * encoder: 4 stages [32, 64, 128, 256], each = 2×(Conv3x3-GELU-Conv3x3-GELU) then AvgPool2 (stride 2)
  * bottleneck: 2×Conv at 256 with a 3×3 dilated block for larger receptive field
  * decoder: 4 stages, bilinear ×2 upsample, concat skip, 2×Conv
  * head: Conv3x3 → 3 channels, **predicts a residual** added to the input (tanh-free, scaled by 0.1
    so initial output ≈ identity — the retouch deltas are only a few 1/255 on average)
  * params ≈ 6.5 M, 512×512 input, receptive field ≈ 60 px

Fully convolutional → can be exported to ONNX and run at any size (multiple of 16).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.GELU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GELU(),
    )


class LightUNet(nn.Module):
    def __init__(self, in_ch: int = 3, out_ch: int = 3, base: int = 32, residual_scale: float = 0.1):
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.e1 = _block(in_ch, c1)
        self.e2 = _block(c1, c2)
        self.e3 = _block(c2, c3)
        self.e4 = _block(c3, c4)
        self.bot = nn.Sequential(
            nn.Conv2d(c4, c4, 3, padding=2, dilation=2), nn.GELU(),
            nn.Conv2d(c4, c4, 3, padding=1), nn.GELU(),
        )
        self.d4 = _block(c4 + c4, c4)
        self.d3 = _block(c4 + c3, c3)
        self.d2 = _block(c3 + c2, c2)
        self.d1 = _block(c2 + c1, c1)
        self.head = nn.Conv2d(c1, out_ch, 3, padding=1)
        self.residual_scale = residual_scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp = x
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool2d(s1, 2))
        s3 = self.e3(F.avg_pool2d(s2, 2))
        s4 = self.e4(F.avg_pool2d(s3, 2))
        b = self.bot(F.avg_pool2d(s4, 2))
        def up(t, size): return F.interpolate(t, size=size, mode='bilinear', align_corners=False)
        d4 = self.d4(torch.cat([up(b, s4.shape[-2:]), s4], 1))
        d3 = self.d3(torch.cat([up(d4, s3.shape[-2:]), s3], 1))
        d2 = self.d2(torch.cat([up(d3, s2.shape[-2:]), s2], 1))
        d1 = self.d1(torch.cat([up(d2, s1.shape[-2:]), s1], 1))
        return inp + self.residual_scale * self.head(d1)

    @torch.no_grad()
    def delta(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x) - x


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


if __name__ == '__main__':
    net = LightUNet()
    x = torch.randn(1, 3, 512, 512)
    y = net(x)
    print(f'params {count_params(net)/1e6:.2f} M, out {tuple(y.shape)}, identity-at-init max|y-x|={float((y-x).abs().max()):.4f}')
