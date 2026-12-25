"""Independent, randomly initialized 11-class mobile/axial-attention candidate.

Input is RGB01 float32 NCHW, normalized once inside forward with fixed public
ImageNet constants. No external parameters or changes to the local U-Net/trainer.
"""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

HEIGHT, WIDTH, CLASSES = 512, 384, 11
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _resize(x: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def _conv_bn(inputs: int, outputs: int, kernel: int = 1, stride: int = 1,
             groups: int = 1) -> nn.Sequential:
    # BN is this candidate's training design, not recovered training state.
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False),
        nn.BatchNorm2d(outputs),
    )


class _SqueezeExcite(nn.Module):
    def __init__(self, channels: int, reduced: int) -> None:
        super().__init__()
        self.reduce = nn.Conv2d(channels, reduced, 1)
        self.expand = nn.Conv2d(reduced, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.expand(F.relu(self.reduce(x.mean((2, 3), keepdim=True))))
        return x * (gate * 0.2 + 0.5).clamp(0.0, 1.0)


class _MobileBlock(nn.Module):
    def __init__(self, inputs: int, expanded: int, outputs: int, kernel: int,
                 stride: int, reduced: int, hard_swish: bool) -> None:
        super().__init__()
        self.expand = _conv_bn(inputs, expanded)
        self.depthwise = _conv_bn(expanded, expanded, kernel, stride, expanded)
        self.activation = nn.Hardswish() if hard_swish else nn.ReLU()
        self.se = _SqueezeExcite(expanded, reduced) if reduced else nn.Identity()
        self.project = _conv_bn(expanded, outputs)
        self.residual = stride == 1 and inputs == outputs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.activation(self.expand(x))
        y = self.activation(self.depthwise(y))
        y = self.project(self.se(y))
        return x + y if self.residual else y


class _AxialAttention(nn.Module):
    def __init__(self, channels: int, height: int, width: int) -> None:
        super().__init__()
        self.channels, self.heads = channels, 8
        self.scale = (channels // self.heads) ** -0.5
        self.stride = _conv_bn(channels, channels, 3, 2, channels)
        self.to_q = _conv_bn(channels, channels)
        self.to_k = _conv_bn(channels, channels)
        self.to_v = _conv_bn(channels, 2 * channels)
        self.local_dw = _conv_bn(4 * channels, 4 * channels, 3, groups=4 * channels)
        self.local_pw = _conv_bn(4 * channels, channels)
        self.encode_row = _conv_bn(2 * channels, 2 * channels)
        self.encode_column = _conv_bn(2 * channels, 2 * channels)
        self.project = _conv_bn(2 * channels, channels)
        self.row_q = nn.Parameter(torch.empty(1, channels, height))
        self.row_k = nn.Parameter(torch.empty(1, channels, height))
        self.column_q = nn.Parameter(torch.empty(1, channels, width))
        self.column_k = nn.Parameter(torch.empty(1, channels, width))
        for position in (self.row_q, self.row_k, self.column_q, self.column_k):
            nn.init.normal_(position, std=0.02)

    def _axis_attention(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                        position_q: torch.Tensor, position_k: torch.Tensor,
                        mean_axis: int) -> torch.Tensor:
        batch = q.shape[0]
        length = position_q.shape[-1]
        q = (q.mean(mean_axis) + position_q).reshape(batch * self.heads, -1, length).transpose(1, 2)
        k = (k.mean(mean_axis) + position_k).reshape(batch * self.heads, -1, length)
        v = v.mean(mean_axis).reshape(batch * self.heads, -1, length).transpose(1, 2)
        attention = (torch.bmm(q, k) * self.scale).softmax(dim=-1)
        return torch.bmm(attention, v).transpose(1, 2).reshape(batch, 2 * self.channels, length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        small = self.stride(x)
        q, k, v = self.to_q(small), self.to_k(small), self.to_v(small)
        local = self.local_pw(F.relu6(self.local_dw(torch.cat((q, k, v), dim=1))))
        row = self._axis_attention(q, k, v, self.row_q, self.row_k, -1).unsqueeze(-1)
        column = self._axis_attention(q, k, v, self.column_q, self.column_k, -2).unsqueeze(-2)
        row = self.encode_row(F.relu6(row))
        column = self.encode_column(F.relu6(column))
        gate = self.project(F.relu6(v + (row + column)))
        gate = ((gate + 3.0) / 6.0).clamp(0.0, 1.0)
        return _resize(gate * local, x.shape[-2:])


class _HybridBlock(nn.Module):
    def __init__(self, channels: int, hidden: int, height: int, width: int) -> None:
        super().__init__()
        self.attention = _AxialAttention(channels, height, width)
        self.fc1 = _conv_bn(channels, hidden)
        self.depthwise = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.fc2 = _conv_bn(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(x)
        return x + self.fc2(F.relu6(self.depthwise(self.fc1(x))))


class _Injection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed_low = _conv_bn(64, 256)
        self.gate_middle = _conv_bn(128, 256)
        self.gate_high = _conv_bn(192, 256)
        self.embed_high = _conv_bn(192, 256)

    def forward(self, low: torch.Tensor, middle: torch.Tensor,
                high: torch.Tensor) -> torch.Tensor:
        size = low.shape[-2:]
        low = self.embed_low(low)
        middle = self.gate_middle(_resize(middle, size)).sigmoid()
        high_gate = _resize(self.gate_high(high).sigmoid(), size)
        high = _resize(self.embed_high(high), size)
        return (middle * high_gate) * low + high


class BodyShapingLocalHybrid(nn.Module):
    """RGB01 [B,3,512,384] -> raw float32 [B,11,512,384] logits.

    Fixed public ImageNet mean/std normalization occurs exactly once in forward.
    Callers must not normalize again. IDs retain the local 0..10 contract, with
    no softmax or ArgMax head. All learned parameters use fresh initialization.
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.stem = nn.Sequential(_conv_bn(3, 16, 3, 2), nn.Hardswish())
        self.smb1 = nn.Sequential(
            _MobileBlock(16, 16, 16, 3, 1, 4, False),
            _MobileBlock(16, 64, 32, 3, 2, 0, False),
            _MobileBlock(32, 96, 32, 3, 1, 0, False),
        )
        self.smb2 = nn.Sequential(
            _MobileBlock(32, 128, 64, 5, 2, 32, True),
            _MobileBlock(64, 240, 64, 5, 1, 60, True),
        )
        self.smb3 = nn.Sequential(
            _MobileBlock(64, 384, 128, 5, 2, 96, True),
            _MobileBlock(128, 384, 128, 5, 1, 96, True),
        )
        self.trans1 = nn.Sequential(*(_HybridBlock(128, 256, 16, 12) for _ in range(3)))
        self.smb4 = nn.Sequential(
            _MobileBlock(128, 768, 192, 5, 2, 192, True),
            _MobileBlock(192, 768, 192, 5, 1, 192, True),
        )
        self.trans2 = nn.Sequential(*(_HybridBlock(192, 768, 8, 6) for _ in range(3)))
        self.injection = _Injection()
        self.fuse = nn.Conv2d(256, 256, 1, groups=256, bias=False)
        self.head = nn.Conv2d(256, CLASSES, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if not torch.onnx.is_in_onnx_export() and not torch.jit.is_tracing():
            if (not isinstance(image, torch.Tensor) or image.ndim != 4 or image.shape[0] < 1
                    or image.shape[1:] != (3, HEIGHT, WIDTH) or image.dtype != torch.float32):
                raise ValueError("image must be float32 [B,3,512,384], B >= 1")
            if not bool(torch.isfinite(image).all()):
                raise ValueError("image must be finite")
            if not bool(((image >= 0) & (image <= 1)).all()):
                raise ValueError("image must be RGB in [0,1]")
        low = self.smb2(self.smb1(self.stem((image - self.mean) / self.std)))
        middle = self.trans1(self.smb3(low))
        high = self.trans2(self.smb4(middle))
        logits = self.head(F.relu(self.fuse(self.injection(low, middle, high))))
        logits = _resize(logits, (HEIGHT, WIDTH))
        # Anchor fixed non-batch dimensions for the ONNX exporter after Resize.
        return _resize(logits, (HEIGHT, WIDTH)).reshape(-1, CLASSES, HEIGHT, WIDTH).float()
