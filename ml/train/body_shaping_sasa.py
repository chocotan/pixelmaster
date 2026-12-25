"""Independent, randomly initialized residual-IN/SASA body flow candidate."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from body_shaping import CONDITIONS, SIZE


def _conv(inputs: int, outputs: int, kernel: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2),
        nn.InstanceNorm2d(outputs, eps=1e-5, affine=False, track_running_stats=False),
        nn.LeakyReLU(0.01),
    )


class _ResidualStage(nn.Module):
    def __init__(self, inputs: int, channels: int) -> None:
        super().__init__()
        self.first = nn.Sequential(_conv(inputs, 2 * channels, 1), _conv(2 * channels, channels, 3))
        self.residual = nn.Sequential(_conv(channels, 2 * channels, 1), _conv(2 * channels, channels, 3))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.first(x)
        return z + self.residual(z)


class SASA(nn.Module):
    """Per-sample centered sigmoid attention, with an initially closed residual gate."""

    def __init__(self) -> None:
        super().__init__()
        self.query = nn.Conv2d(512, 64, 1)
        self.key = nn.Conv2d(512, 64, 1)
        self.value = nn.Conv2d(512, 512, 1)
        self.gamma = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        query = self.query(x).flatten(2).transpose(1, 2)
        key = self.key(x).flatten(2)
        energy = torch.bmm(query, key)
        attention = torch.sigmoid(energy - energy.mean(dim=(1, 2), keepdim=True))
        value = self.value(x).flatten(2)
        mixed = torch.bmm(value, attention.transpose(1, 2)).reshape_as(x)
        return x + self.gamma * mixed


class BodyShapingSASA(nn.Module):
    """Fixed 256² flow ABI; categorical conditioning enters only after attention."""

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = _ResidualStage(3 + 14, 64)
        self.enc2 = _ResidualStage(64, 128)
        self.enc3 = _ResidualStage(128, 256)
        self.enc4 = _ResidualStage(256, 512)
        self.down1 = nn.Conv2d(64, 64, 3, stride=2, padding=1, groups=64, bias=False)
        self.down2 = nn.Conv2d(128, 128, 3, stride=2, padding=1, groups=128, bias=False)
        self.down3 = nn.Conv2d(256, 256, 3, stride=2, padding=1, groups=256, bias=False)
        self.attention = SASA()
        self.dec1 = _conv(512 + CONDITIONS, 256, 3)
        self.dec2 = _conv(256, 128, 3)
        self.dec3 = _conv(128 + 128, 128, 3)
        self.dec4 = _conv(128, 64, 3)
        self.dec5 = _conv(64, 2, 3)
        self.head = nn.Conv2d(2, 2, 3, padding=1)

    def forward(
        self, image: torch.Tensor, skeleton: torch.Tensor, condition: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.onnx.is_in_onnx_export() and not torch.jit.is_tracing():
            if not all(isinstance(value, torch.Tensor) for value in (image, skeleton, condition)):
                raise ValueError("image, skeleton and condition must be tensors")
            batch = image.shape[0] if image.ndim == 4 else 0
            if batch < 1 or image.shape != (batch, 3, SIZE, SIZE):
                raise ValueError("image must be float32 [B,3,256,256], B >= 1")
            if skeleton.shape != (batch, 14, SIZE, SIZE):
                raise ValueError("skeleton must be float32 [B,14,256,256]")
            if condition.shape != (batch,) or condition.dtype != torch.int64:
                raise ValueError("condition must be int64 [B]")
            if image.device != skeleton.device or image.device != condition.device:
                raise ValueError("image, skeleton and condition must be on the same device")
            for name, value in (("image", image), ("skeleton", skeleton)):
                if value.dtype != torch.float32:
                    raise ValueError(f"{name} must be float32")
                if not bool(torch.isfinite(value).all()):
                    raise ValueError(f"{name} must be finite")
                if not bool(((value >= 0) & (value <= 1)).all()):
                    raise ValueError(f"{name} must be in [0,1]")
            if not bool(((condition >= 0) & (condition < CONDITIONS)).all()):
                raise ValueError("condition must contain only 0, 1, 2")
        x = self.enc1(torch.cat((image, skeleton), dim=1))
        skip = self.enc2(self.down1(x))
        x = self.enc3(self.down2(skip))
        x = self.attention(self.enc4(self.down3(x)))
        categorical = F.one_hot(condition, num_classes=CONDITIONS).to(x.dtype)
        categorical = categorical[:, :, None, None].expand(-1, -1, 32, 32)
        x = self.dec1(torch.cat((x, categorical), dim=1))
        x = self.dec2(F.interpolate(x, size=(64, 64), mode="bicubic", align_corners=True))
        x = self.dec3(torch.cat((
            F.interpolate(x, size=(128, 128), mode="bicubic", align_corners=True), skip,
        ), dim=1))
        x = self.dec4(x)
        x = self.dec5(F.interpolate(x, size=(SIZE, SIZE), mode="bicubic", align_corners=True))
        return self.head(x).float()
