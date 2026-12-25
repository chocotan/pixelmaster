"""Conditional body flow models sharing the fixed body_shaping_v1 ABI."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

SIZE = 256
CONDITIONS = 3
DEFAULT_ARCHITECTURE = "conditional_conv_gn_unet_v1"
SASA_ARCHITECTURE = "conditional_in_sasa_v2"


def checkpoint_architecture(metadata: dict) -> str:
    """Only metadata without an architecture identifies the legacy U-Net."""
    contract = metadata.get("contract", {})
    if not isinstance(contract, dict):
        raise ValueError("checkpoint contract must be an object")
    declared = [source[key] for source, key in (
        (contract, "architecture"), (metadata, "architecture"), (metadata, "actual_architecture"),
    ) if key in source]
    for architecture in declared:
        if not isinstance(architecture, str) or architecture not in (DEFAULT_ARCHITECTURE, SASA_ARCHITECTURE):
            raise ValueError(f"unknown body shaping architecture: {architecture!r}")
    if declared and any(value != declared[0] for value in declared):
        raise ValueError("checkpoint architecture metadata mismatch")
    return declared[0] if declared else DEFAULT_ARCHITECTURE


def build_body_shaping(architecture: str = DEFAULT_ARCHITECTURE) -> nn.Module:
    if architecture == DEFAULT_ARCHITECTURE:
        model = BodyShapingUNet()
    elif architecture == SASA_ARCHITECTURE:
        # SASA imports SIZE/CONDITIONS from this module.
        from body_shaping_sasa import BodyShapingSASA
        model = BodyShapingSASA()
    else:
        raise ValueError(f"unknown body shaping architecture: {architecture!r}")
    model.architecture = architecture
    return model


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1),
        nn.GroupNorm(8, outputs),
        nn.LeakyReLU(0.1),
        nn.Conv2d(outputs, outputs, 3, padding=1),
        nn.GroupNorm(8, outputs),
        nn.LeakyReLU(0.1),
    )


class BodyShapingUNet(nn.Module):
    """Predict raw two-channel displacement; conditions are categorical, not strength."""

    architecture = DEFAULT_ARCHITECTURE

    def __init__(self) -> None:
        super().__init__()
        self.enc1 = _block(3 + 14 + CONDITIONS, 24)
        self.enc2 = _block(24, 48)
        self.enc3 = _block(48, 96)
        self.enc4 = _block(96, 192)
        self.middle = nn.Sequential(
            _block(192, 256),
            nn.Conv2d(256, 256, 3, padding=2, dilation=2),
            nn.LeakyReLU(0.1),
        )
        self.dec4 = _block(256 + 192, 192)
        self.dec3 = _block(192 + 96, 96)
        self.dec2 = _block(96 + 48, 48)
        self.dec1 = _block(48 + 24, 24)
        self.head = nn.Conv2d(24, 2, 1)

    def forward(
        self, image: torch.Tensor, skeleton: torch.Tensor, condition: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.onnx.is_in_onnx_export() and not torch.jit.is_tracing():
            batch = image.shape[0] if image.ndim == 4 else 0
            if batch < 1 or image.shape != (batch, 3, SIZE, SIZE):
                raise ValueError("image must be float32 [B,3,256,256], B >= 1")
            if skeleton.shape != (batch, 14, SIZE, SIZE):
                raise ValueError("skeleton must be float32 [B,14,256,256]")
            if image.dtype != torch.float32 or skeleton.dtype != torch.float32:
                raise ValueError("image and skeleton must be float32")
            if condition.shape != (batch,) or condition.dtype != torch.int64:
                raise ValueError("condition must be int64 [B]")
            if not bool(((condition >= 0) & (condition < CONDITIONS)).all()):
                raise ValueError("condition must contain only 0, 1, 2")
        categorical = F.one_hot(condition, num_classes=CONDITIONS).to(image.dtype)
        categorical = categorical[:, :, None, None].expand(-1, -1, SIZE, SIZE)
        x1 = self.enc1(torch.cat((image, skeleton, categorical), dim=1))
        x2 = self.enc2(F.max_pool2d(x1, 2))
        x3 = self.enc3(F.max_pool2d(x2, 2))
        x4 = self.enc4(F.max_pool2d(x3, 2))
        x = self.middle(F.max_pool2d(x4, 2))
        x = self.dec4(torch.cat((F.interpolate(x, size=x4.shape[-2:], mode="nearest"), x4), 1))
        x = self.dec3(torch.cat((F.interpolate(x, size=x3.shape[-2:], mode="nearest"), x3), 1))
        x = self.dec2(torch.cat((F.interpolate(x, size=x2.shape[-2:], mode="nearest"), x2), 1))
        x = self.dec1(torch.cat((F.interpolate(x, size=x1.shape[-2:], mode="nearest"), x1), 1))
        return self.head(x)
