"""From-scratch 11-ID local segmentation U-Net; no imported model or weights."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F

from body_shaping_local_hybrid import BodyShapingLocalHybrid

ARCHITECTURE_V1 = "local_standard_conv_gn_unet_v1"
ARCHITECTURE_HYBRID = "local_mobile_axial_hybrid_v2"

HEIGHT, WIDTH, CLASSES = 512, 384, 11
MEAN = (123.675 / 255, 116.28 / 255, 103.53 / 255)
STD = (58.395 / 255, 57.12 / 255, 57.375 / 255)


def _block(inputs: int, outputs: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.GroupNorm(8, outputs), nn.LeakyReLU(0.1),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.GroupNorm(8, outputs), nn.LeakyReLU(0.1),
    )


class BodyShapingLocalUNet(nn.Module):
    """RGB01 [B,3,512,384] -> raw float32 logits [B,11,512,384]."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD, dtype=torch.float32).view(1, 3, 1, 1))
        self.enc1 = _block(3, 24)
        self.enc2 = _block(24, 48)
        self.enc3 = _block(48, 96)
        self.enc4 = _block(96, 192)
        self.middle = _block(192, 256)
        self.dec4 = _block(256 + 192, 192)
        self.dec3 = _block(192 + 96, 96)
        self.dec2 = _block(96 + 48, 48)
        self.dec1 = _block(48 + 24, 24)
        self.head = nn.Conv2d(24, CLASSES, 1)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if not torch.onnx.is_in_onnx_export() and not torch.jit.is_tracing():
            batch = image.shape[0] if image.ndim == 4 else 0
            if batch < 1 or image.shape != (batch, 3, HEIGHT, WIDTH) or image.dtype != torch.float32:
                raise ValueError("image must be float32 [B,3,512,384], B >= 1")
            if not bool(torch.isfinite(image).all()):
                raise ValueError("image must be finite")
            if not bool(((image >= 0) & (image <= 1)).all()):
                raise ValueError("image must be RGB in [0,1]")
        x1 = self.enc1((image - self.mean) / self.std)
        x2 = self.enc2(F.max_pool2d(x1, 2))
        x3 = self.enc3(F.max_pool2d(x2, 2))
        x4 = self.enc4(F.max_pool2d(x3, 2))
        x = self.middle(F.max_pool2d(x4, 2))
        x = self.dec4(torch.cat((F.interpolate(x, size=x4.shape[-2:], mode="nearest"), x4), 1))
        x = self.dec3(torch.cat((F.interpolate(x, size=x3.shape[-2:], mode="nearest"), x3), 1))
        x = self.dec2(torch.cat((F.interpolate(x, size=x2.shape[-2:], mode="nearest"), x2), 1))
        x = self.dec1(torch.cat((F.interpolate(x, size=x1.shape[-2:], mode="nearest"), x1), 1))
        return self.head(x)


MODEL_TYPES = {ARCHITECTURE_V1: BodyShapingLocalUNet, ARCHITECTURE_HYBRID: BodyShapingLocalHybrid}


def validate_architecture(architecture: str) -> str:
    if not isinstance(architecture, str) or architecture not in MODEL_TYPES:
        raise ValueError(f"unknown local architecture: {architecture!r}")
    return architecture


def architecture_from_metadata(metadata: dict) -> str:
    """Legacy records without architecture identify v1; explicit fields must agree."""
    if not isinstance(metadata, dict):
        raise ValueError("local architecture metadata must be an object")
    declared = [metadata[key] for key in ("architecture", "actual_architecture") if key in metadata]
    for key in ("contract", "args"):
        if key in metadata:
            if not isinstance(metadata[key], dict):
                raise ValueError(f"local {key} metadata must be an object")
            if "architecture" in metadata[key]:
                declared.append(metadata[key]["architecture"])
    architecture = validate_architecture(declared[0]) if declared else ARCHITECTURE_V1
    for value in declared:
        if validate_architecture(value) != architecture:
            raise ValueError("conflicting local architecture metadata")
    if "scripts" in metadata:
        scripts = metadata["scripts"]
        if not isinstance(scripts, dict):
            raise ValueError("local scripts metadata must be an object")
        expected = {"body_shaping_local.py", "train_body_shaping_local.py"}
        if architecture == ARCHITECTURE_HYBRID:
            expected.add("body_shaping_local_hybrid.py")
        if set(scripts) != expected:
            raise ValueError("local architecture/source metadata mismatch")
    return architecture


def build_model(architecture: str = ARCHITECTURE_V1) -> nn.Module:
    """Fresh own initialization only; checkpoint loading stays with the caller."""
    return MODEL_TYPES[validate_architecture(architecture)]()
