"""Randomly initialized numeric branch student; no demographic class names."""
from __future__ import annotations

import torch
from torch import nn

SIZE = 96
ARCHITECTURE = "body_condition_conv_bn_24_48_96_192_v1"
SPATIAL_ARCHITECTURE = "shufflenetv2_spatial_v2"


def condition_architecture(metadata: dict) -> str:
    """Checkpoint/run/config selector; absent legacy architecture means v1 only."""
    if not isinstance(metadata, dict) or not isinstance(metadata.get("contract", {}), dict):
        raise ValueError("condition metadata/contract must be dictionaries")
    contract = metadata.get("contract", {})
    architecture = contract.get("architecture", metadata.get("architecture", ARCHITECTURE))
    if "architecture" in metadata and metadata["architecture"] != architecture:
        raise ValueError("conflicting condition architecture metadata")
    if architecture not in (ARCHITECTURE, SPATIAL_ARCHITECTURE):
        raise ValueError(f"unknown condition architecture: {architecture!r}")
    return architecture


def validate_image(image: torch.Tensor) -> None:
    if not torch.onnx.is_in_onnx_export() and not torch.jit.is_tracing():
        if image.ndim != 4 or image.shape[0] < 1 or image.shape[1:] != (3, SIZE, SIZE):
            raise ValueError("image must be float32 [B,3,96,96], B>=1")
        if image.dtype != torch.float32 or not torch.isfinite(image).all():
            raise ValueError("image must be finite float32")
        if bool(((image < 0) | (image > 1)).any()):
            raise ValueError("image must be RGB01")


def raw_class(logits: torch.Tensor) -> torch.Tensor:
    """SDK raw 0/1: strict g1>g0, ties choose 0. Validity is a separate flag."""
    if logits.ndim < 1 or logits.shape[-1] != 2 or not torch.isfinite(logits).all():
        raise ValueError("expected finite two-way logits")
    return (logits[..., 1] > logits[..., 0]).to(torch.int64)


def body_condition(logits: torch.Tensor) -> torch.Tensor:
    """Map valid raw logits to body_shaping_v1 ordinary condition: 1 - rawclass."""
    return 1 - raw_class(logits)


class BodyConditionNet(nn.Module):
    """RGB01 image[B,3,96,96] -> float32 logits[B,2], freshly initialized."""

    architecture = ARCHITECTURE

    def __init__(self) -> None:
        super().__init__()
        layers = []
        channels = 3
        for outputs in (24, 48, 96, 192):
            layers.extend((nn.Conv2d(channels, outputs, 3, stride=2, padding=1, bias=False),
                           nn.BatchNorm2d(outputs), nn.ReLU(inplace=True)))
            channels = outputs
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(192, 2)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        validate_image(image)
        return self.classifier(self.pool(self.features(image)).flatten(1)).float()


class BodyConditionSpatialNet(nn.Module):
    """ShuffleNetV2 encoder without pooling; keep CHW 128x6x6 for Linear(4608,2)."""

    architecture = SPATIAL_ARCHITECTURE

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import shufflenet_v2_x1_0

        backbone = shufflenet_v2_x1_0(weights=None)
        self.conv1 = backbone.conv1
        self.stage2 = backbone.stage2
        self.stage3 = backbone.stage3
        self.stage4 = backbone.stage4
        self.reduce = nn.Sequential(nn.Conv2d(464, 128, 1, bias=False),
                                    nn.BatchNorm2d(128), nn.ReLU(inplace=True))
        self.classifier = nn.Linear(128 * 6 * 6, 2)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        validate_image(image)
        features = self.reduce(self.stage4(self.stage3(self.stage2(self.conv1(image)))))
        return self.classifier(features.flatten(1)).float()


def build_body_condition(architecture: str = ARCHITECTURE) -> nn.Module:
    architecture = condition_architecture({"architecture": architecture})
    if architecture == ARCHITECTURE:
        return BodyConditionNet()
    return BodyConditionSpatialNet()
