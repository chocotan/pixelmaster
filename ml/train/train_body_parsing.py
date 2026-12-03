#!/usr/bin/env python3
"""Train v2 Global-Attention ConvNeXt-Small 29-class Body Parsing Student distilled from Sapiens2-1B + BiRefNet.

Key upgrades over v1 (`train_body_seg_student.py`):
  1. Global Self-Attention (Sapiens-style ViT reasoning at 1/32 + SegFormer SRA at 1/16)
     on top of ConvNeXt-Small + wider FPN (160ch) + High-Res RGB Edge Stem.
     Allows enclosed arm-head / arm-waist background holes to attend globally to exterior background.
  2. Trained on full-resolution `768x1024` distillation dataset (`v2-sapiens1b-hires`)
     with full-resolution `256x192` Top-3 soft-logit KD.
  3. Random Background Alpha Copy-Paste augmentation (p=0.50) using BiRefNet continuous alpha
     mattes, breaking spatial-prior shortcuts ("between arms must be clothes").
  4. Enclosed-Hole Hard Mining (6x CE weight on trapped background holes `filled_fg & ~fg`)
     + explicit Binary Foreground/Background BCE + Dice loss + Model EMA.
  5. 100% drop-in ONNX ABI matching `rust/pm-ai/src/body_parser.rs`:
     - Input:  `input`  [batch, 3, 1024, 768] float32 (ImageNet normalized)
     - Output: `output` [batch, 29, 256, 192] float32 (29-class Goliath logits)

Run on any CUDA GPU via CUDA_VISIBLE_DEVICES=0.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "ml/data/models/body_seg_29/v2-sapiens1b-hires"
RUN_DIR = ROOT / "ml/runs/body_seg_convnext29_v2"
EXPORT_ONNX = ROOT / "models/custom/body_parsing_convnext29.onnx"
VSIGN_TEST_IMG = ROOT / "example-arw/example-small.png"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
IN_H, IN_W = 1024, 768
OUT_H, OUT_W = 256, 192

SEMANTIC_GROUPS = {
    "WholePerson": set(range(1, 29)),
    "Clothes": {1, 9, 10, 13, 18, 19, 23},
    "FaceSkin": {3},
    "BodySkin": {5, 6, 7, 8, 11, 12, 14, 15, 16, 17, 20, 21, 22},
    "Hair": {4},
    "MouthTeeth": {24, 25, 26, 27, 28},
}


class OnnxAdaptiveAvgPool2d(nn.Module):
    """Exact bit-identical drop-in for nn.AdaptiveAvgPool2d that exports cleanly to ONNX."""

    def __init__(self, out_size: int) -> None:
        super().__init__()
        self.out_size = int(out_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.out_size
        if b == 1:
            return x.mean(dim=(-2, -1), keepdim=True)
        h, w = int(x.shape[-2]), int(x.shape[-1])
        if h % b == 0 and w % b == 0:
            return F.avg_pool2d(x, kernel_size=(h // b, w // b), stride=(h // b, w // b))
        rows = []
        for i in range(b):
            y0 = (i * h) // b
            y1 = ((i + 1) * h + b - 1) // b
            row_band = x[:, :, y0:y1, :].mean(dim=-2, keepdim=True)
            cols = []
            for j in range(b):
                x0 = (j * w) // b
                x1 = ((j + 1) * w + b - 1) // b
                cols.append(row_band[:, :, :, x0:x1].mean(dim=-1, keepdim=True))
            rows.append(torch.cat(cols, dim=-1))
        return torch.cat(rows, dim=-2)


class PPM(nn.Module):
    """Pyramid Pooling Module for multi-scale context."""

    def __init__(self, in_ch: int, out_ch: int, bins: tuple[int, ...] = (1, 2, 3, 6)) -> None:
        super().__init__()
        mid = out_ch // len(bins)
        self.stages = nn.ModuleList([
            nn.Sequential(
                OnnxAdaptiveAvgPool2d(b),
                nn.Conv2d(in_ch, mid, 1, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
            )
            for b in bins
        ])
        self.fuse = nn.Sequential(
            nn.Conv2d(in_ch + mid * len(bins), out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        feats = [x] + [F.interpolate(s(x), size=(h, w), mode="bilinear", align_corners=False) for s in self.stages]
        return self.fuse(torch.cat(feats, dim=1))


def build_2d_sincos_pos_embed(h: int, w: int, dim: int) -> torch.Tensor:
    """Fixed 2D sin-cos positional embedding [1, dim, h, w] (interpolated smoothly across resolutions)."""
    assert dim % 4 == 0
    quarter = dim // 4
    omega = torch.arange(quarter, dtype=torch.float32) / float(quarter)
    omega = 1.0 / (10000.0 ** omega)
    ys = torch.arange(h, dtype=torch.float32)
    xs = torch.arange(w, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    out_y = gy.reshape(-1, 1) * omega.reshape(1, -1)
    out_x = gx.reshape(-1, 1) * omega.reshape(1, -1)
    emb = torch.cat([torch.sin(out_y), torch.cos(out_y), torch.sin(out_x), torch.cos(out_x)], dim=1)
    return emb.transpose(0, 1).reshape(1, dim, h, w)


class GlobalAttnBlock(nn.Module):
    """ONNX-clean 2D Global Multi-Head Self-Attention (optional Spatial Reduction for 1/16).

    Uses explicit Q @ K^T / sqrt(d) + softmax + V matmul for 100% deterministic ONNX opset-17 export.
    Every spatial token attends to the full image so enclosed arm-head holes directly match
    the exterior background appearance.
    """

    def __init__(self, dim: int, num_heads: int = 8, sr_ratio: int = 1, mlp_ratio: float = 2.0) -> None:
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.sr_ratio = sr_ratio

        self.norm1 = nn.GroupNorm(1, dim)
        self.q_proj = nn.Conv2d(dim, dim, 1)
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.sr_norm = nn.GroupNorm(1, dim)
        else:
            self.sr = None
            self.sr_norm = None
        self.kv_proj = nn.Conv2d(dim, dim * 2, 1)
        self.out_proj = nn.Conv2d(dim, dim, 1)

        self.norm2 = nn.GroupNorm(1, dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Conv2d(dim, hidden, 1),
            nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.GELU(),
            nn.Conv2d(hidden, dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        x_norm = self.norm1(x)
        q = self.q_proj(x_norm).reshape(b, self.num_heads, self.head_dim, h * w).transpose(-2, -1)  # [B, H, N, D]

        if self.sr is not None:
            kv_in = self.sr_norm(self.sr(x_norm))
        else:
            kv_in = x_norm
        kv = self.kv_proj(kv_in)
        k, v = torch.chunk(kv, 2, dim=1)
        n_kv = kv_in.shape[-2] * kv_in.shape[-1]
        k = k.reshape(b, self.num_heads, self.head_dim, n_kv)                  # [B, H, D, Nkv]
        v = v.reshape(b, self.num_heads, self.head_dim, n_kv).transpose(-2, -1)  # [B, H, Nkv, D]

        attn = torch.matmul(q, k) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)  # [B, H, N, D]
        out = out.transpose(-2, -1).reshape(b, c, h, w)
        x = x + self.out_proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


class ConvNeXtSmallGlobalAttnBodySeg29(nn.Module):
    """~55M param ConvNeXt-Small + Global Self-Attention (1/32 & 1/16) + High-Res Edge Stem + FPN-160."""

    def __init__(self, num_classes: int = 29, fpn_dim: int = 160, pretrained: bool = True) -> None:
        super().__init__()
        weights = tv_models.ConvNeXt_Small_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = tv_models.convnext_small(weights=weights)
        self.stage1 = nn.Sequential(backbone.features[0], backbone.features[1])  # 96,  1/4
        self.stage2 = nn.Sequential(backbone.features[2], backbone.features[3])  # 192, 1/8
        self.stage3 = nn.Sequential(backbone.features[4], backbone.features[5])  # 384, 1/16
        self.stage4 = nn.Sequential(backbone.features[6], backbone.features[7])  # 768, 1/32

        # High-resolution RGB edge stem (1/1 -> 1/2 -> 1/4) for razor-sharp hair/finger/hole boundaries
        self.edge_stem = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )

        # C5 (1/32): PPM + 2x Global Self-Attention Transformer blocks
        self.ppm = PPM(768, 256, bins=(1, 2, 3, 6))
        self.register_buffer("pos5", build_2d_sincos_pos_embed(32, 24, 256), persistent=True)
        self.attn5 = nn.Sequential(
            GlobalAttnBlock(256, num_heads=8, sr_ratio=1, mlp_ratio=2.0),
            GlobalAttnBlock(256, num_heads=8, sr_ratio=1, mlp_ratio=2.0),
        )
        self.proj5 = nn.Sequential(nn.Conv2d(256, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.GELU())

        # C4 (1/16): 1x Spatial-Reduction Global Self-Attention (every 1/16 pixel queries full image!)
        self.lat4_pre = nn.Sequential(nn.Conv2d(384, 192, 1, bias=False), nn.BatchNorm2d(192), nn.GELU())
        self.register_buffer("pos4", build_2d_sincos_pos_embed(64, 48, 192), persistent=True)
        self.attn4 = GlobalAttnBlock(192, num_heads=6, sr_ratio=2, mlp_ratio=2.0)
        self.lat4 = nn.Sequential(nn.Conv2d(192, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.GELU())

        self.lat3 = nn.Sequential(nn.Conv2d(192, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.GELU())
        self.lat2 = nn.Sequential(nn.Conv2d(96, fpn_dim, 1, bias=False), nn.BatchNorm2d(fpn_dim), nn.GELU())

        self.smooth4 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.GELU())
        self.smooth3 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.GELU())
        self.smooth2 = nn.Sequential(nn.Conv2d(fpn_dim, fpn_dim, 3, padding=1, bias=False), nn.BatchNorm2d(fpn_dim), nn.GELU())

        self.decoder_trunk = nn.Sequential(
            nn.Conv2d(fpn_dim * 4 + 64, 192, 3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
            nn.Conv2d(192, 192, 3, padding=1, bias=False),
            nn.BatchNorm2d(192),
            nn.GELU(),
        )
        self.cls_head = nn.Conv2d(192, num_classes, 1)
        # Training-only auxiliary binary FG/BG head (not exported to ONNX)
        self.fg_head = nn.Conv2d(192, 1, 1)

    def _add_pos(self, feat: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        if pos.shape[-2:] != feat.shape[-2:]:
            pos = F.interpolate(pos, size=feat.shape[-2:], mode="bilinear", align_corners=False)
        return feat + pos.to(dtype=feat.dtype)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        e2 = self.edge_stem(x)
        c2 = self.stage1(x)
        c3 = self.stage2(c2)
        c4 = self.stage3(c3)
        c5 = self.stage4(c4)

        f5 = self._add_pos(self.ppm(c5), self.pos5)
        p5 = self.proj5(self.attn5(f5))

        f4 = self._add_pos(self.lat4_pre(c4), self.pos4)
        f4 = self.attn4(f4)
        p4 = self.smooth4(self.lat4(f4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False))
        p3 = self.smooth3(self.lat3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False))
        p2 = self.smooth2(self.lat2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False))

        h, w = c2.shape[-2:]
        fused = torch.cat([
            p2,
            e2,
            F.interpolate(p3, size=(h, w), mode="bilinear", align_corners=False),
            F.interpolate(p4, size=(h, w), mode="bilinear", align_corners=False),
            F.interpolate(p5, size=(h, w), mode="bilinear", align_corners=False),
        ], dim=1)
        return self.decoder_trunk(fused)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        feat = self.forward_features(x)
        logits = self.cls_head(feat)
        if return_aux:
            return logits, self.fg_head(feat).squeeze(1)
        return logits


class ModelEMA:
    """Exponential Moving Average with step warmup so early epochs never lag behind random init."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = decay
        self.updates = 0
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            mv = msd[k]
            if v.dtype.is_floating_point:
                v.mul_(d).add_(mv.detach(), alpha=1.0 - d)
            else:
                v.copy_(mv)


def compute_enclosed_holes(fg_bin: np.ndarray) -> np.ndarray:
    """Return binary mask of background pixels completely trapped inside foreground (arm-head/waist/leg holes)."""
    if int(fg_bin.sum()) < 64:
        return np.zeros_like(fg_bin, dtype=np.uint8)
    pad = cv2.copyMakeBorder(fg_bin, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    mask = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    ff = pad.copy()
    cv2.floodFill(ff, mask, (0, 0), 2)
    holes = (ff[1:-1, 1:-1] == 0).astype(np.uint8)
    return holes


def make_synthetic_bg(h: int, w: int, donor_rgb: np.ndarray | None) -> np.ndarray:
    """Generate diverse random background for Copy-Paste augmentation."""
    r = random.random()
    if donor_rgb is not None and r < 0.62:
        dh, dw = donor_rgb.shape[:2]
        scale = random.uniform(0.55, 1.0)
        ch, cw = max(64, int(dh * scale)), max(64, int(dw * scale))
        y0 = random.randint(0, max(0, dh - ch))
        x0 = random.randint(0, max(0, dw - cw))
        bg = cv2.resize(donor_rgb[y0:y0 + ch, x0:x0 + cw], (w, h), interpolation=cv2.INTER_LINEAR)
        if random.random() < 0.5:
            bg = bg[:, ::-1].copy()
        if random.random() < 0.45:
            k = random.choice([5, 9, 15, 25])
            bg = cv2.GaussianBlur(bg, (k, k), 0)
        alpha_c = random.uniform(0.75, 1.25)
        beta_c = random.uniform(-20.0, 20.0)
        return np.clip(bg.astype(np.float32) * alpha_c + beta_c, 0, 255).astype(np.uint8)
    if r < 0.82:
        # Smooth studio/sky 2D color gradient
        c0 = np.array([random.randint(10, 245) for _ in range(3)], dtype=np.float32)
        c1 = np.array([random.randint(10, 245) for _ in range(3)], dtype=np.float32)
        if random.random() < 0.5:
            t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        else:
            t = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :, None]
        bg = c0 * (1.0 - t) + c1 * t
        return np.broadcast_to(np.clip(bg, 0, 255).astype(np.uint8), (h, w, 3)).copy()
    # High-frequency textured / bokeh / striped background (forces global texture matching!)
    base = np.full((h, w, 3), [random.randint(20, 235) for _ in range(3)], dtype=np.uint8)
    for _ in range(random.randint(6, 18)):
        col = tuple(int(random.randint(0, 255)) for _ in range(3))
        if random.random() < 0.5:
            cx, cy = random.randint(0, w - 1), random.randint(0, h - 1)
            rad = random.randint(12, max(20, w // 5))
            cv2.circle(base, (cx, cy), rad, col, -1)
        else:
            p1 = (random.randint(0, w - 1), random.randint(0, h - 1))
            p2 = (random.randint(0, w - 1), random.randint(0, h - 1))
            cv2.line(base, p1, p2, col, random.randint(4, 24))
    if random.random() < 0.6:
        base = cv2.GaussianBlur(base, (11, 11), 0)
    return base


class BodySegDatasetV2(Dataset):
    def __init__(
        self,
        data_dir: Path,
        ids: list[str],
        train: bool,
        train_hw: tuple[int, int],
        flip_map: list[int] | None = None,
        bg_swap_prob: float = 0.50,
    ) -> None:
        self.data_dir = data_dir
        self.ids = ids
        self.train = train
        self.th, self.tw = train_hw
        self.lh, self.lw = self.th // 4, self.tw // 4
        self.flip_lut = np.array(flip_map, dtype=np.uint8) if flip_map and len(flip_map) == 29 else None
        self.bg_swap_prob = bg_swap_prob

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        sid = self.ids[idx]
        bgr = cv2.imread(str(self.data_dir / "images" / f"{sid}.jpg"), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lbl = cv2.imread(str(self.data_dir / "labels" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        alpha_path = self.data_dir / "alpha" / f"{sid}.png"
        alpha_u8 = cv2.imread(str(alpha_path), cv2.IMREAD_GRAYSCALE) if alpha_path.is_file() else None
        soft = np.load(self.data_dir / "soft" / f"{sid}.npz")
        t3_idx = soft["idx"]   # [3, sh, sw]
        t3_prob = soft["prob"] # [3, sh, sw]

        img = cv2.resize(rgb, (self.tw, self.th), interpolation=cv2.INTER_LINEAR)
        if lbl.shape != (self.lh, self.lw):
            lbl = cv2.resize(lbl, (self.lw, self.lh), interpolation=cv2.INTER_NEAREST)

        # Align soft KD to exact (lh, lw)
        if t3_idx.shape[-2:] != (self.lh, self.lw):
            t3_idx = np.stack([cv2.resize(t3_idx[k], (self.lw, self.lh), interpolation=cv2.INTER_NEAREST) for k in range(3)], axis=0)
            t3_prob = np.stack([cv2.resize(t3_prob[k], (self.lw, self.lh), interpolation=cv2.INTER_NEAREST) for k in range(3)], axis=0)

        use_soft = 1.0
        if self.train:
            # 1. Random Background Alpha Copy-Paste (breaks enclosed-hole spatial shortcuts!)
            fg_ratio = float((lbl > 0).mean())
            if alpha_u8 is not None and 0.03 < fg_ratio < 0.90 and random.random() < self.bg_swap_prob:
                donor_id = self.ids[random.randint(0, len(self.ids) - 1)]
                donor_bgr = cv2.imread(str(self.data_dir / "images" / f"{donor_id}.jpg"), cv2.IMREAD_REDUCED_COLOR_2)
                donor_rgb = cv2.cvtColor(donor_bgr, cv2.COLOR_BGR2RGB) if donor_bgr is not None else None
                synth_bg = make_synthetic_bg(self.th, self.tw, donor_rgb)
                a = cv2.resize(alpha_u8, (self.tw, self.th), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
                # Slightly sharpen mid-alpha to prevent faint original-background halo bleed
                a = np.clip((a - 0.05) / 0.90, 0.0, 1.0)[:, :, None]
                img = np.clip(img.astype(np.float32) * a + synth_bg.astype(np.float32) * (1.0 - a), 0, 255).astype(np.uint8)

            # 2. Horizontal flip with empirical Goliath-29 left/right permutation
            if self.flip_lut is not None and random.random() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                lbl = self.flip_lut[np.ascontiguousarray(lbl[:, ::-1])]
                t3_idx = self.flip_lut[np.ascontiguousarray(t3_idx[:, :, ::-1])]
                t3_prob = np.ascontiguousarray(t3_prob[:, :, ::-1])

            # 3. Color jitter + mild sensor blur
            if random.random() < 0.75:
                alpha_c = random.uniform(0.82, 1.18)
                beta_c = random.uniform(-16.0, 16.0)
                img = np.clip(img.astype(np.float32) * alpha_c + beta_c, 0, 255).astype(np.uint8)
                if random.random() < 0.35:
                    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
                    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.80, 1.22), 0, 255)
                    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
            if random.random() < 0.15:
                img = cv2.GaussianBlur(img, (3, 3), 0)

            # 4. Random 3:4 scale-crop (preserves full-res soft KD cleanly!)
            if random.random() < 0.45:
                scale = random.uniform(0.68, 0.97)
                ch, cw = int(self.th * scale), int(self.tw * scale)
                y0 = random.randint(0, self.th - ch)
                x0 = random.randint(0, self.tw - cw)
                img = cv2.resize(img[y0:y0 + ch, x0:x0 + cw], (self.tw, self.th), interpolation=cv2.INTER_LINEAR)
                ly0, lx0 = y0 // 4, x0 // 4
                lch, lcw = max(8, ch // 4), max(8, cw // 4)
                lbl = cv2.resize(lbl[ly0:ly0 + lch, lx0:lx0 + lcw], (self.lw, self.lh), interpolation=cv2.INTER_NEAREST)
                t3_idx = np.stack([
                    cv2.resize(t3_idx[k, ly0:ly0 + lch, lx0:lx0 + lcw], (self.lw, self.lh), interpolation=cv2.INTER_NEAREST)
                    for k in range(3)
                ], axis=0)
                t3_prob = np.stack([
                    cv2.resize(t3_prob[k, ly0:ly0 + lch, lx0:lx0 + lcw], (self.lw, self.lh), interpolation=cv2.INTER_NEAREST)
                    for k in range(3)
                ], axis=0)

        # Build Anti-Hole + Boundary Weight Map
        k5 = np.ones((5, 5), np.uint8)
        bnd = (cv2.dilate(lbl, k5) != cv2.erode(lbl, k5)).astype(np.float32)
        fg_bin = (lbl > 0).astype(np.uint8)
        outer_bg = ((cv2.dilate(fg_bin, np.ones((11, 11), np.uint8)) > 0) & (fg_bin == 0)).astype(np.float32)
        holes = compute_enclosed_holes(fg_bin)
        if holes.any():
            holes_dil = ((cv2.dilate(holes, np.ones((3, 3), np.uint8)) > 0) & (fg_bin == 0)).astype(np.float32)
        else:
            holes_dil = holes.astype(np.float32)

        w_map = 1.0 + 1.5 * bnd + 2.0 * outer_bg + 5.0 * holes_dil

        x = img.astype(np.float32).transpose(2, 0, 1) / 255.0
        x = (x - MEAN) / STD
        return (
            torch.from_numpy(np.ascontiguousarray(x)),
            torch.from_numpy(lbl.astype(np.int64)),
            torch.from_numpy(w_map.astype(np.float32)),
            torch.from_numpy(holes.astype(np.uint8)),
            torch.from_numpy(t3_idx.astype(np.int64)),
            torch.from_numpy(t3_prob.astype(np.float32) / 255.0),
            torch.tensor(use_soft, dtype=torch.float32),
        )


def distillation_loss_v2(
    logits: torch.Tensor,
    fg_aux_logit: torch.Tensor,
    lbl: torch.Tensor,
    w_map: torch.Tensor,
    t3_idx: torch.Tensor,
    t3_prob: torch.Tensor,
    use_soft: torch.Tensor,
) -> torch.Tensor:
    # 1. Hard CE with 6x enclosed-hole + 3x outer-bg + 2.5x boundary weighting
    ce_map = F.cross_entropy(logits, lbl, reduction="none")
    loss_ce = (ce_map * w_map).mean()

    # 2. Multi-class Soft Dice (stabilizes small classes: teeth/lips/hands/neck)
    probs = F.softmax(logits, dim=1)
    onehot = F.one_hot(lbl, num_classes=29).permute(0, 3, 1, 2).float()
    inter = (probs * onehot).sum(dim=(0, 2, 3))
    denom = probs.sum(dim=(0, 2, 3)) + onehot.sum(dim=(0, 2, 3)) + 1e-5
    present = (onehot.sum(dim=(0, 2, 3)) > 10.0).float()
    dice = 1.0 - (2.0 * inter / denom)
    loss_dice = (dice * present).sum() / present.sum().clamp(min=1.0)

    # 3. Explicit Binary Foreground vs Background separation (directly shapes class-0 logit!)
    fg_gt = (lbl > 0).float()
    p_bg = probs[:, 0].clamp(1e-5, 1.0 - 1e-5)
    p_fg = (1.0 - p_bg).clamp(1e-5, 1.0 - 1e-5)
    bce_main = -(fg_gt * torch.log(p_fg) + (1.0 - fg_gt) * torch.log(p_bg))
    loss_fg_main = (bce_main * w_map).mean()
    # Both FG Dice and BG Dice (prevents painting background holes as foreground)
    fg_dice = 1.0 - (2.0 * (p_fg * fg_gt).sum() + 1.0) / (p_fg.sum() + fg_gt.sum() + 1.0)
    bg_gt = 1.0 - fg_gt
    bg_dice = 1.0 - (2.0 * (p_bg * bg_gt).sum() + 1.0) / (p_bg.sum() + bg_gt.sum() + 1.0)

    # Auxiliary FG/BG head loss
    bce_aux = F.binary_cross_entropy_with_logits(fg_aux_logit, fg_gt, reduction="none")
    loss_fg_aux = (bce_aux * w_map).mean()
    p_aux = torch.sigmoid(fg_aux_logit)
    aux_dice = 1.0 - (2.0 * (p_aux * fg_gt).sum() + 1.0) / (p_aux.sum() + fg_gt.sum() + 1.0)

    loss_fg = 0.55 * (loss_fg_main + 0.5 * (fg_dice + bg_dice)) + 0.30 * (loss_fg_aux + 0.5 * aux_dice)

    # 4. Full-res Top-3 Teacher Soft-Logit KL Distillation (T=2.0)
    sh, sw = t3_idx.shape[-2:]
    logits_s = logits if logits.shape[-2:] == (sh, sw) else F.interpolate(logits, size=(sh, sw), mode="bilinear", align_corners=False)
    log_p = F.log_softmax(logits_s / 2.0, dim=1)
    sel_log_p = torch.gather(log_p, 1, t3_idx)
    kl_map = -(t3_prob * sel_log_p).sum(dim=1)
    mask_b = use_soft.view(-1, 1, 1)
    loss_kd = (kl_map * mask_b).sum() / (mask_b.sum() * sh * sw).clamp(min=1.0) * 4.0

    return loss_ce + 0.50 * loss_dice + loss_fg + 0.35 * loss_kd


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    model.eval()
    inter_29 = np.zeros(29, dtype=np.int64)
    union_29 = np.zeros(29, dtype=np.int64)
    grp_inter = {k: 0 for k in SEMANTIC_GROUPS}
    grp_union = {k: 0 for k in SEMANTIC_GROUPS}
    hole_total = 0
    hole_correct_bg = 0

    for x, lbl, _w_map, holes, *_ in loader:
        x = x.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        if logits.shape[-2:] != lbl.shape[-2:]:
            logits = F.interpolate(logits, size=lbl.shape[-2:], mode="bilinear", align_corners=False)
        pred = logits.argmax(dim=1).cpu().numpy()
        gt = lbl.numpy()
        hm = holes.numpy() > 0
        if hm.any():
            hole_total += int(hm.sum())
            hole_correct_bg += int(((pred == 0) & hm).sum())
        for c in range(29):
            p_c = pred == c
            g_c = gt == c
            inter_29[c] += int((p_c & g_c).sum())
            union_29[c] += int((p_c | g_c).sum())
        for gname, cset in SEMANTIC_GROUPS.items():
            p_g = np.isin(pred, list(cset))
            g_g = np.isin(gt, list(cset))
            grp_inter[gname] += int((p_g & g_g).sum())
            grp_union[gname] += int((p_g | g_g).sum())

    valid = union_29 > 0
    miou_29 = float((inter_29[valid] / union_29[valid]).mean()) * 100.0
    grp_iou = {k: round(100.0 * grp_inter[k] / max(1, grp_union[k]), 2) for k in SEMANTIC_GROUPS}
    hole_acc = round(100.0 * hole_correct_bg / max(1, hole_total), 2)
    return {"miou_29": round(miou_29, 2), "hole_bg_acc": hole_acc, "group_iou": grp_iou}


@torch.inference_mode()
def save_visual_qa(model: nn.Module, data_dir: Path, val_ids: list[str], out_path: Path, device: torch.device) -> None:
    from ml.tools.gen_body_seg_distill_v2 import PALETTE

    model.eval()
    # Pick top hole-heavy validation samples + diverse portraits so we visually inspect hole carving!
    scored = []
    for sid in val_ids[:200]:
        lbl = cv2.imread(str(data_dir / "labels" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        if lbl is None:
            continue
        hr = float(compute_enclosed_holes((lbl > 0).astype(np.uint8)).mean())
        scored.append((hr, sid))
    scored.sort(reverse=True)
    picks = [sid for _, sid in scored[:6]] + [sid for _, sid in scored[-2:]]

    tile_w, tile_h = 220, 294
    canvas = Image.new("RGB", (tile_w * 4, len(picks) * (tile_h + 18)), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r, sid in enumerate(picks):
        bgr = cv2.imread(str(data_dir / "images" / f"{sid}.jpg"), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = cv2.imread(str(data_dir / "labels" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        inp = cv2.resize(rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR).astype(np.float32).transpose(2, 0, 1) / 255.0
        inp = (inp - MEAN) / STD
        x = torch.from_numpy(inp[None]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        gt_vis = cv2.resize(PALETTE[np.clip(gt, 0, 28)], (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        pr_vis = cv2.resize(PALETTE[np.clip(pred, 0, 28)], (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        # Overlay false-positive foreground on background (red) & missed foreground (blue)
        err = cv2.resize(rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA).copy()
        gt_s = cv2.resize(gt, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        pr_s = cv2.resize(pred, (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        err[(gt_s == 0) & (pr_s > 0)] = [255, 30, 30]
        err[(gt_s > 0) & (pr_s == 0)] = [30, 120, 255]
        y0 = r * (tile_h + 18)
        for c, (arr, title) in enumerate([
            (cv2.resize(rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA), sid),
            (gt_vis, "super-teacher v2"),
            (pr_vis, "v2 student (global attn)"),
            (err, "FP-fg(red) / FN-fg(blue)"),
        ]):
            x0 = c * tile_w
            draw.text((x0 + 4, y0 + 2), title[:30], fill=(240, 240, 240))
            canvas.paste(Image.fromarray(arr), (x0, y0 + 18))
    canvas.save(out_path, quality=92)

    # Also run direct QA on the real V-sign portrait `example-small.png`!
    if VSIGN_TEST_IMG.is_file():
        bgr = cv2.imread(str(VSIGN_TEST_IMG), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        inp = cv2.resize(rgb, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR).astype(np.float32).transpose(2, 0, 1) / 255.0
        inp = (inp - MEAN) / STD
        x = torch.from_numpy(inp[None]).to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            pred = model(x).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
        vis = cv2.resize(PALETTE[np.clip(pred, 0, 28)], (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        blend = (rgb.astype(np.float32) * 0.45 + vis.astype(np.float32) * 0.55).astype(np.uint8)
        clothes = np.isin(pred, list(SEMANTIC_GROUPS["Clothes"])).astype(np.uint8) * 255
        clothes_vis = np.repeat(cv2.resize(clothes, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)[:, :, None], 3, axis=2)
        strip = np.concatenate([rgb, vis, blend, clothes_vis], axis=1)
        Image.fromarray(strip).save(out_path.parent / "vsign_qa.jpg", quality=93)


def export_and_verify_onnx(model: nn.Module, out_onnx: Path, device: torch.device) -> dict:
    model_cpu = copy.deepcopy(model).eval().cpu()
    dummy = torch.randn(1, 3, IN_H, IN_W, dtype=torch.float32)
    tmp_onnx = out_onnx.with_suffix(".tmp.onnx")
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        pt_out = model_cpu(dummy).numpy()
        torch.onnx.export(
            model_cpu,
            dummy,
            str(tmp_onnx),
            opset_version=17,
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
            do_constant_folding=True,
            dynamo=False,
        )
    m = onnx.load(str(tmp_onnx))
    onnx.save_model(m, str(out_onnx), save_as_external_data=False)
    tmp_onnx.unlink(missing_ok=True)

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(out_onnx), sess_options=so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    ort_out = sess.run(None, {"input": dummy.numpy()})[0]
    max_abs = float(np.max(np.abs(pt_out - ort_out)))

    # Quick GPU latency benchmark
    for _ in range(3):
        sess.run(None, {"input": dummy.numpy()})
    t0 = time.time()
    for _ in range(10):
        sess.run(None, {"input": dummy.numpy()})
    ms_per_img = (time.time() - t0) * 100.0

    size_bytes = out_onnx.stat().st_size
    sha256 = hashlib.sha256(out_onnx.read_bytes()).hexdigest()
    return {
        "onnx": str(out_onnx),
        "bytes": size_bytes,
        "mb": round(size_bytes / (1024 * 1024), 2),
        "sha256": sha256,
        "parity_max_abs": max_abs,
        "gpu_ms": round(ms_per_img, 2),
        "output_shape": list(ort_out.shape),
    }


def _worker_init(_worker_id: int) -> None:
    cv2.setNumThreads(1)


def run_stage(
    model: nn.Module,
    ema: ModelEMA,
    data_dir: Path,
    train_ids: list[str],
    val_ids: list[str],
    flip_map: list[int],
    train_hw: tuple[int, int],
    epochs: int,
    batch_size: int,
    grad_accum: int,
    lr: float,
    device: torch.device,
    run_dir: Path,
    stage_name: str,
    best_score: float,
) -> float:
    train_ds = BodySegDatasetV2(data_dir, train_ids, train=True, train_hw=train_hw, flip_map=flip_map, bg_swap_prob=0.50)
    val_ds = BodySegDatasetV2(data_dir, val_ids, train=False, train_hw=(IN_H, IN_W), flip_map=None, bg_swap_prob=0.0)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=16, pin_memory=True,
        drop_last=True, persistent_workers=True, prefetch_factor=4, worker_init_fn=_worker_init,
    )
    val_loader = DataLoader(
        val_ds, batch_size=8, shuffle=False, num_workers=8, pin_memory=True,
        prefetch_factor=2, worker_init_fn=_worker_init,
    )

    backbone_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("stage1.", "stage2.", "stage3.", "stage4.")):
            backbone_params.append(p)
        else:
            head_params.append(p)

    opt = torch.optim.AdamW([
        {"params": backbone_params, "lr": lr * 0.25},
        {"params": head_params, "lr": lr},
    ], weight_decay=1e-2)
    total_opt_steps = max(1, (epochs * len(train_loader)) // grad_accum)
    warmup_steps = max(10, int(total_opt_steps * 0.06))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    opt_step = 0

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        loss_sum = 0.0
        opt.zero_grad(set_to_none=True)
        for bi, (x, lbl, w_map, _holes, t3_idx, t3_prob, use_soft) in enumerate(train_loader, 1):
            x = x.to(device, non_blocking=True)
            lbl = lbl.to(device, non_blocking=True)
            w_map = w_map.to(device, non_blocking=True)
            t3_idx = t3_idx.to(device, non_blocking=True)
            t3_prob = t3_prob.to(device, non_blocking=True)
            use_soft = use_soft.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, fg_aux = model(x, return_aux=True)
                loss = distillation_loss_v2(logits, fg_aux, lbl, w_map, t3_idx, t3_prob, use_soft) / grad_accum
            loss.backward()
            loss_sum += float(loss.item()) * grad_accum
            if bi % grad_accum == 0 or bi == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
                sched.step()
                ema.update(model)
                opt_step += 1

        # Evaluate EMA model every 2 epochs (and final 3 epochs)
        do_eval = (ep % 2 == 0) or (ep > epochs - 3) or (ep == 1)
        if do_eval:
            metrics = evaluate(ema.ema, val_loader, device)
            grp = metrics["group_iou"]
            # Composite score: mIoU29 + strong emphasis on Clothes, WholePerson & Enclosed Hole BG Accuracy!
            score = (
                metrics["miou_29"]
                + 0.35 * grp["WholePerson"]
                + 0.30 * grp["Clothes"]
                + 0.25 * metrics["hole_bg_acc"]
            )
            tag = ""
            if score > best_score:
                best_score = score
                torch.save({"model": ema.ema.state_dict(), "raw_model": model.state_dict(), "metrics": metrics}, run_dir / "best.pt")
                tag = " *BEST*"
            print(
                f"[{stage_name}] ep={ep:02d}/{epochs} loss={loss_sum/len(train_loader):.4f} "
                f"mIoU29={metrics['miou_29']:.2f} HoleBG={metrics['hole_bg_acc']:.2f}% "
                f"WP={grp['WholePerson']:.2f} Cl={grp['Clothes']:.2f} "
                f"Face={grp['FaceSkin']:.2f} Body={grp['BodySkin']:.2f} Hair={grp['Hair']:.2f} "
                f"t={time.time()-t0:.1f}s{tag}",
                flush=True,
            )
            if tag:
                save_visual_qa(ema.ema, data_dir, val_ids, run_dir / "eval_contact.jpg", device)
        else:
            print(f"[{stage_name}] ep={ep:02d}/{epochs} loss={loss_sum/len(train_loader):.4f} t={time.time()-t0:.1f}s", flush=True)
    return best_score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_DIR)
    ap.add_argument("--run", type=Path, default=RUN_DIR)
    ap.add_argument("--export", type=Path, default=EXPORT_ONNX)
    ap.add_argument("--epochs-s1", type=int, default=20)
    ap.add_argument("--epochs-s2", type=int, default=12)
    ap.add_argument("--bs-s1", type=int, default=16)
    ap.add_argument("--bs-s2", type=int, default=10)
    ap.add_argument("--grad-accum-s1", type=int, default=2)
    ap.add_argument("--grad-accum-s2", type=int, default=2)
    ap.add_argument("--smoke-test", action="store_true", help="Verify forward/backward/ONNX export on dummy data and exit")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    if args.smoke_test:
        model = ConvNeXtSmallGlobalAttnBodySeg29(num_classes=29, fpn_dim=160, pretrained=False).to(device)
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        x = torch.randn(2, 3, IN_H, IN_W, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits, fg_aux = model(x, return_aux=True)
            loss = logits.mean() + fg_aux.mean()
        loss.backward()
        tmp = ROOT / "ml/runs/_smoke_body_seg_v2.onnx"
        rep = export_and_verify_onnx(model, tmp, device)
        tmp.unlink(missing_ok=True)
        print(f"SMOKE TEST OK: params={n_params:.2f}M logits={tuple(logits.shape)} fg_aux={tuple(fg_aux.shape)} export={rep}")
        return

    args.run.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((args.data / "manifest.json").read_text())
    train_ids = manifest["train"]
    val_ids = manifest["val"]
    flip_map = manifest.get("flip_map") or list(range(29))
    print(f"Dataset v2: train={len(train_ids)} val={len(val_ids)} on {device} ({torch.cuda.get_device_name(0)})", flush=True)

    model = ConvNeXtSmallGlobalAttnBodySeg29(num_classes=29, fpn_dim=160, pretrained=True).to(device)
    ema = ModelEMA(model, decay=0.995)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"Model: ConvNeXtSmallGlobalAttnBodySeg29 params={n_params:.2f}M", flush=True)

    best_score = -1.0
    if args.epochs_s1 > 0:
        best_score = run_stage(
            model, ema, args.data, train_ids, val_ids, flip_map,
            train_hw=(768, 576), epochs=args.epochs_s1, batch_size=args.bs_s1, grad_accum=args.grad_accum_s1,
            lr=3.5e-4, device=device, run_dir=args.run, stage_name="s1-768x576", best_score=best_score,
        )
    if args.epochs_s2 > 0:
        ckpt = torch.load(args.run / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        ema = ModelEMA(model, decay=0.996)
        best_score = run_stage(
            model, ema, args.data, train_ids, val_ids, flip_map,
            train_hw=(1024, 768), epochs=args.epochs_s2, batch_size=args.bs_s2, grad_accum=args.grad_accum_s2,
            lr=1e-4, device=device, run_dir=args.run, stage_name="s2-1024x768", best_score=best_score,
        )

    ckpt = torch.load(args.run / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    save_visual_qa(model, args.data, val_ids, args.run / "eval_contact.jpg", device)

    # Backup v1 ONNX before overwriting
    if args.export.is_file():
        bak = args.run / "body_parsing_convnext29_v1_backup.onnx"
        if not bak.is_file():
            shutil.copy2(args.export, bak)

    report = export_and_verify_onnx(model, args.export, device)
    report["metrics"] = ckpt["metrics"]
    (args.run / "export_report.json").write_text(json.dumps(report, indent=2))
    print("EXPORT REPORT:", json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
