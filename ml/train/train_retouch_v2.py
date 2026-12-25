#!/usr/bin/env python3
"""Unified v2 supervised portrait/body/hair/hand retouching trainer & ONNX exporter.

Key upgrades over v1 LightUNet / MaskedFaceUNet:
  1. Backbone: RetouchUNetV2 with Squeeze-and-Excitation channel attention and a
     multi-scale dilated context bottleneck (dilation 1/2/4) for wide anatomical
     context (body Dodge & Burn, hand-vs-neck disambiguation, double-chin/neck/furu).
  2. Unclamped residual_scale=1.0 (small-std head init) eliminating the 0.1 ceiling
     on high-magnitude edits such as gray-hair darkening (-180 u8) and deep folds.
  3. Anti-shrinkage compound loss: magnitude-weighted active L1 + per-image delta
     norm matching (drives prediction/target ratio -> 1.00) + active delta cosine loss + Sobel
     texture gradient loss + strict inactive/negative zero-preservation L1.
  4. EMA weights with warmup + multi-source dataset fusion (real + synthetic aug).
  5. 100% drop-in ONNX ABI parity (4-ch rgb_mask->rgb with exact zero-mask bypass,
     or 3-ch input->output for eye_hxs).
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
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

cv2.setNumThreads(1)

ML_ROOT = Path(__file__).resolve().parents[1]
EXPORTS_DIR = ML_ROOT / "exports/retouch"
RUNS_V2_ROOT = ML_ROOT / "runs/retouch_v2"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SEBlock(nn.Module):
    def __init__(self, ch: int, reduction: int = 8):
        super().__init__()
        mid = max(8, ch // reduction)
        self.fc1 = nn.Conv2d(ch, mid, 1)
        self.fc2 = nn.Conv2d(mid, ch, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = F.adaptive_avg_pool2d(x, 1)
        w = F.silu(self.fc1(w))
        w = torch.sigmoid(self.fc2(w))
        return x * w


class ConvSEBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.se = SEBlock(cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.conv1(x))
        h = F.gelu(self.conv2(h))
        h = self.se(h)
        return h + self.skip(x)


class MultiScaleBottleneck(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        half = ch // 2
        self.b1 = nn.Sequential(nn.Conv2d(ch, half, 3, padding=1, dilation=1), nn.GELU())
        self.b2 = nn.Sequential(nn.Conv2d(ch, half, 3, padding=2, dilation=2), nn.GELU())
        self.b4 = nn.Sequential(nn.Conv2d(ch, half, 3, padding=4, dilation=4), nn.GELU())
        self.fuse = nn.Sequential(
            nn.Conv2d(half * 3, ch, 1),
            nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GELU(),
            SEBlock(ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cat = torch.cat([self.b1(x), self.b2(x), self.b4(x)], dim=1)
        return x + self.fuse(cat)


class RetouchUNetV2(nn.Module):
    """Upgraded drop-in residual U-Net supporting 4-ch (RGB+mask) or 3-ch (RGB) ABI.

    Supports stages=4 (1/16 bottleneck, 32x32 at 512) or stages=5 (1/32 bottleneck,
    16x16 at 512, full-head global receptive field preventing forehead/glabella false triggers).
    """

    def __init__(self, in_ch: int = 4, base: int = 32, residual_scale: float = 1.0, stages: int = 4):
        super().__init__()
        if in_ch not in (3, 4):
            raise ValueError(f"Unsupported in_ch={in_ch}")
        if stages not in (4, 5):
            raise ValueError(f"Unsupported stages={stages}")
        self.in_ch = in_ch
        self.base = base
        self.stages = stages
        self.residual_scale = float(residual_scale)
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.e1 = ConvSEBlock(in_ch, c1)
        self.e2 = ConvSEBlock(c1, c2)
        self.e3 = ConvSEBlock(c2, c3)
        self.e4 = ConvSEBlock(c3, c4)
        if stages == 5:
            self.e5 = ConvSEBlock(c4, c4)
        self.bot = MultiScaleBottleneck(c4)
        if stages == 5:
            self.d5 = ConvSEBlock(c4 + c4, c4)
        self.d4 = ConvSEBlock(c4 + c4, c4)
        self.d3 = ConvSEBlock(c4 + c3, c3)
        self.d2 = ConvSEBlock(c3 + c2, c2)
        self.d1 = ConvSEBlock(c2 + c1, c1)
        self.head = nn.Conv2d(c1, 3, 3, padding=1)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb = x[:, :3]
        s1 = self.e1(x)
        s2 = self.e2(F.avg_pool2d(s1, 2))
        s3 = self.e3(F.avg_pool2d(s2, 2))
        s4 = self.e4(F.avg_pool2d(s3, 2))

        def up(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
            return F.interpolate(t, size=ref.shape[-2:], mode="bilinear", align_corners=False)

        if self.stages == 5:
            s5 = self.e5(F.avg_pool2d(s4, 2))
            b = self.bot(F.avg_pool2d(s5, 2))
            d5 = self.d5(torch.cat([up(b, s5), s5], dim=1))
            d4 = self.d4(torch.cat([up(d5, s4), s4], dim=1))
        else:
            b = self.bot(F.avg_pool2d(s4, 2))
            d4 = self.d4(torch.cat([up(b, s4), s4], dim=1))
        d3 = self.d3(torch.cat([up(d4, s3), s3], dim=1))
        d2 = self.d2(torch.cat([up(d3, s2), s2], dim=1))
        d1 = self.d1(torch.cat([up(d2, s1), s1], dim=1))
        out = rgb + self.residual_scale * self.head(d1)
        if self.in_ch == 4:
            mask = x[:, 3:4]
            return torch.where(mask > 0.0, out, rgb)
        return out


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float = 0.995):
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


def load_rgb_f32(path: Path) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"Failed to read RGB: {path}")
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def load_mask_f32(path: Path | None, shape_hw: tuple[int, int]) -> np.ndarray:
    if path is None or not path.is_file():
        return np.ones(shape_hw, dtype=np.float32)
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise IOError(f"Failed to read mask: {path}")
    if m.shape[:2] != shape_hw:
        m = cv2.resize(m, (shape_hw[1], shape_hw[0]), interpolation=cv2.INTER_LINEAR)
    return m.astype(np.float32) / 255.0


def discover_source_records(source_dir: Path, weight: float = 1.0, val_frac: float = 0.08, seed: int = 2026) -> tuple[list[dict], list[dict]]:
    """Load user-supplied paired images and deterministic train/validation splits."""
    source_dir = source_dir.resolve()
    mp = source_dir / "manifest.json"
    train_recs: list[dict] = []
    val_recs: list[dict] = []

    def make_rec(inp: Path, tgt: Path, msk: Path | None, key: str, is_pos: bool = True) -> dict:
        return {
            "key": f"{source_dir.name}:{key}",
            "input": str(inp),
            "target": str(tgt),
            "mask": str(msk) if msk and msk.is_file() else None,
            "is_positive": is_pos,
            "weight": float(weight),
        }

    # Layout A: flat input(s)/, target(s)/, masks/ with manifest train/val lists
    input_dir = source_dir / ("input" if (source_dir / "input").is_dir() else "inputs")
    target_dir = source_dir / ("target" if (source_dir / "target").is_dir() else "targets")
    if input_dir.is_dir() and target_dir.is_dir():
        if mp.is_file():
            mf = json.loads(mp.read_text())
            if "train" not in mf and isinstance(mf.get("train_ids"), list):
                mf["train"] = mf["train_ids"]
                mf["val"] = mf.get("val_ids", [])
            if isinstance(mf.get("train"), list):
                items = mf.get("items", {})
                for split_name, dst_list in (("train", train_recs), ("val", val_recs)):
                    for key in mf.get(split_name, []):
                        inp = input_dir / f"{key}.png"
                        tgt = target_dir / f"{key}.png"
                        msk = source_dir / "masks" / f"{key}.png"
                        if inp.is_file() and tgt.is_file():
                            is_pos = bool(items.get(key, {}).get("is_positive", True))
                            dst_list.append(make_rec(inp, tgt, msk if msk.is_file() else None, key, is_pos))
                return train_recs, val_recs

        # Fallback: glob PNG pairs and create a deterministic split
        keys = sorted(p.stem for p in input_dir.glob("*.png") if (target_dir / f"{p.stem}.png").is_file())
        rng = random.Random(seed)
        rng.shuffle(keys)
        n_val = max(1, int(round(len(keys) * val_frac))) if len(keys) >= 10 else 0
        val_set = set(keys[:n_val])
        for key in keys:
            inp = input_dir / f"{key}.png"
            tgt = target_dir / f"{key}.png"
            msk = source_dir / "masks" / f"{key}.png"
            rec = make_rec(inp, tgt, msk if msk.is_file() else None, key, True)
            (val_recs if key in val_set else train_recs).append(rec)
        return train_recs, val_recs

    # Layout B: nested <preset>/{input,target} + masks/
    for sub in sorted(source_dir.iterdir()):
        if sub.is_dir() and (sub / "input").is_dir() and (sub / "target").is_dir():
            keys = sorted(p.stem for p in (sub / "input").glob("*.png") if (sub / "target" / f"{p.stem}.png").is_file())
            rng = random.Random(seed)
            rng.shuffle(keys)
            n_val = max(1, int(round(len(keys) * val_frac))) if len(keys) >= 10 else 0
            val_set = set(keys[:n_val])
            for key in keys:
                inp = sub / "input" / f"{key}.png"
                tgt = sub / "target" / f"{key}.png"
                msk = source_dir / "masks" / f"{key}.png"
                rec = make_rec(inp, tgt, msk if msk.is_file() else None, key, True)
                (val_recs if key in val_set else train_recs).append(rec)
            return train_recs, val_recs

    raise FileNotFoundError(f"Unrecognized dataset layout in {source_dir}")


class RetouchV2Dataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        crop: int,
        native_size: int,
        in_ch: int = 4,
        effect_crop_prob: float = 0.80,
        act_thr: float = 3.0 / 255.0,
        hflip_prob: float = 0.5,
        color_jitter_prob: float = 0.25,
        wide_exposure_aug: bool = False,
    ):
        self.records = records
        self.crop = crop
        self.native_size = native_size
        self.in_ch = in_ch
        self.effect_crop_prob = effect_crop_prob
        self.act_thr = act_thr
        self.hflip_prob = hflip_prob
        self.color_jitter_prob = color_jitter_prob
        self.wide_exposure_aug = wide_exposure_aug

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        src = load_rgb_f32(Path(rec["input"]))
        tgt = load_rgb_f32(Path(rec["target"]))
        msk = load_mask_f32(Path(rec["mask"]) if rec["mask"] else None, src.shape[:2])

        # Normalize to native_size if source differs
        if src.shape[0] != self.native_size or src.shape[1] != self.native_size:
            interp = cv2.INTER_AREA if src.shape[0] > self.native_size else cv2.INTER_LINEAR
            src = cv2.resize(src, (self.native_size, self.native_size), interpolation=interp)
            tgt = cv2.resize(tgt, (self.native_size, self.native_size), interpolation=interp)
            msk = cv2.resize(msk, (self.native_size, self.native_size), interpolation=interp)

        h, w = src.shape[:2]
        c = min(self.crop, h, w)
        if h > c or w > c:
            y0 = random.randint(0, h - c)
            x0 = random.randint(0, w - c)
            if random.random() < self.effect_crop_prob:
                diff = np.abs(tgt - src).max(axis=2)
                ys, xs = np.where(diff >= self.act_thr)
                if len(ys) > 0:
                    pick = random.randrange(len(ys))
                    cy, cx = int(ys[pick]), int(xs[pick])
                    jy = random.randint(-c // 3, c // 3)
                    jx = random.randint(-c // 3, c // 3)
                    y0 = int(np.clip(cy - c // 2 + jy, 0, h - c))
                    x0 = int(np.clip(cx - c // 2 + jx, 0, w - c))
            src = src[y0:y0 + c, x0:x0 + c]
            tgt = tgt[y0:y0 + c, x0:x0 + c]
            msk = msk[y0:y0 + c, x0:x0 + c]

        if random.random() < self.hflip_prob:
            src = np.ascontiguousarray(src[:, ::-1])
            tgt = np.ascontiguousarray(tgt[:, ::-1])
            msk = np.ascontiguousarray(msk[:, ::-1])

        # Synchronized exposure / white-balance augmentation
        if self.wide_exposure_aug and random.random() < 0.65:
            # Physics-accurate linear-light exposure scaling covering dark stage RAWs (-1.75 EV) to bright flash (+0.40 EV)
            if random.random() < 0.55:
                ev = random.uniform(-1.75, -0.25)
            else:
                ev = random.uniform(-0.25, 0.40)
            g_ev = 2.0 ** ev
            r_wb = random.uniform(0.92, 1.08)
            b_wb = random.uniform(0.92, 1.08)
            gains = np.array([g_ev * r_wb, g_ev, g_ev * b_wb], dtype=np.float32)
            src_lin = np.power(np.clip(src, 0.0, 1.0), 2.2) * gains
            tgt_lin = np.power(np.clip(tgt, 0.0, 1.0), 2.2) * gains
            src = np.power(np.clip(src_lin, 0.0, 1.0), 1.0 / 2.2)
            tgt = np.power(np.clip(tgt_lin, 0.0, 1.0), 1.0 / 2.2)
            if self.in_ch == 4:
                tgt[msk == 0] = src[msk == 0]
        elif random.random() < self.color_jitter_prob:
            gain = random.uniform(0.92, 1.08)
            bias = random.uniform(-0.025, 0.025)
            delta = tgt - src
            src = np.clip(src * gain + bias, 0.0, 1.0)
            tgt = np.clip(src + delta * gain, 0.0, 1.0)
            if self.in_ch == 4:
                tgt[msk == 0] = src[msk == 0]

        x_t = torch.from_numpy(np.ascontiguousarray(src.transpose(2, 0, 1)))
        y_t = torch.from_numpy(np.ascontiguousarray(tgt.transpose(2, 0, 1)))
        m_t = torch.from_numpy(np.ascontiguousarray(msk[None]))
        return x_t, y_t, m_t


def sobel_grad(img: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dx = img[:, :, :, 1:] - img[:, :, :, :-1]
    dy = img[:, :, 1:, :] - img[:, :, :-1, :]
    return dx, dy


def anti_shrinkage_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    source: torch.Tensor,
    mask: torch.Tensor,
    in_ch: int = 4,
    act_thr: float = 3.0 / 255.0,
    w_act: float = 0.55,
    w_mag: float = 0.18,
    w_cos: float = 0.12,
    w_bg: float = 0.65,
    w_grad: float = 0.08,
    w_neg: float = 0.90,
    darken_only_penalty: float = 0.0,
) -> torch.Tensor:
    """Compound loss that preserves target edit magnitude & direction with strict zero-leak."""
    dt = target - source
    ds = pred - source
    d_abs = dt.abs().amax(dim=1, keepdim=True)
    valid = (mask > 0.0).float() if in_ch == 4 else torch.ones_like(d_abs)

    act = ((d_abs >= act_thr) & (valid > 0.5)).float()
    bg = (1.0 - act) * valid

    # 1. Magnitude-weighted active L1 (gives strongest target edits higher priority)
    err = (pred - target).abs()
    px_w = act * (1.0 + 4.0 * (d_abs / 0.12).clamp(0.0, 2.5))
    px_w_sum = px_w.sum()
    if px_w_sum > 0.5:
        loss_act = (err * px_w).sum() / (px_w_sum * 3.0)
    else:
        loss_act = pred.new_tensor(0.0)

    # 2. Strict inactive / negative zero-preservation L1 (kills eye/brow/cheek edge leakage!)
    bg_sum = bg.sum().clamp(min=1.0)
    loss_bg = (err * bg).sum() / (bg_sum * 3.0)
    # Extra penalty on largest false-positive leaks in bg (top-k / squared bg error)
    loss_bg_sq = ((ds * ds) * bg).sum() / (bg_sum * 3.0)

    # 3. Per-image active delta magnitude matching (symmetric, zero leak bias) + peak L1 + cosine direction
    B = pred.shape[0]
    mag_terms = []
    cos_terms = []
    peak_terms = []
    neg_terms = []
    for b in range(B):
        ab = act[b]  # 1,H,W
        n_act = ab.sum()
        if n_act >= 16.0:
            dt_a = dt[b] * ab
            ds_a = ds[b] * ab
            nt = torch.sqrt((dt_a * dt_a).sum() + 1e-8)
            ns = torch.sqrt((ds_a * ds_a).sum() + 1e-8)
            if nt > 1e-3:
                mag_terms.append((ns - nt).abs() / (nt + 1e-4))
                cos = (ds_a * dt_a).sum() / (ns * nt + 1e-8)
                cos_terms.append(1.0 - cos)
            # Peak-intensity active pixels (top >= 45% of per-image max edit)
            d_max = d_abs[b].amax()
            if d_max > act_thr * 2.0:
                pk = ((d_abs[b] >= 0.45 * d_max) & (valid[b] > 0.5)).float()
                pk_sum = pk.sum()
                if pk_sum >= 4.0:
                    peak_terms.append((err[b] * pk).sum() / (pk_sum * 3.0))
        else:
            vb = valid[b]
            vs = vb.sum().clamp(min=1.0)
            neg_terms.append((ds[b].abs() * vb).sum() / (vs * 3.0))

    loss_mag = torch.stack(mag_terms).mean() if mag_terms else pred.new_tensor(0.0)
    loss_cos = torch.stack(cos_terms).mean() if cos_terms else pred.new_tensor(0.0)
    loss_peak = torch.stack(peak_terms).mean() if peak_terms else pred.new_tensor(0.0)
    loss_neg = torch.stack(neg_terms).mean() if neg_terms else pred.new_tensor(0.0)

    # 4. Texture / edge gradient matching inside valid region
    px, py = sobel_grad(pred)
    tx, ty = sobel_grad(target)
    vx = valid[:, :, :, 1:] * valid[:, :, :, :-1]
    vy = valid[:, :, 1:, :] * valid[:, :, :-1, :]
    loss_gx = ((px - tx).abs() * vx).sum() / (vx.sum().clamp(min=1.0) * 3.0)
    loss_gy = ((py - ty).abs() * vy).sum() / (vy.sum().clamp(min=1.0) * 3.0)
    loss_grad = 0.5 * (loss_gx + loss_gy)

    loss_lift = pred.new_tensor(0.0)
    if darken_only_penalty > 0.0:
        dy_pred = 0.299 * ds[:, 0:1] + 0.587 * ds[:, 1:2] + 0.114 * ds[:, 2:3]
        loss_lift = (F.relu(dy_pred) * valid).sum() / valid.sum().clamp(min=1.0)

    return (
        w_act * loss_act
        + 0.40 * loss_peak
        + w_bg * loss_bg
        + 2.5 * loss_bg_sq
        + 0.020 * loss_mag
        + 0.030 * loss_cos
        + w_grad * loss_grad
        + w_neg * loss_neg
        + darken_only_penalty * loss_lift
    )


@torch.no_grad()
def evaluate_val(
    model: RetouchUNetV2,
    device: torch.device,
    val_records: list[dict],
    native_size: int,
    in_ch: int,
    act_thr: float,
    max_eval: int = 120,
    contact_out: Path | None = None,
) -> dict[str, Any]:
    model.eval()
    subset = val_records[:max_eval]
    cos_list, ratio_list, mae_act_list, mae_all_list, neg_list = [], [], [], [], []
    zero_mask_max = 0.0
    scored_vis = []

    for rec in subset:
        src = load_rgb_f32(Path(rec["input"]))
        tgt = load_rgb_f32(Path(rec["target"]))
        msk = load_mask_f32(Path(rec["mask"]) if rec["mask"] else None, src.shape[:2])
        if src.shape[0] != native_size or src.shape[1] != native_size:
            interp = cv2.INTER_AREA if src.shape[0] > native_size else cv2.INTER_LINEAR
            src = cv2.resize(src, (native_size, native_size), interpolation=interp)
            tgt = cv2.resize(tgt, (native_size, native_size), interpolation=interp)
            msk = cv2.resize(msk, (native_size, native_size), interpolation=interp)

        if in_ch == 4:
            inp = np.concatenate([src, msk[..., None]], axis=2)
        else:
            inp = src
        t_in = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)[None])).to(device)
        pred = model(t_in).float().cpu().numpy()[0].transpose(1, 2, 0)
        if in_ch == 4 and (msk == 0).any():
            zero_mask_max = max(zero_mask_max, float(np.abs(pred[msk == 0] - src[msk == 0]).max()))
        pred = np.clip(pred, 0.0, 1.0)

        dt = (tgt - src) * 255.0
        ds = (pred - src) * 255.0
        d_abs = np.abs(dt).max(axis=2)
        act = d_abs >= (act_thr * 255.0)
        mae_all = float(np.abs(pred - tgt).mean() * 255.0)
        mae_all_list.append(mae_all)

        if int(act.sum()) >= 16:
            mae_act = float(np.abs(pred[act] - tgt[act]).mean() * 255.0)
            nt = float(np.linalg.norm(dt.reshape(-1)))
            ns = float(np.linalg.norm(ds.reshape(-1)))
            cos = float(np.dot(dt.reshape(-1), ds.reshape(-1)) / (nt * ns + 1e-8))
            ratio = float(ns / (nt + 1e-6))
            mae_act_list.append(mae_act)
            cos_list.append(cos)
            ratio_list.append(ratio)
            scored_vis.append((rec["key"], float(np.abs(dt).mean()), src, tgt, pred, cos, ratio))
        else:
            neg_list.append(float(np.abs(ds).mean()))

    mean_cos = float(np.mean(cos_list)) if cos_list else 1.0
    mean_ratio = float(np.mean(ratio_list)) if ratio_list else 1.0
    mean_mae_act = float(np.mean(mae_act_list)) if mae_act_list else float(np.mean(mae_all_list))
    mean_mae_all = float(np.mean(mae_all_list)) if mae_all_list else 0.0
    mean_neg = float(np.mean(neg_list)) if neg_list else 0.0

    # Composite lower-is-better score: rewards accurate direction + exact 1.00 strength + low active error
    score = mean_mae_act + 6.0 * (1.0 - mean_cos) + 3.0 * abs(mean_ratio - 1.0) + 2.0 * mean_neg

    if contact_out is not None and scored_vis:
        scored_vis.sort(key=lambda x: x[1], reverse=True)
        picks = scored_vis[:6]
        tile, bar = 256, 20
        canvas = Image.new("RGB", (tile * 5, len(picks) * (tile + bar)), (18, 18, 22))
        draw = ImageDraw.Draw(canvas)
        for r, (key, _, src, tgt, pred, cos, ratio) in enumerate(picks):
            y0 = r * (tile + bar)
            dt6 = np.clip(np.abs(tgt - src) * 6.0, 0.0, 1.0)
            ds6 = np.clip(np.abs(pred - src) * 6.0, 0.0, 1.0)
            for c, (arr, lbl) in enumerate([
                (src, f"{key[:18]} orig"),
                (tgt, "target"),
                (pred, f"v2 cos={cos:.2f} r={ratio:.2f}"),
                (dt6, "target delta x6"),
                (ds6, "prediction delta x6"),
            ]):
                x0 = c * tile
                draw.text((x0 + 4, y0 + 2), lbl[:32], fill=(235, 235, 240))
                u8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
                canvas.paste(Image.fromarray(u8).resize((tile, tile), Image.BILINEAR), (x0, y0 + bar))
        contact_out.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(contact_out, quality=92)

    return {
        "val_n": len(subset),
        "val_pos": len(cos_list),
        "val_neg": len(neg_list),
        "cos": round(mean_cos, 4),
        "mag_ratio": round(mean_ratio, 3),
        "mae_act_u8": round(mean_mae_act, 3),
        "mae_all_u8": round(mean_mae_all, 3),
        "neg_fp_u8": round(mean_neg, 4),
        "zero_mask_max": round(zero_mask_max, 8),
        "composite_score": round(score, 4),
    }


def export_v2_onnx(
    feature: str,
    model: RetouchUNetV2,
    ckpt_path: Path,
    metrics: dict[str, Any],
    native_size: int,
    mask_kind: str,
    sources_info: list[str],
    out_onnx: Path,
) -> dict[str, Any]:
    in_ch = model.in_ch
    model_cpu = RetouchUNetV2(in_ch=in_ch, base=model.base, residual_scale=model.residual_scale, stages=model.stages)
    model_cpu.load_state_dict(model.state_dict(), strict=True)
    model_cpu.eval()

    in_name = "rgb_mask" if in_ch == 4 else "input"
    out_name = "rgb" if in_ch == 4 else "output"

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_onnx.with_suffix(".pending.onnx")
    try:
        with torch.inference_mode():
            torch.onnx.export(
                model_cpu,
                torch.zeros(1, in_ch, 256, 256),
                str(tmp),
                dynamo=False,
                opset_version=18,
                input_names=[in_name],
                output_names=[out_name],
                dynamic_axes={
                    in_name: {0: "batch", 2: "height", 3: "width"},
                    out_name: {0: "batch", 2: "height", 3: "width"},
                },
            )
        onnx.checker.check_model(str(tmp))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(44)
        probes = []
        mask_vals = (0.0, 0.25, 1.0) if in_ch == 4 else (None,)
        for h, w in ((256, 256), (320, 384)):
            for mv in mask_vals:
                x = rng.random((1, in_ch, h, w), dtype=np.float32)
                if mv is not None:
                    x[:, 3] = mv
                with torch.inference_mode():
                    expected = model_cpu(torch.from_numpy(x)).numpy()
                actual = sess.run([out_name], {in_name: x})[0]
                if actual.shape != (1, 3, h, w) or not np.isfinite(actual).all():
                    raise ValueError("ONNX shape/finite failure")
                diff = float(np.abs(expected - actual).max())
                if diff > 1e-4:
                    raise ValueError(f"ONNX parity diff {diff} > 1e-4")
                if mv == 0.0 and not np.array_equal(actual, x[:, :3]):
                    raise ValueError("ONNX zero-mask exact bypass failed")
                probes.append({"shape": list(x.shape), "mask": mv, "max_abs": diff})

        os.replace(tmp, out_onnx)
        report = {
            "schema_version": 4,
            "feature": feature,
            "architecture": f"RetouchUNetV2-SE-MSBot-ch{in_ch}-base{model.base}",
            "status": "passed",
            "onnx": str(out_onnx.resolve()),
            "onnx_sha256": file_sha256(out_onnx),
            "onnx_bytes": out_onnx.stat().st_size,
            "checkpoint": str(ckpt_path.resolve()),
            "checkpoint_sha256": file_sha256(ckpt_path),
            "native_size": native_size,
            "mask_kind": mask_kind,
            "sources": sources_info,
            "evaluation": metrics,
            "numerical_validation": {"provider": "CPUExecutionProvider", "max_abs_tolerance": 1e-4, "probes": probes},
        }
        out_onnx.with_suffix(".onnx.export.json").write_text(json.dumps(report, indent=2))
        return report
    finally:
        if tmp.exists():
            tmp.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--feature", required=True)
    ap.add_argument("--run-name", default=None, help="Optional run subdir name under runs/retouch_v2 (defaults to --feature)")
    ap.add_argument("--sources", nargs="+", required=True, help="List of dir[:weight] dataset roots")
    ap.add_argument("--in-ch", type=int, default=4, choices=(3, 4))
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--stages", type=int, default=4, choices=(4, 5))
    ap.add_argument("--native-size", type=int, default=512)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--mask-kind", default="skin_face_seg")
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--steps-per-epoch", type=int, default=260, help="Fixed sampler budget per epoch so runtime is predictable")
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--act-thr-u8", type=float, default=3.0)
    ap.add_argument("--effect-crop-prob", type=float, default=0.80)
    ap.add_argument("--w-bg", type=float, default=0.65)
    ap.add_argument("--w-neg", type=float, default=0.90)
    ap.add_argument("--darken-only-penalty", type=float, default=0.0)
    ap.add_argument("--wide-exposure-aug", action="store_true", help="Linear-light -1.75..+0.40 EV & WB aug for low-key/stage RAW generalization")
    ap.add_argument("--publish", action="store_true", help="Copy exported ONNX into ml/exports/retouch/<feature>.onnx")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)

    train_recs: list[dict] = []
    val_recs: list[dict] = []
    sources_info: list[str] = []
    for spec in args.sources:
        if ":" in spec:
            d_str, w_str = spec.rsplit(":", 1)
            w = float(w_str)
        else:
            d_str, w = spec, 1.0
        tr, va = discover_source_records(Path(d_str), weight=w, seed=args.seed)
        train_recs.extend(tr)
        val_recs.extend(va)
        sources_info.append(f"{d_str} (w={w}, tr={len(tr)}, va={len(va)})")

    if not train_recs:
        raise RuntimeError(f"No training records found for {args.feature}")

    run_dir = RUNS_V2_ROOT / (args.run_name or args.feature)
    (run_dir / "ckpt").mkdir(parents=True, exist_ok=True)

    act_thr = args.act_thr_u8 / 255.0
    ds = RetouchV2Dataset(
        train_recs,
        crop=args.crop,
        native_size=args.native_size,
        in_ch=args.in_ch,
        effect_crop_prob=args.effect_crop_prob,
        act_thr=act_thr,
        wide_exposure_aug=args.wide_exposure_aug,
    )
    sample_weights = torch.DoubleTensor([r["weight"] for r in train_recs])
    num_samples = max(args.batch * 20, min(len(train_recs) * 2, args.steps_per_epoch * args.batch))
    sampler = WeightedRandomSampler(sample_weights, num_samples=num_samples, replacement=True)
    loader = DataLoader(
        ds,
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=args.workers > 0,
    )

    model = RetouchUNetV2(in_ch=args.in_ch, base=args.base, residual_scale=1.0, stages=args.stages).to(device)
    ema = ModelEMA(model, decay=0.995)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.03)

    print(
        f"\n=== [V2 TRAIN] {args.feature} | GPU={gpu_name} | params={n_params:.2f}M | "
        f"train={len(train_recs)} val={len(val_recs)} | size={args.native_size} crop={args.crop} "
        f"epochs={args.epochs} steps/ep={len(loader)} bs={args.batch} ===",
        flush=True,
    )
    for si in sources_info:
        print(f"    source: {si}", flush=True)

    t0 = time.time()
    best_score = float("inf")
    best_epoch = 0
    best_metrics: dict[str, Any] = {}

    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y, m in loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            m = m.to(device, non_blocking=True)
            inp = torch.cat([x, m], dim=1) if args.in_ch == 4 else x
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = model(inp)
            loss = anti_shrinkage_loss(
                pred.float(),
                y,
                x,
                m,
                in_ch=args.in_ch,
                act_thr=act_thr,
                w_bg=args.w_bg,
                w_neg=args.w_neg,
                darken_only_penalty=args.darken_only_penalty,
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            ema.update(model)
            losses.append(float(loss.detach()))
        scheduler.step()

        if ep == 1 or ep % 4 == 0 or ep == args.epochs:
            metrics = evaluate_val(ema.ema, device, val_recs, args.native_size, args.in_ch, act_thr)
            score = metrics["composite_score"]
            is_best = score < best_score
            if is_best:
                best_score = score
                best_epoch = ep
                best_metrics = metrics
                torch.save(
                    {
                        "feature": args.feature,
                        "epoch": ep,
                        "model": ema.ema.state_dict(),
                        "in_ch": args.in_ch,
                        "base": args.base,
                        "native_size": args.native_size,
                        "mask_kind": args.mask_kind,
                        "metrics": metrics,
                    },
                    run_dir / "ckpt/best.pt",
                )
            print(
                f"  [{args.feature:18s}] ep {ep:2d}/{args.epochs} loss={np.mean(losses):.5f} "
                f"cos={metrics['cos']:.3f} r={metrics['mag_ratio']:.2f} mae_act={metrics['mae_act_u8']:.2f} "
                f"neg={metrics['neg_fp_u8']:.3f} score={score:.3f} {'*BEST*' if is_best else ''} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    best_ck = torch.load(run_dir / "ckpt/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model"], strict=True)
    final_metrics = evaluate_val(
        model, device, val_recs, args.native_size, args.in_ch, act_thr, contact_out=run_dir / "eval_contact.jpg"
    )
    run_onnx = run_dir / f"{args.feature}.onnx"
    report = export_v2_onnx(
        args.feature, model, run_dir / "ckpt/best.pt", final_metrics, args.native_size, args.mask_kind, sources_info, run_onnx
    )

    if args.publish:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_onnx, EXPORTS_DIR / f"{args.feature}.onnx")
        shutil.copy2(run_onnx.with_suffix(".onnx.export.json"), EXPORTS_DIR / f"{args.feature}.onnx.export.json")

    summary = {
        "feature": args.feature,
        "best_epoch": best_epoch,
        "elapsed_sec": round(time.time() - t0, 1),
        "published": bool(args.publish),
        "metrics": final_metrics,
        "onnx_bytes": report["onnx_bytes"],
        "onnx_sha256": report["onnx_sha256"],
    }
    (run_dir / "evaluation.json").write_text(json.dumps(summary, indent=2))
    print(
        f"=== [DONE] {args.feature:18s} ep={best_epoch} cos={final_metrics['cos']:.3f} "
        f"r={final_metrics['mag_ratio']:.2f} mae_act={final_metrics['mae_act_u8']:.2f} "
        f"({summary['elapsed_sec']}s) pub={args.publish} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
