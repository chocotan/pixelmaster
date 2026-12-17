#!/usr/bin/env python3
"""Dual-head gated RetouchUNetV2 trainer & ONNX exporter for sparse pinpoint retouching (e.g. `quzhi`).

Architecture (`GatedRetouchUNetV2`):
  - Shared 5-stage SE + MultiScaleBottleneck U-Net (`stages=5`, full-face receptive field).
  - Input RGB is NOT zeroed where `mask == 0`, preserving complete anatomical context
    (eyes, lashes, brows, nostrils, lips, hairline) so pinpoint blemishes/moles are cleanly
    distinguished from dark anatomical structures and beard stubble.
  - Decoupled heads:
      1. `prob_head`: sparse detection probability head trained with continuous Focal BCE,
         per-image Hard-Negative OHEM Top-K BCE, and precision-biased Soft Tversky loss.
      2. `repair_head`: local skin synthesis head trained exclusively on mole core + ring
         support so repair quality is never shrunk toward identity by 99.98% background pixels.
  - Built-in C1 smoothstep deadzone gate `(gate_lo, gate_hi)` calibrated on validation data
    before export, producing true zero background drift outside detected moles while keeping
    100% drop-in `rgb_mask [N,4,H,W] -> rgb [N,3,H,W]` ONNX ABI and exact zero-mask bypass.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import random
import shutil
import sys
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_retouch_v2 import ConvSEBlock, ModelEMA, MultiScaleBottleneck, file_sha256, sobel_grad

ML_ROOT = HERE.parent
EXPORTS_DIR = ML_ROOT / "exports/retouch"
RUNS_ROOT = ML_ROOT / "runs/quzhi_gated"


class GatedRetouchUNetV2(nn.Module):
    """Drop-in 4ch->3ch dual-head gated residual U-Net for sparse facial mole removal."""

    def __init__(self, base: int = 32, stages: int = 5):
        super().__init__()
        if stages not in (4, 5):
            raise ValueError(f"Unsupported stages={stages}")
        self.in_ch = 4
        self.base = base
        self.stages = stages
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.e1 = ConvSEBlock(4, c1)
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

        self.prob_head = nn.Sequential(
            nn.Conv2d(c1, c1, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c1, 1, 1),
        )
        # Prior bias -4.5 -> initial prob ~0.011 (clean sparse startup)
        nn.init.normal_(self.prob_head[-1].weight, mean=0.0, std=1e-2)
        nn.init.constant_(self.prob_head[-1].bias, -4.5)

        self.repair_head = nn.Sequential(
            nn.Conv2d(c1, c1, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(c1, 3, 3, padding=1),
        )
        nn.init.normal_(self.repair_head[-1].weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.repair_head[-1].bias)

        # Calibrated smoothstep gate thresholds (0.0/1.0 = uncalibrated linear gate during training)
        self.register_buffer("gate_lo", torch.tensor(0.0, dtype=torch.float32))
        self.register_buffer("gate_hi", torch.tensor(1.0, dtype=torch.float32))
        self.use_calibrated_gate: bool = False

    def _decode(self, x: torch.Tensor) -> torch.Tensor:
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
        return self.d1(torch.cat([up(d2, s1), s1], dim=1))

    def _apply_gate(self, prob: torch.Tensor) -> torch.Tensor:
        if not self.use_calibrated_gate:
            return prob
        # Non-amplifying C1 soft-deadzone: exact 0 below gate_lo, exact prob above gate_hi (zero overshoot)
        t = torch.clamp((prob - self.gate_lo) / (self.gate_hi - self.gate_lo), 0.0, 1.0)
        return prob * (t * t * (3.0 - 2.0 * t))

    def forward_full(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        rgb = x[:, :3]
        mask = x[:, 3:4]
        d1 = self._decode(x)
        logits = self.prob_head(d1)
        prob = torch.sigmoid(logits)
        gate = self._apply_gate(prob)
        repair_rgb = rgb + self.repair_head(d1)
        out = rgb + gate * (repair_rgb - rgb)
        out = torch.where(mask > 0.0, out, rgb)
        return out, logits, repair_rgb, gate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _, _, _ = self.forward_full(x)
        return out


def _read_rgb(path: Path, size: int) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if im is None:
        raise IOError(f"Failed to read RGB: {path}")
    if im.shape[0] != size or im.shape[1] != size:
        interp = cv2.INTER_AREA if im.shape[0] > size else cv2.INTER_LINEAR
        im = cv2.resize(im, (size, size), interpolation=interp)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def _read_gray(path: Path, size: int) -> np.ndarray:
    im = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if im is None:
        raise IOError(f"Failed to read gray: {path}")
    if im.shape[0] != size or im.shape[1] != size:
        interp = cv2.INTER_AREA if im.shape[0] > size else cv2.INTER_LINEAR
        im = cv2.resize(im, (size, size), interpolation=interp)
    return im.astype(np.float32) / 255.0


def load_manifest_records(data_dir: Path) -> tuple[list[dict], list[dict], dict]:
    mf_path = data_dir / "manifest.json"
    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    items = mf.get("items", {})
    train_recs: list[dict] = []
    val_recs: list[dict] = []
    for split, dst in (("train", train_recs), ("val", val_recs)):
        for key in mf[split]:
            meta = items.get(key, {})
            is_pos = bool(meta.get("is_positive", key not in set(mf.get("val_negatives", []))))
            p_in = data_dir / "input" / f"{key}.png"
            p_mk = data_dir / "masks" / f"{key}.png"
            p_tg = data_dir / "target" / f"{key}.png"
            p_mm = data_dir / "mole_mask" / f"{key}.png"
            p_rp = data_dir / "repair_patch" / f"{key}.png"
            if not (p_in.is_file() and p_mk.is_file() and p_tg.is_file() and p_mm.is_file()):
                continue
            dst.append({
                "id": key,
                "group": meta.get("group", key),
                "dataset": meta.get("dataset", "unknown"),
                "is_positive": is_pos,
                "input": str(p_in),
                "mask": str(p_mk),
                "target": str(p_tg),
                "mole_mask": str(p_mm),
                "repair_patch": str(p_rp) if p_rp.is_file() else None,
            })
    return train_recs, val_recs, mf


class GatedMoleDataset(Dataset):
    def __init__(
        self,
        records: list[dict],
        native_size: int = 768,
        crop: int = 512,
        effect_crop_prob: float = 0.80,
        hflip_prob: float = 0.50,
        wide_exposure_aug: bool = True,
        noise_blur_prob: float = 0.20,
        scale_jitter_prob: float = 0.30,
    ):
        self.records = records
        self.native_size = native_size
        self.crop = crop
        self.effect_crop_prob = effect_crop_prob
        self.hflip_prob = hflip_prob
        self.wide_exposure_aug = wide_exposure_aug
        self.noise_blur_prob = noise_blur_prob
        self.scale_jitter_prob = scale_jitter_prob

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        sz = self.native_size
        src = _read_rgb(Path(rec["input"]), sz)
        tgt = _read_rgb(Path(rec["target"]), sz)
        msk = _read_gray(Path(rec["mask"]), sz)
        mm = _read_gray(Path(rec["mole_mask"]), sz)
        if rec["repair_patch"] is not None:
            rep = _read_rgb(Path(rec["repair_patch"]), sz)
            rep_sup = (rep.max(axis=2) > 0.0).astype(np.float32)
        else:
            rep = np.zeros_like(src)
            rep_sup = np.zeros((sz, sz), dtype=np.float32)

        # Mild scale jitter [0.90, 1.12] around face center to generalize across slight ROI framing shifts
        if self.scale_jitter_prob > 0.0 and random.random() < self.scale_jitter_prob:
            sc = random.uniform(0.90, 1.12)
            nsz = max(self.crop, int(round(sz * sc)))
            interp = cv2.INTER_AREA if nsz < sz else cv2.INTER_LINEAR
            src = cv2.resize(src, (nsz, nsz), interpolation=interp)
            tgt = cv2.resize(tgt, (nsz, nsz), interpolation=interp)
            msk = cv2.resize(msk, (nsz, nsz), interpolation=interp)
            mm = cv2.resize(mm, (nsz, nsz), interpolation=interp)
            if rep_sup.any():
                rep = cv2.resize(rep, (nsz, nsz), interpolation=interp)
                rep_sup = (cv2.resize(rep_sup, (nsz, nsz), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.float32)
            else:
                rep = np.zeros_like(src)
                rep_sup = np.zeros((nsz, nsz), dtype=np.float32)

        h, w = src.shape[:2]
        c = min(self.crop, h, w)
        if h > c or w > c:
            y0 = random.randint(0, h - c)
            x0 = random.randint(0, w - c)
            if rec["is_positive"] and random.random() < self.effect_crop_prob:
                ys, xs = np.where(mm >= 0.15)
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
            mm = mm[y0:y0 + c, x0:x0 + c]
            rep = rep[y0:y0 + c, x0:x0 + c]
            rep_sup = rep_sup[y0:y0 + c, x0:x0 + c]

        if random.random() < self.hflip_prob:
            src = np.ascontiguousarray(src[:, ::-1])
            tgt = np.ascontiguousarray(tgt[:, ::-1])
            msk = np.ascontiguousarray(msk[:, ::-1])
            mm = np.ascontiguousarray(mm[:, ::-1])
            rep = np.ascontiguousarray(rep[:, ::-1])
            rep_sup = np.ascontiguousarray(rep_sup[:, ::-1])

        # Synchronized linear-light exposure & WB augmentation (covers dark studio RAWs to bright flash)
        if self.wide_exposure_aug and random.random() < 0.65:
            ev = random.uniform(-1.75, -0.25) if random.random() < 0.55 else random.uniform(-0.25, 0.45)
            g_ev = 2.0 ** ev
            r_wb = random.uniform(0.92, 1.08)
            b_wb = random.uniform(0.92, 1.08)
            gains = np.array([g_ev * r_wb, g_ev, g_ev * b_wb], dtype=np.float32)

            def apply_ev(arr: np.ndarray) -> np.ndarray:
                lin = np.power(np.clip(arr, 0.0, 1.0), 2.2) * gains
                return np.power(np.clip(lin, 0.0, 1.0), 1.0 / 2.2)

            src = apply_ev(src)
            tgt = apply_ev(tgt)
            if rep_sup.any():
                rep = apply_ev(rep)
                rep[rep_sup < 0.5] = 0.0
            tgt[msk == 0.0] = src[msk == 0.0]

        # Mild camera ISO grain / subtle defocus matching real RAW/JPEG previews (applied identically to src/tgt/rep)
        if self.noise_blur_prob > 0.0 and random.random() < self.noise_blur_prob:
            if random.random() < 0.5:
                sigma = random.uniform(0.35, 0.85)
                src = cv2.GaussianBlur(src, (3, 3), sigma)
                tgt = cv2.GaussianBlur(tgt, (3, 3), sigma)
                if rep_sup.any():
                    rep = cv2.GaussianBlur(rep, (3, 3), sigma)
                    rep[rep_sup < 0.5] = 0.0
            else:
                std = random.uniform(0.004, 0.016)
                noise = np.random.normal(0.0, std, size=src.shape).astype(np.float32)
                src = np.clip(src + noise, 0.0, 1.0)
                tgt = np.clip(tgt + noise, 0.0, 1.0)
                if rep_sup.any():
                    rep = np.clip(rep + noise, 0.0, 1.0)
                    rep[rep_sup < 0.5] = 0.0
            tgt[msk == 0.0] = src[msk == 0.0]

        # Ensure exact zero-mask invariance on mole_mask
        mm[msk == 0.0] = 0.0

        return (
            torch.from_numpy(np.ascontiguousarray(src.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(tgt.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(msk[None])),
            torch.from_numpy(np.ascontiguousarray(mm[None])),
            torch.from_numpy(np.ascontiguousarray(rep.transpose(2, 0, 1))),
            torch.from_numpy(np.ascontiguousarray(rep_sup[None])),
            torch.tensor(1.0 if rec["is_positive"] else 0.0, dtype=torch.float32),
        )


def dual_head_mole_loss(
    out_rgb: torch.Tensor,
    logits: torch.Tensor,
    repair_rgb: torch.Tensor,
    src: torch.Tensor,
    tgt: torch.Tensor,
    mask: torch.Tensor,
    mole_gt: torch.Tensor,
    rep_patch: torch.Tensor,
    rep_sup: torch.Tensor,
    ohem_k: int = 256,
    tversky_alpha: float = 0.50,
    tversky_beta: float = 0.50,
    pos_bce_weight: float = 1.15,
    rep_weight: float = 4.0,
    detach_repair_in_comp: bool = True,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Decomposed detection + repair + composed loss with per-image Hard-Negative OHEM."""
    valid = (mask > 0.0).float()
    y = mole_gt.clamp(0.0, 1.0) * valid
    prob = torch.sigmoid(logits)

    # --- 1. Detection Head Loss: RetinaNet Positive-Anchored Focal BCE + OHEM Top-K BG BCE + Soft Tversky ---
    B = logits.shape[0]
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    focal_w = (y - prob).abs().pow(2.0)
    pos_sel = (y >= 0.10).float() * valid
    bg_sel = (y < 0.02).float() * valid

    pos_mass = pos_sel.sum()
    if pos_mass > 1.0:
        # Weight core mole pixels higher than soft fringe
        pw = pos_sel * (1.0 + 2.0 * y)
        loss_bce_pos = (bce * focal_w * pw).sum() / pw.sum().clamp(min=64.0)
    else:
        loss_bce_pos = logits.new_tensor(0.0)

    # Anchor BG focal sum to batch scale (NOT 1M bg pixels) so background equilibrium stays p_bg < 0.02
    bg_mass = bg_sel.sum().clamp(min=1.0)
    loss_bce_bg = (bce * focal_w * bg_sel).sum() / (float(B) * 64.0)

    # Vectorized per-image OHEM Top-K on valid background pixels (no GPU-CPU syncs)
    bg_flat = (bg_sel[:, 0] > 0.5).flatten(1)
    bce_bg_masked = torch.where(bg_flat, bce[:, 0].flatten(1), bce.new_full((), -1.0))
    k_bce = min(ohem_k, bce_bg_masked.shape[1])
    topk_bce, _ = torch.topk(bce_bg_masked, k_bce, dim=1, largest=True, sorted=False)
    valid_bce = (topk_bce >= 0.0).float()
    loss_ohem = (topk_bce.clamp(min=0.0) * valid_bce).sum() / valid_bce.sum().clamp(min=1.0)

    # Batch Soft Tversky (precision-biased: alpha_fp=0.65 > beta_fn=0.35)
    if pos_mass > 4.0:
        tp = (prob * y * valid).sum()
        fp = (prob * (1.0 - y) * valid).sum()
        fn = ((1.0 - prob) * y * valid).sum()
        tversky = (tp + 1.0) / (tp + tversky_alpha * fp + tversky_beta * fn + 1.0)
        loss_tversky = 1.0 - tversky
    else:
        loss_tversky = logits.new_tensor(0.0)

    loss_det = pos_bce_weight * loss_bce_pos + 1.00 * loss_bce_bg + 0.50 * loss_ohem + 0.70 * loss_tversky

    # --- 2. Repair Head Loss: ONLY on dilated mole support (core + local skin ring) ---
    rs = (rep_sup > 0.5).float() * valid
    rs_mass = rs.sum()
    if rs_mass > 4.0:
        rep_w = rs * (1.0 + 3.0 * y)
        loss_rep_l1 = ((repair_rgb - rep_patch).abs() * rep_w).sum() / (rep_w.sum().clamp(min=1.0) * 3.0)
        rx, ry = sobel_grad(repair_rgb)
        tx, ty = sobel_grad(rep_patch)
        rsx = rs[:, :, :, 1:] * rs[:, :, :, :-1]
        rsy = rs[:, :, 1:, :] * rs[:, :, :-1, :]
        gx = ((rx - tx).abs() * rsx).sum() / (rsx.sum().clamp(min=1.0) * 3.0)
        gy = ((ry - ty).abs() * rsy).sum() / (rsy.sum().clamp(min=1.0) * 3.0)
        loss_rep_grad = 0.5 * (gx + gy)
        loss_rep = loss_rep_l1 + 0.20 * loss_rep_grad
    else:
        loss_rep = logits.new_tensor(0.0)
    # Gentle identity anchor for repair_head far from moles so it stays numerically well-behaved
    far_bg = (1.0 - rs) * valid
    loss_rep_anchor = ((repair_rgb - src).abs() * far_bg).sum() / (far_bg.sum().clamp(min=1.0) * 3.0)

    # --- 3. End-to-End Composed Loss (detach repair_rgb so repair head never learns 1/prob overshoot) ---
    if detach_repair_in_comp:
        out_comp = torch.where(mask > 0.0, src + prob * (repair_rgb.detach() - src), src)
    else:
        out_comp = out_rgb
    dt = tgt - src
    ds = out_comp - src
    d_abs = dt.abs().amax(dim=1, keepdim=True)
    act = ((d_abs >= (6.0 / 255.0)) & (valid > 0.5)).float()
    err = (out_comp - tgt).abs()
    act_w = act * (1.0 + 4.0 * (d_abs / 0.15).clamp(0.0, 2.5))
    act_sum = act_w.sum()
    loss_comp_act = (err * act_w).sum() / (act_sum * 3.0) if act_sum > 1.0 else logits.new_tensor(0.0)
    loss_comp_bg = (ds.abs() * bg_sel).sum() / (bg_mass * 3.0)
    loss_comp_bg_sq = ((ds * ds) * bg_sel).sum() / (bg_mass * 3.0)

    # Vectorized Top-K composed background drift (prevents any single bright false-positive dot)
    drift_masked = torch.where(bg_flat, ds.abs().amax(dim=1).flatten(1), ds.new_full((), -1.0))
    k_comp = min(128, drift_masked.shape[1])
    topk_drift, _ = torch.topk(drift_masked, k_comp, dim=1, largest=True, sorted=False)
    valid_drift = (topk_drift >= 0.0).float()
    loss_comp_ohem = (topk_drift.clamp(min=0.0) * valid_drift).sum() / valid_drift.sum().clamp(min=1.0)

    loss_comp = 1.50 * loss_comp_act + 1.20 * loss_comp_bg + 6.0 * loss_comp_bg_sq + 0.35 * loss_comp_ohem

    total = loss_det + rep_weight * loss_rep + 0.02 * loss_rep_anchor + 1.5 * loss_comp
    parts = {
        "det": float(loss_det.detach()),
        "ohem": float(loss_ohem.detach()),
        "tv": float(loss_tversky.detach()),
        "rep": float(loss_rep.detach()),
        "comp": float(loss_comp.detach()),
    }
    return total, parts


class ValMoleDataset(Dataset):
    """Lightweight validation loader returning uint8 RGB + float32 mask for fast batched GPU eval."""

    def __init__(self, records: list[dict], native_size: int):
        self.records = records
        self.native_size = native_size

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        sz = self.native_size
        src = _read_rgb(Path(rec["input"]), sz)
        tgt = _read_rgb(Path(rec["target"]), sz)
        msk = _read_gray(Path(rec["mask"]), sz)
        inp = np.concatenate([src, msk[..., None]], axis=2)
        src_u8 = np.clip(np.round(src * 255.0), 0, 255).astype(np.uint8)
        tgt_u8 = np.clip(np.round(tgt * 255.0), 0, 255).astype(np.uint8)
        return (
            idx,
            torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1))),
            torch.from_numpy(src_u8),
            torch.from_numpy(tgt_u8),
            torch.from_numpy(np.ascontiguousarray(msk)),
        )


def build_val_gt_cache(val_records: list[dict], native_size: int, workers: int = 4) -> list[dict]:
    """Precompute static GT mole components, active pixels, and background masks once per validation set."""
    ds = ValMoleDataset(val_records, native_size)
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=workers)
    gt_cache: list[dict | None] = [None] * len(val_records)
    dil_kernel = np.ones((15, 15), np.uint8)

    for idxs, _, src_u8_b, tgt_u8_b, msk_b in loader:
        src_np = src_u8_b.numpy()
        tgt_np = tgt_u8_b.numpy()
        msk_np = msk_b.numpy()
        for bi, idx_t in enumerate(idxs):
            idx = int(idx_t)
            rec = val_records[idx]
            s_u8 = src_np[bi]
            t_u8 = tgt_np[bi]
            msk = msk_np[bi]
            entry: dict[str, Any] = {
                "rec": rec,
                "valid": msk > 0.0,
                "bg_eval": msk > 0.1,
                "act_idx": None,
                "act_src": None,
                "act_tgt": None,
                "mole_comps": [],
                "strength": 0.0,
            }
            if rec["is_positive"]:
                d_gt = np.abs(t_u8.astype(np.int16) - s_u8.astype(np.int16)).max(axis=2)
                act_mask = d_gt >= 8
                act_flat = np.flatnonzero(act_mask.ravel())
                if act_flat.size > 0:
                    s_flat = s_u8.reshape(-1, 3)[act_flat].astype(np.float32) / 255.0
                    t_flat = t_u8.reshape(-1, 3)[act_flat].astype(np.float32) / 255.0
                    entry["act_idx"] = act_flat.astype(np.int32)
                    entry["act_src"] = s_flat
                    entry["act_tgt"] = t_flat
                entry["strength"] = float(d_gt.max()) * min(int((d_gt >= 12).sum()), 800)

                n_lbl, labels, st, _ = cv2.connectedComponentsWithStats((d_gt >= 10).astype(np.uint8), 8)
                comps = []
                for ci in range(1, n_lbl):
                    if st[ci, cv2.CC_STAT_AREA] < 4:
                        continue
                    r_flat = np.flatnonzero((labels == ci).ravel()).astype(np.int32)
                    sr = s_u8.reshape(-1, 3)[r_flat].astype(np.float32) / 255.0
                    tr = t_u8.reshape(-1, 3)[r_flat].astype(np.float32) / 255.0
                    gt_e = float(np.abs(tr - sr).mean()) * 255.0
                    comps.append((r_flat, sr, tr, gt_e))
                entry["mole_comps"] = comps

                gt_dil = cv2.dilate((d_gt >= 3).astype(np.uint8), dil_kernel) > 0
                entry["bg_eval"] = (~gt_dil) & (msk > 0.1)
            gt_cache[idx] = entry
    return [e for e in gt_cache if e is not None]


@torch.inference_mode()
def collect_val_predictions(
    model: GatedRetouchUNetV2,
    device: torch.device,
    val_records: list[dict],
    native_size: int,
    gt_cache: list[dict] | None = None,
    batch_size: int = 8,
    workers: int = 4,
    prob_keep_floor: float = 0.08,
) -> list[dict]:
    """Run batched forward_full on validation set and keep compact sparse summaries (<150 MB RAM)."""
    if gt_cache is None:
        gt_cache = build_val_gt_cache(val_records, native_size, workers=workers)
    model.eval()
    ds = ValMoleDataset(val_records, native_size)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=(device.type == "cuda"))
    outputs: list[dict | None] = [None] * len(val_records)

    for idxs, inp_b, src_u8_b, _, msk_b in loader:
        inp_g = inp_b.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out_rgb, logits, repair_rgb, _ = model.forward_full(inp_g)
        prob_b = torch.sigmoid(logits.float())[:, 0].cpu().numpy()
        rep_b = repair_rgb.float().permute(0, 2, 3, 1).cpu().numpy()
        out_b = out_rgb.float().permute(0, 2, 3, 1).cpu().numpy()
        src_u8_np = src_u8_b.numpy()
        msk_np = msk_b.numpy()

        for bi, idx_t in enumerate(idxs):
            idx = int(idx_t)
            gt = gt_cache[idx]
            src_f = src_u8_np[bi].astype(np.float32) / 255.0
            msk = msk_np[bi]
            prob = prob_b[bi]
            rep = rep_b[bi]
            out_raw = out_b[bi]
            zm = float(np.abs(out_raw[msk == 0.0] - src_f[msk == 0.0]).max()) if (msk == 0.0).any() else 0.0

            H, W = prob.shape
            p_flat = prob.ravel()
            r_flat = rep.reshape(-1, 3)

            # Extract predictions on GT active & mole regions (tiny arrays)
            act_prob = p_flat[gt["act_idx"]] if gt["act_idx"] is not None else None
            act_rep = r_flat[gt["act_idx"]] if gt["act_idx"] is not None else None
            comp_preds = [(p_flat[r_idx], r_flat[r_idx]) for (r_idx, _, _, _) in gt["mole_comps"]]

            # Extract sparse candidate pixels for background/negative FP evaluation (capped for RAM safety)
            bg_region = gt["bg_eval"] if gt["rec"]["is_positive"] else gt["valid"]
            cand_mask = bg_region & (prob >= prob_keep_floor)
            cand_ys, cand_xs = np.nonzero(cand_mask)
            cand_overflow = False
            if cand_ys.size > 25000:
                cand_overflow = True
                cand_flat_all = cand_ys.astype(np.int32) * W + cand_xs.astype(np.int32)
                top_idx = np.argpartition(p_flat[cand_flat_all], -25000)[-25000:]
                cand_ys = cand_ys[top_idx]
                cand_xs = cand_xs[top_idx]
            cand_flat = cand_ys.astype(np.int32) * W + cand_xs.astype(np.int32)
            cand_prob = p_flat[cand_flat].astype(np.float16)
            cand_src_u8 = src_u8_np[bi].reshape(-1, 3)[cand_flat]
            cand_rep_f16 = r_flat[cand_flat].astype(np.float16)

            # Raw (uncalibrated) negative metrics computed once while full arrays are in L3 cache
            raw_neg_mae = 0.0
            raw_neg_max = 0.0
            raw_neg_px8 = 0
            raw_fp_blobs = 0
            raw_pos_bg_px8 = 0
            raw_pos_bg_max = 0.0
            out_c = np.clip(out_raw, 0.0, 1.0)
            d_raw = np.abs(out_c - src_f).max(axis=2) * 255.0
            if gt["rec"]["is_positive"]:
                bg_d = d_raw[bg_region]
                if bg_d.size > 0:
                    raw_pos_bg_px8 = int((bg_d >= 8.0).sum())
                    raw_pos_bg_max = float(bg_d.max())
                    if raw_pos_bg_max >= 12.0:
                        hit12_raw = (d_raw >= 12.0) & bg_region
                        if int(hit12_raw.sum()) > 12000:
                            raw_fp_blobs = 50
                        else:
                            n_fp, _, st_fp, _ = cv2.connectedComponentsWithStats(hit12_raw.astype(np.uint8), 8)
                            raw_fp_blobs = sum(1 for i in range(1, n_fp) if st_fp[i, cv2.CC_STAT_AREA] >= 4)
            else:
                raw_neg_mae = float(np.abs(out_c - src_f).mean() * 255.0)
                raw_neg_max = float(d_raw.max())
                raw_neg_px8 = int((d_raw >= 8.0).sum())
                if raw_neg_max >= 12.0:
                    hit12_raw = d_raw >= 12.0
                    if int(hit12_raw.sum()) > 12000:
                        raw_fp_blobs = 50
                    else:
                        n_fp, _, st_fp, _ = cv2.connectedComponentsWithStats(hit12_raw.astype(np.uint8), 8)
                        raw_fp_blobs = sum(1 for i in range(1, n_fp) if st_fp[i, cv2.CC_STAT_AREA] >= 4)

            outputs[idx] = {
                "gt": gt,
                "H": H,
                "W": W,
                "zero_mask_max": zm,
                "act_prob": act_prob,
                "act_rep": act_rep,
                "comp_preds": comp_preds,
                "cand_ys": cand_ys.astype(np.int16),
                "cand_xs": cand_xs.astype(np.int16),
                "cand_prob": cand_prob,
                "cand_src_u8": cand_src_u8,
                "cand_rep_f16": cand_rep_f16,
                "cand_overflow": cand_overflow,
                "raw_neg_mae": raw_neg_mae,
                "raw_neg_max": raw_neg_max,
                "raw_neg_px8": raw_neg_px8,
                "raw_fp_blobs": raw_fp_blobs,
                "raw_pos_bg_px8": raw_pos_bg_px8,
                "raw_pos_bg_max": raw_pos_bg_max,
            }
    return [o for o in outputs if o is not None]


def score_predictions(
    cached: list[dict],
    gate_lo: float = 0.0,
    gate_hi: float = 1.0,
    calibrated: bool = False,
) -> dict[str, Any]:
    mole_total = 0
    mole_det50 = 0
    mole_miss20 = 0
    mole_reds: list[float] = []
    fp_blobs_total = 0
    neg_fp_px8: list[int] = []
    neg_fp_max: list[float] = []
    neg_fp_mae_u8: list[float] = []
    pos_act_err_sum = 0.0
    pos_act_id_sum = 0.0
    pos_act_px_sum = 0
    pos_bg_px8: list[int] = []
    pos_bg_max: list[float] = []
    zero_mask_max = 0.0
    by_ds: dict[str, dict[str, list[float]]] = {}
    span = max(gate_hi - gate_lo, 1e-6)

    def apply_gate(p: np.ndarray) -> np.ndarray:
        if not calibrated:
            return p
        t = np.clip((p - gate_lo) / span, 0.0, 1.0)
        return p * (t * t * (3.0 - 2.0 * t))

    for item in cached:
        gt = item["gt"]
        rec = gt["rec"]
        zero_mask_max = max(zero_mask_max, item["zero_mask_max"])
        ds_name = rec["dataset"]
        ds_bucket = by_ds.setdefault(ds_name, {"mole_reds": [], "neg_max": [], "fp_blobs": []})

        if rec["is_positive"]:
            if gt["act_idx"] is not None:
                g = apply_gate(item["act_prob"])[:, None]
                pred_act = np.clip(gt["act_src"] + g * (item["act_rep"] - gt["act_src"]), 0.0, 1.0)
                n_act = int(gt["act_idx"].size)
                pos_act_err_sum += float(np.abs(pred_act - gt["act_tgt"]).mean()) * 255.0 * n_act
                pos_act_id_sum += float(np.abs(gt["act_src"] - gt["act_tgt"]).mean()) * 255.0 * n_act
                pos_act_px_sum += n_act

            for (_, sr, tr, gt_e), (cp, cr) in zip(gt["mole_comps"], item["comp_preds"]):
                mole_total += 1
                g = apply_gate(cp)[:, None]
                pr = np.clip(sr + g * (cr - sr), 0.0, 1.0)
                pm_e = float(np.abs(pr - tr).mean()) * 255.0
                red = (1.0 - pm_e / max(gt_e, 1e-3)) * 100.0
                mole_reds.append(red)
                ds_bucket["mole_reds"].append(red)
                if red >= 50.0:
                    mole_det50 += 1
                elif red < 20.0:
                    mole_miss20 += 1

            if not calibrated:
                pos_bg_px8.append(item["raw_pos_bg_px8"])
                pos_bg_max.append(item["raw_pos_bg_max"])
                n_fp_blobs = item["raw_fp_blobs"]
            else:
                sel = item["cand_prob"] > gate_lo
                if not np.any(sel):
                    pos_bg_px8.append(0)
                    pos_bg_max.append(0.0)
                    n_fp_blobs = 0
                else:
                    g = apply_gate(item["cand_prob"][sel].astype(np.float32))[:, None]
                    cs = item["cand_src_u8"][sel].astype(np.float32) / 255.0
                    cp_rgb = np.clip(cs + g * (item["cand_rep_f16"][sel].astype(np.float32) - cs), 0.0, 1.0)
                    d_sparse = np.abs(cp_rgb - cs).max(axis=1) * 255.0
                    pos_bg_px8.append(int((d_sparse >= 8.0).sum()))
                    mx = float(d_sparse.max())
                    pos_bg_max.append(mx)
                    hit12 = d_sparse >= 12.0
                    n_hit12 = int(hit12.sum())
                    if n_hit12 > 12000:
                        n_fp_blobs = 50
                    elif n_hit12 >= 4:
                        ys = item["cand_ys"][sel][hit12]
                        xs = item["cand_xs"][sel][hit12]
                        y0, y1 = int(ys.min()), int(ys.max()) + 1
                        x0, x1 = int(xs.min()), int(xs.max()) + 1
                        patch = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                        patch[ys - y0, xs - x0] = 1
                        n_fp, _, st_fp, _ = cv2.connectedComponentsWithStats(patch, 8)
                        n_fp_blobs = sum(1 for i in range(1, n_fp) if st_fp[i, cv2.CC_STAT_AREA] >= 4)
                    else:
                        n_fp_blobs = 0
            fp_blobs_total += n_fp_blobs
            ds_bucket["fp_blobs"].append(float(n_fp_blobs))
        else:
            if not calibrated:
                neg_fp_px8.append(item["raw_neg_px8"])
                neg_fp_max.append(item["raw_neg_max"])
                neg_fp_mae_u8.append(item["raw_neg_mae"])
                ds_bucket["neg_max"].append(item["raw_neg_max"])
                n_fp_blobs = item["raw_fp_blobs"]
            else:
                sel = item["cand_prob"] > gate_lo
                if not np.any(sel):
                    neg_fp_px8.append(0)
                    neg_fp_max.append(0.0)
                    neg_fp_mae_u8.append(0.0)
                    ds_bucket["neg_max"].append(0.0)
                    n_fp_blobs = 0
                else:
                    g = apply_gate(item["cand_prob"][sel].astype(np.float32))[:, None]
                    cs = item["cand_src_u8"][sel].astype(np.float32) / 255.0
                    cp_rgb = np.clip(cs + g * (item["cand_rep_f16"][sel].astype(np.float32) - cs), 0.0, 1.0)
                    abs_diff = np.abs(cp_rgb - cs) * 255.0
                    d_sparse = abs_diff.max(axis=1)
                    mx = float(d_sparse.max())
                    neg_fp_px8.append(int((d_sparse >= 8.0).sum()))
                    neg_fp_max.append(mx)
                    neg_fp_mae_u8.append(float(abs_diff.sum() / (item["H"] * item["W"] * 3.0)))
                    ds_bucket["neg_max"].append(mx)
                    hit12 = d_sparse >= 12.0
                    n_hit12 = int(hit12.sum())
                    if n_hit12 > 12000:
                        n_fp_blobs = 50
                    elif n_hit12 >= 4:
                        ys = item["cand_ys"][sel][hit12]
                        xs = item["cand_xs"][sel][hit12]
                        y0, y1 = int(ys.min()), int(ys.max()) + 1
                        x0, x1 = int(xs.min()), int(xs.max()) + 1
                        patch = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
                        patch[ys - y0, xs - x0] = 1
                        n_fp, _, st_fp, _ = cv2.connectedComponentsWithStats(patch, 8)
                        n_fp_blobs = sum(1 for i in range(1, n_fp) if st_fp[i, cv2.CC_STAT_AREA] >= 4)
                    else:
                        n_fp_blobs = 0
            fp_blobs_total += n_fp_blobs
            ds_bucket["fp_blobs"].append(float(n_fp_blobs))

    n_all = max(1, len(cached))
    act_mae_u8 = pos_act_err_sum / max(1, pos_act_px_sum)
    act_id_u8 = pos_act_id_sum / max(1, pos_act_px_sum)
    eff_red_pct = (1.0 - act_mae_u8 / max(act_id_u8, 1e-6)) * 100.0
    recall50 = 100.0 * mole_det50 / max(1, mole_total)
    miss20 = 100.0 * mole_miss20 / max(1, mole_total)
    med_red = float(np.median(mole_reds)) if mole_reds else 0.0
    fp_per_img = fp_blobs_total / n_all
    neg_px8_med = float(np.median(neg_fp_px8)) if neg_fp_px8 else 0.0
    neg_max_med = float(np.median(neg_fp_max)) if neg_fp_max else 0.0
    neg_max_p90 = float(np.percentile(neg_fp_max, 90)) if neg_fp_max else 0.0
    neg_mae_u8 = float(np.mean(neg_fp_mae_u8)) if neg_fp_mae_u8 else 0.0
    pos_bg_px8_med = float(np.median(pos_bg_px8)) if pos_bg_px8 else 0.0

    # Higher-is-better composite quality score
    quality_score = (
        recall50
        + 0.6 * med_red
        + 0.4 * eff_red_pct
        - 18.0 * fp_per_img
        - 0.35 * max(0.0, neg_max_p90 - 4.0)
        - 0.15 * neg_px8_med
    )

    per_dataset = {}
    for ds_name, b in sorted(by_ds.items()):
        per_dataset[ds_name] = {
            "moles": len(b["mole_reds"]),
            "med_red_pct": round(float(np.median(b["mole_reds"])), 1) if b["mole_reds"] else None,
            "recall50_pct": round(100.0 * sum(r >= 50.0 for r in b["mole_reds"]) / len(b["mole_reds"]), 1) if b["mole_reds"] else None,
            "fp_blobs_per_img": round(float(np.mean(b["fp_blobs"])), 3) if b["fp_blobs"] else 0.0,
            "neg_max_p90_u8": round(float(np.percentile(b["neg_max"], 90)), 1) if b["neg_max"] else None,
            "neg_max_worst_u8": round(float(max(b["neg_max"])), 1) if b["neg_max"] else None,
        }

    return {
        "val_total": len(cached),
        "val_positives": sum(1 for c in cached if c["gt"]["rec"]["is_positive"]),
        "val_negatives": sum(1 for c in cached if not c["gt"]["rec"]["is_positive"]),
        "gate_lo": round(gate_lo, 4),
        "gate_hi": round(gate_hi, 4),
        "calibrated": calibrated,
        "mole_total": mole_total,
        "mole_recall50_pct": round(recall50, 2),
        "mole_miss20_pct": round(miss20, 2),
        "mole_med_red_pct": round(med_red, 2),
        "effect_reduction_pct": round(eff_red_pct, 2),
        "pos_active_mae_u8": round(act_mae_u8, 3),
        "id_active_mae_u8": round(act_id_u8, 3),
        "fp_blobs_total": fp_blobs_total,
        "fp_blobs_per_img": round(fp_per_img, 4),
        "neg_fp_mae_u8": round(neg_mae_u8, 5),
        "neg_fp_px8_med": round(neg_px8_med, 1),
        "neg_fp_max_med_u8": round(neg_max_med, 2),
        "neg_fp_max_p90_u8": round(neg_max_p90, 2),
        "pos_bg_px8_med": round(pos_bg_px8_med, 1),
        "zero_mask_max": round(zero_mask_max, 8),
        "quality_score": round(quality_score, 3),
        "per_dataset": per_dataset,
    }


def calibrate_gate(cached: list[dict]) -> tuple[float, float, dict[str, Any]]:
    """Sweep non-amplifying soft-deadzone thresholds (lo, hi) on full validation predictions."""
    best = None
    for lo in (0.04, 0.06, 0.08, 0.10, 0.12, 0.15, 0.18, 0.22):
        for span in (0.08, 0.12, 0.18, 0.25):
            hi = min(0.60, round(lo + span, 2))
            if hi <= lo + 0.04:
                continue
            m = score_predictions(cached, gate_lo=lo, gate_hi=hi, calibrated=True)
            # Prefer exact-zero median negative drift (neg_fp_max_med_u8 <= 0.5) with highest quality score
            clean_bonus = 25.0 if (m["neg_fp_max_med_u8"] <= 0.5 and m["neg_fp_px8_med"] == 0.0) else 0.0
            key = clean_bonus + m["quality_score"]
            if best is None or key > best[0]:
                best = (key, lo, hi, m)
    assert best is not None
    return best[1], best[2], best[3]


@torch.inference_mode()
def save_acceptance_sheets(
    model: GatedRetouchUNetV2,
    device: torch.device,
    cached: list[dict],
    gate_lo: float,
    gate_hi: float,
    out_dir: Path,
    native_size: int,
) -> None:
    """Save the two required acceptance long-sheets (outputs + magnified diffs) plus a hard-negative sheet."""
    model.eval()
    prev_cal = model.use_calibrated_gate
    model.gate_lo.fill_(gate_lo)
    model.gate_hi.fill_(gate_hi)
    model.use_calibrated_gate = True

    def run_one(rec: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = _read_rgb(Path(rec["input"]), native_size)
        tgt = _read_rgb(Path(rec["target"]), native_size)
        msk = _read_gray(Path(rec["mask"]), native_size)
        inp = np.concatenate([src, msk[..., None]], axis=2)
        t_in = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)[None])).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            pred_t = model(t_in)
        pred = np.clip(pred_t.float()[0].cpu().numpy().transpose(1, 2, 0), 0.0, 1.0)
        return src, tgt, pred

    try:
        pos_items = [c for c in cached if c["gt"]["rec"]["is_positive"]]
        pos_items.sort(key=lambda c: c["gt"]["strength"], reverse=True)

        picks = []
        seen_ds: dict[str, int] = {}
        for item in pos_items:
            ds = item["gt"]["rec"]["dataset"]
            if seen_ds.get(ds, 0) < 2:
                picks.append(item)
                seen_ds[ds] = seen_ds.get(ds, 0) + 1
            if len(picks) >= 8:
                break
        if len(picks) < 8:
            for item in pos_items:
                if item not in picks:
                    picks.append(item)
                if len(picks) >= 8:
                    break

        tile, bar = 320, 24
        eff_canvas = Image.new("RGB", (tile * 3, len(picks) * (tile + bar)), (18, 18, 22))
        dif_canvas = Image.new("RGB", (tile * 3, len(picks) * (tile + bar)), (18, 18, 22))
        d_eff = ImageDraw.Draw(eff_canvas)
        d_dif = ImageDraw.Draw(dif_canvas)
        gain = 6.0

        for row_i, item in enumerate(picks):
            rec = item["gt"]["rec"]
            src, tgt, pred = run_one(rec)
            d_gt = np.abs(tgt - src).max(axis=2) * 255.0
            ys, xs = np.where(d_gt >= 12.0)
            cy = int(np.median(ys)) if ys.size >= 4 else native_size // 2
            cx = int(np.median(xs)) if xs.size >= 4 else native_size // 2
            half = 160
            cx = max(half, min(native_size - half, cx))
            cy = max(half, min(native_size - half, cy))
            sl = (slice(cy - half, cy + half), slice(cx - half, cx + half))

            s_c = np.clip(np.round(src[sl] * 255.0), 0, 255).astype(np.uint8)
            p_c = np.clip(np.round(pred[sl] * 255.0), 0, 255).astype(np.uint8)
            t_c = np.clip(np.round(tgt[sl] * 255.0), 0, 255).astype(np.uint8)
            dp_c = np.clip(np.round(np.abs(pred[sl] - src[sl]) * 255.0 * gain), 0, 255).astype(np.uint8)
            dt_c = np.clip(np.round(np.abs(tgt[sl] - src[sl]) * 255.0 * gain), 0, 255).astype(np.uint8)

            act = d_gt >= 10.0
            red = (1.0 - float(np.abs(pred[act] - tgt[act]).mean()) / max(float(np.abs(src[act] - tgt[act]).mean()), 1e-5)) * 100.0 if act.any() else 0.0
            y0 = row_i * (tile + bar)
            k = rec["id"]
            for ci, (arr, lbl) in enumerate([
                (s_c, f"Orig | {k[:22]}"),
                (p_c, f"New GatedV2 | red={red:.1f}%"),
                (t_c, f"Target | {rec['dataset']}"),
            ]):
                x0 = ci * tile
                d_eff.text((x0 + 6, y0 + 4), lbl[:38], fill=(235, 235, 240))
                eff_canvas.paste(Image.fromarray(arr), (x0, y0 + bar))
            for ci, (arr, lbl) in enumerate([
                (s_c, f"Orig | {k[:22]}"),
                (dp_c, f"|New - Orig| x{int(gain)} (max={int(np.abs(pred[sl]-src[sl]).max()*255)})"),
                (dt_c, f"|Target - Orig| x{int(gain)} (max={int(np.abs(tgt[sl]-src[sl]).max()*255)})"),
            ]):
                x0 = ci * tile
                d_dif.text((x0 + 6, y0 + 4), lbl[:40], fill=(235, 235, 240))
                dif_canvas.paste(Image.fromarray(arr), (x0, y0 + bar))

        eff_canvas.save(out_dir / "eval_compare.jpg", quality=94)
        dif_canvas.save(out_dir / "eval_diff6x.jpg", quality=94)

        # Hard-negative sheet: show the 6 worst negative samples (largest calibrated false diff)
        neg_items = [c for c in cached if not c["gt"]["rec"]["is_positive"]]
        if neg_items:
            span = max(gate_hi - gate_lo, 1e-6)
            neg_scored = []
            for item in neg_items:
                sel = item["cand_prob"] > gate_lo
                if np.any(sel):
                    p_sel = item["cand_prob"][sel].astype(np.float32)
                    t = np.clip((p_sel - gate_lo) / span, 0.0, 1.0)
                    g = (p_sel * (t * t * (3.0 - 2.0 * t)))[:, None]
                    cs = item["cand_src_u8"][sel].astype(np.float32) / 255.0
                    cp = np.clip(cs + g * (item["cand_rep_f16"][sel].astype(np.float32) - cs), 0.0, 1.0)
                    mx = float((np.abs(cp - cs).max(axis=1) * 255.0).max())
                else:
                    mx = 0.0
                neg_scored.append((mx, item))
            neg_scored.sort(key=lambda x: x[0], reverse=True)
            worst = neg_scored[:6]
            ntile = 256
            ncanvas = Image.new("RGB", (ntile * 3, len(worst) * (ntile + bar)), (18, 18, 22))
            ndraw = ImageDraw.Draw(ncanvas)
            for ri, (_, item) in enumerate(worst):
                rec = item["gt"]["rec"]
                src, _, pred = run_one(rec)
                mx = float(np.abs(pred - src).max() * 255.0)
                y0 = ri * (ntile + bar)
                s_u8 = np.clip(np.round(src * 255.0), 0, 255).astype(np.uint8)
                p_u8 = np.clip(np.round(pred * 255.0), 0, 255).astype(np.uint8)
                d8 = np.clip(np.round(np.abs(pred - src) * 255.0 * 8.0), 0, 255).astype(np.uint8)
                for ci, (arr, lbl) in enumerate([
                    (s_u8, f"Neg Orig | {rec['id'][:20]}"),
                    (p_u8, f"New GatedV2 | maxFP={mx:.1f}u8"),
                    (d8, f"|New - Orig| x8 (worst neg #{ri+1})"),
                ]):
                    x0 = ci * ntile
                    ndraw.text((x0 + 4, y0 + 4), lbl[:34], fill=(235, 235, 240))
                    ncanvas.paste(Image.fromarray(arr).resize((ntile, ntile), Image.Resampling.BILINEAR), (x0, y0 + bar))
            ncanvas.save(out_dir / "eval_neg_worst_diff8x.jpg", quality=93)
    finally:
        model.use_calibrated_gate = prev_cal


def export_gated_onnx(
    feature: str,
    model: GatedRetouchUNetV2,
    ckpt_path: Path,
    manifest_path: Path,
    metrics: dict[str, Any],
    native_size: int,
    mask_kind: str,
    out_onnx: Path,
) -> dict[str, Any]:
    model_cpu = GatedRetouchUNetV2(base=model.base, stages=model.stages)
    model_cpu.load_state_dict(model.state_dict(), strict=True)
    model_cpu.use_calibrated_gate = True
    model_cpu.eval()

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_onnx.with_suffix(".pending.onnx")
    try:
        with torch.inference_mode():
            torch.onnx.export(
                model_cpu,
                torch.zeros(1, 4, 256, 256),
                str(tmp),
                dynamo=False,
                opset_version=18,
                input_names=["rgb_mask"],
                output_names=["rgb"],
                dynamic_axes={
                    "rgb_mask": {0: "batch", 2: "height", 3: "width"},
                    "rgb": {0: "batch", 2: "height", 3: "width"},
                },
            )
        onnx.checker.check_model(str(tmp))
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        sess = ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(2026)
        probes = []
        for h, w in ((256, 256), (320, 384), (native_size, native_size)):
            for mv in (0.0, 0.25, 1.0):
                x = rng.random((1, 4, h, w), dtype=np.float32)
                x[:, 3] = mv
                with torch.inference_mode():
                    expected = model_cpu(torch.from_numpy(x)).numpy()
                actual = sess.run(["rgb"], {"rgb_mask": x})[0]
                if actual.shape != (1, 3, h, w) or not np.isfinite(actual).all():
                    raise ValueError(f"ONNX shape/finite failure for {(h, w)}")
                diff = float(np.abs(expected - actual).max())
                if diff > 1e-4:
                    raise ValueError(f"ONNX parity diff {diff} > 1e-4 at {(h, w)} mask={mv}")
                if mv == 0.0 and not np.array_equal(actual, x[:, :3]):
                    raise ValueError("ONNX zero-mask bypass is not bit-exact")
                probes.append({"input_shape": list(x.shape), "mask": mv, "max_abs": diff})

        os.replace(tmp, out_onnx)
        report = {
            "schema_version": 3,
            "feature": feature,
            "architecture": f"GatedRetouchUNetV2-stages{model.stages}-base{model.base}-RGBMask4-RGB3",
            "status": "passed",
            "onnx": str(out_onnx.relative_to(ML_ROOT.parent)),
            "onnx_sha256": file_sha256(out_onnx),
            "onnx_bytes": out_onnx.stat().st_size,
            "checkpoint": str(ckpt_path.relative_to(ML_ROOT.parent)),
            "checkpoint_sha256": file_sha256(ckpt_path),
            "pairs_manifest": str(manifest_path.relative_to(ML_ROOT.parent)),
            "pairs_manifest_sha256": file_sha256(manifest_path),
            "native_size": native_size,
            "mask_kind": mask_kind,
            "gate_calibration": {
                "gate_lo": float(model_cpu.gate_lo.item()),
                "gate_hi": float(model_cpu.gate_hi.item()),
                "curve": "prob_times_smoothstep",
            },
            "evaluation": metrics,
            "tensor_contract": {
                "input": "float32 NCHW RGB[0,1]+mask[0,1], 4 channels",
                "output": "3-channel RGB raw endpoint",
                "spatial_multiple": 32 if model.stages == 5 else 16,
                "zero_mask": "torch.where exact RGB copy",
            },
            "numerical_validation": {
                "provider": "CPUExecutionProvider",
                "max_abs_tolerance": 1e-4,
                "probes": probes,
            },
        }
        out_onnx.with_suffix(".onnx.export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return report
    finally:
        if tmp.exists():
            tmp.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--feature", default="quzhi")
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--data-dir", required=True, help="Relative to repo root or ml/")
    ap.add_argument("--base", type=int, default=32)
    ap.add_argument("--stages", type=int, choices=(4, 5), default=5)
    ap.add_argument("--native-size", type=int, default=768)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--epochs", type=int, default=36)
    ap.add_argument("--steps-per-epoch", type=int, default=350)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--pos-sample-ratio", type=float, default=0.72)
    ap.add_argument("--effect-crop-prob", type=float, default=0.80)
    ap.add_argument("--ohem-k", type=int, default=256)
    ap.add_argument("--tversky-alpha", type=float, default=0.50)
    ap.add_argument("--tversky-beta", type=float, default=0.50)
    ap.add_argument("--pos-bce-weight", type=float, default=1.15)
    ap.add_argument("--rep-weight", type=float, default=4.0)
    ap.add_argument("--init-from", type=str, default=None, help="Optional checkpoint path for stage-2 fine-tuning")
    ap.add_argument("--eval-interval", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=20261217)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--publish", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = (ML_ROOT.parent / data_dir) if (ML_ROOT.parent / data_dir).exists() else (ML_ROOT / data_dir)
    data_dir = data_dir.resolve()
    run_dir = RUNS_ROOT / args.run_name
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = True

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for GatedRetouchUNetV2 training")
    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    use_bf16 = torch.cuda.is_bf16_supported()

    train_recs, val_recs, manifest = load_manifest_records(data_dir)
    n_tr_pos = sum(r["is_positive"] for r in train_recs)
    n_tr_neg = len(train_recs) - n_tr_pos
    n_va_pos = sum(r["is_positive"] for r in val_recs)
    n_va_neg = len(val_recs) - n_va_pos
    print(
        f"[{args.feature}] run={args.run_name} device={gpu_name} bf16={use_bf16} "
        f"train={len(train_recs)} (pos={n_tr_pos}, neg={n_tr_neg}) "
        f"val={len(val_recs)} (pos={n_va_pos}, neg={n_va_neg})",
        flush=True,
    )

    run_config = {
        "feature": args.feature,
        "run_name": args.run_name,
        "data_dir": str(data_dir.relative_to(ML_ROOT.parent)) if data_dir.is_relative_to(ML_ROOT.parent) else str(data_dir),
        "manifest_sha256": file_sha256(data_dir / "manifest.json"),
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "onnxruntime": ort.__version__,
        "device": gpu_name,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "bf16": use_bf16,
        "args": vars(args),
        "train_counts": {"total": len(train_recs), "pos": n_tr_pos, "neg": n_tr_neg},
        "val_counts": {"total": len(val_recs), "pos": n_va_pos, "neg": n_va_neg},
    }
    (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    model = GatedRetouchUNetV2(base=args.base, stages=args.stages).to(device)
    ema = ModelEMA(model, decay=0.995)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * args.steps_per_epoch

    def lr_lambda(step: int) -> float:
        warmup = min(300, total_steps // 10)
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = float(step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_epoch = 1
    global_step = 0
    best_score = -1e9
    best_epoch = 0

    last_ckpt = ckpt_dir / "last.pt"
    best_ckpt = ckpt_dir / "best.pt"
    if (args.resume or args.eval_only) and (best_ckpt.is_file() or last_ckpt.is_file()):
        ck_path = best_ckpt if (args.eval_only and best_ckpt.is_file()) else last_ckpt
        ck = torch.load(ck_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        ema.ema.load_state_dict(ck["ema"], strict=True)
        if not args.eval_only and "optimizer" in ck:
            optimizer.load_state_dict(ck["optimizer"])
            scheduler.load_state_dict(ck["scheduler"])
            start_epoch = int(ck["epoch"]) + 1
            global_step = int(ck.get("global_step", 0))
            best_score = float(ck.get("best_score", -1e9))
            best_epoch = int(ck.get("best_epoch", 0))
        print(f"[resume] Loaded {ck_path} (start_epoch={start_epoch}, best_score={best_score:.3f})", flush=True)
    elif args.init_from:
        init_path = Path(args.init_from)
        if not init_path.is_absolute():
            init_path = (ML_ROOT.parent / init_path).resolve()
        ck = torch.load(init_path, map_location=device, weights_only=False)
        sd = ck.get("ema", ck.get("model", ck))
        model.load_state_dict(sd, strict=True)
        model.gate_lo.fill_(0.0)
        model.gate_hi.fill_(1.0)
        model.use_calibrated_gate = False
        ema.ema.load_state_dict(model.state_dict(), strict=True)
        print(f"[init-from] Loaded weights from {init_path}", flush=True)

    # Balanced positive/negative weighted sampler
    pos_w = args.pos_sample_ratio / max(1, n_tr_pos)
    neg_w = (1.0 - args.pos_sample_ratio) / max(1, n_tr_neg)
    sample_weights = [pos_w if r["is_positive"] else neg_w for r in train_recs]
    sampler = WeightedRandomSampler(sample_weights, num_samples=args.steps_per_epoch * args.batch, replacement=True)

    ds_train = GatedMoleDataset(
        train_recs,
        native_size=args.native_size,
        crop=args.crop,
        effect_crop_prob=args.effect_crop_prob,
    )
    loader = DataLoader(
        ds_train,
        batch_size=args.batch,
        sampler=sampler,
        num_workers=args.workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=(args.workers > 0),
    )

    t0 = time.time()
    val_gt_cache = build_val_gt_cache(val_recs, args.native_size, workers=args.workers)
    print(f"[val-cache] precomputed {len(val_gt_cache)} val GT records in {time.time()-t0:.1f}s", flush=True)
    history_path = run_dir / "epochs.jsonl"
    if not args.eval_only:
        for ep in range(start_epoch, args.epochs + 1):
            model.train()
            ep_t0 = time.time()
            loss_sums = {"total": 0.0, "det": 0.0, "ohem": 0.0, "tv": 0.0, "rep": 0.0, "comp": 0.0}
            n_batches = 0
            for src, tgt, msk, mm, rep_patch, rep_sup, _ in loader:
                src = src.to(device, non_blocking=True)
                tgt = tgt.to(device, non_blocking=True)
                msk = msk.to(device, non_blocking=True)
                mm = mm.to(device, non_blocking=True)
                rep_patch = rep_patch.to(device, non_blocking=True)
                rep_sup = rep_sup.to(device, non_blocking=True)
                inp = torch.cat([src, msk], dim=1)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    out_rgb, logits, repair_rgb, _ = model.forward_full(inp)
                loss, parts = dual_head_mole_loss(
                    out_rgb.float(),
                    logits.float(),
                    repair_rgb.float(),
                    src,
                    tgt,
                    msk,
                    mm,
                    rep_patch,
                    rep_sup,
                    ohem_k=args.ohem_k,
                    tversky_alpha=args.tversky_alpha,
                    tversky_beta=args.tversky_beta,
                    pos_bce_weight=args.pos_bce_weight,
                    rep_weight=args.rep_weight,
                    detach_repair_in_comp=True,
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                ema.update(model)
                global_step += 1
                loss_sums["total"] += float(loss.detach())
                for k, v in parts.items():
                    loss_sums[k] += v
                n_batches += 1

            avg_l = {k: round(v / max(1, n_batches), 5) for k, v in loss_sums.items()}
            train_s = time.time() - ep_t0
            do_eval = (ep == 1) or (ep % args.eval_interval == 0) or (ep == args.epochs)
            val_metrics = None
            is_best = False
            if do_eval:
                val_t0 = time.time()
                cached = collect_val_predictions(
                    ema.ema,
                    device,
                    val_recs,
                    args.native_size,
                    gt_cache=val_gt_cache,
                    batch_size=4,
                    workers=args.workers,
                    prob_keep_floor=0.03,
                )
                val_s = time.time() - val_t0
                cal_t0 = time.time()
                raw_m = score_predictions(cached, calibrated=False)
                lo, hi, cal_m = calibrate_gate(cached)
                cal_s = time.time() - cal_t0
                cand_mean = float(np.mean([c["cand_prob"].size for c in cached]))
                val_metrics = {"raw": raw_m, "calibrated": cal_m}
                if cal_m["quality_score"] > best_score:
                    best_score = cal_m["quality_score"]
                    best_epoch = ep
                    is_best = True
                    ema.ema.gate_lo.fill_(lo)
                    ema.ema.gate_hi.fill_(hi)
                    torch.save(
                        {
                            "feature": args.feature,
                            "epoch": ep,
                            "global_step": global_step,
                            "model": model.state_dict(),
                            "ema": ema.ema.state_dict(),
                            "best_score": best_score,
                            "best_epoch": best_epoch,
                            "gate_lo": lo,
                            "gate_hi": hi,
                            "metrics": cal_m,
                            "base": args.base,
                            "stages": args.stages,
                            "native_size": args.native_size,
                        },
                        best_ckpt,
                    )
                print(
                    f"  ep {ep:2d}/{args.epochs} (tr={train_s:.0f}s,val={val_s:.0f}s,cal={cal_s:.1f}s,cand={cand_mean:.0f}) "
                    f"loss={avg_l['total']:.4f}(det={avg_l['det']:.3f},ohem={avg_l['ohem']:.3f},rep={avg_l['rep']:.3f},cmp={avg_l['comp']:.3f}) | "
                    f"cal[{lo:.2f},{hi:.2f}] rec50={cal_m['mole_recall50_pct']:.1f}% med={cal_m['mole_med_red_pct']:.1f}% "
                    f"FP/img={cal_m['fp_blobs_per_img']:.3f} negP90={cal_m['neg_fp_max_p90_u8']:.1f}u8 "
                    f"score={cal_m['quality_score']:.1f} {'*BEST*' if is_best else ''}",
                    flush=True,
                )
            else:
                print(
                    f"  ep {ep:2d}/{args.epochs} (tr={train_s:.0f}s) "
                    f"loss={avg_l['total']:.4f}(det={avg_l['det']:.3f},ohem={avg_l['ohem']:.3f},rep={avg_l['rep']:.3f},cmp={avg_l['comp']:.3f}) "
                    f"lr={scheduler.get_last_lr()[0]:.2e}",
                    flush=True,
                )

            torch.save(
                {
                    "feature": args.feature,
                    "epoch": ep,
                    "global_step": global_step,
                    "model": model.state_dict(),
                    "ema": ema.ema.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                },
                last_ckpt,
            )
            with history_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({"epoch": ep, "loss": avg_l, "val": val_metrics, "elapsed_s": round(time.time() - t0, 1)}) + "\n")

    # Final evaluation + calibration + contact sheets + ONNX export on best EMA checkpoint
    best_ck = torch.load(best_ckpt, map_location=device, weights_only=False)
    ema.ema.load_state_dict(best_ck["ema"], strict=True)
    ema.ema.use_calibrated_gate = False
    cached = collect_val_predictions(
        ema.ema,
        device,
        val_recs,
        args.native_size,
        gt_cache=val_gt_cache,
        batch_size=4,
        workers=args.workers,
        prob_keep_floor=0.03,
    )
    raw_final = score_predictions(cached, calibrated=False)
    lo, hi, cal_final = calibrate_gate(cached)
    ema.ema.gate_lo.fill_(lo)
    ema.ema.gate_hi.fill_(hi)
    ema.ema.use_calibrated_gate = True

    # Persist final calibrated gate into best.pt
    best_ck["ema"] = ema.ema.state_dict()
    best_ck["gate_lo"] = lo
    best_ck["gate_hi"] = hi
    best_ck["metrics"] = cal_final
    torch.save(best_ck, best_ckpt)

    save_acceptance_sheets(ema.ema, device, cached, lo, hi, run_dir, args.native_size)

    mask_kind = str(manifest.get("mask_kind", "skin_face_seg"))
    run_onnx = run_dir / f"{args.feature}.onnx"
    onnx_report = export_gated_onnx(
        args.feature,
        ema.ema,
        best_ckpt,
        data_dir / "manifest.json",
        cal_final,
        args.native_size,
        mask_kind,
        run_onnx,
    )

    summary = {
        "feature": args.feature,
        "run_name": args.run_name,
        "best_epoch": int(best_ck.get("best_epoch", best_ck.get("epoch", 0))),
        "elapsed_sec": round(time.time() - t0, 1),
        "gate_lo": lo,
        "gate_hi": hi,
        "raw_metrics": raw_final,
        "calibrated_metrics": cal_final,
        "onnx_sha256": onnx_report["onnx_sha256"],
        "onnx_bytes": onnx_report["onnx_bytes"],
        "published": False,
    }
    if args.publish:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_onnx, EXPORTS_DIR / f"{args.feature}.onnx")
        shutil.copy2(run_onnx.with_suffix(".onnx.export.json"), EXPORTS_DIR / f"{args.feature}.onnx.export.json")
        summary["published"] = True

    (run_dir / "evaluation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n=== FINISHED {args.run_name} (ep={summary['best_epoch']}, {(time.time()-t0)/60:.1f}m) ===\n"
        f"  gate=[{lo:.2f}, {hi:.2f}] | recall50={cal_final['mole_recall50_pct']:.1f}% | med_red={cal_final['mole_med_red_pct']:.1f}%\n"
        f"  FP blobs/img={cal_final['fp_blobs_per_img']:.3f} ({cal_final['fp_blobs_total']} total) | "
        f"neg_px8_med={cal_final['neg_fp_px8_med']} | neg_max_p90={cal_final['neg_fp_max_p90_u8']:.1f}u8 | zero_mask={cal_final['zero_mask_max']}\n"
        f"  per_dataset: {json.dumps(cal_final['per_dataset'])}\n"
        f"  ONNX: {run_onnx} ({onnx_report['onnx_bytes']/1e6:.2f} MB, sha256={onnx_report['onnx_sha256'][:16]})",
        flush=True,
    )


if __name__ == "__main__":
    main()
