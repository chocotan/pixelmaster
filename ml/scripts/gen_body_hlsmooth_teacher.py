#!/usr/bin/env python3
"""Open-source algorithmic Frequency Separation teacher for `body_hlsmooth` (身体高低频磨皮).

Generates studio-grade edge-preserving Frequency Separation target images strictly inside
the body-only skin mask (`body_skin & ~dilated(face_skin)`):
  1. Telea-extrapolates skin color across mask boundaries so bilateral filtering never bleeds
     dark clothing/background halos into skin edges.
  2. Two-stage edge-preserving bilateral low-frequency smoothing (`d=21, sigmaColor=36` +
     `d=15, sigmaColor=24`) evens out mottled skin tone & shadow blotches while preserving
     limb silhouettes and collarbones.
  3. High-frequency pore/texture detail (`src - low_src`) is preserved at `--hf-keep 0.55`
     so skin stays realistic instead of plastic.
  4. Strictly composites output inside the binary/soft `masks/<id>.png` (`outside == input`).

Usage:
  python3 ml/scripts/gen_body_hlsmooth_teacher.py \
    --pair-dir ml/data/models/body_hlsmooth/pairs/v2-freqsep \
    --hf-keep 0.55
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np


def frequency_separation_body(rgb_u8: np.ndarray, mask_u8: np.ndarray, hf_keep: float = 0.55) -> np.ndarray:
    """Compute edge-preserving Frequency Separation smoothed body skin."""
    mask_f = (mask_u8.astype(np.float32) / 255.0)[..., None]
    if mask_f.max() < 0.05:
        return rgb_u8.copy()

    # 1. Extrapolate skin across outside-mask boundary (prevents dark cloth/BG bleeding)
    outside = (mask_u8 < 128).astype(np.uint8) * 255
    # Only inpaint a narrow 16px band outside the skin mask for speed & stability
    skin_dil = cv2.dilate((mask_u8 >= 128).astype(np.uint8) * 255, np.ones((33, 33), np.uint8))
    band = cv2.bitwise_and(outside, skin_dil)
    bgr = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR)
    if band.any():
        extrap_bgr = cv2.inpaint(bgr, band, inpaintRadius=7, flags=cv2.INPAINT_TELEA)
    else:
        extrap_bgr = bgr

    # 2. Extract original high-frequency skin texture via gentle Gaussian low-pass
    src_f = extrap_bgr.astype(np.float32)
    low_base = cv2.GaussianBlur(src_f, (0, 0), sigmaX=4.0)
    hf = src_f - low_base

    # 3. Two-stage edge-preserving bilateral low-frequency evening
    lf1 = cv2.bilateralFilter(extrap_bgr, d=21, sigmaColor=36, sigmaSpace=18)
    lf2 = cv2.bilateralFilter(lf1, d=15, sigmaColor=24, sigmaSpace=12).astype(np.float32)

    # 4. Recombine smoothed low-frequency + preserved skin pore high-frequency
    recomb_bgr = np.clip(lf2 + hf * hf_keep, 0.0, 255.0)
    recomb_rgb = cv2.cvtColor(recomb_bgr.astype(np.uint8), cv2.COLOR_BGR2RGB).astype(np.float32)

    # 5. Strictly mask-composite so non-body pixels are bit-identical to input
    soft_m = cv2.GaussianBlur(mask_f[..., 0], (0, 0), sigmaX=1.2)[..., None]
    soft_m = np.where(mask_f > 0.0, soft_m, 0.0)
    out = rgb_u8.astype(np.float32) * (1.0 - soft_m) + recomb_rgb * soft_m
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate open-source Frequency Separation targets for body_hlsmooth.")
    ap.add_argument("--pair-dir", type=Path, required=True, help="Pair directory containing inputs/ and masks/")
    ap.add_argument("--hf-keep", type=float, default=0.55, help="High-frequency skin pore retention ratio (default: 0.55)")
    ap.add_argument("--overwrite", action="store_true", help="Re-generate existing target PNGs")
    args = ap.parse_args()

    inp_dir = args.pair_dir / ("inputs" if (args.pair_dir / "inputs").is_dir() else "input")
    msk_dir = args.pair_dir / "masks"
    tgt_dir = args.pair_dir / ("targets" if (args.pair_dir / "inputs").is_dir() else "target")
    tgt_dir.mkdir(parents=True, exist_ok=True)

    imgs = sorted(p for p in inp_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if not imgs:
        raise SystemExit(f"No input images found in {inp_dir}")

    t0 = time.time()
    done = 0
    for idx, p in enumerate(imgs, 1):
        out_p = tgt_dir / f"{p.stem}.png"
        if out_p.is_file() and not args.overwrite:
            continue
        msk_p = msk_dir / f"{p.stem}.png"
        if not msk_p.is_file():
            continue
        bgr = cv2.imread(str(p))
        msk = cv2.imread(str(msk_p), cv2.IMREAD_GRAYSCALE)
        if bgr is None or msk is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        tgt_rgb = frequency_separation_body(rgb, msk, hf_keep=args.hf_keep)
        cv2.imwrite(str(out_p), cv2.cvtColor(tgt_rgb, cv2.COLOR_RGB2BGR))
        done += 1
        if idx % 200 == 0 or idx == len(imgs):
            print(f"[body_hlsmooth teacher] {idx}/{len(imgs)} generated={done} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
