#!/usr/bin/env python3
"""Prepare 22-class face parsing labels from official CelebAMask-HQ masks for `face_parsing_segnext22`.

PixelMaster 22-class semantic index contract (matches `models/custom/face_parsing_segnext22.onnx`
and `rust/pm-ai/src/parser.rs`):
  0: background      1: skin           2: nose           3: eye_g (glasses)
  4: left_eye_white  5: right_eye_white 6: l_brow        7: r_brow
  8: l_ear           9: r_ear          10: mouth         11: u_lip
  12: l_lip          13: hair          14: hat           15: ear_r (earring)
  16: neck_l         17: neck          18: cloth         19: left_iris
  20: right_iris     21: teeth

Note on classes 4/5 (sclera), 19/20 (iris), and 21 (teeth):
  Official CelebAMask-HQ provides `l_eye`, `r_eye`, and `mouth` polygons. This script merges
  all 19 official masks and optionally splits `l_eye/r_eye` into sclera vs iris (by dark-pupil
  luminance clustering inside the eye mask) and `mouth` into oral cavity vs teeth (by bright
  low-saturation pixel clustering inside the mouth mask). These extensions are heuristic
  labels rather than official annotations; manually review and correct them before training.

Usage:
  python3 ml/scripts/prepare_face_parsing_22.py \
    --celeba-dir ml/data/shared/celebamask-hq/CelebAMask-HQ \
    --out-dir ml/data/models/face_parsing/prepared \
    --size 512
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

# Official CelebAMask-HQ part filename -> PixelMaster 22-class base ID (applied in priority order)
CELEBA_ORDER: list[tuple[str, int]] = [
    ("cloth", 18),
    ("neck", 17),
    ("neck_l", 16),
    ("skin", 1),
    ("l_ear", 8),
    ("r_ear", 9),
    ("ear_r", 15),
    ("hair", 13),
    ("hat", 14),
    ("nose", 2),
    ("l_brow", 6),
    ("r_brow", 7),
    ("l_eye", 4),
    ("r_eye", 5),
    ("mouth", 10),
    ("u_lip", 11),
    ("l_lip", 12),
    ("eye_g", 3),
]


def split_iris_and_teeth(rgb: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Refine l_eye/r_eye -> sclera (4/5) + iris (19/20), and mouth (10) -> cavity (10) + teeth (21)."""
    out = label.copy()
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)

    # Split dark iris inside left/right eye polygons
    for eye_cls, iris_cls in ((4, 19), (5, 20)):
        m = (out == eye_cls)
        if m.sum() >= 24:
            vals = gray[m]
            thr = float(np.percentile(vals, 52))
            iris = m & (gray <= thr)
            out[iris] = iris_cls

    # Split bright low-saturation teeth inside inner mouth cavity
    mm = (out == 10)
    if mm.sum() >= 20:
        v_ch = hsv[..., 2]
        s_ch = hsv[..., 1]
        teeth = mm & (v_ch >= max(125.0, float(np.percentile(v_ch[mm], 45)))) & (s_ch <= 95.0)
        out[teeth] = 21
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 22-class face parsing dataset from CelebAMask-HQ.")
    ap.add_argument("--celeba-dir", type=Path, required=True, help="Path to CelebAMask-HQ directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output prepared dataset directory")
    ap.add_argument("--size", type=int, default=512, help="Target square resolution (default: 512)")
    ap.add_argument("--val-ratio", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=0, help="Optional max images (0 = all 30,000)")
    args = ap.parse_args()

    img_src = args.celeba_dir / "CelebA-HQ-img"
    ann_src = args.celeba_dir / "CelebAMask-HQ-mask-anno"
    if not img_src.is_dir() or not ann_src.is_dir():
        raise SystemExit(f"Expected CelebA-HQ-img/ and CelebAMask-HQ-mask-anno/ under {args.celeba_dir}")

    img_out = args.out_dir / "images"
    lbl_out = args.out_dir / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    imgs = sorted(img_src.glob("*.jpg"), key=lambda p: int(p.stem))
    if args.limit > 0:
        imgs = imgs[: args.limit]

    ids: list[str] = []
    for idx, ip in enumerate(imgs, 1):
        img_id = int(ip.stem)
        folder = ann_src / str(img_id // 2000)
        bgr = cv2.imread(str(ip))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(cv2.resize(bgr, (args.size, args.size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        label = np.zeros((args.size, args.size), dtype=np.uint8)
        for part, cid in CELEBA_ORDER:
            mp = folder / f"{img_id:05d}_{part}.png"
            if mp.is_file():
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m is not None:
                    if m.shape[:2] != (args.size, args.size):
                        m = cv2.resize(m, (args.size, args.size), interpolation=cv2.INTER_NEAREST)
                    label[m > 127] = cid
        label = split_iris_and_teeth(rgb, label)
        sid = f"{img_id:05d}"
        cv2.imwrite(str(img_out / f"{sid}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        cv2.imwrite(str(lbl_out / f"{sid}.png"), label)
        ids.append(sid)
        if idx % 1000 == 0 or idx == len(imgs):
            print(f"[face_parsing_22] prepared {idx}/{len(imgs)}")

    rng = random.Random(42)
    shuf = list(ids)
    rng.shuffle(shuf)
    n_val = max(1, int(round(len(shuf) * args.val_ratio)))
    manifest = {
        "feature": "face_parsing_segnext22",
        "num_classes": 22,
        "size": args.size,
        "train_ids": sorted(shuf[n_val:]),
        "val_ids": sorted(shuf[:n_val]),
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Prepared {len(ids)} 22-class samples at {args.out_dir}")


if __name__ == "__main__":
    main()
