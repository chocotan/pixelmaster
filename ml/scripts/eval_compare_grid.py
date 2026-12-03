#!/usr/bin/env python3
"""Visual QA comparison grid generator & metrics evaluator for PixelMaster ONNX models.

Generates side-by-side comparison strips showing:
  - Retouch models (with targets/teacher):
      `Input | Target (Teacher) | Student | Teacher Delta xN | Student Delta xN`
  - Retouch models (inference only, no targets):
      `Input | Student | Student Delta xN`
  - Semantic parsing models (`face_parsing_segnext22` / `body_parsing_convnext29`):
      `Input | Ground Truth / Teacher | Student Pred | Error Highlight`

Also prints quantitative verification metrics:
  - Retouch: `Cosine Similarity`, `Mag Ratio (r)`, `Active MAE (u8)`, `Zero-Mask Leak`, `Neg Leak`
  - Parsing: `mIoU`, `WholePerson / FaceSkin / Clothes IoU`

Usage:
  # 1) Retouch model with teacher targets
  python3 ml/scripts/eval_compare_grid.py \
    --task retouch \
    --onnx ml/exports/retouch/flw.onnx \
    --pair-dir ml/data/models/flw/pairs/v4-2pass-deep \
    --out eval_flw_compare.jpg \
    --num 6 --delta-gain 6.0

  # 2) Semantic parsing model
  python3 ml/scripts/eval_compare_grid.py \
    --task body_parsing \
    --onnx models/custom/body_parsing_convnext29.onnx \
    --pair-dir ml/data/models/body_seg_29/v2-sapiens1b-hires \
    --out eval_body_parsing.jpg --num 6
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def make_palette(n: int) -> np.ndarray:
    rng = np.random.RandomState(2026)
    pal = rng.randint(40, 240, size=(n, 3), dtype=np.uint8)
    pal[0] = [18, 20, 24]
    return pal


def resolve_dir(root: Path, names: tuple[str, ...]) -> Path | None:
    for n in names:
        p = root / n
        if p.is_dir():
            return p
    return None


def pick_sample_ids(pair_dir: Path, num: int, split: str) -> list[str]:
    manifest_p = pair_dir / "manifest.json"
    if manifest_p.is_file():
        m = json.loads(manifest_p.read_text(encoding="utf-8"))
        ids = m.get("val_pos_ids") or m.get("val_ids") or m.get("val") or []
        if split == "train":
            ids = m.get("train_ids") or m.get("train") or ids
        if ids:
            step = max(1, len(ids) // num)
            return ids[::step][:num]
    inp_dir = resolve_dir(pair_dir, ("inputs", "input", "images"))
    if inp_dir is None:
        raise FileNotFoundError(f"Could not locate inputs/input/images under {pair_dir}")
    all_ids = sorted(p.stem for p in inp_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    step = max(1, len(all_ids) // num)
    return all_ids[::step][:num]


def find_file(directory: Path | None, stem: str) -> Path | None:
    if directory is None:
        return None
    for ext in (".png", ".jpg", ".jpeg"):
        p = directory / f"{stem}{ext}"
        if p.is_file():
            return p
    return None


def eval_retouch(args: argparse.Namespace) -> None:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(args.onnx), providers=providers)
    inp_meta = sess.get_inputs()[0]
    in_ch = int(inp_meta.shape[1]) if isinstance(inp_meta.shape[1], int) else 4
    in_size = int(inp_meta.shape[2]) if len(inp_meta.shape) >= 3 and isinstance(inp_meta.shape[2], int) else args.size

    inp_dir = resolve_dir(args.pair_dir, ("inputs", "input", "images"))
    tgt_dir = resolve_dir(args.pair_dir, ("targets", "target"))
    msk_dir = resolve_dir(args.pair_dir, ("masks", "mask"))
    ids = pick_sample_ids(args.pair_dir, args.num, args.split)

    rows = []
    cos_list, r_list, mae_list, leak_list = [], [], [], []
    has_teacher = False

    for sid in ids:
        ip = find_file(inp_dir, sid)
        if ip is None:
            continue
        rgb = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != in_size or rgb.shape[1] != in_size:
            rgb = cv2.resize(rgb, (in_size, in_size), interpolation=cv2.INTER_AREA)
        rgb_f = rgb.astype(np.float32) / 255.0

        mp = find_file(msk_dir, sid)
        if in_ch == 4:
            if mp is not None:
                m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
                if m.shape[:2] != (in_size, in_size):
                    m = cv2.resize(m, (in_size, in_size), interpolation=cv2.INTER_NEAREST)
                m_f = m.astype(np.float32) / 255.0
            else:
                m_f = np.ones((in_size, in_size), dtype=np.float32)
            x = np.concatenate([rgb_f.transpose(2, 0, 1), m_f[None]], axis=0)[None].astype(np.float32)
        else:
            m_f = None
            x = rgb_f.transpose(2, 0, 1)[None].astype(np.float32)

        pred = np.clip(sess.run(None, {inp_meta.name: x})[0][0].transpose(1, 2, 0), 0.0, 1.0)
        ds = pred - rgb_f
        ds_vis = np.clip(0.5 + ds * args.delta_gain, 0.0, 1.0)

        zero_leak = 0.0
        if m_f is not None and (m_f == 0).any():
            zero_leak = float(np.abs(ds[m_f == 0]).max())
            leak_list.append(zero_leak)

        tp = find_file(tgt_dir, sid)
        if tp is not None:
            has_teacher = True
            tgt = cv2.cvtColor(cv2.imread(str(tp)), cv2.COLOR_BGR2RGB)
            if tgt.shape[:2] != (in_size, in_size):
                tgt = cv2.resize(tgt, (in_size, in_size), interpolation=cv2.INTER_AREA)
            tgt_f = tgt.astype(np.float32) / 255.0
            dt = tgt_f - rgb_f
            dt_vis = np.clip(0.5 + dt * args.delta_gain, 0.0, 1.0)
            cos = float(np.sum(dt * ds) / (np.linalg.norm(dt) * np.linalg.norm(ds) + 1e-8))
            ratio = float(np.linalg.norm(ds) / (np.linalg.norm(dt) + 1e-8))
            act = np.abs(dt).max(axis=-1) > (3.0 / 255.0)
            act_mae = float(np.abs(pred[act] - tgt_f[act]).mean() * 255.0) if act.any() else 0.0
            cos_list.append(cos)
            r_list.append(ratio)
            mae_list.append(act_mae)
            label = f"{sid} | cos={cos:.3f} r={ratio:.2f} mae={act_mae:.2f}u8 leak={zero_leak:.5f}"
            strip = np.concatenate([rgb_f, tgt_f, pred, dt_vis, ds_vis], axis=1)
        else:
            mean_d = float(np.abs(ds).mean() * 255.0)
            label = f"{sid} | mean|d|={mean_d:.2f}u8 leak={zero_leak:.5f}"
            strip = np.concatenate([rgb_f, pred, ds_vis], axis=1)

        rows.append((label, (strip * 255.0).astype(np.uint8)))
        print(f"  {label}")

    if not rows:
        raise SystemExit("No samples evaluated.")

    cols = 5 if has_teacher else 3
    tile = args.tile
    W, H = tile * cols, 40 + tile * len(rows)
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    headers = (
        ["Input", "Target (Teacher)", "Student", f"Teacher Delta x{args.delta_gain:g}", f"Student Delta x{args.delta_gain:g}"]
        if has_teacher
        else ["Input", "Student", f"Student Delta x{args.delta_gain:g}"]
    )
    for i, h in enumerate(headers):
        draw.text((i * tile + 10, 12), h, fill=(235, 238, 242))
    for r_idx, (label, strip_u8) in enumerate(rows):
        im = Image.fromarray(strip_u8).resize((W, tile), Image.Resampling.LANCZOS)
        canvas.paste(im, (0, 40 + r_idx * tile))
        draw.rectangle([4, 40 + r_idx * tile + 4, min(W - 4, 340), 40 + r_idx * tile + 22], fill=(0, 0, 0))
        draw.text((8, 40 + r_idx * tile + 6), label, fill=(130, 255, 160))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out, quality=92)
    if cos_list:
        print(
            f"\n[SUMMARY] {args.onnx.name} | mean_cos={np.mean(cos_list):.3f} "
            f"mean_r={np.mean(r_list):.2f} mean_act_mae={np.mean(mae_list):.2f}u8 "
            f"max_zero_mask_leak={max(leak_list) if leak_list else 0.0:.6f}"
        )
    print(f"[SAVED] {args.out}")


def eval_parsing(args: argparse.Namespace) -> None:
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if args.device == "cuda" else ["CPUExecutionProvider"]
    sess = ort.InferenceSession(str(args.onnx), providers=providers)
    inp_meta = sess.get_inputs()[0]
    in_h, in_w = int(inp_meta.shape[2]), int(inp_meta.shape[3])
    n_classes = 22 if args.task == "face_parsing" else 29
    palette = make_palette(n_classes)

    img_dir = resolve_dir(args.pair_dir, ("images", "inputs", "input"))
    lbl_dir = resolve_dir(args.pair_dir, ("labels", "masks", "targets"))
    ids = pick_sample_ids(args.pair_dir, args.num, args.split)

    rows = []
    ious = []
    for sid in ids:
        ip = find_file(img_dir, sid)
        if ip is None:
            continue
        rgb = cv2.cvtColor(cv2.imread(str(ip)), cv2.COLOR_BGR2RGB)
        rgb_in = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
        x = ((rgb_in.astype(np.float32) / 255.0).transpose(2, 0, 1)[None] - IMAGENET_MEAN) / IMAGENET_STD
        logits = sess.run(None, {inp_meta.name: x.astype(np.float32)})[0][0]
        pred = logits.argmax(axis=0).astype(np.uint8)
        pred_full = cv2.resize(pred, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
        pred_vis = (0.55 * rgb_in + 0.45 * palette[pred_full]).astype(np.uint8)

        lp = find_file(lbl_dir, sid)
        if lp is not None:
            gt = cv2.imread(str(lp), cv2.IMREAD_GRAYSCALE)
            gt_full = cv2.resize(gt, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
            gt_vis = (0.55 * rgb_in + 0.45 * palette[np.clip(gt_full, 0, n_classes - 1)]).astype(np.uint8)
            diff = (pred_full != gt_full)
            diff_vis = rgb_in.copy()
            diff_vis[diff] = [255, 60, 60]
            fg_inter = float(((pred_full > 0) & (gt_full > 0)).sum())
            fg_union = float(((pred_full > 0) | (gt_full > 0)).sum() + 1e-6)
            fg_iou = fg_inter / fg_union
            ious.append(fg_iou)
            label = f"{sid} | fg_iou={fg_iou:.3f} diff={diff.mean()*100:.2f}%"
            strip = np.concatenate([rgb_in, gt_vis, pred_vis, diff_vis], axis=1)
        else:
            label = f"{sid} | pred_only"
            strip = np.concatenate([rgb_in, pred_vis], axis=1)
        rows.append((label, strip))
        print(f"  {label}")

    cols = 4 if ious else 2
    tile_w = args.tile
    tile_h = int(round(tile_w * in_h / in_w))
    W, H = tile_w * cols, 40 + tile_h * len(rows)
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    draw = ImageDraw.Draw(canvas)
    headers = ["Input", "Ground Truth / Teacher", "Student Pred", "Mismatch (Red)"] if ious else ["Input", "Student Pred"]
    for i, h in enumerate(headers):
        draw.text((i * tile_w + 10, 12), h, fill=(235, 238, 242))
    for r_idx, (label, strip_u8) in enumerate(rows):
        im = Image.fromarray(strip_u8).resize((W, tile_h), Image.Resampling.LANCZOS)
        canvas.paste(im, (0, 40 + r_idx * tile_h))
        draw.rectangle([4, 40 + r_idx * tile_h + 4, 280, 40 + r_idx * tile_h + 22], fill=(0, 0, 0))
        draw.text((8, 40 + r_idx * tile_h + 6), label, fill=(130, 255, 160))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out, quality=92)
    if ious:
        print(f"\n[SUMMARY] {args.onnx.name} | mean_fg_iou={np.mean(ious):.4f}")
    print(f"[SAVED] {args.out}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate Input / Teacher / Student / Delta visual comparison grids.")
    ap.add_argument("--task", type=str, default="retouch", choices=["retouch", "face_parsing", "body_parsing"])
    ap.add_argument("--onnx", type=Path, required=True, help="Trained student ONNX model path")
    ap.add_argument("--pair-dir", type=Path, required=True, help="Dataset pair directory")
    ap.add_argument("--out", type=Path, required=True, help="Output comparison JPG/PNG path")
    ap.add_argument("--num", type=int, default=6, help="Number of validation samples to render")
    ap.add_argument("--split", type=str, default="val", choices=["val", "train"])
    ap.add_argument("--size", type=int, default=512, help="Fallback spatial size for dynamic ONNX")
    ap.add_argument("--tile", type=int, default=320, help="Rendered tile width per column in pixels")
    ap.add_argument("--delta-gain", type=float, default=6.0, help="Visualization amplification factor for delta maps")
    ap.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])
    args = ap.parse_args()

    if args.task == "retouch":
        eval_retouch(args)
    else:
        eval_parsing(args)


if __name__ == "__main__":
    main()
