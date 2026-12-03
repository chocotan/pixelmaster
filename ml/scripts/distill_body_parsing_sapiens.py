#!/usr/bin/env python3
"""High-resolution (768x1024) Knowledge-Distillation dataset generator for Body Parsing v2.

Upgrades over v1 (`gen_body_seg_distill.py`):
  1. Saves FULL native `768x1024` RGB images (instead of blurry 384x512) so thin V-sign
     arm-head gaps, finger gaps, and hair strands stay razor-sharp at 1024x768 training.
  2. Saves continuous `384x512` BiRefNet-Portrait alpha mattes (`alpha/<id>.png`) for
     photorealistic Random-Background Copy-Paste augmentation during training.
  3. Saves full-resolution `256x192` top-3 soft-logit KD maps (`soft/<id>.npz`) matching
     the exact student output resolution.
  4. Expands dataset to ~13,000+ samples across 6 diverse domains:
     PPR10K + EasyPortrait + CIHP + ATR + CRHD-3K + FFHQ (+ 3:4 tight person crops).
  5. Supports `--chunked` low-VRAM mode (loads BiRefNet then Sapiens2-1B sequentially per
     micro-batch, peaking at ~8.8 GB VRAM so RTX 5090 can co-run alongside other processes),
     `--shard-name` for lock-free multi-GPU sharding, `--resume`, and `--finalize-only`.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import os
import random
import time
import zipfile
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
TEACHER_CANDIDATES = [
    ROOT / "models/pretrained/sapiens/sapiens2_1b_seg.onnx",
]
BIREFNET_ONNX = ROOT / "models/pretrained/matting/birefnet_portrait.onnx"

PPR_ZIP = ROOT / "ml/data/shared/ppr10k/source.zip"
ATR_DIR = ROOT / "ml/data/shared/atr/extracted/humanparsing/JPEGImages"
CIHP_DIR = ROOT / "ml/data/shared/cihp/extracted/instance-level_human_parsing/Training/Images"
EASYPORTRAIT_DIR = ROOT / "ml/data/shared/easyportrait/extracted/images/train"
CRHD_DIR = ROOT / "ml/data/shared/crhd3k/target_verified/CRHD-3K_gt"
FFHQ_DIR = ROOT / "ml/data/shared/ffhq/images1024x1024"
OUT_DIR = ROOT / "ml/data/models/body_seg_29/v2-sapiens1b-hires"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

IN_W, IN_H = 768, 1024
IMG_W, IMG_H = 768, 1024
ALPHA_W, ALPHA_H = 384, 512
LBL_W, LBL_H = 192, 256
SOFT_W, SOFT_H = 192, 256

PALETTE = np.array([
    [0, 0, 0],       # 0 bg
    [70, 130, 180],  # 1 apparel
    [255, 255, 0],   # 2 eyeglass
    [255, 200, 170], # 3 face_neck
    [139, 69, 19],   # 4 hair
    [235, 175, 145], # 5 skin
    [225, 165, 135], # 6 skin
    [215, 155, 125], # 7 skin
    [205, 145, 115], # 8 skin
    [60, 160, 120],  # 9 clothes
    [80, 180, 140],  # 10 clothes
    [245, 185, 155], # 11 skin
    [230, 170, 140], # 12 skin
    [100, 140, 220], # 13 clothes
    [220, 160, 130], # 14 skin
    [210, 150, 120], # 15 skin
    [200, 140, 110], # 16 skin
    [190, 130, 100], # 17 skin
    [120, 100, 210], # 18 clothes
    [140, 120, 200], # 19 clothes
    [238, 178, 148], # 20 skin
    [228, 168, 138], # 21 skin
    [218, 158, 128], # 22 skin
    [90, 120, 180],  # 23 clothes
    [220, 60, 90],   # 24 upper lip
    [240, 80, 110],  # 25 lower lip
    [250, 250, 250], # 26 teeth
    [235, 235, 245], # 27 teeth
    [200, 40, 60],   # 28 tongue
], dtype=np.uint8)


def resolve_teacher_path() -> Path:
    for p in TEACHER_CANDIDATES:
        if p.is_file():
            return p
    raise FileNotFoundError(f"sapiens2_1b_seg.onnx not found in {TEACHER_CANDIDATES}")


def _cuda_session(model_path: Path, low_vram: bool = False) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    if low_vram:
        opts = {
            "device_id": 0,
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
        }
        providers = [("CUDAExecutionProvider", opts), "CPUExecutionProvider"]
    else:
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    return ort.InferenceSession(str(model_path), sess_options=so, providers=providers)


def make_teacher(low_vram: bool = False) -> tuple[ort.InferenceSession, ort.InferenceSession, Path]:
    teacher_path = resolve_teacher_path()
    seg_sess = _cuda_session(teacher_path, low_vram=low_vram)
    mat_sess = _cuda_session(BIREFNET_ONNX, low_vram=low_vram)
    return seg_sess, mat_sess, teacher_path


def run_birefnet_alpha(mat_sess: ort.InferenceSession, rgb_u8: np.ndarray) -> np.ndarray:
    """Run BiRefNet-Portrait (1024x1024) -> crisp foreground alpha matte at 384x512 in [0, 1]."""
    resized = cv2.resize(rgb_u8, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    x = np.ascontiguousarray((x - MEAN) / STD, dtype=np.float32)
    inp_name = mat_sess.get_inputs()[0].name
    raw = mat_sess.run(None, {inp_name: x})[0][0, 0]
    if float(raw.min()) < -0.05 or float(raw.max()) > 1.05:
        alpha = 1.0 / (1.0 + np.exp(-np.clip(raw, -20.0, 20.0)))
    else:
        alpha = np.clip(raw, 0.0, 1.0)
    return cv2.resize(alpha.astype(np.float32), (ALPHA_W, ALPHA_H), interpolation=cv2.INTER_AREA)


def run_sapiens_logits(sess: ort.InferenceSession, rgb_u8: np.ndarray) -> np.ndarray:
    resized = cv2.resize(rgb_u8, (IN_W, IN_H), interpolation=cv2.INTER_LINEAR)
    x = resized.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    x = np.ascontiguousarray((x - MEAN) / STD, dtype=np.float32)
    inp_name = sess.get_inputs()[0].name
    logits = sess.run(None, {inp_name: x})[0][0]
    if logits.shape[1] != LBL_H or logits.shape[2] != LBL_W:
        logits_lbl = np.empty((29, LBL_H, LBL_W), dtype=np.float32)
        for c in range(29):
            logits_lbl[c] = cv2.resize(logits[c], (LBL_W, LBL_H), interpolation=cv2.INTER_AREA)
        return logits_lbl
    return logits.copy()


def fuse_teacher_outputs(
    logits_lbl: np.ndarray,
    alpha_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fuse Sapiens2-1B logits with BiRefNet-Portrait continuous alpha."""
    raw_hard = np.argmax(logits_lbl, axis=0).astype(np.uint8)
    alpha_lbl = cv2.resize(alpha_hi, (LBL_W, LBL_H), interpolation=cv2.INTER_AREA)

    bleed_bg = alpha_lbl < 0.35
    hard = raw_hard.copy()
    hard[bleed_bg] = 0
    fg_max = logits_lbl[1:].max(axis=0)
    logits_lbl[0] = np.where(bleed_bg, np.maximum(logits_lbl[0], fg_max + 4.5), logits_lbl[0])

    missed_fg = (alpha_lbl > 0.72) & (hard == 0)
    if np.any(missed_fg):
        dil = cv2.dilate(hard, np.ones((5, 5), np.uint8))
        recover = missed_fg & (dil > 0)
        hard[recover] = dil[recover]

    if SOFT_H != LBL_H or SOFT_W != LBL_W:
        logits_soft = np.empty((29, SOFT_H, SOFT_W), dtype=np.float32)
        for c in range(29):
            logits_soft[c] = cv2.resize(logits_lbl[c], (SOFT_W, SOFT_H), interpolation=cv2.INTER_AREA)
    else:
        logits_soft = logits_lbl

    t_logits = logits_soft / 2.0
    t_logits -= t_logits.max(axis=0, keepdims=True)
    probs = np.exp(t_logits)
    probs /= probs.sum(axis=0, keepdims=True) + 1e-8

    top3_idx = np.argpartition(probs, -3, axis=0)[-3:]
    top3_p = np.take_along_axis(probs, top3_idx, axis=0)
    top3_p_u8 = np.clip(np.rint(top3_p * 255.0), 0, 255).astype(np.uint8)
    alpha_u8 = np.clip(np.rint(alpha_hi * 255.0), 0, 255).astype(np.uint8)
    return hard, top3_idx.astype(np.uint8), top3_p_u8, alpha_u8, raw_hard


def run_teacher(
    sess: ort.InferenceSession,
    mat_sess: ort.InferenceSession,
    rgb_u8: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    logits_lbl = run_sapiens_logits(sess, rgb_u8)
    alpha_hi = run_birefnet_alpha(mat_sess, rgb_u8)
    return fuse_teacher_outputs(logits_lbl, alpha_hi)


def compute_enclosed_hole_ratio(hard: np.ndarray) -> float:
    fg = (hard > 0).astype(np.uint8)
    if int(fg.sum()) < 200:
        return 0.0
    pad = cv2.copyMakeBorder(fg, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    mask = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    ff = pad.copy()
    cv2.floodFill(ff, mask, (0, 0), 2)
    interior_holes = (ff[1:-1, 1:-1] == 0)
    return float(interior_holes.sum()) / float(hard.size)


def person_rect_from_mask(hard: np.ndarray, img_w: int, img_h: int) -> tuple[int, int, int, int] | None:
    fg = hard > 0
    if int(fg.sum()) < 400:
        return None
    ys, xs = np.where(fg)
    sx, sy = img_w / float(LBL_W), img_h / float(LBL_H)
    x0, x1 = xs.min() * sx, (xs.max() + 1) * sx
    y0, y1 = ys.min() * sy, (ys.max() + 1) * sy
    bw, bh = max(1.0, x1 - x0), max(1.0, y1 - y0)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    w = max(bw * 1.18, bh * 1.18 * 0.75)
    h = w / 0.75
    rx0 = max(0, int(np.floor(cx - 0.5 * w)))
    ry0 = max(0, int(np.floor(cy - 0.5 * h)))
    rx1 = min(img_w, int(np.ceil(cx + 0.5 * w)))
    ry1 = min(img_h, int(np.ceil(cy + 0.5 * h)))
    if rx1 - rx0 < 120 or ry1 - ry0 < 120:
        return None
    if (rx1 - rx0) * (ry1 - ry0) > 0.82 * img_w * img_h:
        return None
    return (rx0, ry0, rx1, ry1)


def iter_sources(
    n_ppr: int,
    n_easy: int,
    n_cihp: int,
    n_atr: int,
    n_crhd: int,
    n_ffhq: int,
) -> Iterator[tuple[str, str, np.ndarray, bool]]:
    """Yield diverse real portraits/full-body photos across 6 local domains."""
    rng = random.Random(20261203)

    if PPR_ZIP.is_file() and n_ppr > 0:
        with zipfile.ZipFile(PPR_ZIP) as zf:
            names = [n for n in zf.namelist() if n.lower().endswith((".tif", ".tiff", ".jpg", ".png")) and not n.startswith("__MACOSX")]
            rng.shuffle(names)
            for n in names[:n_ppr]:
                data = np.frombuffer(zf.read(n), np.uint8)
                bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
                if bgr is not None and bgr.ndim == 3 and min(bgr.shape[:2]) >= 220:
                    stem = Path(n).stem
                    grp = f"ppr_{stem.split('_')[0]}"
                    yield f"ppr_{stem}", grp, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), True

    if EASYPORTRAIT_DIR.is_dir() and n_easy > 0:
        ep_files = sorted(EASYPORTRAIT_DIR.glob("*.jpg"))
        rng.shuffle(ep_files)
        for p in ep_files[:n_easy]:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None and min(bgr.shape[:2]) >= 220:
                yield f"ep_{p.stem}", f"ep_{p.stem}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), True

    if CIHP_DIR.is_dir() and n_cihp > 0:
        cihp_files = sorted(CIHP_DIR.glob("*.jpg"))
        rng.shuffle(cihp_files)
        for p in cihp_files[:n_cihp]:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None and min(bgr.shape[:2]) >= 220:
                yield f"cihp_{p.stem}", f"cihp_{p.stem}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), True

    if ATR_DIR.is_dir() and n_atr > 0:
        atr_files = sorted(ATR_DIR.glob("*.jpg"))
        rng.shuffle(atr_files)
        for p in atr_files[:n_atr]:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None and min(bgr.shape[:2]) >= 220:
                yield f"atr_{p.stem}", f"atr_{p.stem}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), True

    if CRHD_DIR.is_dir() and n_crhd > 0:
        crhd_files = sorted(CRHD_DIR.glob("*.jpg"))
        rng.shuffle(crhd_files)
        for p in crhd_files[:n_crhd]:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None and min(bgr.shape[:2]) >= 256:
                yield f"crhd_{p.stem}", f"crhd_{p.stem}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), True

    if FFHQ_DIR.is_dir() and n_ffhq > 0:
        ffhq_files = sorted(FFHQ_DIR.glob("*.png"))
        rng.shuffle(ffhq_files)
        for p in ffhq_files[:n_ffhq]:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is not None:
                yield f"ffhq_{p.stem}", f"ffhq_{p.stem}", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), False


def save_contact(samples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]], out_path: Path) -> None:
    if not samples:
        return
    tile_w, tile_h = 220, 294
    canvas = Image.new("RGB", (tile_w * 4, len(samples) * (tile_h + 18)), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r, (sid, img_rgb, raw_hard, fused_hard, alpha_u8) in enumerate(samples):
        y0 = r * (tile_h + 18)
        raw_up = cv2.resize(PALETTE[np.clip(raw_hard, 0, 28)], (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        fus_up = cv2.resize(PALETTE[np.clip(fused_hard, 0, 28)], (tile_w, tile_h), interpolation=cv2.INTER_NEAREST)
        alpha_vis = np.repeat(cv2.resize(alpha_u8, (tile_w, tile_h), interpolation=cv2.INTER_LINEAR)[:, :, None], 3, axis=2)
        for c, (arr, lbl) in enumerate([
            (cv2.resize(img_rgb, (tile_w, tile_h), interpolation=cv2.INTER_AREA), sid),
            (raw_up, "raw sapiens2_1b"),
            (fus_up, "super-teacher v2"),
            (alpha_vis, "birefnet alpha 384x512"),
        ]):
            x0 = c * tile_w
            draw.text((x0 + 4, y0 + 2), lbl[:30], fill=(240, 240, 240))
            canvas.paste(Image.fromarray(arr), (x0, y0 + 18))
    canvas.save(out_path, quality=92)


def _write_files(
    out: Path,
    sid: str,
    img_save: np.ndarray,
    hard: np.ndarray,
    t3_idx: np.ndarray,
    t3_p: np.ndarray,
    alpha_u8: np.ndarray,
) -> None:
    cv2.imwrite(str(out / "images" / f"{sid}.jpg"), cv2.cvtColor(img_save, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 94])
    cv2.imwrite(str(out / "labels" / f"{sid}.png"), hard)
    cv2.imwrite(str(out / "alpha" / f"{sid}.png"), alpha_u8)
    np.savez_compressed(out / "soft" / f"{sid}.npz", idx=t3_idx, prob=t3_p)


def load_flip_map() -> list[int]:
    v1_manifest = ROOT / "ml/data/models/body_seg_29/v1-sapiens1b-distill/manifest.json"
    if v1_manifest.is_file():
        fm = json.loads(v1_manifest.read_text()).get("flip_map")
        if fm and len(fm) == 29:
            return fm
    return [0, 1, 2, 3, 4, 5, 15, 16, 8, 9, 10, 20, 12, 13, 14, 6, 7, 17, 18, 19, 11, 21, 22, 23, 24, 25, 26, 27, 28]


def finalize_manifest(out: Path) -> None:
    """Merge all shard jsonls into a single deduplicated, verified group-disjoint manifest.json."""
    by_id: dict[str, dict] = {}
    for jf in sorted(out.glob("items*.jsonl")):
        for line in jf.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec["id"]
            if (
                (out / "images" / f"{sid}.jpg").is_file()
                and (out / "labels" / f"{sid}.png").is_file()
                and (out / "alpha" / f"{sid}.png").is_file()
                and (out / "soft" / f"{sid}.npz").is_file()
            ):
                by_id[sid] = rec
    items = list(by_id.values())
    rng = random.Random(20261203)
    groups = sorted({it["group"] for it in items})
    rng.shuffle(groups)
    n_val = max(1, int(round(len(groups) * 0.07)))
    val_groups = set(groups[:n_val])
    train_ids = [it["id"] for it in items if it["group"] not in val_groups]
    val_ids = [it["id"] for it in items if it["group"] in val_groups]

    # Build final multi-domain contact sheet across all domains
    by_dom: dict[str, list[str]] = {}
    for it in items:
        dom = it["id"].split("_")[0]
        by_dom.setdefault(dom, []).append(it["id"])
    picks: list[str] = []
    for dom in sorted(by_dom):
        cands = sorted(by_dom[dom], key=lambda s: by_id[s].get("hole_ratio", 0.0), reverse=True)
        picks.extend(cands[:2])
    contact_samples = []
    for sid in picks[:10]:
        img_rgb = cv2.cvtColor(cv2.imread(str(out / "images" / f"{sid}.jpg")), cv2.COLOR_BGR2RGB)
        hard = cv2.imread(str(out / "labels" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        alpha_u8 = cv2.imread(str(out / "alpha" / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        contact_samples.append((sid, img_rgb, hard, hard, alpha_u8))
    save_contact(contact_samples, out / "contact.jpg")

    manifest = {
        "schema_version": 2,
        "completed": True,
        "teacher": str(resolve_teacher_path()),
        "matting_teacher": str(BIREFNET_ONNX),
        "num_classes": 29,
        "input_hw": [IN_H, IN_W],
        "image_hw": [IMG_H, IMG_W],
        "alpha_hw": [ALPHA_H, ALPHA_W],
        "label_hw": [LBL_H, LBL_W],
        "soft_hw": [SOFT_H, SOFT_W],
        "flip_map": load_flip_map(),
        "total_count": len(items),
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "domains": {k: len(v) for k, v in sorted(by_dom.items())},
        "train": train_ids,
        "val": val_ids,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"FINALIZED manifest.json: total={len(items)} train={len(train_ids)} val={len(val_ids)} "
        f"domains={manifest['domains']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-ppr", type=int, default=3200)
    ap.add_argument("--n-easy", type=int, default=2600)
    ap.add_argument("--n-cihp", type=int, default=1800)
    ap.add_argument("--n-atr", type=int, default=1600)
    ap.add_argument("--n-crhd", type=int, default=1000)
    ap.add_argument("--n-ffhq", type=int, default=500)
    ap.add_argument("--crop-prob", type=float, default=0.28)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--shard-name", type=str, default="", help="Optional shard suffix for items_<shard>.jsonl (lock-free multi-GPU)")
    ap.add_argument("--chunked", action="store_true", help="Low-VRAM mode: run BiRefNet and Sapiens2-1B sequentially per chunk (~8.8GB peak)")
    ap.add_argument("--low-vram", action="store_true", help="Use kSameAsRequested + HEURISTIC cuDNN for dual-session mode (~12.5GB/worker)")
    ap.add_argument("--chunk-size", type=int, default=320)
    ap.add_argument("--finalize-only", action="store_true", help="Merge all shard jsonls into manifest.json and exit")
    args = ap.parse_args()

    out = args.out
    for sub in ("images", "labels", "alpha", "soft"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    if args.finalize_only:
        finalize_manifest(out)
        return

    rng = random.Random(20261203)
    seen_ids: set[str] = set()
    if args.resume:
        for jf in sorted(out.glob("items*.jsonl")):
            for line in jf.read_text().splitlines():
                if not line.strip():
                    continue
                sid = json.loads(line)["id"]
                if (out / "images" / f"{sid}.jpg").is_file() and (out / "soft" / f"{sid}.npz").is_file():
                    seen_ids.add(sid)
        print(f"[{args.shard_name or 'main'}] Resumed {len(seen_ids)} already-saved sample IDs", flush=True)

    jsonl_name = f"items_{args.shard_name}.jsonl" if args.shard_name else "items.jsonl"
    items_jsonl = out / jsonl_name
    total_src = args.n_ppr + args.n_easy + args.n_cihp + args.n_atr + args.n_crhd + args.n_ffhq
    tag = args.shard_name or "main"
    t0 = time.time()
    done_new = 0
    pool = ThreadPoolExecutor(max_workers=4)
    pending_futs = []
    f_jsonl = open(items_jsonl, "a" if args.resume else "w", buffering=1)

    def submit_sample(
        sid: str,
        grp: str,
        rgb_u8: np.ndarray,
        hard: np.ndarray,
        t3_idx: np.ndarray,
        t3_p: np.ndarray,
        alpha_u8: np.ndarray,
    ) -> None:
        nonlocal done_new
        img_save = cv2.resize(rgb_u8, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA if min(rgb_u8.shape[:2]) > IMG_W else cv2.INTER_CUBIC)
        pending_futs.append(pool.submit(_write_files, out, sid, img_save, hard, t3_idx, t3_p, alpha_u8))
        if len(pending_futs) >= 24:
            for fut in pending_futs:
                fut.result()
            pending_futs.clear()
        rec = {
            "id": sid,
            "group": grp,
            "fg_ratio": round(float((hard > 0).mean()), 4),
            "hole_ratio": round(compute_enclosed_hole_ratio(hard), 5),
        }
        seen_ids.add(sid)
        f_jsonl.write(json.dumps(rec) + "\n")
        done_new += 1

    try:
        if not args.chunked:
            sess, mat_sess, teacher_path = make_teacher(low_vram=args.low_vram)
            print(f"[{tag}] Dual-session mode (low_vram={args.low_vram}) on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
            for i, (sid, grp, rgb, allow_crop) in enumerate(
                iter_sources(args.n_ppr, args.n_easy, args.n_cihp, args.n_atr, args.n_crhd, args.n_ffhq), 1
            ):
                crop_wanted = allow_crop and (rng.random() < args.crop_prob)
                if sid in seen_ids and ((not crop_wanted) or f"{sid}_crop" in seen_ids):
                    continue
                hard, t3_idx, t3_p, alpha_u8, _ = run_teacher(sess, mat_sess, rgb)
                if float((hard > 0).mean()) < 0.015:
                    continue
                if sid not in seen_ids:
                    submit_sample(sid, grp, rgb, hard, t3_idx, t3_p, alpha_u8)
                if crop_wanted and f"{sid}_crop" not in seen_ids:
                    rect = person_rect_from_mask(hard, rgb.shape[1], rgb.shape[0])
                    if rect is not None:
                        x0, y0, x1, y1 = rect
                        crop = rgb[y0:y1, x0:x1]
                        ch, ct3_i, ct3_p, calpha, _ = run_teacher(sess, mat_sess, crop)
                        if float((ch > 0).mean()) >= 0.05:
                            submit_sample(f"{sid}_crop", grp, crop, ch, ct3_i, ct3_p, calpha)
                if i % 100 == 0:
                    elapsed = time.time() - t0
                    rate = done_new / max(1e-3, elapsed)
                    rem_est = max(0, total_src - i) * (1.0 + args.crop_prob * 0.65)
                    eta_min = rem_est / max(1e-3, rate) / 60.0
                    print(
                        f"  [{tag}] src={i}/{total_src} +{done_new} rate={rate:.2f} img/s "
                        f"elapsed={elapsed/60:.1f}m eta={eta_min:.1f}m",
                        flush=True,
                    )
        else:
            teacher_path = resolve_teacher_path()
            print(
                f"[{tag}] Chunked low-VRAM mode (chunk={args.chunk_size}) on "
                f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}",
                flush=True,
            )
            src_iter = iter_sources(args.n_ppr, args.n_easy, args.n_cihp, args.n_atr, args.n_crhd, args.n_ffhq)
            src_seen = 0

            def process_chunk(chunk: list[tuple[str, str, np.ndarray, bool]]) -> None:
                # Phase 1: BiRefNet-Portrait alone (~3.3 GB VRAM, ~6.7 img/s on 5090)
                mat_sess = _cuda_session(BIREFNET_ONNX, low_vram=True)
                alphas = [run_birefnet_alpha(mat_sess, rgb) for (_, _, rgb, _) in chunk]
                # Pre-compute tight person crops from BiRefNet alpha (fast & accurate!)
                crops_meta: list[tuple[str, str, np.ndarray]] = []
                crop_alphas: list[np.ndarray] = []
                for (sid, grp, rgb, crop_wanted), alpha_hi in zip(chunk, alphas):
                    if not crop_wanted or f"{sid}_crop" in seen_ids:
                        continue
                    fg_lbl = (cv2.resize(alpha_hi, (LBL_W, LBL_H), interpolation=cv2.INTER_AREA) > 0.35).astype(np.uint8)
                    rect = person_rect_from_mask(fg_lbl, rgb.shape[1], rgb.shape[0])
                    if rect is not None:
                        x0, y0, x1, y1 = rect
                        crop_rgb = rgb[y0:y1, x0:x1]
                        crops_meta.append((f"{sid}_crop", grp, crop_rgb))
                        crop_alphas.append(run_birefnet_alpha(mat_sess, crop_rgb))
                del mat_sess
                gc.collect()

                # Phase 2: Sapiens2-1B alone (~8.8 GB VRAM, ~3.3 img/s on 5090)
                seg_sess = _cuda_session(teacher_path, low_vram=True)
                for (sid, grp, rgb, _), alpha_hi in zip(chunk, alphas):
                    if sid in seen_ids:
                        continue
                    logits_lbl = run_sapiens_logits(seg_sess, rgb)
                    hard, t3_idx, t3_p, alpha_u8, _ = fuse_teacher_outputs(logits_lbl, alpha_hi)
                    if float((hard > 0).mean()) >= 0.015:
                        submit_sample(sid, grp, rgb, hard, t3_idx, t3_p, alpha_u8)
                for (csid, grp, crop_rgb), calpha_hi in zip(crops_meta, crop_alphas):
                    if csid in seen_ids:
                        continue
                    logits_lbl = run_sapiens_logits(seg_sess, crop_rgb)
                    ch, ct3_i, ct3_p, calpha_u8, _ = fuse_teacher_outputs(logits_lbl, calpha_hi)
                    if float((ch > 0).mean()) >= 0.05:
                        submit_sample(csid, grp, crop_rgb, ch, ct3_i, ct3_p, calpha_u8)
                del seg_sess
                gc.collect()

            chunk: list[tuple[str, str, np.ndarray, bool]] = []
            for sid, grp, rgb, allow_crop in src_iter:
                src_seen += 1
                crop_wanted = allow_crop and (rng.random() < args.crop_prob)
                if sid in seen_ids and ((not crop_wanted) or f"{sid}_crop" in seen_ids):
                    continue
                chunk.append((sid, grp, rgb, crop_wanted))
                if len(chunk) >= args.chunk_size:
                    process_chunk(chunk)
                    chunk.clear()
                    elapsed = time.time() - t0
                    rate = done_new / max(1e-3, elapsed)
                    rem_est = max(0, total_src - src_seen) * (1.0 + args.crop_prob * 0.65)
                    eta_min = rem_est / max(1e-3, rate) / 60.0
                    print(
                        f"  [{tag}] src={src_seen}/{total_src} +{done_new} rate={rate:.2f} img/s "
                        f"elapsed={elapsed/60:.1f}m eta={eta_min:.1f}m",
                        flush=True,
                    )
            if chunk:
                process_chunk(chunk)
                chunk.clear()
    finally:
        for fut in pending_futs:
            fut.result()
        pool.shutdown(wait=True)
        f_jsonl.close()

    if not args.shard_name:
        finalize_manifest(out)
    else:
        print(f"DONE shard [{tag}]: +{done_new} samples in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
