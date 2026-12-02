#!/usr/bin/env python3
"""Unified 4-channel MaskedFaceUNet/MaskedBodyUNet trainer, evaluator, and ONNX exporter.

Trains sequentially on GPU (CUDA_VISIBLE_DEVICES=1 -> RTX 3080) for all prepared features in
`ml/data/models/<feature>/pairs/v1-filtered/manifest.json` (skipping any marked skipped=True).

Architecture:
  - Exact 4-ch MaskedFaceUNet (in_ch=4 [R,G,B,mask], out_ch=3 RGB)
  - Encoder zeroes RGB where mask==0; exact original RGB bypass where mask==0
  - Warm-starts encoder/decoder from existing 4-ch flw (face) or body_hlsmooth (body) checkpoint
    with zero-initialized final head conv (exact identity at step 0).
  - Effect-focused random cropping (80% centered on active edited pixels) + horizontal flip aug.
  - Loss: effect-weighted L1 + 0.02 * SSIM.
  - Quality gate before publishing to `ml/exports/retouch/<feature>.onnx`:
      * effect_reduction_pct >= 30.0% (vs identity baseline on active pixels of positive val set)
      * neg_false_pos_mae < 0.008 (clean negative val images stay untouched)
      * zero_mask_max_abs == 0.0 (exact bypass outside mask)
      * ONNXRuntime parity max_abs <= 1e-4 vs PyTorch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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
import torch.nn.functional as F
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from masked_body_unet import MaskedBodyUNet
from train_unet import ssim_loss, weighted_retouch_l1

ROOT = Path("/home/choco/Downloads/pixelmaster")
ML_ROOT = ROOT / "ml"
EXPORTS_DIR = ML_ROOT / "exports/retouch"
RUNS_ROOT = ML_ROOT / "runs/beauty_batch_v1"

WARM_FACE_CKPT = ML_ROOT / "runs/v12-flw100-head-roi-mask4-5090/ckpt/best.pt"
WARM_BODY_CKPT = ML_ROOT / "runs/v13-body-hlsmooth-mask4-3080/ckpt/best.pt"

BODY_FEATURES = {"body_blemish", "body_blemish_deep", "furu", "clothes_detail", "clothes_coarse", "hand_veins", "hand_neutral"}
SPARSE_FEATURES = {"quzhi", "czw", "cw", "mow", "qwc", "ycxc", "ycby", "hair_part", "hair_strand", "qsf", "qyg", "hand_veins", "hand_neutral"}
AUTO_SPARSE_FEATURES = {"quzhi", "ycxc", "ycby", "hair_part", "hair_strand", "hand_veins"}

ALL_FEATURES = [
    "body_blemish", "body_blemish_deep", "quzhi",
    "ttw", "yzw", "hyq", "qyd", "qwc", "cw", "mow", "czw", "qhq", "qhz",
    "jw", "sxb", "furu",
    "wg", "lk", "ycxc", "ycby",
    "qsf", "hair_smooth", "hair_gloss", "hair_gray",
    "hair_part", "hair_strand", "hair_col_pos", "hair_col_neg",
    "clothes_detail", "clothes_coarse",
    "qyg", "hand_veins", "hand_neutral",
]


class MaskedFaceUNet(MaskedBodyUNet):
    """4-channel masked network: clears mask-zero RGB before encoder, exact RGB bypass on output."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rgb, mask = x[:, :3], x[:, 3:4]
        isolated = torch.cat([torch.where(mask > 0, rgb, torch.zeros_like(rgb)), mask], 1)
        repaired = super().forward(isolated)
        return torch.where(mask > 0, repaired, rgb)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"Missing image {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def load_mask(path: Path) -> np.ndarray:
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise ValueError(f"Missing mask {path}")
    return g.astype(np.float32) / 255.0


class FilteredPairDataset(Dataset):
    def __init__(
        self,
        pairs_dir: Path,
        ids: list[str],
        crop: int = 256,
        effect_crop_prob: float = 0.80,
        hflip_prob: float = 0.50,
    ) -> None:
        self.pairs_dir = pairs_dir
        self.ids = ids
        self.crop = crop
        self.effect_crop_prob = effect_crop_prob
        self.hflip_prob = hflip_prob

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int):
        key = self.ids[idx]
        src = load_rgb(self.pairs_dir / "input" / f"{key}.png")
        tgt = load_rgb(self.pairs_dir / "target" / f"{key}.png")
        msk = load_mask(self.pairs_dir / "masks" / f"{key}.png")
        h, w = src.shape[:2]
        c = min(self.crop, h, w)

        if h > c or w > c:
            y0 = random.randint(0, h - c)
            x0 = random.randint(0, w - c)
            if random.random() < self.effect_crop_prob:
                diff = np.abs(tgt - src).max(axis=2)
                ys, xs = np.where(diff >= (4.0 / 255.0))
                if len(ys) > 0:
                    pick = random.randrange(len(ys))
                    cy, cx = int(ys[pick]), int(xs[pick])
                    # Small random jitter around active pixel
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

        x_t = torch.from_numpy(np.ascontiguousarray(src.transpose(2, 0, 1)))
        y_t = torch.from_numpy(np.ascontiguousarray(tgt.transpose(2, 0, 1)))
        m_t = torch.from_numpy(np.ascontiguousarray(msk[None]))
        return x_t, y_t, m_t


def save_eval_contact(examples: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, str]], out_path: Path, tile: int = 256) -> None:
    if not examples:
        return
    cols = 4
    H = len(examples) * (tile + 20)
    W = cols * tile
    canvas = Image.new("RGB", (W, H), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for r, (key, src, tgt, pred, info) in enumerate(examples):
        y0 = r * (tile + 20)
        diff8 = np.clip(np.abs(pred - src) * 8.0, 0.0, 1.0)
        items = [
            (src, f"{key[:14]} orig"),
            (tgt, "target"),
            (pred, f"pred ({info})"),
            (diff8, "pred diff x8"),
        ]
        for c, (im, label) in enumerate(items):
            x0 = c * tile
            draw.text((x0 + 4, y0 + 2), label[:36], fill=(235, 235, 235))
            u8 = np.clip(np.rint(im * 255.0), 0, 255).astype(np.uint8)
            pil = Image.fromarray(u8).resize((tile, tile), Image.BILINEAR)
            canvas.paste(pil, (x0, y0 + 20))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


@torch.no_grad()
def evaluate_model(
    model: MaskedFaceUNet,
    device: torch.device,
    pairs_dir: Path,
    manifest: dict[str, Any],
    contact_out: Path | None = None,
) -> dict[str, Any]:
    model.eval()
    val_ids = manifest["val"]
    items = manifest["items"]

    pos_eff_err_sum = 0.0
    pos_id_err_sum = 0.0
    pos_eff_px_total = 0
    pos_full_mae_list = []
    pos_psnr_list = []
    neg_mae_list = []
    zero_mask_max_abs = 0.0

    pos_scored = []
    for key in val_ids:
        src = load_rgb(pairs_dir / "input" / f"{key}.png")
        tgt = load_rgb(pairs_dir / "target" / f"{key}.png")
        msk = load_mask(pairs_dir / "masks" / f"{key}.png")
        inp = np.concatenate([src, msk[..., None]], axis=2)
        t_in = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)[None])).to(device)
        pred = model(t_in).float().cpu().numpy()[0].transpose(1, 2, 0)
        if (msk == 0).any():
            zm = float(np.abs(pred[msk == 0] - src[msk == 0]).max())
            zero_mask_max_abs = max(zero_mask_max_abs, zm)
        pred_c = np.clip(pred, 0.0, 1.0)

        is_pos = bool(items.get(key, {}).get("is_positive", True))
        if is_pos:
            diff_gt = np.abs(tgt - src).max(axis=2)
            active = diff_gt >= (3.0 / 255.0)
            n_act = int(active.sum())
            if n_act > 0:
                pe = float(np.abs(pred_c[active] - tgt[active]).mean())
                ie = float(np.abs(src[active] - tgt[active]).mean())
                pos_eff_err_sum += pe * n_act
                pos_id_err_sum += ie * n_act
                pos_eff_px_total += n_act
                red = (1.0 - pe / max(ie, 1e-6)) * 100.0
                pos_scored.append((key, n_act * ie, pe, ie, red))
            mae_all = float(np.abs(pred_c - tgt).mean())
            mse_all = float(((pred_c - tgt) ** 2).mean())
            pos_full_mae_list.append(mae_all)
            pos_psnr_list.append(10.0 * math.log10(1.0 / max(mse_all, 1e-10)))
        else:
            neg_mae_list.append(float(np.abs(pred_c - src).mean()))

    pos_effect_mae = pos_eff_err_sum / max(1, pos_eff_px_total)
    id_effect_mae = pos_id_err_sum / max(1, pos_eff_px_total)
    effect_reduction_pct = (1.0 - pos_effect_mae / max(id_effect_mae, 1e-6)) * 100.0
    neg_false_pos_mae = float(np.mean(neg_mae_list)) if neg_mae_list else 0.0

    if contact_out is not None and pos_scored:
        pos_scored.sort(key=lambda x: x[1], reverse=True)
        pick_idxs = np.linspace(0, min(len(pos_scored) - 1, max(7, len(pos_scored) // 2)), min(8, len(pos_scored)), dtype=int)
        examples = []
        seen = set()
        for idx in pick_idxs:
            key, _, pe, ie, red = pos_scored[int(idx)]
            if key in seen:
                continue
            seen.add(key)
            src = load_rgb(pairs_dir / "input" / f"{key}.png")
            tgt = load_rgb(pairs_dir / "target" / f"{key}.png")
            msk = load_mask(pairs_dir / "masks" / f"{key}.png")
            inp = np.concatenate([src, msk[..., None]], axis=2)
            t_in = torch.from_numpy(np.ascontiguousarray(inp.transpose(2, 0, 1)[None])).to(device)
            pred = np.clip(model(t_in).float().cpu().numpy()[0].transpose(1, 2, 0), 0.0, 1.0)
            examples.append((key, src, tgt, pred, f"-{red:.0f}%"))
        save_eval_contact(examples, contact_out)

    return {
        "val_total": len(val_ids),
        "val_positives": len(pos_full_mae_list),
        "val_negatives": len(neg_mae_list),
        "pos_effect_mae": round(pos_effect_mae, 6),
        "id_effect_mae": round(id_effect_mae, 6),
        "effect_reduction_pct": round(effect_reduction_pct, 2),
        "pos_full_mae": round(float(np.mean(pos_full_mae_list)) if pos_full_mae_list else 0.0, 6),
        "pos_psnr_db": round(float(np.mean(pos_psnr_list)) if pos_psnr_list else 0.0, 2),
        "neg_false_pos_mae": round(neg_false_pos_mae, 6),
        "zero_mask_max_abs": round(zero_mask_max_abs, 8),
    }


def export_onnx(
    feature: str,
    model: MaskedFaceUNet,
    ckpt_path: Path,
    pairs_manifest_path: Path,
    metrics: dict[str, Any],
    size: int,
    mask_kind: str,
    out_onnx: Path,
) -> dict[str, Any]:
    model_cpu = MaskedFaceUNet(base=32, residual_scale=0.1)
    model_cpu.load_state_dict(model.state_dict(), strict=True)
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
        sess = ort.InferenceSession(str(tmp), so, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(44)
        probes = []
        for h, w in ((256, 256), (320, 384)):
            for mv in (0.0, 0.25, 1.0):
                x = rng.random((1, 4, h, w), dtype=np.float32)
                x[:, 3] = mv
                with torch.inference_mode():
                    expected = model_cpu(torch.from_numpy(x)).numpy()
                actual = sess.run(["rgb"], {"rgb_mask": x})[0]
                if actual.shape != (1, 3, h, w) or not np.isfinite(actual).all():
                    raise ValueError("ONNX shape/finite failure")
                diff = float(np.abs(expected - actual).max())
                if diff > 1e-4:
                    raise ValueError(f"ONNX parity diff {diff} > 1e-4")
                if mv == 0.0 and not np.array_equal(actual, x[:, :3]):
                    raise ValueError("ONNX mask-zero bypass not exact")
                probes.append({"input_shape": list(x.shape), "mask": mv, "max_abs": diff})

        os.replace(tmp, out_onnx)
        arch = "MaskedBodyUNet-RGBMask4-RGB3-v1" if feature in BODY_FEATURES else "MaskedFaceUNet-RGBMask4-RGB3-v1"
        report = {
            "schema_version": 3,
            "feature": feature,
            "architecture": arch,
            "status": "passed",
            "onnx": str(out_onnx.resolve()),
            "onnx_sha256": file_sha(out_onnx),
            "onnx_bytes": out_onnx.stat().st_size,
            "checkpoint": str(ckpt_path.resolve()),
            "checkpoint_sha256": file_sha(ckpt_path),
            "pairs_manifest": str(pairs_manifest_path.resolve()),
            "pairs_manifest_sha256": file_sha(pairs_manifest_path),
            "native_size": size,
            "mask_kind": mask_kind,
            "evaluation": metrics,
            "tensor_contract": {
                "input": "float32 NCHW RGB[0,1]+mask[0,1], 4 channels",
                "output": "3-channel RGB raw endpoint",
                "spatial_multiple": 16,
                "zero_mask": "torch.where exact RGB copy",
            },
            "numerical_validation": {
                "provider": "CPUExecutionProvider",
                "max_abs_tolerance": 1e-4,
                "probes": probes,
            },
        }
        out_onnx.with_suffix(".onnx.export.json").write_text(json.dumps(report, indent=2))
        return report
    finally:
        if tmp.exists():
            tmp.unlink()


def sparse_retouch_loss(
    pred: torch.Tensor, target: torch.Tensor, source: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Balanced active-region + background L1 loss immune to identity collapse on tiny spots (e.g. moles)."""
    diff_gt = (target - source).abs().amax(dim=1, keepdim=True)
    active = (diff_gt >= (4.0 / 255.0)).float()
    err = (pred - target).abs()
    act_mass = active.sum()
    if act_mass > 0:
        loss_act = (err * active).sum() / (act_mass * 3.0)
    else:
        loss_act = pred.new_tensor(0.0)
    bg = (1.0 - active) * (mask > 0).float()
    bg_mass = bg.sum().clamp(min=1.0)
    loss_bg = (err * bg).sum() / (bg_mass * 3.0)
    return 0.65 * loss_act + 0.35 * loss_bg


def train_one_feature(
    feature: str,
    device: torch.device,
    epochs: int,
    batch: int,
    lr: float,
    workers: int,
    force: bool,
    sparse_mode: bool = False,
) -> dict[str, Any]:
    pairs_dir = ML_ROOT / "data/models" / feature / "pairs/v1-filtered"
    mp = pairs_dir / "manifest.json"
    if not mp.is_file():
        return {"feature": feature, "status": "missing_data"}
    manifest = json.loads(mp.read_text())
    if manifest.get("skipped", False):
        return {"feature": feature, "status": "skipped_data", "reason": manifest.get("skip_reason")}

    run_dir = RUNS_ROOT / feature
    eval_path = run_dir / "evaluation.json"
    if not force and eval_path.is_file():
        prev = json.loads(eval_path.read_text())
        if prev.get("published", False):
            print(f"[{feature:18s}] Already trained & published (red={prev['metrics']['effect_reduction_pct']}%), skipping.", flush=True)
            return prev

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ckpt").mkdir(exist_ok=True)

    size = int(manifest.get("size", 512))
    mask_kind = str(manifest.get("mask_kind", "skin_face_seg"))
    crop = 128 if (sparse_mode and size >= 256) else (256 if size >= 256 else size)
    effect_weight = 32.0 if feature in SPARSE_FEATURES else 24.0
    effect_crop_prob = 0.92 if sparse_mode else (0.85 if feature in SPARSE_FEATURES else 0.78)

    # Adaptive epoch budget for smaller datasets (e.g., furu)
    n_train = len(manifest["train"])
    eff_epochs = epochs
    if n_train < 800:
        eff_epochs = max(epochs, 40)
    elif n_train < 1500:
        eff_epochs = max(epochs, 30)

    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    model = MaskedFaceUNet(base=32, residual_scale=0.1).to(device)
    # Warm-start encoder/decoder from existing 4-ch skin UNet, zero-init final head conv
    warm_ckpt = WARM_BODY_CKPT if feature in BODY_FEATURES else WARM_FACE_CKPT
    warm_used = None
    if warm_ckpt.is_file():
        ck = torch.load(warm_ckpt, map_location="cpu", weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        if "e1.0.weight" in sd and sd["e1.0.weight"].shape[1] == 4:
            model.load_state_dict(sd, strict=True)
            warm_used = str(warm_ckpt)
    with torch.no_grad():
        if sparse_mode:
            torch.nn.init.normal_(model.head.weight, mean=0.0, std=0.01)
            model.head.bias.zero_()
        else:
            model.head.weight.zero_()
            model.head.bias.zero_()

    ds = FilteredPairDataset(pairs_dir, manifest["train"], crop=crop, effect_crop_prob=effect_crop_prob)
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=eff_epochs, eta_min=lr * 0.05)

    t0 = time.time()
    print(
        f"\n=== Training [{feature}] train={n_train} val={len(manifest['val'])} "
        f"size={size} crop={crop} epochs={eff_epochs} eff_w={effect_weight} warm={'yes' if warm_used else 'no'} ===",
        flush=True,
    )

    best_score = float("inf")
    best_metrics: dict[str, Any] = {}
    best_epoch = 0

    for ep in range(1, eff_epochs + 1):
        model.train()
        losses = []
        for x, y, m in loader:
            x, y, m = x.to(device, non_blocking=True), y.to(device, non_blocking=True), m.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = model(torch.cat([x, m], 1))
            pred_f = pred.float()
            if sparse_mode:
                loss = sparse_retouch_loss(pred_f, y, x, m) + 0.02 * ssim_loss(pred_f, y)
            else:
                loss = weighted_retouch_l1(pred_f, y, x, m, effect_weight) + 0.02 * ssim_loss(pred_f, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        do_eval = (ep % 4 == 0) or (ep == eff_epochs) or (ep == 1)
        if do_eval:
            metrics = evaluate_model(model, device, pairs_dir, manifest)
            score = metrics["pos_effect_mae"]
            is_best = score < best_score
            if is_best:
                best_score = score
                best_metrics = metrics
                best_epoch = ep
                torch.save(
                    {
                        "feature": feature,
                        "epoch": ep,
                        "model": model.state_dict(),
                        "metrics": metrics,
                        "size": size,
                        "mask_kind": mask_kind,
                    },
                    run_dir / "ckpt/best.pt",
                )
            print(
                f"  [{feature}] ep {ep:2d}/{eff_epochs} loss={np.mean(losses):.5f} "
                f"eff_mae={metrics['pos_effect_mae']:.5f} (id={metrics['id_effect_mae']:.5f}, "
                f"red={metrics['effect_reduction_pct']:+.1f}%) neg_fp={metrics['neg_false_pos_mae']:.5f} "
                f"{'*BEST*' if is_best else ''} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    # Load best checkpoint for final evaluation + contact sheet + ONNX export
    best_ck = torch.load(run_dir / "ckpt/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model"], strict=True)
    final_metrics = evaluate_model(model, device, pairs_dir, manifest, contact_out=run_dir / "eval_contact.jpg")

    passed_gate = (
        final_metrics["effect_reduction_pct"] >= 30.0
        and final_metrics["neg_false_pos_mae"] < 0.008
        and final_metrics["zero_mask_max_abs"] == 0.0
    )

    published = False
    onnx_report = None
    run_onnx = run_dir / f"{feature}.onnx"
    onnx_report = export_onnx(feature, model, run_dir / "ckpt/best.pt", mp, final_metrics, size, mask_kind, run_onnx)
    if passed_gate:
        EXPORTS_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run_onnx, EXPORTS_DIR / f"{feature}.onnx")
        shutil.copy2(run_onnx.with_suffix(".onnx.export.json"), EXPORTS_DIR / f"{feature}.onnx.export.json")
        published = True

    result = {
        "feature": feature,
        "status": "passed_and_published" if published else "below_quality_gate",
        "published": published,
        "best_epoch": best_epoch,
        "elapsed_sec": round(time.time() - t0, 1),
        "metrics": final_metrics,
        "onnx_sha256": onnx_report["onnx_sha256"],
        "onnx_bytes": onnx_report["onnx_bytes"],
        "export_path": str(EXPORTS_DIR / f"{feature}.onnx") if published else None,
        "eval_contact": str(run_dir / "eval_contact.jpg"),
    }
    eval_path.write_text(json.dumps(result, indent=2))
    print(
        f"[{feature:18s}] FINISHED ep={best_epoch} red={final_metrics['effect_reduction_pct']:+.1f}% "
        f"psnr={final_metrics['pos_psnr_db']:.2f}dB neg_fp={final_metrics['neg_false_pos_mae']:.5f} "
        f"-> {'PUBLISHED' if published else 'REJECTED'} ({result['elapsed_sec']}s)",
        flush=True,
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="*", default=ALL_FEATURES)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sparse-mode", action="store_true")
    ap.add_argument("--auto-sparse", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available! Expected RTX 3080 via CUDA_VISIBLE_DEVICES=1.")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"Training on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {gpu_name}", flush=True)
    device = torch.device("cuda:0")
    torch.set_num_threads(4)

    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = RUNS_ROOT / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    t_all = time.time()
    for feat in args.features:
        use_sparse = args.sparse_mode or (args.auto_sparse and feat in AUTO_SPARSE_FEATURES)
        summary[feat] = train_one_feature(feat, device, args.epochs, args.batch, args.lr, args.workers, args.force, sparse_mode=use_sparse)
        summary_path.write_text(json.dumps(summary, indent=2))

    print(f"\n=== ALL TRAINING FINISHED in {(time.time()-t_all)/60:.1f} min ===", flush=True)
    for feat, r in summary.items():
        m = r.get("metrics", {})
        print(
            f"  {feat:18s} | {r.get('status'):22s} | red={m.get('effect_reduction_pct', 'N/A')} "
            f"| psnr={m.get('pos_psnr_db', 'N/A')} | neg_fp={m.get('neg_false_pos_mae', 'N/A')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
