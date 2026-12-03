#!/usr/bin/env python3
"""Train & export PixCake-teacher v2 `qyg` (de-oil) and `quzhi` (mole removal) ONNX models.

Key improvements over v1:
- Teacher: PixCake `2818659224.onnx` (strong matte oil removal) and
  `adult-nevus1162337889.onnx` + `adult-repair993561148.onnx` (pinpoint mole removal
  preserving nostrils, eyes, brows, and beards).
- Full-face context (`crop=384` on `512x512` aligned faces) instead of `128x128` patches
  so `quzhi` sees global facial anatomy and never erases eyes/brows/nostrils/beards.
- Explicit validation against both positive and negative sets with contact-sheet export.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from train_masked_feature import (
    EXPORTS_DIR,
    ML_ROOT,
    WARM_FACE_CKPT,
    FilteredPairDataset,
    MaskedFaceUNet,
    export_onnx,
    load_mask,
    load_rgb,
    save_eval_contact,
    sparse_retouch_loss,
)
from train_unet import ssim_loss, weighted_retouch_l1

RUNS_V2 = ML_ROOT / "runs/beauty_v2_pixcake"


@torch.no_grad()
def evaluate_v2(
    model: MaskedFaceUNet,
    device: torch.device,
    pairs_dir: Path,
    manifest: dict[str, Any],
    contact_out: Path | None = None,
) -> dict[str, Any]:
    model.eval()
    val_pos = set(manifest.get("val_positives", []))
    val_neg = set(manifest.get("val_negatives", []))
    val_ids = manifest["val"]

    pos_eff_err_sum = 0.0
    pos_id_err_sum = 0.0
    pos_eff_px_total = 0
    pos_full_mae_list: list[float] = []
    pos_psnr_list: list[float] = []
    neg_mae_list: list[float] = []
    neg_max_list: list[float] = []
    zero_mask_max_abs = 0.0
    pos_scored: list[tuple[str, float, float, float, float]] = []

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

        is_pos = (key in val_pos) if (val_pos or val_neg) else True
        if is_pos:
            diff_gt = np.abs(tgt - src).max(axis=2)
            active = diff_gt >= (4.0 / 255.0)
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
            d_neg = np.abs(pred_c - src)
            neg_mae_list.append(float(d_neg.mean()))
            neg_max_list.append(float(d_neg.max()))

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
        "neg_false_pos_p99_max": round(float(np.percentile(neg_max_list, 95)) if neg_max_list else 0.0, 5),
        "zero_mask_max_abs": round(zero_mask_max_abs, 8),
    }


def train_v2_feature(
    feature: str,
    device: torch.device,
    epochs: int,
    batch: int,
    crop: int,
    lr: float,
    workers: int,
) -> dict[str, Any]:
    pairs_dir = ML_ROOT / "data/models" / feature / "pairs/v2-pixcake"
    mp = pairs_dir / "manifest.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Missing manifest: {mp}")
    manifest = json.loads(mp.read_text())

    run_dir = RUNS_V2 / feature
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ckpt").mkdir(exist_ok=True)

    size = int(manifest.get("size", 512))
    mask_kind = str(manifest.get("mask_kind", "skin_face_seg"))
    is_quzhi = feature == "quzhi"
    # Full-face context crop=384 for both quzhi and qyg (NEVER 128 for quzhi!)
    effect_crop_prob = 0.85 if is_quzhi else 0.78
    effect_weight = 28.0

    random.seed(2026)
    np.random.seed(2026)
    torch.manual_seed(2026)

    model = MaskedFaceUNet(base=32, residual_scale=0.1).to(device)
    warm_used = None
    if WARM_FACE_CKPT.is_file():
        ck = torch.load(WARM_FACE_CKPT, map_location="cpu", weights_only=False)
        sd = ck["model"] if "model" in ck else ck
        if "e1.0.weight" in sd and sd["e1.0.weight"].shape[1] == 4:
            model.load_state_dict(sd, strict=True)
            warm_used = str(WARM_FACE_CKPT)
    with torch.no_grad():
        if is_quzhi:
            torch.nn.init.normal_(model.head.weight, mean=0.0, std=0.005)
            model.head.bias.zero_()
        else:
            model.head.weight.zero_()
            model.head.bias.zero_()

    ds = FilteredPairDataset(pairs_dir, manifest["train"], crop=crop, effect_crop_prob=effect_crop_prob)
    loader = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=workers, pin_memory=True, drop_last=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.05)

    t0 = time.time()
    print(
        f"\n=== Training v2-pixcake [{feature}] train={len(manifest['train'])} val={len(manifest['val'])} "
        f"(val_pos={len(manifest.get('val_positives', []))} val_neg={len(manifest.get('val_negatives', []))}) "
        f"crop={crop} epochs={epochs} batch={batch} warm={'yes' if warm_used else 'no'} ===",
        flush=True,
    )

    best_score = float("inf")
    best_epoch = 0

    for ep in range(1, epochs + 1):
        model.train()
        losses = []
        for x, y, m in loader:
            x, y, m = x.to(device, non_blocking=True), y.to(device, non_blocking=True), m.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                pred = model(torch.cat([x, m], 1))
            pred_f = pred.float()
            if is_quzhi:
                # Balanced active-mole + strong background preservation loss so non-mole skin/eyes/nostrils stay untouched
                diff_gt = (y - x).abs().amax(dim=1, keepdim=True)
                active = (diff_gt >= (4.0 / 255.0)).float()
                err = (pred_f - y).abs()
                act_mass = active.sum()
                loss_act = (err * active).sum() / (act_mass * 3.0) if act_mass > 0 else pred_f.new_tensor(0.0)
                bg = (1.0 - active) * (m > 0).float()
                loss_bg = (err * bg).sum() / (bg.sum().clamp(min=1.0) * 3.0)
                loss = 0.55 * loss_act + 0.45 * loss_bg + 0.02 * ssim_loss(pred_f, y)
            else:
                loss = weighted_retouch_l1(pred_f, y, x, m, effect_weight) + 0.02 * ssim_loss(pred_f, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        scheduler.step()

        do_eval = (ep % 4 == 0) or (ep == epochs) or (ep == 1)
        if do_eval:
            metrics = evaluate_v2(model, device, pairs_dir, manifest)
            # Penalize false positives on clean negatives when selecting best checkpoint
            score = metrics["pos_effect_mae"] + 2.0 * metrics["neg_false_pos_mae"]
            is_best = score < best_score
            if is_best:
                best_score = score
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
                f"  [{feature}] ep {ep:2d}/{epochs} loss={np.mean(losses):.5f} "
                f"eff_mae={metrics['pos_effect_mae']:.5f} (id={metrics['id_effect_mae']:.5f}, "
                f"red={metrics['effect_reduction_pct']:+.1f}%) neg_fp={metrics['neg_false_pos_mae']:.5f} "
                f"{'*BEST*' if is_best else ''} ({time.time()-t0:.0f}s)",
                flush=True,
            )

    best_ck = torch.load(run_dir / "ckpt/best.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ck["model"], strict=True)
    final_metrics = evaluate_v2(model, device, pairs_dir, manifest, contact_out=run_dir / "eval_contact.jpg")

    passed_gate = (
        final_metrics["effect_reduction_pct"] >= 30.0
        and final_metrics["neg_false_pos_mae"] < 0.008
        and final_metrics["zero_mask_max_abs"] == 0.0
    )

    run_onnx = run_dir / f"{feature}.onnx"
    onnx_report = export_onnx(feature, model, run_dir / "ckpt/best.pt", mp, final_metrics, size, mask_kind, run_onnx)
    published = False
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
    (run_dir / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(
        f"[{feature:10s}] FINISHED ep={best_epoch} red={final_metrics['effect_reduction_pct']:+.1f}% "
        f"psnr={final_metrics['pos_psnr_db']:.2f}dB neg_fp={final_metrics['neg_false_pos_mae']:.5f} "
        f"-> {'PUBLISHED' if published else 'REJECTED'} ({result['elapsed_sec']}s)",
        flush=True,
    )
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", nargs="+", default=["qyg", "quzhi"])
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--crop", type=int, default=384)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA not available!")
    print(f"Training v2 on CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} -> {torch.cuda.get_device_name(0)}", flush=True)
    device = torch.device("cuda:0")
    torch.set_num_threads(4)

    summary = {}
    for feat in args.features:
        summary[feat] = train_v2_feature(feat, device, args.epochs, args.batch, args.crop, args.lr, args.workers)
    RUNS_V2.mkdir(parents=True, exist_ok=True)
    (RUNS_V2 / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
