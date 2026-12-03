#!/usr/bin/env python3
"""Standalone PyTorch trainer & ONNX exporter for PixelMaster 22-class Face Parsing (`face_parsing_segnext22`).

Implements a clean SegNeXt-style MSCAN (Multi-Scale Convolutional Attention) encoder with
lightweight multi-scale FPN decoder that matches the exact PixelMaster ONNX runtime ABI:
  - Input : `input`  [1, 3, 512, 512] float32 (ImageNet normalized RGB)
  - Output: `output` [1, 22, 512, 512] float32 (22-class logits)

Production weights (`models/custom/face_parsing_segnext22.onnx`) may also be trained via the
official open-source SegNeXt repository (`Visual-Attention-Network/SegNeXt`) using the same
22-class dataset prepared by `ml/scripts/prepare_face_parsing_22.py`.

Usage:
  CUDA_VISIBLE_DEVICES=0 python3 ml/train/train_face_parsing.py \
    --data-dir ml/data/models/face_parsing/prepared \
    --epochs 40 --batch 16 --lr 3e-4 \
    --export-onnx models/custom/face_parsing_segnext22.onnx
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[2]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

# Horizontal flip swap pairs for symmetric left/right facial classes
FLIP_SWAPS = [(4, 5), (6, 7), (8, 9), (19, 20)]


class MSCABlock(nn.Module):
    """Multi-Scale Convolutional Attention block (SegNeXt-style strip depthwise convolutions)."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.norm = nn.BatchNorm2d(dim)
        self.dw5 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.dw7 = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim),
            nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim),
        )
        self.dw11 = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim),
            nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim),
        )
        self.dw21 = nn.Sequential(
            nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim),
            nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim),
        )
        self.mix = nn.Conv2d(dim, dim, 1)
        self.ffn = nn.Sequential(
            nn.BatchNorm2d(dim),
            nn.Conv2d(dim, dim * 2, 1),
            nn.GELU(),
            nn.Conv2d(dim * 2, dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.norm(x)
        a = self.dw5(u)
        attn = self.mix(a + self.dw7(a) + self.dw11(a) + self.dw21(a))
        x = x + u * attn
        return x + self.ffn(x)


class SegNeXtFaceParser(nn.Module):
    """4-stage MSCAN encoder + multi-scale FPN head producing [B, 22, 512, 512] logits."""

    def __init__(self, num_classes: int = 22, dims: tuple[int, ...] = (64, 128, 320, 512)) -> None:
        super().__init__()
        c1, c2, c3, c4 = dims
        self.stem = nn.Sequential(
            nn.Conv2d(3, c1 // 2, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1 // 2),
            nn.GELU(),
            nn.Conv2d(c1 // 2, c1, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.GELU(),
        )
        self.stage1 = nn.Sequential(MSCABlock(c1), MSCABlock(c1))
        self.down2 = nn.Sequential(nn.Conv2d(c1, c2, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c2), nn.GELU())
        self.stage2 = nn.Sequential(MSCABlock(c2), MSCABlock(c2))
        self.down3 = nn.Sequential(nn.Conv2d(c2, c3, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c3), nn.GELU())
        self.stage3 = nn.Sequential(MSCABlock(c3), MSCABlock(c3), MSCABlock(c3))
        self.down4 = nn.Sequential(nn.Conv2d(c3, c4, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(c4), nn.GELU())
        self.stage4 = nn.Sequential(MSCABlock(c4), MSCABlock(c4))

        fpn = 256
        self.lat1 = nn.Conv2d(c1, fpn, 1)
        self.lat2 = nn.Conv2d(c2, fpn, 1)
        self.lat3 = nn.Conv2d(c3, fpn, 1)
        self.lat4 = nn.Conv2d(c4, fpn, 1)
        self.fuse = nn.Sequential(
            nn.Conv2d(fpn * 4, fpn, 3, padding=1, bias=False),
            nn.BatchNorm2d(fpn),
            nn.GELU(),
            nn.Conv2d(fpn, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        s1 = self.stage1(self.stem(x))
        s2 = self.stage2(self.down2(s1))
        s3 = self.stage3(self.down3(s2))
        s4 = self.stage4(self.down4(s3))
        t_sz = s1.shape[-2:]
        f1 = self.lat1(s1)
        f2 = F.interpolate(self.lat2(s2), size=t_sz, mode="bilinear", align_corners=False)
        f3 = F.interpolate(self.lat3(s3), size=t_sz, mode="bilinear", align_corners=False)
        f4 = F.interpolate(self.lat4(s4), size=t_sz, mode="bilinear", align_corners=False)
        logits = self.fuse(torch.cat([f1, f2, f3, f4], dim=1))
        return F.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)


class FaceParsingDataset(Dataset):
    def __init__(self, data_dir: Path, ids: list[str], train: bool) -> None:
        self.img_dir = data_dir / "images"
        self.lbl_dir = data_dir / "labels"
        self.ids = ids
        self.train = train

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sid = self.ids[idx]
        rgb = cv2.cvtColor(cv2.imread(str(self.img_dir / f"{sid}.png")), cv2.COLOR_BGR2RGB)
        lbl = cv2.imread(str(self.lbl_dir / f"{sid}.png"), cv2.IMREAD_GRAYSCALE)
        if self.train:
            if random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1])
                lbl = np.ascontiguousarray(lbl[:, ::-1])
                swapped = lbl.copy()
                for a, b in FLIP_SWAPS:
                    swapped[lbl == a] = b
                    swapped[lbl == b] = a
                lbl = swapped
            if random.random() < 0.4:
                alpha = random.uniform(0.88, 1.12)
                beta = random.uniform(-12.0, 12.0)
                rgb = np.clip(rgb.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
        x = ((rgb.astype(np.float32) / 255.0).transpose(2, 0, 1) - IMAGENET_MEAN) / IMAGENET_STD
        return torch.from_numpy(x), torch.from_numpy(lbl.astype(np.int64))


def dice_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int = 22) -> torch.Tensor:
    probs = F.softmax(logits, dim=1)
    oh = F.one_hot(target.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
    inter = (probs * oh).sum(dim=(0, 2, 3))
    denom = (probs + oh).sum(dim=(0, 2, 3)) + 1e-5
    return 1.0 - (2.0 * inter / denom).mean()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 22-class Face Parsing model & export ONNX.")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "ml/data/models/face_parsing/prepared")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "ml/runs/face_parsing_segnext22")
    ap.add_argument("--export-onnx", type=Path, default=ROOT / "models/custom/face_parsing_segnext22.onnx")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    tr_ds = FaceParsingDataset(args.data_dir, manifest["train_ids"], train=True)
    va_ds = FaceParsingDataset(args.data_dir, manifest["val_ids"], train=False)
    tr_dl = DataLoader(tr_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers, pin_memory=True, drop_last=True)
    va_dl = DataLoader(va_ds, batch_size=args.batch, shuffle=False, num_workers=args.workers, pin_memory=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SegNeXtFaceParser(num_classes=22).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    args.run_dir.mkdir(parents=True, exist_ok=True)
    best_miou = -1.0
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        tr_loss = 0.0
        for x, y in tr_dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=device.type == "cuda"):
                logits = model(x)
                loss = F.cross_entropy(logits, y) + 0.5 * dice_loss(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tr_loss += float(loss.item())
        sched.step()

        model.eval()
        inter = np.zeros(22, dtype=np.float64)
        union = np.zeros(22, dtype=np.float64)
        with torch.no_grad():
            for x, y in va_dl:
                pred = model(x.to(device)).argmax(dim=1).cpu().numpy()
                gt = y.numpy()
                for c in range(22):
                    inter[c] += ((pred == c) & (gt == c)).sum()
                    union[c] += ((pred == c) | (gt == c)).sum()
        valid = union > 0
        miou = float((inter[valid] / union[valid]).mean())
        tag = ""
        if miou > best_miou:
            best_miou = miou
            torch.save(model.state_dict(), args.run_dir / "best.pt")
            tag = " *BEST*"
        print(f"[face_parsing] ep {ep:02d}/{args.epochs} loss={tr_loss/max(1,len(tr_dl)):.4f} mIoU={miou:.4f}{tag} ({time.time()-t0:.0f}s)")

    # Export best checkpoint to exact PixelMaster ONNX contract
    model.load_state_dict(torch.load(args.run_dir / "best.pt", map_location="cpu"))
    model.eval().cpu()
    args.export_onnx.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.randn(1, 3, 512, 512)
    torch.onnx.export(
        model,
        dummy,
        str(args.export_onnx),
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"[DONE] Exported best_mIoU={best_miou:.4f} -> {args.export_onnx}")


if __name__ == "__main__":
    main()
