#!/usr/bin/env python3
"""Download & verify public portrait / human-parsing datasets used to train PixelMaster models.

All raw datasets are placed under `ml/data/shared/<dataset_name>/` so every preprocessing
script and per-model training recipe (`ml/models/<model_id>/README.md`) shares one unified
directory layout.

Usage:
  python3 ml/scripts/download_datasets.py --list
  python3 ml/scripts/download_datasets.py --verify
  python3 ml/scripts/download_datasets.py --dataset ffhq --limit 10000
  python3 ml/scripts/download_datasets.py --dataset celebamask-hq
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
SHARED_DIR = ROOT / "ml/data/shared"

DATASETS: dict[str, dict[str, Any]] = {
    "ffhq": {
        "name": "FFHQ (Flickr-Faces-HQ, 1024x1024)",
        "local_dir": "ml/data/shared/ffhq/images1024x1024",
        "naming": "00000.png ~ 69999.png (5 位零填充 PNG)",
        "source_url": "https://github.com/NVlabs/ffhq-dataset",
        "hf_repo": "merkol/ffhq-1024",
        "license": "CC BY-NC-SA 4.0 / Creative Commons (NVIDIA FFHQ)",
        "used_by": "全部面部精修、眼部、牙齿、头发精修模型，以及 body_parsing_convnext29 人头特写增强",
        "notes": "可使用官方 download_ffhq.py、Hugging Face 镜像或 Kaggle 镜像下载 1024x1024 PNG。",
    },
    "celebamask-hq": {
        "name": "CelebAMask-HQ (30,000 人脸原图 + 19 类标注)",
        "local_dir": "ml/data/shared/celebamask-hq/CelebAMask-HQ",
        "naming": "CelebA-HQ-img/{0..29999}.jpg 与 CelebAMask-HQ-mask-anno/{0..14}/{00000..29999}_<part>.png",
        "source_url": "https://github.com/switchablenorms/CelebAMask-HQ",
        "hf_repo": None,
        "license": "Non-commercial research (CelebA/CelebAMask-HQ)",
        "used_by": "face_parsing_segnext22 (22 类面部解析核心训练集)、面部/五官局部精修补充集",
        "notes": "解压后保持官方目录结构：CelebA-HQ-img/ 与 CelebAMask-HQ-mask-anno/。",
    },
    "lapa": {
        "name": "LaPa (Landmark-Guided Face Parsing, 22,000+ 张)",
        "local_dir": "ml/data/shared/lapa/LaPa",
        "naming": "{train,val,test}/images/<id>.jpg 与 {train,val,test}/labels/<id>.png",
        "source_url": "https://github.com/JDAI-CV/lapa-dataset",
        "hf_repo": None,
        "license": "Academic / Research",
        "used_by": "face_parsing_segnext22 眼部/嘴部大姿态边界增强",
        "notes": "补充大侧脸、遮挡与表情夸张人脸的精确五官边缘标注。",
    },
    "ppr10k": {
        "name": "PPR10K (Portrait Photo Retouching 10K)",
        "local_dir": "ml/data/shared/ppr10k/source",
        "naming": "<group>_<index>.tif 或 <id>.jpg (原图目录)",
        "source_url": "https://github.com/csjliang/PPR10K",
        "hf_repo": None,
        "license": "Research / Non-commercial",
        "used_by": "body_parsing_convnext29、身体皮肤/服装/头发/手部/腋下副乳精修模型",
        "notes": "涵盖全身、半身、室外与影棚多样服装人像，可通过 ml/tools/download_ppr10k.py 或官方网盘下载。",
    },
    "easyportrait": {
        "name": "EasyPortrait (20,000 半身人像 + 9 类标注)",
        "local_dir": "ml/data/shared/easyportrait/extracted",
        "naming": "images/{train,val,test}/<uuid>.jpg 与 annotations/{train,val,test}/<uuid>.png",
        "source_url": "https://github.com/hukenovs/easyportrait",
        "hf_repo": None,
        "license": "CC BY 4.0",
        "used_by": "body_parsing_convnext29、面部/颈部/头发/上半身精修模型",
        "notes": "包含大量自然光自拍与牙齿/面部/半身皮肤样本。",
    },
    "atr": {
        "name": "ATR (Active Template Regression Human Parsing, 17,700 张)",
        "local_dir": "ml/data/shared/atr/extracted/humanparsing",
        "naming": "JPEGImages/<id>.jpg 与 SegmentationClassAug/<id>.png",
        "source_url": "https://github.com/lemondan/HumanParsing-Dataset",
        "hf_repo": None,
        "license": "Academic / Research",
        "used_by": "body_parsing_convnext29、服装去褶皱 (clothes_coarse/clothes_detail)、身体精修",
        "notes": "服饰款式丰富，尤其适合服装去褶皱与全身人体解析。",
    },
    "cihp": {
        "name": "CIHP (Crowd Instance-level Human Parsing, 38,280 张)",
        "local_dir": "ml/data/shared/cihp/extracted/instance-level_human_parsing",
        "naming": "Training/Images/<id>.jpg 与 Training/Category_ids/<id>.png",
        "source_url": "https://github.com/Engineering-Course/CIHP_PGN",
        "hf_repo": None,
        "license": "Academic / Research",
        "used_by": "body_parsing_convnext29（多人/复杂手势空洞）、全身与服装模型",
        "notes": "包含大量多人交互与手臂环绕空洞样本，有效提升人体前景与背景空洞区分能力。",
    },
    "crhd3k": {
        "name": "CRHD-3K (High-Resolution Portrait Retouching 3K)",
        "local_dir": "ml/data/shared/crhd3k/images",
        "naming": "<id>.png 或 <id>.jpg (高清人像原图)",
        "source_url": "https://github.com/pixelmaster-studio/pixelmaster",
        "hf_repo": None,
        "license": "Public Portrait Benchmark / Local Curated High-Res Portraits",
        "used_by": "body_parsing_convnext29、身体高低频磨皮、中性灰、手部与腋下精修",
        "notes": "也可替换为你自己的高清影棚人像原图目录（统一保存为 PNG/JPG 即可）。",
    },
}


def count_images(path: Path) -> int:
    if not path.is_dir():
        return 0
    exts = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".webp"}
    n = 0
    for p in path.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            n += 1
    return n


def cmd_list() -> None:
    print(f"{'ID':<16} {'Local Directory':<52} {'Source URL'}")
    print("-" * 110)
    for k, v in DATASETS.items():
        print(f"{k:<16} {v['local_dir']:<52} {v['source_url']}")
        print(f"                 命名规范: {v['naming']}")
        print(f"                 适用模型: {v['used_by']}\n")


def cmd_verify() -> None:
    print(f"{'ID':<16} {'Status':<10} {'Images':>8}  {'Path'}")
    print("-" * 96)
    for k, v in DATASETS.items():
        p = ROOT / v["local_dir"]
        n = count_images(p)
        status = "OK" if n > 0 else "MISSING"
        print(f"{k:<16} {status:<10} {n:>8}  {p}")


def cmd_download(dataset_id: str, limit: int | None) -> None:
    if dataset_id not in DATASETS:
        raise SystemExit(f"Unknown dataset '{dataset_id}'. Available: {', '.join(DATASETS)}")
    spec = DATASETS[dataset_id]
    dst = ROOT / spec["local_dir"]
    dst.mkdir(parents=True, exist_ok=True)
    print(f"[dataset] {spec['name']}")
    print(f"  target dir : {dst}")
    print(f"  naming     : {spec['naming']}")
    print(f"  source     : {spec['source_url']}")
    print(f"  license    : {spec['license']}")

    if dataset_id == "ffhq":
        helper = ROOT / "ml/tools/download_ffhq.py"
        if helper.is_file():
            cmd = [sys.executable, str(helper), "--out-dir", str(dst)]
            if limit:
                cmd += ["--limit", str(limit)]
            print(f"[run] {' '.join(cmd)}")
            subprocess.run(cmd, check=False)
            return
    if dataset_id == "ppr10k":
        helper = ROOT / "ml/tools/download_ppr10k.py"
        if helper.is_file():
            cmd = [sys.executable, str(helper), "--out-dir", str(dst)]
            print(f"[run] {' '.join(cmd)}")
            subprocess.run(cmd, check=False)
            return

    if spec.get("hf_repo") and shutil.which("hf"):
        cmd = ["hf", "download", spec["hf_repo"], "--repo-type", "dataset", "--local-dir", str(dst)]
        print(f"[hint] 可通过 Hugging Face CLI 下载:\n  {' '.join(cmd)}")
    else:
        print(f"\n[manual] 该数据集需从官方仓库获取访问权限后解压至:\n  {dst}")
        print(f"  官方入口: {spec['source_url']}")
        print(f"  说明: {spec['notes']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="PixelMaster public dataset catalog, downloader & verifier.")
    ap.add_argument("--list", action="store_true", help="List all supported public datasets and naming specs")
    ap.add_argument("--verify", action="store_true", help="Verify local dataset availability under ml/data/shared/")
    ap.add_argument("--dataset", type=str, default="", help="Download or print instructions for a specific dataset")
    ap.add_argument("--limit", type=int, default=None, help="Optional image count limit (for FFHQ)")
    args = ap.parse_args()

    if args.list or (not args.verify and not args.dataset):
        cmd_list()
    if args.verify:
        cmd_verify()
    if args.dataset:
        cmd_download(args.dataset, args.limit)


if __name__ == "__main__":
    main()
