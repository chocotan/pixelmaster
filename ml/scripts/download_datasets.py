#!/usr/bin/env python3
"""List official portrait / human-parsing dataset sources and local image counts.

Raw datasets belong under `ml/data/shared/<dataset_name>/`. This command prints
acquisition instructions only; obtain access and download through each official project.
`--verify` checks local image presence, not annotation completeness or integrity.

Usage:
  python3 ml/scripts/download_datasets.py --list
  python3 ml/scripts/download_datasets.py --verify
  python3 ml/scripts/download_datasets.py --dataset ffhq
  python3 ml/scripts/download_datasets.py --dataset celebamask-hq
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]

DATASETS: dict[str, dict[str, Any]] = {
    "ffhq": {
        "name": "FFHQ (Flickr-Faces-HQ, 1024x1024)",
        "local_dir": "ml/data/shared/ffhq/images1024x1024",
        "naming": "00000.png ~ 69999.png (5 位零填充 PNG)",
        "source_url": "https://github.com/NVlabs/ffhq-dataset",
        "license": "See official dataset license and individual image terms",
        "used_by": "全部面部精修、眼部、牙齿、头发精修模型，以及 body_parsing_convnext29 人头特写增强",
        "notes": "按官方仓库说明取得图像与元数据；仅使用有权访问的下载入口。",
    },
    "celebamask-hq": {
        "name": "CelebAMask-HQ (30,000 人脸原图 + 19 类标注)",
        "local_dir": "ml/data/shared/celebamask-hq/CelebAMask-HQ",
        "naming": "CelebA-HQ-img/{0..29999}.jpg 与 CelebAMask-HQ-mask-anno/{0..14}/{00000..29999}_<part>.png",
        "source_url": "https://github.com/switchablenorms/CelebAMask-HQ",
        "license": "See official dataset terms",
        "used_by": "面部解析基础 19 类标注；22 类扩展部分须另外准备和复核",
        "notes": "解压后保持官方目录结构：CelebA-HQ-img/ 与 CelebAMask-HQ-mask-anno/。",
    },
    "lapa": {
        "name": "LaPa (Landmark-Guided Face Parsing, 22,000+ 张)",
        "local_dir": "ml/data/shared/lapa/LaPa",
        "naming": "{train,val,test}/images/<id>.jpg 与 {train,val,test}/labels/<id>.png",
        "source_url": "https://github.com/JDAI-CV/lapa-dataset",
        "license": "See official dataset terms",
        "used_by": "面部解析候选补充数据；当前准备脚本不直接读取 LaPa",
        "notes": "补充大侧脸、遮挡与表情夸张人脸的精确五官边缘标注。",
    },
    "ppr10k": {
        "name": "PPR10K (Portrait Photo Retouching 10K)",
        "local_dir": "ml/data/shared/ppr10k/source",
        "naming": "<group>_<index>.tif 或 <id>.jpg (原图目录)",
        "source_url": "https://github.com/csjliang/PPR10K",
        "license": "See official dataset terms",
        "used_by": "body_parsing_convnext29、身体皮肤/服装/头发/手部/腋下副乳精修模型",
        "notes": "按官方仓库说明获取数据并解压，保留原始分组及文件名。",
    },
    "easyportrait": {
        "name": "EasyPortrait (20,000 半身人像 + 9 类标注)",
        "local_dir": "ml/data/shared/easyportrait/extracted",
        "naming": "images/{train,val,test}/<uuid>.jpg 与 annotations/{train,val,test}/<uuid>.png",
        "source_url": "https://github.com/hukenovs/easyportrait",
        "license": "See official dataset terms",
        "used_by": "body_parsing_convnext29、面部/颈部/头发/上半身精修模型",
        "notes": "包含大量自然光自拍与牙齿/面部/半身皮肤样本。",
    },
    "atr": {
        "name": "ATR (Active Template Regression Human Parsing, 17,700 张)",
        "local_dir": "ml/data/shared/atr/extracted/humanparsing",
        "naming": "JPEGImages/<id>.jpg 与 SegmentationClassAug/<id>.png",
        "source_url": "https://github.com/lemondan/HumanParsing-Dataset",
        "license": "See official dataset terms",
        "used_by": "body_parsing_convnext29、服装去褶皱 (clothes_coarse/clothes_detail)、身体精修",
        "notes": "服饰款式丰富，尤其适合服装去褶皱与全身人体解析。",
    },
    "cihp": {
        "name": "CIHP (Crowd Instance-level Human Parsing, 38,280 张)",
        "local_dir": "ml/data/shared/cihp/extracted/instance-level_human_parsing",
        "naming": "Training/Images/<id>.jpg 与 Training/Category_ids/<id>.png",
        "source_url": "https://github.com/Engineering-Course/CIHP_PGN",
        "license": "See official dataset terms",
        "used_by": "body_parsing_convnext29（多人/复杂手势空洞）、全身与服装模型",
        "notes": "包含大量多人交互与手臂环绕空洞样本，有效提升人体前景与背景空洞区分能力。",
    },
    "fivek": {
        "name": "MIT-Adobe FiveK (RAW photographs and expert adjustments)",
        "local_dir": "ml/data/shared/fivek",
        "naming": "Preserve official DNG filenames and expert subdirectories",
        "source_url": "https://data.csail.mit.edu/graphics/fivek/",
        "license": "See official dataset terms",
        "used_by": "色调与曝光任务的候选原图；不自带局部精修或扩展分割标签",
        "notes": "从官方项目页面获取；RAW 必须先在本地按一致色彩流程转换，不能直接交给 PNG 训练入口。",
    },
    "facesynthetics": {
        "name": "Microsoft FaceSynthetics",
        "local_dir": "ml/data/shared/facesynthetics",
        "naming": "Preserve official image, segmentation and landmark filenames",
        "source_url": "https://github.com/microsoft/FaceSynthetics",
        "license": "See official dataset terms",
        "used_by": "面部几何与基础分割任务的候选数据",
        "notes": "从官方仓库获取原始发布数据；类别与关键点须显式映射，不等于本项目的 22 类 schema。",
    },
    "lip": {
        "name": "LIP (Look into Person)",
        "local_dir": "ml/data/shared/lip",
        "naming": "Preserve official train/validation image and label filenames",
        "source_url": "https://github.com/Engineering-Course/LIP_JPPNet",
        "license": "See official dataset terms",
        "used_by": "人体与衣物基础语义标注的候选数据",
        "notes": "按官方项目的数据链接申请获取；原始 20 类标注不能直接当作 29 类标签。",
    },
    "crhd3k": {
        "name": "Local user-supplied portrait collection",
        "local_dir": "ml/data/shared/crhd3k",
        "naming": "Preserve existing local filenames and subdirectories",
        "source_url": None,
        "license": "User must establish provenance and usage rights",
        "used_by": "仅限本地自备材料；不作为可下载公共数据推荐",
        "notes": "尚无可核验的官方来源；不提供下载，不重新分发，不移动已有本地目录。",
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
        source = v["source_url"] or "LOCAL ONLY — no download source"
        print(f"{k:<16} {v['local_dir']:<52} {source}")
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
    print(f"[dataset] {spec['name']}")
    print(f"  target dir : {dst}")
    print(f"  naming     : {spec['naming']}")
    print(f"  source     : {spec['source_url'] or 'local user-supplied data only'}")
    print(f"  license    : {spec['license']}")
    if spec["source_url"] is None:
        print(f"[local] {spec['notes']}")
        return

    print(f"\n[manual] 请按官方说明取得访问权限后下载并解压至:\n  {dst}")
    print(f"  官方入口: {spec['source_url']}")
    print(f"  说明: {spec['notes']}")
    if limit is not None:
        print(f"  图像数量上限 {limit} 需在官方获取工具中另行设置。")


def main() -> None:
    ap = argparse.ArgumentParser(description="Official dataset acquisition guide and local image inventory.")
    ap.add_argument("--list", action="store_true", help="List official sources and explicitly local-only collections")
    ap.add_argument("--verify", action="store_true", help="Count local images; does not validate annotations or checksums")
    ap.add_argument("--dataset", type=str, default="", help="Print official acquisition instructions; does not download")
    ap.add_argument("--limit", type=int, default=None, help="Requested count for manual acquisition guidance only")
    args = ap.parse_args()

    if args.list or (not args.verify and not args.dataset):
        cmd_list()
    if args.verify:
        cmd_verify()
    if args.dataset:
        cmd_download(args.dataset, args.limit)


if __name__ == "__main__":
    main()
