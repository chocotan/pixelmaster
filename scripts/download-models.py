#!/usr/bin/env python3
"""Download and verify PixelMaster open-source & self-trained runtime models.

Reads layout paths from config/model-paths.json and SHA-256 inventory from
config/model-manifest.json, placing weights into categorized directories:

  models/
    pretrained/
      sapiens/       Sapiens 0.4B/1B pose/seg/matting (.onnx + .onnx.data) + 0.6B fp16
      face/          SCRFD, 2D106 landmarks, BiSeNet, SegFace, XSeg, YOLOv8n-pose, ResNet18
      matting/       BiRefNet Portrait
      inpaint/       LaMa FP32 512
      raw/           RawNIND Bayer (.dtmodel -> model_bayer.onnx)
      skin_retouch/  ModelScope skin detection / inpainting / ABPN
    custom/          First-party trained models (e.g. face_parsing_segnext22.onnx, body_parsing_convnext29.onnx)

Examples:
  python3 scripts/download-models.py --list
  python3 scripts/download-models.py --verify
  python3 scripts/download-models.py --required-only
  python3 scripts/download-models.py --group face matting inpaint raw
  PM_MODEL_MIRROR=https://internal-mirror.example/models python3 scripts/download-models.py --group sapiens
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
PATHS_CONFIG = Path(os.environ.get("PM_MODEL_PATHS_CONFIG", ROOT / "config/model-paths.json"))
MANIFEST_PATH = ROOT / "config/model-manifest.json"

# Exact verified byte lengths & SHA-256 digests for companion `.onnx.data` shards and
# optional pretrained models that supplement `config/model-manifest.json`.
EXTRA_SPECS: dict[str, dict[str, Any]] = {
    "birefnet_portrait.onnx": {
        "bytes": 972666916,
        "sha256": "1ba1c8ff5a7bbfadc8d8d13fb11d7be793f91f23d9d466549e37a854f6668f99",
        "url": "https://huggingface.co/onnx-community/BiRefNet-portrait-ONNX/resolve/main/onnx/model.onnx",
        "kind": "direct",
    },
    "sapiens_seg_0.6b_fp16.onnx": {
        "bytes": 1342360990,
        "sha256": "cfdbe895c5c7fddc58c3125c6726a2229a1127345812c520cb39bf5982247895",
        "url": "https://huggingface.co/onnx-community/sapiens-seg-0.6b/resolve/main/onnx/model_fp16.onnx",
        "kind": "direct",
    },
    "sapiens2_0.4b_pose.onnx.data": {
        "bytes": 1703149568,
        "sha256": "e74977babea00232742442a4b2b4d95e6f7fa84bca4456e9e7b64853d50d2768",
        "upstream": "https://huggingface.co/facebook/sapiens2-pose-0.4b",
        "kind": "mirror_or_export",
    },
    "sapiens2_0.4b_seg.onnx": {
        "bytes": 3453467,
        "sha256": "2d6da8ce6d69329d8d2b55ae3d0b0cfb876d280c18bb95130593b066cee5e470",
        "upstream": "https://huggingface.co/facebook/sapiens2-seg-0.4b",
        "kind": "mirror_or_export",
    },
    "sapiens2_0.4b_seg.onnx.data": {
        "bytes": 1626800128,
        "sha256": "18d4bf64302faa48628bd606ae77899ee25e1af1fd821ce572c123bc2fd5fbb2",
        "upstream": "https://huggingface.co/facebook/sapiens2-seg-0.4b",
        "kind": "mirror_or_export",
    },
    "sapiens2_1b_seg.onnx.data": {
        "bytes": 5883691008,
        "sha256": "a0928f9f90ba1cb2cb87e290db968013d5bf7c101376a1c4287a37faacabdf47",
        "upstream": "https://huggingface.co/facebook/sapiens2-seg-1b",
        "kind": "mirror_or_export",
    },
    "sapiens2_1b_matting.onnx.data": {
        "bytes": 6157762560,
        "sha256": "538595fe9f9c75bd575b0a9a7c622d1a01b7922e9abdff2542daa28fd87b7b3b",
        "upstream": "https://huggingface.co/facebook/sapiens2-matting-1b",
        "kind": "mirror_or_export",
    },
    "face_parsing_resnet18.onnx": {
        "bytes": 53205364,
        "sha256": "0d9bd318e46987c3bdbfacae9e2c0f461cae1c6ac6ea6d43bbe541a91727e33f",
        "url": "https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18.onnx",
        "kind": "direct",
    },
    "yolov8n_pose.onnx": {
        "bytes": 13484153,
        "sha256": "04f6d2416266f2aba6c5ba8b26de33ed9eba3279f972ac02e33f9f1366547586",
        "upstream": "https://github.com/ultralytics/ultralytics",
        "kind": "mirror_or_export",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def load_configs() -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    paths_cfg = json.loads(PATHS_CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in manifest["models"]}
    return paths_cfg, by_id


def collect_artifacts(paths_cfg: dict[str, Any], manifest_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for section in ("pretrained", "custom"):
        for key, entry in paths_cfg.get(section, {}).items():
            filename = entry["filename"]
            m_rec = manifest_by_id.get(entry.get("manifestId", ""))
            extra = EXTRA_SPECS.get(filename, {})
            url = extra.get("url") or (m_rec["source"]["url"] if m_rec else extra.get("upstream", ""))
            kind = "custom" if section == "custom" else extra.get("kind")
            if kind is None:
                if url.endswith(".dtmodel"):
                    kind = "dtmodel_bayer"
                elif filename in {"sapiens2_0.4b_pose.onnx", "sapiens2_1b_seg.onnx", "sapiens2_1b_matting.onnx"}:
                    kind = "mirror_or_export"
                elif filename in {"skin_retouch_detection.onnx", "skin_retouch_inpainting.onnx", "skin_retouch_abpn.onnx"}:
                    kind = "modelscope_or_mirror"
                elif filename == "segface_swinb_celeba_512.onnx":
                    kind = "mirror_or_export"
                else:
                    kind = "direct"

            expected_bytes = extra.get("bytes") or (m_rec["artifact"]["bytes"] if m_rec else None)
            expected_sha = extra.get("sha256") or (m_rec["artifact"]["sha256"] if m_rec else None)
            items.append({
                "key": key,
                "section": section,
                "category": entry["category"],
                "filename": filename,
                "relpath": entry["path"],
                "required": bool(entry.get("required", False)),
                "bytes": expected_bytes,
                "sha256": expected_sha,
                "url": url,
                "kind": kind,
            })

            data_rel = entry.get("dataPath")
            if data_rel:
                data_name = Path(data_rel).name
                d_extra = EXTRA_SPECS.get(data_name, {})
                items.append({
                    "key": f"{key}.data",
                    "section": section,
                    "category": entry["category"],
                    "filename": data_name,
                    "relpath": data_rel,
                    "required": bool(entry.get("required", False)),
                    "bytes": d_extra.get("bytes"),
                    "sha256": d_extra.get("sha256"),
                    "url": d_extra.get("upstream", url),
                    "kind": d_extra.get("kind", "mirror_or_export"),
                })
    return items


def verify_item(item: dict[str, Any], models_dir: Path, fast: bool = False) -> tuple[bool, str]:
    target = models_dir / item["relpath"]
    if not target.is_file():
        return False, "missing"
    actual_bytes = target.stat().st_size
    exp_bytes = item.get("bytes")
    if exp_bytes is not None and actual_bytes != exp_bytes:
        return False, f"size mismatch ({actual_bytes} != {exp_bytes})"
    if fast:
        return True, f"ok ({actual_bytes / (1024 * 1024):.1f} MiB, fast size check)"
    exp_sha = item.get("sha256")
    if exp_sha:
        actual_sha = sha256_file(target)
        if actual_sha != exp_sha:
            return False, f"sha256 mismatch ({actual_sha[:12]} != {exp_sha[:12]})"
    return True, f"verified ({actual_bytes / (1024 * 1024):.1f} MiB)"


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.part")
    if tmp.exists():
        tmp.unlink()
    try:
        if shutil.which("curl"):
            subprocess.run(
                ["curl", "--fail", "--location", "--retry", "3", "--progress-bar", "--output", str(tmp), url],
                check=True,
            )
        else:
            with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def extract_dtmodel_bayer(archive_path: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(archive_path):
        with zipfile.ZipFile(archive_path) as zf:
            members = [n for n in zf.namelist() if n.endswith("model_bayer.onnx")]
            if not members:
                raise RuntimeError(f"model_bayer.onnx not found inside {archive_path}")
            with zf.open(members[0]) as src, dest.open("wb") as out:
                shutil.copyfileobj(src, out)
        return
    with tarfile.open(archive_path, "r:*") as tf:
        members = [m for m in tf.getmembers() if m.name.endswith("model_bayer.onnx")]
        if not members:
            raise RuntimeError(f"model_bayer.onnx not found inside {archive_path}")
        src = tf.extractfile(members[0])
        assert src is not None
        with dest.open("wb") as out:
            shutil.copyfileobj(src, out)


def fetch_item(item: dict[str, Any], models_dir: Path, mirror_base: str | None) -> bool:
    ok, status = verify_item(item, models_dir, fast=False)
    if ok:
        print(f"  [SKIP] {item['relpath']} ({status})")
        return True

    target = models_dir / item["relpath"]
    if mirror_base:
        mirror_url = f"{mirror_base.rstrip('/')}/{item['relpath']}"
        print(f"  [GET ] {item['relpath']} <- {mirror_url}")
        download_url(mirror_url, target)
    elif item["kind"] == "direct":
        print(f"  [GET ] {item['relpath']} <- {item['url']}")
        download_url(item["url"], target)
    elif item["kind"] == "dtmodel_bayer":
        print(f"  [GET ] {item['relpath']} <- {item['url']} (extract model_bayer.onnx)")
        with tempfile.TemporaryDirectory(prefix="pm-dtmodel-") as td:
            arc = Path(td) / "rawdenoise-nind.dtmodel"
            download_url(item["url"], arc)
            extract_dtmodel_bayer(arc, target)
    elif item["kind"] == "custom":
        print(
            f"  [SKIP] {item['relpath']} 是本地自训练模型（非公开下载）；"
            f"若团队内网有归档请传 --mirror-base-url。",
            file=sys.stderr,
        )
        return False
    else:
        print(
            f"  [INFO] {item['relpath']} 需由上游仓库导出或通过内部预转换镜像获取：\n"
            f"         上游: {item['url']}\n"
            f"         若已部署预打包 ONNX 镜像，请设置 --mirror-base-url / PM_MODEL_MIRROR。",
            file=sys.stderr,
        )
        return False

    ok, status = verify_item(item, models_dir, fast=False)
    if not ok:
        target.unlink(missing_ok=True)
        raise RuntimeError(f"Downloaded artifact failed verification for {item['relpath']}: {status}")
    print(f"  [OK  ] {item['relpath']} ({status})")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify PixelMaster runtime models.")
    parser.add_argument("--models-dir", type=Path, default=None, help="Target models root directory (default from config/model-paths.json)")
    parser.add_argument("--group", nargs="*", default=[], help="Filter categories (sapiens, face, matting, inpaint, raw, skin_retouch, face_parsing)")
    parser.add_argument("--models", nargs="*", default=[], help="Filter model keys or filenames")
    parser.add_argument("--required-only", action="store_true", help="Only process models marked required=true")
    parser.add_argument("--list", action="store_true", help="List configured model paths and exit")
    parser.add_argument("--verify", action="store_true", help="Verify existing model files against size + SHA-256 without downloading")
    parser.add_argument("--fast", action="store_true", help="With --verify, verify byte sizes only (skip SHA-256 hashing)")
    parser.add_argument("--mirror-base-url", default=os.environ.get("PM_MODEL_MIRROR"), help="Optional HTTP mirror serving models/ relative hierarchy")
    args = parser.parse_args()

    paths_cfg, manifest_by_id = load_configs()
    models_dir = (args.models_dir or (ROOT / paths_cfg["modelsDir"])).resolve()
    items = collect_artifacts(paths_cfg, manifest_by_id)

    if args.required_only:
        items = [it for it in items if it["required"]]
    if args.group:
        groups = set(args.group)
        items = [it for it in items if it["category"] in groups or it["section"] in groups]
    if args.models:
        wanted = set(args.models)
        items = [it for it in items if it["key"] in wanted or it["filename"] in wanted]

    if args.list:
        print(f"Models root: {models_dir}  ({len(items)} files)")
        for it in items:
            size_mib = f"{it['bytes'] / (1024 * 1024):.1f} MiB" if it["bytes"] else "unknown"
            req = "required" if it["required"] else "optional"
            print(f"  [{it['section']:<10} / {it['category']:<12}] {it['relpath']:<48} {size_mib:>10}  {req:<8}  {it['kind']}")
        return 0

    if args.verify:
        failures = 0
        for it in items:
            ok, msg = verify_item(it, models_dir, fast=args.fast)
            tag = "PASS" if ok else "FAIL"
            print(f"  [{tag}] {it['relpath']:<48} {msg}")
            if not ok:
                failures += 1
        return 1 if failures else 0

    models_dir.mkdir(parents=True, exist_ok=True)
    missing_manual = 0
    for it in items:
        if not fetch_item(it, models_dir, args.mirror_base_url):
            missing_manual += 1
    if missing_manual:
        print(f"\n完成（仍有 {missing_manual} 个非直链/自训练文件需要镜像或本地导出；运行 --verify 查看详情）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
