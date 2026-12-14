#!/usr/bin/env python3
"""Download and verify PixelMaster open-source & self-trained runtime models.

Reads paths from config/model-paths.json and download pins from config/model-manifest.json.
Local --list and --verify also recognize config/model-manifest.development.json when present.
File integrity does not grant distribution rights. Use modelctl release-check for packaging.

  models/
    pretrained/
      face/          SCRFD, 2D106 landmarks, YOLOv8n-pose
      depth/         Depth Anything V2 Small
      inpaint/       LaMa FP32 512, SAM 2 Hiera-Tiny
      raw/           RawNIND Bayer (.dtmodel -> model_bayer.onnx)
    custom/          First-party trained models (e.g. face_parsing_segnext22.onnx, body_parsing_convnext29.onnx)

Examples:
  python3 scripts/download-models.py --list
  python3 scripts/download-models.py --verify
  python3 scripts/download-models.py --required-only
  python3 scripts/download-models.py --group face inpaint raw
  PM_MODEL_MIRROR=https://internal-mirror.example/models python3 scripts/download-models.py --group face
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

try:
    from onnx_external_data import valid_sibling, verify_external_data
except ModuleNotFoundError:
    from scripts.onnx_external_data import valid_sibling, verify_external_data

ROOT = Path(__file__).resolve().parents[1]
PATHS_CONFIG = Path(os.environ.get("PM_MODEL_PATHS_CONFIG", ROOT / "config/model-paths.json"))
MANIFEST_PATH = ROOT / "config/model-manifest.json"
DEVELOPMENT_PATH = ROOT / "config/model-manifest.development.json"

# Exact verified byte lengths & SHA-256 digests for companion `.onnx.data` shards and
# optional pretrained models that supplement `config/model-manifest.json`.
EXTRA_SPECS: dict[str, dict[str, Any]] = {
    # Local integrity only. No production manifest ID or distribution approval.
    "face_slim_flow.onnx": {
        "bytes": 11524195,
        "sha256": "e05c538773b2a3c034e76e93c76a39a26d07d8bd2dfe6cadbf2a7870a398103b",
        "local_only": True,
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


def has_identity(item: dict[str, Any]) -> bool:
    size, sha = item.get("bytes"), item.get("sha256")
    return (type(size) is int and size > 0 and isinstance(sha, str)
            and re.fullmatch(r"[0-9a-fA-F]{64}", sha) is not None and sha != "0" * 64)


def load_configs(*, local: bool = False) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    paths_cfg = json.loads(PATHS_CONFIG.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in manifest["models"]}
    if len(by_id) != len(manifest["models"]) or len({m["filename"] for m in by_id.values()}) != len(by_id):
        raise ValueError("Duplicate model ID or filename in model-manifest.json")
    if local:
        try:
            DEVELOPMENT_PATH.lstat()
        except FileNotFoundError:
            return paths_cfg, by_id
        dev = json.loads(DEVELOPMENT_PATH.read_text(encoding="utf-8"))
        if dev["status"] != "development_only" or dev["quality"] != "unaccepted" or dev["distributable"] is not False:
            raise ValueError("Development exports must be unaccepted and non-distributable")
        for export in dev["models"]:
            record = by_id[export["id"]]
            policy = record["compliance"]
            if (record["filename"] != export["filename"] or record["required"]
                    or record["artifact"] != {"bytes": 0, "sha256": ""}
                    or policy["approval"] != "development_only" or policy["commercialUse"] != "pending"
                    or policy["redistribution"] != "pending" or not has_identity(export["artifact"])):
                raise ValueError(f"Invalid development export or attempted override: {export['id']}")
            record["artifact"] = export["artifact"]
    return paths_cfg, by_id


def collect_artifacts(paths_cfg: dict[str, Any], manifest_by_id: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for section in ("pretrained", "custom"):
        for key, entry in paths_cfg.get(section, {}).items():
            filename = entry["filename"]
            manifest_id = entry.get("manifestId")
            m_rec = manifest_by_id.get(manifest_id)
            if manifest_id and (not m_rec or m_rec["filename"] != filename):
                raise ValueError(f"Unknown or mismatched manifestId for {filename}: {manifest_id}")
            extra = EXTRA_SPECS.get(filename, {})
            artifact = m_rec["artifact"] if m_rec else extra
            approval = m_rec["compliance"]["approval"] if m_rec else "unreviewed"
            url = extra.get("url") or (m_rec["source"]["url"] if m_rec else extra.get("upstream", ""))
            kind = "custom" if section == "custom" else extra.get("kind")
            if key == "body_parsing_lite_v3" and section == "custom" and "/resolve/" in url and url.endswith("/body_parsing_lite_v3.onnx"):
                kind = "direct"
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

            model_path = Path(entry["path"])
            sidecars = dict(artifact.get("externalData", {}))
            if data_rel := entry.get("dataPath"):
                data_name = Path(data_rel).name
                if Path(data_rel) != model_path.with_name(data_name):
                    raise ValueError(f"External weight path mismatch for {filename}: {data_rel}")
                if data_name not in sidecars:
                    sidecars[data_name] = EXTRA_SPECS.get(data_name, {}) if not m_rec else {}
            items.append({
                "key": key,
                "section": section,
                "category": entry["category"],
                "filename": filename,
                "relpath": model_path.as_posix(),
                "required": bool(entry.get("required", False)),
                "bytes": artifact.get("bytes"),
                "sha256": artifact.get("sha256"),
                "approval": approval,
                "local_only": bool(extra.get("local_only", False)) and not m_rec,
                "sidecars": sidecars,
                "url": url,
                "kind": kind,
            })

            for data_name, data in sidecars.items():
                if not valid_sibling(data_name, filename) or data.get("externalData"):
                    raise ValueError(f"Invalid external weight declaration for {filename}: {data_name}")
                data_rel = model_path.with_name(data_name).as_posix()
                d_extra = EXTRA_SPECS.get(data_name, {})
                items.append({
                    "key": f"{key}.data",
                    "parent": key,
                    "approval": approval,
                    "section": section,
                    "category": entry["category"],
                    "filename": data_name,
                    "relpath": data_rel,
                    "required": bool(entry.get("required", False)),
                    "bytes": data.get("bytes"),
                    "sha256": data.get("sha256"),
                    "url": d_extra.get("upstream", url),
                    "kind": d_extra.get("kind", "mirror_or_export"),
                })
    return items


def companion_conflict(item: dict[str, Any], models_dir: Path) -> str | None:
    target = models_dir / item["relpath"]
    companion = target.with_name(target.name + ".data")
    if "parent" in item or companion.name in item.get("sidecars", {}):
        return None
    try:
        companion.lstat()  # A dangling symlink is a conflict too.
    except FileNotFoundError:
        return None
    except OSError as error:
        return f"cannot check external weights: {error}"
    return f"unregistered external weights: {companion.name}"


def verify_item(item: dict[str, Any], models_dir: Path, fast: bool = False) -> tuple[bool, str]:
    if not has_identity(item) or not all(map(has_identity, item.get("sidecars", {}).values())):
        return False, "unknown or placeholder artifact (positive bytes and nonzero SHA-256 required)"
    if conflict := companion_conflict(item, models_dir):
        return False, conflict
    target = models_dir / item["relpath"]
    if not target.is_file():
        return False, "missing"
    actual_bytes = target.stat().st_size
    if actual_bytes != item["bytes"]:
        return False, f"size mismatch ({actual_bytes} != {item['bytes']})"
    status = f"{actual_bytes} bytes, SHA-256 unverified"
    if not fast:
        actual_sha = sha256_file(target)
        if actual_sha != item["sha256"].lower():
            return False, f"sha256 mismatch ({actual_sha} != {item['sha256']})"
        status = f"{actual_bytes} bytes sha256={actual_sha}"
    if "parent" not in item:
        try:
            verify_external_data(target, item.get("sidecars", {}))
        except (OSError, ValueError, RecursionError) as error:
            return False, f"ONNX external weights: {error}"
    return True, status


def download_url(url: str, dest: Path) -> None:
    if shutil.which("curl"):
        subprocess.run(
            ["curl", "--fail", "--location", "--retry", "3", "--progress-bar", "--output", str(dest), url],
            check=True,
        )
    else:
        with urllib.request.urlopen(url, timeout=60) as resp, dest.open("wb") as out:
            shutil.copyfileobj(resp, out, length=1024 * 1024)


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
    if (item["approval"] == "blocked" or not has_identity(item)
            or not all(map(has_identity, item.get("sidecars", {}).values()))):
        print(f"  [FAIL] {item['relpath']} blocked, unknown or placeholder artifact", file=sys.stderr)
        return False
    ok, status = verify_item(item, models_dir)
    if ok:
        print(f"  [SKIP] {item['relpath']} ({status})")
        return True

    if conflict := companion_conflict(item, models_dir):
        print(f"  [FAIL] {item['relpath']} {conflict}", file=sys.stderr)
        return False
    if item.get("local_only"):
        print(f"  [FAIL] {item['relpath']} local verification only; download disabled", file=sys.stderr)
        return False
    target = models_dir / item["relpath"]
    if mirror_base:
        url = f"{mirror_base.rstrip('/')}/{item['relpath']}"
    elif item["kind"] in {"direct", "dtmodel_bayer"}:
        url = item["url"]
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

    print(f"  [GET ] {item['relpath']} <- {url}")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".pm-download-") as td:
        staged = Path(td) / target.name
        if not mirror_base and item["kind"] == "dtmodel_bayer":
            archive = Path(td) / "rawdenoise-nind.dtmodel"
            download_url(url, archive)
            extract_dtmodel_bayer(archive, staged)
        else:
            download_url(url, staged)
        ok, status = verify_item({**item, "relpath": staged.name}, Path(td))
        if not ok:
            raise RuntimeError(f"Downloaded artifact failed verification for {item['relpath']}: {status}")
        if conflict := companion_conflict(item, models_dir):
            raise RuntimeError(f"Cannot install {item['relpath']}: {conflict}")
        staged.replace(target)
    ok, status = verify_item(item, models_dir)
    if not ok:
        raise RuntimeError(f"Installed artifact failed verification for {item['relpath']}: {status}")
    print(f"  [OK  ] {item['relpath']} ({status})")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify PixelMaster runtime models.")
    parser.add_argument("--models-dir", type=Path, default=None, help="Target models root directory (default from config/model-paths.json)")
    parser.add_argument("--group", nargs="*", default=[], help="Filter categories or sections (face, depth, inpaint, raw, face_parsing, body_parsing, face_warp, body_warp, pretrained, custom)")
    parser.add_argument("--models", nargs="*", default=[], help="Filter model keys or filenames")
    parser.add_argument("--required-only", action="store_true", help="Only process models marked required=true")
    parser.add_argument("--list", action="store_true", help="List configured model paths and exit")
    parser.add_argument("--verify", action="store_true", help="Verify existing model files against size + SHA-256 without downloading")
    parser.add_argument("--fast", action="store_true", help="With --verify, check sizes and ONNX references but skip SHA-256")
    parser.add_argument("--mirror-base-url", default=os.environ.get("PM_MODEL_MIRROR"), help="Optional HTTP mirror serving models/ relative hierarchy")
    args = parser.parse_args()

    if args.fast and not args.verify:
        parser.error("--fast requires --verify")
    if args.list and args.verify:
        parser.error("--list cannot be combined with --verify")
    try:
        paths_cfg, manifest_by_id = load_configs(local=args.verify or args.list)
        items = collect_artifacts(paths_cfg, manifest_by_id)
    except (KeyError, ValueError, OSError) as error:
        parser.error(f"Invalid model inventory: {error}")
    models_dir = (args.models_dir or (ROOT / paths_cfg["modelsDir"])).resolve()

    if args.required_only:
        items = [it for it in items if it["required"]]
    if args.group:
        groups = set(args.group)
        items = [it for it in items if it["category"] in groups or it["section"] in groups]
    if args.models:
        wanted = set(args.models)
        retired = wanted & {
            "body_parsing_convnext29", "body_parsing_convnext29.onnx", "body-parsing-convnext29",
            "body_parsing_v5", "body_parsing_v5_base.onnx", "body-parsing-v5-base",
        }
        if retired:
            parser.error(f"Retired body model {sorted(retired)}; use body_parsing_lite_v3 (no legacy redirect)")
        unknown = wanted - {name for it in items for name in (it["key"], it["filename"])}
        if unknown:
            parser.error(f"Unknown or excluded model(s): {sorted(unknown)}")
        selected = {it.get("parent", it["key"]) for it in items if it["key"] in wanted or it["filename"] in wanted}
        items = [it for it in items if it.get("parent", it["key"]) in selected]
    if not items:
        parser.error("No models selected")

    if args.list or args.verify:
        print("File integrity only. development_only = 未验收、不可分发. Packaging requires modelctl release-check.")
    if args.list:
        print(f"Models root: {models_dir}  ({len(items)} files)")
        for it in items:
            size_mib = f"{it['bytes'] / (1024 * 1024):.1f} MiB" if it["bytes"] else "unknown"
            req = "required" if it["required"] else "optional"
            print(f"  [{it['section']:<10} / {it['category']:<12}] {it['relpath']:<48} {size_mib:>10}  {req:<8}  {it['kind']}  {it['approval']}")
        return 0

    if args.verify:
        failures = 0
        for it in items:
            ok, msg = verify_item(it, models_dir, fast=args.fast)
            tag = ("SIZE" if args.fast else "PASS") if ok else "FAIL"
            print(f"  [{tag}] {it['relpath']:<48} {it['approval']} {msg}")
            if not ok:
                failures += 1
        return 1 if failures else 0

    for it in items:
        if conflict := companion_conflict(it, models_dir):
            parser.error(f"Cannot install {it['relpath']}: {conflict}")

    missing_manual = 0
    for it in items:
        if not fetch_item(it, models_dir, args.mirror_base_url):
            missing_manual += 1
    if missing_manual:
        print(f"\n{missing_manual} 个文件未安装，请用 --verify 检查本地文件及登记状态。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
