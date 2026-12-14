#!/usr/bin/env python3
"""Shared version-sync and optional model-bundling helper for PixelMaster release scripts."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
from pathlib import Path

SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+([-.][0-9A-Za-z.]+)?$")
DEFAULT_MODEL_REPO = "chocotan2026/pixelmaster"

MODEL_ALLOW_PATTERNS = [
    "models/custom/*.onnx",
    "models/pretrained/face/scrfd_2.5g_bnkps.onnx",
    "models/pretrained/face/landmark_2d106.onnx",
    "models/pretrained/face/yolov8n_pose.onnx",
    "models/pretrained/raw/rawnind_bayer.onnx",
    "models/pretrained/inpaint/lama_fp32_512.onnx",
    "models/pretrained/inpaint/sam2_hiera_tiny_encoder.onnx",
    "models/pretrained/inpaint/sam2_hiera_tiny_decoder.onnx",
    "models/pretrained/depth/depth_anything_v2_small.onnx",
    "ml/exports/body_condition_v1/*.onnx",
    "ml/exports/retouch/*.onnx",
    "ml/exports/retouch/*.onnx.export.json",
]

# Retired models must never be pulled or shipped into release bundles.
MODEL_IGNORE_PATTERNS = [
    "models/custom/body_parsing_convnext29.onnx",
    "models/custom/body_parsing_v5_base.onnx",
    "models/custom/hand_slim_flow.onnx",
    "models/custom/teeth_align_flow.onnx",
    "ml/exports/retouch/body_hlsmooth.onnx",
    "ml/exports/retouch/body_hlsmooth.onnx.export.json",
    "ml/exports/retouch/wrinkles_v2.onnx",
]

MODEL_EXTRA_RESOURCES = [
    {"from": "../models", "to": "models", "filter": ["**/*.onnx"]},
    {
        "from": "../ml/exports/body_condition_v1",
        "to": "ml/exports/body_condition_v1",
        "filter": ["*.onnx"],
    },
    {
        "from": "../ml/exports/retouch",
        "to": "ml/exports/retouch",
        "filter": ["*.onnx", "*.onnx.export.json"],
    },
]


def manifest_paths(repo_root: Path) -> list[Path]:
    return [
        repo_root / "package.json",
        repo_root / "electron" / "package.json",
    ]


def backup_manifests(repo_root: Path, backup_dir: Path) -> None:
    backup_dir.mkdir(parents=True, exist_ok=True)
    for src in manifest_paths(repo_root):
        rel = src.relative_to(repo_root)
        dst = backup_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)


def restore_manifests(repo_root: Path, backup_dir: Path) -> None:
    for dst in manifest_paths(repo_root):
        rel = dst.relative_to(repo_root)
        src = backup_dir / rel
        if src.is_file():
            shutil.copyfile(src, dst)


def normalize_semver(raw_tag: str) -> str | None:
    candidate = raw_tag.strip()
    if candidate.startswith("v"):
        candidate = candidate[1:]
    if not SEMVER_RE.match(candidate):
        return None
    return candidate


def sync_version(repo_root: Path, raw_tag: str, require_valid: bool) -> str:
    if raw_tag.strip():
        version = normalize_semver(raw_tag)
        if version is None:
            if require_valid:
                raise SystemExit(
                    f"Publishing requires a valid semver tag such as v0.1.3 (got {raw_tag!r})"
                )
        else:
            for path in manifest_paths(repo_root):
                pkg = json.loads(path.read_text(encoding="utf-8"))
                if pkg.get("version") != version:
                    pkg["version"] = version
                    path.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")

    electron_pkg = json.loads(
        (repo_root / "electron" / "package.json").read_text(encoding="utf-8")
    )
    resolved = electron_pkg.get("version", "")
    if not resolved:
        raise SystemExit("electron/package.json is missing version")
    return str(resolved)


def download_models(repo_root: Path, repo_id: str, token: str | None) -> None:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            'huggingface_hub>=0.26 is required to bundle models. Install with: '
            'python -m pip install "huggingface_hub>=0.26"'
        ) from exc

    print(
        f"[prepare_release_bundle] Downloading active AI models from {repo_id}",
        file=sys.stderr,
    )
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(repo_root),
        allow_patterns=MODEL_ALLOW_PATTERNS,
        ignore_patterns=MODEL_IGNORE_PATTERNS,
        token=token or None,
    )


def update_electron_extra_resources(repo_root: Path) -> None:
    pkg_path = repo_root / "electron" / "package.json"
    pkg = json.loads(pkg_path.read_text(encoding="utf-8"))
    build_cfg = pkg.setdefault("build", {})
    extras = build_cfg.setdefault("extraResources", [])

    by_to: dict[str, dict[str, object]] = {
        entry["to"]: entry
        for entry in extras
        if isinstance(entry, dict) and isinstance(entry.get("to"), str)
    }
    for entry in MODEL_EXTRA_RESOURCES:
        target = entry["to"]
        if target in by_to:
            by_to[target].update(entry)
        else:
            extras.append(dict(entry))

    pkg_path.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sync release version and optionally download/bundle AI models."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Repository root directory",
    )
    parser.add_argument("--backup-dir", type=Path, default=None, help="Backup package manifests to dir")
    parser.add_argument("--restore-dir", type=Path, default=None, help="Restore package manifests from dir")
    parser.add_argument("--sync-version", default="", help="Tag/version override (e.g. v0.1.3)")
    parser.add_argument(
        "--require-valid-version",
        action="store_true",
        help="Fail if --sync-version is provided and not valid semver (or empty)",
    )
    parser.add_argument(
        "--bundle-models",
        action="store_true",
        help="Download active AI models from Hugging Face and add electron extraResources",
    )
    parser.add_argument(
        "--model-repo",
        default=os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO),
        help="Hugging Face model repository ID",
    )
    parser.add_argument(
        "--github-env",
        type=Path,
        default=None,
        help="Optional GITHUB_ENV path to append RELEASE_VERSION=<version>",
    )
    parser.add_argument(
        "--print-version",
        action="store_true",
        help="Print resolved release version to stdout",
    )
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()

    if args.restore_dir:
        restore_manifests(repo_root, args.restore_dir.resolve())
        return 0

    if args.backup_dir:
        backup_manifests(repo_root, args.backup_dir.resolve())

    if args.require_valid_version and not args.sync_version.strip():
        raise SystemExit("--require-valid-version requires a non-empty --sync-version")

    version = sync_version(repo_root, args.sync_version, args.require_valid_version)

    if args.bundle_models:
        download_models(repo_root, args.model_repo, os.environ.get("HF_TOKEN"))
        update_electron_extra_resources(repo_root)

    if args.github_env:
        with args.github_env.open("a", encoding="utf-8") as fh:
            fh.write(f"RELEASE_VERSION={version}\n")

    if args.print_version:
        print(version)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
