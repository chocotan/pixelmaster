#!/usr/bin/env python3
"""Shared version-sync and optional model-bundling helper for PixelMaster release scripts."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from onnx_external_data import verify_release_model
except ModuleNotFoundError:
    from scripts.onnx_external_data import verify_release_model

SEMVER_RE = re.compile(r"^[0-9]+\.[0-9]+\.[0-9]+([-.][0-9A-Za-z.]+)?$")
DEFAULT_MODEL_REPO = "chocotan2026/pixelmaster"

MODEL_ROOTS = ("models", "ml/exports/body_condition_v1", "ml/exports/retouch")
# Refuse stale model resources even on a subsequent model-free build.
BASE_RESOURCES = [
    {"from": "native", "to": "native", "filter": ["*.node", "*.so*", "*.dylib", "*.dll", "LibRaw-*.txt"]},
    {"from": "../config", "to": "config", "filter": ["model-paths.json", "model-manifest.json"]},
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


def release_files(repo_root: Path, stage: Path, command: str) -> list[str]:
    # Build from this checkout so the embedded approvals and paths cannot be stale.
    result = subprocess.run(
        ["cargo", "run", "--locked", "--quiet",
         "--manifest-path", "rust/Cargo.toml", "-p", "pm-ai", "--bin", "modelctl", "--",
         command, "--dir", str(stage / "models"), "--print-files"],
        cwd=repo_root, stdout=subprocess.PIPE,
    )
    if result.returncode:
        raise SystemExit(result.returncode)
    files = []
    for raw in json.loads(result.stdout):
        # modelctl uses models/../ml/exports for the two sibling resource roots.
        name = Path(os.path.normpath(raw)).relative_to(stage).as_posix()
        if (not any(name.startswith(root + "/") for root in MODEL_ROOTS)
                or not re.fullmatch(r"[A-Za-z0-9_./-]+", name) or ".." in Path(name).parts):
            raise SystemExit(f"Unsafe release path: {raw}")
        files.append(name)
    if not files or len(set(name.lower() for name in files)) != len(files):
        raise SystemExit("Empty or ambiguous release file list")
    return sorted(files)


def download_models(destination: Path, repo_id: str, files: list[str]) -> None:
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
        local_dir=str(destination),
        allow_patterns=files,
        token=os.environ.get("HF_TOKEN") or None,
    )


def stage_models(repo_root: Path, parent: Path, repo_id: str, source: Path | None) -> list[dict]:
    if "PM_MODEL_PATHS_CONFIG" in os.environ:
        raise SystemExit("Release builds cannot override PM_MODEL_PATHS_CONFIG")
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix="release-models-", dir=parent))
    (stage / "models").mkdir()
    try:
        files = release_files(repo_root, stage, "release-policy")
        with tempfile.TemporaryDirectory(prefix="model-download-", dir=parent) as tmp:
            if source is None:
                source = Path(tmp)
                download_models(source, repo_id, files)
            for name in files:
                src, dst = source / name, stage / name
                if src.resolve(strict=True) != src or not src.is_file():
                    raise SystemExit(f"Release source must be a regular file without links: {src}")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)

        verified = release_files(repo_root, stage, "release-check")
        actual = sorted(p.relative_to(stage).as_posix() for p in stage.rglob("*")
                        if p.is_symlink() or not p.is_dir())
        if verified != files or actual != verified:
            raise SystemExit("Approved, staged and verified model files differ")
        manifest = json.loads((repo_root / "config/model-manifest.json").read_bytes())
        base = {m["filename"]: m["artifact"] for m in manifest["models"]}
        retouch = {r["model"]["filename"]: r["model"]["artifact"]
                   for r in manifest["retouchReleases"].values()}
        for name in verified:
            if name.endswith(".onnx"):
                artifacts = retouch if name.startswith("ml/exports/retouch/") else base
                verify_release_model(stage / name, artifacts[Path(name).name].get("externalData", {}))
        resources = []
        for root in MODEL_ROOTS:
            names = [name[len(root) + 1:] for name in verified if name.startswith(root + "/")]
            if names:
                rel = os.path.relpath(stage / root, repo_root / "electron")
                resources.append({"from": Path(rel).as_posix(), "to": root, "filter": names})
        return resources
    except BaseException:
        shutil.rmtree(stage)
        raise


def clean_package(path: Path) -> dict:
    pkg = json.loads(path.read_bytes())
    build = pkg.get("build", {})
    if build.get("extraResources") != BASE_RESOURCES or build.get("extraFiles") or any(
        build.get(platform, {}).get(key) for platform in ("win", "linux", "mac")
        for key in ("extraResources", "extraFiles")
    ):
        raise SystemExit("Unexpected Electron resources. Restore the clean package manifest before packaging.")
    return pkg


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
        help="Stage and verify only approved models for Electron",
    )
    parser.add_argument("--model-source", type=Path, help="Offline source tree instead of Hugging Face")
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

    if args.model_source and not args.bundle_models:
        parser.error("--model-source requires --bundle-models")
    if args.require_valid_version and not normalize_semver(args.sync_version):
        parser.error("--require-valid-version requires a valid --sync-version")

    pkg_path = repo_root / "electron" / "package.json"
    if args.bundle_models or args.backup_dir or args.github_env or args.sync_version:
        clean_package(pkg_path)

    if args.bundle_models:
        parent = args.backup_dir.resolve() if args.backup_dir else repo_root / "ml/build"
        source = args.model_source.resolve(strict=True) if args.model_source else None
        resources = stage_models(repo_root, parent, args.model_repo, source)
    if args.backup_dir:
        backup_manifests(repo_root, args.backup_dir.resolve())
    version = sync_version(repo_root, args.sync_version, args.require_valid_version)
    if args.bundle_models:
        pkg = clean_package(pkg_path)
        pkg["build"]["extraResources"].extend(resources)
        pkg_path.write_text(json.dumps(pkg, indent=2) + "\n", encoding="utf-8")

    if args.github_env:
        with args.github_env.open("a", encoding="utf-8") as fh:
            fh.write(f"RELEASE_VERSION={version}\n")

    if args.print_version:
        print(version)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
