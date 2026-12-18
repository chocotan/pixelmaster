#!/usr/bin/env python3
"""Download and stage all active PixelMaster AI models from Hugging Face into a release bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import posixpath
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_REPO = "chocotan2026/pixelmaster"


def _manifest_artifacts(manifest_path: Path) -> dict[str, tuple[int, str]]:
    """Map model filename -> (expected_bytes, expected_sha256) from config/model-manifest.json."""
    if not manifest_path.is_file():
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out: dict[str, tuple[int, str]] = {}
    for entry in manifest.get("models", []):
        art = entry.get("artifact") or {}
        if entry.get("filename") and art.get("bytes") and art.get("sha256"):
            out[entry["filename"]] = (int(art["bytes"]), str(art["sha256"]).lower())
    for variants in manifest.get("analysisVersions", {}).values():
        for entry in variants:
            art = entry.get("artifact") or {}
            if entry.get("filename") and art.get("bytes") and art.get("sha256"):
                out[entry["filename"]] = (int(art["bytes"]), str(art["sha256"]).lower())
    return out


def _verify_staged_file(path: Path, expected: dict[str, tuple[int, str]]) -> None:
    spec = expected.get(path.name)
    if spec is None:
        return
    exp_bytes, exp_sha = spec
    actual_bytes = path.stat().st_size
    if actual_bytes != exp_bytes:
        raise ValueError(
            f"Model size mismatch for {path.name}: got {actual_bytes} bytes, expected {exp_bytes}"
        )
    with path.open("rb") as fh:
        actual_sha = hashlib.file_digest(fh, "sha256").hexdigest().lower()
    if actual_sha != exp_sha:
        raise ValueError(
            f"Model SHA-256 mismatch for {path.name}: got {actual_sha}, expected {exp_sha}"
        )


def active_model_mappings(config_path: Path) -> list[tuple[str, str]]:
    """Return sorted (hf_repo_path, bundle_relative_path) pairs from config/model-paths.json."""
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    pairs: dict[str, str] = {}

    for section in ("pretrained", "custom"):
        for entry in cfg.get(section, {}).values():
            if entry.get("developmentOnly") or entry.get("enabled") is False:
                continue
            raw = entry["path"].replace("\\", "/")
            hf_rel = posixpath.normpath(posixpath.join("models", raw))
            if hf_rel.startswith(".."):
                raise ValueError(f"Escaping model path in config/model-paths.json: {raw}")
            # Keep models/... under models/... and ml/exports/body_condition_v1/... at its exact sibling path.
            pairs[hf_rel] = hf_rel

    for entry in cfg.get("retouchModels", {}).values():
        if entry.get("developmentOnly"):
            continue
        for field in ("model", "report"):
            rel = entry[field].replace("\\", "/")
            if not rel.startswith("retouch/") or ".." in Path(rel).parts:
                raise ValueError(f"Unexpected retouch path in config/model-paths.json: {rel}")
            hf_rel = f"ml/exports/{rel}"
            # Stage retouch models neatly under models/retouch/ inside the bundled release.
            bundle_rel = f"models/{rel}"
            pairs[hf_rel] = bundle_rel

    return sorted(pairs.items())


def stage_release_models(
    out_dir: Path,
    repo_id: str = DEFAULT_MODEL_REPO,
    local_source: Path | None = None,
    config_path: Path = ROOT / "config/model-paths.json",
) -> list[str]:
    mappings = active_model_mappings(config_path)
    expected_artifacts = _manifest_artifacts(config_path.with_name("model-manifest.json"))
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_files = [src for src, _ in mappings]

    def stage_from(source_root: Path, *, move_files: bool) -> list[str]:
        staged: list[str] = []
        total_bytes = 0
        for hf_rel, bundle_rel in mappings:
            src = source_root / hf_rel
            if not src.is_file() or src.stat().st_size == 0:
                raise FileNotFoundError(
                    f"Missing or empty required model file {hf_rel} (searched under {source_root})"
                )
            dst = out_dir / bundle_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if move_files:
                shutil.move(str(src), str(dst))
            else:
                shutil.copy2(src, dst, follow_symlinks=True)
            _verify_staged_file(dst, expected_artifacts)
            total_bytes += dst.stat().st_size
            staged.append(bundle_rel)
        print(
            f"[models] Staged {len(staged)} files ({total_bytes / 1048576:.1f} MiB) into {out_dir}",
            flush=True,
        )
        return staged

    if local_source is not None:
        return stage_from(local_source.resolve(), move_files=False)

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            'huggingface_hub>=0.26 is required to download models. Install with: '
            'python -m pip install "huggingface_hub>=0.26"'
        ) from exc

    with tempfile.TemporaryDirectory(prefix="pm-hf-models-", dir=out_dir.parent) as tmp:
        download_root = Path(tmp)
        print(
            f"[models] Downloading {len(hf_files)} active model files from {repo_id} ...",
            flush=True,
        )
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(download_root),
            allow_patterns=hf_files,
            token=os.environ.get("HF_TOKEN") or None,
        )
        return stage_from(download_root, move_files=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True, help="Release staging root directory")
    ap.add_argument("--repo", default=os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO))
    ap.add_argument(
        "--local-source",
        type=Path,
        default=None,
        help="Optional local repo root containing models/ and ml/exports/ for offline staging",
    )
    args = ap.parse_args()
    stage_release_models(Path(args.out), repo_id=args.repo, local_source=args.local_source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
