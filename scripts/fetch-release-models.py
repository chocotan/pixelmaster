#!/usr/bin/env python3
"""Download, stage, and SHA-256 verify all active PixelMaster AI models for a release bundle."""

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

# Retired retouch presets (none active).
RETIRED_RETOUCH = frozenset()

# Native 1:1 retouch models that ship without a legacy .onnx.export.json sidecar.
REPORTLESS_RETOUCH = frozenset(
    {
        "face_neutral_gray",
        "face_wrinkles",
        "lip_wrinkles",
        "face_deoil",
        "neck_wrinkles",
        "double_chin",
    }
)

# Custom entries marked developmentOnly that are actively required by desktop retouch presets.
ACTIVE_RETOUCH_CUSTOM = frozenset(
    {
        "eye_bag",
        "eye_aegyosal_seg",
        "jawline_front",
        "jawline_side",
        "jawline_side_hd",
        "hair_smooth_coarse",
        "hair_smooth_detail",
    }
)

# Runtime companion files required by retouch presets under models/retouch/.
# Each entry maps a staged retouch preset filename to (required_companions, optional_companions).
RETOUCH_COMPANIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "eye_bag.onnx": (
        ("eye_aegyosal_seg.onnx", "eye_bag.template.bin"),
        ("eye_aegyosal_seg.onnx.export.json",),
    ),
    "eye_dark_circles.onnx": (
        ("eye_dark_circles.template.bin",),
        (),
    ),
    "face_textured_smooth.onnx": (
        ("face_textured_smooth.template.json",),
        (),
    ),
    "face_deoil.onnx": (
        ("face_deoil.template.bin",),
        (),
    ),
    "neck_wrinkles_coarse.onnx": (
        ("neck_wrinkles_detail.onnx",),
        (),
    ),
    "double_chin_fold.onnx": (
        ("double_chin_shadow.onnx", "double_chin.template.bin"),
        (),
    ),
    "lip_wrinkles.onnx": (
        ("lip_wrinkles.template.bin",),
        (),
    ),
    "face_wrinkles.onnx": (
        ("face_wrinkles.template.bin",),
        (),
    ),
    "face_neutral_gray_flat.onnx": (
        ("face_neutral_gray_stereo.onnx", "face_neutral_gray.template.bin"),
        (),
    ),
    "jawline_front.onnx": (
        ("jawline_side.onnx", "jawline_side_hd.onnx", "jawline_enhance.template.bin"),
        (),
    ),
    "hair_smooth_coarse.onnx": (
        ("hair_smooth_detail.onnx",),
        (),
    ),
    "eyelid_generator.onnx": (
        ("eyelid_remover.onnx", "eyelid_gen.template.bin"),
        ("eyelid_remover.onnx.export.json",),
    ),
    "glasses_glare.onnx": (
        ("glasses_gate.onnx",),
        (),
    ),
}

# Runtime companion files required by custom models under models/custom/.
CUSTOM_COMPANIONS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "body_parser.onnx": (
        ("matting_refine.onnx", "person_role.onnx", "scene_pet_seg.onnx"),
        ("matting_refine.onnx.export.json",),
    ),
    "face_fluency_flow.onnx": (
        ("face_fluency_flow.template.bin",),
        (),
    ),
}

# Verified integrity pins for native 1:1 models and alignment templates staged under models/{custom,retouch}/.
COMPANION_PINS: dict[str, tuple[int, str]] = {
    "matting_refine.onnx": (12330392, "d4ce0ac32fc92f53cc9fa64a80972e4fce83de4f3d9aed6ee27955dd9995ce71"),
    "matting_refine.onnx.export.json": (13178, "beb7cbf1080184a67536b72b0b17e4e886e148a01825561026d62f2a8dff4f41"),
    "person_role.onnx": (3328315, "33cc7493acc572e41039f3f92af488bd65a211b55970d8483a936741e566690d"),
    "scene_pet_seg.onnx": (16002224, "6c28098de9a00a9fbb58ffcb4feeb9a1b2cb55b974552cb9efcfcd007d495f54"),
    "eyelid_gen.template.bin": (1552, "5d7b42206ba5c96a73c128b0bb3ed1030509d44bb224a4900695c45d6144e8ac"),
    "glasses_gate.onnx": (6109792, "d38472a7d1988a8deda08a50b815bf5889a823edd677384dceb0a12fb3d8d0db"),
    "face_fluency_flow.template.bin": (1552, "b35c16b1bc6a6555553f6c59e24796d38700f81054f235de8970c299bd4a7d49"),
    "lip_wrinkles.onnx": (24154392, "e7233d9b3ed827a47ccba17c565ca5423528e42e9fc8fa0664b88dd6adb010fc"),
    "lip_wrinkles.template.bin": (1552, "a70b1f67f9e89d48190644fe0b711c786e89fef56aa443caaba9b6ee371e978e"),
    "eye_dark_circles.template.bin": (1552, "a3e2cb86380cf5050eac56c0430296f97be033de3f00fbbc8f53d92ee386cd06"),
    "jawline_enhance.template.bin": (1552, "47dac2f50869a85a6ecea8431af81a3fe616bd4b32249f699b3a089d828ec2cc"),
    "neck_wrinkles_coarse.onnx": (10520270, "c50a315423b71b192ec021cf0ba2c2c77685cfd47c66ee629558aac67c8891c7"),
    "neck_wrinkles_detail.onnx": (269768, "b91a28d6b6ee6f798b7c9f2d75ad544e974d2fdb7b6deef6ff436e3f112e5ca9"),
    "eye_bag.template.bin": (1552, "1e1bca8e8b7c760e81ed76da4dec51173e0d43b3b264c4e79d21ddb02587919f"),
    "face_deoil.template.bin": (1136, "91425d08e72dcac1f6ca3e6f5436e88869583d920826358723ae9f98060dc5e9"),
    "face_deoil.onnx": (16941721, "45e0b1b47ab4638af2d2a6cab8dc6fb052e29f0a4276c224130846067e709c40"),
    "face_neutral_gray.template.bin": (1552, "c539587dc1aa28aae0441fa42db065b1a3885b1a41fae591242998e28bc339ce"),
    "face_neutral_gray_flat.onnx": (10507802, "91365ec72701708b44d1d64981ab05ae2c2797b3073296b9c985c4f07ae52ba3"),
    "face_neutral_gray_stereo.onnx": (10511209, "a964a03264a1ea3433f7b0792332de36c7e7dae22606bd070ee4b0759203121b"),
    "double_chin.template.bin": (1552, "47dac2f50869a85a6ecea8431af81a3fe616bd4b32249f699b3a089d828ec2cc"),
    "double_chin_fold.onnx": (10861018, "36a90182ba30b06c2b03f43871f80f3bf254dff45c3cb86683c741f4d476e8f2"),
    "double_chin_shadow.onnx": (13515453, "25bc0806818dac2896d97296a50d891557ffc3b54a354eb06d4621d19fdfbe56"),
    "face_textured_smooth.template.json": (9000, "f4cbda0b91ae015d096c6cbf27e1151010e0649f703c4638b4d5ff151dec19c3"),
    "face_wrinkles.onnx": (18981583, "be0686b2ef3ab11b055836f704b0849b3977613587173cfefaf49eb5d57593f3"),
    "face_wrinkles.template.bin": (1552, "a3e2cb86380cf5050eac56c0430296f97be033de3f00fbbc8f53d92ee386cd06"),
}


def _unique_object(pairs: list[tuple]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate release JSON key: {key}")
        result[key] = value
    return result


def _read_json(path: Path) -> dict:
    def invalid_number(token):
        raise ValueError(f"Invalid release JSON number: {token}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=_unique_object,
        parse_constant=invalid_number,
    )


def _manifest_artifacts(manifest_path: Path) -> dict[str, set[tuple[int, str]]]:
    """Collect byte-size and SHA-256 pins across model-manifest.json, local-retouch.json, and companions."""
    manifest = _read_json(manifest_path)
    out: dict[str, set[tuple[int, str]]] = {}

    def pin(name: str, artifact: dict) -> None:
        if artifact.get("bytes") and artifact.get("sha256"):
            out.setdefault(name, set()).add((int(artifact["bytes"]), str(artifact["sha256"]).lower()))

    models = list(manifest.get("models", []))
    for variants in manifest.get("analysisVersions", {}).values():
        models.extend(variants)
    for release in manifest.get("retouchReleases", {}).values():
        models.append(release["model"])
        pin(release["reportFilename"], release["report"])
    for model in models:
        pin(model["filename"], model["artifact"])
        for name, artifact in model["artifact"].get("externalData", {}).items():
            pin(name, artifact)

    local_retouch_path = manifest_path.with_name("local-retouch.json")
    if local_retouch_path.is_file():
        local_pins = _read_json(local_retouch_path).get("pins", {})
        paths = _read_json(manifest_path.with_name("model-paths.json")).get("retouchModels", {})
        for preset, entry in local_pins.items():
            model_name = Path(paths[preset]["model"]).name if preset in paths else f"{preset}.onnx"
            report_name = Path(paths[preset]["report"]).name if preset in paths else f"{preset}.onnx.export.json"
            pin(model_name, entry["model"])
            pin(report_name, entry["report"])

    for name, (size, sha) in COMPANION_PINS.items():
        out.setdefault(name, set()).add((size, sha.lower()))
    return out


def active_model_mappings(config_path: Path) -> list[tuple[str, str]]:
    """Return sorted (hf_repo_path, bundle_relative_path) pairs from config/model-paths.json."""
    cfg = _read_json(config_path)
    pairs: dict[str, str] = {}

    for section in ("pretrained", "custom"):
        for key, entry in cfg.get(section, {}).items():
            if entry.get("enabled") is False:
                continue
            if entry.get("developmentOnly") and key not in ACTIVE_RETOUCH_CUSTOM:
                continue
            raw = entry["path"].replace("\\", "/")
            bundle_rel = posixpath.normpath(posixpath.join("models", raw))
            if bundle_rel.startswith(".."):
                raise ValueError(f"Escaping model path in config/model-paths.json: {raw}")
            pairs[bundle_rel] = bundle_rel

    for preset, entry in cfg.get("retouchModels", {}).items():
        if preset in RETIRED_RETOUCH or entry.get("developmentOnly"):
            continue
        fields = ("model",) if preset in REPORTLESS_RETOUCH else ("model", "report")
        for field in fields:
            rel = entry[field].replace("\\", "/")
            if not rel.startswith("retouch/") or ".." in Path(rel).parts:
                raise ValueError(f"Unexpected retouch path in config/model-paths.json: {rel}")
            bundle_rel = f"models/{rel}"
            pairs[bundle_rel] = bundle_rel

    return sorted((hf_rel, bundle_rel) for bundle_rel, hf_rel in pairs.items())


def _retouch_source_candidates(source_root: Path, filename: str) -> list[Path]:
    return [
        source_root / "models/retouch" / filename,
        source_root / "ml/exports/retouch" / filename,
    ]


def _resolve_model_source(source_root: Path, hf_rel: str, bundle_rel: str) -> Path | None:
    candidates: list[Path] = []
    if bundle_rel.startswith("models/retouch/"):
        candidates.extend(_retouch_source_candidates(source_root, Path(bundle_rel).name))
    else:
        candidates.append(source_root / bundle_rel)
        if hf_rel != bundle_rel:
            candidates.append(source_root / hf_rel)
        if bundle_rel == "models/custom/body_condition.onnx":
            candidates.append(source_root / "ml/exports/body_condition/body_condition.onnx")
    for candidate in candidates:
        if not candidate.is_symlink() and candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def _companion_plan(staged_bundle_files: set[str]) -> tuple[list[str], list[str]]:
    """Return (required_bundle_rels, optional_bundle_rels) for staged retouch & custom models."""
    required: set[str] = set()
    optional: set[str] = set()
    present_retouch = {
        Path(rel).name for rel in staged_bundle_files if rel.startswith("models/retouch/")
    }
    for parent_name in sorted(present_retouch):
        req_names, opt_names = RETOUCH_COMPANIONS.get(parent_name, ((), ()))
        for name in req_names:
            bundle_rel = f"models/retouch/{name}"
            if bundle_rel not in staged_bundle_files:
                required.add(bundle_rel)
        for name in opt_names:
            bundle_rel = f"models/retouch/{name}"
            if bundle_rel not in staged_bundle_files and bundle_rel not in required:
                optional.add(bundle_rel)
    present_custom = {
        Path(rel).name for rel in staged_bundle_files if rel.startswith("models/custom/")
    }
    for parent_name in sorted(present_custom):
        req_names, opt_names = CUSTOM_COMPANIONS.get(parent_name, ((), ()))
        for name in req_names:
            bundle_rel = f"models/custom/{name}"
            if bundle_rel not in staged_bundle_files:
                required.add(bundle_rel)
        for name in opt_names:
            bundle_rel = f"models/custom/{name}"
            if bundle_rel not in staged_bundle_files and bundle_rel not in required:
                optional.add(bundle_rel)
    return sorted(required), sorted(optional)


def _verify_staged_file(path: Path, expected: dict[str, set[tuple[int, str]]]) -> None:
    pins = expected.get(path.name)
    if not pins:
        raise ValueError(f"Unpinned release model file (add SHA-256 pin): {path.name}")
    actual_bytes = path.stat().st_size
    if not any(size == actual_bytes for size, _ in pins):
        raise ValueError(f"Model size mismatch for {path.name}: got {actual_bytes} bytes")
    with path.open("rb") as fh:
        actual_sha = hashlib.file_digest(fh, "sha256").hexdigest().lower()
    if (actual_bytes, actual_sha) not in pins:
        raise ValueError(f"Model SHA-256 mismatch for {path.name}: got {actual_sha}")


def audit_staged_bundle(
    out_dir: Path,
    expected_artifacts: dict[str, set[tuple[int, str]]] | None = None,
) -> None:
    """Verify every staged retouch model has all required companion models and templates."""
    retouch_dir = out_dir / "models/retouch"
    if not retouch_dir.is_dir():
        return
    if expected_artifacts is None:
        expected_artifacts = _manifest_artifacts(ROOT / "config/model-manifest.json")
    present = {p.name for p in retouch_dir.iterdir() if p.is_file() and not p.is_symlink()}
    missing: list[str] = []
    for parent_name in sorted(present):
        req_names, _ = RETOUCH_COMPANIONS.get(parent_name, ((), ()))
        for comp in req_names:
            comp_path = retouch_dir / comp
            if comp not in present or comp_path.stat().st_size == 0:
                missing.append(f"models/retouch/{comp} (required by {parent_name})")
                continue
            if comp in expected_artifacts:
                _verify_staged_file(comp_path, expected_artifacts)
    if missing:
        raise ValueError(
            "Staged bundle is missing required retouch companion files:\n  - "
            + "\n  - ".join(missing)
        )
    custom_dir = out_dir / "models/custom"
    if custom_dir.is_dir():
        present_custom = {p.name for p in custom_dir.iterdir() if p.is_file() and not p.is_symlink()}
        missing_custom: list[str] = []
        for parent_name in sorted(present_custom):
            req_names, _ = CUSTOM_COMPANIONS.get(parent_name, ((), ()))
            for comp in req_names:
                comp_path = custom_dir / comp
                if comp not in present_custom or comp_path.stat().st_size == 0:
                    missing_custom.append(f"models/custom/{comp} (required by {parent_name})")
                    continue
                if comp in expected_artifacts:
                    _verify_staged_file(comp_path, expected_artifacts)
        if missing_custom:
            raise ValueError(
                "Staged bundle is missing required custom companion files:\n  - "
                + "\n  - ".join(missing_custom)
            )


def check_local_reports(source: Path) -> None:
    """Pre-flight check that local retouch model source directory exists."""
    if not (source / "models/retouch").is_dir() and not (source / "ml/exports/retouch").is_dir():
        raise FileNotFoundError(f"Missing retouch model directory under {source}")


def stage_release_models(
    out_dir: Path,
    repo_id: str = DEFAULT_MODEL_REPO,
    local_source: Path | None = None,
    config_path: Path = ROOT / "config/model-paths.json",
    dry_run: bool = False,
) -> list[str]:
    expected_artifacts = _manifest_artifacts(config_path.with_name("model-manifest.json"))
    mappings = active_model_mappings(config_path)
    primary_bundles = {bundle_rel for _, bundle_rel in mappings}
    req_companions, opt_companions = _companion_plan(primary_bundles)

    if dry_run:
        all_bundles = sorted(primary_bundles | set(req_companions) | set(opt_companions))
        unpinned = [b for b in all_bundles if Path(b).name not in expected_artifacts]
        print(
            f"[models] Dry-run inventory: {len(primary_bundles)} primary + "
            f"{len(req_companions)} required companions + {len(opt_companions)} optional companions "
            f"= {len(all_bundles)} files",
            flush=True,
        )
        if unpinned:
            raise ValueError(f"Unpinned files in release inventory: {unpinned}")
        return all_bundles

    out_dir = out_dir.resolve()
    if os.path.lexists(out_dir / "models"):
        raise ValueError(f"Release staging requires a fresh directory: {out_dir / 'models'}")
    out_dir.mkdir(parents=True, exist_ok=True)

    hf_patterns: list[str] = []
    for hf_rel, bundle_rel in mappings:
        hf_patterns.append(hf_rel)
        if bundle_rel != hf_rel:
            hf_patterns.append(bundle_rel)
        if bundle_rel == "models/custom/body_condition.onnx":
            hf_patterns.append("ml/exports/body_condition/body_condition.onnx")
    for bundle_rel in (*req_companions, *opt_companions):
        name = Path(bundle_rel).name
        if bundle_rel.startswith("models/retouch/"):
            hf_patterns.append(f"ml/exports/retouch/{name}")
            hf_patterns.append(f"models/retouch/{name}")
        else:
            hf_patterns.append(bundle_rel)
    hf_patterns = sorted(set(hf_patterns))

    def stage_from(source_root: Path, *, move_files: bool) -> list[str]:
        staged: list[str] = []
        total_bytes = 0

        def install(src: Path, bundle_rel: str) -> None:
            nonlocal total_bytes
            dst = out_dir / bundle_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if move_files:
                shutil.move(str(src), str(dst))
            else:
                shutil.copy2(src, dst, follow_symlinks=True)
            _verify_staged_file(dst, expected_artifacts)
            total_bytes += dst.stat().st_size
            staged.append(bundle_rel)

        for hf_rel, bundle_rel in mappings:
            src = _resolve_model_source(source_root, hf_rel, bundle_rel)
            if src is None:
                raise FileNotFoundError(
                    f"Missing or empty required model file {bundle_rel} (hf={hf_rel}, root={source_root})"
                )
            install(src, bundle_rel)

        for bundle_rel in req_companions:
            name = Path(bundle_rel).name
            hf_rel = f"ml/exports/retouch/{name}" if bundle_rel.startswith("models/retouch/") else bundle_rel
            src = _resolve_model_source(source_root, hf_rel, bundle_rel)
            if src is None:
                raise FileNotFoundError(
                    f"Missing required companion file {bundle_rel} (searched under {source_root})"
                )
            install(src, bundle_rel)

        for bundle_rel in opt_companions:
            name = Path(bundle_rel).name
            hf_rel = f"ml/exports/retouch/{name}" if bundle_rel.startswith("models/retouch/") else bundle_rel
            src = _resolve_model_source(source_root, hf_rel, bundle_rel)
            if src is not None:
                install(src, bundle_rel)

        audit_staged_bundle(out_dir, expected_artifacts)
        print(
            f"[models] Staged & SHA-256 verified {len(staged)} files "
            f"({total_bytes / 1048576:.1f} MiB) into {out_dir}",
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
            f"[models] Downloading {len(primary_bundles) + len(req_companions)} required model files from {repo_id} ...",
            flush=True,
        )
        snapshot_download(
            repo_id=repo_id,
            local_dir=str(download_root),
            allow_patterns=hf_patterns,
            token=os.environ.get("HF_TOKEN") or None,
        )
        return stage_from(download_root, move_files=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", help="Release staging root directory")
    ap.add_argument("--dry-run", action="store_true", help="Validate inventory & SHA-256 pins without copying")
    ap.add_argument(
        "--audit-bundle",
        type=Path,
        default=None,
        help="Audit an existing staged/extracted bundle root for missing retouch companion files",
    )
    ap.add_argument("--repo", default=os.environ.get("HF_MODEL_REPO", DEFAULT_MODEL_REPO))
    ap.add_argument(
        "--local-source",
        type=Path,
        default=None,
        help="Optional local repo root containing models/ and ml/exports/ for offline staging",
    )
    args = ap.parse_args()
    if args.audit_bundle is not None:
        audit_staged_bundle(args.audit_bundle.resolve())
        print(f"[models] Companion audit passed for {args.audit_bundle}")
        return 0
    if args.dry_run:
        stage_release_models(Path(args.out or "."), repo_id=args.repo, dry_run=True)
        return 0
    if not args.out:
        ap.error("--out is required unless --dry-run or --audit-bundle is specified")
    stage_release_models(Path(args.out), repo_id=args.repo, local_source=args.local_source)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
