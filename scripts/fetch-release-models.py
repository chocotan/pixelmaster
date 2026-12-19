#!/usr/bin/env python3
"""Stage and verify the reviewed PixelMaster model inventory for a release bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_REPO = "chocotan2026/pixelmaster"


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

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_object,
                      parse_constant=invalid_number)


def _manifest_artifacts(manifest_path: Path) -> dict[str, set[tuple[int, str]]]:
    """Collect approved pins; modelctl selects the exact active analysis revision."""
    manifest = _read_json(manifest_path)
    paths = _read_json(manifest_path.with_name("model-paths.json"))
    out: dict[str, set[tuple[int, str]]] = {}

    def pin(name: str, artifact: dict) -> None:
        out.setdefault(name, set()).add((artifact["bytes"], artifact["sha256"].lower()))

    def approved(model: dict) -> bool:
        policy = model["compliance"]
        return (policy["approval"] == "approved" and policy["commercialUse"] == "allowed"
                and policy["redistribution"] == "allowed")

    models = list(manifest["models"])
    for variants in manifest.get("analysisVersions", {}).values():
        models.extend(variants)
    for preset, release in manifest["retouchReleases"].items():
        entry = paths["retouchModels"][preset]
        model = release["model"]
        if (not approved(model) or entry.get("developmentOnly") or entry.get("enabled") is False
                or model["id"] != preset or model["filename"] != f"{preset}.onnx"
                or release["reportFilename"] != f"{preset}.onnx.export.json"
                or entry["model"] != f"retouch/{preset}.onnx"
                or entry["report"] != f"retouch/{preset}.onnx.export.json"):
            raise ValueError(f"Invalid release retouch mapping: {preset}")
        models.append(model)
        pin(release["reportFilename"], release["report"])
    for model in models:
        if not approved(model):
            continue
        pin(model["filename"], model["artifact"])
        for name, artifact in model["artifact"].get("externalData", {}).items():
            pin(name, artifact)
    return out


def _verify_staged_file(path: Path, expected: dict[str, set[tuple[int, str]]]) -> None:
    pins = expected.get(path.name)
    if not pins:
        raise ValueError(f"Unknown or unapproved release file: {path.name}")
    actual_bytes = path.stat().st_size
    if not any(size == actual_bytes for size, _ in pins):
        raise ValueError(f"Model size mismatch for {path.name}: got {actual_bytes} bytes")
    with path.open("rb") as fh:
        actual_sha = hashlib.file_digest(fh, "sha256").hexdigest().lower()
    if (actual_bytes, actual_sha) not in pins:
        raise ValueError(f"Model SHA-256 mismatch for {path.name}: got {actual_sha}")


def check_local_reports(source: Path) -> None:
    """Diagnose all non-passing reports before an offline build or large copy."""
    _check_reports(source / "ml/exports/retouch")


def _check_reports(directory: Path) -> None:
    releases = _read_json(ROOT / "config/model-manifest.json")["retouchReleases"]
    failures = []
    for preset, release in releases.items():
        name = release["reportFilename"]
        if Path(name).name != name or name != f"{preset}.onnx.export.json":
            raise ValueError(f"Invalid release report filename: {name}")
        path = directory / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or linked release report: {path}")
        report = _read_json(path)
        if report.get("eval_passed") is not True or report.get("status") != "passed":
            verdict = json.dumps(report["eval_passed"]) if "eval_passed" in report else "missing"
            failures.append(f"{preset}: eval_passed={verdict}, status={report.get('status')}")
    if failures:
        raise SystemExit("Release reports rejected:\n" + "\n".join(failures))


def _release_files(out_dir: Path, command: str) -> set[str]:
    # Build from this checkout: modelctl embeds the manifest and default path catalog.
    result = subprocess.check_output(
        ["cargo", "run", "--quiet", "--locked", "-p", "pm-ai", "--bin", "modelctl", "--",
         command, "--dir", str(out_dir / "models"), "--print-files"],
        cwd=ROOT, encoding="utf-8",
    )
    files = set()
    for path in json.loads(result):
        # The body-condition model is a declared sibling of models/ in the bundle.
        rel = Path(os.path.normpath(path)).relative_to(out_dir)
        if rel.parts[0] != "models" and rel.parent != Path("ml/exports/body_condition_v1"):
            raise ValueError(f"Unexpected release path: {path}")
        files.add(rel.as_posix())
    if not files:
        raise ValueError("Empty modelctl release inventory")
    return files


def stage_release_models(
    out_dir: Path,
    repo_id: str = DEFAULT_MODEL_REPO,
    local_source: Path | None = None,
) -> list[str]:
    out_dir = out_dir.resolve()
    for directory in (out_dir / "models", out_dir / "ml"):
        if os.path.lexists(directory):
            raise ValueError(f"Release staging requires a fresh directory: {directory}")
    if local_source is not None:
        check_local_reports(local_source)
    expected_artifacts = _manifest_artifacts(ROOT / "config/model-manifest.json")
    files = _release_files(out_dir, "release-policy")
    mappings = []
    for rel in sorted(files):
        if Path(rel).name not in expected_artifacts:
            raise ValueError(f"Unknown or unapproved release path: {rel}")
        src = rel.replace("models/retouch/", "ml/exports/retouch/", 1) if rel.startswith("models/retouch/") else rel
        mappings.append((src, rel))
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_files = [src for src, _ in mappings]

    def stage_from(source_root: Path, *, move_files: bool) -> list[str]:
        staged: list[str] = []
        total_bytes = 0
        for hf_rel, bundle_rel in mappings:
            src = source_root / hf_rel
            if src.is_symlink() or not src.is_file() or src.stat().st_size == 0:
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
        actual = set()
        for tree in (out_dir / 'models', out_dir / 'ml'):
            for path in tree.rglob('*'):
                if path.is_symlink():
                    raise ValueError(f'Linked release artifact: {path}')
                if not path.is_dir():
                    actual.add(path.relative_to(out_dir).as_posix())
        if actual != files:
            raise ValueError(f'Unexpected staging inventory: {sorted(actual ^ files)}')
        _check_reports(out_dir / 'models/retouch')
        if _release_files(out_dir, "release-check") != files:
            raise ValueError("Release inventory changed during staging")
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
