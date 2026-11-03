#!/usr/bin/env python3
"""Validate PixelMaster's pinned Halide upstream-source provenance ledger."""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tomllib
from pathlib import Path

EXPECTED_REPOSITORY = "https://github.com/halide/Halide.git"
EXPECTED_SOURCES = {
    "unsharp": "apps/unsharp/unsharp_generator.cpp",
    "bilateral-grid": "apps/bilateral_grid/bilateral_grid_generator.cpp",
    "local-laplacian": "apps/local_laplacian/local_laplacian_generator.cpp",
    "compositing": "apps/compositing/compositing_generator.cpp",
    "resize": "apps/resize/resize_generator.cpp",
}
TOP_LEVEL_KEYS = {
    "schema_version",
    "repository",
    "halide_version",
    "license",
    "license_path",
    "license_sha256",
    "sources",
}
SOURCE_KEYS = {
    "id",
    "commit",
    "path",
    "sha256",
    "license",
    "adapted",
    "transformation_summary",
    "target_owner",
    "owning_tests",
    "runtime_driver_imported",
    "autoscheduler_imported",
    "post_v21_api_required",
}
GRAPH_HEADERS = (
    "generator/graph/common.h",
    "generator/graph/detail.h",
    "generator/graph/portrait.h",
    "generator/graph/portraiture_cpu.h",
    "generator/graph/composition.h",
)
RECOVERED_HEADERS = (
    "generator/graph/bright_eye.h",
    "generator/graph/moisturizing.h",
    "generator/graph/hlfreq.h",
)
FORBIDDEN_GRAPH_TOKENS = (
    "HALIDE_REGISTER_GENERATOR",
    "Generator<",
    "Input<",
    "Output<",
    "compute_root",
    "gpu_tile",
    "autoscheduler",
    "RunGen",
    "OpenCV",
    "photo-manufactura",
)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def fail(message: str) -> None:
    raise ValueError(message)


def load_toml(path: Path) -> dict:
    with path.open("rb") as handle:
        return tomllib.load(handle)


def manifest_scalar(manifest: dict, key: str) -> str:
    value = manifest.get(key)
    if not isinstance(value, str) or not value:
        fail(f"AOT manifest {key} must be a non-empty string")
    return value


def git_bytes(source_root: Path, commit: str, path: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(source_root), "show", f"{commit}:{path}"],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        fail(f"cannot read pinned upstream {commit}:{path}: {detail}")
    return result.stdout


def validate_graph_boundaries(halide_dir: Path) -> None:
    for relative in GRAPH_HEADERS + RECOVERED_HEADERS:
        path = halide_dir / relative
        if not path.is_file():
            fail(f"missing compile-time graph module: {relative}")
        text = path.read_text(encoding="utf-8")
        for token in FORBIDDEN_GRAPH_TOKENS:
            if token in text:
                fail(f"graph module {relative} contains forbidden runtime/schedule token {token}")

    generator = (halide_dir / "generator/tone_color.cpp").read_text(encoding="utf-8")
    for relative in GRAPH_HEADERS:
        include = f'#include "graph/{Path(relative).name}"'
        if include not in generator:
            fail(f"top-level generator does not include {relative}")
    if generator.count("HALIDE_REGISTER_GENERATOR") != 1:
        fail("tone_color.cpp must remain the single U5/U6 generator registration owner")
    if generator.count("frame.gpu_tile") != 1:
        fail("tone_color.cpp must remain the single U5/U6 output schedule owner")


def validate_ledger(
    ledger_path: Path,
    manifest_path: Path,
    project_root: Path,
    source_root: Path | None,
) -> tuple[str, int, bool]:
    ledger = load_toml(ledger_path)
    manifest = load_toml(manifest_path)
    if set(ledger) != TOP_LEVEL_KEYS:
        fail("upstream ledger has missing or unknown top-level fields")
    if ledger["schema_version"] != 1:
        fail("unsupported upstream ledger schema")
    if ledger["repository"] != EXPECTED_REPOSITORY:
        fail("upstream repository is not the canonical Halide repository")
    if ledger["license"] != "MIT" or ledger["license_path"] != "LICENSE.txt":
        fail("upstream ledger must retain Halide's MIT license identity")

    commit = manifest_scalar(manifest, "source_commit")
    version = manifest_scalar(manifest, "halide_version")
    official = manifest.get("official_bundle")
    if not isinstance(official, dict):
        fail("AOT manifest is missing official_bundle")
    license_sha = official.get("license_sha256")
    if ledger["halide_version"] != version:
        fail("upstream ledger Halide version differs from the AOT manifest")
    if ledger["license_sha256"] != license_sha or not SHA256_RE.fullmatch(
        ledger["license_sha256"]
    ):
        fail("upstream ledger license hash differs from the official bundle")

    sources = ledger["sources"]
    if not isinstance(sources, list) or len(sources) != len(EXPECTED_SOURCES):
        fail("upstream ledger must contain the exact approved reference set")
    seen: set[str] = set()
    repo_root = project_root
    halide_dir = repo_root / "src-tauri/pm-halide-worker/halide"
    if not halide_dir.is_dir():
        fail("project root does not contain the PixelMaster Halide source tree")
    for source in sources:
        if not isinstance(source, dict) or set(source) != SOURCE_KEYS:
            fail("upstream source entry has missing or unknown fields")
        source_id = source["id"]
        if source_id in seen or source_id not in EXPECTED_SOURCES:
            fail(f"unknown or duplicate upstream source id: {source_id}")
        seen.add(source_id)
        if source["path"] != EXPECTED_SOURCES[source_id]:
            fail(f"upstream source path differs for {source_id}")
        if source["commit"] != commit:
            fail(f"upstream source {source_id} is not pinned to Halide 21")
        if source["license"] != "MIT":
            fail(f"upstream source {source_id} has an incompatible license record")
        if not isinstance(source["sha256"], str) or not SHA256_RE.fullmatch(
            source["sha256"]
        ):
            fail(f"upstream source {source_id} has an invalid SHA-256")
        if any(
            source[field] is not False
            for field in (
                "runtime_driver_imported",
                "autoscheduler_imported",
                "post_v21_api_required",
            )
        ):
            fail(f"upstream source {source_id} imports a forbidden runtime assumption")
        owner = source["target_owner"]
        if not isinstance(owner, str) or not (halide_dir / owner).is_file():
            fail(f"upstream source {source_id} has no existing PixelMaster owner")
        tests = source["owning_tests"]
        if not isinstance(tests, list) or not tests or not all(
            isinstance(test, str) and test for test in tests
        ):
            fail(f"upstream source {source_id} has no owning test record")
        adapted = source["adapted"]
        summary = source["transformation_summary"]
        if not isinstance(adapted, bool) or not isinstance(summary, str) or not summary:
            fail(f"upstream source {source_id} has an invalid adaptation record")
        if adapted:
            for test in tests:
                if test.startswith("pending:") or not (repo_root / test).is_file():
                    fail(f"adapted upstream source {source_id} lacks a checked-in owning test")
        elif not summary.startswith("No source copied") or any(
            not test.startswith("pending:") for test in tests
        ):
            fail(f"reference-only source {source_id} overstates its adaptation status")

        if source_root is not None:
            actual = hashlib.sha256(
                git_bytes(source_root, commit, source["path"])
            ).hexdigest()
            if actual != source["sha256"]:
                fail(f"upstream source hash mismatch for {source_id}")

    if set(EXPECTED_SOURCES) != seen:
        fail("upstream ledger omitted an approved source")
    if source_root is not None:
        actual_license = hashlib.sha256(
            git_bytes(source_root, commit, ledger["license_path"])
        ).hexdigest()
        if actual_license != ledger["license_sha256"]:
            fail("upstream license bytes do not match the pinned MIT notice")

    validate_graph_boundaries(halide_dir)
    return commit, len(sources), source_root is not None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--source-root", type=Path)
    args = parser.parse_args()
    try:
        commit, count, verified = validate_ledger(
            args.ledger.resolve(),
            args.manifest.resolve(),
            args.project_root.resolve(),
            args.source_root.resolve() if args.source_root else None,
        )
    except (OSError, ValueError, tomllib.TOMLDecodeError) as error:
        print(f"Halide upstream provenance failed: {error}", file=sys.stderr)
        return 1
    print("Halide upstream provenance passed")
    print(f"source_commit={commit}")
    print(f"source_count={count}")
    print(f"source_tree_verified={'true' if verified else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
