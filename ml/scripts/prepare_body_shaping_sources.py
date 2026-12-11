#!/usr/bin/env python3
"""Audit fresh body_shaping_v1 source files on CPU; never generate supervision.

Official partitions are kept in original_split. ATR has no local publisher split
manifest and is explicitly unspecified. Internal splits are component-level hashes.
Publisher URLs are provenance references, not evidence of permission to use data.
Run: python ml/scripts/prepare_body_shaping_sources.py --workers 4
A completed or interrupted output can only be reopened with --resume.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import sys
import time

import cv2
import numpy as np

OUTPUT = Path("ml/data/models/body_shaping_v1/sources-v1")
AUDIT = Path("ml/qa/body_shaping_v1/source_audit")
MINIMUM_TRAIN_GROUPS = 10_000
TARGET_TRAIN_GROUPS = 30_000
PHASH_DISTANCE = 6
BAND_WIDTHS = (10, 9, 9, 9, 9, 9, 9)
DATASETS = (
    ("cihp", "train", "ml/data/shared/cihp/extracted/instance-level_human_parsing/Training/Images",
     "ml/data/shared/cihp/extracted/instance-level_human_parsing/Training/Category_ids", 28280),
    ("cihp", "val", "ml/data/shared/cihp/extracted/instance-level_human_parsing/Validation/Images",
     "ml/data/shared/cihp/extracted/instance-level_human_parsing/Validation/Category_ids", 5000),
    ("lip", "train", "ml/data/shared/lip/extracted/lip_data/train_images",
     "ml/data/shared/lip/extracted/lip_data/train_segmentations", 30462),
    ("lip", "val", "ml/data/shared/lip/extracted/lip_data/val_images",
     "ml/data/shared/lip/extracted/lip_data/val_segmentations", 10000),
    ("atr", "unspecified", "ml/data/shared/atr/extracted/humanparsing/JPEGImages",
     "ml/data/shared/atr/extracted/humanparsing/SegmentationClassAug", 17706),
)
REFERENCES = {
    "cihp": "https://github.com/Engineering-Course/CIHP_PGN",
    "lip": "https://lip.sysuhcp.net/",
    "atr": "https://github.com/lemondan/HumanParsing-Dataset",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_line(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False) + "\n"


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def phash_rgb(rgb: np.ndarray) -> str:
    """64 bits: RGB -> gray -> 32x32 AREA -> DCT 8x8, median of 63 ACs."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    low = cv2.dct(small)[:8, :8].reshape(-1)
    bits = low > np.median(low[1:])
    bits[0] = False  # DC is excluded to avoid brightness-dependent matches.
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def discover(project: Path) -> tuple[list[dict], str, dict]:
    records = []
    inventory = hashlib.sha256()
    counts = {}
    for dataset, split, images, masks, expected in DATASETS:
        image_dir, mask_dir = project / images, project / masks
        if not image_dir.is_dir() or not mask_dir.is_dir():
            raise ValueError(f"Missing source directory: {images} or {masks}")
        files = sorted(path for path in image_dir.rglob("*") if path.is_file())
        if not files:
            raise ValueError(f"Empty source directory: {images}")
        counts[f"{dataset}/{split}"] = {"discovered": len(files), "reference_count": expected}
        for image in files:
            mask = mask_dir / image.relative_to(image_dir).with_suffix(".png")
            relative = image.relative_to(project).as_posix()
            row = {
                "id": "file_" + sha256(f"{dataset}\0{split}\0{relative}".encode()),
                "dataset": dataset, "original_split": split, "image": relative,
                "mask": mask.relative_to(project).as_posix(),
            }
            if dataset == "lip":
                row["lip_original_group"] = image.stem.split("_", 1)[0]
            stats = []
            for path in (image, mask):
                if path.exists():
                    stat = path.stat()
                    stats.append([stat.st_size, stat.st_mtime_ns])
                else:
                    stats.append(None)
            inventory.update(json_line([row, stats]).encode())
            records.append(row)
    return records, inventory.hexdigest(), counts


def audit_image(project: Path, source: dict) -> dict:
    row = dict(source)
    stage = "image"
    try:
        data = (project / row["image"]).read_bytes()
        row["file_sha"] = sha256(data)
        bgr = cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError("image cannot be decoded")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        height, width = rgb.shape[:2]
        row.update(width=width, height=height)
        pixel = hashlib.sha256(struct.pack(">II", width, height))
        pixel.update(rgb.tobytes())
        row["pixel_sha"] = pixel.hexdigest()
        row["phash"] = phash_rgb(rgb)
        stage = "mask"
        mask_data = (project / row["mask"]).read_bytes()
        mask = cv2.imdecode(np.frombuffer(mask_data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if mask is None:
            raise ValueError("mask cannot be decoded")
        if mask.shape[:2] != (height, width):
            raise ValueError(f"mask shape {mask.shape[:2]} != image {(height, width)}")
        row["mask_sha"] = sha256(mask_data)
    except (OSError, ValueError, cv2.error) as error:
        row["error"] = {"stage": stage, "type": type(error).__name__, "message": str(error)}
    return row


class Components:
    def __init__(self, count: int):
        self.parent = list(range(count))
        self.sizes = [1] * count

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> bool:
        left, right = self.find(left), self.find(right)
        if left == right:
            return False
        if self.sizes[left] < self.sizes[right]:
            left, right = right, left
        self.parent[right] = left
        self.sizes[left] += self.sizes[right]
        return True


def group_sources(rows: list[dict], seed: str, val_fraction: float) -> tuple[list[dict], list[dict], dict]:
    components = Components(len(rows))
    edges = Counter({key: 0 for key in (
        "file_sha_links", "file_sha_unions", "pixel_sha_links", "pixel_sha_unions",
        "lip_original_group_links", "lip_original_group_unions", "phash_identical_pairs",
        "phash_candidate_hash_pairs", "phash_neighbor_hash_pairs", "phash_neighbor_file_pairs",
        "phash_cross_dataset_file_pairs", "phash_unions",
    )})
    exact = {"file_sha": {}, "pixel_sha": {}, "lip_original_group": {}}
    for index, row in enumerate(rows):
        for key, seen in exact.items():
            if key not in row:
                continue
            value = row[key]
            if value in seen:
                edges[key + "_links"] += 1
                edges[key + "_unions"] += int(components.union(index, seen[value]))
            else:
                seen[value] = index

    # Seven disjoint bands: <=6 changed bits must leave at least one band equal.
    hash_members = defaultdict(list)
    for index, row in enumerate(rows):
        if "phash" in row:
            hash_members[int(row["phash"], 16)].append(index)
    bands = [defaultdict(list) for _ in BAND_WIDTHS]
    hash_datasets = {value: Counter(rows[index]["dataset"] for index in members)
                     for value, members in hash_members.items()}
    matched_hashes = set()
    representatives = {}
    for value, members in sorted(hash_members.items()):
        representative = members[0]
        representatives[value] = representative
        identical_pairs = len(members) * (len(members) - 1) // 2
        edges["phash_identical_pairs"] += identical_pairs
        edges["phash_cross_dataset_file_pairs"] += identical_pairs - sum(
            count * (count - 1) // 2 for count in hash_datasets[value].values())
        if len(members) > 1:
            matched_hashes.add(value)
        for member in members[1:]:
            edges["phash_unions"] += int(components.union(representative, member))
        candidates = set()
        offset = 0
        for band, width in zip(bands, BAND_WIDTHS):
            candidates.update(band[(value >> offset) & ((1 << width) - 1)])
            offset += width
        edges["phash_candidate_hash_pairs"] += len(candidates)
        for other in candidates:
            if (value ^ other).bit_count() <= PHASH_DISTANCE:
                edges["phash_neighbor_hash_pairs"] += 1
                pairs = len(members) * len(hash_members[other])
                edges["phash_neighbor_file_pairs"] += pairs
                edges["phash_cross_dataset_file_pairs"] += pairs - sum(
                    count * hash_datasets[other][dataset] for dataset, count in hash_datasets[value].items())
                matched_hashes.update((value, other))
                edges["phash_unions"] += int(components.union(representative, representatives[other]))
        offset = 0
        for band, width in zip(bands, BAND_WIDTHS):
            band[(value >> offset) & ((1 << width) - 1)].append(value)
            offset += width
    print(f"pHash grouped {len(hash_members)} distinct hashes, "
          f"{edges['phash_candidate_hash_pairs']} candidate hash pairs", flush=True)

    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[components.find(index)].append(index)
    metrics = Counter({key: 0 for key in (
        "independent_groups", "independent_train_groups", "independent_val_groups", "independent_test_groups",
        "deduplicated_files", "multi_file_groups", "cross_dataset_groups", "publisher_split_conflict_groups",
        "publisher_val_test_conflict_groups", "publisher_conflict_protected_files",
    )})
    successful, failures = [], []
    per_dataset = {name: Counter({key: 0 for key in (
        "discovered_files", "successful_files", "failed_files", "independent_groups_with_dataset",
        "independent_train_groups_with_dataset", "independent_val_groups_with_dataset",
        "independent_test_groups_with_dataset", "duplicate_files_within_dataset",
        "publisher_split_conflict_groups", "cross_dataset_groups", "phash_matched_files",
        "train_files", "val_files", "test_files",
    )}) for name, *_ in DATASETS}
    split_counts = Counter()
    for members in groups.values():
        canonical = sha256("\n".join(sorted(rows[index]["id"] for index in members)).encode())
        original = {rows[index]["original_split"] for index in members}
        if "test" in original:
            split, split_origin = "test", "publisher_test_protection"
        elif "val" in original:
            split, split_origin = "val", "publisher_val_protection"
        else:
            draw = int(sha256(f"{seed}\0{canonical}".encode())[:16], 16) / 2**64
            split = "val" if draw < val_fraction else "train"
            split_origin = "internal_seed_hash"
        valid = [index for index in members if "error" not in rows[index]]
        if valid:
            metrics["independent_groups"] += 1
            metrics[f"independent_{split}_groups"] += 1
            metrics[f"{split_origin}_groups"] += 1
            metrics["deduplicated_files"] += len(valid) - 1
            metrics["multi_file_groups"] += int(len(valid) > 1)
            metrics["cross_dataset_groups"] += int(len({rows[i]["dataset"] for i in members}) > 1)
            conflict = bool(original.intersection({"train", "unspecified"}) and
                            original.intersection({"val", "test"}))
            metrics["publisher_split_conflict_groups"] += int(conflict)
            metrics["publisher_val_test_conflict_groups"] += int({"val", "test"} <= original)
            metrics["publisher_conflict_protected_files"] += sum(
                rows[i]["original_split"] in {"train", "unspecified"} for i in valid
            ) if conflict else 0
            for dataset in {rows[i]["dataset"] for i in valid}:
                count = sum(rows[i]["dataset"] == dataset for i in valid)
                per_dataset[dataset]["independent_groups_with_dataset"] += 1
                per_dataset[dataset][f"independent_{split}_groups_with_dataset"] += 1
                per_dataset[dataset]["duplicate_files_within_dataset"] += count - 1
                per_dataset[dataset]["publisher_split_conflict_groups"] += int(conflict)
                per_dataset[dataset]["cross_dataset_groups"] += int(len({rows[i]["dataset"] for i in members}) > 1)
        for index in members:
            row = dict(rows[index], source_id="source_" + canonical,
                       group_id="group_" + canonical, split=split, split_origin=split_origin)
            stats = per_dataset[row["dataset"]]
            stats["discovered_files"] += 1
            if "error" in row:
                failures.append(row)
                stats["failed_files"] += 1
            else:
                successful.append(row)
                stats["successful_files"] += 1
                stats["phash_matched_files"] += int(int(row["phash"], 16) in matched_hashes) if "phash" in row else 0
                stats[f"{split}_files"] += 1
                split_counts[f"{row['dataset']}/{row['original_split']}->{split}"] += 1
    successful.sort(key=lambda row: row["id"])
    failures.sort(key=lambda row: row["id"])
    summary = {
        "discovered_files": len(rows), "successful_files": len(successful), "failed_files": len(failures),
        "groups": dict(metrics), "deduplication": dict(edges),
        "per_dataset": {key: dict(value) for key, value in sorted(per_dataset.items())},
        "official_to_final_file_counts": dict(sorted(split_counts.items())),
        "person_exclusive": False,
        "person_metadata": "Person identities are unavailable; source-family grouping does not guarantee person-exclusive splits.",
        "split_policy": "original_split is publisher provenance (ATR unspecified); split is the component-level final split. Any publisher test/val excludes the entire component from train; otherwise fixed seed SHA256 selects internal val.",
        "count_policy": "Training counts are canonical components, never files, LIP crops, or conditions. Per-dataset group counts overlap for cross-dataset components and must not be summed.",
        "permission_status": "Not assessed. Publisher URLs are source references only; presence on disk does not establish permission.",
    }
    train_groups = metrics["independent_train_groups"]
    summary["thresholds"] = {
        "independent_train_groups": train_groups, "minimum": MINIMUM_TRAIN_GROUPS,
        "target": TARGET_TRAIN_GROUPS, "minimum_met": train_groups >= MINIMUM_TRAIN_GROUPS,
        "target_met": train_groups >= TARGET_TRAIN_GROUPS,
        "shortfall_to_minimum": max(0, MINIMUM_TRAIN_GROUPS - train_groups),
        "shortfall_to_target": max(0, TARGET_TRAIN_GROUPS - train_groups),
    }
    summary["status"] = "complete" if summary["thresholds"]["minimum_met"] else "rejected_minimum_train_groups"
    return successful, failures, summary


def write_json(path: Path, value: object) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    partial.replace(path)


def write_jsonl(path: Path, values: list[dict]) -> None:
    partial = path.with_name(path.name + ".partial")
    with partial.open("w") as handle:
        for value in values:
            handle.write(json_line(value))
    partial.replace(path)


def run(project: Path, workers: int = 4, seed: str = "body_shaping_v1_sources_v1", val_fraction: float = 0.1,
        resume: bool = False, command: list[str] | None = None) -> dict:
    if not 1 <= workers <= 4 or not 0 <= val_fraction < 1:
        raise ValueError("workers must be 1..4 and val_fraction must be in [0,1)")
    project = project.resolve()
    output = project / OUTPUT
    if output.exists() and not resume:
        raise ValueError(f"Refusing to overwrite {OUTPUT}; explicit --resume is required")
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    started = time.monotonic()
    print("Discovering source image/mask inventory (CPU only)", flush=True)
    inputs, inventory_sha, counts = discover(project)
    dependencies = {"python": platform.python_version(), "opencv": cv2.__version__, "numpy": np.__version__}
    configuration = {
        "schema_version": 1, "script_sha256": file_sha(Path(__file__)),
        "seed": seed, "internal_val_fraction": val_fraction, "workers": workers, "cv_threads": 1,
        "dependencies": dependencies, "inventory_sha256": inventory_sha,
        "inventory_hash_contract": "Ordered project-relative image/mask paths, ids, file sizes and mtime_ns; not a replacement for recorded file content SHA256.",
        "inputs": counts, "minimum_train_groups": MINIMUM_TRAIN_GROUPS, "target_train_groups": TARGET_TRAIN_GROUPS,
        "phash": {"resize": [32, 32], "interpolation": "INTER_AREA", "color": "RGB2GRAY", "dct": [8, 8],
                  "bits": 64, "dc_bit": 0, "threshold": "median of 63 AC coefficients, strict greater",
                  "max_hamming": PHASH_DISTANCE, "band_widths": list(BAND_WIDTHS)},
        "pixel_hash": "SHA256(big-endian uint32 width,height || contiguous uint8 decoded RGB); ignore EXIF orientation, no resize",
        "source_references": REFERENCES,
        "scope": "Only CIHP Training/Validation, LIP train/val, ATR local images; no downloads, models, GPU, synthetic labels, or legacy supervision.",
    }
    metadata_path = output / "metadata.json"
    if output.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["configuration"] != configuration:
            raise ValueError("Resume refused: parameters, script, dependencies or input inventory changed")
        if metadata["status"] in {"complete", "rejected_minimum_train_groups"}:
            for name, digest in metadata["artifacts_sha256"].items():
                if file_sha(output / name) != digest:
                    raise ValueError(f"Resume refused: output integrity mismatch: {name}")
            print("Verified existing completed index; no index files changed", flush=True)
            return json.loads((output / "summary.json").read_text())
        print("Resuming matching interrupted index", flush=True)
    else:
        output.mkdir(parents=True)
        metadata = {"configuration": configuration, "status": "scanning", "started_at": timestamp(),
                    "command": command or sys.argv, "project_root": str(project)}
        write_json(metadata_path, metadata)

    checkpoint = output / "scan.jsonl"
    rows = []
    if checkpoint.exists():
        with checkpoint.open("r+b") as handle:
            while line := handle.readline():
                if not line.endswith(b"\n"):
                    handle.truncate(handle.tell() - len(line))
                    break
                row = json.loads(line)
                if len(rows) >= len(inputs) or any(row.get(key) != value for key, value in inputs[len(rows)].items()):
                    raise ValueError("Resume refused: checkpoint source identity mismatch")
                rows.append(row)
    print(f"Scanning {len(inputs)} files with {workers} workers, {len(rows)} checkpointed", flush=True)
    with checkpoint.open("a") as handle, ThreadPoolExecutor(max_workers=workers) as pool:
        # Bounded prefetch keeps decoded arrays and pending results off the full-inventory scale.
        for row in pool.map(lambda source: audit_image(project, source), inputs[len(rows):], buffersize=workers * 2):
            handle.write(json_line(row))
            rows.append(row)
            if len(rows) % 1000 == 0 or len(rows) == len(inputs):
                handle.flush()
                print(f"Audited {len(rows)}/{len(inputs)} ({time.monotonic() - started:.1f}s)", flush=True)
    metadata["status"] = "grouping"
    write_json(metadata_path, metadata)
    sources, failures, summary = group_sources(rows, seed, val_fraction)
    summary["inputs"] = counts
    summary["reference_counts_match"] = all(value["discovered"] == value["reference_count"] for value in counts.values())
    summary["seed"] = seed
    summary["inventory_sha256"] = inventory_sha
    summary["configuration_sha256"] = sha256(json_line(configuration).encode())
    write_jsonl(output / "sources.jsonl", sources)
    write_jsonl(output / "failures.jsonl", failures)
    write_json(output / "summary.json", summary)
    metadata.update(status=summary["status"], finished_at=timestamp(), elapsed_seconds=time.monotonic() - started,
                    artifacts_sha256={name: file_sha(output / name) for name in
                                      ("sources.jsonl", "summary.json", "failures.jsonl", "scan.jsonl")})
    write_json(metadata_path, metadata)
    print(json.dumps(summary["thresholds"], sort_keys=True), flush=True)
    print(f"Index status: {summary['status']}; {len(sources)} usable files, {len(failures)} failures", flush=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--workers", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--seed", default="body_shaping_v1_sources_v1")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        summary = run(args.project_root, args.workers, args.seed, args.val_fraction, args.resume)
    except (OSError, ValueError, KeyError) as error:
        print(f"Source index refused: {error}", file=sys.stderr, flush=True)
        return 2
    return 0 if summary["thresholds"]["minimum_met"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
