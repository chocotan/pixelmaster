#!/usr/bin/env python3
"""Small CPU-only tests; all disposable fixtures stay under the source audit dir.

PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s ml/scripts -p 'test_prepare_body_shaping_sources.py' -v
"""
from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import prepare_body_shaping_sources as sources

PROJECT = Path(__file__).resolve().parents[2]


def synthetic(index: int, dataset: str = "cihp", split: str = "train", phash: int | None = None,
              lip_group: str | None = None) -> dict:
    row = {"id": f"file_{index:06}", "dataset": dataset, "original_split": split,
           "image": f"ml/images/{index}.png", "mask": f"ml/masks/{index}.png",
           "file_sha": f"filehash_{index}", "pixel_sha": f"pixelhash_{index}",
           "width": 64, "height": 64}
    if phash is not None:
        row["phash"] = f"{phash:016x}"
    if lip_group is not None:
        row["lip_original_group"] = lip_group
    return row


class SourceTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(1)
        directory = PROJECT / sources.AUDIT
        directory.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="toy_", dir=directory)
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.quiet = redirect_stdout(io.StringIO())
        self.quiet.__enter__()
        self.addCleanup(self.quiet.__exit__, None, None, None)

    def image(self, partition: int, name: str, rgb: np.ndarray, compression: int = 3) -> Path:
        _, _, images, masks, _ = sources.DATASETS[partition]
        path = self.project / images / name
        mask = self.project / masks / Path(name).with_suffix(".png")
        path.parent.mkdir(parents=True, exist_ok=True)
        mask.parent.mkdir(parents=True, exist_ok=True)
        encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_PNG_COMPRESSION, compression])[1]
        path.write_bytes(encoded.tobytes())
        self.assertTrue(cv2.imwrite(str(mask), np.ones(rgb.shape[:2], dtype=np.uint8)))
        return path

    def fixtures(self):
        rng = np.random.default_rng(42)
        original = rng.integers(30, 220, (64, 64, 3), dtype=np.uint8)
        self.image(0, "exact.png", original, 0)
        self.image(1, "near.png", original + 2)
        self.image(4, "reencoded.png", original, 9)
        for partition, name in ((2, "123_1.png"), (2, "123_2.png"), (2, "999_1.png"), (3, "777_1.png")):
            self.image(partition, name, rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
        bad = self.image(3, "123_bad.png", original)
        bad.write_bytes(b"damaged image")
        return original

    def test_real_decode_exact_near_lip_and_publisher_protection(self):
        original = self.fixtures()
        records, _, _ = sources.discover(self.project)
        rows = [sources.audit_image(self.project, row) for row in records]
        output, failures, summary = sources.group_sources(rows, "toy", 0)
        by_name = {Path(row["image"]).name: row for row in output}
        exact, reencoded, near = (by_name[name] for name in ("exact.png", "reencoded.png", "near.png"))
        self.assertNotEqual(exact["file_sha"], reencoded["file_sha"])
        self.assertEqual(exact["pixel_sha"], reencoded["pixel_sha"])
        self.assertNotEqual(exact["pixel_sha"], near["pixel_sha"])
        self.assertLessEqual((int(exact["phash"], 16) ^ int(near["phash"], 16)).bit_count(), 6)
        self.assertEqual({exact["group_id"], reencoded["group_id"], near["group_id"]}, {exact["group_id"]})
        self.assertEqual(exact["split"], "val")
        for name in ("123_1.png", "123_2.png"):
            self.assertEqual(by_name[name]["group_id"], failures[0]["group_id"])
            self.assertEqual(by_name[name]["split"], "val")
        self.assertEqual(by_name["999_1.png"]["split"], "train")
        self.assertEqual(by_name["777_1.png"]["split"], "val")
        self.assertEqual(summary["groups"]["independent_train_groups"], 1)
        self.assertEqual(summary["groups"]["publisher_split_conflict_groups"], 2)
        self.assertEqual(summary["failed_files"], 1)
        self.assertEqual(summary["successful_files"], 7)
        self.assertFalse(summary["person_exclusive"])
        self.assertEqual(len({row["source_id"] for row in output}), len({row["group_id"] for row in output}))
        self.assertEqual(sources.phash_rgb(original), sources.phash_rgb(original + 2))
        self.assertTrue(all(not Path(row["image"]).is_absolute() for row in output))

    def test_bands_match_bruteforce_including_six_changes(self):
        rng = np.random.default_rng(7)
        hashes = [int(value) for value in rng.integers(0, 2**63, 30, dtype=np.int64)]
        for value in hashes[:8]:
            # Change one bit in each of six bands; only the last band matches.
            hashes.append(value ^ sum(1 << shift for shift in (0, 10, 19, 28, 37, 46)))
        hashes += [hashes[0], hashes[0] ^ 1]
        rows = [synthetic(index, phash=value) for index, value in enumerate(hashes)]
        expected = sources.Components(len(rows))
        pairs = 0
        for left in range(len(rows)):
            for right in range(left):
                if (hashes[left] ^ hashes[right]).bit_count() <= 6:
                    expected.union(left, right)
                    pairs += 1
        output, _, summary = sources.group_sources(rows, "seed", 0.2)
        actual = {row["id"]: row["group_id"] for row in output}
        for left in range(len(rows)):
            for right in range(left):
                self.assertEqual(actual[rows[left]["id"]] == actual[rows[right]["id"]],
                                 expected.find(left) == expected.find(right))
        dedup = summary["deduplication"]
        self.assertEqual(dedup["phash_identical_pairs"] + dedup["phash_neighbor_file_pairs"], pairs)
        self.assertLess(dedup["phash_candidate_hash_pairs"], len(rows) * (len(rows) - 1) // 2)

    def test_split_is_stable_per_component_and_seed(self):
        rows = [synthetic(index, "atr", "unspecified") for index in range(60)]
        first, _, _ = sources.group_sources(rows, "fixed", 0.4)
        second, _, _ = sources.group_sources(list(reversed(rows)), "fixed", 0.4)
        self.assertEqual(first, second)
        self.assertEqual({row["split"] for row in first}, {"train", "val"})
        self.assertTrue(all(row["split_origin"] == "internal_seed_hash" for row in first))
        protected = [synthetic(100, "cihp", "train"), synthetic(101, "lip", "test")]
        protected[1]["pixel_sha"] = protected[0]["pixel_sha"]
        result, _, _ = sources.group_sources(protected, "fixed", 0)
        self.assertEqual({row["split"] for row in result}, {"test"})

    def test_bad_or_missing_mask_is_not_usable(self):
        self.fixtures()
        records, _, _ = sources.discover(self.project)
        record = records[0]
        mask = self.project / record["mask"]
        mask.write_bytes(b"bad mask")
        self.assertEqual(sources.audit_image(self.project, record)["error"]["stage"], "mask")
        mask.unlink()
        self.assertEqual(sources.audit_image(self.project, record)["error"]["type"], "FileNotFoundError")
        self.assertTrue(cv2.imwrite(str(mask), np.ones((3, 4), dtype=np.uint8)))
        self.assertIn("mask shape", sources.audit_image(self.project, record)["error"]["message"])

    def test_minimum_gate_and_refuse_overwrite(self):
        self.fixtures()
        summary = sources.run(self.project, workers=2, val_fraction=0)
        self.assertEqual(summary["status"], "rejected_minimum_train_groups")
        self.assertEqual(summary["thresholds"]["minimum"], 10000)
        self.assertEqual(summary["thresholds"]["target"], 30000)
        self.assertFalse(summary["thresholds"]["minimum_met"])
        with self.assertRaisesRegex(ValueError, "Refusing to overwrite"):
            sources.run(self.project, workers=2, val_fraction=0)
        self.assertEqual(summary, sources.run(self.project, workers=2, val_fraction=0, resume=True))
        with self.assertRaisesRegex(ValueError, "changed"):
            sources.run(self.project, workers=2, val_fraction=0, resume=True, seed="changed")
        _, _, boundary = sources.group_sources([synthetic(i) for i in range(10000)], "fixed", 0)
        self.assertTrue(boundary["thresholds"]["minimum_met"])
        self.assertFalse(boundary["thresholds"]["target_met"])

    def test_completed_resume_checks_integrity_without_writes(self):
        self.fixtures()
        with patch.object(sources, "MINIMUM_TRAIN_GROUPS", 1):
            summary = sources.run(self.project, workers=1, val_fraction=0)
            self.assertEqual(summary["status"], "complete")
            directory = self.project / sources.OUTPUT
            before = {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in directory.iterdir()}
            self.assertEqual(summary, sources.run(self.project, workers=1, val_fraction=0, resume=True))
            self.assertEqual(before, {path.name: (path.read_bytes(), path.stat().st_mtime_ns) for path in directory.iterdir()})
            (directory / "sources.jsonl").write_text("tampered\n")
            with self.assertRaisesRegex(ValueError, "integrity mismatch"):
                sources.run(self.project, workers=1, val_fraction=0, resume=True)

    def test_interrupted_scan_resumes_checkpoint(self):
        self.fixtures()
        with patch.object(sources, "group_sources", side_effect=RuntimeError("interruption")):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                sources.run(self.project, val_fraction=0)
        directory = self.project / sources.OUTPUT
        with (directory / "scan.jsonl").open("ab") as handle:
            handle.write(b'{"partial":')
        with patch.object(sources, "audit_image", side_effect=AssertionError("must reuse checkpoint")):
            summary = sources.run(self.project, val_fraction=0, resume=True)
        self.assertEqual(summary["successful_files"], 7)
        metadata = json.loads((directory / "metadata.json").read_text())
        self.assertEqual(metadata["status"], summary["status"])

    def test_file_hash_grouping_without_phash(self):
        rows = [synthetic(1), synthetic(2, "atr", "unspecified")]
        rows[1]["file_sha"] = rows[0]["file_sha"]
        output, _, summary = sources.group_sources(rows, "seed", 0)
        self.assertEqual(output[0]["source_id"], output[1]["source_id"])
        self.assertEqual(summary["deduplication"]["file_sha_unions"], 1)
        self.assertEqual(summary["groups"]["independent_train_groups"], 1)

    def test_pixel_hash_includes_dimensions(self):
        rgb = np.arange(24 * 32 * 3, dtype=np.uint8).reshape(24, 32, 3)
        self.image(0, "wide.png", rgb)
        self.image(0, "tall.png", rgb.reshape(32, 24, 3))
        _, _, images, masks, _ = sources.DATASETS[0]
        rows = [sources.audit_image(self.project, {
            "image": str(Path(images) / name), "mask": str(Path(masks) / name),
        }) for name in ("wide.png", "tall.png")]
        self.assertNotEqual(rows[0]["pixel_sha"], rows[1]["pixel_sha"])
        self.assertEqual((rows[0]["width"], rows[1]["width"]), (32, 24))

    def test_cpu_worker_limit(self):
        with self.assertRaisesRegex(ValueError, "workers"):
            sources.run(self.project, workers=5)


if __name__ == "__main__":
    unittest.main()
