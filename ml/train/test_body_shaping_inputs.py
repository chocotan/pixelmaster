"""CPU-only unit and Python/Rust parity checks for independent student inputs.

Run from the repository root:
  CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
      -s ml/train -p test_body_shaping_inputs.py -v

Rust helpers live in the Rust module's cfg(test), not generated source. Synthetic
fixtures, logs and receipts remain in ml/qa/body_shaping_v1/input_parity/; rustc
outputs remain in ml/build/body_shaping_v1/. No models or external targets load.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from body_shaping_inputs import (
    VERSION, SIZE, _downsample_2x, _feature_points, _image_plane,
    _round_away, _skeleton_planes, prepare_inputs,
)

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "ml"
RUST = ROOT / "rust/pm-ai/src/body_shaping_v1_inputs.rs"
QA = ML / "qa/body_shaping_v1/input_parity"
BUILD = ML / "build/body_shaping_v1"
INV_255 = np.float32(1.0 / 255.0)


def gradient(width: int, height: int) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.int32)
    return np.stack(((3 * x + 5 * y) % 256, (7 * x + 2 * y + 17) % 256,
                     (11 * x + 13 * y + 31) % 256), axis=-1).astype(np.uint8)


def ramp() -> np.ndarray:
    y, x = np.indices((700, 700), dtype=np.int32)
    return np.stack((x - 250, y - 250, x + y - 550), axis=-1).clip(0, 255).astype(np.uint8)


def synthetic_cases():
    """One generator supplies the identical RGB bytes and f32 points to both sides."""
    points = np.array([
        [47.03125, 7.125, .95], [42.25, 5.75, .7], [51.875, 5.25, .8],
        [37.5, 9.25, .9], [58.125, 8.5, .6], [28.125, 24.375, .91],
        [64.875, 22.125, .95], [-2.625, 38.875, .8], [86.5, 34.25, .7],
        [4.125, 49.375, .99], [101.25, 48.5, .65], [33.625, 48.875, .95],
        [62.875, 49.125, .92], [28.25, 63.625, .8], [67.125, 65.875, .9],
        [23.875, 80.25, .85], [75.625, 87.125, .7],
    ], np.float32)
    yield "clipped_negative_padding", gradient(98, 84), [-12.9, -8.1, 100.9, 88.9], points
    strict = points.copy()
    strict[5, 2] = np.float32(.3)
    strict[6, 2] = np.nextafter(np.float32(.3), np.float32(1.0))
    strict[13, 2] = np.nextafter(np.float32(.3), np.float32(0.0))
    yield "odd_center_strict_scores", gradient(99, 87), [3.99, 6.01, 82.99, 77.99], strict
    ties = points.copy()
    ties[0] = [.03125, -62.03125, .8]
    ties[5] = [1.125, 2.125, .2]
    ties[6] = [3.125, 4.125, 1.0]
    yield "round_away_virtual", gradient(128, 128), [0, 0, 103, 4], ties
    yield "degenerate_tiny", gradient(5, 5), [0, 0, 2.99, 3.99], np.ones((17, 3), np.float32)
    yield "continuous_bbox_bounds", gradient(4, 3), [-.9, -.9, 4.9, 3.9], np.ones((17, 3), np.float32)
    yield "single_pixel_width", gradient(1, 4), [0, 0, 1, 4], np.ones((17, 3), np.float32)
    yield "linear_ramp_quarter_pixel", ramp(), [100, 100, 510, 510], points


class BodyShapingInputTests(unittest.TestCase):
    def setUp(self):
        self.rgb = gradient(43, 31)
        self.points = np.zeros((17, 3), np.float32)

    def test_version_shapes_ranges_and_inputs_unchanged(self):
        self.assertEqual(VERSION, "pm_body_shaping_inputs_v1")
        rgb, points = self.rgb.copy(), self.points.copy()
        result = prepare_inputs(self.rgb, [-9.8, 1.9, 43.9, 23.9], self.points)
        self.assertEqual(set(result), {"image", "skeleton", "flow_from_source", "source_from_flow", "crop"})
        self.assertEqual(result["crop"], (-5, -14, 52))
        for key, shape in (("image", (3, 256, 256)), ("skeleton", (14, 256, 256)),
                           ("flow_from_source", (6,)), ("source_from_flow", (4,))):
            value = result[key]
            self.assertEqual(value.shape, shape)
            self.assertEqual(value.dtype, np.float32)
            self.assertTrue(value.flags.c_contiguous)
            self.assertTrue(np.isfinite(value).all())
        for key in ("image", "skeleton"):
            self.assertTrue((result[key] >= 0).all() and (result[key] <= 1).all())
        np.testing.assert_array_equal(rgb, self.rgb)
        np.testing.assert_array_equal(points, self.points)
        np.testing.assert_array_equal(result["flow_from_source"], np.array(
            [256 / 52, 0, 5 * 256 / 52 - .25, 0, 256 / 52, 14 * 256 / 52 - .25], np.float32))
        np.testing.assert_array_equal(result["source_from_flow"], np.array([52 / 256, 0, 0, 52 / 256], np.float32))

    def test_bbox_truncation_clipping_odd_centers_and_tiny_side(self):
        for bbox, crop in (([2.9, 3.8, 13.9, 18.9], (-2, 1, 18)),
                           ([-9.8, 1.9, 43.9, 23.9], (-5, -14, 52)),
                           ([1, 2, 43.99, 31.99], (-4, -10, 52)),
                           ([0, 0, 2.99, 3.99], (0, 0, 2))):
            with self.subTest(bbox=bbox):
                self.assertEqual(prepare_inputs(self.rgb, bbox, self.points)["crop"], crop)
        boundary = prepare_inputs(gradient(4, 3), [-.9, -.9, 4.9, 3.9], self.points)
        self.assertEqual(boundary["crop"], (0, -1, 4))
        thin = prepare_inputs(np.full((4, 1, 3), 255, np.uint8), [0, 0, 1, 4], self.points)
        self.assertEqual(thin["crop"], (-2, 0, 4))
        self.assertEqual(thin["image"][0, 0, 128], np.float32(254) * INV_255)

    def test_round_away_ties_and_f32_virtual_point_score_average(self):
        near = np.nextafter(np.float64(.5), np.float64(0))
        np.testing.assert_array_equal(_round_away(np.array([.5, -.5, 1.5, -1.5, near, -near])),
                                      [1, -1, 2, -2, 0, 0])
        self.points[0] = [.03125, -62.03125, .31415]
        self.points[5] = [1.125, 2.125, .2]
        self.points[6] = [3.125, 4.125, 1.0]
        points = _feature_points(self.points, (-13, -62, 128))
        np.testing.assert_array_equal(points[0], np.array([52.13, -.13, .31415], np.float32))
        np.testing.assert_array_equal(points[17], (points[5] + points[6]) / np.float32(2))
        np.testing.assert_array_equal(points[18], (points[0] + points[17]) / np.float32(2))
        planes = _skeleton_planes(points)
        self.assertFalse(planes[0].any())
        self.assertTrue(planes[12].any())

    def test_strict_confidence_and_channel_order(self):
        bones = ((6, 5), (5, 11), (6, 12), (12, 11), (11, 13), (13, 15),
                 (12, 14), (14, 16), (5, 7), (7, 9), (6, 8), (8, 10))
        # Direct feature points isolate each ordered bone, excluding virtual points.
        for index, (a, b) in enumerate(bones):
            points = np.zeros((19, 3), np.float32)
            points[:, :2] = 256
            points[a, 2] = points[b, 2] = 1
            planes = _skeleton_planes(points)
            self.assertEqual(np.flatnonzero(planes[:13].any(axis=(1, 2))).tolist(), [index])
        points = np.zeros((19, 3), np.float32)
        points[:, :2] = 256
        points[5, 2], points[6, 2] = np.float32(.3), 1
        self.assertFalse(_skeleton_planes(points).any())
        points[5, 2] = np.nextafter(np.float32(.3), np.float32(1))
        self.assertTrue(_skeleton_planes(points)[0].any())
        points[6, 2] = np.float32(.3)
        self.assertFalse(_skeleton_planes(points).any())

    def test_distance_uses_truncated_segment_endpoints_and_point_fallback(self):
        points = np.zeros((19, 3), np.float32)
        points[5], points[6] = [100.9, 100.9, 1], [110.9, 100.9, 1]
        plane = _skeleton_planes(points)[0]
        self.assertEqual(int(plane[105, 105]), 128)
        self.assertEqual(int(plane[100, 115]), 128)
        self.assertEqual(int(plane[106, 105]), 0)
        self.assertEqual(int(plane[100, 94]), 0)
        self.assertEqual(int(plane[100, 99]), 255)
        points[6] = points[5]
        plane = _skeleton_planes(points)[0]
        self.assertEqual(int(plane[100, 100]), 255)
        self.assertEqual(int(plane[103, 104]), 128)
        self.assertEqual(int(plane[100, 106]), 0)
        points[5], points[6] = [-10.9, -10.9, 1], [-20.9, -20.9, 1]
        self.assertFalse(_skeleton_planes(points).any())

    def test_core_union_is_exact_255_before_integer_half_up_downsampling(self):
        points = np.zeros((19, 3), np.float32)
        points[5] = points[6] = [256, 256, 1]
        planes = _skeleton_planes(points)
        np.testing.assert_array_equal(planes[13], np.where(planes[:13].max(axis=0) == 255, 255, 0))
        self.assertEqual(int(planes[0, 256, 261]), 128)
        self.assertEqual(int(planes[13, 256, 261]), 0)
        reduced = _downsample_2x(planes)
        self.assertTrue(((reduced[13] > 0) & (reduced[13] < 255)).any())
        self.assertFalse(np.array_equal(reduced[13], np.where(reduced[:13].max(axis=0) == 255, 255, 0)))
        blocks = np.array([[[0, 0], [0, 1]], [[0, 0], [0, 2]],
                           [[0, 0], [0, 3]], [[255, 255], [255, 255]]], np.uint8)
        np.testing.assert_array_equal(_downsample_2x(blocks).ravel(), [0, 1, 1, 255])

    def test_bilinear_black_padding_matches_scalar_pixel_oracle(self):
        rgb = gradient(19, 17)
        result = prepare_inputs(rgb, [0, 0, 18, 16], self.points)
        x0, y0, side = result["crop"]
        image = np.rint(result["image"] / INV_255).astype(np.uint8)

        def sample(x, y, channel):
            ix, iy = int(np.floor(x)), int(np.floor(y))
            fx, fy = x - ix, y - iy
            def at(xx, yy):
                return int(rgb[yy, xx, channel]) if 0 <= xx < 19 and 0 <= yy < 17 else 0
            top = at(ix, iy) * (1 - fx) + at(ix + 1, iy) * fx
            bottom = at(ix, iy + 1) * (1 - fx) + at(ix + 1, iy + 1) * fx
            return int(np.floor(top * (1 - fy) + bottom * fy + .5))

        for qx, qy in ((0, 0), (22, 34), (23, 35), (127, 129), (232, 220), (255, 255)):
            for channel in range(3):
                total = sum(sample(x0 + (2 * qx + dx) * side / 512,
                                   y0 + (2 * qy + dy) * side / 512, channel)
                            for dy in (0, 1) for dx in (0, 1))
                self.assertEqual(int(image[channel, qy, qx]), (total + 2) // 4)
        white = np.full((8, 8, 3), 255, np.uint8)
        planes = _image_plane(white, (-1, -1, 8))
        self.assertEqual(int(planes[0, 0, 0]), 0)
        self.assertEqual(int(planes[0, 32, 32]), 64)
        self.assertEqual(int(planes[0, 64, 64]), 255)

    def test_linear_ramp_sampling_centers_and_affine_inverse(self):
        result = prepare_inputs(ramp(), [100, 100, 510, 510], self.points)
        self.assertEqual(result["crop"], (49, 49, 512))
        matrix = result["flow_from_source"].reshape(2, 3).astype(np.float64)
        inverse_linear = result["source_from_flow"].reshape(2, 2).astype(np.float64)
        np.testing.assert_array_equal(matrix, [[.5, 0, -24.75], [0, .5, -24.75]])
        for q in (np.array([125, 130]), np.array([150, 150]), np.array([175, 160])):
            source = 49 + (q + .25) * 2
            np.testing.assert_array_equal(matrix[:, :2] @ source + matrix[:, 2], q)
            np.testing.assert_array_equal(inverse_linear @ (q - matrix[:, 2]), source)
            np.testing.assert_array_equal(inverse_linear @ np.array([3, -7]), [6, -14])
            expected = np.floor([source[0] - 250 + .5, source[1] - 250 + .5,
                                 source.sum() - 550 + .5]).astype(np.float32) * INV_255
            np.testing.assert_array_equal(result["image"][:, q[1], q[0]], expected)

    def test_invalid_shape_dtype_finite_and_coordinates(self):
        for rgb in ([], np.zeros((31, 43), np.uint8), np.zeros((31, 43, 4), np.uint8),
                    self.rgb.astype(np.float32), np.zeros((0, 43, 3), np.uint8),
                    np.zeros((31, 0, 3), np.uint8)):
            with self.subTest(rgb_shape=np.shape(rgb)), self.assertRaises(ValueError):
                prepare_inputs(rgb, [0, 0, 20, 20], self.points)
        for bbox in ([], [[0, 0, 20, 20]], [0, 0, 20], [0, 0, 20, 20, 20],
                     [True] * 4, ["0", "0", "20", "20"], [0, 0, 0, 20],
                     [20, 0, 1, 20], [100, 100, 200, 200], [0, 0, 1, 1],
                     [np.nan, 0, 20, 20], [0, np.inf, 20, 20], [0, 0, 20, -np.inf],
                     [-2147483904, 0, 20, 20], [0, 0, 2147483648, 20]):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                prepare_inputs(self.rgb, bbox, self.points)
        for points in (self.points.tolist(), self.points.astype(np.float64), self.points[:16],
                       self.points[:, :2], np.zeros((1, 17, 3), np.float32)):
            with self.subTest(points_shape=np.shape(points)), self.assertRaises(ValueError):
                prepare_inputs(self.rgb, [0, 0, 20, 20], points)
        for axis in range(3):
            for value in (np.nan, np.inf, -np.inf):
                points = self.points.copy()
                points[0, axis] = value
                with self.subTest(axis=axis, value=value), self.assertRaises(ValueError):
                    prepare_inputs(self.rgb, [0, 0, 20, 20], points)
        for value in (2147483648, -2147483904, 100000000):
            points = self.points.copy()
            points[0, 0] = value
            with self.subTest(coordinate=value), self.assertRaises(ValueError):
                prepare_inputs(self.rgb, [0, 0, 3, 3], points)
        points = self.points.copy()
        points[5:7, 2] = np.finfo(np.float32).max
        with self.assertRaises(ValueError):
            prepare_inputs(self.rgb, [0, 0, 20, 20], points)


class PythonRustParityTests(unittest.TestCase):
    def test_shared_synthetic_fixture_all_values(self):
        rustc = shutil.which("rustc")
        self.assertIsNotNone(rustc, "rustc is required for the student deployment parity contract")
        QA.mkdir(parents=True, exist_ok=True)
        BUILD.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="cpu_", dir=QA))
        fixture = directory / "synthetic_inputs.bin"
        output = directory / "rust_outputs.bin"
        binary = BUILD / "body_shaping_v1_inputs_tests"
        cases = list(synthetic_cases())
        with fixture.open("wb") as handle:
            handle.write(b"PMBSI01\0" + struct.pack("<I", len(cases)))
            for _, rgb, bbox, points in cases:
                height, width = rgb.shape[:2]
                handle.write(struct.pack("<II", width, height))
                handle.write(np.asarray(bbox, dtype="<f4").tobytes())
                handle.write(points.astype("<f4").tobytes())
                handle.write(rgb.tobytes())
        sources = [Path(__file__).resolve(), ML / "train/body_shaping_inputs.py", RUST]
        receipt = {
            "version": VERSION, "status": "running", "device": "cpu",
            "python": platform.python_version(), "numpy": np.__version__,
            "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sources},
            "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
            "limits": {"image": 2e-7, "skeleton": 2e-7, "matrices": 1e-5, "u8_mismatches": 0},
            "commands": [], "cases": [],
        }
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", TMPDIR=str(directory),
                           PM_BODY_SHAPING_INPUT_FIXTURE=str(fixture),
                           PM_BODY_SHAPING_OUTPUT_FIXTURE=str(output))

        def run(command, log):
            receipt["commands"].append([str(part) for part in command])
            completed = subprocess.run(command, cwd=ROOT, env=environment,
                                       capture_output=True, text=True, timeout=120)
            (directory / log).write_text(completed.stdout + completed.stderr, encoding="utf-8")
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

        try:
            run([rustc, "--version"], "rust_version.log")
            run([rustc, "--edition=2021", "--crate-type=lib", "--deny=warnings", str(RUST),
                 "-o", str(BUILD / "libbody_shaping_v1_inputs.rlib")], "rust_library.log")
            run([rustc, "--edition=2021", "--test", "-O", str(RUST), "-o", str(binary)], "rust_build.log")
            run([str(binary), "--nocapture"], "rust_units.log")
            run([str(binary), "--ignored", "--exact", "tests::export_parity_fixture", "--nocapture"], "rust_fixture.log")
            content = output.read_bytes()
            self.assertEqual(content[:12], b"PMBSO01\0" + struct.pack("<I", len(cases)))
            offset = 12
            for name, rgb, bbox, points in cases:
                expected = prepare_inputs(rgb, bbox, points)
                crop = struct.unpack_from("<iii", content, offset)
                offset += 12
                self.assertEqual(crop, expected["crop"], name)
                row = {"name": name, "crop": crop, "max_abs": {}, "u8_mismatches": {}}
                receipt["cases"].append(row)
                for key in ("image", "skeleton", "flow_from_source", "source_from_flow"):
                    reference = expected[key]
                    size = reference.size
                    actual = np.frombuffer(content, dtype="<f4", count=size, offset=offset).reshape(reference.shape)
                    offset += size * 4
                    self.assertTrue(np.isfinite(actual).all(), f"{name}/{key}: non-finite Rust output")
                    maximum = float(np.max(np.abs(actual.astype(np.float64) - reference.astype(np.float64))))
                    row["max_abs"][key] = maximum
                    self.assertLessEqual(maximum, 2e-7 if key in ("image", "skeleton") else 1e-5, f"{name}/{key}")
                    if key in ("image", "skeleton"):
                        actual_u8 = np.rint(actual / INV_255).astype(np.uint8)
                        reference_u8 = np.rint(reference / INV_255).astype(np.uint8)
                        mismatches = int(np.count_nonzero(actual_u8 != reference_u8))
                        row["u8_mismatches"][key] = mismatches
                        self.assertEqual(mismatches, 0, f"{name}/{key}: different u8 values")
                # Store only synthetic student features; no photos, models or targets.
                np.savez(directory / f"python_{name}.npz", **expected)
            self.assertEqual(offset, len(content), "unexpected trailing Rust output")
            receipt["output_sha256"] = hashlib.sha256(content).hexdigest()
            receipt["status"] = "passed"
        except Exception as error:
            receipt["status"] = "failed"
            receipt["error"] = str(error)
            raise
        finally:
            (directory / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
            print(f"CPU input parity receipt: {directory.relative_to(ROOT) / 'receipt.json'}", flush=True)


if __name__ == "__main__":
    unittest.main()
