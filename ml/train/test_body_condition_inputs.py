"""CPU portable protocol checks. Artifacts only ml/build and ml/qa; no teacher."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from body_condition_inputs import VERSION, SIZE, TEMPLATE, INV_255, matrix_dest_to_source, prepare_inputs, sample_rgb96

ML = Path(__file__).resolve().parents[1]
ROOT = ML.parent
RUST = ROOT / "rust/pm-ai/src/body_condition_inputs.rs"
QA = ML / "qa/body_condition_v1/input_parity"
BUILD = ML / "build/body_condition_v1"


def gradient(width, height):
    y, x = np.indices((height, width))
    return np.stack(((3*x+5*y) % 256, (7*x+2*y+17) % 256,
                     (11*x+13*y+31) % 256), -1).astype(np.uint8)


def synthetic_cases():
    points = np.asarray(TEMPLATE, np.float32)
    yield "template", gradient(96, 96), points
    angle = 0.47
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    yield "roll", gradient(157, 131), (points @ rotation.T*1.3 + [28, -11]).astype(np.float32)
    yield "negative", gradient(83, 71), points - np.float32(60)
    yield "outside", gradient(41, 37), points + np.float32(600)
    yield "small", gradient(3, 2), points * np.float32(.03)
    yield "single", np.array([[[12, 34, 56]]], np.uint8), points
    yield "thin", gradient(1, 123), points
    y, x = np.indices((99, 103))
    chess = np.repeat((((x+y) % 2)*255)[..., None], 3, axis=2).astype(np.uint8)
    yield "chess", chess, points + np.float32(.375)
    rng = np.random.default_rng(71)
    for index in range(10):
        h, w = (int(n) for n in rng.integers(2, 150, 2))
        rgb = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
        points = (np.asarray(TEMPLATE)*rng.uniform(.02, 2.5) + rng.uniform(-150, 150, (5, 2))).astype(np.float32)
        yield f"random_{index}", rgb, points


class InputTests(unittest.TestCase):
    def test_protocol_shape_unchanged_and_rgb(self):
        rgb = gradient(97, 101)
        points = np.asarray(TEMPLATE, np.float32)
        original, old_points = rgb.copy(), points.copy()
        result = prepare_inputs(rgb, points)
        self.assertEqual(VERSION, "pm_body_condition_inputs_v1")
        self.assertEqual(result["image"].shape, (3, 96, 96))
        self.assertEqual(result["image"].dtype, np.float32)
        self.assertTrue(result["image"].flags.c_contiguous)
        self.assertEqual(result["matrix"].dtype, np.float32)
        np.testing.assert_array_equal(rgb, original)
        np.testing.assert_array_equal(points, old_points)
        result = prepare_inputs(np.array([[[12, 34, 56]]], np.uint8), points)
        np.testing.assert_array_equal(result["image"][:, 0, 0], np.array([12, 34, 56], np.float32)*INV_255)
        self.assertTrue((result["image"] == result["image"][:, :1, :1]).all())

    def test_closed_form_matches_independent_lstsq_and_inclusive_center(self):
        for name, rgb, points in synthetic_cases():
            q = points.astype(np.float32).copy()
            total = np.zeros(2, np.float32)
            for p in points:
                total = total + p
            q[3], q[2] = total/np.float32(5), (points[0]+points[1])*np.float32(.5)
            design, target = [], []
            for (x, y), (u, v) in zip(TEMPLATE, q):
                design.extend(([x, -y, 1, 0], [y, x, 0, 1]))
                target.extend((float(u), float(v)))
            a, b, tx, ty = np.linalg.lstsq(np.array(design), np.array(target), rcond=None)[0]
            scale = np.sqrt(a*a+b*b)
            linear = (96*scale-1)/95 * np.array([[a, -b], [b, a]])/scale
            center = np.array([a*48-b*48+tx, b*48+a*48+ty])
            expected = np.c_[linear, center-linear @ [47.5, 47.5]].astype(np.float32)
            h, w = rgb.shape[:2]
            for row, dim in enumerate((w, h)):
                orientation = np.float32(float(np.float32(np.float32(1)/np.float32(dim))) * float(np.float32(dim)))
                inv = np.float32(1/float(orientation))
                expected[row] = (float(inv)*expected[row].astype(np.float64)).astype(np.float32)
            actual = matrix_dest_to_source(points, w, h)
            np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=2e-5, err_msg=name)

    def test_pixel_scalar_oracle_integer_dest_clamp_and_half_up(self):
        rgb = gradient(19, 17)
        for _, _, points in list(synthetic_cases())[:5]:
            result = prepare_inputs(rgb, points)
            m = result["matrix"].astype(np.float64)
            for x, y in ((0, 0), (95, 95), (37, 12), (53, 81)):
                sx = min(max((m[0, 0]*x+m[0, 1]*y)+m[0, 2], 0), 18)
                sy = min(max((m[1, 0]*x+m[1, 1]*y)+m[1, 2], 0), 16)
                ix, iy = int(np.floor(sx)), int(np.floor(sy))
                fx, fy = sx-ix, sy-iy
                for c in range(3):
                    at = lambda xx, yy: int(rgb[yy, xx, c])
                    top = at(ix, iy)*(1-fx)+at(min(ix+1, 18), iy)*fx
                    bottom = at(ix, min(iy+1, 16))*(1-fx)+at(min(ix+1, 18), min(iy+1, 16))*fx
                    self.assertEqual(result["image_u8"][c, y, x], int(np.floor(top*(1-fy)+bottom*fy+.5)))
        image = np.array([[[0, 0, 0], [1, 1, 1]]], np.uint8)
        matrix = np.array([[0, 0, .5], [0, 0, 0]], np.float32)
        self.assertTrue((sample_rgb96(image, matrix) == 1).all())

    def test_invalid_inputs(self):
        rgb, points = gradient(19, 17), np.array(TEMPLATE, np.float32)
        for bad in ([], rgb.astype(np.float32), rgb[:, :, :2], np.zeros((0, 19, 3), np.uint8)):
            with self.subTest(image=np.shape(bad)), self.assertRaises(ValueError):
                prepare_inputs(bad, points)
        bad_points = [[], [True]*5, np.zeros((5, 3)), [["1", "2"]]*5,
                      np.full((5, 2), 3, np.float32), np.full((5, 2), .3, np.float32)]
        for value in (np.nan, np.inf, -np.inf, np.finfo(np.float32).max, 1e100):
            bad_points.append(np.full((5, 2), value))
        for bad in bad_points:
            with self.subTest(points=bad), self.assertRaises(ValueError):
                prepare_inputs(rgb, bad)
        for width, height in ((0, 10), (10, -1), (True, 10), (2**31, 10), (3.0, 10)):
            with self.subTest(dim=(width, height)), self.assertRaises(ValueError):
                matrix_dest_to_source(points, width, height)

    def test_rust_cross_language_exact_pixels(self):
        rustc = shutil.which("rustc")
        self.assertIsNotNone(rustc, "rustc required for protocol verification")
        QA.mkdir(parents=True, exist_ok=True)
        BUILD.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="cpu_", dir=QA))
        fixture, output = directory/"input.bin", directory/"output.bin"
        cases = list(synthetic_cases())
        self.assertGreaterEqual(len(cases), 15)
        with fixture.open("wb") as handle:
            handle.write(b"PMBCI01\0"+struct.pack("<I", len(cases)))
            for _, rgb, points in cases:
                h, w = rgb.shape[:2]
                handle.write(struct.pack("<II", w, h))
                handle.write(np.asarray(points, dtype="<f4").tobytes())
                handle.write(rgb.tobytes())
        binary = BUILD/"body_condition_inputs_tests"
        receipt = {"version": VERSION, "status": "running", "device": "cpu", "threads": 2,
                   "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (Path(__file__), ML/"train/body_condition_inputs.py", RUST)}, "cases": []}
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
                           TMPDIR=str(directory), PM_CONDITION_INPUT_FIXTURE=str(fixture),
                           PM_CONDITION_OUTPUT_FIXTURE=str(output))
        commands = [[rustc, "--edition=2021", "--crate-type=lib", "--deny=warnings", str(RUST),
                     "-o", str(BUILD/"libbody_condition_inputs.rlib")],
                    [rustc, "--edition=2021", "--test", "-O", str(RUST), "-o", str(binary)],
                    [str(binary), "--test-threads=2"],
                    [str(binary), "--ignored", "--exact", "tests::export_parity_fixture", "--test-threads=1"]]
        try:
            for index, command in enumerate(commands):
                completed = subprocess.run(command, env=environment, capture_output=True, text=True, timeout=60)
                (directory/f"command_{index}.log").write_text(completed.stdout+completed.stderr)
                self.assertEqual(completed.returncode, 0, completed.stdout+completed.stderr)
            data = output.read_bytes()
            self.assertEqual(data[:12], b"PMBCO01\0"+struct.pack("<I", len(cases)))
            offset, count = 12, 3*SIZE*SIZE
            for name, rgb, points in cases:
                expected = prepare_inputs(rgb, points)
                matrix = np.frombuffer(data, "<f4", 6, offset).reshape(2, 3)
                offset += 24
                pixels = np.frombuffer(data, np.uint8, count, offset).reshape(3, SIZE, SIZE)
                offset += count
                image = np.frombuffer(data, "<f4", count, offset).reshape(3, SIZE, SIZE)
                offset += count*4
                np.testing.assert_array_equal(matrix, expected["matrix"], err_msg=name)
                mismatches = int(np.count_nonzero(pixels != expected["image_u8"]))
                error = float(np.max(np.abs(image-expected["image"])))
                self.assertEqual(mismatches, 0, name)
                self.assertTrue(np.isfinite(image).all(), name)
                self.assertLessEqual(error, 2e-7, name)
                receipt["cases"].append({"name": name, "u8_mismatches": mismatches, "max_f32_abs": error})
            self.assertEqual(offset, len(data))
            receipt.update(status="passed", commands=commands, fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest())
        except Exception as error:
            receipt.update(status="failed", error=str(error))
            raise
        finally:
            (directory/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n")
            print(f"Condition CPU input receipt: {directory.relative_to(ROOT)}/receipt.json", flush=True)


if __name__ == "__main__":
    unittest.main()
