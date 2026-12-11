"""CPU-only local rectangle input units, strict Rust parity and executor checks.

Run: CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
    -s ml/train -p test_body_shaping_local_inputs.py -v

No models, private teacher code or GPU load. Synthetic fixtures/logs/receipts stay
in ml/qa/body_shaping_v1/local_input_parity; all build products stay in
ml/build/body_shaping_v1. Cargo/rustc run sequentially, with at most two jobs.
The Cargo harness references on-disk Rust modules, never generated Rust source.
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

from body_shaping_local_inputs import VERSION, HEIGHT, WIDTH, _image_plane, prepare_inputs

ROOT = Path(__file__).resolve().parents[2]
ML = ROOT / "ml"
RUST = ROOT / "rust/pm-ai/src/body_shaping_local_v1_inputs.rs"
EXECUTOR = ROOT / "rust/pm-ai/src/body_shaping_local_v1.rs"
QA = ML / "qa/body_shaping_v1/local_input_parity"
BUILD = ML / "build/body_shaping_v1"
INV_255 = np.float32(1.0 / 255.0)


def gradient(width: int, height: int) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.int32)
    return np.stack(((3*x+5*y) % 256, (7*x+2*y+17) % 256,
                     (11*x+13*y+31) % 256), axis=-1).astype(np.uint8)


def synthetic_cases():
    yield "negative_clipped_rect", gradient(98, 84), [-12.9, -8.1, 100.9, 88.9]
    yield "odd_bbox", gradient(99, 87), [3.99, 6.01, 82.99, 77.99]
    yield "continuous_bounds", gradient(4, 3), [-.9, -.9, 4.9, 3.9]
    yield "single_pixel", gradient(5, 4), [2.9, 1.9, 3.9, 2.9]
    yield "thin_vertical", gradient(1, 1001), [0, 0, 1, 1001]
    yield "thin_horizontal", gradient(1001, 1), [0, 0, 1001, 1]
    yield "rounded_axis_ratio", gradient(1010, 350), [3, 7, 1004, 340]
    yield "tall_body_rect", gradient(401, 1003), [17, 9, 350, 1010]
    y, x = np.indices((512, 384), dtype=np.int32)
    rgb = np.stack((x % 256, y % 256, ((x+y) % 2)*255), axis=-1).astype(np.uint8)
    yield "native_resolution_rows", rgb, [0, 0, 384, 512]
    rgb = np.zeros((2, 768, 3), np.uint8)
    rgb[:, 1::2] = 1
    yield "half_up_ties", rgb, [0, 0, 768, 2]
    rng = np.random.default_rng(4201)
    for index in range(5):
        rgb = rng.integers(0, 256, size=(int(rng.integers(3, 180)), int(rng.integers(3, 160)), 3), dtype=np.uint8)
        height, width = rgb.shape[:2]
        yield f"random_{index}", rgb, [1.8, -.9, width-.01, height-.01]


def geometry(prepared):
    """Both affines use the returned f32 axis steps, as real consumers do."""
    sx, sy = (float(value) for value in prepared["source_from_mask"])
    x0, y0 = (float(value) for value in prepared["roi_origin"])
    return np.array([sx, sy, x0, y0,
                     1/sx, 0, -x0/sx, 0, 1/sy, -y0/sy,
                     sx, 0, x0, 0, sy, y0], np.float32)


class LocalInputTests(unittest.TestCase):
    def test_version_shapes_geometry_and_unchanged_inputs(self):
        rgb = gradient(43, 31)
        bbox = np.array([-9.8, 1.9, 43.9, 23.9], np.float32)
        original, original_bbox = rgb.copy(), bbox.copy()
        result = prepare_inputs(rgb, bbox)
        self.assertEqual(VERSION, "pm_body_shaping_local_inputs_v1")
        self.assertEqual(result["crop"], (0, 1, 43, 22))
        self.assertEqual((result["mask_width"], result["mask_height"]), (43, 22))
        np.testing.assert_array_equal(result["source_from_mask"], [1, 1])
        np.testing.assert_array_equal(result["roi_origin"], [0, 1])
        image = result["image"]
        self.assertEqual(image.shape, (3, 512, 384))
        self.assertEqual(image.dtype, np.float32)
        self.assertTrue(image.flags.c_contiguous)
        self.assertTrue(np.isfinite(image).all() and (image >= 0).all() and (image <= 1).all())
        np.testing.assert_array_equal(rgb, original)
        np.testing.assert_array_equal(bbox, original_bbox)

    def test_rect_truncation_mask_rounding_and_no_upscale(self):
        rgb = gradient(43, 31)
        for box, crop in (([2.9, 3.8, 13.9, 18.9], (2, 3, 11, 15)),
                          ([0, 0, 1, 1], (0, 0, 1, 1)),
                          ([1, 2, 43.99, 31.99], (1, 2, 42, 29))):
            result = prepare_inputs(rgb, box)
            self.assertEqual(result["crop"], crop)
            self.assertEqual((result["mask_width"], result["mask_height"]), crop[2:])
        result = prepare_inputs(gradient(1010, 350), [3, 7, 1004, 340])
        self.assertEqual(result["crop"], (3, 7, 1001, 333))
        self.assertEqual((result["mask_width"], result["mask_height"]), (512, 170))
        np.testing.assert_array_equal(result["source_from_mask"], np.array([1001/512, 333/170], np.float32))
        self.assertNotEqual(*result["source_from_mask"])
        result = prepare_inputs(gradient(1, 10000), [0, 0, 1, 10000])
        self.assertEqual((result["mask_width"], result["mask_height"]), (1, 512))

    def test_half_pixel_scalar_oracle_crop_clamp_and_u8_rounding(self):
        rgb = gradient(19, 17)
        result = prepare_inputs(rgb, [3.9, 2.9, 13.9, 15.9])
        x0, y0, w, h = result["crop"]
        actual = np.rint(result["image"] / INV_255).astype(np.uint8)
        for x, y in ((0, 0), (383, 511), (127, 255), (23, 35), (332, 400)):
            sx = min(max(x0+(x+.5)*w/384-.5, x0), x0+w-1)
            sy = min(max(y0+(y+.5)*h/512-.5, y0), y0+h-1)
            ix, iy = int(np.floor(sx)), int(np.floor(sy))
            nx, ny = min(ix+1, x0+w-1), min(iy+1, y0+h-1)
            fx, fy = sx-ix, sy-iy
            for c in range(3):
                top = int(rgb[iy, ix, c])*(1-fx) + int(rgb[iy, nx, c])*fx
                bottom = int(rgb[ny, ix, c])*(1-fx) + int(rgb[ny, nx, c])*fx
                self.assertEqual(actual[c, y, x], int(np.floor(top*(1-fy)+bottom*fy+.5)))
        rgb = np.full((4, 4, 3), 255, np.uint8)
        rgb[1:3, 1:3] = 17
        self.assertTrue((prepare_inputs(rgb, [1, 1, 3, 3])["image"] == np.float32(17)*INV_255).all())
        rgb = np.zeros((1, 768, 3), np.uint8)
        rgb[:, 1::2] = 1
        self.assertTrue((_image_plane(rgb, (0, 0, 768, 1)) == 1).all())

    def test_all_native_512_rows_retained_and_no_external_normalization(self):
        rgb = gradient(384, 512)
        expected = np.moveaxis(rgb, -1, 0).astype(np.float32)*INV_255
        np.testing.assert_array_equal(prepare_inputs(rgb, [0, 0, 384, 512])["image"], expected)
        rgb = np.array([[[12, 34, 56]]], np.uint8)
        image = prepare_inputs(rgb, [0, 0, 1, 1])["image"]
        np.testing.assert_array_equal(image[:, 0, 0], rgb[0, 0].astype(np.float32)*INV_255)
        self.assertTrue((image == image[:, :1, :1]).all())

    def test_invalid_shape_dtype_finite_bbox_and_range(self):
        rgb = gradient(43, 31)
        for bad in ([], np.zeros((31, 43), np.uint8), np.zeros((31, 43, 4), np.uint8),
                    rgb.astype(np.float32), np.zeros((0, 43, 3), np.uint8), np.zeros((31, 0, 3), np.uint8)):
            with self.subTest(shape=np.shape(bad)), self.assertRaises(ValueError):
                prepare_inputs(bad, [0, 0, 20, 20])
        for bbox in ([], [[0, 0, 20, 20]], [0, 0, 20], [0, 0, 20, 20, 20],
                     [True]*4, ["0", "0", "20", "20"], [0, 0, 0, 20],
                     [20, 0, 1, 20], [100, 100, 200, 200], [np.nan, 0, 20, 20],
                     [0, np.inf, 20, 20], [0, 0, 20, -np.inf],
                     [-2147483904, 0, 20, 20], [0, 0, 2147483648, 20]):
            with self.subTest(bbox=bbox), self.assertRaises(ValueError):
                prepare_inputs(rgb, bbox)


class PythonRustLocalParityTests(unittest.TestCase):
    def test_synthetic_inputs_and_cpu_executor(self):
        rustc, cargo = shutil.which("rustc"), shutil.which("cargo")
        self.assertIsNotNone(rustc, "rustc is required for local input parity")
        self.assertIsNotNone(cargo, "cargo is required for the isolated executor CPU tests")
        QA.mkdir(parents=True, exist_ok=True)
        BUILD.mkdir(parents=True, exist_ok=True)
        directory = Path(tempfile.mkdtemp(prefix="cpu_", dir=QA))
        fixture, output = directory/"synthetic_inputs.bin", directory/"rust_outputs.bin"
        binary = BUILD/"body_shaping_local_v1_inputs_tests"
        cases = list(synthetic_cases())
        with fixture.open("wb") as handle:
            handle.write(b"PMBLI01\0" + struct.pack("<I", len(cases)))
            for _, rgb, bbox in cases:
                height, width = rgb.shape[:2]
                handle.write(struct.pack("<II", width, height))
                handle.write(np.asarray(bbox, dtype="<f4").tobytes())
                handle.write(rgb.tobytes())
        sources = [Path(__file__).resolve(), ML/"train/body_shaping_local_inputs.py", RUST, EXECUTOR,
                   ROOT/"rust/pm-ai/src/session.rs", ROOT/"rust/pm-ai/src/model_manifest.rs"]
        protected = [ML/"train/body_shaping_inputs.py", ROOT/"rust/pm-ai/src/body_shaping_v1_inputs.rs"]
        hashes = lambda paths: {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}
        receipt = {"version": VERSION, "status": "running", "device": "cpu", "jobs": 2,
                   "python": platform.python_version(), "numpy": np.__version__,
                   "source_sha256": hashes(sources), "protected_sha256": hashes(protected),
                   "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
                   "limits": {"image": 2e-7, "matrices": 1e-5, "u8_mismatches": 0},
                   "commands": [], "cases": [], "model_loaded": False,
                   "production_registration_verified": False}
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", PM_AI_CPU="1", CARGO_BUILD_JOBS="2",
                           TMPDIR=str(directory), CARGO_TARGET_DIR=str(BUILD/"local_executor_target"),
                           PM_BODY_SHAPING_LOCAL_INPUT_FIXTURE=str(fixture),
                           PM_BODY_SHAPING_LOCAL_OUTPUT_FIXTURE=str(output))

        def run(command, log):
            receipt["commands"].append([str(part) for part in command])
            completed = subprocess.run(command, cwd=ROOT, env=environment, capture_output=True,
                                       text=True, timeout=240)
            (directory/log).write_text(completed.stdout+completed.stderr, encoding="utf-8")
            self.assertEqual(completed.returncode, 0, completed.stdout+completed.stderr)

        try:
            run([rustc, "--version"], "rust_version.log")
            run([rustc, "--edition=2021", "--crate-type=lib", "--deny=warnings", str(RUST),
                 "-o", str(BUILD/"libbody_shaping_local_v1_inputs.rlib")], "rust_library.log")
            run([rustc, "--edition=2021", "--test", "-O", str(RUST), "-o", str(binary)], "rust_build.log")
            run([str(binary), "--test-threads=2", "--nocapture"], "rust_units.log")
            run([str(binary), "--ignored", "--exact", "tests::export_parity_fixture", "--nocapture"], "rust_fixture.log")
            content = output.read_bytes()
            self.assertEqual(content[:12], b"PMBLO01\0"+struct.pack("<I", len(cases)))
            offset = 12
            for name, rgb, bbox in cases:
                expected = prepare_inputs(rgb, bbox)
                crop = struct.unpack_from("<iiii", content, offset)
                offset += 16
                sizes = struct.unpack_from("<II", content, offset)
                offset += 8
                self.assertEqual(crop, expected["crop"], name)
                self.assertEqual(sizes, (expected["mask_width"], expected["mask_height"]), name)
                mapping = np.frombuffer(content, dtype="<f4", count=16, offset=offset)
                offset += 64
                matrix_error = float(np.max(np.abs(mapping.astype(np.float64)-geometry(expected).astype(np.float64))))
                self.assertLessEqual(matrix_error, 1e-5, name)
                length = 3*HEIGHT*WIDTH
                actual_u8 = np.frombuffer(content, dtype=np.uint8, count=length, offset=offset).reshape(3, HEIGHT, WIDTH)
                offset += length
                expected_u8 = _image_plane(rgb, crop)
                mismatches = int(np.count_nonzero(actual_u8 != expected_u8))
                self.assertEqual(mismatches, 0, name)
                actual = np.frombuffer(content, dtype="<f4", count=length, offset=offset).reshape(3, HEIGHT, WIDTH)
                offset += length*4
                image_error = float(np.max(np.abs(actual.astype(np.float64)-expected["image"].astype(np.float64))))
                self.assertTrue(np.isfinite(actual).all())
                self.assertLessEqual(image_error, 2e-7, name)
                np.testing.assert_array_equal(np.rint(actual/INV_255).astype(np.uint8), expected_u8)
                receipt["cases"].append({"name": name, "crop": crop, "mask_size": sizes,
                                         "max_image_abs": image_error, "max_matrix_abs": matrix_error,
                                         "u8_mismatches": mismatches})
            self.assertEqual(offset, len(content), "unexpected trailing Rust output")
            # This manifest only references existing files. No Rust program is emitted by Python.
            manifest = directory/"Cargo.toml"
            manifest.write_text(
                '[package]\nname = "pm-body-shaping-local-cpu-tests"\nversion = "0.0.0"\nedition = "2021"\n'
                '[workspace]\n[lib]\npath = '+json.dumps(os.path.relpath(EXECUTOR, directory))+'\n'
                '[dependencies]\nanyhow = "1"\n'
                'image = { version = "0.25", default-features = false }\n'
                'ort = { version = "=2.0.0-rc.13", features = ["load-dynamic", "ndarray", "cuda"] }\n'
                'serde = { version = "1", features = ["derive"] }\nserde_json = "1"\nsha2 = "0.10"\n',
                encoding="utf-8")
            shutil.copyfile(ROOT/"rust/Cargo.lock", directory/"Cargo.lock")
            run([cargo, "test", "--offline", "--jobs", "2", "--manifest-path", str(manifest),
                 "--lib", "--", "--test-threads=2", "--nocapture"], "rust_executor_units.log")
            self.assertEqual(hashes(protected), receipt["protected_sha256"], "house flow inputs changed during verification")
            receipt["output_sha256"] = hashlib.sha256(content).hexdigest()
            receipt["status"] = "passed"
        except Exception as error:
            receipt["status"], receipt["error"] = "failed", str(error)
            raise
        finally:
            (directory/"receipt.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
            print(f"CPU local input/executor receipt: {directory.relative_to(ROOT)/'receipt.json'}", flush=True)


if __name__ == "__main__":
    unittest.main()
