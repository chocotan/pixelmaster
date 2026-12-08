#!/usr/bin/env python3
"""CPU-only packaging checks with fixture binaries; no models or native builds."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("package_sdk", REPO / "scripts/package-sdk.py")
PACKAGE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PACKAGE)


class PackageSdkTest(unittest.TestCase):
    def test_workerless_distribution_and_existing_output_protection(self):
        build_tmp = REPO / "build/tmp"
        build_tmp.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="sdk-package-test-", dir=build_tmp) as directory:
            repo = Path(directory)
            files = [
                "rust/target/release/pixelmaster", "rust/target/release/libpm_sdk_capi.so",
                "rust/target/release/libpm_napi.so", "rust/pm-sdk-capi/include/pm_sdk.h",
                "rust/pm-sdk-capi/examples/render.c", "rust/pm-sdk-capi/examples/render.py",
                "sdk/README.md", "docs/08-模型来源与合规清单.md",
                "rust/pm-sdk-capi/README.md", "rust/pm-sdk-cli/README.md",
                "sdk/node/index.cjs", "sdk/node/index.d.ts", "sdk/node/package.json",
                "sdk/node/README.md", "sdk/node/examples/render.cjs", "sdk/node/test/session.test.cjs",
            ]
            for name in files:
                source = repo / name
                source.parent.mkdir(parents=True, exist_ok=True)
                source.write_text("fixture\n")
            (repo / "rust/pm-sdk").mkdir()
            (repo / "rust/pm-sdk/Cargo.toml").write_text('[package]\nversion = "0.1.0"\n')
            out = repo / "dist"
            with patch.object(PACKAGE, "__file__", str(repo / "scripts/package-sdk.py")), \
                    patch.object(sys, "argv", ["package-sdk.py", "--out", str(out)]), \
                    patch.object(PACKAGE.subprocess, "check_output", return_value=b'{}\n'), \
                    patch.object(PACKAGE.subprocess, "run") as run:
                PACKAGE.main()
                config = json.loads((out / "sdk.json").read_text())
                self.assertEqual(config, {"renderBackend": "wgpu", "backend": "cpu", "cacheDir": "cache"})
                self.assertFalse((out / "runtime").exists())
                self.assertEqual((out / "node/native/pm_napi.node").read_text(), "fixture\n")
                self.assertEqual(json.loads((out / "models-config.example.json").read_text())["backend"], "cpu")
                self.assertIn("node/native/pm_napi.node", json.loads((out / "SHA256SUMS.json").read_text()))
                run.assert_called_once()
                with self.assertRaises(SystemExit):
                    PACKAGE.main()
                self.assertEqual((out / "node/native/pm_napi.node").read_text(), "fixture\n")


if __name__ == "__main__":
    unittest.main()
