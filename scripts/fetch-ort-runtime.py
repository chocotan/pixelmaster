#!/usr/bin/env python3
"""Download official Microsoft ONNX Runtime C-API shared libraries from NuGet."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

ORT_VERSION = "1.32.0"

PACKAGES = {
    "linux": (
        "microsoft.ml.onnxruntime.gpu.linux",
        "runtimes/linux-x64/native/",
        (".so",),
    ),
    "windows": (
        "microsoft.ml.onnxruntime.gpu.windows",
        "runtimes/win-x64/native/",
        (".dll",),
    ),
    "macos": (
        "microsoft.ml.onnxruntime",
        "runtimes/osx-arm64/native/",
        (".dylib",),
    ),
}


def fetch_ort(platform: str, out_dir: Path, version: str = ORT_VERSION) -> Path:
    pkg, prefix, exts = PACKAGES[platform]
    url = f"https://api.nuget.org/v3-flatcontainer/{pkg}/{version}/{pkg}.{version}.nupkg"
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="ort-fetch-") as tmp:
        nupkg = Path(tmp) / f"{pkg}.zip"
        print(f"[ort] Downloading {url} ...", flush=True)
        urllib.request.urlretrieve(url, nupkg)

        extracted: list[Path] = []
        with zipfile.ZipFile(nupkg, "r") as zf:
            for info in zf.infolist():
                if not info.filename.startswith(prefix) or info.is_dir():
                    continue
                name = Path(info.filename).name
                if not any(ext in name for ext in exts):
                    continue
                # Skip TensorRT provider; keep core + shared + CUDA/CoreML providers.
                if "tensorrt" in name.lower():
                    continue
                dst = out_dir / name
                with zf.open(info, "r") as src, dst.open("wb") as out:
                    shutil.copyfileobj(src, out, 1 << 20)
                if platform != "windows":
                    os.chmod(dst, 0o755)
                extracted.append(dst)
                print(
                    f"[ort]   extracted {dst.name} ({dst.stat().st_size / 1048576:.1f} MiB)",
                    flush=True,
                )

    if not extracted:
        raise RuntimeError(f"No ONNX Runtime libraries found under {prefix} in {pkg} {version}")

    # Ensure canonical entry filename exists (libonnxruntime.so / libonnxruntime.dylib / onnxruntime.dll).
    if platform == "linux" and not (out_dir / "libonnxruntime.so").exists():
        versioned = sorted(out_dir.glob("libonnxruntime.so.*"))
        if versioned:
            shutil.copy2(versioned[-1], out_dir / "libonnxruntime.so")
    elif platform == "macos" and not (out_dir / "libonnxruntime.dylib").exists():
        versioned = sorted(out_dir.glob("libonnxruntime.[0-9]*.dylib"))
        if versioned:
            shutil.copy2(versioned[-1], out_dir / "libonnxruntime.dylib")

    entry_name = {
        "linux": "libonnxruntime.so",
        "macos": "libonnxruntime.dylib",
        "windows": "onnxruntime.dll",
    }[platform]
    entry_path = out_dir / entry_name
    if not entry_path.is_file():
        raise RuntimeError(f"Missing ONNX Runtime core library {entry_name} in {pkg} {version}")

    print(f"[ort] ONNX Runtime {version} ({platform}) ready in {out_dir}", flush=True)
    return entry_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--platform", choices=["linux", "macos", "windows"], required=True)
    ap.add_argument("--version", default=ORT_VERSION)
    ap.add_argument("--out", required=True, help="Output directory for ONNX Runtime libraries")
    args = ap.parse_args()
    fetch_ort(args.platform, Path(args.out), args.version)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
