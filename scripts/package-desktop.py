#!/usr/bin/env python3
"""Build and package a self-contained PixelMaster desktop release (Linux / macOS / Windows)."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform as py_platform
import re
import shutil
import struct
import subprocess
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent
APP_ICON_PATH = SCRIPTS_DIR / "assets" / "pixelmaster.png"
GITHUB_ASSET_LIMIT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB GitHub Release per-file limit

APPRUN_SCRIPT = """#!/bin/sh
set -eu

HERE="$(dirname "$(readlink -f "$0")")"
BIN_DIR="$HERE/usr/bin"
MODELS_DIR="$BIN_DIR/models"
ORT_LIB_DIR="$MODELS_DIR/onnxruntime-gpu/lib"

if [ -d "$MODELS_DIR" ]; then
    export PM_MODELS="${PM_MODELS:-$MODELS_DIR}"
    if [ -d "$MODELS_DIR/retouch" ]; then
        export PM_RETOUCH_MODELS="${PM_RETOUCH_MODELS:-$MODELS_DIR}"
    fi
fi

if [ -d "$BIN_DIR/assets" ]; then
    export PM_ASSETS="${PM_ASSETS:-$BIN_DIR/assets}"
fi

if [ -f "$ORT_LIB_DIR/libonnxruntime.so" ]; then
    export ORT_DYLIB_PATH="${ORT_DYLIB_PATH:-$ORT_LIB_DIR/libonnxruntime.so}"
fi

EXTRA_LIB_PATH=""
if [ -d "$BIN_DIR/lib" ]; then
    EXTRA_LIB_PATH="$BIN_DIR/lib"
fi
if [ -d "$ORT_LIB_DIR" ]; then
    EXTRA_LIB_PATH="${EXTRA_LIB_PATH:+$EXTRA_LIB_PATH:}$ORT_LIB_DIR"
fi
if [ -n "$EXTRA_LIB_PATH" ]; then
    export LD_LIBRARY_PATH="$EXTRA_LIB_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

exec "$BIN_DIR/pm-desktop" "$@"
"""

DESKTOP_ENTRY = """[Desktop Entry]
Type=Application
Name=PixelMaster Studio
Comment=Native Rust RAW darkroom and local AI portrait workbench
Exec=pm-desktop %F
Icon=pixelmaster
Terminal=false
Categories=Graphics;Photography;
MimeType=image/jpeg;image/png;image/tiff;image/x-sony-arw;image/x-canon-cr2;image/x-canon-cr3;image/x-nikon-nef;image/x-adobe-dng;
"""


def _load_helper(filename: str):
    path = SCRIPTS_DIR / filename
    spec = importlib.util.spec_from_file_location(path.stem.replace("-", "_"), path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load helper module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@dataclass(frozen=True)
class PlatformSpec:
    name: str
    arch: str
    rust_target: str
    exe_name: str
    archive_ext: str
    host_system: str


PLATFORMS: dict[str, PlatformSpec] = {
    "linux": PlatformSpec(
        name="linux",
        arch="x64",
        rust_target="x86_64-unknown-linux-gnu",
        exe_name="pm-desktop",
        archive_ext=".AppImage",
        host_system="Linux",
    ),
    "macos": PlatformSpec(
        name="macos",
        arch="arm64",
        rust_target="aarch64-apple-darwin",
        exe_name="pm-desktop",
        archive_ext=".tar.gz",
        host_system="Darwin",
    ),
    "windows": PlatformSpec(
        name="windows",
        arch="x64",
        rust_target="x86_64-pc-windows-msvc",
        exe_name="pm-desktop.exe",
        archive_ext=".zip",
        host_system="Windows",
    ),
}


def output(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True, encoding="utf-8").strip()


def write_notices(staging: Path, packages: list[dict]) -> Path:
    shutil.copyfile(ROOT / "LICENSE", staging / "LICENSE")
    directory = staging / "notices"
    directory.mkdir(exist_ok=True)
    for name in ("algorithm-MIT.txt", "icons-ISC.txt"):
        shutil.copyfile(ROOT / "docs/technical/licenses" / name, directory / name)

    rows = ["crate\tversion\tdeclared license\tcollected files"]
    for package in sorted(packages, key=lambda p: p["id"]):
        if not package["source"]:
            continue
        source = Path(package["manifest_path"]).parent
        dest = directory / f"{package['name']}-{package['version']}"
        names = []
        for path in sorted(source.iterdir()):
            if not path.name.upper().startswith(
                ("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")
            ):
                continue
            if path.is_file() and not path.is_symlink():
                dest.mkdir(exist_ok=True)
                shutil.copyfile(path, dest / path.name)
                names.append(path.name)
        rows.append(
            "\t".join((package["name"], package["version"], package["license"] or "", ", ".join(names)))
        )
    (directory / "cargo-dependencies.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    turbo = next((p for p in packages if p["name"] == "turbojpeg-sys"), None)
    if turbo is not None:
        upstream = Path(turbo["manifest_path"]).parent / "libjpeg-turbo"
        if upstream.is_dir():
            (directory / "libjpeg-turbo").mkdir(exist_ok=True)
            for name in ("LICENSE.md", "README.ijg"):
                src = upstream / name
                if src.is_file():
                    shutil.copyfile(src, directory / "libjpeg-turbo" / name)
    return directory


def stage_film_luts(payload_root: Path) -> None:
    source = ROOT / "assets" / "luts"
    manifest = source / "manifest.json"
    bundle = source / "film_luts_v1.pmlut"
    if not manifest.exists() and not bundle.exists():
        print("[pack] WARNING: no assets/luts catalog; built-in film LUTs will be unavailable", flush=True)
        return
    if not manifest.is_file() or not bundle.is_file():
        raise RuntimeError(f"Incomplete built-in film catalog: need both {manifest} and {bundle}")

    dest = payload_root / "assets" / "luts"
    dest.mkdir(parents=True, exist_ok=True)
    for src in (manifest, bundle):
        shutil.copyfile(src, dest / src.name)
    meta = json.loads((dest / manifest.name).read_text(encoding="utf-8"))
    staged = dest / bundle.name
    with staged.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if (meta.get("bundle_file") != bundle.name or meta.get("bundle_bytes") != staged.stat().st_size
            or meta.get("bundle_sha256") != digest):
        raise RuntimeError(f"Built-in film LUT filename, size or SHA-256 mismatch: {staged}")
    with staged.open("rb") as stream:
        header = stream.read(24)
    entries = meta["luts"]
    count, edge = meta["count"], meta["edge"]
    if (not entries or len(entries) != count or not 2 <= edge <= 65 or meta["schema_version"] != 1
            or header != struct.pack("<8s4I", b"PMLUT001", count, edge, 1, count * edge**3 * 6)):
        raise RuntimeError(f"Invalid built-in film LUT manifest or bundle header: {staged}")
    print(f"[pack] Verified {count} built-in film LUTs (SHA-256 {digest})", flush=True)


def write_readme(
    staging: Path,
    spec: PlatformSpec,
    version: str,
    bundle_models: bool,
    bundled_deps: list[str],
    ort_version: str,
) -> None:
    commit = output("git", "rev-parse", "HEAD")
    rustc_ver = output("rustc", "--version")
    run_hint = {
        "linux": f"Run chmod +x PixelMaster-{version}-linux-x64.AppImage && ./PixelMaster-{version}-linux-x64.AppImage\n"
        "in a graphical X11 or Wayland session with a Vulkan driver.\n"
        "Pass --appimage-extract-and-run if FUSE is unavailable.\n"
        "Install fontconfig and a CJK font (e.g. Noto Sans CJK) for Chinese UI text.",
        "macos": "Run ./pm-desktop on macOS Apple Silicon (Metal; CoreML where supported).",
        "windows": "Run pm-desktop.exe on Windows 10/11 x64 (DirectX 12 / Vulkan).\n"
        "CUDA acceleration is optional and requires a compatible NVIDIA driver, CUDA and cuDNN runtime; "
        "otherwise use an available provider or CPU.",
    }[spec.name]
    model_line = (
        f"Includes bundled AI models and ONNX Runtime {ort_version} under models/ for out-of-the-box AI editing."
        if bundle_models
        else "Model-free build: download models separately from https://huggingface.co/chocotan2026/pixelmaster."
    )
    lines = [
        f"PixelMaster Studio {version} ({spec.name}-{spec.arch})",
        f"Source commit: {commit}",
        f"Built with: {rustc_ver}",
        "",
        run_hint,
        model_line,
        "",
        "This software is licensed under GPL-3.0 (see LICENSE and notices/).",
        "Based in part on the work of the Independent JPEG Group (libjpeg-turbo) and LibRaw.",
        "Bundled native runtime libraries:",
        *(f"  - {dep}" for dep in bundled_deps),
        "",
    ]
    (staging / "README.txt").write_text("\n".join(lines), encoding="utf-8")


def resolve_appimagetool(explicit: Path | None = None) -> Path:
    candidate = explicit
    if candidate is None:
        env_tool = os.environ.get("APPIMAGETOOL")
        if env_tool:
            candidate = Path(env_tool)
        else:
            found = shutil.which("appimagetool")
            if found:
                candidate = Path(found)
    if candidate is None:
        raise SystemExit(
            "appimagetool is required for Linux .AppImage packaging. "
            "Install appimagetool or pass --appimagetool / set APPIMAGETOOL."
        )
    resolved = candidate.expanduser().resolve()
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise SystemExit(f"appimagetool is not an executable file: {resolved}")
    return resolved


def is_appimage_binary(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            header = fh.read(16)
    except OSError:
        return False
    if len(header) >= 11 and header[:4] == b"\x7fELF" and header[8:11] in (b"AI\x01", b"AI\x02"):
        return True
    return path.name.endswith(".AppImage")


def prepare_linux_appdir(appdir: Path, icon_path: Path) -> Path:
    if not icon_path.is_file():
        raise SystemExit(f"Missing Linux AppImage icon asset: {icon_path}")
    bin_dir = appdir / "usr" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    apprun = appdir / "AppRun"
    apprun.write_text(APPRUN_SCRIPT, encoding="utf-8", newline="\n")
    os.chmod(apprun, 0o755)

    desktop = appdir / "pixelmaster.desktop"
    desktop.write_text(DESKTOP_ENTRY, encoding="utf-8", newline="\n")
    apps_dir = appdir / "usr" / "share" / "applications"
    apps_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(desktop, apps_dir / "pixelmaster.desktop")

    root_icon = appdir / "pixelmaster.png"
    shutil.copyfile(icon_path, root_icon)
    icons_dir = appdir / "usr" / "share" / "icons" / "hicolor" / "256x256" / "apps"
    icons_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(icon_path, icons_dir / "pixelmaster.png")
    dir_icon = appdir / ".DirIcon"
    if not os.path.lexists(dir_icon):
        os.symlink("pixelmaster.png", dir_icon)
    return bin_dir


def create_appimage(appdir: Path, archive_path: Path, appimagetool: Path, comp: str = "zstd") -> None:
    print(f"[pack] Creating {archive_path.name} with {appimagetool} (comp={comp}) ...", flush=True)
    tool_env = os.environ.copy()
    tool_env["ARCH"] = "x86_64"
    cmd = [str(appimagetool)]
    if is_appimage_binary(appimagetool):
        tool_env["APPIMAGE_EXTRACT_AND_RUN"] = "1"
        cmd.append("--appimage-extract-and-run")
    cmd.extend(["--no-appstream", "--comp", comp])
    if comp == "zstd":
        cmd.extend(["--mksquashfs-opt", "-Xcompression-level", "--mksquashfs-opt", "3"])
    elif comp == "gzip":
        cmd.extend(["--mksquashfs-opt", "-Xcompression-level", "--mksquashfs-opt", "1"])

    with tempfile.TemporaryDirectory(dir=archive_path.parent) as tmp:
        candidate = Path(tmp) / archive_path.name
        subprocess.run([*cmd, str(appdir), str(candidate)], env=tool_env, check=True)
        os.chmod(candidate, 0o755)
        candidate.replace(archive_path)

    size = archive_path.stat().st_size
    print(f"[pack] Wrote {archive_path} ({size / 1048576:.1f} MiB)", flush=True)
    if size >= GITHUB_ASSET_LIMIT_BYTES:
        raise SystemExit(
            f"Archive {archive_path.name} is {size} bytes (>= 2 GiB GitHub Release limit)"
        )


def create_archive(staging: Path, archive_name: str, archive_path: Path, ext: str) -> None:
    print(f"[pack] Creating {archive_path.name} ...", flush=True)
    with tempfile.TemporaryDirectory(dir=archive_path.parent) as tmp:
        candidate = Path(tmp) / archive_path.name
        if ext == ".tar.gz":
            # compresslevel=1 gives ~5x faster archiving on incompressible float32 ONNX weights.
            with tarfile.open(candidate, "w:gz", compresslevel=1) as bundle:
                bundle.add(staging, arcname=archive_name)
        elif ext == ".zip":
            with zipfile.ZipFile(
                candidate, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1
            ) as zf:
                for path in sorted(staging.rglob("*")):
                    arcname = f"{archive_name}/{path.relative_to(staging).as_posix()}"
                    if path.is_dir():
                        continue
                    zf.write(path, arcname)
        else:
            raise ValueError(f"Unsupported archive extension: {ext}")
        candidate.replace(archive_path)

    size = archive_path.stat().st_size
    print(f"[pack] Wrote {archive_path} ({size / 1048576:.1f} MiB)", flush=True)
    if size >= GITHUB_ASSET_LIMIT_BYTES:
        raise SystemExit(
            f"Archive {archive_path.name} is {size} bytes (>= 2 GiB GitHub Release limit)"
        )


def detect_platform() -> str:
    sys_name = py_platform.system()
    for key, spec in PLATFORMS.items():
        if spec.host_system == sys_name:
            return key
    raise SystemExit(f"Unsupported host OS: {sys_name}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="release tag or development build identifier")
    parser.add_argument(
        "--platform",
        choices=list(PLATFORMS.keys()),
        default=None,
        help="Target platform (defaults to current host OS)",
    )
    parser.add_argument(
        "--bundle-models",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Bundle AI models from Hugging Face and ONNX Runtime (default: true)",
    )
    parser.add_argument(
        "--model-repo",
        default=os.environ.get("HF_MODEL_REPO", "chocotan2026/pixelmaster"),
        help="Hugging Face model repository ID",
    )
    parser.add_argument(
        "--model-source",
        type=Path,
        default=None,
        help="Optional offline directory containing models/ and ml/exports/",
    )
    parser.add_argument("--ort-version", default="1.32.0", help="ONNX Runtime version")
    parser.add_argument(
        "--appimagetool",
        type=Path,
        default=None,
        help="Path to appimagetool binary or AppImage (Linux only; defaults to APPIMAGETOOL or PATH)",
    )
    parser.add_argument(
        "--appimage-comp",
        choices=["zstd", "gzip"],
        default="zstd",
        help="SquashFS compression for Linux AppImage (default: zstd)",
    )
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,79}", args.version):
        parser.error("invalid artifact version")

    plat_key = args.platform or detect_platform()
    spec = PLATFORMS[plat_key]
    if py_platform.system() != spec.host_system:
        parser.error(f"platform {plat_key} requires a {spec.host_system} host")

    appimagetool_path: Path | None = None
    if spec.name == "linux":
        appimagetool_path = resolve_appimagetool(args.appimagetool)
        if not APP_ICON_PATH.is_file():
            raise SystemExit(f"Missing Linux AppImage icon asset: {APP_ICON_PATH}")

    models_mod = _load_helper("fetch-release-models.py")
    if args.bundle_models and args.model_source is not None:
        models_mod.check_local_reports(args.model_source)

    deps_mod = _load_helper("bundle-native-deps.py")
    env = os.environ.copy()
    env.update(TURBOJPEG_SOURCE="vendor", TURBOJPEG_STATIC="1", LC_ALL="C")
    if spec.name == "windows":
        # Cargo build scripts run from the crate directory, not the packaging working directory.
        env["LIBRAW_DIR"] = str(deps_mod.windows_sdk()[0])

    metadata = json.loads(
        subprocess.check_output(
            [
                "cargo",
                "metadata",
                "--locked",
                "--format-version",
                "1",
                "--filter-platform",
                spec.rust_target,
            ],
            cwd=ROOT,
            text=True,
            encoding="utf-8",
            env=env,
        )
    )

    build_cmd = [
        "cargo",
        "build",
        "--locked",
        "--release",
        "--target",
        spec.rust_target,
        "-p",
        "pm-desktop",
        "--bin",
        "pm-desktop",
        "--features",
        "local-retouch",
    ]
    print(f"[build] {' '.join(build_cmd)}", flush=True)
    subprocess.run(build_cmd, cwd=ROOT, env=env, check=True)

    executable = Path(metadata["target_directory"]) / spec.rust_target / "release" / spec.exe_name
    if not executable.is_file():
        raise SystemExit(f"Built executable not found: {executable}")

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    bundle_name = f"PixelMaster-{args.version}-{spec.name}-{spec.arch}"
    archive = dist / f"{bundle_name}{spec.archive_ext}"

    ort_mod = _load_helper("fetch-ort-runtime.py")

    with tempfile.TemporaryDirectory(
        dir=dist, prefix=f"stage-{spec.name}-", ignore_cleanup_errors=True
    ) as temp:
        if spec.name == "linux":
            appdir = Path(temp) / f"{bundle_name}.AppDir"
            payload_root = prepare_linux_appdir(appdir, APP_ICON_PATH)
        else:
            appdir = None
            payload_root = Path(temp) / bundle_name
            payload_root.mkdir()

        staged_exe = payload_root / spec.exe_name
        shutil.copy2(executable, staged_exe)
        if spec.name != "windows":
            os.chmod(staged_exe, 0o755)

        notices_dir = write_notices(payload_root, metadata["packages"])

        stage_film_luts(payload_root)
        ort_dir = None
        if args.bundle_models:
            models_mod.stage_release_models(
                payload_root,
                repo_id=args.model_repo,
                local_source=args.model_source,
            )
            models_mod.audit_staged_bundle(payload_root)
            ort_dir = payload_root / "models" / "onnxruntime-gpu" / "lib"
            ort_mod.fetch_ort(spec.name, ort_dir, version=args.ort_version)

        if spec.name == "linux":
            bundled_deps = deps_mod.bundle_linux(staged_exe, payload_root / "lib")
        elif spec.name == "macos":
            bundled_deps = deps_mod.bundle_macos(staged_exe, payload_root, ort_dir=ort_dir)
        else:
            bundled_deps = deps_mod.bundle_windows(
                staged_exe, payload_root, notices_dir=notices_dir, ort_dir=ort_dir
            )

        write_readme(
            payload_root,
            spec,
            args.version,
            args.bundle_models,
            bundled_deps,
            args.ort_version,
        )
        if spec.name == "linux":
            assert appdir is not None and appimagetool_path is not None
            create_appimage(appdir, archive, appimagetool_path, comp=args.appimage_comp)
        else:
            create_archive(payload_root, bundle_name, archive, spec.archive_ext)

    with archive.open("rb") as fh:
        digest = hashlib.file_digest(fh, "sha256").hexdigest()
    checksum_line = f"{digest}  {archive.name}\n"
    (dist / f"{archive.name}.sha256").write_text(checksum_line, encoding="ascii")
    (dist / "SHA256SUMS.txt").write_text(checksum_line, encoding="ascii")
    print(f"[pack] SHA256: {checksum_line.strip()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
