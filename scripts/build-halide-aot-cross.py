#!/usr/bin/env python3
"""Cross-platform Halide 21 AOT static archive builder for Linux, macOS, and Windows."""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

AOT_LIBS = [
    "pm_candidate_bridge",
    "pm_source_bridge",
    "pm_ai_bridge",
    "pm_denoise_prepare",
    "pm_denoise_gain",
    "pm_denoise_finish",
    "pm_denoise_accumulate",
    "pm_denoise_develop",
    "pm_denoise_blend",
    "pm_custom_mask_raster",
    "pm_custom_mask_overlay",
    "pm_u1_candidate",
    "pm_u3_source_build",
    "pm_u3_source_mip",
    "pm_u6_detail_guide",
    "pm_u6_inpaint_lookup",
    "pm_u3_source_analysis",
    "pm_remove_patch",
    "pm_remove_scores",
    "pm_remove_preview",
    "pm_remove_eye",
    "pm_remove_dust",
    "pm_remove_visualize",
    "pm_u8_tone_statistics",
    "pm_u8_source_rgb_statistics",
    "pm_u3_source_preview",
    "pm_u3_source_preview_affine",
    "pm_u3_ai_prepare",
    "pm_u3_ai_prepare_affine",
    "pm_u3_ai_finite_copy",
    "pm_u3_lama_mask_prepare",
    "pm_u3_ai_argmax",
    "pm_u3_mask_resample",
    "pm_u3_skin_chroma_reference",
    "pm_u3_skin_morphology",
    "pm_u3_stroke_raster",
    "pm_u3_lama_compose",
    "pm_u3_lama_restore_compose",
    "pm_u3_semantic_mask",
    "pm_u4_warp_build",
    "pm_u4_byte_sidecar_cache",
    "pm_u4_float_sidecar_cache",
    "pm_u4_mask_cache",
    "pm_u4_render_geometry",
    "pm_u5_render_preview",
    "pm_u5_render_export",
    "pm_u5_render_hdr",
    "pm_u5_render_pixcake_preview",
    "pm_u5_render_pixcake_export",
    "pm_u5_render_pixcake_hdr",
    "pm_u5_prepare_portraiture",
    "pm_u5_render_prepared_export",
    "pm_u5_render_prepared_hdr",
    "pm_runtime",
]


def default_cpu_target() -> str:
    sys_name = platform.system().lower()
    machine = platform.machine().lower()
    if sys_name == "darwin":
        return "arm-64-osx" if machine in ("arm64", "aarch64") else "x86-64-osx-sse41"
    if sys_name == "windows":
        return "x86-64-windows-sse41"
    return "x86-64-linux-sse41"


def default_metal_target() -> str:
    machine = platform.machine().lower()
    return "arm-64-osx-metal" if machine in ("arm64", "aarch64") else "x86-64-osx-sse41-metal"


def find_static_lib(build_dir: Path, name: str, is_win: bool) -> Path:
    candidates = (
        [
            build_dir / "Release" / f"{name}.lib",
            build_dir / f"{name}.lib",
            build_dir / f"lib{name}.a",
        ]
        if is_win
        else [
            build_dir / f"lib{name}.a",
            build_dir / "Release" / f"lib{name}.a",
        ]
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    # Halide add_halide_library may emit objects in a subdirectory or directly
    found = list(build_dir.rglob(f"{name}.lib" if is_win else f"lib{name}.a"))
    if found:
        return found[0]
    raise FileNotFoundError(f"Missing built Halide static library for {name} under {build_dir}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd: list[str], env: dict[str, str] | None = None, input_text: str | None = None) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env, input=input_text, text=input_text is not None)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--halide-root", required=True, help="Path to extracted Halide 21.0.0 SDK")
    ap.add_argument("--backend", choices=["cpu", "cuda", "metal"], default="cpu")
    ap.add_argument("--target", default="", help="Halide target override")
    ap.add_argument("--cuda-bin", default="", help="Path to CUDA bin dir (ptxas/fatbinary) for CUDA backend")
    ap.add_argument("--out", required=True, help="Output AOT directory")
    ap.add_argument("--jobs", type=int, default=max(2, (os.cpu_count() or 4)))
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    source_dir = repo_root / "rust/pm-halide-worker/halide"
    halide_root = Path(args.halide_root).resolve()
    halide_cmake = halide_root / "lib/cmake/Halide"
    if not (halide_cmake / "HalideConfig.cmake").is_file():
        raise FileNotFoundError(f"HalideConfig.cmake not found under {halide_cmake}")

    sys_name = platform.system().lower()
    is_win = sys_name == "windows"
    is_mac = sys_name == "darwin"

    if args.target:
        target = args.target
    elif args.backend == "cuda":
        target = "host-cuda-cuda_capability_86"
    elif args.backend == "metal":
        target = default_metal_target()
    else:
        target = default_cpu_target()

    out_dir = Path(args.out).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    build_dir = out_dir / "cmake"
    build_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    if is_win:
        env["PATH"] = str(halide_root / "bin") + os.pathsep + env.get("PATH", "")
    elif is_mac:
        env["DYLD_LIBRARY_PATH"] = str(halide_root / "lib") + os.pathsep + env.get("DYLD_LIBRARY_PATH", "")
    else:
        env["LD_LIBRARY_PATH"] = str(halide_root / "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")

    cmake_cmd = [
        "cmake",
        "-S", str(source_dir),
        "-B", str(build_dir),
        f"-DHalide_DIR={halide_cmake}",
        f"-DPM_HALIDE_BACKEND={args.backend}",
        f"-DPM_HALIDE_TARGET={target}",
    ]
    if shutil.which("ninja"):
        cmake_cmd.extend(["-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release"])
        if is_win:
            cmake_cmd.extend(["-DCMAKE_C_COMPILER=cl", "-DCMAKE_CXX_COMPILER=cl"])
    elif not is_win:
        cmake_cmd.append("-DCMAKE_BUILD_TYPE=Release")
    if args.backend == "cuda" and args.cuda_bin:
        cmake_cmd.append(f"-DPM_CUDA_BIN={Path(args.cuda_bin).resolve()}")

    run(cmake_cmd, env=env)

    build_cmd = [
        "cmake",
        "--build", str(build_dir),
        "--target", "pm_worker_aot_libs",
        "-j", str(args.jobs),
    ]
    if is_win and not shutil.which("ninja"):
        build_cmd.extend(["--config", "Release"])
    run(build_cmd, env=env)

    lib_names = list(AOT_LIBS)
    if args.backend == "cuda" and not is_win and not is_mac and target == "host-cuda-cuda_capability_86":
        lib_names.append("pm_cuda_native")
    libs = [find_static_lib(build_dir, name, is_win) for name in lib_names]

    if is_win:
        bundle = build_dir / "pm_halide_u1.lib"
        if bundle.exists():
            bundle.unlink()
        lib_exe = shutil.which("lib") or shutil.which("lib.exe") or "lib.exe"
        # Use response file to stay well under Windows command-line length limits.
        rsp = build_dir / "pm_halide_u1.rsp"
        rsp.write_text(
            "\n".join([f'/NOLOGO', f'/OUT:"{bundle}"'] + [f'"{p}"' for p in libs]) + "\n",
            encoding="utf-8",
        )
        run([lib_exe, f"@{rsp}"], env=env)
    elif is_mac:
        bundle = build_dir / "libpm_halide_u1.a"
        if bundle.exists():
            bundle.unlink()
        run(["libtool", "-static", "-o", str(bundle)] + [str(p) for p in libs], env=env)
    else:
        bundle = build_dir / "libpm_halide_u1.a"
        if bundle.exists():
            bundle.unlink()
        mri_lines = [f"create {bundle}"] + [f"addlib {p}" for p in libs] + ["save", "end", ""]
        run(["ar", "-M"], env=env, input_text="\n".join(mri_lines))
        run(["ranlib", str(bundle)], env=env)

    archive_sha = sha256_file(bundle)
    manifest_text = "\n".join([
        "schema_version=1",
        f"backend={args.backend}",
        f"target_request={target}",
        "halide_version=21.0.0",
        f"linked_archive_sha256={archive_sha}",
        f"lib_count={len(libs)}",
        "",
    ])
    (out_dir / "aot-build-manifest.txt").write_text(manifest_text, encoding="utf-8")
    print(f"Halide {args.backend} ({target}) AOT ready: {bundle} ({bundle.stat().st_size // 1048576} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
