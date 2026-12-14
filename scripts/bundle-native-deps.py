#!/usr/bin/env python3
"""Bundle non-system native shared libraries (e.g. libraw + transitive deps)
alongside pm_napi.node or pixelmaster CLI and rewrite RPATH / install names
so distributed packages work across distros / clean OS installs."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LINUX_SYSTEM_PREFIXES = (
    "linux-vdso.so",
    "ld-linux-",
    "libc.so",
    "libm.so",
    "libdl.so",
    "libpthread.so",
    "librt.so",
    "libresolv.so",
    "libutil.so",
    "libnsl.so",
    "libanl.so",
    "libgcc_s.so",
    "libstdc++.so",
    "libz.so",
)

MACOS_SYSTEM_PREFIXES = (
    "/System/Library/",
    "/usr/lib/",
)


def run(cmd: list[str], capture: bool = False) -> str:
    if capture:
        return subprocess.check_output(cmd, text=True)
    subprocess.run(cmd, check=True)
    return ""


def is_linux_system_lib(soname: str) -> bool:
    return any(soname.startswith(prefix) for prefix in LINUX_SYSTEM_PREFIXES)


def parse_ldd(binary: Path) -> list[tuple[str, Path]]:
    out = run(["ldd", str(binary)], capture=True)
    deps: list[tuple[str, Path]] = []
    for line in out.splitlines():
        line = line.strip()
        if "=>" not in line:
            continue
        left, right = line.split("=>", 1)
        soname = left.strip()
        target = right.strip().split(" (", 1)[0].strip()
        if not target or target == "not found":
            raise RuntimeError(f"Unresolved shared library {soname} in {binary}: {line}")
        deps.append((soname, Path(target)))
    return deps


def bundle_linux(binary: Path, out_dir: Path) -> None:
    if not shutil.which("patchelf"):
        raise RuntimeError("patchelf is required on Linux to set $ORIGIN RPATH")
    out_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    queue: list[Path] = [binary]
    bundled: list[Path] = []

    while queue:
        cur = queue.pop(0)
        for soname, resolved in parse_ldd(cur):
            if is_linux_system_lib(soname) or soname in seen:
                continue
            seen.add(soname)
            dst = out_dir / soname
            if dst.resolve() != resolved.resolve():
                shutil.copy2(resolved, dst, follow_symlinks=True)
                os.chmod(dst, 0o755)
            bundled.append(dst)
            queue.append(dst)
            print(f"  bundled {soname} <- {resolved}")

    for target in [binary, *bundled]:
        run(["patchelf", "--force-rpath", "--set-rpath", "$ORIGIN", str(target)])

    # Verify RPATH was applied cleanly.
    rpath_out = run(["patchelf", "--print-rpath", str(binary)], capture=True).strip()
    print(f"Linux RPATH on {binary.name}: {rpath_out} ({len(bundled)} deps bundled)")
    if "$ORIGIN" not in rpath_out:
        raise RuntimeError(f"Expected $ORIGIN in RPATH of {binary}, got: {rpath_out}")


def get_macos_install_id(binary: Path) -> str | None:
    out = run(["otool", "-D", str(binary)], capture=True)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
    # Line 0 is "<path>:", line 1 (if present) is the LC_ID_DYLIB install name.
    return lines[1] if len(lines) >= 2 else None


def parse_otool(binary: Path) -> list[str]:
    self_id = get_macos_install_id(binary)
    out = run(["otool", "-L", str(binary)], capture=True)
    deps: list[str] = []
    for line in out.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        path = line.split(" (", 1)[0].strip()
        if self_id and path == self_id:
            continue
        deps.append(path)
    return deps


def is_macos_non_system(dep: str) -> bool:
    if dep.startswith(MACOS_SYSTEM_PREFIXES):
        return False
    if dep.startswith(("@loader_path/", "@rpath/", "@executable_path/")):
        return False
    return dep.startswith("/")


def bundle_macos(binary: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(binary, 0o755)
    copied: dict[str, Path] = {}
    queue: list[Path] = [binary]
    visited: set[Path] = {binary.resolve()}

    while queue:
        cur = queue.pop(0)
        for dep in parse_otool(cur):
            if not is_macos_non_system(dep):
                continue
            dep_path = Path(dep)
            if not dep_path.exists():
                raise RuntimeError(f"Missing macOS dylib dependency {dep} referenced by {cur}")
            name = dep_path.name
            dst = out_dir / name
            if name not in copied:
                if dst.resolve() != dep_path.resolve():
                    shutil.copy2(dep_path, dst, follow_symlinks=True)
                    os.chmod(dst, 0o755)
                copied[name] = dst
                print(f"  bundled {name} <- {dep_path}")
            if dst.resolve() not in visited:
                visited.add(dst.resolve())
                queue.append(dst)

    all_targets = [binary, *copied.values()]
    if get_macos_install_id(binary):
        run(["install_name_tool", "-id", f"@loader_path/{binary.name}", str(binary)])
    for name, dst in copied.items():
        run(["install_name_tool", "-id", f"@loader_path/{name}", str(dst)])

    for target in all_targets:
        for dep in parse_otool(target):
            if is_macos_non_system(dep):
                name = Path(dep).name
                if name in copied:
                    run(["install_name_tool", "-change", dep, f"@loader_path/{name}", str(target)])

    # Replace upstream signatures after edits; ad-hoc signatures have no trusted timestamp.
    for target in all_targets:
        run(["codesign", "--remove-signature", str(target)])
        run(["codesign", "--force", "--sign", "-", "--timestamp=none", str(target)])
        run(["codesign", "--verify", "--strict", str(target)])

    # Verify zero Homebrew / absolute non-system references remain.
    for target in all_targets:
        leftover = [d for d in parse_otool(target) if is_macos_non_system(d)]
        if leftover:
            raise RuntimeError(f"Unrewritten non-system dylibs in {target}: {leftover}")
    print(f"macOS @loader_path rewrite verified on {binary.name} ({len(copied)} deps bundled)")


def bundle_windows(out_dir: Path) -> None:
    import ctypes

    out_dir.mkdir(parents=True, exist_ok=True)
    vcpkg_root = os.environ.get("VCPKG_ROOT") or os.environ.get("VCPKG_INSTALLATION_ROOT") or r"C:\vcpkg"
    triplet = os.environ.get("VCPKG_DEFAULT_TRIPLET", "x64-windows")
    bin_dir = Path(vcpkg_root) / "installed" / triplet / "bin"
    sdk = Path(os.environ["LIBRAW_DIR"])
    redist = os.environ.get("VCToolsRedistDir")
    if not redist:
        raise RuntimeError("VCToolsRedistDir missing; run from the Visual Studio x64 Developer Prompt")
    required_crt = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll")
    crt = next((folder for folder in (Path(redist) / "x64").glob("Microsoft.VC*.CRT")
                if all((folder / file).is_file() for file in required_crt)), None)
    if not crt:
        raise RuntimeError(f"Visual C++ x64 redistributable DLLs missing under {redist}")
    # TurboJPEG can import spng and zlib depending on the vcpkg revision.
    libraries = {"turbojpeg.dll": bin_dir / "turbojpeg.dll"}
    queue = list(libraries.values())
    while queue:
        imports = subprocess.check_output(["dumpbin", "/nologo", "/dependents", str(queue.pop())])
        for name in re.findall(rb"(?im)^\s*([\w.+-]+\.dll)\s*$", imports):
            key = name.decode('ascii').lower()
            if key not in libraries and (bin_dir / key).is_file():
                libraries[key] = bin_dir / key
                queue.append(bin_dir / key)
    for dll in (sdk / "bin/libraw.dll", *libraries.values(), *sorted(crt.glob("*.dll"))):
        shutil.copy2(dll, out_dir / dll.name)
        print(f"  bundled {dll.name}")
    for notice in ("COPYRIGHT", "LICENSE.LGPL", "LICENSE.CDDL"):
        shutil.copy2(sdk / notice, out_dir / f"LibRaw-{notice}.txt")
    with os.add_dll_directory(str(out_dir.resolve())):
        ctypes.CDLL(str(out_dir / "turbojpeg.dll"))
        if (out_dir / 'onnxruntime.dll').exists():
            ctypes.CDLL(str(out_dir / 'onnxruntime.dll'))
        raw = ctypes.CDLL(str(out_dir / "libraw.dll"))
        raw.libraw_version.restype = ctypes.c_char_p
        version = raw.libraw_version().decode('ascii')
        if version != '0.22.3-Release':
            raise RuntimeError(f"Unexpected Windows LibRaw version: {version}")
        print(f"Verified Windows LibRaw {version} in {out_dir}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", choices=["linux", "macos", "windows"], required=True)
    ap.add_argument("--binary", required=True, help="Path to pm_napi.node or pixelmaster CLI binary")
    ap.add_argument("--out", required=True, help="Directory to copy bundled shared libraries into")
    args = ap.parse_args()

    binary = Path(args.binary).resolve()
    out_dir = Path(args.out).resolve()
    if not binary.is_file():
        raise FileNotFoundError(f"Binary not found: {binary}")

    if args.platform == "linux":
        bundle_linux(binary, out_dir)
    elif args.platform == "macos":
        bundle_macos(binary, out_dir)
    else:
        bundle_windows(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
