#!/usr/bin/env python3
"""Bundle non-system native shared libraries (e.g. LibRaw + transitive deps)
alongside pm-desktop and rewrite RPATH / install names for clean distribution."""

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
    "libGL",
    "libEGL",
    "libvulkan",
    "libX11",
    "libxcb",
    "libwayland",
    "libdrm",
    "libfontconfig",
    "libfreetype",
)

MACOS_SYSTEM_PREFIXES = (
    "/System/Library/",
    "/usr/lib/",
)


def run(cmd: list[str], capture: bool = False) -> str:
    if capture:
        return subprocess.check_output(cmd, text=True, encoding="utf-8")
    subprocess.run(cmd, check=True)
    return ""


def is_linux_system_lib(soname: str) -> bool:
    if soname.startswith("/"):
        return True
    base = Path(soname).name
    return any(base.startswith(prefix) for prefix in LINUX_SYSTEM_PREFIXES)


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


def bundle_linux(binary: Path, out_dir: Path) -> list[str]:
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
            dst = out_dir / Path(soname).name
            if dst.resolve() != resolved.resolve():
                shutil.copy2(resolved, dst, follow_symlinks=True)
                os.chmod(dst, 0o755)
            bundled.append(dst)
            queue.append(dst)
            print(f"[deps]   bundled {soname} <- {resolved}", flush=True)

    rel = os.path.relpath(out_dir.resolve(), binary.parent.resolve())
    rel_posix = Path(rel).as_posix()
    binary_rpath = "$ORIGIN" if rel_posix == "." else f"$ORIGIN/{rel_posix}:$ORIGIN"

    run(["patchelf", "--force-rpath", "--set-rpath", binary_rpath, str(binary)])
    for target in bundled:
        run(["patchelf", "--force-rpath", "--set-rpath", "$ORIGIN", str(target)])

    rpath_out = run(["patchelf", "--print-rpath", str(binary)], capture=True).strip()
    print(f"[deps] Linux RPATH on {binary.name}: {rpath_out} ({len(bundled)} deps bundled)", flush=True)
    if "$ORIGIN" not in rpath_out or (rel_posix != "." and f"$ORIGIN/{rel_posix}" not in rpath_out):
        raise RuntimeError(f"Expected {binary_rpath} in RPATH of {binary}, got: {rpath_out}")
    return sorted(seen)


def get_macos_install_id(binary: Path) -> str | None:
    out = run(["otool", "-D", str(binary)], capture=True)
    lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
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


def bundle_macos(binary: Path, out_dir: Path) -> list[str]:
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
                print(f"[deps]   bundled {name} <- {dep_path}", flush=True)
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

    for target in all_targets:
        run(["codesign", "--remove-signature", str(target)])
        run(["codesign", "--force", "--sign", "-", "--timestamp=none", str(target)])
        run(["codesign", "--verify", "--strict", str(target)])

    for target in all_targets:
        leftover = [d for d in parse_otool(target) if is_macos_non_system(d)]
        if leftover:
            raise RuntimeError(f"Unrewritten non-system dylibs in {target}: {leftover}")
    print(
        f"[deps] macOS @loader_path rewrite verified on {binary.name} ({len(copied)} deps bundled)",
        flush=True,
    )
    return sorted(copied.keys())


def _find_windows_crt_dir() -> Path:
    required_crt = ("vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll", "msvcp140_1.dll")
    candidates: list[Path] = []
    if redist := os.environ.get("VCToolsRedistDir"):
        candidates.extend((Path(redist) / "x64").glob("Microsoft.VC*.CRT"))
    vs_root = Path(r"C:\Program Files\Microsoft Visual Studio")
    if vs_root.is_dir():
        candidates.extend(vs_root.glob(r"*\*\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT"))
    for folder in sorted(candidates, reverse=True):
        if all((folder / file).is_file() for file in required_crt):
            return folder
    raise RuntimeError("Visual C++ x64 redistributable CRT DLLs not found")


def bundle_windows(out_dir: Path, notices_dir: Path | None = None) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sdk = Path(os.environ["LIBRAW_DIR"])
    crt = _find_windows_crt_dir()
    bundled: list[str] = []

    for dll in (sdk / "bin/libraw.dll", *sorted(crt.glob("*.dll"))):
        if not dll.is_file():
            raise FileNotFoundError(f"Required Windows DLL missing: {dll}")
        shutil.copy2(dll, out_dir / dll.name)
        bundled.append(dll.name)
        print(f"[deps]   bundled {dll.name}", flush=True)

    notice_target = notices_dir if notices_dir is not None else out_dir
    notice_target.mkdir(parents=True, exist_ok=True)
    for notice in ("COPYRIGHT", "LICENSE.LGPL", "LICENSE.CDDL"):
        src = sdk / notice
        if src.is_file():
            shutil.copy2(src, notice_target / f"LibRaw-{notice}.txt")

    # Verify in a short-lived child process so Windows releases libraw.dll before staging cleanup.
    probe = (
        "import ctypes, os, sys; "
        "d = sys.argv[1]; "
        "os.add_dll_directory(d); "
        "raw = ctypes.CDLL(os.path.join(d, 'libraw.dll')); "
        "raw.libraw_version.restype = ctypes.c_char_p; "
        "print(raw.libraw_version().decode('ascii'))"
    )
    version = subprocess.check_output(
        [sys.executable, "-c", probe, str(out_dir.resolve())],
        text=True,
        encoding="utf-8",
    ).strip()
    print(f"[deps] Verified Windows LibRaw {version} in {out_dir}", flush=True)

    return sorted(bundled)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--platform", choices=["linux", "macos", "windows"], required=True)
    ap.add_argument("--binary", required=True, help="Path to pm-desktop executable")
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
