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


def probe_native(library: Path, app_dir: Path) -> None:
    # Keep loads out of the packager process and exclude developer search paths.
    probe = """
import ctypes, os, sys
library, app_dir = sys.argv[1:]
if os.name == 'nt':
    # DLL_LOAD_DIR | USER_DIRS | SYSTEM32; retain the cookie throughout the probe.
    cookie = os.add_dll_directory(app_dir)
    dll = ctypes.CDLL(library, winmode=0xD00)
else:
    dll = ctypes.CDLL(library)
if 'onnxruntime' in os.path.basename(library).lower():
    dll.OrtGetApiBase.restype = ctypes.c_void_p
    if not dll.OrtGetApiBase():
        raise RuntimeError('OrtGetApiBase returned null')
else:
    if os.name == 'nt':
        getattr(dll, 'libraw_open_wfile')
    dll.libraw_version.restype = ctypes.c_char_p
    print('LibRaw', dll.libraw_version().decode('ascii'))
"""
    env = {k: v for k, v in os.environ.items() if not k.startswith("DYLD_")}
    subprocess.run(
        [sys.executable, "-I", "-c", probe, str(library.resolve()), str(app_dir.resolve())],
        cwd=app_dir, env=env, check=True,
    )
    print(f"[deps] Verified native load: {library}", flush=True)


def macos_load_commands(binary: Path) -> tuple[list[str], list[str]]:
    out = run(["otool", "-arch", "arm64", "-l", str(binary)], capture=True)
    deps, rpaths = [], []
    for cmd, value in re.findall(
        r"\bcmd (LC_\w+)\s+cmdsize \d+\s+(?:name|path) (.+?) \(offset \d+\)", out
    ):
        if cmd == "LC_RPATH":
            rpaths.append(value)
        elif cmd.endswith("_DYLIB") and cmd != "LC_ID_DYLIB":
            deps.append(value)
    expected = re.findall(r"\bcmd LC_(?!ID_DYLIB)(?:\w+_DYLIB|RPATH)\b", out)
    if len(expected) != len(deps) + len(rpaths) or (not deps and "LC_ID_DYLIB" not in out):
        raise RuntimeError(f"Cannot read arm64 load commands from {binary}")
    return deps, rpaths


def macos_path(value: str, loader: Path, binary: Path) -> Path:
    head, _, tail = value.partition("/")
    if head == "@loader_path":
        return loader.parent / tail
    if head == "@executable_path":
        return binary.parent / tail
    if not Path(value).is_absolute():
        raise RuntimeError(f"Unsupported macOS install path {value} in {loader}")
    return Path(value)


def resolve_macos(dep: str, loader: Path, binary: Path, rpaths: list[Path]) -> Path | None:
    if dep.startswith("@rpath/"):
        candidates = [root / dep.removeprefix("@rpath/") for root in rpaths]
    else:
        candidates = [macos_path(dep, loader, binary)]
    for candidate in candidates:
        path = candidate.resolve()
        if dep.startswith(MACOS_SYSTEM_PREFIXES) and str(path).startswith(MACOS_SYSTEM_PREFIXES):
            return None  # System images can live only in the dyld shared cache.
        if path.is_file():
            return path
    raise RuntimeError(f"Unresolved macOS import {dep} in {loader}; searched {candidates}")


def bundle_macos(binary: Path, out_dir: Path, ort_dir: Path | None = None) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    binary, out_dir = binary.resolve(), out_dir.resolve()
    roots = [binary]
    if ort_dir is not None:
        roots.extend(p.resolve() for p in ort_dir.glob("*.dylib"))
    staged = {p: p for p in roots}
    queue = [(binary, [])]
    while queue:
        source, inherited = queue.pop(0)
        dst = staged[source]
        archs = run(["lipo", "-archs", str(dst)], capture=True).split()
        if "arm64" not in archs:
            raise RuntimeError(f"Missing arm64 slice in {dst}: {archs}")
        if len(archs) > 1:
            thinned = dst.with_name(dst.name + ".arm64")
            run(["lipo", str(dst), "-thin", "arm64", "-output", str(thinned)])
            thinned.replace(dst)
        deps, paths = macos_load_commands(dst)
        rpaths = [macos_path(p, source, binary) for p in paths] + inherited
        if source == binary:
            queue.extend((p, rpaths) for p in roots[1:])
        changes = []
        for dep in deps:
            lib = resolve_macos(dep, source, binary, rpaths)
            if lib is None:
                continue
            if lib not in staged:
                target = out_dir / lib.name
                if target in staged.values() or (target.exists() and target.resolve() != lib):
                    raise RuntimeError(f"Conflicting macOS dylibs for {target}: {lib}")
                if target != lib:
                    shutil.copy2(lib, target)
                staged[lib] = target
                queue.append((lib, rpaths))
            relative = "@loader_path/" + os.path.relpath(staged[lib], dst.parent)
            if relative != dep:
                changes.extend(["-change", dep, relative])
        os.chmod(dst, 0o755)
        if dst != binary:
            changes.extend(["-id", f"@loader_path/{dst.name}"])
        if changes:
            run(["install_name_tool", *changes, str(dst)])

    targets = set(staged.values())
    for target in targets:
        deps, _ = macos_load_commands(target)
        for dep in deps:
            # All private edges must now resolve inside the package without build-host rpaths.
            resolved = resolve_macos(dep, target, binary, [])
            if resolved is not None and (not dep.startswith("@loader_path/") or resolved not in targets):
                raise RuntimeError(f"External macOS dependency {dep} in {target}")
        subprocess.run(["codesign", "--remove-signature", str(target)], check=False)
        os.utime(target, None)
        run(["codesign", "--force", "--sign", "-", "--timestamp=none", str(target)])
        run(["codesign", "--verify", "--strict", str(target)])
    for target in targets:
        if target.name.startswith(("libraw.", "libraw_r.")):
            probe_native(target, out_dir)
    if ort_dir is not None:
        probe_native(ort_dir / "libonnxruntime.dylib", out_dir)
    return sorted(p.name for p in targets if p != binary)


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


def windows_sdk() -> tuple[Path, str]:
    # Keep the complete-pair order in sync with rust/engine/build.rs.
    if explicit := os.environ.get("LIBRAW_DIR"):
        roots = [Path(explicit)]
    else:
        triplet = os.environ.get("VCPKG_DEFAULT_TRIPLET", "x64-windows")
        candidates = (os.getenv("VCPKG_ROOT"), os.getenv("VCPKG_INSTALLATION_ROOT"), r"C:\vcpkg")
        roots = [Path(root) / "installed" / triplet for root in candidates if root]
    for root in roots:
        if (root / "include/libraw/libraw.h").is_file():
            for name in ("libraw", "raw", "raw_r"):
                if (root / f"lib/{name}.lib").is_file() and (root / f"bin/{name}.dll").is_file():
                    return root.resolve(), f"{name}.dll"
    raise RuntimeError(f"No complete Windows LibRaw SDK (header/import library/DLL) in {roots}")


def windows_imports(binary: Path) -> set[str]:
    # MSVC /DEPENDENTS includes the delay-load table as well as normal imports.
    output = subprocess.check_output(
        ["dumpbin", "/nologo", "/headers", "/dependents", str(binary)],
        env={**os.environ, "VSLANG": "1033"}, text=True, errors="replace",
    )
    if not re.search(r"(?im)^\s*8664\s+machine\s+\(x64\)", output):
        raise RuntimeError(f"Expected Windows x64 PE image: {binary}")
    return {name.lower() for name in re.findall(r"(?im)^[ \t]+(\S[^\r\n]*?\.dll)[ \t]*$", output)}


def bundle_windows(
    binary: Path, out_dir: Path, notices_dir: Path | None = None, ort_dir: Path | None = None
) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sdk, raw_name = windows_sdk()
    crt = _find_windows_crt_dir()
    system = Path(os.environ["SystemRoot"]) / "System32"
    for dll in (sdk / "bin" / raw_name, *sorted(crt.glob("*.dll"))):
        shutil.copy2(dll, out_dir / dll.name)

    queue = [binary, *out_dir.glob("*.dll")]
    if ort_dir is not None:
        queue.extend(ort_dir.glob("*.dll"))
    checked = set()
    while queue:
        image = queue.pop(0)
        if image in checked:
            continue
        checked.add(image)
        imports = windows_imports(image)
        if image == binary and imports.intersection({"libraw.dll", "raw.dll", "raw_r.dll"}) != {raw_name}:
            raise RuntimeError(f"{image} does not import the selected {sdk}/bin/{raw_name}: {imports}")
        for name in sorted(imports):
            if Path(name).name != name:
                raise RuntimeError(f"Invalid Windows import {name!r} in {image}")
            if (out_dir / name).is_file() or (image.parent == ort_dir and (image.parent / name).is_file()):
                continue
            if name.startswith(("api-ms-win-", "ext-ms-win-")):
                continue
            if image.name.lower() == "onnxruntime_providers_cuda.dll" and re.fullmatch(
                r"nvcuda\.dll|(?:cu(?:blas(?:lt)?|dnn\w*|dart|fft|rand|solver|sparse)|nvrtc\w*)64_[\d_]+\.dll", name
            ):
                print(f"[deps] Optional CUDA provider requires external {name}", flush=True)
                continue
            if (system / name).is_file() and not name.startswith(("vcruntime", "msvcp1", "vcomp1")):
                continue
            # Only source transitive redistributables from the selected SDK or MSVC redist.
            source = sdk / "bin" / name
            if name == "vcomp140.dll" and not source.is_file():
                source = crt.with_suffix(".OpenMP") / name
            if not source.is_file():
                raise RuntimeError(f"Unresolved Windows import {name} in {image}")
            shutil.copy2(source, out_dir / name)
            queue.append(out_dir / name)

    notice_target = notices_dir if notices_dir is not None else out_dir
    notice_target.mkdir(parents=True, exist_ok=True)
    for notice in ("COPYRIGHT", "LICENSE.LGPL", "LICENSE.CDDL"):
        src = sdk / notice
        if src.is_file():
            shutil.copy2(src, notice_target / f"LibRaw-{notice}.txt")

    probe_native(out_dir / raw_name, out_dir)
    if ort_dir is not None:
        probe_native(ort_dir / "onnxruntime.dll", out_dir)
    return sorted(p.name for p in checked if p != binary)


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
        bundle_windows(binary, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
