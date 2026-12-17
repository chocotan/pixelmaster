#!/usr/bin/env python3
"""Build a Linux x64 desktop candidate from the root Cargo workspace (Python 3.11+)."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile


ROOT = Path(__file__).resolve().parents[1]
TARGET = "x86_64-unknown-linux-gnu"


def output(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def notices(staging, packages):
    shutil.copyfile(ROOT / "LICENSE", staging / "LICENSE")
    directory = staging / "notices"
    directory.mkdir()
    for name in ("algorithm-MIT.txt", "icons-ISC.txt"):
        shutil.copyfile(ROOT / "docs/technical/licenses" / name, directory / name)

    # Preserve actual upstream documents. Metadata can include build/dev crates;
    # this inventory is not a determination of distribution rights.
    rows = ["crate\tversion\tdeclared license\tcollected files"]
    for package in sorted(packages, key=lambda p: p["id"]):
        if not package["source"]:
            continue
        source = Path(package["manifest_path"]).parent
        dest = directory / f"{package['name']}-{package['version']}"
        names = []
        for path in sorted(source.iterdir()):
            if not path.name.upper().startswith(("LICENSE", "LICENCE", "COPYING", "NOTICE", "COPYRIGHT")):
                continue
            if path.is_file() and not path.is_symlink():
                dest.mkdir(exist_ok=True)
                shutil.copyfile(path, dest / path.name)
                names.append(path.name)
        rows.append("\t".join((package["name"], package["version"], package["license"] or "", ", ".join(names))))
    (directory / "cargo-dependencies.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    turbo, = (p for p in packages if p["name"] == "turbojpeg-sys")
    upstream = Path(turbo["manifest_path"]).parent / "libjpeg-turbo"
    (directory / "libjpeg-turbo").mkdir()
    for name in ("LICENSE.md", "README.ijg"):
        shutil.copyfile(upstream / name, directory / "libjpeg-turbo" / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version", help="tag or development build identifier")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]{0,79}", args.version):
        parser.error("invalid artifact version")
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("requires a Linux x86_64 host")

    os.environ.update(TURBOJPEG_SOURCE="vendor", TURBOJPEG_STATIC="1", LC_ALL="C")
    metadata = json.loads(output("cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", TARGET))
    subprocess.run(
        ["cargo", "build", "--locked", "--release", "--target", TARGET, "-p", "pm-desktop", "--bin", "pm-desktop"],
        cwd=ROOT, check=True,
    )
    executable = Path(metadata["target_directory"]) / TARGET / "release/pm-desktop"
    libraries = output("ldd", executable)
    if "not found" in libraries or "libraw.so" not in libraries:
        raise SystemExit(f"Expected resolved system LibRaw and runtime libraries:\n{libraries}")
    if "libturbojpeg.so" in libraries or "libonnxruntime.so" in libraries:
        raise SystemExit(f"Unexpected dynamic TurboJPEG or ONNX Runtime dependency:\n{libraries}")

    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    name = f"PixelMaster-{args.version}-linux-x64"
    archive = dist / f"{name}.tar.gz"
    with tempfile.TemporaryDirectory(dir=dist) as temp:
        staging = Path(temp) / name
        staging.mkdir()
        shutil.copy2(executable, staging / "pm-desktop")
        notices(staging, metadata["packages"])
        sonames = sorted(line.split()[0] for line in libraries.splitlines() if "=>" in line)
        (staging / "README.txt").write_text(
            f"PixelMaster {args.version}, Linux x64\nSource commit: {output('git', 'rev-parse', 'HEAD')}\n"
            f"Built with {output('rustc', '--version')}; system LibRaw {output('pkg-config', '--modversion', 'libraw')}.\n"
            "Run ./pm-desktop in a graphical X11 or Wayland session with a Vulkan driver.\n"
            "Install the system LibRaw runtime matching the SONAME below. Use fontconfig and a CJK font for Chinese.\n"
            "No model weights or ONNX Runtime are included. AI edits require separately provisioned resources.\n"
            "This software is based in part on the work of the Independent JPEG Group.\n"
            "Build host shared libraries (not bundled; excludes dynamically loaded providers):\n"
            + "\n".join(sonames) + "\n", encoding="utf-8",
        )
        candidate = Path(temp) / archive.name
        with tarfile.open(candidate, "w:gz") as bundle:
            bundle.add(staging, arcname=name)
        candidate.replace(archive)

    with archive.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    (dist / "SHA256SUMS.txt").write_text(f"{digest}  {archive.name}\n", encoding="ascii")
    print(archive)


if __name__ == "__main__":
    main()
