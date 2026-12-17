#!/usr/bin/env python3
"""Prepare the pinned LibRaw SDK in build/, without modifying the host system."""

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile


VERSION = '0.22.3'
ARCHIVES = {
    'linux': ('.tar.gz', '789f3c33466210a1a0907f747a97c715d21bbf4af712f257fcbbd90111b227e4'),
    'win32': ('-Win64.zip', '4e2213a0b10e32199a30b9114a61376cdb40f94df861262b4a6dca659701276b'),
}
BUILD = Path(__file__).resolve().parents[1] / 'build'


def prepare(platform: str) -> Path:
    suffix, expected = ARCHIVES[platform]
    name = f'LibRaw-{VERSION}'
    prefix = BUILD / f'libraw-{VERSION}-{platform}'
    archive = BUILD / (name + suffix)
    BUILD.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='libraw-', dir=BUILD) as tmp:
        work = Path(tmp)
        candidate = archive if archive.exists() else work / archive.name
        if not candidate.exists():
            urllib.request.urlretrieve('https://www.libraw.org/data/' + archive.name, candidate)
        if hashlib.sha256(candidate.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'LibRaw archive SHA-256 mismatch: {candidate}')
        if candidate != archive:
            candidate.replace(archive)
        if platform == 'win32':
            with zipfile.ZipFile(archive) as zf:
                for item in zf.namelist():
                    rel = Path(item).relative_to(name)
                    if item.endswith('/'):
                        continue
                    if rel.parts[0] == 'libraw':
                        rel = Path('include') / rel
                    elif rel.as_posix() not in ('lib/libraw.lib', 'bin/libraw.dll', 'COPYRIGHT', 'LICENSE.CDDL', 'LICENSE.LGPL'):
                        continue
                    dest = prefix / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_bytes(zf.read(item))
        elif not (prefix / 'lib/libraw_r.a').is_file():
            shutil.unpack_archive(archive, work)
            source = work / name
            for command in (['./configure', f'--prefix={prefix}', '--disable-examples', '--disable-shared', '--with-pic'],
                            ['make', '-j', str(min(8, os.cpu_count() or 1)), 'lib/libraw_r.la']):
                subprocess.run(command, cwd=source, check=True, stdout=sys.stderr)
            stage = work / 'install'
            (stage / 'lib').mkdir(parents=True)
            shutil.copytree(source / 'libraw', stage / 'include/libraw')
            shutil.copy2(source / 'lib/.libs/libraw_r.a', stage / 'lib')
            for file in ('COPYRIGHT', 'LICENSE.CDDL', 'LICENSE.LGPL'):
                shutil.copy2(source / file, stage)
            stage.rename(prefix)
    return prefix


if __name__ == '__main__':
    if sys.platform not in ARCHIVES:
        raise SystemExit('On macOS, install LibRaw with Homebrew.')
    print(prepare(sys.platform))
