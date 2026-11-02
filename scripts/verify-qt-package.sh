#!/usr/bin/env bash
# Verify an extracted native release without installing it or touching user data.
set -euo pipefail
[[ $# -ge 1 && $# -le 2 ]] || { printf 'Usage: PM_MODELS=/path/to/models %s PREFIX [NEW_EVIDENCE_DIR]\n' "$0" >&2; exit 2; }
python3 -I - "$1" "${2:-$1-verification-$(date -u +%Y%m%dT%H%M%SZ)-$$}" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
import zlib

root = Path(sys.argv[1]).resolve(strict=True)
out = Path(sys.argv[2]).absolute()
if out.exists():
    sys.exit(f'evidence directory already exists: {out}')
out.mkdir(parents=True)
required = ['bin/pixelmaster-qt', 'lib/libpm_engine.so', 'lib/libpm_ai.so',
            'bin/onnxruntime-gpu/lib/libonnxruntime.so', 'bin/model-manifest.json',
            'share/applications/pixelmaster.desktop',
            'share/licenses/pixelmaster/lightcraft-LICENSE-MIT.txt',
            'share/licenses/pixelmaster/lucide-LICENSE-ISC.txt',
            'share/licenses/pixelmaster/Halide-LICENSE.txt',
            'share/licenses/pixelmaster/onnxruntime-LICENSE',
            'share/licenses/pixelmaster/onnxruntime-ThirdPartyNotices.txt']
for name in required:
    if not (root / name).is_file():
        sys.exit(f'missing packaged file: {name}')
workers = list((root / 'bin').glob('pm-halide-worker-*'))
assert workers, 'no bundled workers'
for path in root.rglob('*'):
    relative = path.relative_to(root)
    assert not set(relative.parts) & {'models', '.git', 'target', 'CMakeFiles', 'keys', '__pycache__'}, relative
    assert not path.name.endswith(('.onnx', '.safetensors', '.pem', '.key', '.o', '.a', '.cpp', '.rs')), relative
    if path.is_symlink():
        assert path.resolve().is_relative_to(root), f'external symlink: {relative}'
    if not path.is_file():
        continue
    with path.open('rb') as stream:
        if stream.read(4) != b'\x7fELF':
            continue
    dynamic = subprocess.check_output(['readelf', '-d', str(path)], text=True)
    for value in re.findall(r'\((?:RPATH|RUNPATH)\).*?\[(.*?)\]', dynamic):
        assert all(entry.startswith('$ORIGIN') for entry in value.split(':')), f'nonrelative ELF search path: {relative}: {value}'
    if path.name == 'pixelmaster-qt':
        assert '$ORIGIN/../lib' in dynamic, 'app does not resolve staged native libraries'
    # CUDA/TensorRT modules are optional; the app/engine/AI/ORT CPU path must resolve.
    if 'providers_' not in path.name:
        linked = subprocess.run(['ldd', str(path)], text=True, capture_output=True, check=True)
        assert 'not found' not in linked.stdout, f'unresolved native library: {relative}\n{linked.stdout}'
models = os.environ.get('PM_MODELS', '')
assert models and Path(models).is_dir(), 'set PM_MODELS to the external model directory'
for name in ['home', 'config', 'cache', 'data', 'runtime']:
    (out / name).mkdir(mode=0o700)
env = os.environ.copy()
for name in list(env):
    if name.startswith(('PM_', 'QT_', 'LD_')) or name == 'ORT_DYLIB_PATH':
        env.pop(name)
env.update(HOME=str(out / 'home'), XDG_CONFIG_HOME=str(out / 'config'),
           XDG_CACHE_HOME=str(out / 'cache'), XDG_DATA_HOME=str(out / 'data'),
           XDG_RUNTIME_DIR=str(out / 'runtime'), PM_MODELS=str(Path(models).resolve()),
           QT_QPA_PLATFORM='offscreen', LD_DEBUG='files', LD_DEBUG_OUTPUT=str(out / 'loader'))

def chunk(kind, data):
    return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
raw = b''.join(b'\0' + bytes(v for x in range(96) for v in (x * 255 // 95, y * 255 // 63, (x // 12 + y // 8) % 2 * 255)) for y in range(64))
chart = out / 'chart 96x64.png'
chart.write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 96, 64, 8, 2, 0, 0, 0)) + chunk(b'IDAT', zlib.compress(raw)) + chunk(b'IEND', b''))
command = [str(root / 'bin/pixelmaster-qt'), str(chart), '--adjust', '0', '12',
           '--export', str(out / 'export 96x64.jpg'), '--grab', str(out / 'grab.png')]
observed = {}
worker_hashes = {hashlib.sha256(path.read_bytes()).hexdigest() for path in workers}
with (out / 'app.log').open('w') as log:
    process = subprocess.Popen(command, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 90
    while process.poll() is None and time.monotonic() < deadline:
        try:
            children = Path(f'/proc/{process.pid}/task/{process.pid}/children').read_text().split()
            for child in children:
                try:
                    target = os.readlink(f'/proc/{child}/exe')
                    if 'pm-halide-worker-' in target and target not in observed:
                        digest = hashlib.sha256(Path(f'/proc/{child}/exe').read_bytes()).hexdigest()
                        assert digest in worker_hashes, f'worker bytes not from package: {target}'
                        observed[target] = digest
                except (FileNotFoundError, PermissionError):
                    pass
        except FileNotFoundError:
            pass
        time.sleep(0.02)
    if process.poll() is None:
        process.kill()  # Only the verifier's own child; never an existing user process.
        process.wait()
        sys.exit(f'app timed out; see {out / "app.log"}')
assert process.returncode == 0, f'app exit={process.returncode}; see {out / "app.log"}'
grab = (out / 'grab.png').read_bytes()
assert grab[:8] == b'\x89PNG\r\n\x1a\n'
assert min(struct.unpack('>II', grab[16:24])) > 64, 'empty UI grab'
jpeg = (out / 'export 96x64.jpg').read_bytes()
assert jpeg[:2] == b'\xff\xd8' and jpeg[-2:] == b'\xff\xd9', 'invalid JPEG export'
pos = 2
dimensions = None
while pos < len(jpeg):
    assert jpeg[pos] == 255, 'bad JPEG marker'
    marker = jpeg[pos + 1]
    pos += 2
    size = int.from_bytes(jpeg[pos:pos+2], 'big')
    if marker in (0xc0, 0xc1, 0xc2):
        height, width = struct.unpack('>HH', jpeg[pos+3:pos+7])
        dimensions = [width, height]
        break
    pos += size
assert dimensions == [96, 64], f'wrong export dimensions: {dimensions}'
loader = '\n'.join(path.read_text(errors='replace') for path in out.glob('loader.*'))
initialized = {Path(path.strip()).resolve() for path in re.findall(r'calling init: ([^\n]+)', loader)}
for path in [root / 'lib/libpm_engine.so', root / 'lib/libpm_ai.so', root / 'bin/onnxruntime-gpu/lib/libonnxruntime.so']:
    assert path.resolve() in initialized, f'no staged loader evidence: {path}'
assert not re.search(r'calling init: .*?/(src-tauri/target|qt-pixcake-stage)/', loader), 'loaded developer library'
assert observed, 'no automatically selected bundled worker observed'
report = dict(prefix=str(root), exit_code=process.returncode, export_dimensions=dimensions,
              worker_executables=observed, command=command,
              app_sha256=hashlib.sha256((root / 'bin/pixelmaster-qt').read_bytes()).hexdigest(),
              checks=['isolated HOME', 'no worker/ORT overrides', 'relative ELF rpath',
                      'native dependency resolution', 'staged engine/AI/ORT loaded',
                      'JPEG export', 'PNG UI grab', 'no private models/keys/source/cache'])
(out / 'result.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, ensure_ascii=False, indent=2))
PY
