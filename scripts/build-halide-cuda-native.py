#!/usr/bin/env python3
"""Build and verify five CUDA native modules without changing their original AOT PTX."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import tomllib
import zlib

ROOT = Path(__file__).resolve().parents[1]
HALIDE = ROOT / 'src-tauri/pm-halide-worker/halide'
# Match Halide 21 CU_JIT_MAX_REGISTERS to preserve the original kernel occupancy.
FLAGS = {'arches': ['86', '89', '120'], 'ptxas': ['--maxrregcount=64'],
         'fatbinary': ['--64', '--compress-all', '--compress-mode=size'],
         'source_file': 'remove-final-nul-only'}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + '\n')


def read_ptx(path):
    raw = path.read_bytes()
    # Halide 21 device_code export replaces the AOT buffer's final NUL with LF.
    data = raw[:-1] + b'\0' if path.suffix == '.device_code' and raw.endswith(b'\n') else raw
    if not data.endswith(b'\0') or b'\0' in data[:-1] or not re.search(rb'\.target\s+sm_86\b', data):
        raise ValueError('expected complete compute-86 PTX or a Halide .device_code export')
    return raw, data


def inputs(args):
    manifest = tomllib.loads((HALIDE / 'aot-manifest.toml').read_text())['cuda_native']
    limits = tomllib.loads((HALIDE / 'resource-budget.toml').read_text())['kernel']
    if args.maxntid != manifest['maxntid'] or manifest['architectures'] != '86,89,120':
        raise ValueError('native launch/architecture spec differs from source authority')
    tools = {name: Path(args.cuda_bin, name).resolve() for name in ('ptxas', 'fatbinary')}
    provenance = {}
    for name, path in tools.items():
        digest = sha(path.read_bytes())
        if digest != manifest[name + '_sha256']:
            raise ValueError(f'{name} is not the pinned official CUDA tool')
        provenance[name] = {'sha256': digest, 'version': subprocess.check_output([str(path), '--version'], text=True)}
    sources = {str(path.relative_to(ROOT)): sha(path.read_bytes()) for path in
               [Path(__file__).resolve(), HALIDE / 'runtime/cuda_native.h', HALIDE / 'resource-budget.toml']}
    return tools, provenance, sources, limits


def module_spec(data, provenance):
    return {'ptx_sha256': sha(data), 'tools': provenance, 'flags': FLAGS}


def module_record(path, raw, data, key, identity, blob):
    return {'input': path.name, 'input_file_sha256': sha(raw), 'ptx_sha256': sha(data),
            'ptx_bytes': len(data), 'identity_bytes': len(identity), 'identity_sha256': sha(identity),
            'native_bytes': len(blob), 'native_sha256': sha(blob),
            'combined_payload_bytes': len(data) + len(identity) + len(blob), 'cache_key': key}


def measure(args, provenance, sources, limits):
    """Recompute from current source, cached files and actual merged-object section bytes."""
    out = Path(args.output).resolve()
    report = json.loads((out / 'cuda-native-build.json').read_text())
    records, payload = [], bytearray()
    for path in map(Path, args.ptx):
        raw, data = read_ptx(path)
        spec = module_spec(data, provenance)
        key = sha(json.dumps(spec, sort_keys=True).encode())
        cache = out / key
        stamp_bytes = (cache / 'provenance.json').read_bytes()
        stamp = json.loads(stamp_bytes)
        blob = (cache / 'native.fatbin').read_bytes()
        identity = (cache / 'identity.zlib').read_bytes()
        if stamp['spec'] != spec or stamp['native_sha256'] != sha(blob):
            raise ValueError('native cache provenance differs from pinned inputs or actual image')
        if (cache / 'source.ptx').read_bytes() != data[:-1] or zlib.decompress(identity) != data:
            raise ValueError('native source/identity differs from current original PTX')
        cubins = {arch: sha((cache / ('sm' + arch + '.cubin')).read_bytes()) for arch in FLAGS['arches']}
        if stamp['cubins'] != cubins:
            raise ValueError('native cached cubin SHA differs from actual files')
        record = module_record(path, raw, data, key, identity, blob)
        record['provenance_sha256'] = sha(stamp_bytes)
        if record['combined_payload_bytes'] > limits['max_ptx_bytes']:
            raise ValueError('original PTX + identity + native exceeds existing payload budget')
        records.append(record)
        for part in (identity, blob):
            payload.extend(b'\0' * (-len(payload) % 32))
            payload.extend(part)
    added = sum(r['identity_bytes'] + r['native_bytes'] for r in records)
    obj = out / 'cuda_native_images.o'
    if added > limits['max_ptx_bytes'] or obj.stat().st_size > limits['max_aot_object_bytes']:
        raise ValueError('aggregate payload or merged object exceeds existing resource budget')
    with tempfile.TemporaryDirectory(prefix='native-section-', dir=out) as temporary:
        section = Path(temporary) / 'payload.bin'
        subprocess.run(['objcopy', '--dump-section', '.rodata.pm_cuda_native=' + str(section), str(obj), str(Path(temporary) / 'object-copy.o')], check=True)
        if section.read_bytes() != payload:
            raise ValueError('merged object does not embed the exact measured identity/native payload')
    expected = {'schema': 1, 'flags': FLAGS, 'tools': provenance, 'sources': sources, 'modules': records,
                'added_payload_bytes': added, 'object_bytes': obj.stat().st_size,
                'object_sha256': sha(obj.read_bytes()),
                'limits': {k: limits[k] for k in ('max_ptx_bytes', 'max_aot_object_bytes')}}
    if report != expected:
        raise ValueError('native report differs from independently measured current artifacts')
    return report


def build(args, tools, provenance, sources, limits):
    out = Path(args.output).resolve()
    out.mkdir(parents=True, exist_ok=True)
    records, source = [], ['#include "cuda_native.h"\n']
    assembly = ['.section .rodata.pm_cuda_native,"a",@progbits\n']
    for index, path in enumerate(map(Path, args.ptx)):
        raw, data = read_ptx(path)
        spec = module_spec(data, provenance)
        key = sha(json.dumps(spec, sort_keys=True).encode())
        cache = out / key
        cache.mkdir(exist_ok=True)
        native = cache / 'native.fatbin'
        stamp = cache / 'provenance.json'
        cached = json.loads(stamp.read_text()) if stamp.exists() else {}
        cubins = {arch: sha(p.read_bytes()) for arch in FLAGS['arches']
                  if (p := cache / ('sm' + arch + '.cubin')).exists()}
        if not native.exists() or cached.get('spec') != spec or cached.get('native_sha256') != sha(native.read_bytes()) or cached.get('cubins') != cubins or len(cubins) != 3:
            (cache / 'source.ptx').write_bytes(data[:-1])
            commands = []
            for arch in FLAGS['arches']:
                command = ['ptxas', '-arch=sm_' + arch, *FLAGS['ptxas'], 'source.ptx', '-o', 'sm' + arch + '.cubin']
                subprocess.run([str(tools['ptxas']), *command[1:]], cwd=cache, check=True)
                commands.append(command)
            command = ['fatbinary', *FLAGS['fatbinary'], '--create=native.fatbin'] + ['--image3=kind=elf,sm=' + arch + ',file=sm' + arch + '.cubin' for arch in FLAGS['arches']]
            subprocess.run([str(tools['fatbinary']), *command[1:]], cwd=cache, check=True)
            commands.append(command)
            cubins = {arch: sha((cache / ('sm' + arch + '.cubin')).read_bytes()) for arch in FLAGS['arches']}
            write_json(stamp, {'spec': spec, 'native_sha256': sha(native.read_bytes()), 'cubins': cubins, 'commands': commands})
        identity, blob = zlib.compress(data, 9), native.read_bytes()
        (cache / 'identity.zlib').write_bytes(identity)
        record = module_record(path, raw, data, key, identity, blob)
        record['provenance_sha256'] = sha(stamp.read_bytes())
        records.append(record)
        for label, filename in [('identity', 'identity.zlib'), ('native', 'native.fatbin')]:
            symbol = f'pm_cuda_native_{label}_{index}'
            source.append(f'extern "C" const unsigned char {symbol}[];\n')
            assembly.append(f'.balign 32\n.global {symbol}\n.hidden {symbol}\n{symbol}:\n.incbin "{key}/{filename}"\n')
    source.append('static const PmCudaNativeImage images[] = {\n')
    for i, record in enumerate(records):
        source.append(f'{{pm_cuda_native_identity_{i},{record["identity_bytes"]},{record["ptx_bytes"]},pm_cuda_native_native_{i},{record["native_bytes"]}}},\n')
    source.append('};\nextern "C" const PmCudaNativeImage *pm_cuda_native_images(std::size_t *count) { *count = sizeof(images)/sizeof(images[0]); return images; }\n')
    (out / 'cuda_native_images.cpp').write_text(''.join(source))
    assembly.append('.section .note.GNU-stack,"",@progbits\n')
    (out / 'cuda_native_payload.S').write_text(''.join(assembly))
    subprocess.run([args.cxx, '-c', 'cuda_native_payload.S', '-o', 'cuda_native_payload.o'], cwd=out, check=True)
    subprocess.run([args.cxx, '-O2', '-std=c++17', '-I' + str(HALIDE / 'runtime'), '-c', 'cuda_native_images.cpp', '-o', 'cuda_native_table.o'], cwd=out, check=True)
    subprocess.run([args.cxx, '-r', 'cuda_native_table.o', 'cuda_native_payload.o', '-o', 'cuda_native_images.o'], cwd=out, check=True)
    obj = out / 'cuda_native_images.o'
    write_json(out / 'cuda-native-build.json', {'schema': 1, 'flags': FLAGS, 'tools': provenance, 'sources': sources,
               'modules': records, 'added_payload_bytes': sum(r['identity_bytes'] + r['native_bytes'] for r in records),
               'object_bytes': obj.stat().st_size, 'object_sha256': sha(obj.read_bytes()),
               'limits': {k: limits[k] for k in ('max_ptx_bytes', 'max_aot_object_bytes')}})
    measure(args, provenance, sources, limits)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ptx', action='append', help='selected original device_code or captured complete PTX')
    parser.add_argument('--maxntid', default='16,16,1')
    parser.add_argument('--cuda-bin', default='/opt/cuda/bin')
    parser.add_argument('--cxx', default='c++')
    parser.add_argument('--output')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--verify-tools-only', action='store_true')
    args = parser.parse_args()
    tools, provenance, sources, limits = inputs(args)
    if not args.verify_tools_only:
        if not args.output or not args.ptx or len(args.ptx) != 5:
            parser.error('exactly five --ptx inputs and --output are required')
        if args.verify_only:
            measure(args, provenance, sources, limits)
        else:
            build(args, tools, provenance, sources, limits)
