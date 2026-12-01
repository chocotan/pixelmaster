#!/usr/bin/env python3
"""Generate versioned, atomic teacher pairs. Default teachers: textured / neutral_gray.

Use a NEW output (e.g. data/pairs-v2); legacy data/pairs is intentionally untouched.
Every image is complete only after its commit JSON and all artifact hashes validate.
CUDA runs are restricted to physical GPU 1 (RTX 3080); --device cpu supports fixtures.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from turing_sdk import retouch as teacher
from turing_sdk.models import get as get_model

PRESETS = {
    'blemish': dict(blemish=100),
    'textured': dict(textured_smooth=100),
    'neutral_gray': dict(neutral_gray=100),
    'standard': dict(blemish=70, textured_smooth=60, neutral_gray=45),
    'natural': dict(blemish=60, textured_smooth=40, neutral_gray=30),
}
MODEL_KEYS = {'textured': ['textured_skin_smoothing'], 'neutral_gray': ['zxh'],
              'blemish': ['blemish', 'lama_inpaint'],
              'standard': ['blemish', 'lama_inpaint', 'textured_skin_smoothing', 'zxh'],
              'natural': ['blemish', 'lama_inpaint', 'textured_skin_smoothing', 'zxh']}
SCHEMA = 2


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def pending(path):
    """Never decode an aria2 partial or any temporary download filename."""
    path = Path(path)
    name = path.name.lower()
    return (not path.is_file() or path.is_symlink() or
            Path(str(path) + '.aria2').exists() or
            any(part in name for part in ('.aria2', '.part', '.tmp', '.temp', '.download', '.crdownload')) or
            name.startswith('.'))


def decode(path, size):
    if pending(path):
        raise ValueError(f'pending/temporary source: {path}')
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 16:
        raise ValueError(f'invalid decoded image dimensions: {path}')
    h, w = image.shape[:2]
    scaled = (max(1, round(w * size / max(h, w))), max(1, round(h * size / max(h, w))))
    image = cv2.resize(image, scaled, interpolation=cv2.INTER_AREA)
    if min(image.shape[:2]) < 16 or max(image.shape[:2]) != size:
        raise ValueError(f'invalid resized image dimensions: {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w') as f:
            json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def atomic_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix='.', suffix='.tmp.png')
    os.close(fd)
    try:
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(tmp, image): raise IOError(f'PNG encoding failed: {path}')
        with open(tmp, 'rb') as f: os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def configure_device(device, gpu='1'):
    if device == 'cpu': return 'CPUExecutionProvider'
    expected_name = {'0': 'RTX 5090', '1': 'RTX 3080'}[gpu]
    visible = os.environ.setdefault('CUDA_VISIBLE_DEVICES', gpu)
    if visible != gpu:
        raise ValueError(f'CUDA_VISIBLE_DEVICES must be exactly {gpu}; explicit selected GPU mismatch')
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,name', '--format=csv,noheader'],
                            check=True, capture_output=True, text=True)
    if not any(line.split(',', 1)[0].strip() == gpu and expected_name in line
               for line in result.stdout.splitlines()):
        raise ValueError(f'physical GPU{gpu} must be {expected_name}; refusing a different device')
    import onnxruntime as ort
    if 'CUDAExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('CUDAExecutionProvider unavailable; refusing silent CPU fallback')
    return 'CUDAExecutionProvider'


def teacher_contract(presets, size, validation=None):
    sources = {name: sha(ROOT / 'turing_sdk' / (name + '.py')) for name in ('retouch', 'runtime')}
    contracts = {}
    for name in presets:
        params = asdict(teacher.Params(max_side=None, **PRESETS[name]))
        models = {key: sha(get_model(key).path) for key in ['skin_full_seg'] + MODEL_KEYS[name]}
        payload = dict(schema=SCHEMA, preset=name, params=params, models=models,
                       source_sha256=sources, size=size, resize='INTER_AREA',
                       output_quantization='round-to-uint8-png', teacher_validation=validation)
        contracts[name] = dict(signature=digest(payload), contract=payload)
    return contracts


def discover(src, pattern, dataset, limit=0):
    files = [f for f in sorted(src.rglob(pattern)) if not pending(f)]
    seen = {}
    for f in files:
        if f.stem in seen:
            raise ValueError(f'duplicate stem in dataset {dataset}: {seen[f.stem]} and {f}')
        seen[f.stem] = f
    if limit: files = files[:limit]
    return [(dataset + '--' + f.stem, f) for f in files]


class Generator:
    def __init__(self, out, contracts, provider, size, skip_skinless=False, factory=None, ort_threads=2):
        self.out, self.contracts = Path(out), contracts
        self.provider, self.size, self.skip_skinless = provider, size, skip_skinless
        self.local = threading.local()
        self.factory = factory or (lambda: teacher.TuringRetoucher(provider=provider, threads=ort_threads))

    def retoucher(self):
        if not hasattr(self.local, 'retoucher'):
            r = self.factory()
            if self.provider == 'CUDAExecutionProvider':
                for key in ['skin_full_seg'] + list(dict.fromkeys(k for n in self.contracts for k in MODEL_KEYS[n])):
                    if 'CUDAExecutionProvider' not in r.rt.session(key).get_providers():
                        raise RuntimeError(f'{key} failed CUDA provider initialization')
            self.local.retoucher = r
        return self.local.retoucher

    def signatures(self):
        return {k: v['signature'] for k, v in self.contracts.items()}

    def complete(self, key, source_hash):
        path = self.out / 'commits' / (key + '.json')
        if not path.exists(): return False
        record = json.loads(path.read_text())
        if record['teacher_signatures'] != self.signatures():
            raise ValueError(f'teacher signature mismatch for {key}; use a new output directory')
        if record['source_sha256'] != source_hash:
            raise ValueError(f'source changed for {key}; use a new dataset namespace/output')
        if record['status'] == 'skipped-skinless': return True
        return all((self.out / name).is_file() and sha(self.out / name) == value
                   for name, value in record['artifacts'].items()) and bool(record['artifacts'])

    def work(self, job):
        key, path = job
        try:
            source_hash = sha(path)
            if self.complete(key, source_hash): return 'resumed', key
            rgb = decode(path, self.size)
            r = self.retoucher()
            base = teacher.Params(max_side=None)
            x = rgb.astype(np.float32) / 255.0
            mask = np.asarray(teacher.skin_mask(r.rt, x, 'auto', base))
            if mask.ndim == 2: mask = mask[..., None]
            if mask.shape != x.shape[:2] + (1,) or not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
                raise ValueError('teacher mask violates shape/range contract')
            record = dict(schema=SCHEMA, source=str(path.resolve()), source_sha256=source_hash,
                          teacher_signatures=self.signatures(), shape=list(rgb.shape), artifacts={})
            if self.skip_skinless and float(mask.mean()) < .02:
                record['status'] = 'skipped-skinless'
            else:
                artifacts = {f'masks/{key}.png': np.rint(mask[..., 0] * 255).astype(np.uint8)}
                for name, info in self.contracts.items():
                    p = teacher.Params(**info['contract']['params'])
                    y = x.copy()
                    # Low-level single operators accept an explicit, shared mask. Never use the
                    # facade.process() (which may recompute masks / consume self.params).
                    if p.blemish:
                        y = teacher.blemish_inpaint(r.rt, y, p.blemish, p, mask=mask)
                    if p.textured_smooth:
                        y = teacher.textured_smooth(r.rt, y, p.textured_smooth, p, mask=mask)
                    if p.neutral_gray:
                        y = teacher.neutral_gray(r.rt, y, p.neutral_gray, p, mask=mask)
                    y = np.asarray(y)
                    if y.shape != x.shape or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
                        raise ValueError(f'{name} teacher output violates shape/range contract')
                    artifacts[f'{name}/input/{key}.png'] = rgb
                    artifacts[f'{name}/target/{key}.png'] = np.rint(y * 255).astype(np.uint8)
                for rel, image in artifacts.items():
                    atomic_png(self.out / rel, image)
                    record['artifacts'][rel] = sha(self.out / rel)
                record['status'] = 'complete'
            if pending(path) or sha(path) != source_hash:
                raise ValueError('source changed during generation; image not committed')
            for name, expected in next(iter(self.contracts.values()))['contract']['source_sha256'].items():
                if sha(ROOT / 'turing_sdk' / (name + '.py')) != expected:
                    raise ValueError('teacher source changed during generation; use new output version')
            atomic_json(self.out / 'commits' / (key + '.json'), record)
            return ('skipped' if record['status'] == 'skipped-skinless' else 'ok'), key
        except Exception as e:
            return 'error', f'{key}: {e!r}'


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--src', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--presets', nargs='*', choices=list(PRESETS), default=['textured', 'neutral_gray'])
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--ort-threads', type=int, default=2, help='CPU threads per ORT session, including CUDA fallback ops')
    ap.add_argument('--glob', default='*.png')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--skip-skinless', action='store_true')
    ap.add_argument('--dataset', help='stable dataset namespace (default: source name + source-path hash)')
    ap.add_argument('--device', choices=['cuda', 'cpu'], default='cuda')
    ap.add_argument('--gpu', choices=['0', '1'], default='1', help='physical GPU: 0=RTX5090, 1=RTX3080')
    ap.add_argument('--teacher-validation', help='JSON attestation required for any blemish-containing preset')
    a = ap.parse_args(argv)
    if a.size < 16 or a.workers < 1 or a.ort_threads < 1 or not a.presets or len(set(a.presets)) != len(a.presets):
        ap.error('size >=16, workers >=1, and unique nonempty presets required')
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    if out == (ROOT / 'data/pairs').resolve():
        ap.error('legacy data/pairs is read-only; use data/pairs-v2 or a new version directory')
    if not src.is_dir(): ap.error('source directory does not exist')
    dataset = a.dataset or (src.name + '-' + hashlib.sha256(str(src).encode()).hexdigest()[:10])
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', dataset): ap.error('dataset must be a safe namespace')
    validation = None
    needs_validation = any(PRESETS[n].get('blemish', 0) for n in a.presets)
    if needs_validation:
        if not a.teacher_validation:
            ap.error('blemish teacher is NOT validated; supply --teacher-validation after lead verifies its preprocessing/output')
        validation = json.loads(Path(a.teacher_validation).read_text())
        if validation.get('validated') is not True or not validation.get('evidence'):
            ap.error('teacher attestation must contain validated=true and evidence')
    contracts = teacher_contract(a.presets, a.size, validation)
    if needs_validation:
        actual = {k: v['signature'] for k, v in teacher_contract(a.presets, a.size).items()}
        if validation.get('teacher_signatures') != actual:
            ap.error('teacher attestation does not match current models/source/Params/size')
    jobs = discover(src, a.glob, dataset, a.limit)
    provider = configure_device(a.device, a.gpu)
    import fcntl
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.generation.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = out / 'manifest.json'
        manifest = dict(schema=SCHEMA, teachers=contracts, skip_skinless=a.skip_skinless,
                        completion='commits/<dataset>--<stem>.json plus verified artifact hashes')
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError('output signature/contract mismatch; refusing resume, use a new directory')
        elif any(p.name != '.generation.lock' for p in out.iterdir()):
            raise ValueError('nonempty unversioned output; refusing resume')
        else: atomic_json(manifest_path, manifest)
        runtime_path = out / 'generation_runtime.json'
        execution = dict(provider=provider, ort_threads=a.ort_threads,
                         physical_gpu=a.gpu if a.device == 'cuda' else None)
        if runtime_path.exists():
            if json.loads(runtime_path.read_text()) != execution:
                raise ValueError('generation runtime mismatch; use a new output directory')
        elif (out / 'commits').exists() and any((out / 'commits').glob('*.json')):
            raise ValueError('existing commits have no generation runtime identity; use a new directory')
        else:
            atomic_json(runtime_path, execution)
        generator = Generator(out, contracts, provider, a.size, a.skip_skinless, ort_threads=a.ort_threads)
        stats = dict(ok=0, resumed=0, skipped=0, error=0)
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=a.workers) as executor:
            for i, (state, message) in enumerate(executor.map(generator.work, jobs), 1):
                stats[state] += 1
                if state == 'error': print('ERR', message, flush=True)
                if i % 50 == 0 or i == len(jobs):
                    print(f'{i}/{len(jobs)} {stats} elapsed={time.monotonic()-start:.1f}s', flush=True)
        print('done', stats, flush=True)
        return int(bool(stats['error']))


if __name__ == '__main__':
    sys.exit(main())
