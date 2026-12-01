"""CPU fixtures only: no weights, CUDA, downloads, or training are executed."""
import importlib.util
import json
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('pair_generation', ROOT / 'tools/gen_pairs_gpu.py')
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)


def image(path, value=80):
    path.parent.mkdir(parents=True, exist_ok=True)
    assert cv2.imwrite(str(path), np.full((32, 40, 3), value, np.uint8))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    weight = tmp_path / 'weight.onnx'
    weight.write_bytes(b'fixture weights only')
    monkeypatch.setattr(gen, 'get_model', lambda key: SimpleNamespace(path=weight))
    instances, calls = [], []
    guard = threading.Lock()

    class Fake:
        def __init__(self, provider=None, threads=None):
            self.threads = threads
            self.rt = self
            self.owner = threading.get_ident()
            self.mask_calls = 0
            with guard: instances.append(self)

    def mask(rt, x, region, params):
        assert rt.owner == threading.get_ident()
        rt.mask_calls += 1
        time.sleep(.005)
        return np.ones(x.shape[:2] + (1,), np.float32) * .5

    def op(rt, x, strength, params, mask):
        assert rt.owner == threading.get_ident()
        assert mask.shape == x.shape[:2] + (1,)
        with guard: calls.append((rt, id(mask), strength, params))
        return np.clip(x + mask * strength / 1000, 0, 1)

    monkeypatch.setattr(gen.teacher, 'TuringRetoucher', Fake)
    monkeypatch.setattr(gen.teacher, 'skin_mask', mask)
    monkeypatch.setattr(gen.teacher, 'textured_smooth', op)
    monkeypatch.setattr(gen.teacher, 'neutral_gray', op)
    return SimpleNamespace(weight=weight, instances=instances, calls=calls)


def invoke(src, out, *extra):
    return gen.main(['--src', str(src), '--out', str(out), '--device', 'cpu',
                     '--size', '32', '--workers', '3', '--dataset', 'fixture', *extra])


def test_thread_local_shared_mask_and_commits(tmp_path, fake):
    src, out = tmp_path / 'src', tmp_path / 'pairs-v2'
    for i in range(12): image(src / f'{i:05}.png', i + 50)
    assert invoke(src, out) == 0
    assert len({r.owner for r in fake.instances}) > 1
    assert len(fake.instances) == len({r.owner for r in fake.instances})
    assert sum(r.mask_calls for r in fake.instances) == 12
    assert all(r.threads == 2 for r in fake.instances)
    assert json.loads((out / 'generation_runtime.json').read_text())['ort_threads'] == 2
    assert len(fake.calls) == 24
    # Each pair of single operators consumes the same actual mask object.
    for i in range(0, len(fake.calls), 2):
        # Calls from other threads may interleave: group mask identities by owner instead.
        pass
    counts = {}
    for r, mask_id, strength, p in fake.calls:
        counts[(r.owner, mask_id)] = counts.get((r.owner, mask_id), 0) + 1
        assert p.max_side is None
        assert strength == 100
    assert all(n % 2 == 0 for n in counts.values())
    commits = list((out / 'commits').glob('*.json'))
    assert len(commits) == 12
    for p in commits:
        record = json.loads(p.read_text())
        assert record['status'] == 'complete'
        assert len(record['artifacts']) == 5
        for rel, h in record['artifacts'].items():
            assert gen.sha(out / rel) == h
    before = len(fake.calls)
    assert invoke(src, out) == 0
    assert len(fake.calls) == before  # committed images do not rerun teachers


def test_partial_download_and_duplicate_stems(tmp_path):
    src = tmp_path / 'src'
    image(src / 'valid.png')
    image(src / 'pending.png')
    (src / 'pending.png.aria2').write_bytes(b'partial')
    image(src / 'hidden.tmp.png')
    (src / 'bad.png').write_bytes(b'not a png')
    jobs = gen.discover(src, '*.png', 'ffhq')
    assert {p.name for _, p in jobs} == {'valid.png', 'bad.png'}
    with pytest.raises(ValueError, match='decoded'):
        gen.decode(src / 'bad.png', 32)
    image(src / 'other' / 'valid.png')
    with pytest.raises(ValueError, match='duplicate stem'):
        gen.discover(src, '*.png', 'ffhq')
    assert gen.discover(src / 'other', '*.png', 'fivek')[0][0] == 'fivek--valid'


def test_teacher_signature_mismatch_refuses_resume(tmp_path, fake):
    src, out = tmp_path / 'src', tmp_path / 'out'
    image(src / 'a.png')
    assert invoke(src, out) == 0
    original = (out / 'manifest.json').read_bytes()
    fake.weight.write_bytes(b'changed teacher weight')
    with pytest.raises(ValueError, match='signature/contract mismatch'):
        invoke(src, out)
    assert (out / 'manifest.json').read_bytes() == original


def test_signature_covers_sources_full_params_and_size(tmp_path, fake):
    one = gen.teacher_contract(['textured'], 32)['textured']
    payload = one['contract']
    assert set(payload['source_sha256']) == {'runtime', 'retouch'}
    assert 'gen_pairs_gpu' not in json.dumps(payload)
    assert payload['params'] == vars(gen.teacher.Params(max_side=None, textured_smooth=100))
    assert set(payload['models']) == {'skin_full_seg', 'textured_skin_smoothing'}
    assert one['signature'] != gen.teacher_contract(['textured'], 64)['textured']['signature']


def test_interrupted_write_requires_commit_and_regenerates(tmp_path, fake, monkeypatch):
    src, out = tmp_path / 'src', tmp_path / 'out'
    image(src / 'a.png')
    original = gen.atomic_png
    counter = [0]

    def fail_second(path, data):
        counter[0] += 1
        if counter[0] == 2: raise IOError('simulated interrupted output')
        original(path, data)
    monkeypatch.setattr(gen, 'atomic_png', fail_second)
    assert invoke(src, out) == 1
    assert not (out / 'commits' / 'fixture--a.json').exists()
    monkeypatch.setattr(gen, 'atomic_png', original)
    assert invoke(src, out) == 0
    target = out / 'textured/target/fixture--a.png'
    target.write_bytes(b'corrupt output')
    previous = len(fake.calls)
    assert invoke(src, out) == 0
    assert len(fake.calls) > previous
    assert cv2.imread(str(target)) is not None
    assert not list(out.rglob('*.tmp.png'))


def test_legacy_refusal_and_unverified_blemish(tmp_path, fake):
    src = tmp_path / 'src'
    image(src / 'a.png')
    with pytest.raises(SystemExit):
        invoke(src, ROOT / 'data/pairs')
    out = tmp_path / 'legacy'
    out.mkdir()
    (out / 'target.png').write_bytes(b'old')
    with pytest.raises(ValueError, match='unversioned'):
        invoke(src, out)
    with pytest.raises(SystemExit):
        invoke(src, tmp_path / 'out', '--presets', 'blemish')
    assert not (tmp_path / 'out').exists()


def test_cpu_and_gpu_visibility_contract(monkeypatch):
    assert gen.configure_device('cpu') == 'CPUExecutionProvider'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', '0')
    with pytest.raises(ValueError, match='exactly 1'):
        gen.configure_device('cuda')


def test_atomic_png_same_directory_replace(tmp_path, monkeypatch):
    real = gen.os.replace
    seen = []
    def replace(src, dest):
        assert Path(src).parent == Path(dest).parent
        assert str(src).endswith('.tmp.png')
        seen.append((src, dest))
        real(src, dest)
    monkeypatch.setattr(gen.os, 'replace', replace)
    gen.atomic_png(tmp_path / 'x.png', np.zeros((16, 16, 3), np.uint8))
    assert seen and cv2.imread(str(tmp_path / 'x.png')).shape == (16, 16, 3)
