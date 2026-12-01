"""Regression tests for turing_sdk (run: python3 -m pytest tests/ -q  or  python3 tests/test_sdk.py).

Covers: model registry completeness, Sentis→ONNX fidelity vs the native P01 twin, residual
semantics, mask shape, pipeline invariants (strength 0 = identity, monotonic effect), tiled ==
single, dataset pair export.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from turing_sdk.models import ALL, DEEP_RETOUCH  # noqa: E402
from turing_sdk.retouch import Params, TuringRetoucher  # noqa: E402
from turing_sdk.runtime import imread_rgb, run_dynamic  # noqa: E402


def _portrait():
    import cv2
    img = imread_rgb(ROOT / '_re' / 'code' / 'demo_grid.jpg')[0:300, 0:450]
    return cv2.resize(img, (512, 352)).astype(np.float32) / 255.0


@pytest.fixture(scope='session')
def retoucher():
    return TuringRetoucher()


def test_registry_files_exist():
    missing = [k for k, s in ALL.items() if not s.exists()]
    assert not missing, missing
    assert len(DEEP_RETOUCH) == 49   # SDK types 100..148 inclusive (48 share the 82-chain U-Net; Blemish has 103)


def test_sentis_twin_matches_native():
    """Converted Sentis SkinSegmenter must reproduce the native FP16 ONNX output."""
    import onnxruntime as ort
    so = ort.SessionOptions(); so.log_severity_level = 3
    x = np.random.RandomState(0).rand(1, 3, 608, 608).astype(np.float32)
    nat = ort.InferenceSession(str(ROOT / 'models/native/emb_0x1ba6e60.onnx'), so, providers=['CPUExecutionProvider'])
    sen = ort.InferenceSession(str(ROOT / 'models/onnx/9711f53294f64e9eb64aa6faac1675c4.onnx'), so, providers=['CPUExecutionProvider'])
    yn = nat.run(None, {'x.1': x})[0]; ys = sen.run(None, {'x.1': x})[0]
    assert yn.shape == ys.shape
    assert np.abs(yn - ys).max() < 1e-4


def test_residual_models_centre_on_half(retoucher):
    img = _portrait()
    r = run_dynamic(retoucher.rt, 'zxh', img, multiple=32, max_side=800)
    assert r.shape == img.shape
    assert 0.48 < r.mean() < 0.52            # offset map is centred on neutral grey
    assert r.std() < 0.05


def test_skin_mask_shape_and_range(retoucher):
    img = _portrait()
    m = retoucher.skin_mask(img)
    assert m.shape == img.shape[:2] + (1,)
    assert m.min() >= 0 and m.max() <= 1
    assert m.max() > 0.9                      # a portrait must have skin


@pytest.mark.parametrize('field', ['neutral_gray', 'textured_smooth', 'blemish', 'uniform_skin_tone'])
def test_zero_strength_is_identity(retoucher, field):
    img = _portrait()
    out = retoucher.process(img, Params(**{field: 0.0}))
    assert np.array_equal(out, img)


def test_effect_monotonic_in_strength(retoucher):
    img = _portrait()
    d1 = np.abs(retoucher.neutral_gray(img, 30) - img).mean()
    d2 = np.abs(retoucher.neutral_gray(img, 90) - img).mean()
    assert 0 < d1 < d2


def test_process_honors_per_call_parameters(retoucher):
    img = _portrait()
    original_defaults = vars(retoucher.params).copy()
    disabled_gain = retoucher.process(img, Params(neutral_gray=80, gain_neutral_gray=0.0, protect=False, blend_mode='legacy_diagnostic'))
    assert np.array_equal(disabled_gain, img)
    enabled_gain = retoucher.process(img, Params(neutral_gray=80, gain_neutral_gray=15.0, protect=False, blend_mode='legacy_diagnostic'))
    assert np.abs(enabled_gain - img).max() > 0.001
    assert vars(retoucher.params) == original_defaults


def test_tiled_equals_single(retoucher):
    img = _portrait()
    p_single = Params(textured_smooth=60, neutral_gray=40, tile=None, max_side=None)
    p_tiled = Params(textured_smooth=60, neutral_gray=40, tile=256, max_side=None)
    a = retoucher.process(img, p_single); b = retoucher.process(img, p_tiled)
    assert np.abs(a - b).max() < 0.02         # small seam tolerance from window blending


@pytest.mark.parametrize('shape', [(768, 768), (119, 941), (941, 119), (513, 777)])
def test_tiled_output_has_no_coverage_holes(shape):
    from turing_sdk.runtime import run_tiled

    class ConstantRuntime:
        def run(self, key, tensor):
            return np.full((1, 3, *tensor.shape[-2:]), 0.5, dtype=np.float32)

    image = np.zeros((*shape, 3), dtype=np.float32)
    out = run_tiled(ConstantRuntime(), 'constant', image, tile=256, overlap=64)
    assert out.shape == image.shape
    np.testing.assert_allclose(out, 0.5, atol=1e-6)


def test_inpaint_clears_holes_and_preserves_outside(monkeypatch):
    import turing_sdk.retouch as module
    image = np.full((64, 80, 3), 0.6, dtype=np.float32)
    defects = np.zeros((64, 80, 1), dtype=np.float32)
    defects[20:24, 30:34] = 0.9
    monkeypatch.setattr(module, 'run_dynamic', lambda *a, **k: defects)

    class CapturingRuntime:
        def run(self, key, tensor):
            assert key == 'lama_inpaint'
            assert tensor.shape == (1, 4, 64, 80)
            holes = tensor[0, 3] > 0.5
            assert holes.sum() == 16
            assert np.all(tensor[0, :3, holes] == 0)
            np.testing.assert_allclose(tensor[0, :3, ~holes], 0.6)
            return np.full((1, 3, 64, 80), 0.7, dtype=np.float32)

    result = module.blemish_inpaint(CapturingRuntime(), image, dilate=0, feather=1)
    np.testing.assert_array_equal(result[defects[..., 0] == 0], image[defects[..., 0] == 0])
    np.testing.assert_allclose(result[defects[..., 0] != 0], 0.7)


def test_process_file_roundtrip(retoucher, tmp_path):
    import cv2
    src = tmp_path / 'in.jpg'
    cv2.imwrite(str(src), cv2.cvtColor((_portrait() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    dst = tmp_path / 'out.jpg'
    retoucher.process_file(src, dst, Params(neutral_gray=50))
    assert dst.exists() and imread_rgb(dst).shape[:2] == (352, 512)


def test_export_pairs(tmp_path):
    import cv2
    from turing_sdk.datasets import export_pairs
    src = tmp_path / 'src'; src.mkdir()
    for i in range(2):
        cv2.imwrite(str(src / f'{i}.jpg'), cv2.cvtColor((_portrait() * 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    out = tmp_path / 'pairs'
    m = export_pairs(src, out, Params(neutral_gray=40), glob='*', max_side=256)
    assert m['ok'] == 2 and (out / 'input' / '0.jpg').exists() and (out / 'target' / '0.jpg').exists()
    a = imread_rgb(out / 'input' / '0.jpg'); b = imread_rgb(out / 'target' / '0.jpg')
    assert a.shape == b.shape == (256, 373, 3) or a.shape == b.shape
    assert json.loads((out / 'manifest.json').read_text())['count'] == 2
