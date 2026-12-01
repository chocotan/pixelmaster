"""Opaque shader subset tests against literal per-channel branch arithmetic."""
import numpy as np
import pytest
from turing_sdk.blend import linear_light_opaque


def test_literal_shader_branches_and_mask_product():
    rng = np.random.default_rng(19)
    src = rng.random((17, 23, 3), dtype=np.float32)
    control = rng.random(src.shape, dtype=np.float32)
    fm = rng.random((17, 23, 1), dtype=np.float32)
    full = rng.random((17, 23, 1), dtype=np.float32)
    navel = rng.random((17, 23, 1), dtype=np.float32)
    actual = linear_light_opaque(src, control, .7, fm, full, navel)
    expected = np.empty_like(src)
    for y, x, c in np.ndindex(src.shape):
        s, r = float(src[y,x,c]), float(control[y,x,c])
        ll = max(s+2*r-1,0) if r < .5 else min(s+2*(r-.5),1)
        a = np.clip(float(fm[y,x,0])*float(full[y,x,0])*.7*(1-float(navel[y,x,0])),0,1)
        expected[y,x,c] = s*(1-a)+ll*a
    np.testing.assert_allclose(actual, expected, atol=2e-7, rtol=0)


def test_clamp_precedes_mask_blend():
    src = np.array([[[.9,.1,.4]]],np.float32)
    control = np.array([[[1.,0.,.5]]],np.float32)
    out = linear_light_opaque(src,control,.5)
    np.testing.assert_allclose(out,[[[.95,.05,.4]]],atol=1e-7)
    incorrect = np.clip(src + .5*(2*control-1),0,1)
    assert not np.allclose(out,incorrect)


@pytest.mark.parametrize('strength,mask,navel',[(0,1,0),(.8,0,0),(.8,1,1)])
def test_zero_effect_preserves_source(strength,mask,navel):
    src=np.full((5,7,3),.7,np.float32)
    out=linear_light_opaque(src,np.ones_like(src),strength,mask,1,navel)
    np.testing.assert_array_equal(out,src)


def test_neutral_half_control_preserves_source():
    src=np.array([[[0,.25,1]]],np.float32)
    np.testing.assert_array_equal(linear_light_opaque(src,np.full_like(src,.5),1),src)


@pytest.mark.parametrize('field', ['textured_smooth', 'neutral_gray'])
def test_explicit_candidate_uses_shader_not_heuristic_gain(monkeypatch, field):
    import turing_sdk.retouch as module
    source = np.full((16, 16, 3), .9, dtype=np.float32)
    control = np.ones_like(source)
    monkeypatch.setattr(module, 'run_dynamic', lambda *args, **kwargs: control)
    params = module.Params(protect=False, gain_textured=0, gain_neutral_gray=0,
                           blend_mode='linear_light_opaque_candidate', **{field: 50})
    result = module.TuringRetoucher().process(source, params)
    np.testing.assert_allclose(result, .95, atol=1e-7)


def test_nonfinite_rejected():
    src=np.zeros((1,1,3),np.float32)
    with pytest.raises(ValueError):linear_light_opaque(src,src,float('nan'))
