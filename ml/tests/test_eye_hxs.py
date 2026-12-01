"""Independent CPU fixtures for actual Shader705pass1 opaque subset; no ONNX/GPU."""
import math
import numpy as np
import pytest

from turing_sdk.eye_hxs import (EYE_HXS_CONTRACT, blend_eye_hxs, eye_edge_fade,
                               teacher_eye)


def pixel_reference(c, b, r, protect, full, degree, full_intensity, edge):
    """Scalar instruction branches; independent of vector implementation helpers."""
    def ll(a, control):
        out = []
        for s, u in zip(a, control):
            if u < .5:
                v = s + 2*u
                v = 0 if v < 1 else v-1
            else:
                v = min(s + 2*(u-.5), 1)
            out.append(v)
        return out
    p = ll(c, r)
    q = list(b) if all(abs(u-.5) < .002 for u in r) else ll(b, r)
    diffs = []
    for po, co, qo in zip(p, c, q):
        d = abs(po-co)
        diffs.append(min(d + 3*abs(qo-po)*min(20*d, 1), 1))
    a = max(diffs)
    z = 1-a
    z = z*z
    k = min(2*(1-z*z), 1)
    k = k*k*(3-2*k)
    w = max(0, min(edge*full*full_intensity*degree*.01*(1-protect), 1))
    return np.array([base + w*(math.pow(qo + k*(po-qo), 1-.01*k)-base)
                     for base, po, qo in zip(b, p, q)])


@pytest.mark.parametrize('different_bottom', [False, True])
def test_matches_scalar_instruction_reference(different_bottom):
    rng = np.random.default_rng(124)
    original = rng.random((4, 7, 3))
    bottom = rng.random(original.shape) if different_bottom else original.copy()
    control = rng.random(original.shape)
    # Include the neutral bypass and branch thresholds, not only broad randoms.
    control[0, 0] = [.5, .5, .5]
    control[0, 1] = [.501, .499, .5]
    control[0, 2] = [.502001, .5, .5]
    skin = rng.random((4, 7, 1)); full = rng.random((4, 7, 1))
    edge = rng.random((4, 7, 1))
    got = blend_eye_hxs(original, bottom, control, skin_mask=skin, full_mask=full,
                        degree=73, full_intensity=.61, edge_mask=edge)
    expected = np.empty_like(got)
    for y in range(4):
        for x in range(7):
            expected[y, x] = pixel_reference(original[y, x], bottom[y, x], control[y, x],
                skin[y,x,0],full[y,x,0],73,.61,edge[y,x,0])
    np.testing.assert_allclose(got, expected, atol=2e-15, rtol=2e-15)


def test_pow_is_real_shader_step_not_simple_linear_light():
    source = np.full((1, 1, 3), .25, np.float64)
    control = np.full_like(source, .6)
    result = blend_eye_hxs(source, source, control, skin_mask=0, full_mask=1, edge_mask=1)
    simple = .25 + 2*.6 - 1
    assert result.min() > simple  # power exponent <1 slightly raises the .45 layer
    assert result.max() < .46
    expected = pixel_reference(source[0,0],source[0,0],control[0,0],0,1,100,1,1)
    np.testing.assert_allclose(result[0,0], expected, atol=1e-15)


def test_neutral_bypass_and_zero_power_boundary_are_finite():
    original = np.array([[[0.,1.,.2],[.7,.4,.6]]], np.float32)
    bottom = 1-original
    neutral = np.full_like(original, .5)
    out = blend_eye_hxs(original,bottom,neutral,skin_mask=0,full_mask=1,edge_mask=1)
    np.testing.assert_array_equal(out,bottom)
    zero = np.zeros_like(original)
    black = blend_eye_hxs(zero,zero,zero,skin_mask=0,full_mask=1,edge_mask=1)
    assert np.isfinite(black).all()
    np.testing.assert_array_equal(black,zero)


@pytest.mark.parametrize('which', ['skin','full','edge','intensity'])
def test_protection_polarity_and_fullmask(which):
    source = np.full((7,11,3),.3,np.float32);control = np.full_like(source,.65)
    kwargs = dict(skin_mask=0, full_mask=1, edge_mask=1, full_intensity=1)
    kwargs[{'skin':'skin_mask','full':'full_mask','edge':'edge_mask','intensity':'full_intensity'}[which]] = 1 if which=='skin' else 0
    out = blend_eye_hxs(source,source,control,**kwargs)
    np.testing.assert_array_equal(out,source)
    # Explicit engineering sclera ALLOW must be inverted for SkinMode1.
    allow = np.zeros((7,11,1),np.float32);allow[2:5,3:8]=1
    changed = blend_eye_hxs(source,source,control,skin_mask=1-allow,full_mask=1,edge_mask=1)
    np.testing.assert_array_equal(changed[allow[...,0]==0],source[allow[...,0]==0])
    assert np.all(changed[allow[...,0]==1]>source[allow[...,0]==1])


def test_degree_zero_exact_current_bottom_ignores_unused_network_arguments():
    bottom = np.random.default_rng(5).random((9,13,3))
    out = blend_eye_hxs(None,bottom,None,skin_mask=None,full_mask=None,degree=0)
    np.testing.assert_array_equal(out,bottom)
    assert not np.shares_memory(out,bottom)


def test_degree_scales_after_pow_and_all_masks():
    rng=np.random.default_rng(45)
    source=rng.random((8,12,3)).astype(np.float32)
    control=rng.random(source.shape).astype(np.float32)
    endpoint=blend_eye_hxs(source,source,control,skin_mask=.2,full_mask=.8,edge_mask=1)
    for degree in (25,50,75):
        out=blend_eye_hxs(source,source,control,skin_mask=.2,full_mask=.8,edge_mask=1,degree=degree)
        np.testing.assert_allclose(out,source+(endpoint-source)*degree/100,atol=1e-7)


def test_five_percent_fade_pixel_centers_and_default_applied():
    edge=eye_edge_fade(100,100,dtype=np.float64)
    # UV=.005; saturate(20*.005)=.1; cubic=.028 on both axes.
    assert edge[0,0,0]==pytest.approx(.028**2)
    assert edge[0,50,0]==pytest.approx(.028)
    assert edge[5,5,0]==1 and edge[50,50,0]==1
    np.testing.assert_allclose(edge,edge[::-1,::-1],atol=5e-15)
    src=np.full((100,100,3),.3,np.float64);control=np.full_like(src,.7)
    full=blend_eye_hxs(src,src,control,skin_mask=0,full_mask=1,edge_mask=1)
    fade=blend_eye_hxs(src,src,control,skin_mask=0,full_mask=1)
    np.testing.assert_allclose(fade,src+edge*(full-src),atol=2e-16)


@pytest.mark.parametrize('bad', [-.1,1.1,np.nan,np.inf])
def test_masks_reject_invalid_not_silently_clipped(bad):
    src=np.full((2,3,3),.4,np.float32)
    with pytest.raises(ValueError):
        blend_eye_hxs(src,src,src,skin_mask=bad,full_mask=1)
    with pytest.raises(ValueError):
        blend_eye_hxs(src,src,src,skin_mask=0,full_mask=bad)


@pytest.mark.parametrize('bad', [-1,101,float('nan'),float('inf'),True])
def test_invalid_degree_rejected(bad):
    src=np.full((2,3,3),.4,np.float32)
    with pytest.raises(ValueError):
        blend_eye_hxs(src,src,src,skin_mask=0,full_mask=1,degree=bad)


def test_invalid_shapes_dtypes_and_rgb_ranges_rejected():
    src=np.full((2,3,3),.4,np.float32)
    for bad in [np.ones((2,3,1),np.float32),np.ones_like(src,dtype=np.uint8),
                src-1,src+1,np.full_like(src,np.nan)]:
        with pytest.raises(ValueError):
            blend_eye_hxs(src,src,bad,skin_mask=0,full_mask=1)
    for mask in [None,np.zeros((2,3,3)),np.zeros((5,2))]:
        with pytest.raises(ValueError):
            blend_eye_hxs(src,src,src,skin_mask=mask,full_mask=1)


class FakeRuntime:
    def __init__(self,output=None):self.calls=[];self.output=output
    def run(self,key,tensor):
        self.calls.append((key,tensor.copy()))
        return self.output(tensor) if self.output else np.full_like(tensor,.6)


def test_teacher_no_model_degree0_and_explicit_masks_first():
    src=np.full((17,27,3),.4,np.float32);rt=FakeRuntime()
    out=teacher_eye(rt,src,skin_mask=None,full_mask=None,degree=0)
    np.testing.assert_array_equal(out,src);assert rt.calls==[]
    with pytest.raises(ValueError,match='explicitly'):
        teacher_eye(rt,src,skin_mask=None,full_mask=1)
    assert rt.calls==[]


@pytest.mark.parametrize('shape,padded', [((65,95,3),(96,96)),((321,500,3),(224,320))])
def test_teacher_single_eye_rgb_pack_max320_pad32_crop_back(shape,padded):
    src=np.linspace(.1,.7,np.prod(shape),dtype=np.float32).reshape(shape);before=src.copy()
    rt=FakeRuntime()
    got=teacher_eye(rt,src,skin_mask=0,full_mask=1,edge_mask=1)
    assert len(rt.calls)==1 and rt.calls[0][0]=='hxs'
    tensor=rt.calls[0][1];assert tensor.shape==(1,3,*padded)
    assert tensor.dtype==np.float32 and tensor.flags.c_contiguous
    assert tensor.min()>=.1 and tensor.max()<=.7
    assert got.shape==src.shape and np.isfinite(got).all()
    expected=blend_eye_hxs(src,src,np.full_like(src,.6),skin_mask=0,full_mask=1,edge_mask=1)
    np.testing.assert_allclose(got,expected,atol=3e-7)
    np.testing.assert_array_equal(src,before)


@pytest.mark.parametrize('output', [lambda x:np.zeros((1,1,*x.shape[2:]),np.float32),
                                   lambda x:np.full_like(x,np.nan),
                                   lambda x:np.full_like(x,1.1)])
def test_teacher_rejects_invalid_control_without_clipping(output):
    rt=FakeRuntime(output);src=np.full((32,32,3),.4,np.float32)
    with pytest.raises(ValueError):teacher_eye(rt,src,skin_mask=0,full_mask=1)


def test_contract_names_real_model_and_unresolved_mask_boundary():
    assert EYE_HXS_CONTRACT['sdk']==115
    assert EYE_HXS_CONTRACT['shader_pass']==1
    assert EYE_HXS_CONTRACT['guid']=='f33755df6ad74a149c7928ea656e3aab'
    assert 'unresolved' in EYE_HXS_CONTRACT['mask_producer']
