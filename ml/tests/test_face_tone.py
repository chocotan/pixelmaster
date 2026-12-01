"""Literal shader500 opaque fixtures; no real weights, ORT, GPU, download or training."""
import numpy as np
import pytest

from turing_sdk import face_tone


def test_literal_linear_light_then_weight_and_neutral_deadzone():
    source = np.array([[[.2,.8,.4],[.3,.4,.5]]],np.float64)
    control = np.array([[[.8,.2,.6],[.501,.499,.5]]],np.float64)
    actual = face_tone.blend_face_tone(source,control,50,.5,.8,.75)
    # clamp([.8,.2,.6]) happens first; total alpha=.15.
    expected = np.array([[[.29,.71,.43],[.3,.4,.5]]])
    np.testing.assert_allclose(actual,expected,atol=1e-15)


def test_deadzone_threshold_is_strict_and_all_rgb_must_be_neutral():
    source=np.full((1,4,3),.4,np.float64)
    control=np.full_like(source,.5)
    control[0,0]=[.501999,.498001,.5]
    control[0,1]=[.502,.5,.5]  # exact mathematical +.002 boundary: no neutral
    control[0,2]=[.5,.5,.503]
    control[0,3]=[.497,.5,.5]
    out=face_tone.blend_face_tone(source,control)
    np.testing.assert_array_equal(out[0,0],source[0,0])
    assert out[0,1,0]>.4
    assert out[0,2,2]>.4 and out[0,2,0]==pytest.approx(.4,abs=1e-15)
    assert out[0,3,0]<.4


def test_clamp_is_applied_before_partial_mask_and_degree():
    source=np.array([[[.95,.05,.5]]],np.float32)
    control=np.array([[[.9,.1,.5]]],np.float32)
    out=face_tone.blend_face_tone(source,control,50,.5)
    np.testing.assert_allclose(out,[[[.9625,.0375,.5]]],atol=1e-7)
    # A post-mix clamp would yield [1,0,.5], which this contract rejects.
    assert 0<out[0,0,1]<.05 and .95<out[0,0,0]<1


def test_segment_brush_edge_protection_and_source_ownership():
    source=np.full((2,2,3),.4,np.float32);control=np.full_like(source,.7)
    segment=np.array([[1,0],[1,1]],np.float32)
    brush=np.array([[[1],[1]],[[0],[1]]],np.float32)
    edge=np.array([[1,1],[1,0]],np.float32)
    out=face_tone.blend_face_tone(source,control,100,segment,brush,edge)
    np.testing.assert_allclose(out[0,0],[.8,.8,.8],atol=1e-7)
    np.testing.assert_array_equal(out[0,1],source[0,1]);np.testing.assert_array_equal(out[1],source[1])
    assert not np.shares_memory(out,source)


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_zero_degree_is_exact_and_never_runs_models(monkeypatch,dtype):
    def no_inference(*args,**kwargs):raise AssertionError('zero degree attempted inference')
    monkeypatch.setattr(face_tone,'run_dynamic',no_inference)
    source=np.random.default_rng(1).random((3,5,3)).astype(dtype)
    out=face_tone.face_tone_teacher(object(),source,0)
    np.testing.assert_array_equal(out,source);assert out.dtype==source.dtype
    assert not np.shares_memory(out,source)


def test_teacher_uses_actual_face110_and_engineering_face_protection(monkeypatch):
    calls=[]
    source=np.full((3,5,3),.4,np.float32)
    mask=np.ones((3,5,1),np.float32);mask[0]=0
    def run(rt,key,image,**kw):
        calls.append((key,kw))
        return np.full_like(source,.7) if key=='face_color' else mask
    monkeypatch.setattr(face_tone,'run_dynamic',run)
    out=face_tone.face_tone_teacher(object(),source)
    assert calls==[('face_color',dict(multiple=32,max_side=None)),('skin_face_seg',dict(multiple=32,max_side=None))]
    np.testing.assert_array_equal(out[0],source[0]);np.testing.assert_allclose(out[1:],.8,atol=1e-7)
    calls.clear()
    explicit=face_tone.face_tone_teacher(object(),source,100,mask=0)
    assert len(calls)==1 and calls[0][0]=='face_color'
    np.testing.assert_array_equal(explicit,source)


def test_external_endpoint_degree_reuse_equals_direct_shader():
    rng=np.random.default_rng(13)
    source=rng.random((7,9,3),dtype=np.float32)
    control=rng.random((7,9,3),dtype=np.float32)
    segment=rng.random((7,9,1),dtype=np.float32)
    endpoint=face_tone.blend_face_tone(source,control,100,segment)
    for degree in [0,25,50,75,100]:
        external=source+(endpoint-source)*np.float32(degree/100)
        direct=face_tone.blend_face_tone(source,control,degree,segment)
        np.testing.assert_allclose(external,direct,atol=1.2e-7)


@pytest.mark.parametrize('degree',[-1,101,np.nan,np.inf,True,'100'])
def test_rejects_invalid_degree(degree):
    x=np.full((2,3,3),.5,np.float32)
    with pytest.raises(ValueError,match='degree'):face_tone.blend_face_tone(x,x,degree)


@pytest.mark.parametrize('mask',[np.full((2,3),np.nan),np.full((2,3),1.1),np.full((2,3),-.1),np.zeros((2,3,3)),np.zeros((3,2)),complex(.5,.1)])
def test_rejects_bad_mask_shape_and_range(mask):
    x=np.full((2,3,3),.5,np.float32)
    with pytest.raises(ValueError):face_tone.blend_face_tone(x,x,100,mask)


@pytest.mark.parametrize('value',[np.zeros((2,3,3),np.uint8),np.zeros((0,3,3),np.float32),np.zeros((2,3,1),np.float32),np.full((2,3,3),np.nan),np.full((2,3,3),1.1)])
def test_rejects_invalid_source_even_at_zero(value):
    with pytest.raises(ValueError):face_tone.face_tone_teacher(object(),value,0)


def test_rejects_control_shape_mismatch():
    with pytest.raises(ValueError,match='match source'):
        face_tone.blend_face_tone(np.zeros((2,3,3),np.float32),np.zeros((3,2,3),np.float32))
