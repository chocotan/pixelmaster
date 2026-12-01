"""Pure CPU fixtures: no shipped DLL, real weights, network, GPU or runtime inference."""
import numpy as np
import pytest
from turing_sdk.body_tone import (
    NativeBodySkinUnify, native_resize_shape, input_u8, output_u8, pack_body_input,
    canonical_luts, canonical_attention, trilinear_lut, bilinear_attention,
    apply_lut_attention, compose_two_stages,
)


def identity_lut(d=17):
    c2,c1,c0=np.meshgrid(*(np.linspace(0,1,d,dtype=np.float32),)*3,indexing='ij')
    return np.stack([c0,c1,c2],axis=-1)


def test_c0_fast_flat_interleaved_layout_not_planar_or_rgb_swap():
    lut=identity_lut()
    flat=lut.reshape(1,-1)
    a=canonical_luts(flat)
    assert a[0,0,0,1].tolist()==[1/16,0,0]
    assert a[0,0,1,0].tolist()==[0,1/16,0]
    assert a[0,1,0,0].tolist()==[0,0,1/16]
    src=np.array([[[1,.125,.625],[0,1,0]]],np.float32)
    np.testing.assert_allclose(trilinear_lut(src,flat),src,atol=1e-7)


def test_corners_and_interior_trilinear_separable_affine_map():
    lut=identity_lut(2)
    lut=lut*np.array([.5,.25,.125],np.float32)+np.array([.1,.2,.3],np.float32)
    source=np.array([[[0,0,0],[1,1,1],[.2,.3,.4],[.67,.19,.81]]],np.float32)
    expected=source*np.array([.5,.25,.125])+[.1,.2,.3]
    np.testing.assert_allclose(trilinear_lut(source,lut,dimension=2),expected,atol=1e-7)


def test_bilinear_attention_align_corners_and_row_chunks():
    a=np.array([[[1,0],[0,1]],[[0,1],[1,0]]],np.float32)
    resized=bilinear_attention(a,(3,5))
    np.testing.assert_array_equal(resized[0,0],[1,0])
    np.testing.assert_array_equal(resized[-1,-1],[1,0])
    np.testing.assert_allclose(resized[1],.5)
    np.testing.assert_allclose(resized.sum(2),1)
    np.testing.assert_allclose(bilinear_attention(a,(3,5),(1,3)),resized[1:])
    np.testing.assert_array_equal(bilinear_attention(a,(1,1)),[[[1,0]]])


def test_attention_sum_weighted_lut_blend_no_repeat_softmax():
    lut=np.stack([np.zeros((2,2,2,3),np.float32),np.ones((2,2,2,3),np.float32)])
    src=np.full((3,5,3),.75,np.float32)
    a=np.array([[[1,0]],[[0,1]]],np.float32)
    out=apply_lut_attention(src,lut,a,dimension=2,chunk_rows=1)
    expected=np.broadcast_to(np.linspace(0,1,5,dtype=np.float32)[None,:,None],src.shape)
    np.testing.assert_allclose(out,expected,atol=1e-7)


@pytest.mark.parametrize('shape,expected',[( (256,256),(256,256)),((777,333),(576,256)),((333,777),(256,576)),((512,1152),(256,576))])
def test_native_short256_long_floor32(shape,expected):
    assert native_resize_shape(*shape)==expected


def test_native_pack_fourth_plane_no_mask_threshold_or_inversion():
    source=np.array([[[0,64,255],[255,128,12]]],np.uint8)
    mask=np.array([[0,85]],np.uint8)
    out=pack_body_input(source,mask)
    assert out.shape==(1,4,1,2) and out.dtype==np.float32
    np.testing.assert_allclose(out[0,:3],source.transpose(2,0,1)/255,atol=1e-7)
    np.testing.assert_allclose(out[0,3],mask/255,atol=1e-7)
    assert out[0,3,0,0]==0


def test_input_rounding_and_native_output_truncation_are_distinct():
    src=np.array([[[.5,.501,.999]]],np.float32)
    np.testing.assert_array_equal(input_u8(src),[[[128,128,255]]])
    np.testing.assert_array_equal(output_u8(src),[[[127,127,254]]])
    np.testing.assert_array_equal(output_u8(np.array([-1,2,.5],np.float32)),[0,255,127])


def test_final_second_lut_samples_first_result_not_source_and_no_between_quantization():
    first=np.full((1,17,17,17,3),.5,np.float32)
    second=identity_lut()[None]*.5
    attention=np.ones((1,1,1),np.float32)
    source=np.full((2,3,3),.8,np.float32)
    # first .5 -> second .25 -> byte63; using original .8 yieldsbyte102.
    output=compose_two_stages(source,first,attention,second,attention)
    np.testing.assert_allclose(output,63/255,atol=1e-7)


class FakeSession:
    def __init__(self):self.calls=[]
    def run(self,outputs,feeds):
        assert outputs==['luts','attentions_scaled']
        tensor=feeds['input'];self.calls.append(tensor.copy())
        h,w=tensor.shape[-2:]
        if len(self.calls)==1:lut=np.full((12,17,17,17,3),.5,np.float32)
        else:lut=np.repeat(identity_lut()[None]*.5,12,axis=0)
        weights=np.zeros((1,12,h,w),np.float32);weights[:,0]=1
        return [lut.reshape(1,12,-1),weights]


def test_two_network_passes_use_quantized_small_intermediate_and_same_required_mask():
    session=FakeSession();pipeline=NativeBodySkinUnify(session=session)
    src=np.full((256,288,3),.8,np.float32);before=src.copy()
    mask=np.full((256,288),.25,np.float32)
    result=pipeline.process(src,mask,channel_order='RGBengineering')
    assert result.shape==src.shape and result.dtype==np.float32 and len(session.calls)==2
    first,second=session.calls
    np.testing.assert_allclose(first[0,:3],204/255,atol=1e-7)
    np.testing.assert_allclose(second[0,:3],127/255,atol=1e-7)
    np.testing.assert_array_equal(first[0,3],second[0,3])
    np.testing.assert_allclose(first[0,3],64/255,atol=1e-7)
    np.testing.assert_allclose(result,63/255,atol=1e-7)
    np.testing.assert_array_equal(src,before)


@pytest.mark.parametrize('case',['mask_shape','mask_zero','mask_nan','source_zero','source_nan','source_range','source_small','channel'])
def test_pipeline_rejects_invalid_before_session(case):
    src=np.full((256,256,3),.5,np.float32);mask=np.ones((256,256),np.float32);order='RGBengineering'
    if case=='mask_shape':mask=mask[:128]
    if case=='mask_zero':mask[:]=0
    if case=='mask_nan':mask[0,0]=np.nan
    if case=='source_zero':src[:]=0
    if case=='source_nan':src[0,0]=np.nan
    if case=='source_range':src[0,0]=1.1
    if case=='source_small':src=src[:128];mask=mask[:128]
    if case=='channel':order='BGR'
    session=FakeSession();pipeline=NativeBodySkinUnify(session=session)
    with pytest.raises(ValueError):pipeline.process(src,mask,channel_order=order)
    assert not session.calls


def test_zero_mask_is_not_silently_replaced_and_srcmask_argument_is_required():
    pipeline=NativeBodySkinUnify(session=FakeSession())
    with pytest.raises(TypeError):pipeline.process(np.ones((256,256,3),np.float32),channel_order='RGBengineering')


@pytest.mark.parametrize('bad',['negative','nan','sum','channels'])
def test_attention_validation_no_implicit_normalization(bad):
    a=np.ones((2,2,2),np.float32)*.5
    if bad=='negative':a[0,0,0]=-.1
    if bad=='nan':a[0,0,0]=np.nan
    if bad=='sum':a*=2
    with pytest.raises(ValueError):canonical_attention(a,3 if bad=='channels' else 2)


def test_lut_malformed_or_nonfinite_rejected():
    with pytest.raises(ValueError):canonical_luts(np.zeros((12,14738),np.float32))
    a=identity_lut()[None];a[0,0,0,0,0]=np.nan
    with pytest.raises(ValueError):canonical_luts(a)


def test_lazy_model_hash_guard_runs_before_ort_import(tmp_path):
    model=tmp_path/'not-real.onnx';model.write_bytes(b'not a model')
    pipeline=NativeBodySkinUnify(model_path=model)
    with pytest.raises(ValueError,match='SHA mismatch'):pipeline._get_session()
