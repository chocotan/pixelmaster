"""Small numerical fixtures only. Never run a full512² bilateral or load any model."""
import math
import numpy as np
import pytest
from turing_sdk import body_hlsmooth as b


@pytest.mark.parametrize('key,raw', [
    ('-100_0', [0,0,0,0,-28,-30,-28,-43,-36]),
    ('0_0', [0]*9),
    ('100_0', [0,0,0,0,-3,-33,7,34,47]),
    ('-100_100', [-80,-70,56,-46,-38,-31,-44,-42,-35]),
    ('0_100', [-80,-70,56,-46,-35,-27,-16,2,1]),
    ('100_100', [-80,-70,56,-46,-38,-31,7,36,52]),
])
def test_six_exact_recovered_anchor_vectors(key,raw):
    high,low=map(float,key.split('_'))
    expected=1+np.array(raw,dtype=np.float64)*.02
    np.testing.assert_allclose(b._cvalues(high,low),expected,rtol=0,atol=2e-7)


def test_default_body100_coefficients_and_signed_extrapolation():
    # Independent host-recovery values: high30 receives the512 size polynomial;
    # low40 becomes20 after body*.5, then wrapper*.01 and calculator*100.
    expected=[.68,.72,1.224,.816,.8475966774821282,.7795432091712953,
              .9781712965607643,1.148570988535881,1.2016262721180917]
    np.testing.assert_allclose(b._default_cvalues(),expected,rtol=0,atol=3e-7)
    assert b._cvalues(100,100).min()<0
    assert b._cvalues(100,100).max()>2
    np.testing.assert_array_equal(b._cvalues(0,0),np.ones(9,np.float32))


def test_c_interpolation_uses_both_axes_and_clamps_inputs():
    # (high50,low50) is the mean of four independently recorded positive anchors.
    expected=np.array([[1]*9,[1,1,1,1,.94,.34,1.14,1.68,1.94],
                       [-.6,-.4,2.12,.08,.3,.46,.68,1.04,1.02],
                       [-.6,-.4,2.12,.08,.24,.38,1.14,1.72,2.04]]).mean(0)
    np.testing.assert_allclose(b._cvalues(50,50),expected,atol=2e-7,rtol=0)
    np.testing.assert_array_equal(b._cvalues(300,500),b._cvalues(100,100))
    np.testing.assert_array_equal(b._cvalues(-300,-50),b._cvalues(-100,0))
    with pytest.raises(ValueError,match='finite'):b._cvalues(np.nan,20)


def scalar_sample(image,u,v):
    """Independent scalar texture-center sampler, double arithmetic for reference."""
    h,w,_=image.shape;x=u*w-.5;y=v*h-.5
    ix,iy=math.floor(x),math.floor(y);fx=x-ix;fy=y-iy
    def pix(xx,yy):return image[min(h-1,max(0,yy)),min(w-1,max(0,xx))].astype(np.float64)
    top=pix(ix,iy)*(1-fx)+pix(ix+1,iy)*fx
    bottom=pix(ix,iy+1)*(1-fx)+pix(ix+1,iy+1)*fx
    return top*(1-fy)+bottom*fy


def test_pixel_center_linear_sampler_and_clamp_without_corner_alignment():
    image=np.arange(24,dtype=np.float32).reshape(2,4,3)/24
    us=np.array([.125,.25,-.1,1.1],np.float32);vs=np.array([.25,.5,.25,.75],np.float32)
    actual=b._sample_linear_clamp(image,us,vs)
    expected=np.array([scalar_sample(image,float(u),float(v)) for u,v in zip(us,vs)])
    np.testing.assert_allclose(actual,expected,atol=1e-7,rtol=0)
    up=b._resize_linear(image,4,8)
    np.testing.assert_allclose(up[0,0],image[0,0],atol=1e-7,rtol=0)
    # align_corners=False midpoint: destination x=1 represents source x=.25.
    np.testing.assert_allclose(up[0,1],image[0,0]*.75+image[0,1]*.25,atol=1e-7,rtol=0)


def test_uv_mirror_is_once_not_periodic_reflect():
    q=np.array([-.2,.2,1.2,2.3,-2.3],np.float32)
    np.testing.assert_allclose(b._mirror_once(q),[.2,.2,.8,.3,2.3],atol=1e-7,rtol=0)
    # Last2.3 is deliberately left outside until the engineering sampler clamps.
    assert b._mirror_once(q)[-1]>1


def scalar_bilateral_opaque(image):
    h,w,_=image.shape;out=np.zeros_like(image,dtype=np.float64)
    for yy in range(h):
        for xx in range(w):
            u,v=(xx+.5)/w,(yy+.5)/h
            center4=np.r_[image[yy,xx].astype(np.float64),1.]
            numerator=np.zeros(4);denominator=0.
            for i in range(-8,9):
                for j in range(-8,9):
                    qu=u+j*15.5*.5/8/w;qv=v+i*15.5*.5/8/h
                    qu=abs(2-qu if qu>1 else qu);qv=abs(2-qv if qv>1 else qv)
                    sample4=np.r_[scalar_sample(image,qu,qv),1.]
                    distance=np.sum((center4-sample4)**2)
                    weight=math.exp(-(i*i+j*j)/(2*30**2))*math.exp(-distance/(2*.17**2))
                    numerator+=sample4*weight;denominator+=weight
            out[yy,xx]=numerator[:3]/denominator
            assert numerator[3]/denominator==pytest.approx(1.,abs=1e-12)
    return out


def test_289_sample_bilateral_matches_independent_rgba_scalar_3x4():
    image=np.random.default_rng(7).random((3,4,3),dtype=np.float32)
    actual=b._bilateral_opaque(image)
    np.testing.assert_allclose(actual,scalar_bilateral_opaque(image),atol=8e-6,rtol=0)
    assert actual.dtype==np.float32 and np.isfinite(actual).all()
    with pytest.raises(ValueError,match='opaque'):b._bilateral_opaque(np.ones((3,4,4),np.float32))


def test_constants_survive_bilateral_and_exact_pyramid_kernel():
    image=np.empty((3,4,3),np.float32);image[:]=[.1,.5,.9]
    np.testing.assert_allclose(b._bilateral_opaque(image),image,atol=3e-6,rtol=0)
    pyramid=b._laplacian_pyramid(np.full((32,32,3),.37,np.float32),levels=4)
    result=b._reconstruct(pyramid)
    np.testing.assert_allclose(result,.37,atol=5e-7,rtol=0)
    np.testing.assert_allclose(b._PYR_KERNEL.sum(),1.,atol=2e-7,rtol=0)


def test_pyrdown_uses_recovered_kernel_and_offs_half():
    image=np.arange(8*10*3,dtype=np.float32).reshape(8,10,3)/240
    expected=np.zeros((4,5,3))
    weights=np.array([[.0025,.0125,.02,.0125,.0025],[.0125,.0625,.1,.0625,.0125],
                      [.02,.1,.16,.1,.02],[.0125,.0625,.1,.0625,.0125],
                      [.0025,.0125,.02,.0125,.0025]])
    for y in range(4):
        for x in range(5):
            for i in range(-2,3):
                for j in range(-2,3):
                    expected[y,x]+=scalar_sample(image,(x+.5)/5+j*.5/10,(y+.5)/4+i*.5/8)*weights[i+2,j+2]
    np.testing.assert_allclose(b._pyr_down(image),expected,atol=3e-7,rtol=0)


def test_laplacian_c1_reconstructs_source_and_retains_signed_details():
    image=np.random.default_rng(9).random((32,32,3),dtype=np.float32)
    original=b._laplacian_pyramid(image,levels=3)
    blurred=b._laplacian_pyramid(np.full_like(image,.5),levels=3)
    assert original[0].shape==(4,4,3) and original[-1].shape==image.shape
    assert original[-1].min()<-.1 and original[-1].max()>.1
    result=b._reconstruct(b._mix_pyramids(original,blurred,np.ones(4,np.float32)))
    np.testing.assert_allclose(result,image,atol=2e-7,rtol=0)
    extrapolated=b._reconstruct(b._mix_pyramids(original,blurred,np.full(4,2,np.float32)))
    assert extrapolated.min()<0 and extrapolated.max()>1  # no early clamp
    np.testing.assert_allclose(extrapolated,2*image-.5,atol=5e-7,rtol=0)


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_degree0_and_zero_mask_are_exact_and_skip_heavy_filters(monkeypatch,dtype):
    def fail(_):raise AssertionError('heavy filters must not run')
    monkeypatch.setattr(b,'_reconstruction',fail)
    source=np.random.default_rng(17).random((512,512,3)).astype(dtype)
    for mask,degree in [(np.ones((512,512),np.float32),0),(np.zeros((512,512,1),np.float32),100)]:
        result=b.body_hlsmooth_teacher(source,mask,degree)
        np.testing.assert_array_equal(result,source)
        assert result.dtype==dtype and not np.shares_memory(result,source)


def test_endpoint_mask_once_then_external_degree_and_final_clip(monkeypatch):
    monkeypatch.setattr(b,'_reconstruction',lambda image:np.full_like(image,1.4))
    source=np.full((512,512,3),.2,np.float32);mask=np.full((512,512),.5,np.float32)
    mask[:100]=0
    full=b.body_hlsmooth_teacher(source,mask,100)
    np.testing.assert_allclose(full[200:],.8,atol=1e-7,rtol=0)  # .2+.5*(1.4-.2)
    np.testing.assert_array_equal(full[:100],source[:100])
    for degree in [0,25,50,75,100]:
        actual=b.body_hlsmooth_teacher(source,mask,degree)
        np.testing.assert_allclose(actual,source+(full-source)*degree/100,atol=1e-7,rtol=0)
    saturated=b.body_hlsmooth_teacher(source,np.ones((512,512),np.float32),100)
    assert saturated.max()==1


def test_float64_zero_mask_pixels_remain_exact_during_positive_effect(monkeypatch):
    monkeypatch.setattr(b,'_reconstruction',lambda image:image+.1)
    source=np.random.default_rng(18).random((512,512,3))
    mask=np.ones((512,512),np.float32);mask[:200]=0
    out=b.body_hlsmooth_teacher(source,mask,100)
    np.testing.assert_array_equal(out[:200],source[:200])


@pytest.mark.parametrize('degree',[-1,101,np.nan,np.inf,True,'bad'])
def test_invalid_degree_fails_before_filters(degree,monkeypatch):
    monkeypatch.setattr(b,'_reconstruction',lambda _:pytest.fail('must fail before filtering'))
    with pytest.raises(ValueError,match='degree'):
        b.body_hlsmooth_teacher(np.zeros((512,512,3),np.float32),np.ones((512,512),np.float32),degree)


def test_explicit512_inputs_and_mask_probabilities_are_required():
    with pytest.raises(ValueError,match='512'):b.body_hlsmooth_teacher(np.zeros((32,32,3),np.float32),np.ones((32,32)))
    source=np.zeros((512,512,3),np.float32)
    for bad in [np.ones((512,512,3)),np.full((512,512),1.1),np.full((512,512),np.nan)]:
        with pytest.raises(ValueError,match='body_mask'):b.body_hlsmooth_teacher(source,bad)
    with pytest.raises(ValueError,match='image'):b.body_hlsmooth_teacher(np.full_like(source,-.1),np.ones((512,512)))


def test_contract_exposes_engineering_assumptions_and_fixed_body_only_scope():
    c=b.BODY_HLSMOOTH_CONTRACT
    assert c['status']=='research_reference_requires_qualification'
    assert c['business_parameters']=={'smooth':100,'highlight':30,'low_threshold':40}
    assert c['pyramid']['sizes']==[2,4,8,16,32,64,128,256,512]
    assert c['pixel_smoothing']['alpha'].startswith('constant1')
    assert 'original GUI parity' in c['unqualified']
    assert any('clamp' in line for line in c['engineering_assumptions'])
