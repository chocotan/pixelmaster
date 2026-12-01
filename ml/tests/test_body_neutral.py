import numpy as np
import pytest
from turing_sdk.body_neutral import PreparedBodyEndpoint,prepare_body_neutral
from turing_sdk.blend import linear_light_opaque


def test_body_degree_matches_direct_shader_with_soft_mask_saturation():
    rng=np.random.default_rng(70)
    s=rng.random((13,17,3),dtype=np.float32);r=rng.random(s.shape,dtype=np.float32)
    m=rng.random((13,17,1),dtype=np.float32)
    e=linear_light_opaque(s,r,2,m)
    p=PreparedBodyEndpoint(s,e,m)
    for degree in [0,25,50,75,100]:
        direct=linear_light_opaque(s,r,2*degree/100,m)
        np.testing.assert_allclose(p.at(degree),direct,atol=2e-7)
    assert not np.allclose(p.at(50),s+.5*(e-s))


def test_empty_mask_and_navel_keep_source_exactly(monkeypatch):
    import turing_sdk.body_neutral as mod
    source=np.full((32,32,3),.4,np.float32)
    monkeypatch.setattr(mod,'run_dynamic',lambda *a,**k:np.ones_like(source))
    z=np.zeros((32,32,1),np.float32);one=np.ones_like(z)
    a=prepare_body_neutral(None,source,one,one,one)
    np.testing.assert_array_equal(a.at(100),source)
    b=prepare_body_neutral(None,source,z,one,z)
    np.testing.assert_array_equal(b.at(25),source)


def test_cache_owns_source_and_mask_copies():
    s=np.full((3,4,3),.4,np.float32);e=s+.1;m=np.ones((3,4,1),np.float32)
    p=PreparedBodyEndpoint(s,e,m)
    s[:]=0;e[:]=0;m[:]=0
    np.testing.assert_array_equal(p.at(0),np.full((3,4,3),.4,np.float32))
    np.testing.assert_allclose(p.at(100),.5)


@pytest.mark.parametrize('degree',[-1,101,float('nan'),float('inf'),True])
def test_body_rejects_invalid_degree(degree):
    s=np.zeros((2,2,3),np.float32);m=np.zeros((2,2,1),np.float32)
    p=PreparedBodyEndpoint(s,s,m)
    with pytest.raises(ValueError):p.at(degree)
