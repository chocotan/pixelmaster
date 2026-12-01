"""CPU fixtures for FLW pass1; no real networks, downloaded data or GPUs."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from turing_sdk.flw import blend_flw, teacher_flw, FLW_CONTRACT
from turing_sdk.eye_hxs import blend_eye_hxs


def rgb(value=.4, shape=(32, 48, 3)):
    return np.full(shape, value, np.float32)


class FakeRuntime:
    def __init__(self, value=.6):
        self.calls = []; self.value = value
    def run(self, key, tensor):
        self.calls.append((key, tensor.copy()))
        return np.full(tensor.shape, self.value, np.float32)


def test_degree_zero_never_runs_or_reads_control():
    rt=FakeRuntime();x=rgb()
    result=teacher_flw(rt,x,face_skin_mask=None,full_mask=None,degree=0)
    np.testing.assert_array_equal(result,x)
    assert not rt.calls and not np.shares_memory(x,result)
    np.testing.assert_array_equal(blend_flw(None,x,None,face_skin_mask=None,full_mask=None,degree=0),x)


def test_flw_forward_mask_polarity_differs_from_hxs():
    x=rgb();c=rgb(.65)
    zero=blend_flw(x,x,c,face_skin_mask=0,full_mask=1,edge_mask=1)
    forward=blend_flw(x,x,c,face_skin_mask=1,full_mask=1,edge_mask=1)
    np.testing.assert_array_equal(zero,x)
    assert np.mean(forward-x)>.15
    np.testing.assert_allclose(forward,blend_eye_hxs(x,x,c,skin_mask=0,full_mask=1,edge_mask=1))
    np.testing.assert_array_equal(blend_eye_hxs(x,x,c,skin_mask=1,full_mask=1,edge_mask=1),x)


def test_degree_is_outer_lerp_fullmask_and_skin_combine_once():
    x=rgb();control=rgb(.7)
    full=blend_flw(x,x,control,face_skin_mask=.5,full_mask=.75,edge_mask=1)
    half=blend_flw(x,x,control,face_skin_mask=.5,full_mask=.75,degree=50,edge_mask=1)
    np.testing.assert_allclose(half,x+(full-x)*.5,atol=1e-7)
    np.testing.assert_array_equal(blend_flw(x,x,control,face_skin_mask=1,full_mask=0,edge_mask=1),x)


def test_actual_pass1_pow_not_simple_ll():
    x=rgb();control=rgb(.6)
    y=blend_flw(x,x,control,face_skin_mask=1,full_mask=1,edge_mask=1)
    ll=np.clip(x+2*control-1,0,1)
    assert np.max(np.abs(y-ll))>1e-4
    assert y.min()>=0 and y.max()<=1


def test_shared_pass1_original_bottom_difference_math():
    a=rgb(.2);b=rgb(.6);c=rgb(.55)
    np.testing.assert_allclose(blend_flw(a,b,c,face_skin_mask=.7,full_mask=.9,edge_mask=1),
                               blend_eye_hxs(a,b,c,skin_mask=.3,full_mask=.9,edge_mask=1),atol=1e-7)


def test_default_edge_is_actual_five_percent_fade():
    x=rgb(shape=(100,100,3));c=rgb(.7,shape=x.shape)
    y=blend_flw(x,x,c,face_skin_mask=1,full_mask=1)
    assert np.abs(y[0,0]-x[0,0]).mean()<np.abs(y[50,50]-x[50,50]).mean()/10


def test_control_rgb_layout_no_bgr_or_normalization_and_only_flw_called():
    rt=FakeRuntime(.5)
    x=np.zeros((17,35,3),np.float32);x[:]=(.1,.4,.8)
    teacher_flw(rt,x,face_skin_mask=1,full_mask=1)
    assert len(rt.calls)==1 and rt.calls[0][0]=='flw'
    tensor=rt.calls[0][1];assert tensor.shape==(1,3,32,64)
    np.testing.assert_allclose(tensor[0,:,0,0],(.1,.4,.8))


def test_max512_control_crop_resized_to_original():
    rt=FakeRuntime(.6);x=rgb(shape=(600,800,3))
    y=teacher_flw(rt,x,face_skin_mask=1,full_mask=1)
    assert rt.calls[0][1].shape==(1,3,384,512) and y.shape==x.shape


@pytest.mark.parametrize('mask',[None,-.1,1.1,np.nan,np.ones((32,48,3))])
def test_invalid_allowance_rejected_before_network(mask):
    rt=FakeRuntime()
    with pytest.raises(ValueError):teacher_flw(rt,rgb(),face_skin_mask=mask,full_mask=1)
    assert not rt.calls


@pytest.mark.parametrize('control',[np.nan,1.1,-.1])
def test_invalid_sigmoid_output_not_silently_clipped(control):
    with pytest.raises(ValueError):teacher_flw(FakeRuntime(control),rgb(),face_skin_mask=1,full_mask=1)


def test_generator_contract_is_versioned_and_explicit_adaptation(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('gen_flw_contract',root/'tools/gen_flw_pairs.py')
    gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)
    model=tmp_path/'model.onnx';model.write_bytes(b'fixture')
    monkeypatch.setattr(gen,'get_model',lambda name:type('Model',(),{'path':model})())
    contract=gen.contract(512)
    p=contract['contract']
    assert p['params']=={'degree':100,'flw':100}
    assert p['skin_mode']==0 and 'MASKADAPT' in p['adaptation']['mask']
    assert set(p['models'])=={'flw','skin_face_seg'}
    assert set(p['source_sha256'])=={'flw','eye_hxs','runtime'}
    assert p['generator_sha256'] and contract['signature']==gen.digest(p)
    assert p['adaptation']['effect_original_equals_bottom_input'] is True
    assert FLW_CONTRACT['sdk']==113 and FLW_CONTRACT['skin_mode']==0


def generator_fixture(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    spec=importlib.util.spec_from_file_location('gen_flw_commit',root/'tools/gen_flw_pairs.py')
    gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)
    weight=tmp_path/'fake.onnx';weight.write_bytes(b'fixture only')
    monkeypatch.setattr(gen,'get_model',lambda name:type('Spec',(),{'path':weight})())
    entry=gen.contract(512);out=tmp_path/'pairs';out.mkdir()
    source=tmp_path/'00001.png';gen.atomic_png(source,np.full((512,512,3),128,np.uint8))
    generator=gen.Generator(out,entry,'CPUExecutionProvider')
    monkeypatch.setattr(generator,'runtime',lambda:FakeRuntime(.5))
    return gen,generator,out,source


def test_generator_atomically_commits_identity_negatives_and_resumes(tmp_path,monkeypatch):
    import json
    gen,generator,out,source=generator_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(gen,'run_dynamic',lambda *a,**k:np.ones((512,512,1),np.float32))
    key='ffhq--00001'
    assert generator.work((key,source))==('ok',key)
    record=json.loads((out/'commits'/(key+'.json')).read_text())
    assert record['status']=='complete' and record['source_group_id']==key
    assert record['exact_identity_target'] is True
    assert len(record['artifacts'])==3
    assert all(gen.sha(out/rel)==digest for rel,digest in record['artifacts'].items())
    assert generator.work((key,source))==('resumed',key)
    # A partially written or tampered artifact never counts as a completed pair.
    (out/f'flw/target/{key}.png').write_bytes(b'broken')
    assert not generator.complete(key,gen.sha(source))
    assert generator.work((key,source))==('ok',key)


def test_generator_skinless_skips_without_false_pair_artifacts(tmp_path,monkeypatch):
    import json
    gen,generator,out,source=generator_fixture(tmp_path,monkeypatch)
    monkeypatch.setattr(gen,'run_dynamic',lambda *a,**k:np.zeros((512,512,1),np.float32))
    key='ffhq--00001'
    assert generator.work((key,source))==('skipped',key)
    record=json.loads((out/'commits'/(key+'.json')).read_text())
    assert record['status']=='skipped-skinless' and record['artifacts']=={}
    assert generator.work((key,source))==('resumed',key)
