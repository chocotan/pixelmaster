"""Schema3 source-bound consumer CPU fakes, never claiming real artifact loaded."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from turing_sdk.masked_body_student import MaskedBodyStudent,verify_masked_report,_sha,_digest,ARCHITECTURE


def fixture(tmp_path):
    model=tmp_path/'body.onnx';model.write_bytes(b'fake-not-real-onnx')
    ck=tmp_path/'checkpoint.pt';ck.write_bytes(b'not-deserialized')
    source=tmp_path/'source.pt';source.write_bytes(b'old-source-not-deserialized')
    payload=dict(schema=2,preset='body_neutral_gray',size=512,params={'neutral_gray':100},
        source_sha256={k:'a'*64 for k in ('body_neutral','blend','runtime')},
        models={k:'b'*64 for k in ('zxh','skin_body_seg','skin_full_seg')})
    signature=_digest(payload);manifest=tmp_path/'teacher.json'
    manifest.write_text(json.dumps(dict(schema=2,teachers={'body_neutral_gray':{'contract':payload,'signature':signature}})))
    groups={'left':'source1','right':'source2'}
    contract=dict(schema_version=1,architecture=ARCHITECTURE,input_channels=4,output_channels=3,preset='body_neutral_gray',degree_endpoint=100,
        train=['left'],val=['right'],source_groups=groups,source_groups_sha256=_digest(groups),
        source_checkpoint=str(source),source_checkpoint_sha256=_sha(source),source_contract_sha256='c'*64,
        teacher={'manifest':str(manifest),'sha256':_sha(manifest)},teacher_signature=signature)
    probes=[dict(input_shape=[1,4,h,w],mask=m,max_abs=0) for h,w in ((256,256),(320,384)) for m in (0,.25,1)]
    report=dict(schema_version=3,status='passed',feature='body_neutral_gray',architecture=ARCHITECTURE,
        onnx_sha256=_sha(model),checkpoint=str(ck),checkpoint_sha256=_sha(ck),contract=contract,contract_sha256=_digest(contract),
        tensor_contract={'input':'float32 NCHW RGB[0,1]+bodymask[0,1], 4 channels','output':'3-channel RGB raw endpoint',
            'spatial_multiple':16,'zero_mask':'torch.where exact RGB copy','soft_mask':'condition only, no second multiply'},
        numerical_validation={'max_abs_tolerance':1e-4,'probes':probes})
    path=model.with_suffix('.onnx.export.json');path.write_text(json.dumps(report))
    return model,path,report


class FakeSession:
    def __init__(self,delta=.2,bad_zero=False):self.calls=[];self.delta=delta;self.bad_zero=bad_zero
    def get_inputs(self):return [SimpleNamespace(name='rgb_mask',type='tensor(float)',shape=[1,4,'h','w'])]
    def get_outputs(self):return [SimpleNamespace(name='rgb',type='tensor(float)',shape=[1,3,'h','w'])]
    def run(self,_,feeds):
        x=feeds['rgb_mask'];self.calls.append(x.copy())
        rgb=x[:,:3];mask=x[:,3:4]
        return [(rgb+self.delta if self.bad_zero else np.where(mask>0,rgb+self.delta,rgb)).astype(np.float32)]


def test_zero_degree_exact_float64_without_session_or_artifacts(tmp_path):
    def forbidden(_):raise AssertionError('session must remain lazy')
    image=np.full((7,9,3),.123456789012345,np.float64)
    student=MaskedBodyStudent(tmp_path/'does-not-exist.onnx',forbidden)
    out=student.process(image,None,0)
    assert out.dtype==image.dtype and np.array_equal(out,image) and out is not image


def test_required_mask_and_input_ranges_before_session(tmp_path):
    student=MaskedBodyStudent(tmp_path/'missing.onnx')
    x=np.full((8,8,3),.3,np.float32)
    with pytest.raises(ValueError,match='explicit body mask'):student.process(x,None,100)
    with pytest.raises(ValueError,match='matching HW'):student.prepare(x,np.zeros((9,8),np.float32))
    with pytest.raises(ValueError,match='mask must be finite'):student.prepare(x,np.full((8,8),np.nan,np.float32))
    with pytest.raises(ValueError,match='image range'):student.process(x+1,None,0)
    with pytest.raises(ValueError,match='degree'):student.process(x,None,float('nan'))


def test_four_channel_pad_and_cached_degree_single_inference(tmp_path):
    model,_,_=fixture(tmp_path);session=FakeSession();created=[]
    def factory(path):created.append(path);return session
    student=MaskedBodyStudent(model,factory)
    x=np.full((17,23,3),.2,np.float32);mask=np.full((17,23),.8,np.float32);mask[0]=0
    prepared=student.prepare(x,mask)
    assert len(session.calls)==1 and len(created)==1
    tensor=session.calls[0];assert tensor.shape==(1,4,32,32)
    assert tensor[:,3,17:,:].sum()==0 and tensor[:,3,:,23:].sum()==0
    assert np.all(tensor[:,:3]==.2)  # RGB edge padding, not black/transparent
    assert np.array_equal(prepared.at(0),x)
    assert np.allclose(prepared.at(50)[1:],.36)  # ratio0.8 times full0.2, not m multiplied twice
    assert np.allclose(prepared.at(100)[1:],.4)
    assert np.array_equal(prepared.at(75)[0],x[0])
    assert len(session.calls)==1
    x[:]=0;mask[:]=0
    assert np.allclose(prepared.at(100)[1:],.4)  # immutable snapshots


def test_float64_background_exact_and_foreground_clipped(tmp_path):
    model,_,_=fixture(tmp_path);session=FakeSession(delta=2)
    x=np.full((16,16,3),.123456789012,np.float64);mask=np.ones((16,16,1),np.float64);mask[:8]=0
    student=MaskedBodyStudent(model,lambda _:session);out=student.process(x,mask,100)
    assert out.dtype==np.float64 and np.array_equal(out[:8],x[:8])
    assert np.all(out[8:]==1)


def test_wrong_zero_gate_is_rejected_before_wrapper_can_hide_it(tmp_path):
    model,_,_=fixture(tmp_path)
    student=MaskedBodyStudent(model,lambda _:FakeSession(bad_zero=True))
    with pytest.raises(ValueError,match='model changed mask-zero'):
        student.prepare(np.zeros((16,16,3),np.float32),np.zeros((16,16),np.float32))


def test_wrong_session_three_channel_and_output_shape_rejected(tmp_path):
    model,_,_=fixture(tmp_path)
    class Wrong(FakeSession):
        def get_inputs(self):return [SimpleNamespace(name='input',type='tensor(float)',shape=[1,3,'h','w'])]
    x=np.zeros((16,16,3),np.float32);m=np.ones((16,16),np.float32)
    with pytest.raises(ValueError,match='N4HW'):MaskedBodyStudent(model,lambda _:Wrong()).prepare(x,m)
    class WrongShape(FakeSession):
        def run(self,*args):return [np.zeros((1,4,16,16),np.float32)]
    with pytest.raises(ValueError,match='output shape'):MaskedBodyStudent(model,lambda _:WrongShape()).prepare(x,m)


@pytest.mark.parametrize('mutation',['schema','rgb3','model','teacher','source','group_sha','group_leak','degree','probes'])
def test_report_provenance_rejects_misuse(tmp_path,mutation):
    model,path,report=fixture(tmp_path)
    if mutation=='schema':report['schema_version']=1
    elif mutation=='rgb3':report['contract']['input_channels']=3
    elif mutation=='model':model.write_bytes(b'tampered')
    elif mutation=='teacher':Path(report['contract']['teacher']['manifest']).write_text('{}')
    elif mutation=='source':Path(report['contract']['source_checkpoint']).write_bytes(b'changed')
    elif mutation=='group_sha':report['contract']['source_groups_sha256']='f'*64
    elif mutation=='group_leak':
        groups=report['contract']['source_groups'];groups['right']='source1'
        report['contract']['source_groups_sha256']=_digest(groups)
    elif mutation=='degree':report['contract']['degree_endpoint']=80
    else:report['numerical_validation']['probes'].pop()
    report['contract_sha256']=_digest(report['contract']);path.write_text(json.dumps(report))
    with pytest.raises(ValueError):verify_masked_report(model)
