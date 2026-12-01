"""CPU fake fixtures for schema3 head-local FLW4 consumer; no real model export/inference."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from turing_sdk import masked_face_student as face


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def digest(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(path,value): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(value,indent=2))


@pytest.fixture
def artifact(tmp_path,monkeypatch):
    sources={}
    for name in ('flw','eye_hxs','runtime'):
        path=tmp_path/(name+'.py.fixture');path.write_text('immutable source '+name);sources[name]=path
    monkeypatch.setattr(face,'_SOURCE_FILES',sources)
    models={'flw':'1'*64,'skin_face_seg':'2'*64}
    params={'degree':100,'flw':100}
    parent_payload=dict(schema=2,preset='flw',size=512,params=params,models=models,
                        source_sha256={k:sha(p) for k,p in sources.items()})
    parent_entry=dict(contract=parent_payload,signature=digest(parent_payload))
    parent_path=tmp_path/'parent/manifest.json';write(parent_path,dict(schema=2,teachers={'flw':parent_entry}))
    parent_ref=dict(path=str(parent_path),sha256=sha(parent_path))
    child_payload=dict(parent_payload,parent_manifest=parent_ref,roi_adaptername=face.ROI_ADAPTER,
                       head_crop_generator_sha256='3'*64)
    child_entry=dict(contract=child_payload,signature=digest(child_payload))
    child_path=tmp_path/'head/manifest.json'
    write(child_path,dict(schema=2,parent_manifest=parent_ref,roi_adaptername=face.ROI_ADAPTER,
                         teachers={'flw':child_entry}))
    groups={'id-train':'source-train','id-val':'source-val'}
    old_checkpoint=tmp_path/'old-rgb-best.pt';old_checkpoint.write_bytes(b'fixture old checkpoint; no torch serialization')
    old_split=dict(schema_version=1,preset='flw',crop=256,train=['id-train'],val=['id-val'],
                   source_groups=groups,source_groups_sha256=digest(groups),
                   teacher=dict(manifest=str(parent_path),sha256=sha(parent_path)))
    old_report=dict(schema_version=1,status='passed',preset='flw',checkpoint=str(old_checkpoint),
                    checkpoint_sha256=sha(old_checkpoint),split_contract=old_split,contract_sha256=digest(old_split),
                    teacher=old_split['teacher'],teacher_signature=parent_entry['signature'])
    source_report=tmp_path/'old-report.json';write(source_report,old_report)
    commits={};parents={}
    for key,group in groups.items():
        pp=parent_path.parent/'commits'/(key+'.json')
        parent_commit=dict(schema=2,status='complete',source_group_id=group,source_sha256='4'*64,
                           teacher_signatures={'flw':parent_entry['signature']})
        write(pp,parent_commit);parents[key]=dict(path=str(pp),sha256=sha(pp))
        cp=child_path.parent/'commits'/(key+'.json')
        child_commit=dict(schema=2,status='complete',source_group_id=group,source_sha256='4'*64,
                          teacher_signatures={'flw':child_entry['signature']},parent_commit=parents[key],
                          parent_crop_xywh=[16,24,400,400])
        write(cp,child_commit);commits[key]=sha(cp)
    contract=dict(schema_version=1,architecture=face.ARCHITECTURE,input_channels=4,output_channels=3,preset='flw',
                  degree_endpoint=100,pairs=str(child_path.parent),crop=256,train=old_split['train'],val=old_split['val'],
                  teacher=dict(manifest=str(child_path),sha256=sha(child_path)),teacher_signature=child_entry['signature'],
                  parent_manifest=parent_ref,parent_commit_sha256=parents,roi_adaptername=face.ROI_ADAPTER,
                  source_groups=groups,source_groups_sha256=digest(groups),commit_sha256=commits,
                  source_checkpoint=str(old_checkpoint),source_checkpoint_sha256=sha(old_checkpoint),
                  source_contract_sha256=digest(old_split))
    model=tmp_path/'head-model.onnx';model.write_bytes(b'fixture ONNX; no actual network execution')
    checkpoint=tmp_path/'new-best.pt';checkpoint.write_bytes(b'fixture new checkpoint')
    probes=[dict(input_shape=[1,4,h,w],mask=m,max_abs=1e-7) for h,w in ((256,256),(320,384)) for m in (0,.25,1)]
    report=dict(schema_version=3,feature='flw',architecture=face.ARCHITECTURE,status='passed',
                onnx=str(model),onnx_sha256=sha(model),checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                contract=contract,contract_sha256=digest(contract),tensor_contract=dict(face._TENSOR),
                numerical_validation=dict(provider='CPUExecutionProvider',max_abs_tolerance=1e-4,probes=probes))
    report_path=model.with_suffix('.onnx.export.json');write(report_path,report)
    return SimpleNamespace(root=tmp_path,model=model,report=report,report_path=report_path,contract=contract,
                           source_report=source_report,old_report=old_report,child_path=child_path,
                           child_payload=child_payload,parent_path=parent_path,parent_payload=parent_payload)


def save_report(a):a.report['contract_sha256']=digest(a.contract);write(a.report_path,a.report)
def verify(a):return face.verify_masked_face_report(a.model,source_report_path=a.source_report)


class FakeSession:
    def __init__(self,predict=None):
        self.calls=[];self.created=[]
        self.predict=predict or (lambda x:np.where(x[:,3:4]>0,x[:,:3]+np.float32(.2),x[:,:3]))
        self.input=SimpleNamespace(name='rgb_mask',type='tensor(float)',shape=['batch',4,'height','width'])
        self.output=SimpleNamespace(name='rgb',type='tensor(float)',shape=['batch',3,'height','width'])
    def __call__(self,path):self.created.append(path);return self
    def get_inputs(self):return [self.input]
    def get_outputs(self):return [self.output]
    def run(self,names,feeds):
        self.calls.append((names,{k:v.copy() for k,v in feeds.items()}))
        return [self.predict(feeds['rgb_mask'])]


def consumer(a,fake=None):return face.MaskedFaceStudent(a.model,session_factory=fake or FakeSession(),source_report_path=a.source_report)


def test_complete_fixture_lineage_verified_and_records_old_report_sha(artifact):
    report=verify(artifact)
    assert report['source_export_report_sha256']==sha(artifact.source_report)
    assert report['source_export_report_path']==str(artifact.source_report)


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_degree0_needs_no_files_mask_or_session(tmp_path,dtype):
    model=face.MaskedFaceStudent(tmp_path/'missing.onnx',session_factory=lambda p:pytest.fail('session loaded'))
    src=np.random.default_rng(8).random((3,7,3)).astype(dtype)
    out=model.process(src,degree=0)
    np.testing.assert_array_equal(out,src);assert out.dtype==dtype and not np.shares_memory(out,src)
    assert model.report is None and not model.session_loaded


@pytest.mark.parametrize('shape',[(1,1,3),(17,35,3),(32,16,3)])
def test_native_size_padding_and_cached_ordinary_lerp(artifact,shape):
    fake=FakeSession();model=consumer(artifact,fake)
    src=np.full(shape,.3,np.float32);mask=np.full(shape[:2]+(1,),.25,np.float32);mask[0,0]=0
    before=src.copy();prepared=model.prepare(src,mask)
    x=fake.calls[0][1]['rgb_mask'];h,w=shape[:2]
    assert x.shape==(1,4,(h+15)//16*16,(w+15)//16*16)
    assert x.dtype==np.float32 and x.flags.c_contiguous
    np.testing.assert_array_equal(x[0,:3,:h,:w].transpose(1,2,0),src)
    np.testing.assert_array_equal(x[0,3,:h,:w],mask[...,0])
    if h%16:np.testing.assert_array_equal(x[0,3,h:,:],0)
    if w%16:np.testing.assert_array_equal(x[0,3,:,w:],0)
    np.testing.assert_array_equal(src,before)
    for degree in (0,25,50,75,100):
        result=prepared.at(degree)
        expected=src+np.where(mask>0,.2,0)*degree/100
        np.testing.assert_allclose(result,expected,atol=1e-7)
        np.testing.assert_array_equal(result[mask[...,0]==0],src[mask[...,0]==0])
    src[:]=1;mask[:]=0
    np.testing.assert_array_equal(prepared.at(0),before)
    assert len(fake.calls)==1 and prepared.preset=='flw'


def test_float64_source_exact_restoration_and_clip_before_blend(artifact):
    def predict(x):return np.where(x[:,3:4]>0,np.full_like(x[:,:3],2),x[:,:3])
    src=np.full((3,7,3),.12345678912345,np.float64);mask=np.ones((3,7),np.float64);mask[:,0]=0
    prepared=consumer(artifact,FakeSession(predict)).prepare(src,mask)
    np.testing.assert_array_equal(prepared.at(100)[:,0],src[:,0])
    np.testing.assert_allclose(prepared.at(50)[:,1:],src[:,1:]+(1-src[:,1:])*.5,atol=1e-15)
    assert prepared.at(50).dtype==np.float64


def test_zero_mask_violation_detected_before_wrapper_clip(artifact):
    # Negative output would clip back to source0 and must NOT hide a broken bypass.
    fake=FakeSession(lambda x:np.where(x[:,3:4]==0,np.full_like(x[:,:3],-.1),x[:,:3]))
    with pytest.raises(ValueError,match='before clipping'):
        consumer(artifact,fake).prepare(np.zeros((16,16,3),np.float32),np.zeros((16,16,1),np.float32))


@pytest.mark.parametrize('mask',[None,np.zeros((3,7,2),np.float32),np.zeros((3,7),np.uint8),np.full((3,7),np.nan),np.full((3,7),1.1)])
def test_invalid_mask_rejected_before_files(artifact,mask):
    fake=FakeSession()
    with pytest.raises(ValueError):consumer(artifact,fake).prepare(np.zeros((3,7,3),np.float32),mask)
    assert not fake.created


@pytest.mark.parametrize('value',[-1,101,True,float('nan'),float('inf'),'50'])
def test_invalid_degree_rejected_without_files(tmp_path,value):
    with pytest.raises(ValueError):face.MaskedFaceStudent(tmp_path/'missing').process(np.zeros((1,1,3),np.float32),degree=value)


@pytest.mark.parametrize('predict',[
    lambda x:x[:,:3].astype(np.float64),lambda x:x[:,:3,:,:-1],lambda x:np.full_like(x[:,:3],np.nan)])
def test_bad_raw_output_rejected(artifact,predict):
    with pytest.raises(ValueError,match='output shape/dtype/finite'):
        consumer(artifact,FakeSession(predict)).prepare(np.zeros((17,19,3),np.float32),np.ones((17,19,1),np.float32))


@pytest.mark.parametrize('change,match',[
    (lambda r:r.update(schema_version=1),'schema3'),
    (lambda r:r.update(feature='body_neutral_gray'),'schema3'),
    (lambda r:r.update(architecture='MaskedBodyUNet-RGBMask4-RGB3-v1'),'schema3'),
    (lambda r:r.update(status='failed'),'schema3'),
    (lambda r:r.update(onnx_sha256='0'*64),'ONNX'),
    (lambda r:r['contract'].update(input_channels=3),'architecture'),
    (lambda r:r['contract'].update(degree_endpoint=80),'degree'),
    (lambda r:r['contract'].update(roi_adaptername='full_frame'),'head ROI'),
    (lambda r:r['tensor_contract'].update(soft_mask='saturate(2*m*d)'),'tensor'),
    (lambda r:r['tensor_contract'].update(encoder='RGB not cleared'),'tensor'),
    (lambda r:r['numerical_validation']['probes'].pop(),'six mask'),
    (lambda r:r['numerical_validation']['probes'][0].update(max_abs=.1),'probe'),
    (lambda r:r['numerical_validation'].update(provider='CUDAExecutionProvider'),'CPU numerical'),
])
def test_invalid_schema3_or_body_contract_rejected(artifact,change,match):
    change(artifact.report);save_report(artifact)
    with pytest.raises(ValueError,match=match):verify(artifact)


@pytest.mark.parametrize('change,match',[
    (lambda c:c['source_groups'].update({'id-val':'source-train'}),'source group'),
    (lambda c:c['source_groups'].update({'extra':'source-extra'}),'source group'),
    (lambda c:c['commit_sha256'].pop('id-val'),'commit ID coverage'),
    (lambda c:c['parent_commit_sha256'].pop('id-val'),'commit ID coverage'),
    (lambda c:c.update(source_checkpoint_sha256='0'*64),'source RGB FLW checkpoint'),
    (lambda c:c.update(source_contract_sha256='0'*64),'source RGB FLW export'),
])
def test_parent_child_split_and_checkpoint_bound(artifact,change,match):
    change(artifact.contract);save_report(artifact)
    with pytest.raises(ValueError,match=match):verify(artifact)


def test_real_source_file_mutation_rejected(artifact):
    face._SOURCE_FILES['flw'].write_text('changed')
    with pytest.raises(ValueError,match='source missing or SHA'):verify(artifact)


def test_old_report_self_reported_checkpoint_cannot_override_source_sha(artifact):
    artifact.old_report['checkpoint_sha256']='0'*64;write(artifact.source_report,artifact.old_report)
    with pytest.raises(ValueError,match='source RGB FLW export'):verify(artifact)


def test_child_parent_commit_wrong_crop_rejected_with_consistent_outer_hash(artifact):
    p=Path(artifact.contract['pairs'])/'commits/id-train.json';record=json.loads(p.read_text());record['parent_crop_xywh']=[0,0,513,512]
    write(p,record);artifact.contract['commit_sha256']['id-train']=sha(p);save_report(artifact)
    with pytest.raises(ValueError,match='crop'):verify(artifact)


def test_default_session_is_cpu_with_two_threads(artifact,monkeypatch):
    fake=FakeSession();received={}
    class Options:pass
    def create(path,opts,providers):received.update(path=path,opts=opts,providers=providers);return fake
    monkeypatch.setitem(sys.modules,'onnxruntime',SimpleNamespace(SessionOptions=Options,InferenceSession=create))
    model=face.MaskedFaceStudent(artifact.model,source_report_path=artifact.source_report)
    model.prepare(np.zeros((1,1,3),np.float32),np.ones((1,1,1),np.float32))
    assert received['providers']==['CPUExecutionProvider']
    assert received['opts'].intra_op_num_threads==2 and received['opts'].inter_op_num_threads==1


def test_session_rejects_rgb3_or_fixed_spatial_model(artifact):
    fake=FakeSession();fake.input.shape=[1,3,'h','w']
    with pytest.raises(ValueError,match='N4HW'):
        consumer(artifact,fake).prepare(np.zeros((1,1,3),np.float32),np.ones((1,1,1),np.float32))
    fake=FakeSession();fake.input.shape=[1,4,512,512]
    with pytest.raises(ValueError,match='dynamic'):
        consumer(artifact,fake).prepare(np.zeros((1,1,3),np.float32),np.ones((1,1,1),np.float32))


def test_import_has_no_torch_or_training_dependency():
    code='import sys; import turing_sdk.masked_face_student; assert "torch" not in sys.modules; assert "train_masked_flw" not in sys.modules'
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
