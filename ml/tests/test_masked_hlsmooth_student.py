"""HLSmooth schema3 consumer CPU fake fixtures; no training/model/GPU invocation."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from turing_sdk import masked_hlsmooth_student as hl


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))


@pytest.fixture
def a(tmp_path,monkeypatch):
    actual=Path(__file__).resolve().parents[1]/'data/pairs-v13-body-hlsmooth100-crhd229/manifest.json'
    kernel=json.loads(actual.read_text())['teachers']['body_hlsmooth']['contract']['kernel_contract']
    sources={}
    for name in ('body_hlsmooth','runtime'):
        p=tmp_path/(name+'.source');p.write_text('immutable fixture '+name);sources[name]=p
    generator=tmp_path/'generator.py';generator.write_text('immutable fixture generator')
    monkeypatch.setattr(hl,'SOURCE_FILES',sources);monkeypatch.setattr(hl,'GENERATOR',generator)
    ppayload=dict(schema=2,preset='body_neutral_gray',params={'neutral_gray':100})
    pe=dict(contract=ppayload,signature=digest(ppayload))
    parent=tmp_path/'parent/manifest.json';write(parent,dict(schema=2,teachers={'body_neutral_gray':pe}))
    pref=dict(path=str(parent),sha256=sha(parent))
    payload=dict(schema=2,preset='body_hlsmooth',size=512,models={},
                 params={'degree':100,'body_hlsmooth':100,'high_ui':30,'low_ui':40},kernel_contract=kernel,
                 source_sha256={k:sha(p) for k,p in sources.items()},generator_sha256=sha(generator),
                 qualification='fixture original kernel adaptation',parent_body_pairs_manifest=pref)
    entry=dict(contract=payload,signature=digest(payload))
    teacher=tmp_path/'hl/manifest.json';write(teacher,dict(schema=2,teachers={'body_hlsmooth':entry}))
    train,val=['idtrain'],['idval'];oldgroups={'idtrain':'legacy1','idval':'legacy2'}
    source=tmp_path/'oldrun/ckpt/best.pt';source.parent.mkdir(parents=True);source.write_bytes(b'four input source fixture bytes')
    old=dict(schema_version=1,architecture='MaskedBodyUNet-RGBMask4-RGB3-v1',preset='body_neutral_gray',
             input_channels=4,output_channels=3,degree_endpoint=100,crop=512,train=train,val=val,
             source_groups=oldgroups,source_groups_sha256=digest(oldgroups),pairs=str(parent.parent),
             teacher=dict(manifest=str(parent),sha256=sha(parent)),teacher_signature=pe['signature'])
    oldpath=source.parent.parent/'masked-contract.json';write(oldpath,old)
    groups={};commits={};pcs={}
    for n,key in enumerate(train+val):
        rawsha=str(n+1)*64;groups[key]='source-sha256--'+rawsha
        artifacts={f'body_neutral_gray/input/{key}.png':'a'*64,f'masks/{key}.png':'b'*64}
        record=dict(schema=2,status='complete',source='/immutable/'+key+'.jpg',source_sha256=rawsha,
                    source_group_id=oldgroups[key],teacher_signatures={'body_neutral_gray':pe['signature']},artifacts=artifacts)
        path=parent.parent/'commits'/(key+'.json');write(path,record);pcs[key]=dict(path=str(path),sha256=sha(path))
        current=dict(schema=2,status='complete',source=record['source'],source_sha256=rawsha,source_group_id=groups[key],
                     teacher_signatures={'body_hlsmooth':entry['signature']},parent_commit=pcs[key],
                     artifacts={f'body_hlsmooth/input/{key}.png':'a'*64,f'masks/{key}.png':'b'*64})
        path=teacher.parent/'commits'/(key+'.json');write(path,current);commits[key]=sha(path)
    contract=dict(schema_version=1,architecture=hl.ARCHITECTURE,preset=hl.FEATURE,input_channels=4,output_channels=3,
                  degree_endpoint=100,degree_control=hl.DEGREE_CONTROL,crop=512,pairs=str(teacher.parent),
                  train=train,val=val,source_groups=groups,source_groups_sha256=digest(groups),
                  commit_sha256=commits,parent_commit_sha256=pcs,source_checkpoint=str(source),source_checkpoint_sha256=sha(source),
                  source_contract_sha256=digest(old),teacher=dict(manifest=str(teacher),sha256=sha(teacher)),
                  teacher_signature=entry['signature'],parent_body_pairs_manifest=pref,kernel_contract=kernel)
    model=tmp_path/'student.onnx';model.write_bytes(b'fixture masked4 ONNX bytes')
    checkpoint=tmp_path/'new.pt';checkpoint.write_bytes(b'fixture current checkpoint bytes')
    probes=[dict(input_shape=[1,4,h,w],mask=m,max_abs=1e-7,zero_exact=True if m==0 else None)
            for h,w in ((256,256),(320,384)) for m in (0.,.25,1.)]
    report=dict(schema_version=3,feature=hl.FEATURE,architecture=hl.ARCHITECTURE,status='passed',onnx=str(model),
                onnx_sha256=sha(model),onnx_bytes=model.stat().st_size,checkpoint=str(checkpoint),checkpoint_sha256=sha(checkpoint),
                contract=contract,contract_sha256=digest(contract),epoch=3,step=20,selection_metric='full512_effect_mae',
                degree_control=hl.DEGREE_CONTROL,tensor_contract=dict(hl.TENSOR),
                numerical_validation=dict(provider='CPUExecutionProvider',max_abs_tolerance=1e-4,probes=probes))
    rp=model.with_suffix('.onnx.export.json');write(rp,report)
    return SimpleNamespace(root=tmp_path,model=model,report=report,report_path=rp,contract=contract,
                           payload=payload,entry=entry,teacher=teacher,parent=parent,old=old,oldpath=oldpath)


def save(a):a.report['contract_sha256']=digest(a.contract);write(a.report_path,a.report)
def rewrite_teacher(a):
    a.entry['signature']=digest(a.payload);write(a.teacher,dict(schema=2,teachers={'body_hlsmooth':a.entry}))
    a.contract['teacher']['sha256']=sha(a.teacher);a.contract['teacher_signature']=a.entry['signature'];save(a)


class Fake:
    def __init__(self,predict=None):
        self.calls=[];self.created=[];self.predict=predict or (lambda x:np.where(x[:,3:4]>0,x[:,:3]+np.float32(.2),x[:,:3]))
        self.i=SimpleNamespace(name='rgb_mask',type='tensor(float)',shape=['n',4,'h','w'])
        self.o=SimpleNamespace(name='rgb',type='tensor(float)',shape=['n',3,'h','w'])
    def __call__(self,p):self.created.append(p);return self
    def get_inputs(self):return [self.i]
    def get_outputs(self):return [self.o]
    def run(self,names,feed):self.calls.append(feed['rgb_mask'].copy());return [self.predict(feed['rgb_mask'])]


def consumer(a,f=None,**kw):return hl.MaskedHLSmoothStudent(a.model,session_factory=f or Fake(),**kw)


def test_valid_kernel_lineage_fixture(a):
    result=hl.verify_masked_hlsmooth_report(a.model)
    assert result['feature']=='body_hlsmooth'
    assert result['degree_control']==hl.DEGREE_CONTROL


def test_degree0_does_not_need_files_mask_or_torch(tmp_path):
    x=np.full((2,7,3),.123456789,np.float64)
    m=hl.MaskedHLSmoothStudent(tmp_path/'absent',session_factory=lambda p:pytest.fail('loaded'))
    y=m.process(x,degree=0);np.testing.assert_array_equal(x,y)
    assert y.dtype==x.dtype and not np.shares_memory(x,y) and m.report is None and not m.session_loaded


def test_default_fixed512_and_ordinary_lerp_not_double_body_ratio(a):
    f=Fake();m=consumer(a,f);x=np.full((512,512,3),.3,np.float32);mask=np.ones((512,512,1),np.float32)
    mask[:100]=0;mask[100:200]=.25
    p=m.prepare(x,mask)
    for d in (0,25,50,75,100):
        expected=x+np.where(mask>0,.2,0)*d/100
        np.testing.assert_allclose(p.at(d),expected,atol=1e-7)
        np.testing.assert_array_equal(p.at(d)[mask[...,0]==0],x[mask[...,0]==0])
    np.testing.assert_allclose(p.at(50)[300],.4,atol=1e-7) # not saturated full .5 at degree50
    assert len(f.calls)==1 and p.preset=='body_hlsmooth'


def test_non512_requires_explicit_unqualified_optin_and_pad16(a):
    f=Fake();x=np.full((17,35,3),.3,np.float32);mask=np.ones((17,35),np.float32);mask[:,0]=0
    with pytest.raises(ValueError,match='qualified only'):consumer(a,f).prepare(x,mask)
    assert not f.created
    p=consumer(a,f,allow_unqualified_sizes=True).prepare(x,mask)
    tensor=f.calls[0];assert tensor.shape==(1,4,32,48)
    np.testing.assert_array_equal(tensor[0,3,17:,:],0);np.testing.assert_array_equal(tensor[0,3,:,35:],0)
    np.testing.assert_array_equal(tensor[0,:3,:17,:35].transpose(1,2,0),x)
    assert p.at(100).shape==x.shape and len(f.calls)==1


def test_raw_zero_beforeclip_violation_rejected(a):
    f=Fake(lambda x:np.where(x[:,3:4]==0,np.full_like(x[:,:3],-.1),x[:,:3]))
    with pytest.raises(ValueError,match='beforeclip'):
        consumer(a,f,allow_unqualified_sizes=True).prepare(np.zeros((16,16,3),np.float32),np.zeros((16,16,1),np.float32))


def test_float64_zero_restore_and_endpointclip_before_degree(a):
    f=Fake(lambda x:np.where(x[:,3:4]>0,np.full_like(x[:,:3],2),x[:,:3]))
    x=np.full((16,16,3),.123456789123,np.float64);mask=np.ones((16,16,1),np.float32);mask[:,0]=0
    p=consumer(a,f,allow_unqualified_sizes=True).prepare(x,mask)
    np.testing.assert_array_equal(p.at(100)[:,0],x[:,0]);np.testing.assert_array_equal(p.at(0),x)
    np.testing.assert_allclose(p.at(50)[:,1:],x[:,1:]+(1-x[:,1:])*.5,atol=1e-15)


@pytest.mark.parametrize('change,match',[
    (lambda r:r.update(feature='body_neutral_gray'),'schema3'),
    (lambda r:r.update(architecture='MaskedBodyUNet-RGBMask4-RGB3-v1'),'schema3'),
    (lambda r:r.update(degree_control='sat(2*m*d)/sat(2*m)'),'ordinary degree'),
    (lambda r:r.update(nonsense='not in trainer schema'),'report fields'),
    (lambda r:r['contract'].update(crop=256),'full512'),
    (lambda r:r['contract'].update(degree_endpoint=99),'degree'),
    (lambda r:r['kernel_contract'].update(status='x'),'unused'),
])
def test_wrong_report_contract(a,change,match):
    if match=='unused':
        a.contract['kernel_contract']=copy.deepcopy(a.contract['kernel_contract']);a.contract['kernel_contract']['name']='wrong'
        match='kernel'
    else:change(a.report)
    save(a)
    with pytest.raises(ValueError,match=match):hl.verify_masked_hlsmooth_report(a.model)


@pytest.mark.parametrize('mutate,match',[
    (lambda p:p['params'].update(high_ui=31),'high30 low40'),
    (lambda p:p['params'].update(low_ui=41),'high30 low40'),
    (lambda p:p['params'].update(degree=99),'degree100'),
    (lambda p:p.update(models={'zxh':'1'*64}),'numerical kernel'),
    (lambda p:p['kernel_contract'].update(name='body-neutral'),'kernel'),
    (lambda p:p.update(generator_sha256='0'*64),'generator'),
    (lambda p:p['source_sha256'].update(body_hlsmooth='0'*64),'source'),
])
def test_teacher_kernel_params_sources_strict(a,mutate,match):
    a.payload['kernel_contract']=copy.deepcopy(a.payload['kernel_contract'])
    mutate(a.payload);rewrite_teacher(a)
    with pytest.raises(ValueError,match=match):hl.verify_masked_hlsmooth_report(a.model)


@pytest.mark.parametrize('kind',['group_leak','group_extra','commit_missing','parent_hash'])
def test_canonical_groups_and_parent_identity(a,kind):
    c=a.contract
    if kind=='group_leak':c['source_groups']['idval']=c['source_groups']['idtrain'];c['source_groups_sha256']=digest(c['source_groups'])
    if kind=='group_extra':c['source_groups']['extra']='source';c['source_groups_sha256']=digest(c['source_groups'])
    if kind=='commit_missing':c['commit_sha256'].pop('idval')
    if kind=='parent_hash':c['parent_body_pairs_manifest']['sha256']='0'*64
    save(a)
    with pytest.raises(ValueError):hl.verify_masked_hlsmooth_report(a.model)


@pytest.mark.parametrize('kind',['incomplete','nan','bound','false_zero','soft_zero_proof'])
def test_six_numeric_probes_finite_complete_bounded(a,kind):
    p=a.report['numerical_validation']['probes']
    if kind=='incomplete':p.pop()
    if kind=='nan':p[0]['max_abs']=float('nan')
    if kind=='bound':p[0]['max_abs']=1.1e-4
    if kind=='false_zero':p[0]['zero_exact']=False
    if kind=='soft_zero_proof':p[1]['zero_exact']=True
    save(a)
    with pytest.raises(ValueError):hl.verify_masked_hlsmooth_report(a.model)


@pytest.mark.parametrize('degree',[-1,101,True,float('nan'),float('inf')])
def test_degree_validation_without_file_reads(tmp_path,degree):
    with pytest.raises(ValueError):hl.MaskedHLSmoothStudent(tmp_path/'absent').process(np.zeros((1,1,3),np.float32),degree=degree)


def test_cpu_two_thread_default_and_no_torch_import(a,monkeypatch):
    f=Fake();received={}
    class Options:pass
    def make(path,options,providers):received.update(opts=options,providers=providers);return f
    monkeypatch.setitem(sys.modules,'onnxruntime',SimpleNamespace(SessionOptions=Options,InferenceSession=make))
    hl.MaskedHLSmoothStudent(a.model,allow_unqualified_sizes=True).prepare(np.zeros((1,1,3),np.float32),np.ones((1,1,1),np.float32))
    assert received['providers']==['CPUExecutionProvider'] and received['opts'].intra_op_num_threads==2
    code='import sys; import turing_sdk.masked_hlsmooth_student; assert "torch" not in sys.modules; assert "body_hlsmooth" not in sys.modules; assert "train_masked_hlsmooth" not in sys.modules'
    r=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert r.returncode==0,r.stderr
