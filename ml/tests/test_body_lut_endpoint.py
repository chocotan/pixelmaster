"""Schema5 body LUT bundle CPU fake fixtures; no actual student model/torch inference."""
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
import numpy as np
import pytest
from turing_sdk import body_lut_student as lut


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))


def identity_arrays():
    z,y,x=np.meshgrid(np.linspace(0,1,17,dtype=np.float32),np.linspace(0,1,17,dtype=np.float32),np.linspace(0,1,17,dtype=np.float32),indexing='ij')
    identity=np.stack([x,y,z],axis=0).reshape(1,1,1,14739)
    basis=np.zeros((1,5,12,14739),np.float32)
    return basis,identity


@pytest.fixture
def a(tmp_path,monkeypatch):
    repo=tmp_path/'repo';monkeypatch.setattr(lut,'_ROOT',repo)
    implementation={}
    for name in lut._IMPLEMENTATION_PATHS:
        path=repo/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_text('immutable fixture '+name);implementation[name]=sha(path)
    runtime=repo/'turing_sdk/runtime.py';runtime.write_text('immutable runtime')
    sources={'body_tone':implementation['turing_sdk/body_tone.py'],'runtime':sha(runtime)}
    pairs=tmp_path/'pairs'
    payload=dict(schema=2,preset='body_skin_unify',params={'degree':100,'body_skin_unify':100,'twice_alpha':1},
                 models={'native_body_skin_unify_v17':lut.MODEL_SHA256,'skin_full_seg':'9'*64},source_sha256=sources)
    entry=dict(contract=payload,signature=digest(payload));teacher=pairs/'manifest.json';write(teacher,dict(schema=2,teachers={'body_skin_unify':entry}))
    train,val=['source-train'],['source-val'];groups={'source-train':'group1','source-val':'group2'}
    split=dict(schema_version=1,preset='body_skin_unify',pairs=str(pairs),train=train,val=val,source_groups=groups,
               source_groups_sha256=digest(groups),teacher={'manifest':str(teacher),'sha256':sha(teacher)})
    split_path=tmp_path/'split.json';write(split_path,split)
    root=tmp_path/'latents';root.mkdir()
    basis,identity=identity_arrays();basis_path=root/'native_basis_identity_research.npz'
    np.savez(basis_path,basis=basis,identity=identity)
    clone=root/'native_with_coefficients_research.onnx';clone.write_bytes(b'fixture native clone')
    selection=[dict(id=key,partition=part,group=groups[key],source_sha256=str(i+1)*64)
               for i,(part,key) in enumerate([('train',train[0]),('val',val[0])])]
    header=dict(schema_version=1,kind='body-tone-native60-latents-two-stage',source_pairs=str(pairs),source_teacher_manifest_sha256=sha(teacher),
                source_teacher_signature=entry['signature'],source_split=str(split_path),source_split_sha256=sha(split_path),
                source_group_map_sha256=digest(groups),source_model_sha256=lut.MODEL_SHA256,clone_graph_sha256=sha(clone),
                generator_sha256=implementation['tools/gen_body_tone_latents.py'],body_tone_sha256=sources['body_tone'],
                basis_tensor_sha256=hashlib.sha256(basis.tobytes()).hexdigest(),basis_file_sha256=sha(basis_path),
                basis_shape=list(basis.shape),identity_shape=list(identity.shape),color_order='RGBengineering',degree=100,twice_alpha=1,selection=selection)
    header['signature']=digest(header);write(root/'manifest.json',header)
    records={}
    for row in selection:
        key=row['id'];artifacts={}
        for rel in [f'body_skin_unify/input/{key}.png',f'body_skin_unify/target/{key}.png',f'conditioning/{key}.png',f'masks/{key}.png']:
            p=pairs/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(('fixture artifact '+rel).encode());artifacts[rel]=sha(p)
        original=dict(schema=2,status='complete',source_group_id=groups[key],source_sha256=row['source_sha256'],
                      teacher_signatures={'body_skin_unify':entry['signature']},artifacts=artifacts)
        cp=pairs/'commits'/(key+'.json');write(cp,original)
        sample=root/'samples'/(key+'.npz');sample.parent.mkdir(exist_ok=True);sample.write_bytes(b'fixture label NPZ; not loaded at runtime')
        record=dict(schema_version=1,status='complete',manifest_signature=header['signature'],**row,
                    artifact=f'samples/{key}.npz',artifact_sha256=sha(sample),source_commit_sha256=sha(cp),source_artifacts=artifacts,
                    checks={'stage1_lut_max_abs':0.,'stage2_lut_max_abs':0.,'stored_teacher_endpoint_max_u8':0})
        commit=root/'commits'/(key+'.json');write(commit,record)
        records[key]=dict(artifact=record['artifact'],artifact_sha256=sha(sample),commit_sha256=sha(commit),partition=row['partition'],
                          group=row['group'],source_sha256=row['source_sha256'],source_artifacts=artifacts)
    data=dict(root=str(root),manifest_sha256=sha(root/'manifest.json'),manifest_signature=header['signature'],source_model_sha256=lut.MODEL_SHA256,
              teacher_manifest_sha256=sha(teacher),source_split_sha256=sha(split_path),basis_sha256=sha(basis_path),clone_graph_sha256=sha(clone),
              source_pairs=str(pairs),train=train,val=val,records=records,original_group_map_sha256=digest(groups))
    stats=dict(coefficient_mean=[0.]*60,coefficient_std=[1.]*60,unclipped_coefficient_std=[1.]*60,attention_prior=[1/12]*12,
               std_floor=.01,train_source_ids=train,samples=2)
    architecture=dict(name=lut.ARCHITECTURE,in_ch=4,coefficient_channels=60,attention_channels=12,base=16,
        coefficients='absolute native coefficients, arbitrary signed; whitened with train-only statistics for loss',
        attentions='spatial softmax over12 channels at input spatial extent',shared_two_stage=True)
    contract=dict(schema_version=5,preset='body_skin_unify',architecture=architecture,data=data,normalization=stats,
                  normalization_sha256=digest(stats),implementation_sha256=implementation)
    bundle=tmp_path/'bundle';bundle.mkdir();model=bundle/'model.onnx';model.write_bytes(b'fixture two-head ONNX')
    (bundle/'native_basis_identity_research.npz').write_bytes(basis_path.read_bytes())
    probes=[dict(shape=[1,4,h,w],mask_level=m,max_abs=1e-7) for h,w in [(256,256),(320,384)] for m in [0.,.25,1.]]
    report=dict(schema_version=5,status='passed',preset='body_skin_unify',architecture=architecture,onnx=str(model),onnx_sha256=sha(model),onnx_bytes=model.stat().st_size,
                checkpoint_sha256='8'*64,epoch=200,contract=contract,contract_sha256=digest(contract),
                basis_bundle=dict(path=str(bundle/'native_basis_identity_research.npz'),sha256=sha(basis_path)),
                numerical_validation=dict(provider='CPUExecutionProvider',tolerance=1e-4,probes=probes),runtime=lut._RUNTIME,
                scope='fixture research only, not actual exported trained artifact')
    report_path=model.with_suffix('.onnx.export.json');write(report_path,report)
    return SimpleNamespace(root=tmp_path,bundle=bundle,model=model,report=report,report_path=report_path,contract=contract,header=header,
                           latentroot=root,payload=payload,teacher=teacher,entry=entry,split=split,split_path=split_path,basis=basis,identity=identity)


def save(a):a.report['contract_sha256']=digest(a.contract);write(a.report_path,a.report)

def replace_basis(a,basis,identity=None):
    if identity is None:identity=a.identity
    for p in [a.latentroot/'native_basis_identity_research.npz',a.bundle/'native_basis_identity_research.npz']:
        np.savez(p,basis=basis,identity=identity)
    h=a.header;h['basis_file_sha256']=sha(a.bundle/'native_basis_identity_research.npz');h['basis_tensor_sha256']=hashlib.sha256(basis.tobytes()).hexdigest()
    unsigned=dict(h);unsigned.pop('signature');h['signature']=digest(unsigned);write(a.latentroot/'manifest.json',h)
    a.contract['data'].update(basis_sha256=h['basis_file_sha256'],manifest_sha256=sha(a.latentroot/'manifest.json'),manifest_signature=h['signature'])
    a.report['basis_bundle']['sha256']=h['basis_file_sha256']
    for key,record in a.contract['data']['records'].items():
        p=a.latentroot/'commits'/(key+'.json');commit=json.loads(p.read_text());commit['manifest_signature']=h['signature'];write(p,commit);record['commit_sha256']=sha(p)
    save(a)


class Fake:
    def __init__(self,coefficients=None,attention=None):
        self.calls=[];self.created=[];self.coefficients=coefficients;self.attention=attention
        self.i=SimpleNamespace(name='rgb_full',type='tensor(float)',shape=['batch',4,'h','w'])
        self.c=SimpleNamespace(name='coefficients',type='tensor(float)',shape=['batch',60])
        self.a=SimpleNamespace(name='attentions',type='tensor(float)',shape=['batch',12,'h','w'])
    def __call__(self,p):self.created.append(p);return self
    def get_inputs(self):return [self.i]
    def get_outputs(self):return [self.c,self.a]
    def run(self,names,feeds):
        assert names==['coefficients','attentions'] and set(feeds)=={'rgb_full'}
        x=feeds['rgb_full'];self.calls.append(x.copy())
        c=(np.zeros((x.shape[0],60),np.float32) if self.coefficients is None else self.coefficients(x,len(self.calls)))
        if self.attention is None:
            att=np.zeros((x.shape[0],12,*x.shape[-2:]),np.float32);att[:,0]=1
        else:att=self.attention(x)
        return [c,att]


def consumer(a,f=None):return lut.BodyLUTStudentEndpoint(a.bundle,session_factory=f or Fake())


def test_schema5_fixed_bundle_lineage_and_no_quality_approval_claim(a):
    report,basis,identity=lut.verify_body_lut_report(a.bundle)
    assert report['schema_version']==5 and basis.shape==(1,5,12,14739) and identity.shape==(1,1,1,14739)
    assert report['status']=='passed' and 'scope' in report


@pytest.mark.parametrize('dtype',[np.float32,np.float64])
def test_degree0_no_artifact_mask_or_inference(tmp_path,dtype):
    x=np.full((7,9,3),.123456789,dtype)
    m=lut.BodyLUTStudentEndpoint(tmp_path/'absent',session_factory=lambda p:pytest.fail('loaded'))
    y=m.process(x,degree=0);np.testing.assert_array_equal(y,x)
    assert y.dtype==dtype and not np.shares_memory(x,y) and not m.session_loaded and m.report is None


def test_identity_basis_and_two_autoregressive_calls_preserve_zero_edit(a):
    f=Fake();m=consumer(a,f)
    x=np.full((256,256,3),.5,np.float64);condition=np.full((256,256,1),.7,np.float32);edit=np.ones_like(condition);edit[:30]=0
    p=m.prepare(x,condition,edit)
    assert len(f.calls)==2 and all(c.shape==(1,4,256,256) for c in f.calls)
    # Native input round/positive output truncate may shift one encoded level;
    # neutral deadzone retains exact input for these identity probes.
    assert np.abs(p.at(100)-x).max()<=1/255
    for d in [0,25,50,75,100]:np.testing.assert_array_equal(p.at(d)[:30],x[:30])
    x[:]=0;condition[:]=0;edit[:]=0
    np.testing.assert_allclose(p.at(0),.5)
    p.at(50);assert len(f.calls)==2


def test_second_predictor_input_is_actual_quantized_first_stage(a):
    basis=a.basis.copy();basis[0,0,:,0:4913]=.08;replace_basis(a,basis)
    def coeff(x,call):
        c=np.zeros((1,60),np.float32)
        if call==1:c[:,0]=1
        return c
    f=Fake(coeff);m=consumer(a,f)
    source=np.full((256,256,3),.3,np.float32);full=np.full((256,256,1),.5,np.float32);edit=np.ones_like(full)
    p=m.prepare(source,full,edit)
    assert len(f.calls)==2
    # C0 alone increases in actual stage2 input; cannot be repeated original/teacher-forced data.
    first,second=f.calls
    assert second[0,0].mean()>first[0,0].mean()+.07
    np.testing.assert_array_equal(second[0,3],first[0,3])
    np.testing.assert_allclose(second[0,1:3],first[0,1:3],atol=1/255)
    np.testing.assert_allclose(second[:,:3]*255,np.floor(second[:,:3]*255+.00001),atol=.0001)
    assert p.at(100)[...,0].mean()>source[...,0].mean()+.07
    np.testing.assert_allclose(p.at(50),p.source+(p.endpoint-p.source)*.5,atol=1e-7)


def test_non_square_native_short256_other_floor32_no_rgb_scale(a):
    f=Fake();x=np.full((300,400,3),.4,np.float32);full=np.ones((300,400,1),np.float32)
    out=consumer(a,f).process(x,full,full,degree=100)
    assert out.shape==x.shape and f.calls[0].shape==(1,4,256,320)
    np.testing.assert_allclose(f.calls[0][0,:3],.4,atol=1/255)


@pytest.mark.parametrize('kind',['condition_none','edit_none','shape','nan','bad_range','uint8','too_small'])
def test_explicit_two_mask_geometry_and_range_required_before_session(a,kind):
    x=np.full((256,256,3),.3,np.float32);full=np.ones((256,256,1),np.float32);edit=full.copy();f=Fake();m=consumer(a,f)
    if kind=='condition_none':full=None
    if kind=='edit_none':edit=None
    if kind=='shape':full=np.ones((256,255,1),np.float32)
    if kind=='nan':edit[:]=np.nan
    if kind=='bad_range':edit[:]=1.1
    if kind=='uint8':full=np.ones((256,256,1),np.uint8)
    if kind=='too_small':x=x[:255];full=full[:255];edit=edit[:255]
    with pytest.raises(ValueError):m.prepare(x,full,edit)
    assert not f.created


@pytest.mark.parametrize('change,match',[
    (lambda r:r.update(schema_version=3),'schema5'),
    (lambda r:r.update(schema_version=4),'schema5'),
    (lambda r:r.update(architecture={'name':'MaskedBodyUNet-RGBMask4-RGB3-v1'}),'architecture'),
    (lambda r:r.update(onnx_sha256='0'*64),'ONNX'),
    (lambda r:r.update(onnx_bytes=1),'byte size'),
    (lambda r:r['basis_bundle'].update(sha256='0'*64),'native basis'),
    (lambda r:r['numerical_validation']['probes'].pop(),'fidelity'),
    (lambda r:r['numerical_validation']['probes'][0].update(max_abs=.1),'probe'),
    (lambda r:r.update(runtime='single-stage masked RGB endpoint'),'schema5'),
])
def test_wrong_export_head_schema_or_hash_rejected(a,change,match):
    change(a.report);save(a)
    with pytest.raises(ValueError,match=match):lut.verify_body_lut_report(a.bundle)


def test_malicious_object_basis_is_never_unpickled(a):
    malicious=np.array([{'must_not_unpickle':True}],dtype=object)
    np.savez(a.bundle/'native_basis_identity_research.npz',basis=malicious,identity=a.identity)
    # Tamper all outer SHA links consistently, so np.load allow_pickle=False is what rejects.
    h=sha(a.bundle/'native_basis_identity_research.npz');a.report['basis_bundle']['sha256']=h
    a.contract['data']['basis_sha256']=h;a.header['basis_file_sha256']=h
    unsigned=dict(a.header);unsigned.pop('signature');a.header['signature']=digest(unsigned);write(a.latentroot/'manifest.json',a.header)
    a.contract['data'].update(manifest_sha256=sha(a.latentroot/'manifest.json'),manifest_signature=a.header['signature']);save(a)
    with pytest.raises(ValueError,match='invalid safe native basis NPZ'):lut.verify_body_lut_report(a.bundle)


def test_default_predictor_is_cpu_two_threads(a,monkeypatch):
    fake=Fake();received={}
    class Options:pass
    def create(path,options,providers):
        received.update(path=path,options=options,providers=providers)
        return fake
    monkeypatch.setitem(sys.modules,'onnxruntime',SimpleNamespace(SessionOptions=Options,InferenceSession=create))
    model=lut.BodyLUTStudentEndpoint(a.bundle)
    source=np.full((256,256,3),.5,np.float32);full=np.ones((256,256,1),np.float32)
    model.prepare(source,full,full)
    assert received['providers']==['CPUExecutionProvider']
    assert received['options'].intra_op_num_threads==2 and received['options'].inter_op_num_threads==1
    assert len(fake.calls)==2


def test_module_import_never_loads_torch_or_train_modules():
    code='import sys; import turing_sdk.body_lut_student; assert "torch" not in sys.modules; assert "train_body_lut_student" not in sys.modules; assert "body_lut_student" not in sys.modules'
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert result.returncode==0,result.stderr


def test_group_leakage_rejected_with_self_consistent_hashes(a):
    a.split['source_groups']['source-val']='group1';a.split['source_groups_sha256']=digest(a.split['source_groups']);write(a.split_path,a.split)
    a.header['source_split_sha256']=sha(a.split_path);a.header['source_group_map_sha256']=digest(a.split['source_groups'])
    unsigned=dict(a.header);unsigned.pop('signature');a.header['signature']=digest(unsigned);write(a.latentroot/'manifest.json',a.header)
    a.contract['data'].update(manifest_sha256=sha(a.latentroot/'manifest.json'),manifest_signature=a.header['signature'],source_split_sha256=sha(a.split_path),original_group_map_sha256=digest(a.split['source_groups']))
    save(a)
    with pytest.raises(ValueError,match='source group leakage'):lut.verify_body_lut_report(a.bundle)


@pytest.mark.parametrize('kind',['coefshape','attshape','negative','sum','nan','dtype'])
def test_predictor_two_heads_strict(a,kind):
    def coeff(x,call):
        if kind=='coefshape':return np.zeros((1,59),np.float32)
        if kind=='dtype':return np.zeros((1,60),np.float64)
        return np.zeros((1,60),np.float32)
    def att(x):
        a=np.zeros((1,12,*x.shape[-2:]),np.float32);a[:,0]=1
        if kind=='attshape':return a[:,:11]
        if kind=='negative':a[:,0]=-1;a[:,1]=2
        if kind=='sum':a[:,0]=.5
        if kind=='nan':a[:,0]=np.nan
        return a
    f=Fake(coeff,att);x=np.full((256,256,3),.3,np.float32);mask=np.ones((256,256,1),np.float32)
    with pytest.raises(ValueError):consumer(a,f).prepare(x,mask,mask)


def test_cpu_default_two_threads_and_no_torch_train_import(a,monkeypatch):
    f=Fake();seen={}
    class Options:pass
    def make(path,opts,providers):seen.update(options=opts,providers=providers);return f
    monkeypatch.setitem(sys.modules,'onnxruntime',SimpleNamespace(SessionOptions=Options,InferenceSession=make))
    m=lut.BodyLUTStudentEndpoint(a.bundle)
    x=np.full((256,256,3),.3,np.float32);mask=np.ones((256,256,1),np.float32);m.prepare(x,mask,mask)
    assert seen['providers']==['CPUExecutionProvider'] and seen['options'].intra_op_num_threads==2
    code='import sys;import turing_sdk.body_lut_student;assert "torch" not in sys.modules;assert "train_body_lut_student" not in sys.modules;assert "gen_body_tone_latents" not in sys.modules'
    result=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True);assert result.returncode==0,result.stderr
