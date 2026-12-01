"""CPU-only native-latent fixtures: no real backbone, GPU, dataset mutation or training."""
from pathlib import Path
import sys,json,hashlib,importlib.util
import numpy as np,pytest,cv2
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('gen_body_latents',ROOT/'tools/gen_body_tone_latents.py')
gen=importlib.util.module_from_spec(spec);spec.loader.exec_module(gen)


def weights():
 c2,c1,c0=np.meshgrid(*(np.linspace(0,1,17,dtype=np.float32),)*3,indexing='ij')
 identity=np.stack([c0.reshape(-1),c1.reshape(-1),c2.reshape(-1)]).reshape(1,1,1,14739)
 basis=np.zeros((1,5,12,14739),np.float32)
 basis[:,0]=.05
 return basis,identity


def test_coefficients_reconstruct_identity_and_shift_interleaved_axes():
 basis,identity=weights();coeff=np.zeros((1,60,1,1),np.float32)
 lut=gen.reconstruct_luts(coeff,basis,identity)
 np.testing.assert_array_equal(lut[0,0,:6],[0,0,0,1/16,0,0])
 coeff.reshape(1,5,12)[:,0,:]=1
 shifted=gen.reconstruct_luts(coeff,basis,identity)
 np.testing.assert_allclose(shifted-lut,.05,atol=1e-7)


@pytest.mark.parametrize('kind',['shape','nan','dtype','basis'])
def test_bad_coefficients_or_basis_rejected(kind):
 basis,identity=weights();coeff=np.zeros((1,60,1,1),np.float32)
 if kind=='shape':coeff=coeff[:,:59]
 if kind=='nan':coeff[0,0,0,0]=np.nan
 if kind=='dtype':coeff=coeff.astype(np.float16)
 if kind=='basis':basis=basis[:,:,:,:-1]
 with pytest.raises(ValueError):gen.reconstruct_luts(coeff,basis,identity)


class FakeSession:
 def __init__(self,basis,identity,wrong=False):self.basis=basis;self.identity=identity;self.calls=[];self.wrong=wrong
 def run(self,outputs,feeds):
  assert outputs==['luts','attentions_scaled',gen.COEFF]
  x=feeds['input'];self.calls.append(x.copy())
  c=np.zeros((1,60,1,1),np.float32);c.reshape(1,5,12)[:,0,:]=1 if len(self.calls)==1 else .5
  lut=gen.reconstruct_luts(c,self.basis,self.identity)
  if self.wrong:lut+=.01
  att=np.zeros((1,12,*x.shape[-2:]),np.float32);att[:,0]=1
  return [lut,att,c]


def test_stage_rejects_incorrect_latent_not_just_shapes():
 basis,identity=weights();s=FakeSession(basis,identity,True)
 with pytest.raises(ValueError,match='reconstruction mismatch'):
  gen.checked_stage(s,np.full((256,256,3),128,np.uint8),np.full((256,256),64,np.uint8),basis,identity)


def test_two_pass_labels_use_teacher_quantized_intermediate_same_mask_and_original_target():
 basis,identity=weights();s=FakeSession(basis,identity)
 src=np.full((256,256,3),128,np.uint8);cond=np.full((256,256),64,np.uint8);edit=np.full((256,256),255,np.uint8)
 target=np.full_like(src,147)
 arrays,stats=gen.two_stage_labels(s,src,cond,edit,target,basis,identity)
 assert len(s.calls)==2 and arrays['coefficients_stage1'].shape==(60,)
 assert arrays['attentions_stage1'].shape==(12,256,256)
 np.testing.assert_array_equal(s.calls[0][0,:3],src.transpose(2,0,1).astype(np.float32)/255)
 np.testing.assert_array_equal(s.calls[1][0,:3],arrays['stage2_image_u8'].transpose(2,0,1).astype(np.float32)/255)
 assert np.all(arrays['stage2_image_u8']==140)
 assert not np.array_equal(s.calls[0][:,:3],s.calls[1][:,:3])
 np.testing.assert_array_equal(s.calls[0][:,3],s.calls[1][:,3])
 assert stats['stage1_lut_max_abs']==0 and stats['stage2_lut_max_abs']==0
 assert stats['stored_teacher_endpoint_max_u8']<=1 and stats['raw_reconstruction_max_u8']==0
 assert arrays['coefficients_stage1'].dtype==np.float32 and arrays['attentions_stage1'].dtype==np.float32


def test_wrong_old_endpoint_rejected_not_silently_regenerated():
 basis,identity=weights();s=FakeSession(basis,identity)
 src=np.full((256,256,3),128,np.uint8);mask=np.full((256,256),255,np.uint8)
 with pytest.raises(ValueError,match='endpoint closure failed'):
  gen.two_stage_labels(s,src,mask,mask,np.zeros_like(src),basis,identity)


def fixture(pairs):
 pairs.mkdir()
 payload=dict(params={'degree':100,'body_skin_unify':100,'twice_alpha':1},models={'native_body_skin_unify_v17':gen.MODEL_SHA256},
              source_sha256={'body_tone':gen.sha(ROOT/'turing_sdk/body_tone.py'),'runtime':gen.sha(ROOT/'turing_sdk/runtime.py')})
 signature=gen.digest(payload)
 (pairs/'manifest.json').write_text(json.dumps(dict(teachers={'body_skin_unify':dict(contract=payload,signature=signature)})))
 groups={}
 for key,group in [('trainid','groupA'),('valid','groupB')]:
  groups[key]=group;source=pairs/(key+'.jpg');source.write_bytes(b'fixture source not decoded')
  artifacts={}
  for rel,shape in [(f'body_skin_unify/input/{key}.png',(16,16,3)),(f'body_skin_unify/target/{key}.png',(16,16,3)),
                    (f'conditioning/{key}.png',(16,16)),(f'masks/{key}.png',(16,16))]:
   p=pairs/rel;p.parent.mkdir(parents=True,exist_ok=True);assert cv2.imwrite(str(p),np.full(shape,128,np.uint8));artifacts[rel]=gen.sha(p)
  p=pairs/'commits'/(key+'.json');p.parent.mkdir(exist_ok=True)
  p.write_text(json.dumps(dict(schema=2,status='complete',source_group_id=group,source=str(source),source_sha256=gen.sha(source),
                              teacher_signatures={'body_skin_unify':signature},artifacts=artifacts)))
 split=dict(preset='body_skin_unify',pairs=str(pairs.resolve()),teacher={'sha256':gen.sha(pairs/'manifest.json')},
            train=['trainid'],val=['valid'],source_groups=groups,source_groups_sha256=gen.digest(groups))
 splitpath=pairs/'split.json';splitpath.write_text(json.dumps(split))
 return splitpath


def test_sources_keep_original_group_split_and_both_stages_one_commit(tmp_path):
 pairs=tmp_path/'pairs';split=fixture(pairs)
 records,contract,teacher=gen.selected_records(pairs,split,0)
 assert [(r['id'],r['partition'],r['group']) for r in records]==[('trainid','train','groupA'),('valid','val','groupB')]
 assert len(records[0]['source_artifacts'])==4
 assert all('conditioning/'+r['id']+'.png' in r['source_artifacts'] for r in records)


@pytest.mark.parametrize('kind',['conditioning','group','source','leakage'])
def test_source_or_group_tampering_rejected(tmp_path,kind):
 pairs=tmp_path/'pairs';split=fixture(pairs)
 if kind=='conditioning':(pairs/'conditioning/trainid.png').write_bytes(b'corrupt')
 if kind=='source':(pairs/'trainid.jpg').write_bytes(b'changed')
 if kind=='group':
  p=pairs/'commits/trainid.json';d=json.loads(p.read_text());d['source_group_id']='groupB';p.write_text(json.dumps(d))
 if kind=='leakage':
  d=json.loads(split.read_text());d['source_groups']['valid']='groupA';d['source_groups_sha256']=gen.digest(d['source_groups']);split.write_text(json.dumps(d))
 with pytest.raises(ValueError):gen.selected_records(pairs,split,0)


def test_atomic_npz_preserves_dtype_and_refuses_overwrite(tmp_path):
 p=tmp_path/'labels.npz';gen.atomic_npz(p,coefficients_stage1=np.arange(60,dtype=np.float32),condition_u8=np.ones((2,2),np.uint8))
 with np.load(p,allow_pickle=False) as data:
  assert data['coefficients_stage1'].dtype==np.float32 and data['condition_u8'].dtype==np.uint8
 original=gen.sha(p)
 with pytest.raises(FileExistsError):gen.atomic_npz(p,x=np.zeros(1))
 assert gen.sha(p)==original


def test_clone_only_appends_proven_tensor_not_change_nodes(tmp_path):
 onnx=pytest.importorskip('onnx');from onnx import helper,TensorProto,numpy_helper
 basis,identity=weights()
 inp=helper.make_tensor_value_info('input',TensorProto.FLOAT,['batch_size',4,256,256])
 coeff=helper.make_node('Conv',['input','head_weight','head_bias'],[gen.COEFF],name='fixture_native_head')
 # A valid fake graph structurally supplies native-shaped constants; no inference occurs.
 luts=helper.make_node('Constant',[],['luts'],value=numpy_helper.from_array(np.zeros((1,12,14739),np.float32)))
 att=helper.make_node('Constant',[],['attentions_scaled'],value=numpy_helper.from_array(np.zeros((1,12,256,256),np.float32)))
 graph=helper.make_graph([coeff,luts,att],'fixture',[inp],[helper.make_tensor_value_info('luts',TensorProto.FLOAT,[1,12,14739]),
    helper.make_tensor_value_info('attentions_scaled',TensorProto.FLOAT,[1,12,256,256])],initializer=[
    numpy_helper.from_array(np.zeros((60,192,1,1),np.float32),'head_weight'),numpy_helper.from_array(np.zeros(60,np.float32),'head_bias'),
    numpy_helper.from_array(basis,gen.BASIS),numpy_helper.from_array(identity,gen.IDENTITY)])
 model=helper.make_model(graph);path=tmp_path/'fake.onnx';onnx.save(model,path);before=path.read_bytes()
 clone,b,i=gen.clone_with_coefficients(path,gen.sha(path))
 assert path.read_bytes()==before
 assert [o.name for o in clone.graph.output]==['luts','attentions_scaled',gen.COEFF]
 assert all(a.SerializeToString()==b.SerializeToString() for a,b in zip(model.graph.node,clone.graph.node))
 assert b.shape==basis.shape and i.shape==identity.shape
