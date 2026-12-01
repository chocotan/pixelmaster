"""CPU-only student/bundle fixtures. No original teacher predictor or GPU execution."""
from pathlib import Path
import sys,json
import cv2,numpy as np,torch,pytest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'train'));sys.path.insert(0,str(ROOT/'tools'))
from body_lut_student import BodyLUTStudent,latent_losses,validate_input,ARCHITECTURE
from train_body_lut_student import (inspect_latents,training_statistics,LatentDataset,StudentLUTAdapter,verify_contract,
                                    export_student,sha,digest,MODEL_SHA256)
from gen_body_tone_latents import reconstruct_luts
from turing_sdk.body_tone import NativeBodySkinUnify,compose_two_stages


@pytest.fixture(autouse=True)
def cpu_threads():
 before=torch.get_num_threads();torch.set_num_threads(1)
 yield
 torch.set_num_threads(before)


def identity_weights():
 c2,c1,c0=np.meshgrid(*(np.linspace(0,1,17,dtype=np.float32),)*3,indexing='ij')
 identity=np.stack([c0.reshape(-1),c1.reshape(-1),c2.reshape(-1)]).reshape(1,1,1,14739)
 basis=np.zeros((1,5,12,14739),np.float32);basis[:,0]=.05
 return basis,identity


def test_two_heads_dynamic_shape_prior_and_arbitrary_signed_coefficients():
 mean=np.linspace(-3,3,60,dtype=np.float32);std=np.ones(60,np.float32)
 prior=np.arange(1,13,dtype=np.float32);prior/=prior.sum()
 model=BodyLUTStudent(base=1,coefficient_mean=mean,coefficient_std=std,attention_prior=prior)
 for h,w in [(32,48),(48,64)]:
  inp=torch.rand(2,4,h,w);validate_input(inp);c,a=model(inp)
  assert c.shape==(2,60) and a.shape==(2,12,h,w)
  torch.testing.assert_close(c,torch.from_numpy(mean)[None].expand(2,-1))
  torch.testing.assert_close(a.sum(1),torch.ones(2,h,w))
  torch.testing.assert_close(a[0,:,0,0],torch.from_numpy(prior))
  assert c.min()<0 and c.max()>1


def test_conditioning_channel_can_influence_global_coefficients():
 model=BodyLUTStudent(base=1)
 with torch.no_grad():
  for layer in model.modules():
   if isinstance(layer,torch.nn.Conv2d):
    layer.weight.zero_();layer.bias.zero_();layer.weight[0,0,1,1]=1
  model.e1[0].weight.zero_();model.e1[0].weight[0,3,1,1]=1
  for layer in model.coefficient_head:
   if isinstance(layer,torch.nn.Linear):layer.weight.zero_();layer.bias.zero_();layer.weight[0,0]=1
 x=torch.zeros(1,4,32,32);y=x.clone();y[:,3]=1
 assert abs(float((model(x)[0][0,0]-model(y)[0][0,0]).detach()))>1e-7


def test_coefficient_whitening_and_attention_kl_manual_values_and_gradients():
 coeff=torch.zeros(1,60,requires_grad=True);target=torch.ones(1,60);std=torch.full((60,),2.)
 attention=torch.full((1,12,2,2),1/12,requires_grad=True);teacher=torch.zeros_like(attention);teacher[:,0]=1
 mse,kl=latent_losses(coeff,attention,target,teacher,std)
 assert float(mse)==pytest.approx(.25) and float(kl)==pytest.approx(np.log(12),rel=1e-6)
 (mse+kl).backward();assert torch.isfinite(coeff.grad).all() and torch.isfinite(attention.grad).all()


def fixture(root):
 root.mkdir()
 pairs=root/'source_pairs';pairs.mkdir();source_manifest=pairs/'manifest.json';source_manifest.write_text('{"fixture":"source teacher"}')
 groups={'a':'groupA','b':'groupB'}
 split=dict(train=['a'],val=['b'],source_groups=groups,source_groups_sha256=digest(groups))
 splitpath=root/'original_split.json';splitpath.write_text(json.dumps(split))
 basis,identity=identity_weights();basispath=root/'native_basis_identity_research.npz';np.savez(basispath,basis=basis,identity=identity)
 clone=root/'native_with_coefficients_research.onnx';clone.write_bytes(b'fixture graph identity only, not executable')
 selection=[dict(id='a',partition='train',group='groupA',source_sha256='a'*64),dict(id='b',partition='val',group='groupB',source_sha256='b'*64)]
 import hashlib
 header=dict(schema_version=1,kind='body-tone-native60-latents-two-stage',source_model_sha256=MODEL_SHA256,degree=100,twice_alpha=1,color_order='RGBengineering',
             source_pairs=str(pairs.resolve()),source_teacher_manifest_sha256=sha(source_manifest),source_split=str(splitpath.resolve()),source_split_sha256=sha(splitpath),
             source_group_map_sha256=digest(groups),basis_file_sha256=sha(basispath),clone_graph_sha256=sha(clone),basis_tensor_sha256=hashlib.sha256(basis.tobytes()).hexdigest(),selection=selection)
 header['signature']=digest(header);(root/'manifest.json').write_text(json.dumps(header))
 for item in selection:
  key=item['id'];artifacts={}
  for rel,shape in [(f'body_skin_unify/input/{key}.png',(512,512,3)),(f'body_skin_unify/target/{key}.png',(512,512,3)),
                    (f'conditioning/{key}.png',(512,512)),(f'masks/{key}.png',(512,512))]:
   p=pairs/rel;p.parent.mkdir(parents=True,exist_ok=True);assert cv2.imwrite(str(p),np.full(shape,128,np.uint8));artifacts[rel]=sha(p)
  sc=pairs/'commits'/(key+'.json');sc.parent.mkdir(exist_ok=True);sc.write_text(json.dumps(dict(source_group_id=item['group'],source_sha256=item['source_sha256'])))
  sample=root/'samples'/(key+'.npz');sample.parent.mkdir(exist_ok=True)
  image=np.full((256,256,3),128,np.uint8);mask=np.full((256,256),64,np.uint8)
  att=np.zeros((12,256,256),np.float32);att[0]=.7;att[1:]=.3/11
  vals=(1.,3.) if key=='a' else (999.,1001.)
  np.savez(sample,stage1_image_u8=image,stage2_image_u8=image+12,condition_u8=mask,
           coefficients_stage1=np.full(60,vals[0],np.float32),coefficients_stage2=np.full(60,vals[1],np.float32),attentions_stage1=att,attentions_stage2=att)
  record=dict(schema_version=1,status='complete',manifest_signature=header['signature'],**item,artifact=str(sample.relative_to(root)),artifact_sha256=sha(sample),
              source_commit_sha256=sha(sc),source_artifacts=artifacts,checks=dict(stage1_lut_max_abs=0,stage2_lut_max_abs=0,stored_teacher_endpoint_max_u8=0))
  commit=root/'commits'/(key+'.json');commit.parent.mkdir(exist_ok=True);commit.write_text(json.dumps(record))
 return root


def test_statistics_only_train_both_stages_not_large_heldout_values(tmp_path):
 root=fixture(tmp_path/'data');info=inspect_latents(root)
 stats=training_statistics(root,info['train'])
 np.testing.assert_allclose(stats['coefficient_mean'],2)
 np.testing.assert_allclose(stats['coefficient_std'],1)
 assert stats['train_source_ids']==['a'] and stats['samples']==2
 assert stats['attention_prior'][0]==pytest.approx(.7)
 dataset=LatentDataset(root,info['train']);assert dataset.samples==[('a',1),('a',2)]
 x,c,a,key,stage=dataset[1]
 assert x.shape==(4,256,256) and c.shape==(60,) and a.shape==(12,256,256) and key=='a' and stage==2
 torch.testing.assert_close(x[0],torch.full((256,256),140/255));torch.testing.assert_close(x[3],torch.full((256,256),64/255))


def contract_fixture(root):
 info=inspect_latents(root);stats=training_statistics(root,info['train']);model=BodyLUTStudent(base=1,coefficient_mean=stats['coefficient_mean'],coefficient_std=stats['coefficient_std'],attention_prior=stats['attention_prior'])
 contract=dict(schema_version=5,architecture=model.config(),data=info,normalization=stats,normalization_sha256=digest(stats),implementation_sha256={})
 return contract,model


@pytest.mark.parametrize('what',['latent','conditioning','source_group','source_split','basis','stats_val_leak'])
def test_frozen_contract_rejects_latent_group_basis_or_normalization_tamper(tmp_path,what):
 root=fixture(tmp_path/'data');contract,model=contract_fixture(root);verify_contract(contract)
 if what=='latent':(root/'samples/a.npz').write_bytes(b'changed')
 elif what=='conditioning':(root/'source_pairs/conditioning/a.png').write_bytes(b'changed')
 elif what=='source_group':
  p=root/'commits/a.json';r=json.loads(p.read_text());r['group']='groupB';p.write_text(json.dumps(r))
 elif what=='source_split':
  p=root/'original_split.json';r=json.loads(p.read_text());r['val']=['a'];p.write_text(json.dumps(r))
 elif what=='basis':(root/'native_basis_identity_research.npz').write_bytes(b'changed')
 else:
  contract['normalization']['train_source_ids']=['a','b'];contract['normalization_sha256']=digest(contract['normalization'])
 with pytest.raises(ValueError):verify_contract(contract)


class FakePredictor:
 def __init__(self):self.inputs=[]
 def run(self,names,feeds):
  assert names==['coefficients','attentions'];x=feeds['rgb_full'];self.inputs.append(x.copy())
  coeff=np.zeros((len(x),60),np.float32);coeff.reshape(len(x),5,12)[:,0,:]=1 if len(self.inputs)==1 else .5
  att=np.zeros((len(x),12,*x.shape[-2:]),np.float32);att[:,0]=1
  return coeff,att


def test_two_head_adapter_matches_direct_basis_and_autoregressive_second_input():
 basis,identity=identity_weights();predictor=FakePredictor();adapter=StudentLUTAdapter(predictor,basis,identity)
 native=NativeBodySkinUnify(session=adapter);source=np.full((256,256,3),128/255,np.float32);mask=np.full((256,256),64/255,np.float32)
 result=native.process(source,mask,channel_order='RGBengineering')
 assert len(predictor.inputs)==2 and not np.array_equal(predictor.inputs[0][:,:3],predictor.inputs[1][:,:3])
 np.testing.assert_array_equal(predictor.inputs[0][:,3],predictor.inputs[1][:,3])
 np.testing.assert_allclose(predictor.inputs[1][:,:3],140/255,atol=1e-7)
 c1=np.zeros((1,60),np.float32);c1.reshape(1,5,12)[:,0,:]=1
 c2=c1*.5;att=np.zeros((1,12,256,256),np.float32);att[:,0]=1
 direct=compose_two_stages(source,reconstruct_luts(c1,basis,identity),att,reconstruct_luts(c2,basis,identity),att)
 np.testing.assert_array_equal(result,direct)


def test_actual_cpu_two_head_onnx_export_six_dynamic_probes(tmp_path):
 pytest.importorskip('onnx');pytest.importorskip('onnxruntime')
 root=fixture(tmp_path/'data');contract,model=contract_fixture(root)
 with torch.no_grad():model.coefficient_head[-1].bias.fill_(.1);model.attention_head.bias.add_(torch.linspace(-.1,.1,12))
 cp=tmp_path/'best.pt';torch.save(dict(schema_version=5,architecture=model.config(),model=model.state_dict(),epoch=1,contract_sha256=digest(contract)),cp)
 out=tmp_path/'export';out.mkdir();session,path=export_student(cp,contract,out)
 report=json.loads((out/'model.onnx.export.json').read_text());assert report['schema_version']==5 and report['status']=='passed'
 assert len(report['numerical_validation']['probes'])==6
 assert max(x['max_abs'] for x in report['numerical_validation']['probes'])<=1e-4
 assert sha(out/'native_basis_identity_research.npz')==contract['data']['basis_sha256']
 assert [x.name for x in session.get_inputs()]==['rgb_full']
 assert [x.name for x in session.get_outputs()]==['coefficients','attentions']
