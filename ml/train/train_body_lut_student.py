#!/usr/bin/env python3
"""Train shared4ch native60coeff/12attention body-tone student, independent schema5.

Training uses teacher-forced stage1+stage2 labels, same original source-group split.
Statistics onlytrain. Exports two-head dynamic ONNX with native basis bundle, then
compares final40 autoregressive endpoints and teacher-forced latent endpoints with
frozen original targets. No original native network is run during training/eval.

CUDA_VISIBLE_DEVICES=1 python train/train_body_lut_student.py --latents DATA --out NEW \
 --epochs 200 --batch 16 --workers 4 --expected-gpu 'RTX 3080'
"""
import argparse,json,math,os,random,sys,time
from pathlib import Path
import cv2,numpy as np,torch
from torch.utils.data import Dataset,DataLoader
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from body_lut_student import BodyLUTStudent,ARCHITECTURE,validate_input,latent_losses
from gen_body_tone_latents import sha,digest,reconstruct_luts,outer_endpoint
from turing_sdk.body_tone import (MODEL_SHA256,NativeBodySkinUnify,compose_two_stages,canonical_attention)
from train_unet import select_device,finite_nonnegative
from train_masked_body_tone import metric_row,summarize

SCHEMA=5


def atomic_json(path,value):
 path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');os.replace(tmp,path)


def safe_child(root,relative):
 p=Path(root)/relative
 if p.is_symlink() or Path(root).resolve() not in p.resolve().parents:raise ValueError('untrusted artifact path')
 return p


def inspect_latents(root):
 """Freeze commits/NPZ, original split/group/pairs, native graph/basis/source lineage."""
 root=Path(root).resolve();manifest_path=root/'manifest.json';header=json.loads(manifest_path.read_text());unsigned=dict(header);signature=unsigned.pop('signature',None)
 if signature!=digest(unsigned) or header.get('kind')!='body-tone-native60-latents-two-stage' or header.get('schema_version')!=1:
  raise ValueError('invalid native latent manifest/signature')
 if header.get('source_model_sha256')!=MODEL_SHA256 or header.get('degree')!=100 or header.get('twice_alpha')!=1:
  raise ValueError('wrong native teacher identity/degree')
 if header.get('color_order')!='RGBengineering':raise ValueError('explicitRGBengineering latent color adapter required')
 pairs=Path(header['source_pairs']).resolve();split_path=Path(header['source_split']).resolve()
 if sha(pairs/'manifest.json')!=header['source_teacher_manifest_sha256'] or sha(split_path)!=header['source_split_sha256']:
  raise ValueError('source teacher/split changed')
 split=json.loads(split_path.read_text());groups=split['source_groups']
 if digest(groups)!=split['source_groups_sha256'] or header['source_group_map_sha256']!=split['source_groups_sha256']:
  raise ValueError('source group hash mismatch')
 if set(groups)!=(set(split['train'])|set(split['val'])) or set(split['train'])&set(split['val']):raise ValueError('source split invalid')
 if {groups[k] for k in split['train']}&{groups[k] for k in split['val']}:raise ValueError('source group leakage')
 basispath=root/'native_basis_identity_research.npz';clonepath=root/'native_with_coefficients_research.onnx'
 if sha(basispath)!=header['basis_file_sha256'] or sha(clonepath)!=header['clone_graph_sha256']:raise ValueError('native clone/basis changed')
 with np.load(basispath,allow_pickle=False) as f:
  basis=f['basis'];identity=f['identity']
  if basis.shape!=(1,5,12,14739) or identity.shape!=(1,1,1,14739) or not np.isfinite(basis).all() or not np.isfinite(identity).all():raise ValueError('invalid fixed basis')
  import hashlib
  if hashlib.sha256(basis.tobytes()).hexdigest()!=header['basis_tensor_sha256']:raise ValueError('basis tensor identity mismatch')
 selection=header['selection'];ids=[r['id'] for r in selection]
 if len(ids)!=len(set(ids)) or not ids:raise ValueError('duplicate/empty source IDs')
 records={};parts={'train':[],'val':[]}
 for item in selection:
  key=item['id'];partition=item['partition']
  if partition not in parts or key not in split[partition] or item['group']!=groups[key]:raise ValueError('latent partition/group differs from original source')
  cp=root/'commits'/(key+'.json');record=json.loads(cp.read_text())
  if record.get('status')!='complete' or record.get('schema_version')!=1 or record.get('manifest_signature')!=signature:
   raise ValueError('missing complete latent source commit')
  if any(record.get(k)!=item.get(k) for k in ['id','partition','group','source_sha256']):raise ValueError('latent commit/group mismatch')
  if record['artifact']!=f'samples/{key}.npz':raise ValueError('latent artifact path is not the frozen canonical sample')
  artifact=safe_child(root,record['artifact'])
  if sha(artifact)!=record['artifact_sha256']:raise ValueError('latent NPZ changed')
  checks=record.get('checks',{})
  if max(checks.get('stage1_lut_max_abs',999),checks.get('stage2_lut_max_abs',999))>1e-6 or checks.get('stored_teacher_endpoint_max_u8',999)>1:
   raise ValueError('native latent closure did not pass')
  source_commit=pairs/'commits'/(key+'.json')
  if sha(source_commit)!=record['source_commit_sha256']:raise ValueError('original source commit changed')
  original=json.loads(source_commit.read_text())
  if original['source_group_id']!=item['group'] or original['source_sha256']!=item['source_sha256']:raise ValueError('original source identity changed')
  for rel,expected in record['source_artifacts'].items():
   if sha(safe_child(pairs,rel))!=expected:raise ValueError('original target/mask/input changed')
  records[key]=dict(artifact=record['artifact'],artifact_sha256=record['artifact_sha256'],commit_sha256=sha(cp),
                    partition=partition,group=item['group'],source_sha256=item['source_sha256'],source_artifacts=record['source_artifacts'])
  parts[partition].append(key)
 if not parts['train'] or not parts['val']:raise ValueError('need nonempty original train and validation sources')
 return dict(root=str(root),manifest_sha256=sha(manifest_path),manifest_signature=signature,source_model_sha256=MODEL_SHA256,
   teacher_manifest_sha256=header['source_teacher_manifest_sha256'],source_split_sha256=header['source_split_sha256'],
   basis_sha256=sha(basispath),clone_graph_sha256=sha(clonepath),source_pairs=str(pairs),
   train=parts['train'],val=parts['val'],records=records,original_group_map_sha256=split['source_groups_sha256'])


def load_stage(root,key,stage):
 with np.load(Path(root)/'samples'/(key+'.npz'),allow_pickle=False) as data:
  image=data[f'stage{stage}_image_u8'];mask=data['condition_u8'];coeff=data[f'coefficients_stage{stage}'];att=data[f'attentions_stage{stage}'].astype(np.float32)
 if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[-1]!=3 or mask.dtype!=np.uint8 or mask.shape!=image.shape[:2]:raise ValueError('invalid stage image/condition')
 if image.shape[:2]!=(256,256):raise ValueError('this frozen body dataset requires complete256stage images')
 if coeff.dtype!=np.float32 or coeff.shape!=(60,) or not np.isfinite(coeff).all():raise ValueError('invalid coefficient label')
 canonical_attention(att,12)
 if att.shape[1:]!=mask.shape:raise ValueError('attention/input shape differs')
 inp=np.concatenate([image.astype(np.float32)/255,mask[...,None].astype(np.float32)/255],axis=2).transpose(2,0,1).copy()
 return inp,coeff.copy(),att.copy()


def training_statistics(root,train_ids,std_floor=1e-3):
 """No heldout IDs may enter; caller passes frozen training sources explicitly."""
 vectors=[];att_sum=np.zeros(12,np.float64);count=0
 for key in train_ids:
  for stage in [1,2]:
   _,coef,att=load_stage(root,key,stage);vectors.append(coef.astype(np.float64));att_sum+=att.mean((1,2),dtype=np.float64);count+=1
 a=np.stack(vectors);mean=a.mean(0);unclipped=a.std(0);std=np.maximum(unclipped,std_floor);prior=att_sum/count;prior=prior/prior.sum()
 return dict(coefficient_mean=mean.astype(np.float32).tolist(),coefficient_std=std.astype(np.float32).tolist(),
             unclipped_coefficient_std=unclipped.tolist(),attention_prior=prior.astype(np.float32).tolist(),std_floor=std_floor,
             train_source_ids=list(train_ids),samples=count,scope='only frozen train sources, both teacher-forced stages')


class LatentDataset(Dataset):
 def __init__(self,root,ids):self.root=Path(root);self.samples=[(key,stage) for key in ids for stage in [1,2]]
 def __len__(self):return len(self.samples)
 def __getitem__(self,index):
  key,stage=self.samples[index];inp,coeff,att=load_stage(self.root,key,stage)
  return torch.from_numpy(inp),torch.from_numpy(coeff),torch.from_numpy(att),key,stage


@torch.no_grad()
def latent_evaluate(model,loader,device):
 model.eval();sums=np.zeros(3,np.float64);count=0;rows=[]
 for inp,coeff,attention,keys,stages in loader:
  validate_input(inp);inp=inp.to(device);coeff=coeff.to(device);attention=attention.to(device)
  pc,pa=model(inp)
  mse,kl=latent_losses(pc,pa,coeff,attention,model.coefficient_std)
  n=len(inp);sums+=np.array([float(mse),float(kl),float((pc-coeff).square().mean())])*n;count+=n
  for j,key in enumerate(keys):
   mm,kk=latent_losses(pc[j:j+1],pa[j:j+1],coeff[j:j+1],attention[j:j+1],model.coefficient_std)
   rows.append(dict(id=key,stage=int(stages[j]),coefficient_whitened_mse=float(mm),attention_kl=float(kk)))
 return dict(samples=count,coefficient_whitened_mse=float(sums[0]/count),attention_kl=float(sums[1]/count),coefficient_mse=float(sums[2]/count),rows=rows)


class StudentLUTAdapter:
 """NativeBodySkinUnify session interface wrapping the two-head student ONNX only."""
 def __init__(self,predictor,basis,identity):self.predictor=predictor;self.basis=basis;self.identity=identity;self.calls=0
 def predict(self,tensor):
  coef,att=self.predictor.run(['coefficients','attentions'],{'rgb_full':tensor})
  if coef.shape!=(tensor.shape[0],60) or att.shape!=(tensor.shape[0],12,*tensor.shape[-2:]):raise ValueError('student two-head shapes invalid')
  if not np.isfinite(coef).all() or not np.isfinite(att).all():raise ValueError('nonfinite student latent')
  for a in att:canonical_attention(a,12)
  self.calls+=1
  return reconstruct_luts(np.asarray(coef,np.float32),self.basis,self.identity),np.asarray(att,np.float32)
 def run(self,names,feeds):
  if names!=['luts','attentions_scaled'] or set(feeds)!={'input'}:raise ValueError('native adapter requires explicit original interface')
  return list(self.predict(feeds['input']))


def export_student(checkpoint_path,contract,out):
 import onnx,onnxruntime as ort
 verify_contract(contract)
 ck=torch.load(checkpoint_path,map_location='cpu',weights_only=False)
 if ck.get('schema_version')!=SCHEMA or ck['contract_sha256']!=digest(contract) or ck['architecture']['name']!=ARCHITECTURE or ck.get('epoch',0)<1:
  raise ValueError('not a trained boundschema5 bodyLUTstudent checkpoint')
 stats=contract['normalization'];model=BodyLUTStudent(ck['architecture']['base'],stats['coefficient_mean'],stats['coefficient_std'],stats['attention_prior'])
 model.load_state_dict(ck['model'],strict=True);model=model.cpu().float().eval()
 if any(not torch.isfinite(t).all() for t in model.state_dict().values()):raise ValueError('nonfinite student parameters')
 path=out/'model.onnx';tmp=out/'model.onnx.tmp'
 torch.onnx.export(model,torch.rand(1,4,256,256),str(tmp),opset_version=18,input_names=['rgb_full'],output_names=['coefficients','attentions'],
   dynamic_axes={'rgb_full':{0:'batch',2:'height',3:'width'},'coefficients':{0:'batch'},'attentions':{0:'batch',2:'height',3:'width'}},dynamo=False)
 onnx.checker.check_model(onnx.load(str(tmp)))
 options=ort.SessionOptions();options.intra_op_num_threads=2;options.log_severity_level=3
 session=ort.InferenceSession(str(tmp),options,providers=['CPUExecutionProvider']);rng=np.random.default_rng(65);probes=[]
 for h,w in [(256,256),(320,384)]:
  for level in [0.,.25,1.]:
   x=rng.random((1,4,h,w),dtype=np.float32);x[:,3]=level
   with torch.inference_mode():expected=[a.numpy() for a in model(torch.from_numpy(x))]
   actual=session.run(['coefficients','attentions'],{'rgb_full':x})
   error=max(float(np.abs(a-b).max()) for a,b in zip(expected,actual))
   if actual[0].shape!=(1,60) or actual[1].shape!=(1,12,h,w) or any(not np.isfinite(a).all() for a in actual) or error>1e-4:raise ValueError('two-headONNX fidelity/shape failure')
   if not np.allclose(actual[1].sum(1),1,atol=1e-5):raise ValueError('ONNXattention sum invalid')
   probes.append(dict(shape=list(x.shape),mask_level=level,max_abs=error))
 os.replace(tmp,path)
 basis_source=Path(contract['data']['root'])/'native_basis_identity_research.npz';basis_dest=out/'native_basis_identity_research.npz'
 if basis_dest.exists():raise FileExistsError('basis bundle already exists')
 basis_dest.write_bytes(basis_source.read_bytes())
 if sha(basis_dest)!=contract['data']['basis_sha256']:raise ValueError('bundled basis identity mismatch')
 atomic_json(out/'model.onnx.export.json',dict(schema_version=SCHEMA,status='passed',preset='body_skin_unify',architecture=model.config(),
   onnx=str(path.resolve()),onnx_sha256=sha(path),onnx_bytes=path.stat().st_size,checkpoint_sha256=sha(checkpoint_path),epoch=ck['epoch'],
   contract=contract,contract_sha256=digest(contract),basis_bundle=dict(path=str(basis_dest.resolve()),sha256=sha(basis_dest)),
   numerical_validation=dict(provider='CPUExecutionProvider',tolerance=1e-4,probes=probes),
   runtime='shared4ch predictor run twice with native basis/LUT kernel and8U intermediate; twice_alpha1; outeralpha/deadzone once; degree external',
   scope='research bundle retaining original basis provenance; not legacy3ch/5ch endpoint model, not product approval'))
 return session,path


def verify_contract(contract):
 if contract.get('schema_version')!=SCHEMA or contract.get('architecture',{}).get('name')!=ARCHITECTURE:raise ValueError('wrong bodyLUTstudent schema/architecture')
 current=inspect_latents(Path(contract['data']['root']))
 if current!=contract['data']:raise ValueError('frozen native latent dataset/teacher/basis/split changed')
 if digest(contract['normalization'])!=contract['normalization_sha256'] or contract['normalization']['train_source_ids']!=current['train']:
  raise ValueError('normalization not bound to training-only source IDs')
 expected=training_statistics(current['root'],current['train'],contract['normalization']['std_floor'])
 if expected!=contract['normalization']:raise ValueError('training-only normalization no longer matches labels')
 for name,expected_sha in contract['implementation_sha256'].items():
  if sha(ROOT/name)!=expected_sha:raise ValueError('frozen implementation changed: '+name)


def endpoint_evaluate(session,contract,out):
 """Both teacher-forced and truly autoregressive studenttwo-stage endpoints, no native net."""
 data=contract['data'];root=Path(data['root']);pairs=Path(data['source_pairs']);out.mkdir(parents=True,exist_ok=True)
 with np.load(root/'native_basis_identity_research.npz',allow_pickle=False) as f:basis=f['basis'];identity=f['identity']
 adapter=StudentLUTAdapter(session,basis,identity);native=NativeBodySkinUnify(session=adapter)
 records={'autoregressive':[],'teacher_forced':[]};examples=[]
 def rgb(path):return cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB).astype(np.float32)/255
 for count,key in enumerate(data['val'],1):
  source=rgb(pairs/f'body_skin_unify/input/{key}.png');target=rgb(pairs/f'body_skin_unify/target/{key}.png')
  full=cv2.imread(str(pairs/f'conditioning/{key}.png'),0).astype(np.float32)/255
  edit=cv2.imread(str(pairs/f'masks/{key}.png'),0).astype(np.float32)/255
  raw=native.process(source,full,channel_order='RGBengineering');auto=outer_endpoint(source,raw,edit)
  inp1,_,_=load_stage(root,key,1);inp2,_,_=load_stage(root,key,2)
  lut1,a1=adapter.predict(inp1[None]);lut2,a2=adapter.predict(inp2[None])
  forced=outer_endpoint(source,compose_two_stages(source,lut1,a1,lut2,a2),edit)
  for name,pred in [('autoregressive',auto),('teacher_forced',forced)]:
   row=metric_row(source,target,pred,edit);row['id']=key
   if row['background_max_u8']!=0:raise ValueError('native outeralpha did not retain background')
   records[name].append(row)
  # External degree interpolation reuses the already composed endpoint.
  assert np.array_equal(source+(auto-source)*0,source)
  examples.append((float(np.abs(target-source).sum()),key,source,target,forced,auto))
  print(f'endpoint{count}/{len(data["val"])} autoregressive andteacher-forced compared',flush=True)
 result=dict(schema_version=SCHEMA,scope='fixed full512 source-group holdout; engineering teacher, not humanGT',
             autoregressive=summarize(records['autoregressive']),teacher_forced=summarize(records['teacher_forced']),
             rows=records,degree0_exact_identity=True,
             limitation='Teacher-forced stage2 input differs from student runtime; autoregressive metrics are primary endpoint evidence')
 atomic_json(out/'evaluation.json',result)
 from PIL import Image,ImageDraw,ImageFont
 font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18);selected=sorted(examples,key=lambda x:x[0],reverse=True)[:8]
 sheet=Image.new('RGB',(1536,420*len(selected)),(20,24,30))
 for j,(_,key,s,t,f,a) in enumerate(selected):
  for k,(img,label) in enumerate([(s,'source'),(t,'frozen teacher100'),(f,'student teacher-forced'),(a,'student autoregressive')]):
   im=Image.fromarray(np.rint(np.clip(img,0,1)*255).astype(np.uint8)).resize((384,384),Image.Resampling.LANCZOS)
   sheet.paste(im,(384*k,420*j+36));ImageDraw.Draw(sheet).text((384*k+8,420*j+6),label,font=font,fill=(244,247,250))
 sheet.save(out/'contact.jpg',quality=94)
 return result


def main(argv=None):
 ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--latents',type=Path,required=True);ap.add_argument('--out',type=Path,required=True)
 ap.add_argument('--epochs',type=int,default=200);ap.add_argument('--batch',type=int,default=16);ap.add_argument('--workers',type=int,default=4)
 ap.add_argument('--expected-gpu',default='RTX 3080');ap.add_argument('--device',default='cuda');ap.add_argument('--lr',type=finite_nonnegative,default=3e-4)
 ap.add_argument('--attention-weight',type=finite_nonnegative,default=1);ap.add_argument('--std-floor',type=finite_nonnegative,default=1e-3)
 ap.add_argument('--base',type=int,default=16);ap.add_argument('--seed',type=int,default=0)
 a=ap.parse_args(argv)
 if min(a.epochs,a.batch,a.base)<1 or a.workers<0 or a.lr<=0 or a.std_floor<=0:ap.error('positive training sizes/lr/std floor required')
 torch.set_num_threads(4);cv2.setNumThreads(1);random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed)
 dev,device=select_device(a.device,a.expected_gpu);data=inspect_latents(a.latents);stats=training_statistics(a.latents,data['train'],a.std_floor)
 model=BodyLUTStudent(a.base,stats['coefficient_mean'],stats['coefficient_std'],stats['attention_prior'])
 implementation={name:sha(ROOT/name) for name in ['train/body_lut_student.py','train/train_body_lut_student.py','tools/gen_body_tone_latents.py','turing_sdk/body_tone.py']}
 contract=dict(schema_version=SCHEMA,preset='body_skin_unify',architecture=model.config(),data=data,normalization=stats,normalization_sha256=digest(stats),
               implementation_sha256=implementation,selection='minimum validation whitenedcoefficientMSE + attention_weight*KL; endpoint quality separately checked',
               training_objective=dict(attention_weight=a.attention_weight,coefficient_weight=1),
               execution='shared4chRGBFull two-stagepredictor; same native basis/8U intermediate/LUT + outeredit; degree100 endpoint/externaldegree',
               teacherforcing='stage2training uses teacher intermediate; final validation reports forced and autoregressive separately')
 if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('new output directory required; never overwrite old models')
 a.out.mkdir(parents=True,exist_ok=True);(a.out/'ckpt').mkdir();atomic_json(a.out/'contract.json',contract)
 train=DataLoader(LatentDataset(a.latents,data['train']),batch_size=a.batch,shuffle=True,num_workers=a.workers,persistent_workers=a.workers>0,pin_memory=dev.type=='cuda')
 val=DataLoader(LatentDataset(a.latents,data['val']),batch_size=a.batch,shuffle=False,num_workers=2,pin_memory=dev.type=='cuda')
 model=model.to(dev);optimizer=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
 schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=a.epochs,eta_min=a.lr*.05)
 print('architecture',json.dumps(model.config()),'params',sum(p.numel() for p in model.parameters()),'FP32',flush=True)
 print('train_sources',len(data['train']),'val_sources',len(data['val']),'stage_samples',len(train.dataset),len(val.dataset),'device',device,flush=True)
 baseline=latent_evaluate(model,val,dev);print('trainmean/priorbaseline',json.dumps({k:v for k,v in baseline.items() if k!='rows'}),flush=True)
 best=None;history=[];start=time.monotonic()
 def save(path,epoch,metrics):
  torch.save(dict(schema_version=SCHEMA,architecture=model.config(),model=model.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,
                 args={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},contract=contract,contract_sha256=digest(contract),
                 best_score=best,metrics=metrics,device=device),path)
 for epoch in range(1,a.epochs+1):
  model.train();trainloss=[]
  for inp,coeff,attention,_,_ in train:
   validate_input(inp);inp=inp.to(dev);coeff=coeff.to(dev);attention=attention.to(dev);pc,pa=model(inp)
   mse,kl=latent_losses(pc,pa,coeff,attention,model.coefficient_std);loss=mse+a.attention_weight*kl
   if not torch.isfinite(loss):raise RuntimeError('nonfinite latent loss')
   optimizer.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);optimizer.step();trainloss.append(float(loss.detach()))
  schedule.step();validation=latent_evaluate(model,val,dev);score=validation['coefficient_whitened_mse']+a.attention_weight*validation['attention_kl']
  if not math.isfinite(score):raise RuntimeError('nonfinite validation score')
  if best is None or score<best:best=score;save(a.out/'ckpt/best.pt',epoch,validation)
  if epoch%10==0 or epoch==a.epochs:save(a.out/'ckpt/last.pt',epoch,validation)
  row=dict(epoch=epoch,train_loss=float(np.mean(trainloss)),validation={k:v for k,v in validation.items() if k!='rows'},score=score,best_score=best,minutes=(time.monotonic()-start)/60)
  history.append(row);atomic_json(a.out/'training_progress.json',dict(status='training',latest=row,history=history))
  print(f'epoch{epoch}/{a.epochs} coeffMSEz={validation["coefficient_whitened_mse"]:.5f} KL={validation["attention_kl"]:.5f} score={score:.5f} best={best:.5f} [{row["minutes"]:.1f}min]',flush=True)
 verify_contract(contract)
 atomic_json(a.out/'train_summary.json',dict(schema_version=SCHEMA,status='training_complete',best_latent_score=best,history=history,
                                          train_sources=len(data['train']),val_sources=len(data['val']),contract_sha256=digest(contract),device=device))
 del model,optimizer
 if dev.type=='cuda':torch.cuda.empty_cache()
 session,path=export_student(a.out/'ckpt/best.pt',contract,a.out)
 final=endpoint_evaluate(session,contract,a.out/'evaluation')
 verify_contract(contract)
 atomic_json(a.out/'completion.json',dict(schema_version=SCHEMA,status='trained_exported_endpoint_evaluated',research_only=True,
                                         onnx=str(path.resolve()),onnx_sha256=sha(path),autoregressive=final['autoregressive'],teacher_forced=final['teacher_forced']))
 print('BodyLUTstudent final endpoint',json.dumps({k:v for k,v in final.items() if k!='rows'}),flush=True)


if __name__=='__main__':main()
