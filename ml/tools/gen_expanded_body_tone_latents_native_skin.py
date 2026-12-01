#!/usr/bin/env python3
"""Native302-allskin conditioning adapter v3, distinct from SDK32-label policies.

Reuses prepared RGB/body edit masks and original sourceSHA exclusions. The original
40 SDK32 validation files are reserved/legacy references ONLY, never claimed as
validationGT for this new conditioning adapter. No old files or generators change.
This smoke may compare same-ID SDK32 records; generating a new40target set requires
an explicit separate run/policy. Fullskin condition is native302 before face removal;
editmask still uses prepared302 minus whole-face contours. Root launches GPU jobs.
"""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from gen_expanded_body_tone_latents import (safe_file,validation_references,inspect_prepared,crop_condition,one_pass_labels)
from gen_body_tone_latents import sha,digest,atomic,atomic_json,atomic_npz,clone_with_coefficients
from turing_sdk.body_tone import MODEL_PATH,MODEL_SHA256
from turing_sdk.runtime import Runtime,run_dynamic,imread_rgb
from turing_sdk.models import get

CONDITION_MODEL='skin_seg_native'
CONDITION_FIXED_SIZE=(608,608)


def native_fullskin_condition(runtime,scene,runner=None):
 """All native302skin, no face subtraction/threshold/fill/ones fallback."""
 invoke=run_dynamic if runner is None else runner
 raw=np.asarray(invoke(runtime,CONDITION_MODEL,scene,max_side=None,fixed_size=CONDITION_FIXED_SIZE))
 if raw.ndim==3 and raw.shape[2]==1:raw=raw[...,0]
 if raw.shape!=scene.shape[:2] or not np.isfinite(raw).all() or raw.min()<0 or raw.max()>1:
  raise ValueError('invalid native302 fullskin probability/shape')
 return raw.astype(np.float32)


def compare_existing(root,key,source,condition,target):
 if root is None:return None
 root=Path(root).resolve();mp=root/'manifest.json';header=json.loads(mp.read_text())
 if header.get('kind')!='body-tone-native60-expanded-sourceSHA-train-old40val-refs':raise ValueError('expected prior SDK32-expanded comparison dataset')
 unsigned=dict(header);signature=unsigned.pop('signature',None)
 if digest(unsigned)!=signature:raise ValueError('prior SDK32 manifest signature changed')
 cp=root/'commits'/(key+'.json')
 if not cp.is_file():return dict(status='no_matching_comparison_record')
 record=json.loads(cp.read_text());artifact=safe_file(root,record['artifact'])
 if record.get('status')!='complete' or record['manifest_signature']!=signature or sha(artifact)!=record['artifact_sha256']:
  raise ValueError('prior SDK32 comparison record changed')
 with np.load(artifact,allow_pickle=False) as f:
  old_source=f['source_full_u8'];old_condition=f['condition_full_u8'];old_target=f['target_u8']
 if not np.array_equal(old_source,source):raise ValueError('same-ID source differs between conditioning adapters')
 return dict(status='same_source_pixels_different_conditioning_adapter',legacy_manifest_sha256=sha(mp),legacy_commit_sha256=sha(cp),
             sdk32_condition_empty=bool(not np.any(old_condition)),sdk32_condition_mean=float(old_condition.mean()/255),
             native302_condition_empty=bool(not np.any(condition)),native302_condition_mean=float(condition.mean()/255),
             condition_mae_u8=float(np.abs(condition.astype(np.float32)-old_condition).mean()),
             target_adapter_difference_mae_u8=float(np.abs(target.astype(np.float32)-old_target).mean()),
             target_adapter_difference_max_u8=int(np.abs(target.astype(np.int16)-old_target).max()))


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--inputs',type=Path,required=True)
 p.add_argument('--validation-labels','--validation-latents',dest='validation_labels',type=Path,required=True)
 p.add_argument('--comparison-latents',type=Path,help='same-ID SDK32-expanded records; no labels copied')
 p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=20)
 p.add_argument('--gpu',choices=['0','1','cpu'],default='cpu');p.add_argument('--workers',type=int,default=1)
 a=p.parse_args(argv)
 if a.limit<0 or a.workers!=1:p.error('nonnegative source-group limit and workers1 required')
 refs,holdout=validation_references(a.validation_labels)
 records,excluded,preparation=inspect_prepared(a.inputs,set(holdout['excluded_source_sha256']),a.limit)
 if not records:raise ValueError('no expandedtrain component selected')
 clone,basis,identity=clone_with_coefficients(MODEL_PATH)
 a.out=a.out.resolve();a.inputs=a.inputs.resolve()
 if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('new output directory required; v2/policy stays immutable')
 a.out.mkdir(parents=True,exist_ok=True)
 import onnx,onnxruntime as ort
 clonepath=a.out/'native_with_coefficients_research.onnx';atomic(clonepath,lambda f:onnx.save(clone,str(f)))
 atomic_npz(a.out/'native_basis_identity_research.npz',basis=basis,identity=identity)
 providers=['CPUExecutionProvider']
 if a.gpu!='cpu':
  if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('physicalCUDA_VISIBLE_DEVICES must match --gpu')
  if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('CUDA provider unavailable')
  providers=['CUDAExecutionProvider','CPUExecutionProvider']
 so=ort.SessionOptions();so.intra_op_num_threads=2;so.log_severity_level=3
 session=ort.InferenceSession(str(clonepath),so,providers=providers)
 if a.gpu!='cpu' and 'CUDAExecutionProvider' not in session.get_providers():raise RuntimeError('CUDA init failed')
 rt=Runtime(threads=2,provider=providers[0]);skin_sha=sha(get(CONDITION_MODEL).path)
 if skin_sha!=preparation['models']['skin_seg_native']:raise ValueError('prepared/native302model mismatch')
 teacher_policy=dict(version=3,conditioning_model=CONDITION_MODEL,conditioning_model_sha256=skin_sha,
   conditioning_fixed_size=list(CONDITION_FIXED_SIZE),conditioning_semantics='engineering SKIN_FULL from native302 allskin BEFORE any face exclusion; not proven original fullproducer',
   condition_crop='source scene longside512AREA -> native302fixed608 -> nativepixelcenterbilinear512',
   editmask='preparednative302 * outside_contour_filled_dilated7face24; no SKIN_FULL intersection',
   degree=100,twice_alpha=1,color_order='RGBengineering',native_model_sha256=MODEL_SHA256,
   source_preparation_manifest_sha256=preparation['preparation_manifest_sha256'])
 header=dict(schema_version=3,kind='body-tone-native60-expanded-native302condition-v3',teacher_policy=teacher_policy,teacher_policy_signature=digest(teacher_policy),
   prepared_inputs=str(a.inputs),preparation=preparation,source_model_sha256=MODEL_SHA256,
   clone_graph_sha256=sha(clonepath),basis_file_sha256=sha(a.out/'native_basis_identity_research.npz'),
   basis_tensor_sha256=hashlib.sha256(basis.tobytes()).hexdigest(),attention_dtype='float32',
   reserved_validation_sources=holdout,legacy_validation_references=refs,
   validation_role='reserved original40sourceSHA; oldSDK32 labels are legacy comparison ONLY, NOT validationGT for native302adapter',
   new_adapter_validation_status='not_generated; requires separate regenerated labels/targets in new directory using exactold40source partitions',
   comparison_latents=str(a.comparison_latents.resolve()) if a.comparison_latents else None,
   implementation_sha256={name:sha(ROOT/name) for name in ['tools/gen_expanded_body_tone_latents_native_skin.py','tools/gen_expanded_body_tone_latents.py','tools/gen_body_tone_latents.py','turing_sdk/body_tone.py','turing_sdk/runtime.py']},
   stage2_input='teacher firststage native8Utruncation, samecondition',zero_condition='measuredzero retained; neverones/no exposedskin discard',
   group_policy='canonical originalsourceSHA; all old40 aliases/components excluded fromtrain',
   purpose='local conditioning-adapter comparison, no originalGUI parity or broadmaskproducer claim',
   selection=[dict(id=r['id'],partition='train',group=r['group'],source_sha256=r['source_sha256']) for r in records])
 header['signature']=digest(header);atomic_json(a.out/'manifest.json',header)
 atomic_json(a.out/'excluded_holdout_components.json',dict(count=len(excluded),records=excluded))
 stats=[];panels=[];cache_sha=None;cache_prob=None;cache_shape=None;scenes=0;start=time.monotonic()
 for number,record in enumerate(records,1):
  key=record['id'];sourcepath=Path(record['source'])
  if record['source_sha256'] in holdout['excluded_source_sha256']:raise RuntimeError('heldout source reachedtrain')
  if sha(sourcepath)!=record['source_sha256'] or sha(record['source_record'])!=record['source_record_sha256']:raise ValueError('preparedsource changed')
  for rel,expected in record['artifacts'].items():
   if sha(safe_file(a.inputs,rel))!=expected:raise ValueError('prepared input/edit changed')
  if cache_sha!=record['source_sha256']:
   original=imread_rgb(sourcepath);h,w=original.shape[:2]
   if list(original.shape)!=record['source_shape']:raise ValueError('source dimensions changed')
   scene=cv2.resize(original,(max(1,round(w*512/max(h,w))),max(1,round(h*512/max(h,w)))),interpolation=cv2.INTER_AREA).astype(np.float32)/255
   cache_prob=native_fullskin_condition(rt,scene);cache_sha=record['source_sha256'];cache_shape=list(original.shape);scenes+=1
   del original,scene
  condition=crop_condition(cache_prob,cache_shape,record['crop_native_xywh'])
  source=cv2.cvtColor(cv2.imread(str(a.inputs/f'inputs/{key}.png')),cv2.COLOR_BGR2RGB);edit=cv2.imread(str(a.inputs/f'masks/{key}.png'),0)
  arrays,checks=one_pass_labels(session,source,condition,edit,basis,identity)
  comparison=compare_existing(a.comparison_latents,key,source,condition,arrays['target_u8'])
  artifact=a.out/'samples'/(key+'.npz');atomic_npz(artifact,**arrays)
  if sha(sourcepath)!=record['source_sha256'] or any(sha(a.inputs/r)!=s for r,s in record['artifacts'].items()):raise ValueError('source changed duringgenerate')
  commit=dict(schema_version=3,status='complete',manifest_signature=header['signature'],teacher_policy_signature=header['teacher_policy_signature'],**record,
     source_artifacts=record['artifacts'],artifact=str(artifact.relative_to(a.out)),artifact_sha256=sha(artifact),checks=checks,conditioning_adapter_comparison=comparison,
     stage_group_rule='onecomponent two native stages same sourceSHA, no stage split')
  atomic_json(a.out/'commits'/(key+'.json'),commit)
  stats.append(dict(id=key,group=record['group'],**checks,conditioning_adapter_comparison=comparison))
  if len(panels)<8:
   panels.append((key,source,arrays['target_u8'],condition,edit))
  if number%5==0 or number==len(records):print(f'{number}/{len(records)} native302condition components, sourcecalls={scenes}, empty={sum(r["conditioning_empty"] for r in stats)} [{time.monotonic()-start:.1f}s]',flush=True)
 # Pin unchanged legacyvalidation and new implementation separately.
 now_refs,now_holdout=validation_references(a.validation_labels)
 if now_refs!=refs or now_holdout!=holdout:raise ValueError('reserved legacy validation changed')
 for rel,signature in header['implementation_sha256'].items():
  if sha(ROOT/rel)!=signature:raise ValueError('newconditioning implementation changed')
 from PIL import Image,ImageDraw,ImageFont
 font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18)
 sheet=Image.new('RGB',(1280,292*len(panels)),(20,24,30))
 for j,(key,s,t,c,m) in enumerate(panels):
  for k,(img,label) in enumerate([(s,'source'),(t,'native302condition target100'),(np.repeat(c[...,None],3,2),'native302allskin condition'),(np.repeat(m[...,None],3,2),'preparededit(no face)')]):
   im=Image.fromarray(img).resize((320,256),Image.Resampling.LANCZOS);sheet.paste(im,(320*k,j*292+36));ImageDraw.Draw(sheet).text((320*k+6,j*292+6),label,font=font,fill=(244,247,250))
 sheet.save(a.out/'native302_conditioning_contact8.jpg',quality=94)
 atomic_json(a.out/'generation_summary.json',dict(schema_version=3,status='complete',train_components=len(stats),train_canonical_sources=len({r['group'] for r in stats}),
   reserved_legacy_validation_sources=len(refs),new_adapter_validation_targets=0,empty_condition_components=sum(r['conditioning_empty'] for r in stats),
   source_conditioning_calls=scenes,max_lut_abs=max(max(r['stage1_lut_max_abs'],r['stage2_lut_max_abs']) for r in stats),elapsed_seconds=time.monotonic()-start,rows=stats))
 print('New native302-conditioning adapter comparison complete; no new-policyvalidationGT generated.',a.out,flush=True)


if __name__=='__main__':main()
