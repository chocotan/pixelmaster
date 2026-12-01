#!/usr/bin/env python3
"""Generate expanded body-tone targets+two-stage latent labels in ONE predictor pass.

Prepared exposed302/no-face components keep their own mask policy, distinct from
old229 teacher records. Original40 heldout sourceSHA excludes ALL aliases/components
from expanded training; old validation labels remain immutable external references.
SKIN_FULL comes from each original scene once, remapped to each native crop. A zero
SKIN_FULL result is an actual condition input: retained/recorded, never replaced by
ones or used to discard302-detected arms/legs. No native DLL execution.

Root launches via DSH. --limit counts unique eligible originalsourceSHA groups,
including all their components; --limit0 means all. workers1, attentionfloat32.
"""
import argparse,hashlib,json,os,sys,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from gen_body_tone_latents import (sha,digest,atomic,atomic_json,atomic_npz,clone_with_coefficients,checked_stage,outer_endpoint)
from turing_sdk.body_tone import MODEL_PATH,MODEL_SHA256,native_resize_shape,apply_lut_attention,output_u8,compose_two_stages
from turing_sdk.runtime import Runtime,run_dynamic,imread_rgb
from turing_sdk.models import get


def safe_file(root,relative):
 p=Path(root)/relative
 if p.is_symlink() or Path(root).resolve() not in p.resolve().parents or not p.is_file():raise ValueError('invalid referenced artifact path')
 return p


def validation_references(old_root,expected_count=40):
 old_root=Path(old_root).resolve();mp=old_root/'manifest.json';header=json.loads(mp.read_text());unsigned=dict(header);signature=unsigned.pop('signature',None)
 if header.get('kind')!='body-tone-native60-latents-two-stage' or digest(unsigned)!=signature or header['source_model_sha256']!=MODEL_SHA256:
  raise ValueError('invalid original validation latent manifest')
 split_path=Path(header['source_split']);split=json.loads(split_path.read_text())
 if sha(split_path)!=header['source_split_sha256']:raise ValueError('original validation split changed')
 pairs=Path(header['source_pairs']);teacher_path=pairs/'manifest.json'
 if sha(teacher_path)!=header['source_teacher_manifest_sha256']:raise ValueError('original validation teacher changed')
 val=split['val'];selection={r['id']:r for r in header['selection']}
 if expected_count is not None and len(val)!=expected_count:raise ValueError('original validation source count differs')
 if set(split['train'])&set(val) or {split['source_groups'][k] for k in split['train']}&{split['source_groups'][k] for k in val}:
  raise ValueError('original source group split leaks')
 references=[]
 for key in val:
  item=selection.get(key)
  if item is None or item['partition']!='val':raise ValueError('old validation label missing')
  cp=old_root/'commits'/(key+'.json');record=json.loads(cp.read_text())
  if record.get('status')!='complete' or record['manifest_signature']!=signature or record['partition']!='val' or record['source_sha256']!=item['source_sha256']:
   raise ValueError('old validation latent commit changed')
  artifact=safe_file(old_root,record['artifact'])
  if sha(artifact)!=record['artifact_sha256']:raise ValueError('old validation NPZ changed')
  source_commit=pairs/'commits'/(key+'.json')
  if sha(source_commit)!=record['source_commit_sha256']:raise ValueError('old validation sourcecommit changed')
  for rel,expected in record['source_artifacts'].items():
   if sha(safe_file(pairs,rel))!=expected:raise ValueError('old validation RGB/target/mask changed')
  references.append(dict(id=key,partition='val',group=record['source_sha256'],source_sha256=record['source_sha256'],
      original_source_group_id=record['group'],latent_root=str(old_root),manifest_sha256=sha(mp),manifest_signature=signature,
      commit_path=str(cp),commit_sha256=sha(cp),artifact_path=str(artifact),artifact_sha256=record['artifact_sha256'],
      source_pairs=str(pairs),source_artifacts=record['source_artifacts']))
 return references,dict(root=str(old_root),manifest_sha256=sha(mp),source_split_sha256=sha(split_path),
                         teacher_manifest_sha256=sha(teacher_path),source_model_sha256=MODEL_SHA256,
                         excluded_source_sha256=sorted({r['source_sha256'] for r in references}))


def inspect_prepared(inputs,heldout_sha,limit=0):
 """Validate preparation commits and select canonical sourceSHA groups, not aliases."""
 inputs=Path(inputs).resolve();manifest=json.loads((inputs/'preparation_manifest.json').read_text());summary=json.loads((inputs/'preparation_summary.json').read_text())
 if summary.get('status')!='complete' or summary.get('errors') or not summary.get('all_face_excluded'):
  raise ValueError('prepared body inputs not complete/face excluded')
 criteria=manifest.get('criteria',{})
 if criteria.get('face_external_contours_filled') is not True or criteria.get('full32')!='QA_only_not_multiplied':
  raise ValueError('wrong exposed-body302/filledface mask policy')
 registered={r['source_group_id']:r for r in manifest['sources']};allrecords=[]
 for alias,expected_group_sha in sorted(summary['groups_sha256'].items()):
  gp=inputs/'groups'/(alias+'.json')
  if sha(gp)!=expected_group_sha:raise ValueError('prepared group commit changed')
  group=json.loads(gp.read_text());source=registered.get(alias)
  if source is None or group['source_sha256']!=source['sha256'] or group['source']!=source['path'] or group['source_group_id']!=alias:
   raise ValueError('source alias/group provenance mismatch')
  for recitem in group['records']:
   rp=safe_file(inputs,recitem['path'])
   if sha(rp)!=recitem['sha256']:raise ValueError('prepared component record changed')
   record=json.loads(rp.read_text());key=record['id']
   if key!=recitem['id'] or record['source_sha256']!=source['sha256'] or record['source_group_id']!=alias or record['source']!=source['path']:
    raise ValueError('component source identity mismatch')
   if record.get('status')!='input_and_mask_only_no_teacher_target' or record.get('output_face_overlap_nonzero_pixels')!=0 or not record['mask'].startswith('native302 * outside_contour_filled'):
    raise ValueError('component does not satisfy prepared no-face policy')
   if not {f'inputs/{key}.png',f'masks/{key}.png'}.issubset(record.get('artifacts',{})):
    raise ValueError('prepared component lacks canonical input/edit artifacts')
   allrecords.append(dict(id=key,group=record['source_sha256'],source_sha256=record['source_sha256'],source=record['source'],
      original_alias=alias,source_record=str(rp),source_record_sha256=sha(rp),source_group_commit_sha256=expected_group_sha,
      crop_native_xywh=record['crop_native_xywh'],source_shape=record['source_shape'],mask_policy=record['mask'],
      artifacts=record['artifacts'],partition='excluded_holdout' if record['source_sha256'] in heldout_sha else 'train'))
 if len(allrecords)!=summary['inputs'] or len({r['id'] for r in allrecords})!=len(allrecords):raise ValueError('prepared record count/ID mismatch')
 excluded=[r for r in allrecords if r['partition']=='excluded_holdout']
 eligible=[r for r in allrecords if r['partition']=='train'];groups=sorted({r['source_sha256'] for r in eligible})
 selected_groups=set(groups[:limit] if limit else groups)
 selected=sorted([r for r in eligible if r['source_sha256'] in selected_groups],key=lambda r:(r['source_sha256'],r['id']))
 if {r['source_sha256'] for r in selected}&set(heldout_sha):raise RuntimeError('heldout sourceSHA entered expanded train')
 return selected,excluded,dict(preparation_manifest_sha256=sha(inputs/'preparation_manifest.json'),
   preparation_summary_sha256=sha(inputs/'preparation_summary.json'),prepared_inputs=summary['inputs'],
   prepared_alias_groups=summary['source_groups_with_inputs'],eligible_components=len(eligible),eligible_canonical_groups=len(groups),
   selected_components=len(selected),selected_canonical_groups=len(selected_groups),excluded_components=len(excluded),
   criteria=criteria,models=manifest['models'])


def crop_condition(probability,source_shape,crop,size=512):
 """Match source-native pixel centers used by prepared crop, bilinear scene lookup."""
 h,w=source_shape[:2];x,y,cw,ch=crop
 p=np.asarray(probability,np.float32)
 if p.ndim!=2 or not np.isfinite(p).all() or p.min()<0 or p.max()>1 or min(cw,ch)<=0 or x<0 or y<0 or x+cw>w or y+ch>h:
  raise ValueError('condition/source/crop geometry invalid')
 xx=(x+(np.arange(size,dtype=np.float32)+.5)*cw/size)*p.shape[1]/w-.5
 yy=(y+(np.arange(size,dtype=np.float32)+.5)*ch/size)*p.shape[0]/h-.5
 mx,my=np.meshgrid(xx,yy)
 return np.rint(np.clip(cv2.remap(p,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE),0,1)*255).astype(np.uint8)


def one_pass_labels(session,source_u8,condition_u8,edit_u8,basis,identity):
 """Two native forwards total, yielding labels AND target; permits measured zero condition."""
 if source_u8.shape!=(512,512,3) or source_u8.dtype!=np.uint8 or condition_u8.shape!=(512,512) or condition_u8.dtype!=np.uint8 or edit_u8.shape!=(512,512) or edit_u8.dtype!=np.uint8:
  raise ValueError('prepared512 RGB/condition/edit uint8 required')
 if not np.any(edit_u8):raise ValueError('prepared editmask is empty')
 nh,nw=native_resize_shape(512,512)
 small=cv2.resize(source_u8,(nw,nh),interpolation=cv2.INTER_LINEAR);condition=cv2.resize(condition_u8,(nw,nh),interpolation=cv2.INTER_LINEAR)
 stage1=checked_stage(session,small,condition,basis,identity)
 intermediate=output_u8(apply_lut_attention(small.astype(np.float32)/255,stage1['luts'],stage1['attention']))
 stage2=checked_stage(session,intermediate,condition,basis,identity)
 source=source_u8.astype(np.float32)/255;edit=edit_u8.astype(np.float32)/255
 raw=compose_two_stages(source,stage1['luts'],stage1['attention'],stage2['luts'],stage2['attention'])
 reconstructed=compose_two_stages(source,stage1['reconstructed'],stage1['attention'],stage2['reconstructed'],stage2['attention'])
 target=np.rint(np.clip(outer_endpoint(source,raw,edit),0,1)*255).astype(np.uint8)
 rec_target=np.rint(np.clip(outer_endpoint(source,reconstructed,edit),0,1)*255).astype(np.uint8)
 raw_delta=int(np.abs(np.rint(raw*255).astype(np.int16)-np.rint(reconstructed*255).astype(np.int16)).max())
 target_delta=int(np.abs(target.astype(np.int16)-rec_target.astype(np.int16)).max())
 if raw_delta>1 or target_delta>1:raise ValueError('new source latent/endpoint reconstruction did not close')
 if not np.array_equal(target[edit_u8==0],source_u8[edit_u8==0]):raise ValueError('new target modified outside editmask')
 arrays=dict(stage1_image_u8=small,stage2_image_u8=intermediate,condition_u8=condition,
   coefficients_stage1=stage1['coefficients'],coefficients_stage2=stage2['coefficients'],
   attentions_stage1=stage1['attention'][0].astype(np.float32),attentions_stage2=stage2['attention'][0].astype(np.float32),
   raw_result_u8=np.rint(raw*255).astype(np.uint8),target_u8=target,
   source_full_u8=source_u8,condition_full_u8=condition_u8,edit_full_u8=edit_u8)
 checks=dict(stage1_lut_max_abs=stage1['max_lut_abs'],stage2_lut_max_abs=stage2['max_lut_abs'],
   raw_reconstruction_max_u8=raw_delta,endpoint_reconstruction_max_u8=target_delta,
   target_background_exact=True,conditioning_empty=bool(not np.any(condition)),
   conditioning_full_empty=bool(not np.any(condition_u8)),condition_nonzero_fraction=float((condition>0).mean()),
   attention_storage='float32',attention_storage_max_abs=0.,teacher_predictor_forwards=2,
   target_change_mae_u8=float(np.abs(target.astype(np.float32)-source_u8.astype(np.float32)).mean()))
 return arrays,checks


def main(argv=None):
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True);p.add_argument('--validation-latents',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=20,help='unique eligible sourceSHA groups;0all')
 p.add_argument('--gpu',choices=['0','1','cpu'],default='cpu');p.add_argument('--workers',type=int,default=1)
 a=p.parse_args(argv)
 if a.limit<0 or a.workers!=1:p.error('nonnegative limit and workers1 required')
 refs,holdout=validation_references(a.validation_latents)
 records,excluded,preparation=inspect_prepared(a.inputs,set(holdout['excluded_source_sha256']),a.limit)
 if not records:raise ValueError('no eligible training component selected')
 clone,basis,identity=clone_with_coefficients(MODEL_PATH)
 a.out=a.out.resolve();a.inputs=a.inputs.resolve()
 if a.out.exists() and any(a.out.iterdir()):raise FileExistsError('new immutable expanded output directory required')
 a.out.mkdir(parents=True,exist_ok=True)
 import onnx,onnxruntime as ort
 clone_path=a.out/'native_with_coefficients_research.onnx';atomic(clone_path,lambda f:onnx.save(clone,str(f)))
 atomic_npz(a.out/'native_basis_identity_research.npz',basis=basis,identity=identity)
 providers=['CPUExecutionProvider']
 if a.gpu!='cpu':
  if os.environ.get('CUDA_VISIBLE_DEVICES')!=a.gpu:raise ValueError('explicit physicalCUDA visibility must match --gpu')
  if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('CUDA provider unavailable')
  providers=['CUDAExecutionProvider','CPUExecutionProvider']
 options=ort.SessionOptions();options.intra_op_num_threads=2;options.log_severity_level=3
 session=ort.InferenceSession(str(clone_path),options,providers=providers)
 if a.gpu!='cpu' and 'CUDAExecutionProvider' not in session.get_providers():raise RuntimeError('CUDA init failed')
 rt=Runtime(threads=2,provider=providers[0]);skin_sha=sha(get('skin_full_seg').path)
 if skin_sha!=preparation['models']['skin_full_seg']:raise ValueError('prepared/native conditioning model mismatch')
 header=dict(schema_version=2,kind='body-tone-native60-expanded-sourceSHA-train-old40val-refs',
   prepared_inputs=str(a.inputs),preparation=preparation,old_validation=holdout,validation_references=refs,
   source_model_sha256=MODEL_SHA256,clone_graph_sha256=sha(clone_path),basis_file_sha256=sha(a.out/'native_basis_identity_research.npz'),
   basis_tensor_sha256=hashlib.sha256(basis.tobytes()).hexdigest(),conditioning_model_sha256=skin_sha,
   implementation_sha256={name:sha(ROOT/name) for name in ['tools/gen_expanded_body_tone_latents.py','tools/gen_body_tone_latents.py','turing_sdk/body_tone.py','turing_sdk/runtime.py']},
   degree=100,twice_alpha=1,color_order='RGBengineering',attention_dtype='float32',
   mask_policy='NEW native302 * outside_contour_filled_dilated7_face24; SKIN_FULL is conditioning only, not mandatory edit-mask intersection',
   zero_condition='retain measured SDK32 zero condition, do not replace with ones, do not discard exposed302 component',
   condition_crop='source scene longside512INTER_AREA -> SDK32 -> native pixel-center bilinear remap512',
   predictor_calls_per_component=2,stage2_input='teacher first-stage native8U truncated result, sameSKIN_FULL condition',
   teacherforcing_limitation='student autoregressive intermediate distribution must be separately evaluated',
   group_policy='group is original sourceSHA256; every alias/component of original40 heldoutSHA excluded fromtrain',
   target_storage='samples/<id>.npz target_u8/source_full_u8/edit_full_u8/condition_full_u8; no separate regenerated targetPNG',
   compatibility='expanded schema2 requires a reader/wrapper; not falsely labelled old229 v1source-pairs contract',
   purpose='local existing-source research; original basis/teacher provenance restrictions retained',
   selection=[dict(id=r['id'],partition='train',group=r['source_sha256'],source_sha256=r['source_sha256']) for r in records])
 header['signature']=digest(header);atomic_json(a.out/'manifest.json',header)
 atomic_json(a.out/'excluded_holdout_components.json',dict(status='excluded_all_matching_sourceSHA',count=len(excluded),records=excluded))
 summary=[];cache_sha=None;cache_prob=None;cache_shape=None;scene_count=0;started=time.monotonic()
 for index,record in enumerate(records,1):
  key=record['id']
  if record['source_sha256'] in holdout['excluded_source_sha256']:raise RuntimeError('validation SHA reached training generation')
  source_path=Path(record['source'])
  if sha(source_path)!=record['source_sha256']:raise ValueError('original source changed')
  if sha(Path(record['source_record']))!=record['source_record_sha256']:raise ValueError('prepared source record changed')
  for rel,expected in record['artifacts'].items():
   if sha(safe_file(a.inputs,rel))!=expected:raise ValueError('prepared pixels/editmask changed')
  if cache_sha!=record['source_sha256']:
   original=imread_rgb(source_path);h,w=original.shape[:2]
   if list(original.shape)!=record['source_shape']:raise ValueError('source dimensions changed')
   shape=(max(1,round(w*512/max(h,w))),max(1,round(h*512/max(h,w))))
   scene=cv2.resize(original,shape,interpolation=cv2.INTER_AREA).astype(np.float32)/255
   probability=run_dynamic(rt,'skin_full_seg',scene,max_side=None)[...,0]
   if not np.isfinite(probability).all() or probability.min()<0 or probability.max()>1:raise ValueError('invalidSDK32condition')
   cache_sha=record['source_sha256'];cache_prob=probability;cache_shape=list(original.shape);scene_count+=1
   del original,scene
  if cache_shape!=record['source_shape']:raise ValueError('same-SHA alias dimensions differ')
  condition=crop_condition(cache_prob,cache_shape,record['crop_native_xywh'])
  image=cv2.cvtColor(cv2.imread(str(a.inputs/f'inputs/{key}.png')),cv2.COLOR_BGR2RGB)
  edit=cv2.imread(str(a.inputs/f'masks/{key}.png'),0)
  arrays,checks=one_pass_labels(session,image,condition,edit,basis,identity)
  artifact=a.out/'samples'/(key+'.npz');atomic_npz(artifact,**arrays)
  if sha(source_path)!=record['source_sha256'] or any(sha(a.inputs/rel)!=expected for rel,expected in record['artifacts'].items()):raise ValueError('upstream changed duringcomponent generation')
  commit=dict(schema_version=2,status='complete',manifest_signature=header['signature'],**record,
      artifact=str(artifact.relative_to(a.out)),artifact_sha256=sha(artifact),source_artifacts=record['artifacts'],
      arrays={name:dict(shape=list(value.shape),dtype=str(value.dtype)) for name,value in arrays.items()},checks=checks,
      original_validation_SHA_excluded=True,stage_group_rule='bothstage labels one sourceSHA group, no randomstage split')
  atomic_json(a.out/'commits'/(key+'.json'),commit);summary.append(dict(id=key,group=record['source_sha256'],**checks))
  if index%5==0 or index==len(records):print(f'{index}/{len(records)} components; sceneSDK32calls={scene_count}; emptyconditions={sum(s["conditioning_empty"] for s in summary)} elapsed={time.monotonic()-started:.1f}s',flush=True)
 for name,expected in header['implementation_sha256'].items():
  if sha(ROOT/name)!=expected:raise ValueError('frozen generation implementation changed')
 if sha(a.inputs/'preparation_manifest.json')!=preparation['preparation_manifest_sha256'] or sha(a.inputs/'preparation_summary.json')!=preparation['preparation_summary_sha256']:
  raise ValueError('preparation identity changed')
 # Recheck original validation labels in place; no copied or regenerated versions.
 current_refs,current_holdout=validation_references(a.validation_latents)
 if current_refs!=refs or current_holdout!=holdout:raise ValueError('old40 validation changed during expanded generation')
 atomic_json(a.out/'generation_summary.json',dict(schema_version=2,status='complete',train_components=len(summary),
   train_canonical_sources=len({r['group'] for r in summary}),unchanged_validation_refs=len(refs),
   heldout_components_excluded=len(excluded),scene_conditioning_calls=scene_count,
   empty_condition_components=sum(r['conditioning_empty'] for r in summary),
   max_lut_abs=max(max(r['stage1_lut_max_abs'],r['stage2_lut_max_abs']) for r in summary),
   max_endpoint_reconstruction_u8=max(r['endpoint_reconstruction_max_u8'] for r in summary),
   elapsed_seconds=time.monotonic()-started,rows=summary))
 print('Expanded one-pass body-tone latent dataset complete:',a.out,flush=True)


if __name__=='__main__':main()
