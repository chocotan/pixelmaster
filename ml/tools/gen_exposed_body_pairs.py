#!/usr/bin/env python3
"""Make body-neutral100 targets from hash-verified exposed-skin input preparations.

Uses raw ZXH145 and shader878 a100=saturate(2*m); m is the prepared exposed-skin
mask. FullMask=1 and NavelsMask=0 are explicit engineering adaptations, not the
original mask producer or navel protection. No face/body/full segmentation product
is silently reintroduced. Every component is grouped by ORIGINAL source-file SHA,
so differently named datasets cannot send one source into both train and validation.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/'tools'))
from gen_pairs_gpu import atomic_json, atomic_png, digest, pending
from turing_sdk.body_neutral import prepare_body_neutral
from turing_sdk.models import get
from turing_sdk.retouch import Params
from turing_sdk.runtime import Runtime, imread_rgb

PRESET = 'body_neutral_gray'
LOCAL = threading.local()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def hash_string(value):
    return isinstance(value,str) and re.fullmatch(r'[0-9a-f]{64}',value) is not None


def safe_artifact(root,relative):
    """Require an existing ordinary file beneath the declared input preparation."""
    rel=Path(relative)
    if rel.is_absolute() or '..' in rel.parts or str(rel) in ('','.'): raise ValueError('unsafe input artifact path')
    path=root/rel
    if path.is_symlink(): raise ValueError('symlink input artifact rejected')
    resolved=path.resolve(strict=True)
    if root.resolve() not in resolved.parents or not resolved.is_file(): raise ValueError('artifact outside input root')
    return resolved


def checked_artifact(root,relative,expected):
    path=safe_artifact(root,relative)
    if not hash_string(expected) or sha(path)!=expected: raise ValueError('input artifact SHA mismatch: '+str(relative))
    return path


def load_prepared_index(inputs,limit=0):
    """Verify complete preparation, group/record links and source hashes before work."""
    inputs=Path(inputs).resolve(strict=True)
    manifest_path=inputs/'preparation_manifest.json';summary_path=inputs/'preparation_summary.json'
    manifest=json.loads(manifest_path.read_text());summary=json.loads(summary_path.read_text())
    if (manifest.get('schema')!=1 or summary.get('schema')!=1 or summary.get('status')!='complete'
            or summary.get('errors') or summary.get('teacher_targets_created')!=0):
        raise ValueError('completed input-only preparation required')
    criteria=manifest.get('criteria',{})
    if (criteria.get('face_external_contours_filled') is not True or criteria.get('face_dilation')!=7
            or criteria.get('native_threshold')!=.8 or criteria.get('output_size')!=512
            or criteria.get('full32')!='QA_only_not_multiplied'):
        raise ValueError('input preparation mask policy mismatch')
    masks=manifest.get('models',{})
    if not {'skin_seg_native','skin_face_seg'}.issubset(masks) or not all(hash_string(v) for v in masks.values()):
        raise ValueError('prepared mask model identities missing')
    group_hashes=summary.get('groups_sha256')
    if not isinstance(group_hashes,dict): raise ValueError('missing committed source groups')
    jobs=[];seen_records=set();source_hash_cache={};canonical_sources={}
    for input_group,group_sha in sorted(group_hashes.items()):
        if limit and len(jobs)>=limit:
            break
        if not re.fullmatch(r'[A-Za-z0-9_-]+',input_group): raise ValueError('unsafe group identifier')
        group_path=checked_artifact(inputs,'groups/'+input_group+'.json',group_sha)
        group=json.loads(group_path.read_text())
        if group.get('source_group_id')!=input_group or group.get('no_face_overlap') is not True:
            raise ValueError('input group identity/face exclusion mismatch')
        if group.get('selected_components_disjoint') is not True: raise ValueError('input component overlap not qualified')
        source=Path(group['source']).resolve(strict=True);source_sha=group.get('source_sha256')
        if not hash_string(source_sha) or not source.is_file() or pending(source): raise ValueError('source incomplete/hash missing')
        if source not in source_hash_cache: source_hash_cache[source]=sha(source)
        if source_hash_cache[source]!=source_sha: raise ValueError('original source SHA mismatch')
        canonical='source-sha256--'+source_sha
        canonical_sources.setdefault(canonical,set()).add(str(source))
        for record_ref in group.get('records',[]):
            ident=record_ref['id']
            if not re.fullmatch(r'[A-Za-z0-9_-]+',ident) or ident in seen_records: raise ValueError('unsafe/duplicate record ID')
            seen_records.add(ident)
            rec_path=checked_artifact(inputs,record_ref['path'],record_ref.get('sha256'))
            record=json.loads(rec_path.read_text())
            if (record.get('id')!=ident or record.get('source_group_id')!=input_group
                    or record.get('source_sha256')!=source_sha or Path(record['source']).resolve()!=source):
                raise ValueError('record/source group mapping mismatch')
            if record.get('status')!='input_and_mask_only_no_teacher_target': raise ValueError('expected input-only record')
            if record.get('output_face_overlap_nonzero_pixels')!=0 or record.get('component_face_overlap_pixels')!=0:
                raise ValueError('face protection overlap in input record')
            if record.get('resize')!=[512,512] or record.get('component',{}).get('pixels',0)<32:
                raise ValueError('input size/component qualification mismatch')
            artifacts=record.get('artifacts',{})
            expected_input='inputs/'+ident+'.png';expected_mask='masks/'+ident+'.png'
            if set(artifacts)!={expected_input,expected_mask}: raise ValueError('unexpected input artifact set')
            image_path=checked_artifact(inputs,expected_input,artifacts[expected_input])
            mask_path=checked_artifact(inputs,expected_mask,artifacts[expected_mask])
            jobs.append(dict(id=ident,source=source,source_sha256=source_sha,source_group_id=canonical,
                             input_group_id=input_group,input_path=image_path,mask_path=mask_path,
                             record_path=rec_path,record_sha256=record_ref['sha256'],
                             group_path=group_path,group_sha256=group_sha,
                             input_sha256=artifacts[expected_input],mask_sha256=artifacts[expected_mask],record=record))
    if not limit and len(jobs)!=summary.get('inputs'): raise ValueError('prepared record count mismatch')
    jobs.sort(key=lambda j:j['id'])
    if limit:jobs=jobs[:limit]
    identity=dict(manifest=str(manifest_path),manifest_sha256=sha(manifest_path),
                  summary=str(summary_path),summary_sha256=sha(summary_path),mask_models=masks,
                  source_count=len({j['source_group_id'] for j in jobs}),
                  original_paths_aliasing_same_source={k:sorted(v) for k,v in canonical_sources.items() if len(v)>1})
    return jobs,identity


def make_contract(input_identity):
    params=asdict(Params(max_side=None));params['neutral_gray']=100
    payload=dict(schema=2,preset=PRESET,size=512,params=params,
                 source_sha256={name:sha(ROOT/'turing_sdk'/(name+'.py')) for name in ('body_neutral','blend','runtime')},
                 generator_sha256=sha(Path(__file__)),atomic_helpers_sha256=sha(ROOT/'tools/gen_pairs_gpu.py'),
                 models={'zxh':sha(get('zxh').path)},mask_models=input_identity['mask_models'],
                 input_preparation=input_identity,variant='exposed_native302_wholeface_excluded_full1_navel0',
                 body_mask='prepared soft native302 scene crop outside filled face24+dilate7; no body30/full32 product',
                 full_mask='explicit ones engineering adapter, not original FullMask producer',
                 navels_mask='explicit zeros; original navel protection not recovered or qualified',
                 mathematics='SDK145 control -> clip(S+2R-1); a100=saturate(2*m); O=S+a100*(L-S)',
                 degree_policy='business100 endpoint; saturation-aware external ad/a100 requires same m, not generic linear degree',
                 source_grouping='source-sha256--<original source file SHA256>; all alias paths and components share group',
                 output_quantization='round-to-uint8-png',scope='engineering body neutral100 candidates; not originalGUI or navel-specific qualification')
    return dict(contract=payload,signature=digest(payload))


def generate_one(job,out,entry,rt,teacher=prepare_body_neutral):
    """Publish complete core artifacts and provenance before the per-image commit."""
    for key,pathkey in [('input_sha256','input_path'),('mask_sha256','mask_path'),
                        ('record_sha256','record_path'),('group_sha256','group_path')]:
        if sha(job[pathkey])!=job[key]: raise ValueError('prepared artifact changed before generation')
    if sha(job['source'])!=job['source_sha256'] or pending(job['source']): raise ValueError('source changed before generation')
    rgb=imread_rgb(job['input_path'])
    mask=cv2.imread(str(job['mask_path']),cv2.IMREAD_UNCHANGED)
    if rgb.shape!=(512,512,3) or mask is None or mask.shape!=(512,512) or mask.dtype!=np.uint8:
        raise ValueError('expected prepared512 RGB and single-plane8U mask')
    key=job['id'];source=rgb.astype(np.float32)/255;body=mask.astype(np.float32)[...,None]/255
    record=dict(schema=2,source=str(job['source']),source_sha256=job['source_sha256'],
                source_group_id=job['source_group_id'],input_group_id=job['id'],
                preparation_source_group_id=job['input_group_id'],
                input_record=dict(path=str(job['record_path']),sha256=job['record_sha256']),
                crop_native_xywh=job['record']['crop_native_xywh'],shape=list(rgb.shape),
                teacher_signatures={PRESET:entry['signature']},artifacts={})
    if np.count_nonzero(mask)<32:
        record.update(status='skipped-skinless',reason='fewer than32 nonzero prepared-mask pixels')
        atomic_json(out/'commits'/(key+'.json'),record)
        return dict(id=key,status='skipped',change_u8=0,changed_pixels=0,outside_mask_max_u8=0)
    # Mandatory explicit masks: full ones and navel zeros do not imply native parity.
    cached=teacher(rt,source,body,np.ones_like(body),np.zeros_like(body));target=cached.at(100)
    if target.shape!=source.shape or not np.isfinite(target).all() or target.min()<0 or target.max()>1:
        raise ValueError('invalid body teacher endpoint')
    if not np.array_equal(source[mask==0],target[mask==0]): raise ValueError('teacher changed a protected zero-mask pixel')
    target_bytes=np.rint(target*255).astype(np.uint8)
    artifacts={f'{PRESET}/input/{key}.png':rgb,f'{PRESET}/target/{key}.png':target_bytes,f'masks/{key}.png':mask}
    for rel,array in artifacts.items():
        atomic_png(out/rel,array);record['artifacts'][rel]=sha(out/rel)
    delta=np.abs(target_bytes.astype(np.float32)-rgb.astype(np.float32))
    record.update(status='complete',mean_change_u8=float(delta.mean()),changed_pixels=int(np.count_nonzero(delta.max(2)>0)),
                  outside_mask_max_u8=float(delta[mask==0].max()) if np.any(mask==0) else 0,
                  navel_protection='not_qualified_explicit_zero')
    # Capture inputs/source replacement during inference; never commit a mixed pair.
    if sha(job['source'])!=job['source_sha256']: raise ValueError('source changed during generation')
    for hashkey,pathkey in [('input_sha256','input_path'),('mask_sha256','mask_path'),('record_sha256','record_path')]:
        if sha(job[pathkey])!=job[hashkey]: raise ValueError('input provenance changed during generation')
    atomic_json(out/'commits'/(key+'.json'),record)
    return dict(id=key,status='ok',change_u8=record['mean_change_u8'],changed_pixels=record['changed_pixels'],
                outside_mask_max_u8=record['outside_mask_max_u8'])


def contact(out,results):
    samples=[r for r in results if r['status']=='ok'][:12]
    if not samples:return
    panels=[]
    for r in samples:
        key=r['id']
        source=imread_rgb(out/f'{PRESET}/input/{key}.png');target=imread_rgb(out/f'{PRESET}/target/{key}.png')
        diff=np.clip(np.abs(target.astype(np.float32)-source.astype(np.float32))*12,0,255).astype(np.uint8)
        im=Image.fromarray(np.hstack([source,target,diff])).resize((1152,384),Image.Resampling.LANCZOS)
        panel=Image.new('RGB',(1152,420),(22,26,32));panel.paste(im,(0,36))
        ImageDraw.Draw(panel).text((8,10),key[:80]+' | source / body-neutral100 / abs change x12',fill=(245,247,250));panels.append(panel)
    sheet=Image.new('RGB',(1152,420*len(panels)))
    for i,panel in enumerate(panels):sheet.paste(panel,(0,420*i))
    sheet.save(out/'contact_first12.jpg',quality=94)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--gpu',choices=['0','1','cpu'],default='cpu')
    parser.add_argument('--workers',type=int,default=1);parser.add_argument('--limit',type=int,default=0)
    args=parser.parse_args(argv)
    if args.limit<0 or args.workers<1:parser.error('limit must be nonnegative; workers positive')
    provider='CPUExecutionProvider'
    if args.gpu!='cpu':
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in (None,args.gpu):raise ValueError('visible physical GPU conflicts with --gpu')
        os.environ['CUDA_VISIBLE_DEVICES']=args.gpu
        import onnxruntime as ort
        if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('CUDA provider unavailable')
        provider='CUDAExecutionProvider'
    cv2.setNumThreads(2)
    jobs,identity=load_prepared_index(args.inputs,args.limit)
    out=args.out.absolute()
    if out.exists() and (out.is_symlink() or not out.is_dir() or any(out.iterdir())):raise FileExistsError('out must be new/empty')
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        entry=make_contract(identity);manifest=dict(schema=2,teachers={PRESET:entry},
                completion='commits/ID.json status complete after artifact SHA checks',expected_inputs=len(jobs))
        atomic_json(out/'manifest.json',manifest);started=time.monotonic();results=[];errors=[]
        def work(job):
            try:
                if not hasattr(LOCAL,'rt'):
                    LOCAL.rt=Runtime(threads=2,provider=provider)
                    if provider=='CUDAExecutionProvider' and provider not in LOCAL.rt.session('zxh').get_providers():
                        raise RuntimeError('ZXH failed requested CUDA provider')
                return generate_one(job,out,entry,LOCAL.rt),None
            except Exception as exc:return None,dict(id=job['id'],error=repr(exc))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for i,(result,error) in enumerate(pool.map(work,jobs),1):
                if error:errors.append(error);print('ERROR',error,flush=True)
                else:results.append(result)
                if i%25==0 or i==len(jobs):print(i,'/',len(jobs),'ok',sum(r['status']=='ok' for r in results),'errors',len(errors),flush=True)
        # Identity of prepared source files is mandatory; active prep is rejected up front.
        if sha(Path(identity['manifest']))!=identity['manifest_sha256'] or sha(Path(identity['summary']))!=identity['summary_sha256']:
            raise ValueError('input preparation metadata changed during generation')
        for name,expected in entry['contract']['source_sha256'].items():
            if sha(ROOT/'turing_sdk'/(name+'.py'))!=expected:raise ValueError('teacher source changed')
        if sha(get('zxh').path)!=entry['contract']['models']['zxh']:raise ValueError('teacher model changed')
        contact(out,results)
        summary=dict(schema=2,preset=PRESET,degree=100,inputs=len(jobs),complete=sum(r['status']=='ok' for r in results),
                     skipped=sum(r['status']=='skipped' for r in results),errors=errors,
                     canonical_source_groups=len({j['source_group_id'] for j in jobs}),
                     identity_targets=sum(r['changed_pixels']==0 for r in results if r['status']=='ok'),
                     mean_change_u8=float(np.mean([r['change_u8'] for r in results if r['status']=='ok'])) if any(r['status']=='ok' for r in results) else None,
                     outside_mask_max_u8=max((r['outside_mask_max_u8'] for r in results),default=0),
                     elapsed_seconds=time.monotonic()-started,navel_protection='not_qualified_explicit_zero',
                     teacher_signature=entry['signature'],visual_review='pending',status='complete' if not errors else 'incomplete')
        atomic_json(out/'generation_summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
        return int(bool(errors))


if __name__=='__main__':raise SystemExit(main())
