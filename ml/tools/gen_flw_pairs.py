#!/usr/bin/env python3
"""Generate schema2 FFHQ FLW degree100 pairs using an EXPLICIT mask/OrgRect adaptation.

No legacy teacher source changes. One whole aligned512 FFHQ face stands in for
original OrgRect; SDK24 soft face-skin segmentation (Gaussian9) ALLOWS treatment.
This is MASKADAPT, not original 106-point nasolabial/eye/lip protection or GUI parity.
Run only as a DSH managed background task. Identity targets remain as negatives.
"""
from __future__ import annotations
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import json
from pathlib import Path
import sys
import threading
import time
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from gen_pairs_gpu import atomic_json, atomic_png, sha, digest, pending, decode, configure_device
from turing_sdk.flw import FLW_CONTRACT, teacher_flw
from turing_sdk.runtime import Runtime, run_dynamic
from turing_sdk.models import get as get_model


def contract(size):
    if size!=512:raise ValueError('This qualification adapter is frozen at FFHQ512')
    payload=dict(schema=2,preset='flw',params={'degree':100,'flw':100},size=size,
                 models={key:sha(get_model(key).path) for key in ['flw','skin_face_seg']},
                 source_sha256={name:sha(ROOT/'turing_sdk'/(name+'.py')) for name in ['flw','eye_hxs','runtime']},
                 generator_sha256=sha(Path(__file__)),atomic_helper_sha256=sha(ROOT/'tools/gen_pairs_gpu.py'),
                 shader=FLW_CONTRACT,skin_mode=0,output_quantization='round-to-uint8-png',
                 adaptation=dict(roi='MASKADAPT whole alignedFFHQ512 substitutes original OrgRect square; no source106 reconstruction',
                                 mask='MASKADAPT SDK24 skin_face_seg sigmoid soft mask, Gaussian9 sigma0; HIGH ALLOWS, not original nose/mouth/eye protection',
                                 mask_source='skin_face_seg',full_mask='constant1',full_intensity=1,
                                 effect_original_equals_bottom_input=True,
                                 tensor='float32 RGB01 NCHW; no BGR swap; max512 no upscale; reflect101 pad32',
                                 resize='source INTER_AREA longest side512; requires square alignedface',
                                 edge='Shader705pass1 pixel-center UV fivepercent four-edge fade',
                                 no_effect='identity targets kept as legitimate negatives'),
                 source_group_id='dataset--original-image-stem, same across other effects',
                 scope='recovered Shader705pass1 + engineering ROI and face-skin masks; NO original GUI or full protection qualification')
    return dict(signature=digest(payload),contract=payload)


class Generator:
    def __init__(self,out,entry,provider,threads=2):
        self.out=Path(out);self.entry=entry;self.provider=provider;self.threads=threads;self.local=threading.local()

    def runtime(self):
        if not hasattr(self.local,'rt'):
            self.local.rt=Runtime(threads=self.threads,provider=self.provider)
            if self.provider=='CUDAExecutionProvider':
                for key in ['flw','skin_face_seg']:
                    if self.provider not in self.local.rt.session(key).get_providers():
                        raise RuntimeError(key+' failed CUDA initialization')
        return self.local.rt

    def complete(self,key,source_sha):
        path=self.out/'commits'/(key+'.json')
        if not path.exists():return False
        record=json.loads(path.read_text())
        if record.get('source_sha256')!=source_sha or record.get('teacher_signatures')!={'flw':self.entry['signature']}:
            raise ValueError('Source or teacher signature changed; new output version required')
        if record.get('source_group_id')!=key:raise ValueError('Source group identity changed')
        if record['status']=='skipped-skinless':return True
        expected=[f'flw/input/{key}.png',f'flw/target/{key}.png',f'masks/{key}.png']
        return record['status']=='complete' and all((self.out/rel).is_file() and
                    record['artifacts'].get(rel)==sha(self.out/rel) for rel in expected)

    def work(self,job):
        key,path=job
        try:
            source_sha=sha(path)
            if self.complete(key,source_sha):return 'resumed',key
            x8=decode(path,512)
            if x8.shape!=(512,512,3):raise ValueError('FFHQ whole-face adapter requires square512')
            x=x8.astype(np.float32)/255;rt=self.runtime()
            mask=run_dynamic(rt,'skin_face_seg',x,multiple=32,max_side=None)
            if mask.shape!=(512,512,1) or not np.isfinite(mask).all() or mask.min()<0 or mask.max()>1:
                raise ValueError('SDK24 face-skin mask violates HWC1 sigmoid range')
            mask=cv2.GaussianBlur(mask,(9,9),0)
            if mask.ndim==2:mask=mask[...,None]
            record=dict(schema=2,source=str(path.resolve()),source_sha256=source_sha,source_group_id=key,
                        teacher_signatures={'flw':self.entry['signature']},shape=list(x8.shape),artifacts={})
            if float(mask.mean())<.02:
                record['status']='skipped-skinless';status='skipped'
            else:
                y=teacher_flw(rt,x,face_skin_mask=mask,full_mask=1,degree=100)
                if y.shape!=x.shape or not np.isfinite(y).all() or y.min()<0 or y.max()>1:
                    raise ValueError('FLW target violates finite RGB01 contract')
                artifacts={f'flw/input/{key}.png':x8,
                           f'flw/target/{key}.png':np.rint(y*255).astype(np.uint8),
                           f'masks/{key}.png':np.rint(mask[...,0]*255).astype(np.uint8)}
                for rel,img in artifacts.items():atomic_png(self.out/rel,img);record['artifacts'][rel]=sha(self.out/rel)
                delta=np.abs(y-x)
                record.update(status='complete',mae_u8=float(delta.mean()*255),
                              changed_fraction=float((delta.max(2)>1/255).mean()),
                              exact_identity_target=bool(np.array_equal(artifacts[f'flw/input/{key}.png'],artifacts[f'flw/target/{key}.png'])))
                status='ok'
            if pending(path) or sha(path)!=source_sha:raise ValueError('Source changed during generation')
            for name,expected in self.entry['contract']['source_sha256'].items():
                if sha(ROOT/'turing_sdk'/(name+'.py'))!=expected:raise ValueError('Teacher source changed while running')
            if sha(Path(__file__))!=self.entry['contract']['generator_sha256']:raise ValueError('Generator changed while running')
            atomic_json(self.out/'commits'/(key+'.json'),record)
            return status,key
        except Exception as error:
            return 'error',f'{key}: {error!r}'


def contact_and_summary(out):
    records=[json.loads(p.read_text()) for p in sorted((out/'commits').glob('*.json'))]
    good=[r for r in records if r['status']=='complete'];rows=[]
    font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',20)
    for rec in good[:12]:
        key=rec['source_group_id'];src=cv2.cvtColor(cv2.imread(str(out/f'flw/input/{key}.png')),cv2.COLOR_BGR2RGB)
        target=cv2.cvtColor(cv2.imread(str(out/f'flw/target/{key}.png')),cv2.COLOR_BGR2RGB)
        error=np.minimum(np.abs(target.astype(np.int16)-src.astype(np.int16))*8,255).astype(np.uint8)
        row=Image.new('RGB',(512*3,560),(20,24,30))
        for j,(img,text) in enumerate(zip([src,target,error],[key+' 原图','FLW教师100 · MASKADAPT','绝对变化 ×8'])):
            row.paste(Image.fromarray(img),(j*512,48));ImageDraw.Draw(row).text((j*512+12,10),text,font=font,fill=(240,244,250))
        rows.append(row)
    if rows:
        sheet=Image.new('RGB',(1536,len(rows)*560))
        for j,row in enumerate(rows):sheet.paste(row,(0,j*560))
        sheet.save(out/'contact_first12.jpg',quality=95,subsampling=0)
    summary=dict(schema=2,preset='flw',degree=100,complete=len(good),
                 skipped=sum(r['status']=='skipped-skinless' for r in records),committed=len(records),
                 identities_kept=sum(r.get('exact_identity_target',False) for r in good),
                 mean_mae_u8=float(np.mean([r['mae_u8'] for r in good])) if good else None,
                 mean_changed_fraction=float(np.mean([r['changed_fraction'] for r in good])) if good else None,
                 scope='MASKADAPT wholeFFHQ512/SDK24face-skin engineering teacher; visual review pending; not original GUI protection')
    atomic_json(out/'summary.json',summary);return summary


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--limit',type=int,default=100);p.add_argument('--gpu',choices=['0','1'],default='1')
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--workers',type=int,default=2)
    p.add_argument('--ort-threads',type=int,default=2);p.add_argument('--dataset',default='ffhq')
    args=p.parse_args(argv)
    if args.limit<1 or args.workers<1 or args.ort_threads<1:raise ValueError('Positive limit/workers/ORTthreads required')
    if not args.dataset.replace('_','').replace('-','').isalnum():raise ValueError('Simple dataset namespace required')
    cv2.setNumThreads(2);provider=configure_device(args.device,args.gpu);entry=contract(512)
    if entry['contract']['models']['flw']!=FLW_CONTRACT['model_sha256']:raise ValueError('FLW model SHA differs from examined teacher')
    jobs=[];seen=set()
    for path in sorted(args.src.rglob('*.png')):
        if pending(path):continue
        key=args.dataset+'--'+path.stem
        if key in seen:raise ValueError('Duplicate source stem: '+key)
        jobs.append((key,path));seen.add(key)
        if len(jobs)>=args.limit:break
    if not jobs:raise ValueError('No completed FFHQ PNG source images')
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest=dict(schema=2,dataset=args.dataset,teachers={'flw':entry})
        mpath=out/'manifest.json'
        if mpath.exists():
            if json.loads(mpath.read_text())!=manifest:raise ValueError('Immutable teacher manifest mismatch; new directory required')
        else:atomic_json(mpath,manifest)
        execution=dict(provider=provider,gpu=args.gpu if args.device=='cuda' else None,ort_threads=args.ort_threads)
        rpath=out/'generation_runtime.json'
        if rpath.exists() and json.loads(rpath.read_text())!=execution:raise ValueError('Generation runtime mismatch')
        atomic_json(rpath,execution)
        gen=Generator(out,entry,provider,args.ort_threads);counts=Counter();errors=[];started=time.monotonic()
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n,future in enumerate(as_completed([pool.submit(gen.work,job) for job in jobs]),1):
                status,message=future.result();counts[status]+=1
                if status=='error':errors.append(message);print('ERROR',message,flush=True)
                if n%10==0 or n==len(jobs):print(n,'/',len(jobs),dict(counts),'elapsed',round(time.monotonic()-started,1),flush=True)
        summary=contact_and_summary(out);summary.update(job_counts=dict(counts),errors=errors,source_count=len(jobs))
        atomic_json(out/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
        return int(bool(errors))


if __name__=='__main__':raise SystemExit(main())
