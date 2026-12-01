#!/usr/bin/env python3
"""Derive head-only FLW input/target/mask crops from immutable completed teacher pairs.

No teacher is rerun. Exactly the same INTER_AREA crop/resize is applied to all three
artifacts; parent manifest and per-image commits are SHA-bound. Excluded-background
RGB is zeroed inside the new masked-face encoder, while the original RGB bypass is
retained for exact output protection. Dataset RGB itself stays a reversible head crop.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl,json,sys,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT/'tools'))
import gen_pairs_gpu as gen
ROI='face_skin_bbox_head_context1p4_resize512'


def head_crop(mask):
    ys,xs=np.where(mask>12)
    if not len(xs):raise ValueError('No face-skin support for head crop')
    h,w=mask.shape;size=int(min(h,w,max(16,np.ceil(max(xs.max()+1-xs.min(),ys.max()+1-ys.min())*1.4))))
    cx=(int(xs.min())+int(xs.max())+1)/2;cy=(int(ys.min())+int(ys.max())+1)/2
    left=int(np.clip(round(cx-size/2),0,w-size));top=int(np.clip(round(cy-size/2),0,h-size))
    return [left,top,size,size]


def crop_resize(a,box):
    x,y,w,h=box
    return cv2.resize(a[y:y+h,x:x+w],(512,512),interpolation=cv2.INTER_AREA)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args();parent=a.parent.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True);cv2.setNumThreads(2)
    pm=parent/'manifest.json';manifest=json.loads(pm.read_text());old=manifest['teachers']['flw']
    if gen.digest(old['contract'])!=old['signature']:raise ValueError('Parent teacher signature mismatch')
    provenance={'path':str(pm),'sha256':gen.sha(pm)}
    payload=json.loads(json.dumps(old['contract']))
    payload.update(parent_manifest=provenance,roi_adaptername=ROI,
                   preprocessing='Same head crop of stored input/target/mask, INTER_AREA to512; no original teacher recompute',
                   head_crop_generator_sha256=gen.sha(Path(__file__)),
                   masked_encoder='RGB mask0 is zeroed before convolutions; original source RGB bypass for hard-zero output; soft mask not multiplied again')
    entry={'contract':payload,'signature':gen.digest(payload)}
    child={'schema':2,'teachers':{'flw':entry},'parent_manifest':provenance,'roi_adaptername':ROI,'completion':'atomic artifacts then parent-bound commits'}
    with (out/'.generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        dest=out/'manifest.json'
        if dest.exists():
            if json.loads(dest.read_text())!=child:raise ValueError('Use a new head dataset version')
        else:gen.atomic_json(dest,child)
        commits=sorted((parent/'commits').glob('*.json'));counts={'ok':0,'skipped':0,'resumed':0,'error':0};started=time.monotonic()
        def work(path):
            try:
                record=json.loads(path.read_text());key=path.stem
                if record['status']!='complete':return 'skipped',key
                if record['teacher_signatures']!={'flw':old['signature']}:raise ValueError('Parent signature changed')
                parent_commit={'path':str(path.resolve()),'sha256':gen.sha(path)}
                cp=out/'commits'/(key+'.json')
                if cp.exists():
                    prev=json.loads(cp.read_text())
                    if prev['parent_commit']!=parent_commit or prev['teacher_signatures']!={'flw':entry['signature']}:raise ValueError('Existing child provenance changed')
                    if all(gen.sha(out/rel)==value for rel,value in prev['artifacts'].items()):return 'resumed',key
                for rel,value in record['artifacts'].items():
                    if gen.sha(parent/rel)!=value:raise ValueError('Parent image artifact changed')
                mask=cv2.imread(str(parent/f'masks/{key}.png'),0)
                box=head_crop(mask);artifacts={}
                for kind in ['input','target']:
                    rel=f'flw/{kind}/{key}.png'
                    bgr=cv2.imread(str(parent/rel));rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                    artifacts[rel]=crop_resize(rgb,box)
                artifacts[f'masks/{key}.png']=crop_resize(mask,box)
                hashes={}
                for rel,image in artifacts.items():gen.atomic_png(out/rel,image);hashes[rel]=gen.sha(out/rel)
                if gen.sha(path)!=parent_commit['sha256']:raise ValueError('Parent commit changed during crop')
                child_record=dict(schema=2,status='complete',source=record['source'],source_sha256=record['source_sha256'],
                    source_group_id=record['source_group_id'],parent_commit=parent_commit,parent_crop_xywh=box,
                    crop_native_xywh=box,teacher_signatures={'flw':entry['signature']},shape=[512,512,3],artifacts=hashes)
                gen.atomic_json(cp,child_record);return 'ok',key
            except Exception as exc:return 'error',str(path)+': '+repr(exc)
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for i,(state,key) in enumerate(pool.map(work,commits),1):
                counts[state]+=1
                if state=='error':print('ERROR',key,flush=True)
                if i%100==0 or i==len(commits):print(i,'/',len(commits),counts,'elapsed',round(time.monotonic()-started,1),flush=True)
        font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18);panels=[]
        for path in sorted((out/'commits').glob('*.json'))[:12]:
            key=path.stem
            rgb=cv2.cvtColor(cv2.imread(str(out/f'flw/input/{key}.png')),cv2.COLOR_BGR2RGB)
            target=cv2.cvtColor(cv2.imread(str(out/f'flw/target/{key}.png')),cv2.COLOR_BGR2RGB)
            mask=cv2.imread(str(out/f'masks/{key}.png'),0)
            isolated=rgb.copy();isolated[mask==0]=0
            montage=np.hstack([rgb,isolated,target]);im=Image.fromarray(montage).resize((1152,384),Image.Resampling.LANCZOS)
            panel=Image.new('RGB',(1152,420),(20,24,30));panel.paste(im,(0,36))
            ImageDraw.Draw(panel).text((8,6),key+' | 头部原图 / encoder输入(背景排除) / 同源教师100',font=font,fill=(244,247,250));panels.append(panel)
        if panels:
            im=Image.new('RGB',(1152,420*len(panels)))
            for j,panel in enumerate(panels):im.paste(panel,(0,j*420))
            im.save(out/'head_contact.jpg',quality=94)
        summary=dict(total_sources=len(commits),counts=counts,seconds=time.monotonic()-started,roi_adaptername=ROI,parent_manifest=provenance)
        gen.atomic_json(out/'preparation_summary.json',summary)
        print('FLW head ROI dataset complete',summary,flush=True)
        return int(counts['error']>0)

if __name__=='__main__':raise SystemExit(main())
