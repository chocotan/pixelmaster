#!/usr/bin/env python3
"""Generate business-degree100 body ZXH candidates from exposed limbs/neck/skin.

One native-resolution-derived square crop per source image, never split same source
into training and validation patches. CRHD clothing GT is not used. Body/full matting
is an explicit engineering adaptation; navel producer is not recovered and caller
uses an explicit zero navel mask (navel-specific qualification excluded).
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from turing_sdk.runtime import Runtime,run_dynamic,imread_rgb
from turing_sdk.models import get
from turing_sdk.body_neutral import prepare_body_neutral
from turing_sdk.retouch import Params
import gen_pairs_gpu as gen


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--coverage',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=0)
    a=p.parse_args();provider=gen.configure_device('cuda','1');cv2.setNumThreads(2)
    rows=json.loads(a.coverage.read_text())['images']
    candidates=[]
    for row in rows:
        if 'error' in row or not row.get('body_bbox_xyxy'):continue
        h,w=row['audit_shape'][:2];b=row['body_bbox_xyxy']
        if row['body_confident_fraction']*h*w>=128 and max(b[2]-b[0],b[3]-b[1])>=12:candidates.append(row)
    candidates.sort(key=lambda r:r['source_sha256'])
    if a.limit:candidates=candidates[:a.limit]
    a.out.mkdir(parents=True,exist_ok=True)
    params=asdict(Params(max_side=None));params.update(neutral_gray=100)
    sources={name:gen.sha(ROOT/'turing_sdk'/(name+'.py')) for name in ['body_neutral','blend','runtime']}
    keys=['zxh','skin_body_seg','skin_full_seg','skin_seg_native']
    payload=dict(schema=2,preset='body_neutral_gray',size=512,params=params,
                 source_sha256=sources,models={k:gen.sha(get(k).path) for k in keys},
                 semantics='opaque Body878 sat(2*BodyMask*FullMask*(1-NavelsMask)), business100; endpoint with mask already baked',
                 mask_adaptation='SDK30 body times native302 independent skin probability times SDK32full, inferred in scene then same coordinate crop before512; Gaussian3; engineering clothing rejection, not original producer',
                 generator_sha256=gen.sha(Path(__file__)),
                 navels='explicit_zero_mask; no original NAVELS producer, exposed navel-specific quality NOT qualified',
                 crop='one source-stable square body-skin connected-component crop with30percent context, native pixels then INTER_AREA512',
                 source_selection=dict(coverage_sha256=gen.sha(a.coverage),min_confident_audit_pixels=128),
                 output_quantization='round-to-uint8-png')
    entry={'contract':payload,'signature':gen.digest(payload)}
    manifest={'schema':2,'teachers':{'body_neutral_gray':entry},'completion':'commits/ID.json + verified hashes'}
    m=a.out/'manifest.json'
    if m.exists():
        if json.loads(m.read_text())!=manifest:raise ValueError('New dataset version required')
    else:gen.atomic_json(m,manifest)
    rt=Runtime(threads=2,provider=provider);stats={'ok':0,'skipped':0,'error':0,'resumed':0};visuals=[];start=time.monotonic()
    font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18)
    for i,row in enumerate(candidates,1):
        source=Path(row['path']);key='crhd-body--'+source.stem;commit=a.out/'commits'/(key+'.json')
        if commit.exists():
            record=json.loads(commit.read_text())
            if record['teacher_signatures']['body_neutral_gray']!=entry['signature']:raise ValueError('Stale teacher')
            if all(gen.sha(a.out/p)==h for p,h in record['artifacts'].items()):stats['resumed']+=1;continue
        try:
            if gen.sha(source)!=row['source_sha256']:raise ValueError('Source changed')
            rgb=imread_rgb(source);h,w=rgb.shape[:2]
            audit=cv2.resize(rgb,(row['audit_shape'][1],row['audit_shape'][0]),interpolation=cv2.INTER_AREA).astype(np.float32)/255
            am=run_dynamic(rt,'skin_body_seg',audit,max_side=None)[...,0]
            full=run_dynamic(rt,'skin_full_seg',audit,max_side=None)[...,0]
            independent=run_dynamic(rt,'skin_seg_native',audit,fixed_size=(608,608))[...,0]
            am=am*independent
            binary=((am>.5)&(full>.5)).astype(np.uint8)
            count,labels,components,centers=cv2.connectedComponentsWithStats(binary,8)
            if count<=1:stats['skipped']+=1;continue
            best=1+int(np.argmax(components[1:,cv2.CC_STAT_AREA]));x,y,bw,bh,area=components[best]
            if area<64:stats['skipped']+=1;continue
            sx=w/audit.shape[1];sy=h/audit.shape[0]
            cx=(x+bw/2)*sx;cy=(y+bh/2)*sy
            extent=max(bw*sx,bh*sy)*1.3
            extent=int(max(128,min(extent,min(w,h))))
            left=int(min(max(cx-extent/2,0),w-extent));top=int(min(max(cy-extent/2,0),h-extent))
            crop=rgb[top:top+extent,left:left+extent]
            crop=cv2.resize(crop,(512,512),interpolation=cv2.INTER_AREA)
            image=crop.astype(np.float32)/255
            # Keep body identity from the original scene: a tight arm/leg crop
            # may no longer contain the context expected by the segmentation net.
            ax0=max(0,int(left/sx));ay0=max(0,int(top/sy))
            ax1=min(am.shape[1],int(np.ceil((left+extent)/sx)))
            ay1=min(am.shape[0],int(np.ceil((top+extent)/sy)))
            if ax1<=ax0 or ay1<=ay0:raise ValueError('Empty scene-mask crop')
            body=cv2.resize(am[ay0:ay1,ax0:ax1],(512,512),interpolation=cv2.INTER_LINEAR)
            total=cv2.resize(full[ay0:ay1,ax0:ax1],(512,512),interpolation=cv2.INTER_LINEAR)
            body=cv2.GaussianBlur(body,(3,3),0)[...,None];total=cv2.GaussianBlur(total,(3,3),0)[...,None]
            if ((body*total)>.5).sum()<512:stats['skipped']+=1;continue
            zero=np.zeros((512,512,1),np.float32)
            cached=prepare_body_neutral(rt,image,body,total,zero);target=cached.at(100)
            if not np.isfinite(target).all():raise ValueError('Nonfinite teacher')
            artifacts={f'body_neutral_gray/input/{key}.png':crop,
                       f'body_neutral_gray/target/{key}.png':np.rint(target*255).astype(np.uint8),
                       f'masks/{key}.png':np.rint(cached.blend_mask[...,0]*255).astype(np.uint8)}
            hashes={}
            for rel,img in artifacts.items():gen.atomic_png(a.out/rel,img);hashes[rel]=gen.sha(a.out/rel)
            record=dict(schema=2,status='complete',source=str(source),source_sha256=row['source_sha256'],
                        teacher_signatures={'body_neutral_gray':entry['signature']},shape=list(crop.shape),
                        source_group_id=source.stem,crop_native_xywh=[left,top,extent,extent],artifacts=hashes)
            gen.atomic_json(commit,record);stats['ok']+=1
            if len(visuals)<12:
                arr=np.hstack([image,target,np.clip(np.abs(target-image)*12,0,1)])
                im=Image.fromarray(np.rint(arr*255).astype(np.uint8)).resize((1152,384),Image.Resampling.LANCZOS)
                panel=Image.new('RGB',(1152,420),(20,24,30));panel.paste(im,(0,36))
                ImageDraw.Draw(panel).text((8,6),key[:35]+' | 输入 / 身体中性灰100教师 / 变化×12',font=font,fill=(240,245,250));visuals.append(panel)
        except Exception as exc:stats['error']+=1;print('ERR',key,repr(exc),flush=True)
        if i%25==0:print(i,'/',len(candidates),stats,'seconds',round(time.monotonic()-start,1),flush=True)
    if visuals:
        im=Image.new('RGB',(1152,420*len(visuals)))
        for j,panel in enumerate(visuals):im.paste(panel,(0,j*420))
        im.save(a.out/'teacher_contact.jpg',quality=94)
    gen.atomic_json(a.out/'generation_summary.json',{'candidates':len(candidates),'stats':stats,'seconds':time.monotonic()-start,'source_grouping':'one crop per source; sourceID split mandatory','research_only':True})
    print('Body source generation done',stats,flush=True)
    return int(stats['error']>0)

if __name__=='__main__':raise SystemExit(main())
