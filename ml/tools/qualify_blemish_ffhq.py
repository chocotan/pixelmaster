#!/usr/bin/env python3
"""Bounded degree100 blemish teacher check on downloaded FFHQ, plus known dark-spot probes.

Natural FFHQ pictures have no manually retouched GT; their output is inspected for
false edits, preservation and finite values, not labelled clinically clear skin.
Synthetic probes check only injected dark spots against the same uncorrupted image.
A separate human/lead visual review is required before creating a generator attestation.
"""
import argparse
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
import gen_pairs_gpu as gen
from turing_sdk.retouch import Params, TuringRetoucher, blemish_inpaint, skin_mask
from turing_sdk.runtime import run_dynamic


def visual_row(arrays,labels):
    font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',21)
    panels=[]
    for a,label in zip(arrays,labels):
        a=np.rint(np.clip(a,0,1)*255).astype(np.uint8)
        im=Image.fromarray(a)
        p=Image.new('RGB',(im.width,im.height+48),(22,26,32));p.paste(im,(0,48))
        ImageDraw.Draw(p).text((10,10),label,font=font,fill=(242,246,250));panels.append(p)
    out=Image.new('RGB',(sum(p.width for p in panels),panels[0].height))
    x=0
    for p in panels:out.paste(p,(x,0));x+=p.width
    return out


def sheet(rows,path):
    if not rows:return
    im=Image.new('RGB',(rows[0].width,sum(r.height for r in rows)))
    y=0
    for r in rows:im.paste(r,(0,y));y+=r.height
    im.save(path,quality=94,subsampling=0)


def run(args):
    gen.configure_device('cuda',str(args.gpu))
    source=args.src.resolve();dest=args.out.resolve();dest.mkdir(parents=True,exist_ok=False)
    names=gen.discover(source,'*.png','ffhq')
    # Deterministic spread: avoids approving on only the first eight similar examples.
    rng=np.random.default_rng(1531)
    pool=[job for job in names if int(job[1].stem)<20000]
    picks=sorted(rng.choice(len(pool),min(args.count,len(pool)),replace=False).tolist())
    runtime=TuringRetoucher(threads=2,provider='CUDAExecutionProvider').rt
    params=Params(blemish=100,max_side=None)
    rows=[];natural_visuals=[];synthetic_visuals=[];t0=time.monotonic()
    for j,idx in enumerate(picks):
        ident,path=pool[idx]
        image=gen.decode(path,512).astype(np.float32)/255
        mask=skin_mask(runtime,image,'auto',params)
        if mask.mean()<.02:
            rows.append({'id':ident,'status':'skinless'});continue
        prediction=blemish_inpaint(runtime,image,100,params,mask=mask)
        if prediction.shape!=image.shape or not np.isfinite(prediction).all():raise ValueError('Invalid natural output')
        defect=run_dynamic(runtime,'blemish',image,multiple=32,max_side=None)[...,0]*mask[...,0]
        hole=(defect>.1).astype(np.uint8)
        dilated=cv2.dilate(hole,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        delta=np.abs(prediction-image)
        outside=delta[dilated==0]
        preserved=bool(np.array_equal(prediction[dilated==0],image[dilated==0]))
        if not preserved:raise RuntimeError('Pixels outside defect support were altered')
        face=skin_mask(runtime,image,'face',params)[...,0]
        safe=cv2.distanceTransform((face>.98).astype(np.uint8),cv2.DIST_L2,3)
        margin=20
        safe[:margin,:]=0;safe[-margin:,:]=0;safe[:,:margin]=0;safe[:,-margin:]=0
        damaged=image.copy();support=np.zeros(face.shape,np.uint8);points=[]
        for _ in range(3):
            y,x=np.unravel_index(safe.argmax(),safe.shape)
            if safe[y,x]<10:break
            points.append((int(x),int(y)))
            p=np.zeros(face.shape,np.uint8);cv2.circle(p,(int(x),int(y)),3,1,-1)
            damaged[p>0]*=.25
            cv2.circle(support,(int(x),int(y)),7,1,-1)
            cv2.circle(safe,(int(x),int(y)),45,0,-1)
        repaired=blemish_inpaint(runtime,damaged,100,params,mask=mask)
        if not np.isfinite(repaired).all() or repaired.shape!=image.shape:raise RuntimeError('Invalid repaired probe output')
        row=dict(id=ident,status='checked',source_sha256=gen.sha(path),natural_mae_u8=float(delta.mean()*255),
                 natural_p99_u8=float(np.quantile(delta,.99)*255),max_natural_u8=float(delta.max()*255),
                 changed_fraction=float((delta.max(2)>1/255).mean()),defect_fraction=float(hole.mean()),
                 exact_preservation_outside_support=preserved,synthetic_points=points)
        if points:
            roi=support>0
            before=float(np.abs(damaged-image)[roi].mean());after=float(np.abs(repaired-image)[roi].mean())
            row.update(synthetic_before_mae=before,synthetic_after_mae=after,synthetic_improvement=1-after/max(before,1e-12))
        rows.append(row)
        if len(natural_visuals)<12:
            natural_visuals.append(visual_row([image,prediction,np.clip(delta*12,0,1)],
                                  [ident+' 输入','祛斑教师 · 程度100','绝对变化 ×12']))
            synthetic_visuals.append(visual_row([image,damaged,repaired],
                                    [ident+' 未加斑','人工注入3px暗斑','祛斑教师100修复']))
        if (j+1)%8==0:print(f'{j+1}/{len(picks)} checked, elapsed {time.monotonic()-t0:.1f}s',flush=True)
    checked=[r for r in rows if r['status']=='checked']
    synthetic=[r for r in checked if r['synthetic_points']]
    improved=sum(r['synthetic_improvement']>=.2 for r in synthetic)
    summary=dict(scope='FFHQ512 RGB engineering detect+LaMa teacher; no human retouched GT; synthetic dark spots only',
                 degree=100,count=len(checked),synthetic_count=len(synthetic),synthetic_fraction_improved20=improved/max(1,len(synthetic)),
                 synthetic_mean_improvement=float(np.mean([r['synthetic_improvement'] for r in synthetic])) if synthetic else None,
                 mean_natural_change_u8=float(np.mean([r['natural_mae_u8'] for r in checked])),
                 max_natural_changed_fraction=max(r['changed_fraction'] for r in checked),
                 outside_support_exact=all(r['exact_preservation_outside_support'] for r in checked),
                 teacher_signatures={k:v['signature'] for k,v in gen.teacher_contract(['blemish'],512).items()},
                 criteria={'finite_same_shape':True,'outside_support_exact':True,'synthetic_fraction_improved20_at_least':.75},
                 numeric_check_passed=bool(synthetic) and improved/len(synthetic)>=.75,
                 visual_review='pending',elapsed_seconds=time.monotonic()-t0,images=rows)
    (dest/'qualification.json').write_text(json.dumps(summary,indent=2))
    sheet(natural_visuals,dest/'natural.jpg');sheet(synthetic_visuals,dest/'synthetic.jpg')
    print(json.dumps({k:v for k,v in summary.items() if k!='images'},indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--src',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--count',type=int,default=64)
    p.add_argument('--gpu',type=int,choices=[0,1],default=1)
    args=p.parse_args();cv2.setNumThreads(2);run(args)

if __name__=='__main__':main()
