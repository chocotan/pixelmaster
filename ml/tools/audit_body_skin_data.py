#!/usr/bin/env python3
"""Audit available ordinary-photo body-skin coverage for future body teachers.

Uses recovered skin-body/full/face matting only to rank candidate inputs. This does
not prove those masks equal original body workflow masks and does not generate GT.
Human inspection is required before a candidate is accepted for body training.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from turing_sdk.runtime import Runtime,run_dynamic,imread_rgb
from turing_sdk.models import get

LOCAL=threading.local()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--limit',type=int,default=512);p.add_argument('--workers',type=int,default=2)
    a=p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':raise ValueError('Explicit physical GPU1 required')
    import onnxruntime as ort
    if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('CUDA provider unavailable')
    a.out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2)
    files=sorted(f for f in a.src.rglob('*') if f.is_file() and f.suffix.lower() in ('.jpg','.jpeg','.png') and '__MACOSX' not in f.parts)
    if a.limit:
        rng=np.random.default_rng(20261130)
        files=[files[i] for i in sorted(rng.choice(len(files),min(a.limit,len(files)),replace=False))]
    def work(path):
        if not hasattr(LOCAL,'rt'):LOCAL.rt=Runtime(threads=2,provider='CUDAExecutionProvider')
        try:
            rgb=imread_rgb(path);h,w=rgb.shape[:2];scale=512/max(h,w)
            x=cv2.resize(rgb,(max(32,round(w*scale)),max(32,round(h*scale))),interpolation=cv2.INTER_AREA).astype(np.float32)/255
            masks={key:run_dynamic(LOCAL.rt,key,x,max_side=None)[...,0] for key in ('skin_body_seg','skin_full_seg','skin_face_seg')}
            body=masks['skin_body_seg'];high=body>.8
            if high.any():
                yy,xx=np.where(high);box=[int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)]
            else:box=None
            stats=dict(path=str(path.resolve()),relative_path=str(path.relative_to(a.src)),source_sha256=sha(path),source_shape=[h,w,3],audit_shape=list(x.shape),body_fraction=float(body.mean()),body_confident_fraction=float(high.mean()),full_skin_fraction=float(masks['skin_full_seg'].mean()),face_skin_fraction=float(masks['skin_face_seg'].mean()),body_bbox_xyxy=box)
            if stats['body_confident_fraction']>=.015 and high.sum()>=1500:
                preview=Image.fromarray(rgb);preview.thumbnail((384,384))
                body_preview=cv2.resize(body,(preview.width,preview.height),interpolation=cv2.INTER_LINEAR)
                pixels=np.asarray(preview).copy();overlay=pixels.astype(np.float32)*.45
                overlay[:,:,1]+=body_preview*140
                stats['_preview']=np.hstack([pixels,np.clip(overlay,0,255).astype(np.uint8)])
                stats['candidate']=True
            else:stats['candidate']=False
            return stats
        except Exception as e:return dict(path=str(path),error=repr(e),candidate=False)
    rows=[];previews=[];started=time.monotonic()
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        futures=[ex.submit(work,f) for f in files]
        for i,f in enumerate(as_completed(futures),1):
            row=f.result();preview=row.pop('_preview',None)
            if preview is not None and len(previews)<12:previews.append((row['relative_path'],preview))
            rows.append(row)
            if i%50==0:print(i,'/',len(files),'candidates',sum(x['candidate'] for x in rows),'seconds',round(time.monotonic()-started,1),flush=True)
    rows.sort(key=lambda x:x['path'])
    report=dict(scope='candidate body-skin input selection only; no original-workflow mask or target qualification',source=str(a.src.resolve()),checked=len(rows),candidate_count=sum(x['candidate'] for x in rows),errors=sum('error' in x for x in rows),model_hashes={k:sha(get(k).path) for k in ('skin_body_seg','skin_full_seg','skin_face_seg')},criteria={'body_confident_threshold':.8,'body_confident_fraction_min':.015,'body_pixels_min':1500,'image_long_side':512},elapsed_seconds=time.monotonic()-started,images=rows)
    (a.out/'coverage.json').write_text(json.dumps(report,indent=2))
    (a.out/'candidate_paths.json').write_text(json.dumps([r['path'] for r in rows if r['candidate']],indent=2))
    if previews:
        font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',16)
        panels=[]
        for label,arr in previews:
            im=Image.fromarray(arr);panel=Image.new('RGB',(768,424),(22,26,32))
            panel.paste(im,(0,40));ImageDraw.Draw(panel).text((8,9),label[:65]+' | source + body mask overlay',font=font,fill=(240,245,250));panels.append(panel)
        sheet=Image.new('RGB',(1536,424*((len(panels)+1)//2)),(22,26,32))
        for i,panel in enumerate(panels):sheet.paste(panel,((i%2)*768,(i//2)*424))
        sheet.save(a.out/'candidate_contact.jpg',quality=92)
    print(json.dumps({k:v for k,v in report.items() if k!='images'},indent=2),flush=True)

if __name__=='__main__':main()
