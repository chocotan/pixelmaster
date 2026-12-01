#!/usr/bin/env python3
"""Versioned FFHQ Face110 degree100 teacher pairs, not Body101 or All139.

Opaque recovered shader500 LL pass1 with strict allRGB .002 deadzone. Face mask
uses SDK24, whole aligned FFHQ is the ROI, brush/edge are1 (explicit adapters).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
from pathlib import Path
import sys
import threading
import time
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
import gen_pairs_gpu as gen
from turing_sdk.runtime import Runtime,run_dynamic
from turing_sdk.models import get
from turing_sdk.face_tone import face_tone_teacher


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--src',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=10000)
 p.add_argument('--workers',type=int,default=2);p.add_argument('--gpu',choices=['0','1'],default='0')
 a=p.parse_args();provider=gen.configure_device('cuda',a.gpu);cv2.setNumThreads(2)
 a.out.mkdir(parents=True,exist_ok=True);local=threading.local()
 payload=dict(schema=2,preset='face_skin_unify',size=512,params=dict(degree=100,face_skin_unify=100),
              source_sha256={k:gen.sha(ROOT/'turing_sdk'/(k+'.py')) for k in ['face_tone','runtime']},
              generator_sha256=gen.sha(Path(__file__)),models={k:gen.sha(get(k).path) for k in ['face_color','skin_face_seg']},
              contract='SDK110 Face_Color; opaque shader500 pass1 LL allRGB strict .002 neutral deadzone; mask*degree/100',
              adaptation='whole supplied FFHQ aligned512 ROI, SDK24 face mask, brush1 edge1, ordinary RGB; original texture/sRGB/mask/chip unknown',
              output_quantization='round-to-uint8-png')
 entry=dict(contract=payload,signature=gen.digest(payload));manifest=dict(schema=2,teachers={'face_skin_unify':entry},completion='commits/ID.json+artifact sha256')
 jobs=gen.discover(a.src,'*.png','ffhq',a.limit)
 with (a.out/'.generation.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  m=a.out/'manifest.json'
  if m.exists():
   if json.loads(m.read_text())!=manifest:raise ValueError('Teacher changed; use new output version')
  else:gen.atomic_json(m,manifest)
  def work(job):
   key,path=job;commit=a.out/'commits'/(key+'.json')
   try:
    sh=gen.sha(path)
    if commit.exists():
     old=json.loads(commit.read_text())
     if old['teacher_signatures']!={'face_skin_unify':entry['signature']} or old['source_sha256']!=sh:raise ValueError('Commit source/teacher mismatch')
     if old['status']=='skipped-skinless' or all(gen.sha(a.out/k)==v for k,v in old['artifacts'].items()):return 'resumed',key
    if not hasattr(local,'rt'):local.rt=Runtime(threads=2,provider=provider)
    rgb=gen.decode(path,512);x=rgb.astype(np.float32)/255
    mask=run_dynamic(local.rt,'skin_face_seg',x,max_side=None)
    record=dict(schema=2,source=str(path.resolve()),source_sha256=sh,source_group_id=key,teacher_signatures={'face_skin_unify':entry['signature']},shape=list(rgb.shape),artifacts={})
    if mask.mean()<.02:record['status']='skipped-skinless';state='skipped'
    else:
     y=face_tone_teacher(local.rt,x,100,mask=mask)
     if y.shape!=x.shape or not np.isfinite(y).all() or y.min()<0 or y.max()>1:raise ValueError('Teacher output invalid')
     artifacts={f'face_skin_unify/input/{key}.png':rgb,f'face_skin_unify/target/{key}.png':np.rint(y*255).astype(np.uint8),f'masks/{key}.png':np.rint(mask[...,0]*255).astype(np.uint8)}
     for rel,img in artifacts.items():gen.atomic_png(a.out/rel,img);record['artifacts'][rel]=gen.sha(a.out/rel)
     record['status']='complete';state='ok'
    if gen.pending(path) or gen.sha(path)!=sh:raise ValueError('Source changed before commit')
    gen.atomic_json(commit,record);return state,key
   except Exception as e:return 'error',key+': '+repr(e)
  stats=dict(ok=0,skipped=0,error=0,resumed=0);start=time.monotonic()
  with ThreadPoolExecutor(max_workers=a.workers) as pool:
   for i,(state,key) in enumerate(pool.map(work,jobs),1):
    stats[state]+=1
    if state=='error':print('ERROR',key,flush=True)
    if i%50==0 or i==len(jobs):print(i,'/',len(jobs),stats,'seconds',round(time.monotonic()-start,1),flush=True)
  gen.atomic_json(a.out/'generation_summary.json',dict(stats=stats,total=len(jobs),seconds=time.monotonic()-start))
  font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18);panels=[]
  for recordpath in sorted((a.out/'commits').glob('*.json'))[:16]:
   rec=json.loads(recordpath.read_text())
   if rec['status']!='complete':continue
   key=recordpath.stem
   s=cv2.cvtColor(cv2.imread(str(a.out/f'face_skin_unify/input/{key}.png')),cv2.COLOR_BGR2RGB)
   t=cv2.cvtColor(cv2.imread(str(a.out/f'face_skin_unify/target/{key}.png')),cv2.COLOR_BGR2RGB)
   d=np.clip(abs(t.astype(np.float32)-s.astype(np.float32))*8,0,255).astype(np.uint8)
   im=Image.fromarray(np.hstack([s,t,d])).resize((1152,384),Image.Resampling.LANCZOS)
   panel=Image.new('RGB',(1152,420),(20,24,30));panel.paste(im,(0,36));ImageDraw.Draw(panel).text((8,6),key+' | 原图 / 面部肤色统一100教师 / 变化x8',font=font,fill=(242,245,250));panels.append(panel)
  if panels:
   sheet=Image.new('RGB',(1152,420*len(panels)))
   for i,panel in enumerate(panels):sheet.paste(panel,(0,i*420))
   sheet.save(a.out/'teacher_contact.jpg',quality=94)
  print('Face110 targets complete',stats,flush=True)
  return int(stats['error']>0)

if __name__=='__main__':raise SystemExit(main())
