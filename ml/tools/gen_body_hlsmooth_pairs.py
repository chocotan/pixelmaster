#!/usr/bin/env python3
"""Generate fixed512 body high/low-frequency degree100 engineering reference pairs.

Uses recovered shader kernels and host graph, not Face135 or a substitute bilateral
library. Exact texture sampling/temporary format parity is unqualified; this batch
must be reviewed before training. Business defaults high30/low40 are fixed.
"""
import argparse,json,sys,time
from pathlib import Path
import cv2,numpy as np
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
import gen_pairs_gpu as gen
from turing_sdk.body_hlsmooth import body_hlsmooth_teacher,BODY_HLSMOOTH_CONTRACT
from turing_sdk.runtime import imread_rgb


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--body-pairs',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=12)
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2)
 payload=dict(schema=2,preset='body_hlsmooth',size=512,params={'degree':100,'body_hlsmooth':100,'high_ui':30,'low_ui':40},
              source_sha256={k:gen.sha(ROOT/'turing_sdk'/(k+'.py')) for k in ['body_hlsmooth','runtime']},
              models={},generator_sha256=gen.sha(Path(__file__)),kernel_contract=BODY_HLSMOOTH_CONTRACT,
              parent_body_pairs_manifest={'path':str((a.body_pairs/'manifest.json').resolve()),'sha256':gen.sha(a.body_pairs/'manifest.json')},
              mask_adaptation='uses stored engineering body blend mask as ET bodymask; original body producer unqualified',
              qualification='recovered original kernels/host, explicit linear-clamp float32 adaptation; not original GUI certification')
 entry={'contract':payload,'signature':gen.digest(payload)};gen.atomic_json(a.out/'manifest.json',{'schema':2,'teachers':{'body_hlsmooth':entry}})
 paths=sorted((a.body_pairs/'commits').glob('*.json'))
 if a.limit:paths=paths[:a.limit]
 panels=[];rows=[];started=time.monotonic();font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18)
 for i,p in enumerate(paths,1):
  parent=json.loads(p.read_text());key=p.stem
  for rel,expected in parent['artifacts'].items():
   if gen.sha(a.body_pairs/rel)!=expected:raise ValueError('Parent artifact hash mismatch')
  rgb=imread_rgb(a.body_pairs/f'body_neutral_gray/input/{key}.png');source=rgb.astype(np.float32)/255
  mask=cv2.imread(str(a.body_pairs/f'masks/{key}.png'),0).astype(np.float32)/255
  t=time.monotonic();target=body_hlsmooth_teacher(source,mask,100);elapsed=time.monotonic()-t
  if not np.array_equal(target[mask==0],source[mask==0]):raise ValueError('Body filter changed background')
  if not np.isfinite(target).all() or target.min()<0 or target.max()>1:raise ValueError('Invalid reference output')
  data={f'body_hlsmooth/input/{key}.png':rgb,f'body_hlsmooth/target/{key}.png':np.rint(target*255).astype(np.uint8),f'masks/{key}.png':np.rint(mask*255).astype(np.uint8)}
  hashes={}
  for rel,img in data.items():gen.atomic_png(a.out/rel,img);hashes[rel]=gen.sha(a.out/rel)
  rec=dict(schema=2,status='complete',source=parent['source'],source_sha256=parent['source_sha256'],source_group_id='source-sha256--'+parent['source_sha256'],parent_commit={'path':str(p.resolve()),'sha256':gen.sha(p)},teacher_signatures={'body_hlsmooth':entry['signature']},shape=[512,512,3],artifacts=hashes)
  gen.atomic_json(a.out/'commits'/(key+'.json'),rec)
  delta=np.abs(target-source);rows.append({'id':key,'seconds':elapsed,'mae_to_source_u8':float(delta.mean()*255),'max_to_source_u8':float(delta.max()*255),'zero_mask_max_abs':0})
  if len(panels)<12:
   arr=np.rint(np.clip(np.hstack([source,target,np.clip(delta*8,0,1)]),0,1)*255).astype(np.uint8)
   im=Image.fromarray(arr).resize((1152,384),Image.Resampling.LANCZOS);panel=Image.new('RGB',(1152,420),(20,24,30));panel.paste(im,(0,36))
   ImageDraw.Draw(panel).text((8,6),'Body HLSmooth100 | 输入 / 原核工程参考(high30 low40) / 变化x8',font=font,fill=(244,247,250));panels.append(panel)
  print(i,'/',len(paths),'body HLSmooth reference',round(elapsed,2),'s/image',flush=True)
 if panels:
  grid=Image.new('RGB',(1152,420*len(panels)))
  for j,panel in enumerate(panels):grid.paste(panel,(0,j*420))
  grid.save(a.out/'teacher_contact.jpg',quality=94)
 summary={'complete':len(rows),'images':rows,'seconds':time.monotonic()-started,'visual_review':'pending','scope':'fixed512 original-kernel numerical reference; masks/sampler/temporary format adapted'}
 gen.atomic_json(a.out/'generation_summary.json',summary);print('Body HLSmooth reference batch complete',len(rows),'visual review pending',flush=True)

if __name__=='__main__':main()
