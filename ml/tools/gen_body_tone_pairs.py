#!/usr/bin/env python3
"""Generate native two-stage BodySkinUnify degree100 engineering target candidates.

Reuses verified exposed-limb body inputs, independently obtains SKIN_FULL conditioning
in the original scene, then native4ch/LUT twice and recovered shader1119 outside blend.
C0/C1/C2 are ordinary RGB, an explicit color-domain adapter rather than GUI parity.
"""
import argparse,json,sys,time
from pathlib import Path
import cv2,numpy as np,onnxruntime as ort
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
import gen_pairs_gpu as gen
from turing_sdk.runtime import Runtime,run_dynamic,imread_rgb
from turing_sdk.body_tone import NativeBodySkinUnify,MODEL_PATH,MODEL_SHA256
from turing_sdk.models import get


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--body-pairs',type=Path,required=True)
 p.add_argument('--out',type=Path,required=True);p.add_argument('--limit',type=int,default=12)
 p.add_argument('--gpu',choices=['0','1'],default='1');a=p.parse_args();provider=gen.configure_device('cuda',a.gpu)
 a.out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2)
 if gen.sha(MODEL_PATH)!=MODEL_SHA256:raise ValueError('Native model hash mismatch')
 so=ort.SessionOptions();so.intra_op_num_threads=2;so.log_severity_level=3
 session=ort.InferenceSession(str(MODEL_PATH),so,providers=[provider,'CPUExecutionProvider'])
 native=NativeBodySkinUnify(session=session);rt=Runtime(threads=2,provider=provider)
 payload=dict(schema=2,preset='body_skin_unify',size=512,params={'degree':100,'body_skin_unify':100,'twice_alpha':1},
   source_sha256={k:gen.sha(ROOT/'turing_sdk'/(k+'.py')) for k in ['body_tone','runtime']},generator_sha256=gen.sha(Path(__file__)),
   models={'native_body_skin_unify_v17':MODEL_SHA256,'skin_full_seg':gen.sha(get('skin_full_seg').path)},
   source_pairs_manifest_sha256=gen.sha(a.body_pairs/'manifest.json'),
   mathematics='two native LUT stages; intermediate small8U truncate, final float first-color->LUT2 truncate; shader1119 .002delta control deadzone, sat3bodyMask timesfullmask timesdegree/100',
   mask_adaptation='SKIN_FULL SDK32 scene-resize/crop conditional channel; body/full intersector stored mask frombody229 source set; outerfull1/FullIntensity1, original textures/producers unqualified',
   channel_order='RGBengineering',scope='candidate teacher requires real-image visual review; no original GUI parity')
 entry=dict(contract=payload,signature=gen.digest(payload));gen.atomic_json(a.out/'manifest.json',dict(schema=2,teachers={'body_skin_unify':entry}))
 records=sorted((a.body_pairs/'commits').glob('*.json'))
 if a.limit:records=records[:a.limit]
 panels=[];stats=[];font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18);start=time.monotonic()
 for i,commit in enumerate(records,1):
  old=json.loads(commit.read_text());key=commit.stem;source=Path(old['source'])
  if gen.sha(source)!=old['source_sha256']:raise ValueError('Original scene changed')
  for rel,expected in old['artifacts'].items():
   if gen.sha(a.body_pairs/rel)!=expected:raise ValueError('Input body-pair hash changed')
  rgb=imread_rgb(source);h,w=rgb.shape[:2];scale=512/max(h,w)
  scene=cv2.resize(rgb,(max(32,round(w*scale)),max(32,round(h*scale))),interpolation=cv2.INTER_AREA).astype(np.float32)/255
  full=run_dynamic(rt,'skin_full_seg',scene,max_side=None)[...,0]
  x,y,extent,_=old['crop_native_xywh'];sx=w/scene.shape[1];sy=h/scene.shape[0]
  x0=max(0,int(x/sx));y0=max(0,int(y/sy));x1=min(full.shape[1],int(np.ceil((x+extent)/sx)));y1=min(full.shape[0],int(np.ceil((y+extent)/sy)))
  condition=cv2.resize(full[y0:y1,x0:x1],(512,512),interpolation=cv2.INTER_LINEAR)
  rgb=imread_rgb(a.body_pairs/f'body_neutral_gray/input/{key}.png');s=rgb.astype(np.float32)/255
  m=cv2.imread(str(a.body_pairs/f'masks/{key}.png'),0).astype(np.float32)/255
  d=native.process(s,condition,channel_order='RGBengineering')
  # R=(D-S)/2+.5; exact neutral check on R, then LL reconstruct D.
  control=(d-s)*.5+.5;neutral=np.all(np.abs(control-.5)<.002,axis=2,keepdims=True)
  layer=np.where(neutral,s,np.clip(s+2*control-1,0,1))
  weight=np.clip(3*m,0,1)[...,None]
  target=s+weight*(layer-s)
  if not np.isfinite(target).all() or target.min()<0 or target.max()>1:raise ValueError('Bad teacher endpoint')
  artifacts={f'body_skin_unify/input/{key}.png':rgb,f'body_skin_unify/target/{key}.png':np.rint(target*255).astype(np.uint8),f'masks/{key}.png':np.rint(m*255).astype(np.uint8),f'conditioning/{key}.png':np.rint(condition*255).astype(np.uint8)}
  hashes={}
  for rel,img in artifacts.items():gen.atomic_png(a.out/rel,img);hashes[rel]=gen.sha(a.out/rel)
  row=dict(schema=2,status='complete',source=str(source),source_sha256=old['source_sha256'],source_group_id=old['source_group_id'],teacher_signatures={'body_skin_unify':entry['signature']},shape=list(rgb.shape),artifacts=hashes)
  gen.atomic_json(a.out/'commits'/(key+'.json'),row)
  delta=np.abs(target-s);stats.append(dict(id=key,mean_change_u8=float(delta.mean()*255),max_change_u8=float(delta.max()*255),background_error=float(delta[m==0].max()) if (m==0).any() else 0))
  if len(panels)<12:
   arr=np.rint(np.clip(np.hstack([s,target,np.clip(delta*8,0,1)]),0,1)*255).astype(np.uint8)
   im=Image.fromarray(arr).resize((1152,384),Image.Resampling.LANCZOS);panel=Image.new('RGB',(1152,420),(20,24,30));panel.paste(im,(0,36));ImageDraw.Draw(panel).text((8,6),'BodySkinUnify100 | 输入 / 两阶段LUT教师 / 变化x8',font=font,fill=(240,245,250));panels.append(panel)
  if i%5==0:print(i,'/',len(records),'native body-tone pairs',round(time.monotonic()-start,1),'s',flush=True)
 if panels:
  sheet=Image.new('RGB',(1152,420*len(panels)))
  for i,panel in enumerate(panels):sheet.paste(panel,(0,i*420))
  sheet.save(a.out/'teacher_contact.jpg',quality=94)
 gen.atomic_json(a.out/'generation_summary.json',dict(complete=len(stats),images=stats,elapsed_seconds=time.monotonic()-start,visual_review='pending'))
 print('Body-tone candidate generation completed',len(stats),'images; visual qualification pending',flush=True)

if __name__=='__main__':main()
