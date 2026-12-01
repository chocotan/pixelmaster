#!/usr/bin/env python3
"""Prepare eye-region INPUT candidates, not retouch targets, from official FFHQ68 metadata.

The native workflow uses106 landmarks; these68-based crops are an explicitly named
engineering adaptation. Both eyes retain a source_group_id for grouped splitting.
"""
import argparse,json,sys
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
import gen_pairs_gpu as gen
from turing_sdk.runtime import imread_rgb


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--src',type=Path,required=True)
 p.add_argument('--metadata',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
 p.add_argument('--sources',type=int,default=3000);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);cv2.setNumThreads(2)
 meta=json.loads(a.metadata.read_text());files=sorted(a.src.rglob('*.png'))[:a.sources]
 records=[];errors=[]
 for i,path in enumerate(files,1):
  try:
   image=imread_rgb(path);h,w=image.shape[:2];item=meta[str(int(path.stem))]
   points=np.asarray(item['image']['face_landmarks'],np.float32)
   if points.shape!=(68,2) or [w,h]!=item['image']['pixel_size']:raise ValueError('Metadata size/landmark mismatch')
   group='ffhq--'+path.stem;sourcehash=gen.sha(path)
   for side,start in [('eye36',36),('eye42',42)]:
    eye=points[start:start+6];width=float(np.linalg.norm(eye[3]-eye[0]));opening=float((np.linalg.norm(eye[1]-eye[5])+np.linalg.norm(eye[2]-eye[4]))/(2*max(width,1e-6)))
    if width<20 or opening<.08:continue
    # Candidate crop, kept separate from native/teacher chip contract. Native crop
    # geometry will be reconstructed or intentionally adapted before targets are made.
    cx,cy=eye.mean(0);extent=int(max(32,min(width*2,min(h,w))))
    left=int(np.clip(cx-extent/2,0,w-extent));top=int(np.clip(cy-extent/2,0,h-extent))
    crop=cv2.resize(image[top:top+extent,left:left+extent],(256,256),interpolation=cv2.INTER_AREA)
    key=group+'--'+side;rel='inputs/'+key+'.png';gen.atomic_png(a.out/rel,crop)
    record=dict(id=key,source_group_id=group,source=str(path.resolve()),source_sha256=sourcehash,
                side68=side,eye_polygon68=eye.tolist(),native_crop_xywh=[left,top,extent,extent],
                opening_ratio=opening,path=rel,sha256=gen.sha(a.out/rel),shape=list(crop.shape),
                status='input_candidate_not_teacher_target')
    gen.atomic_json(a.out/'records'/(key+'.json'),record);records.append(record)
  except Exception as exc:errors.append({'path':str(path),'error':repr(exc)})
  if i%100==0:print(i,'/',len(files),'sources; eye input candidates',len(records),'errors',len(errors),flush=True)
 summary=dict(source=str(a.src.resolve()),sources_checked=len(files),candidate_eyes=len(records),
              group_count=len(set(x['source_group_id'] for x in records)),metadata_sha256=gen.sha(a.metadata),
              scope='68landmark256square eye input preparation only, no retouch targets, no native106ROI equivalence',
              split_rule='both eyes and all crops from each source_group_id stay in same train/val partition',errors=errors)
 gen.atomic_json(a.out/'preparation_manifest.json',summary);print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
