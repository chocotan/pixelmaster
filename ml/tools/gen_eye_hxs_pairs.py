#!/usr/bin/env python3
"""Generate source-grouped single-eye degree100 HXS pairs from existing FFHQ eye inputs.

Engineering mask only: full aligned source -> RGB512 SegNeXt22(mean/std from
PixelMaster parser.rs), soft white4+5 times(1-soft iris19+20), clipped to actual
68-point eye polygon; categorical iris pixels have EXACT zero allowance. This is
not the unrecovered original WholeMask producer. Original source/input files are
never recropped or changed. Run through a DSH managed job; this CLI does not launch
background daemons or training itself. Use --limit-eyes100 for the initial review.
"""
from __future__ import annotations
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

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
from gen_pairs_gpu import atomic_json,atomic_png,sha,digest,pending,configure_device
from turing_sdk.eye_hxs import teacher_eye,EYE_HXS_CONTRACT
from turing_sdk.runtime import Runtime
from turing_sdk.models import get

PRESET='eye_hxs'
DEFAULT_PARSER=ROOT.parent / 'models/face_parsing_segnext22.onnx'
PARSER_SOURCE=ROOT.parent / 'rust/pm-ai/src/parser.rs'
MEAN=np.array([123.675,116.28,103.53],np.float32)
STD=np.array([58.395,57.12,57.375],np.float32)


def read_rgb(path):
    if pending(path):raise ValueError('pending input/source '+str(path))
    a=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
    if a is None:raise ValueError('invalid input image '+str(path))
    return cv2.cvtColor(a,cv2.COLOR_BGR2RGB)


def parser_input(source):
    if source.ndim!=3 or source.shape[2]!=3 or source.dtype!=np.uint8:
        raise ValueError('parser source must be uint8 RGB')
    resized=cv2.resize(source,(512,512),interpolation=cv2.INTER_LINEAR)
    x=(resized.astype(np.float32)-MEAN)/STD
    return np.ascontiguousarray(x.transpose(2,0,1)[None])


def parser_planes(logits):
    a=np.asarray(logits)
    if a.ndim!=4 or a.shape[0]!=1 or a.shape[1]!=22 or min(a.shape[2:])<1 or not np.isfinite(a).all():
        raise ValueError('SegNeXt22 requires finite 1x22xHxW logits')
    a=a[0].astype(np.float32);a=a-a.max(axis=0,keepdims=True)
    prob=np.exp(a);prob/=prob.sum(axis=0,keepdims=True)
    hard=np.argmax(a,axis=0)
    return dict(white=prob[4]+prob[5],iris=prob[19]+prob[20],
                hard_iris=((hard==19)|(hard==20)).astype(np.uint8))


def eye_allow_mask(planes,source_hw,rect_xywh,polygon68,out_hw=(256,256)):
    """Sample parser planes using pixel-center full-source coordinates, then polygon.

    native=(out_pixel+.5)*native_crop_extent/out_extent+origin-.5
    parser=(native+.5)*parser_extent/source_extent-.5
    HIGH output ALLOWS. Class19/20 categorical iris and polygon exterior are zero.
    """
    sh,sw=map(int,source_hw);oh,ow=map(int,out_hw)
    x,y,w,h=map(int,rect_xywh)
    if min(sh,sw,oh,ow,w,h)<1 or x<0 or y<0 or x+w>sw or y+h>sh:
        raise ValueError('eye rect outside full source')
    poly=np.asarray(polygon68,dtype=np.float64)
    if poly.shape!=(6,2) or not np.isfinite(poly).all():raise ValueError('expected actual six-point eye polygon')
    ph,pw=planes['white'].shape
    if any(np.asarray(planes[n]).shape!=(ph,pw) for n in ('iris','hard_iris')):
        raise ValueError('parser plane shape mismatch')
    for n in ('white','iris'):
        p=np.asarray(planes[n])
        if not np.isfinite(p).all() or p.min()<0 or p.max()>1+1e-6:raise ValueError('invalid probability plane')
    mx=((x+(np.arange(ow,dtype=np.float32)+.5)*w/ow)*pw/sw-.5)
    my=((y+(np.arange(oh,dtype=np.float32)+.5)*h/oh)*ph/sh-.5)
    mapx,mapy=np.meshgrid(mx,my)
    sample=lambda a,kind:cv2.remap(np.asarray(a),mapx,mapy,kind,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    white=sample(planes['white'].astype(np.float32),cv2.INTER_LINEAR)
    iris=sample(planes['iris'].astype(np.float32),cv2.INTER_LINEAR)
    hard=sample(planes['hard_iris'].astype(np.uint8),cv2.INTER_NEAREST)>0
    local=(poly-np.array([x,y]))*np.array([ow/w,oh/h])
    polygon=np.zeros((oh,ow),np.uint8)
    cv2.fillPoly(polygon,[np.rint(local).astype(np.int32)],1,lineType=cv2.LINE_8)
    allow=white*(1-iris)*polygon
    allow[hard]=0
    if not np.isfinite(allow).all() or allow.min()<0 or allow.max()>1+1e-6:
        raise ValueError('nonfinite/out-of-range engineered mask')
    # Values are class probabilities; only tiny float softmax roundoff is bounded.
    allow=np.minimum(allow,1).astype(np.float32)
    return allow[...,None],hard,polygon


def discover(src,limit_eyes=0):
    src=Path(src).resolve();groups={};ids=set()
    for p in sorted((src/'records').glob('*.json')):
        rec=json.loads(p.read_text());key=rec['id'];group=rec['source_group_id']
        if key in ids:raise ValueError('duplicate eye ID')
        ids.add(key)
        if (not isinstance(group,str) or not group or not isinstance(key,str)
                or '/' in key or '\\' in key or Path(rec['path']).is_absolute()):
            raise ValueError('invalid source group or relative eye input')
        image=(src/rec['path']).resolve()
        if src not in image.parents or image.is_symlink():raise ValueError('input escapes source root')
        if rec['shape']!=[256,256,3]:raise ValueError('expected pre-existing256 eye input')
        rec=dict(rec,record_path=str(p),record_sha256=sha(p),input_path=str(image))
        groups.setdefault(group,[]).append(rec)
    chosen=[];n=0
    for group,records in sorted(groups.items()):
        if limit_eyes and n+len(records)>limit_eyes:break
        chosen.append((group,records));n+=len(records)
    if not chosen:raise ValueError('no complete source groups fit limit-eyes')
    return chosen


def make_contract(src,groups,parser_path):
    index=[{'id':rec['id'],'source_group_id':group,'record_sha256':rec['record_sha256'],
            'input_sha256':rec['sha256'],'source_sha256':rec['source_sha256']}
           for group,records in groups for rec in records]
    code={'eye_hxs':sha(ROOT/'turing_sdk/eye_hxs.py'),'runtime':sha(ROOT/'turing_sdk/runtime.py'),
          'generator':sha(Path(__file__)),'parser_rust':sha(PARSER_SOURCE)}
    payload=dict(schema=2,preset=PRESET,size=256,params={PRESET:100},
        models={'hxs':sha(get('hxs').path),'engineering_parser22':sha(parser_path)},
        source_sha256=code,eye_hxs_contract=EYE_HXS_CONTRACT,
        source_inputs=str(Path(src).resolve()),inputs_index=index,inputs_index_sha256=digest(index),
        output_quantization='round-to-uint8-png',
        adaptation={'input':'existing256 eye crop, not regenerated','degree':100,
            'parser':'full original aligned source resized512 bilinear RGB; float32 NCHW',
            'parser_mean':MEAN.tolist(),'parser_std':STD.tolist(),'parser_output':'softmax22',
            'white_classes':[4,5],'iris_classes':[19,20],
            'allowance':'soft(white4+5)*(1-soft(iris19+20))*sixpointpolygon; argmax19/20 hardzero',
            'skin_mask':'1-allowance (high protects), full_mask1',
            'mask_coords':'pixel-center mapping full source to parser plane and nativecrop to256; hard iris nearest',
            'group_split':'source_group_id from originalFFHQ; both eyes stay same train/val group',
            'qualification':'engineering eye mask, not recovered original WholeMask or GUI parity'})
    return dict(signature=digest(payload),contract=payload)


class Generator:
    def __init__(self,src,out,entry,parser_path,provider,parser_factory=None,runtime_factory=None):
        self.src,self.out=Path(src),Path(out);self.entry=entry;self.parser_path=Path(parser_path)
        self.provider=provider;self.local=threading.local()
        self.parser_factory=parser_factory;self.runtime_factory=runtime_factory

    def workers(self):
        if not hasattr(self.local,'parser'):
            if self.parser_factory:self.local.parser=self.parser_factory()
            else:
                import onnxruntime as ort
                so=ort.SessionOptions();so.intra_op_num_threads=2;so.log_severity_level=3
                self.local.parser=ort.InferenceSession(str(self.parser_path),so,providers=[self.provider]+(['CPUExecutionProvider'] if self.provider!='CPUExecutionProvider' else []))
            self.local.rt=self.runtime_factory() if self.runtime_factory else Runtime(threads=2,provider=self.provider)
            if self.provider=='CUDAExecutionProvider':
                if self.provider not in self.local.parser.get_providers() or self.provider not in self.local.rt.session('hxs').get_providers():
                    raise RuntimeError('explicit CUDA initialization failed; no silent CPU fallback')
        return self.local.parser,self.local.rt

    def complete(self,rec):
        path=self.out/'commits'/(rec['id']+'.json')
        if not path.exists():return False
        old=json.loads(path.read_text())
        if old['teacher_signatures']!={PRESET:self.entry['signature']} or old['source_sha256']!=rec['source_sha256'] or old['source_group_id']!=rec['source_group_id']:
            raise ValueError('committed eye provenance changed; use new version')
        return bool(old['artifacts']) and all((self.out/p).is_file() and sha(self.out/p)==h for p,h in old['artifacts'].items())

    def group(self,item):
        group,records=item
        source_paths={r['source'] for r in records};source_hashes={r['source_sha256'] for r in records}
        if len(source_paths)!=1 or len(source_hashes)!=1:raise ValueError('one group must have one originalFFHQ source')
        source_path=Path(next(iter(source_paths)));source_hash=next(iter(source_hashes))
        if sha(source_path)!=source_hash:raise ValueError('original source hash mismatch')
        pending_records=[r for r in records if not self.complete(r)]
        if not pending_records:return [{'status':'resumed','id':r['id']} for r in records]
        source=read_rgb(source_path);parser,rt=self.workers()
        logits=parser.run(None,{parser.get_inputs()[0].name:parser_input(source)})[0]
        planes=parser_planes(logits);results=[]
        for rec in records:
            if self.complete(rec):results.append({'status':'resumed','id':rec['id']});continue
            if sha(rec['record_path'])!=rec['record_sha256'] or sha(rec['input_path'])!=rec['sha256']:
                raise ValueError('eye record/input hash mismatch')
            rgb=read_rgb(rec['input_path'])
            if list(rgb.shape)!=rec['shape']:raise ValueError('existing eye input shape mismatch')
            mask,hard_iris,polygon=eye_allow_mask(planes,source.shape[:2],rec['native_crop_xywh'],rec['eye_polygon68'])
            x=rgb.astype(np.float32)/255
            y=teacher_eye(rt,x,skin_mask=1-mask,full_mask=1,degree=100)
            if y.shape!=x.shape or not np.isfinite(y).all() or y.min()<0 or y.max()>1:
                raise ValueError('HXS teacher output violates shape/finite/range; do not clip')
            delta=np.abs(y-x)
            protected=mask[...,0]==0
            if np.any(y[protected]!=x[protected]):raise ValueError('protected pixel changed')
            target=np.rint(y*255).astype(np.uint8)
            artifacts={f'{PRESET}/input/{rec["id"]}.png':rgb,
                       f'{PRESET}/target/{rec["id"]}.png':target,
                       f'masks/{rec["id"]}.png':np.rint(mask[...,0]*255).astype(np.uint8),
                       f'iris_masks/{rec["id"]}.png':hard_iris.astype(np.uint8)*255}
            hashes={}
            for rel,array in artifacts.items():atomic_png(self.out/rel,array);hashes[rel]=sha(self.out/rel)
            record=dict(schema=2,status='complete',source=str(source_path),source_sha256=source_hash,
                source_group_id=group,input_record_path=rec['record_path'],input_record_sha256=rec['record_sha256'],
                teacher_signatures={PRESET:self.entry['signature']},shape=list(rgb.shape),artifacts=hashes,
                changed_npix=int((np.max(np.abs(target.astype(np.int16)-rgb.astype(np.int16)),axis=2)>1).sum()),
                changed_float_npix=int((delta.max(axis=2)>1/255).sum()),
                mean_change_u8=float(delta.mean()*255),allowance_mean=float(mask.mean()),
                allow_npix=int((mask[...,0]>.01).sum()),iris_protected_npix=int(hard_iris.sum()),
                iris_protected_max_u8=float(delta[hard_iris].max()*255) if hard_iris.any() else 0,
                polygon_outside_max_u8=float(delta[polygon==0].max()*255) if np.any(polygon==0) else 0,
                geometry={'native_crop_xywh':rec['native_crop_xywh'],'eye_polygon68':rec['eye_polygon68']})
            if sha(rec['record_path'])!=rec['record_sha256'] or sha(rec['input_path'])!=rec['sha256'] or sha(source_path)!=source_hash:
                raise ValueError('source/input changed during eye generation')
            for name,path in [('eye_hxs',ROOT/'turing_sdk/eye_hxs.py'),('runtime',ROOT/'turing_sdk/runtime.py'),('generator',Path(__file__)),('parser_rust',PARSER_SOURCE)]:
                if sha(path)!=self.entry['contract']['source_sha256'][name]:raise ValueError('teacher/generator source changed')
            atomic_json(self.out/'commits'/(rec['id']+'.json'),record)
            results.append(dict(status='ok',id=rec['id'],changed_npix=record['changed_npix'],allowance_mean=record['allowance_mean']))
        return results


def contact_sheet(out,ids):
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18)
    rows=[]
    for key in ids[:12]:
        inp=read_rgb(out/PRESET/'input'/(key+'.png'));target=read_rgb(out/PRESET/'target'/(key+'.png'))
        mask=cv2.imread(str(out/'masks'/(key+'.png')),cv2.IMREAD_GRAYSCALE)
        row=Image.new('RGB',(768,290),(20,24,30));draw=ImageDraw.Draw(row)
        for i,(a,label) in enumerate([(inp,'原眼ROI'),(target,'HXS教师100'),(np.repeat(mask[...,None],3,2),'工程眼白允许mask')]):
            row.paste(Image.fromarray(a),(i*256,34));draw.text((i*256+5,7),label,font=font,fill='white')
        rows.append(row)
    if rows:
        canvas=Image.new('RGB',(768,290*len(rows)))
        for i,row in enumerate(rows):canvas.paste(row,(0,i*290))
        canvas.save(out/'contact.jpg',quality=95,subsampling=0)


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--src-inputs',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--parser-model',type=Path,default=DEFAULT_PARSER)
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda');p.add_argument('--gpu',choices=['0','1'],default='1')
    p.add_argument('--workers',type=int,default=1);p.add_argument('--limit-eyes',type=int,default=100)
    a=p.parse_args(argv)
    if a.workers<1 or a.limit_eyes<0:raise ValueError('workers>=1 and limit-eyes>=0 required')
    groups=discover(a.src_inputs,a.limit_eyes);entry=make_contract(a.src_inputs,groups,a.parser_model)
    provider=configure_device(a.device,a.gpu);out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'.generation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest={'schema':2,'teachers':{PRESET:entry},'source_inputs':str(a.src_inputs.resolve())}
        path=out/'manifest.json'
        if path.exists():
            if json.loads(path.read_text())!=manifest:raise ValueError('immutable eye teacher/input index mismatch; new output required')
        else:atomic_json(path,manifest)
        gen=Generator(a.src_inputs,out,entry,a.parser_model,provider)
        results=[];started=time.monotonic()
        with ThreadPoolExecutor(max_workers=a.workers) as pool:
            for index,rows in enumerate(pool.map(gen.group,groups),1):
                results.extend(rows)
                if index%10==0 or index==len(groups):print(f'{index}/{len(groups)} sourcegroups {len(results)} eyes elapsed={time.monotonic()-started:.1f}s',flush=True)
        ids=[r['id'] for r in results]
        commits=[json.loads((out/'commits'/(key+'.json')).read_text()) for key in ids]
        summary={'schema':1,'preset':PRESET,'degree':100,'eyes':len(ids),'source_groups':len(groups),
            'teacher_signature':entry['signature'],'nonzero_effect_eyes':sum(r['changed_npix']>0 for r in commits),
            'identity_eyes':sum(r['changed_npix']==0 for r in commits),'mean_change_u8':float(np.mean([r['mean_change_u8'] for r in commits])),
            'iris_protected_max_u8':max(r['iris_protected_max_u8'] for r in commits),
            'polygon_outside_max_u8':max(r['polygon_outside_max_u8'] for r in commits),
            'scope':'engineering SegNeXt22 eye-white masks + actual opaqueShader705pass1, NOT originalGUI mask producer',
            'elapsed_seconds':time.monotonic()-started,'visual_review':'pending'}
        contact_sheet(out,ids);atomic_json(out/'generation_summary.json',summary)
        print(json.dumps(summary,indent=2),flush=True)
    return 0


if __name__=='__main__':raise SystemExit(main())
