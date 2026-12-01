#!/usr/bin/env python3
"""Compare all three trained endpoint students with their exact saved engineering teachers.

Each operation starts independently from the same decoded image, at degree100.
No combined pipeline, skin recoloring, extra smoothing or beauty filters are added.
Actual outputs keep source dimensions; display contact sheets resize all columns alike.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
from turing_sdk.student import StudentEndpointModel
from turing_sdk.retouch import Params,TuringRetoucher
from turing_sdk.runtime import imread_rgb
from turing_sdk.models import get

MODELS={
 'blemish':('blemish-v6-strength100-effectcrop128-3080.onnx','祛斑祛痘'),
 'textured':('textured-v4-strength100-10k-5090.onnx','质感磨皮'),
 'neutral_gray':('neutral_gray-v4-strength100-10k-5090.onnx','面部中性灰'),
}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def save(path,array):
    pix=np.rint(np.clip(array,0,1)*255).astype(np.uint8)
    Image.fromarray(pix).save(path)


def metrics(a,b):
    e=np.abs(a-b);mse=float(np.mean((a-b)**2))
    return dict(mae_u8=float(e.mean()*255),p99_u8=float(np.quantile(e,.99)*255),
                max_u8=float(e.max()*255),psnr=float(-10*np.log10(max(mse,1e-12))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--provider',choices=['cpu','cuda'],default='cpu')
    parser.add_argument('--crop',nargs=4,type=int,metavar=('LEFT','TOP','RIGHT','BOTTOM'))
    args=parser.parse_args()
    out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    image=imread_rgb(args.source).astype(np.float32)/255
    height,width=image.shape[:2]
    # The FFC repair branch needs even deepest Fourier width (pad16, not merely8).
    # StudentEndpointModel uses the same edge-repeat16 context. The source itself
    # is never resized; crop the teacher result back after inference.
    teacher_image=np.pad(image,((0,(-height)%16),(0,(-width)%16),(0,0)),mode='edge')
    providers=['CPUExecutionProvider']
    if args.provider=='cuda':
        import os
        if os.environ.get('CUDA_VISIBLE_DEVICES')!='1':raise ValueError('Select physical GPU1 explicitly for this comparison')
        if 'CUDAExecutionProvider' not in ort.get_available_providers():raise RuntimeError('CUDA provider unavailable')
        providers=['CUDAExecutionProvider','CPUExecutionProvider']
    so=ort.SessionOptions();so.intra_op_num_threads=2;so.log_severity_level=3
    def factory(path,providers):
        actual=['CUDAExecutionProvider','CPUExecutionProvider'] if args.provider=='cuda' else ['CPUExecutionProvider']
        session=ort.InferenceSession(path,so,providers=actual)
        if args.provider=='cuda' and 'CUDAExecutionProvider' not in session.get_providers():raise RuntimeError('Student CUDA provider failed')
        return session
    teacher=TuringRetoucher(threads=2,provider=providers[0])
    font=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',24)
    smallfont=ImageFont.truetype('/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc',18)
    results=[];grids=[];details=[]
    def make_row(arrays,labels,width,crop=None):
        panels=[]
        for a,label in zip(arrays,labels):
            if crop:
                left,top,right,bottom=crop;a=a[top:bottom,left:right]
            im=Image.fromarray(np.rint(np.clip(a,0,1)*255).astype(np.uint8))
            height=round(im.height*width/im.width)
            im=im.resize((width,height),Image.Resampling.LANCZOS)
            p=Image.new('RGB',(width,height+68),(20,24,30));p.paste(im,(0,68))
            d=ImageDraw.Draw(p);d.text((14,8),label,font=font,fill=(244,247,250))
            d.text((14,42),'程度100 · 同一原图独立处理',font=smallfont,fill=(178,190,203));panels.append(p)
        canvas=Image.new('RGB',(width*3,panels[0].height))
        for index,p in enumerate(panels):canvas.paste(p,(index*width,0))
        return canvas
    crop=tuple(args.crop) if args.crop else None
    if crop and not (0<=crop[0]<crop[2]<=image.shape[1] and 0<=crop[1]<crop[3]<=image.shape[0]):raise ValueError('crop outside source')
    save(out/'source.png',image)
    for preset,(filename,label) in MODELS.items():
        path=ROOT/'exports'/filename
        model=StudentEndpointModel(path,preset=preset,session_factory=factory)
        report=model.report
        manifest_path=Path(report['teacher']['manifest'])
        entry=json.loads(manifest_path.read_text())['teachers'][preset]['contract']
        for name,expected in entry['source_sha256'].items():
            if sha(ROOT/'turing_sdk'/(name+'.py'))!=expected:raise ValueError('Teacher code changed '+name)
        for key,expected in entry['models'].items():
            if sha(get(key).path)!=expected:raise ValueError('Teacher model changed '+key)
        params=Params(**entry['params'])
        started=time.perf_counter();reference=teacher.process(teacher_image,params)[:height,:width];tt=time.perf_counter()-started
        started=time.perf_counter();prediction=model.prepare(image).at(100);ts=time.perf_counter()-started
        if reference.shape!=image.shape or prediction.shape!=image.shape:raise RuntimeError('Output size mismatch')
        if not np.isfinite(reference).all() or not np.isfinite(prediction).all():raise RuntimeError('Nonfinite output')
        teacher_path=out/(preset+'_teacher100.png');student_path=out/(preset+'_student100.png')
        save(teacher_path,reference);save(student_path,prediction)
        save(out/(preset+'_teacher_student_error_x8.png'),np.clip(np.abs(prediction-reference)*8,0,1))
        result=dict(preset=preset,label=label,degree=100,teacher_params=entry['params'],
                    teacher_manifest=str(manifest_path),teacher_signature=report['teacher_signature'],
                    student_model=str(path),student_model_sha256=report['onnx_sha256'],
                    teacher_seconds=tt,student_seconds=ts,
                    student_teacher=metrics(prediction,reference),teacher_source=metrics(reference,image),student_source=metrics(prediction,image),
                    teacher_output=str(teacher_path),student_output=str(student_path))
        if crop:
            l,t,r,b=crop
            result['crop_student_teacher']=metrics(prediction[t:b,l:r],reference[t:b,l:r])
        results.append(result)
        labels=['原图',label+' · 教师100',label+' · 学生100']
        grids.append(make_row([image,reference,prediction],labels,585))
        if crop:details.append(make_row([image,reference,prediction],labels,585,crop))
        print(json.dumps(result,ensure_ascii=False),flush=True)
    for rows,name in [(grids,'comparison_full.png'),(details,'comparison_detail.png')]:
        if not rows:continue
        canvas=Image.new('RGB',(rows[0].width,sum(p.height for p in rows)))
        top=0
        for row in rows:canvas.paste(row,(0,top));top+=row.height
        canvas.save(out/name)
    data=dict(source=str(args.source.resolve()),source_sha256=sha(args.source),shape=list(image.shape),
              degree=100,crop_xyxy=crop,provider=providers[0],
              teacher_input_shape=list(teacher_image.shape),source_edge_padding_multiple=16,
              scope='Same full-resolution source, edge pad16 and crop to original dimensions, no resize before inference. Teacher=extracted networks plus recovered mathematical core with current SDK masks/ROI; not original GUI capture. Students trained at512.',
              results=results)
    (out/'comparison_manifest.json').write_text(json.dumps(data,indent=2,ensure_ascii=False))
    print('Three teacher/student comparisons saved to',out,flush=True)


if __name__=='__main__':main()
