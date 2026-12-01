#!/usr/bin/env python3
"""Evaluate a provenance-bound degree-100 blemish ONNX on full frozen 512² validation images.

CPU default. Example (evaluation only, no training/export/download):
  python train/evaluate_blemish.py --model exports/blemish100.onnx --pairs data/pairs-v2 \
      --out evaluation/blemish100 --provider cuda --gpu 1
Optional --synthetic-darkspots reruns the exact source/model-hash-matching teacher on
16 selected validation examples with 3px dark spots and a retained clean reference.
All metrics measure teacher agreement or synthetic restoration, never human ground truth.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from train_unet import list_pairs, psnr, ssim_np


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def verify_export(model, pairs, report_path=None):
    model, pairs = Path(model), Path(pairs).resolve()
    rp = Path(report_path) if report_path else model.with_suffix(model.suffix + '.export.json')
    report = json.loads(rp.read_text())
    if report.get('status') != 'passed' or report.get('schema_version') != 1:
        raise ValueError('export report is not a passed schema-1 report')
    if sha(model) != report.get('onnx_sha256') or model.stat().st_size != report.get('onnx_bytes'):
        raise ValueError('export ONNX hash/size mismatch')
    checkpoint = Path(report['checkpoint'])
    if not checkpoint.is_file() or sha(checkpoint) != report.get('checkpoint_sha256'):
        raise ValueError('export checkpoint missing/hash mismatch')
    contract = report['split_contract']
    if digest(contract) != report.get('contract_sha256'):
        raise ValueError('export split hash mismatch')
    if report.get('preset') != 'blemish' or contract.get('preset') != 'blemish':
        raise ValueError('only blemish exports can be evaluated here')
    train, val = contract.get('train', []), contract.get('val', [])
    if (not train or not val or len(set(train)) != len(train) or len(set(val)) != len(val)
            or set(train) & set(val)):
        raise ValueError('invalid frozen train/validation split')
    if Path(contract['pairs']).resolve() != pairs:
        raise ValueError('pair directory differs from frozen split')
    identity = report['teacher']
    if identity != contract.get('teacher') or sha(pairs / 'manifest.json') != identity.get('sha256'):
        raise ValueError('teacher manifest hash mismatch')
    if Path(identity['manifest']).resolve() != pairs / 'manifest.json':
        raise ValueError('teacher manifest path mismatch')
    manifest = json.loads((pairs / 'manifest.json').read_text())
    teacher = manifest.get('teachers', {}).get('blemish', {})
    if (manifest.get('schema') != 2 or digest(teacher.get('contract', {})) != teacher.get('signature')
            or teacher.get('signature') != report.get('teacher_signature')):
        raise ValueError('teacher signature mismatch')
    payload = teacher['contract']
    if payload.get('size') != 512 or payload.get('params', {}).get('blemish') != 100:
        raise ValueError('expected a full-512 degree-100 teacher endpoint')
    # list_pairs verifies each complete commit, input, target and mask hashes once.
    committed = set(list_pairs(pairs, 'blemish'))
    if not set(train + val).issubset(committed):
        raise ValueError('frozen split includes absent/uncommitted pair IDs')
    return report, teacher, dict(export_report_sha256=sha(rp), onnx_sha256=sha(model),
                                 checkpoint_sha256=sha(checkpoint), contract_sha256=digest(contract),
                                 teacher_manifest_sha256=sha(pairs / 'manifest.json'))


def read_rgb(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.shape != (512, 512, 3):
        raise ValueError(f'expected complete 512x512 RGB image: {path}')
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def blend_degree(source, endpoint, degree):
    if degree not in (0, 25, 50, 75, 100): raise ValueError('unsupported blend degree')
    if degree == 0: return source.copy()  # exact identity, no model or transfer curve
    return source + (degree / 100.0) * (np.clip(endpoint, 0, 1) - source)


def image_metrics(source, teacher, student, skin, threshold=1.0/255.0):
    if source.shape != teacher.shape or source.shape != student.shape:
        raise ValueError('matching RGB image shapes required')
    if skin.shape != source.shape[:2]: raise ValueError('matching 2D skin mask required')
    if not all(np.isfinite(a).all() for a in (source, teacher, student, skin)):
        raise ValueError('nonfinite evaluation input')
    change = np.max(np.abs(teacher-source), axis=2) > threshold
    background = skin <= .01
    unchanged = ~change
    count = int(change.sum())
    absolute = np.abs(student-teacher)
    original = np.abs(source-teacher)
    delta = np.abs(student-source)
    return dict(psnr=psnr(student, teacher), identity_psnr=psnr(source, teacher),
                ssim=ssim_np(student, teacher), identity_ssim=ssim_np(source, teacher),
                l1=float(absolute.mean()), teacher_abs_change_sum=float(original.sum()),
                effect_pixels=count, total_pixels=change.size,
                teacher_effect_coverage=count/change.size,
                effect_abs_sum=float(absolute[change].sum()), identity_effect_abs_sum=float(original[change].sum()),
                effect_mae=float(absolute[change].mean()) if count else None,
                identity_effect_mae=float(original[change].mean()) if count else None,
                background_pixels=int(background.sum()), background_change_abs_sum=float(delta[background].sum()),
                background_changed_pixels=int((background & (delta.max(2) > threshold)).sum()),
                unchanged_pixels=int(unchanged.sum()), unchanged_abs_sum=float(delta[unchanged].sum()))


def summarize(rows):
    if not rows: raise ValueError('empty validation set')
    n = sum(r['effect_pixels'] for r in rows)
    bg = sum(r['background_pixels'] for r in rows)
    unchanged = sum(r['unchanged_pixels'] for r in rows)
    return dict(images=len(rows),
                **{k: float(np.mean([r[k] for r in rows])) for k in ('psnr','identity_psnr','ssim','identity_ssim','l1')},
                effect_pixels=n, teacher_effect_coverage=n/sum(r['total_pixels'] for r in rows),
                effect_mae=sum(r['effect_abs_sum'] for r in rows)/(3*n) if n else None,
                identity_effect_mae=sum(r['identity_effect_abs_sum'] for r in rows)/(3*n) if n else None,
                background_mae=sum(r['background_change_abs_sum'] for r in rows)/(3*bg) if bg else None,
                background_changed_fraction=sum(r['background_changed_pixels'] for r in rows)/bg if bg else None,
                unchanged_region_mae=sum(r['unchanged_abs_sum'] for r in rows)/(3*unchanged) if unchanged else None)


def select_examples(rows):
    top = sorted(rows, key=lambda r: (-r.get('teacher_abs_change_sum', r['effect_pixels']), r['id']))[:8]
    used = {r['id'] for r in top}
    ordered = [r for r in rows if r['id'] not in used][:8]
    return [r['id'] for r in top + ordered]


def contact_sheet(path, examples):
    """One row source/teacher/student/delta, delta signed x8 around neutral gray."""
    strips = []
    for key, src, teacher, student in examples:
        panels = [src, teacher, student, .5 + 8*(student-src)]
        rendered = []
        for name, arr in zip(('src','teacher','student100','student delta x8'), panels):
            panel = cv2.cvtColor(np.rint(np.clip(arr,0,1)*255).astype(np.uint8), cv2.COLOR_RGB2BGR)
            panel = cv2.resize(panel,(256,256),interpolation=cv2.INTER_AREA)
            cv2.rectangle(panel,(0,0),(255,36),(0,0,0),-1)
            cv2.putText(panel, f'{key[:19]} {name}',(4,20),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,255,0),1)
            rendered.append(panel)
        strips.append(np.hstack(rendered))
    if strips and not cv2.imwrite(str(path), np.vstack(strips)):
        raise IOError(f'cannot write contact sheet {path}')


def make_session(model, provider='cpu', gpu='1'):
    # Import ORT only after the explicit visible-device restriction has been set.
    if provider == 'cuda':
        if str(gpu) != '1': raise ValueError('only explicitly requested GPU1 evaluation is supported')
        existing = os.environ.get('CUDA_VISIBLE_DEVICES')
        if existing not in (None, '1'): raise ValueError('CUDA_VISIBLE_DEVICES conflicts with --gpu 1')
        os.environ['CUDA_VISIBLE_DEVICES'] = '1'
    import onnxruntime as ort
    options = ort.SessionOptions(); options.intra_op_num_threads = 2; options.log_severity_level = 3
    providers = ['CPUExecutionProvider']
    if provider == 'cuda':
        if 'CUDAExecutionProvider' not in ort.get_available_providers(): raise ValueError('CUDA provider unavailable')
        providers = [('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider']
    session = ort.InferenceSession(str(model), options, providers=providers)
    if provider == 'cuda' and 'CUDAExecutionProvider' not in session.get_providers():
        raise ValueError('CUDA session initialization failed')
    return session


def infer(session, source):
    pred = session.run(None, {session.get_inputs()[0].name:
                       np.ascontiguousarray(source.transpose(2,0,1)[None],dtype=np.float32)})[0]
    if pred.shape != (1,3,512,512) or not np.isfinite(pred).all():
        raise ValueError('student output violates full-512 RGB contract')
    return pred[0].transpose(1,2,0).clip(0,1)


def synthetic_diagnostic(session, pairs, keys, teacher_info, provider, out):
    from turing_sdk import retouch, runtime
    from turing_sdk.models import get
    payload = teacher_info['contract']
    for name, expected in payload['source_sha256'].items():
        if sha(HERE.parent/'turing_sdk'/f'{name}.py') != expected:
            raise ValueError('synthetic teacher source differs from frozen source')
    for name, expected in payload['models'].items():
        if sha(get(name).path) != expected: raise ValueError(f'synthetic teacher model hash differs: {name}')
    params = retouch.Params(**payload['params'])
    teacher_runtime = runtime.Runtime(threads=2, provider='CUDAExecutionProvider' if provider == 'cuda' else 'CPUExecutionProvider')
    rows, sheets = [], []
    for key in keys:
        clean = read_rgb(pairs/'blemish/input'/f'{key}.png')
        # Deterministic 3px radius synthetic defects in confident skin. Clean source is retained as reference.
        mask = retouch.skin_mask(teacher_runtime, clean, 'auto', params)
        safe = cv2.distanceTransform((mask[...,0] > .98).astype(np.uint8), cv2.DIST_L2, 3)
        safe[:20,:] = 0; safe[-20:,:] = 0; safe[:,:20] = 0; safe[:,-20:] = 0
        damaged = clean.copy(); holes = np.zeros((512,512),np.uint8)
        points = []
        for _ in range(3):
            y,x = np.unravel_index(safe.argmax(), safe.shape)
            if safe[y,x] < 10: break
            points.append([int(x), int(y)])
            cv2.circle(holes,(int(x),int(y)),3,1,-1)
            cv2.circle(safe,(int(x),int(y)),45,0,-1)
        damaged[holes>0] *= .25
        # Recompute mask/detection/LaMa on damaged input, never reuse its original target.
        damaged_mask = retouch.skin_mask(teacher_runtime, damaged, 'auto', params)
        teacher = retouch.blemish_inpaint(teacher_runtime,damaged,100,params,mask=damaged_mask)
        student = infer(session,damaged)
        rows.append(dict(id=key, synthetic_pixels=int(holes.sum()), points=points,
                         damaged_hole_mae=float(np.abs(damaged-clean)[holes>0].mean()) if holes.any() else None,
                         teacher_clean_mae=float(np.abs(teacher-clean).mean()),
                         student_clean_mae=float(np.abs(student-clean).mean()),
                         damaged_clean_mae=float(np.abs(damaged-clean).mean()),
                         teacher_hole_mae=float(np.abs(teacher-clean)[holes>0].mean()) if holes.any() else None,
                         student_hole_mae=float(np.abs(student-clean)[holes>0].mean()) if holes.any() else None))
        # Source panel is damaged; separate clean reference is saved losslessly below.
        sheets.append((key,damaged,teacher,student))
        for name,img in [('clean',clean),('damaged',damaged),('teacher',teacher),('student',student)]:
            dest=out/'synthetic'/f'{key}--{name}.png';dest.parent.mkdir(parents=True,exist_ok=True)
            cv2.imwrite(str(dest),cv2.cvtColor(np.rint(np.clip(img,0,1)*255).astype(np.uint8),cv2.COLOR_RGB2BGR))
    contact_sheet(out/'synthetic-contact.jpg',sheets)
    return dict(scope='synthetic 3px radius dark spots in deterministic eroded high-confidence skin; clean reference is original image, NOT human retouch ground truth',rows=rows)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True,type=Path);ap.add_argument('--pairs',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path);ap.add_argument('--export-report',type=Path)
    ap.add_argument('--provider',choices=['cpu','cuda'],default='cpu');ap.add_argument('--gpu',default='1')
    ap.add_argument('--effect-threshold',type=float,default=1/255)
    ap.add_argument('--synthetic-darkspots',action='store_true')
    a=ap.parse_args(argv)
    import torch
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    if not np.isfinite(a.effect_threshold) or a.effect_threshold<0:ap.error('threshold must be finite/nonnegative')
    report,teacher,identity=verify_export(a.model,a.pairs,a.export_report)
    if a.out.exists() and any(a.out.iterdir()):raise ValueError('evaluation output must be empty/new')
    a.out.mkdir(parents=True,exist_ok=True)
    session=make_session(a.model,a.provider,a.gpu)
    rows=[]
    for index,key in enumerate(report['split_contract']['val']):
        src=read_rgb(a.pairs/'blemish/input'/f'{key}.png');target=read_rgb(a.pairs/'blemish/target'/f'{key}.png')
        skin=cv2.imread(str(a.pairs/'masks'/f'{key}.png'),cv2.IMREAD_GRAYSCALE)
        if skin is None or skin.shape!=(512,512):raise ValueError('invalid committed skin mask')
        endpoint=infer(session,src)
        metrics=image_metrics(src,target,endpoint,skin.astype(np.float32)/255,a.effect_threshold)
        degrees={}
        for degree in (0,25,50,75,100):
            mixed=blend_degree(src,endpoint,degree)
            expected=blend_degree(src,target,degree)
            degrees[str(degree)]={'psnr_to_blended_teacher':psnr(mixed,expected),
                                  'source_mae':float(np.abs(mixed-src).mean())}
            if degree==0 and not np.array_equal(mixed,src):raise AssertionError('degree0 is not exact identity')
        rows.append(dict(id=key,degrees=degrees,**metrics))
        if index%50==0:print(f'{index+1}/{len(report["split_contract"]["val"])} evaluated',flush=True)
    keys=select_examples(rows);examples=[]
    for key in keys:
        src=read_rgb(a.pairs/'blemish/input'/f'{key}.png');target=read_rgb(a.pairs/'blemish/target'/f'{key}.png')
        examples.append((key,src,target,infer(session,src)))
    contact_sheet(a.out/'contact.jpg',examples)
    synthetic=synthetic_diagnostic(session,a.pairs,keys,teacher,a.provider,a.out) if a.synthetic_darkspots else None
    # Revalidate artifacts/provenance at publish time to catch concurrent data mutation.
    verify_export(a.model,a.pairs,a.export_report)
    result=dict(schema=1,scope='full 512² RGB frozen validation; teacher agreement, not human GT',
                provenance=identity,provider=session.get_providers(),gpu=a.gpu if a.provider=='cuda' else None,
                endpoint_degree=100,degree_control='external linear interpolation of source to clamped student endpoint; no LinearLight',
                effect_threshold=a.effect_threshold,summary=summarize(rows),rows=rows,
                contact_ids=keys,synthetic=synthetic)
    (a.out/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result['summary'],indent=2))
    return 0


if __name__=='__main__':sys.exit(main())
