#!/usr/bin/env python3
"""Evaluate exported strength100 endpoints against shader-adapted teachers on frozen holdouts.

Reports full512 RGB metrics, identity baseline, effect-region errors, background
changes, degree0/25/50/75/100 behavior, and visual contact sheets. This assesses
student fidelity to the documented teacher adaptation, not original GUI parity.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'train'))
from train_unet import ssim_np, psnr
from turing_sdk.runtime import Runtime, run_dynamic
from turing_sdk.retouch import Params, skin_mask
from turing_sdk.blend import linear_light_opaque

DEGREES = (0, 25, 50, 75, 100)
KEYS = {'textured': ('textured_skin_smoothing', 'textured_smooth'),
        'neutral_gray': ('zxh', 'neutral_gray')}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def read_rgb(path):
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f'invalid image {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0


def evaluate(preset, pairs, model, folder, limit, provider):
    report = json.loads(Path(str(model) + '.export.json').read_text())
    if report['status'] != 'passed' or report['preset'] != preset or sha(model) != report['onnx_sha256']:
        raise ValueError('export/model identity mismatch')
    contract = report['split_contract']
    if set(contract['train']) & set(contract['val']):
        raise ValueError('training/validation overlap')
    teacher_manifest = Path(contract['teacher']['manifest'])
    if sha(teacher_manifest) != contract['teacher']['sha256']:
        raise ValueError('teacher manifest changed')
    manifest = json.loads(teacher_manifest.read_text())
    key, param_field = KEYS[preset]
    params = manifest['teachers'][preset]['contract']['params']
    if params[param_field] != 100 or params['blend_mode'] != 'linear_light_opaque_candidate':
        raise ValueError('this evaluator requires full-strength opaque LinearLight targets')
    expected_sources = manifest['teachers'][preset]['contract']['source_sha256']
    for name, digest in expected_sources.items():
        if sha(ROOT / 'turing_sdk' / (name + '.py')) != digest:
            raise ValueError('teacher source changed: ' + name)
    so = ort.SessionOptions(); so.intra_op_num_threads = 4; so.log_severity_level = 3
    if provider == 'CUDAExecutionProvider' and provider not in ort.get_available_providers():
        raise RuntimeError('CUDA provider unavailable')
    session = ort.InferenceSession(str(model), so, providers=[provider, 'CPUExecutionProvider'] if provider != 'CPUExecutionProvider' else [provider])
    runtime = Runtime(threads=4, provider=provider)
    ids = contract['val'][:limit] if limit else contract['val']
    rows, visuals, degree_visuals = [], [], []
    start = time.monotonic()
    for index, ident in enumerate(ids):
        commit = json.loads((pairs / 'commits' / (ident + '.json')).read_text())
        if commit['status'] != 'complete' or commit['teacher_signatures'][preset] != manifest['teachers'][preset]['signature']:
            raise ValueError('unqualified data commit ' + ident)
        for rel in [f'{preset}/input/{ident}.png', f'{preset}/target/{ident}.png', f'masks/{ident}.png']:
            if sha(pairs / rel) != commit['artifacts'][rel]:
                raise ValueError('artifact checksum mismatch: ' + rel)
        source = read_rgb(pairs / preset / 'input' / (ident + '.png'))
        target = read_rgb(pairs / preset / 'target' / (ident + '.png'))
        mask = cv2.imread(str(pairs / 'masks' / (ident + '.png')), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
        input_tensor = source.transpose(2, 0, 1)[None].copy()
        raw = session.run(None, {session.get_inputs()[0].name: input_tensor})[0]
        endpoint = np.clip(raw[0].transpose(1, 2, 0), 0, 1)
        if endpoint.shape != source.shape or not np.isfinite(endpoint).all():
            raise ValueError('invalid student output')
        # Re-evaluate teacher at each degree in float so stored uint8 endpoint quantization is explicit.
        control = run_dynamic(runtime, key, source, max_side=None)
        teacher_mask = skin_mask(runtime, source, 'auto', Params(**params))
        teacher100 = linear_light_opaque(source, control, 1.0, teacher_mask)
        error = np.abs(endpoint - target)
        effect = np.max(np.abs(target - source), axis=2) >= 1/255
        background = mask <= 0.001
        degrees = []
        for degree in DEGREES:
            student = source + np.float32(degree/100) * (endpoint - source)
            reference = linear_light_opaque(source, control, degree/100, teacher_mask)
            exact_endpoint_mix = source + np.float32(degree/100) * (teacher100 - source)
            formula_error = float(np.max(np.abs(exact_endpoint_mix - reference)))
            if formula_error > 3e-7:
                raise ValueError('endpoint/degree shader equivalence failed')
            if degree == 0 and not np.array_equal(student, source):
                raise ValueError('degree0 not identity')
            degrees.append(dict(degree=degree, psnr_float_teacher=psnr(student, reference),
                                mae_u8=float(np.abs(student-reference).mean()*255),
                                endpoint_shader_max_abs=formula_error))
        row = dict(id=ident, psnr=psnr(endpoint, target), identity_psnr=psnr(source, target),
                   ssim=ssim_np(endpoint, target), identity_ssim=ssim_np(source, target),
                   mae_u8=float(error.mean()*255), p99_abs_u8=float(np.quantile(error, .99)*255),
                   max_abs_u8=float(error.max()*255), effect_pixel_fraction=float(effect.mean()),
                   effect_mae_u8=float(error[effect].mean()*255) if effect.any() else 0,
                   background_change_mae_u8=float(np.abs(endpoint-source)[background].mean()*255) if background.any() else 0,
                   teacher_quantization_max_u8=float(np.abs(target-teacher100).max()*255), degrees=degrees)
        rows.append(row)
        if index < 8:
            grid = np.hstack([source, target, endpoint, np.clip(error*16, 0, 1)])
            bgr = cv2.cvtColor((grid*255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
            for col, label in enumerate([ident+' source', 'teacher100', 'student100', 'error x16']):
                cv2.putText(bgr, label, (col*source.shape[1]+8, 26), cv2.FONT_HERSHEY_SIMPLEX, .6, (0,255,0), 2)
            visuals.append(bgr)
        if index < 3:
            cells=[]
            for degree in DEGREES:
                img=source+np.float32(degree/100)*(endpoint-source)
                cell=cv2.cvtColor((img*255).round().astype(np.uint8),cv2.COLOR_RGB2BGR)
                cv2.putText(cell,f'{ident} degree {degree}',(8,26),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,255,0),2)
                cells.append(cell)
            degree_visuals.append(np.hstack(cells))
        if (index+1) % 25 == 0:
            print(preset,index+1,'/',len(ids),'evaluated',flush=True)
    folder.mkdir(parents=True, exist_ok=False)
    metrics={k:float(np.mean([row[k] for row in rows])) for k in ['psnr','identity_psnr','ssim','identity_ssim','mae_u8','effect_mae_u8','background_change_mae_u8']}
    summary=dict(schema_version=1, preset=preset, model=str(model), model_sha256=sha(model),
                 scope='full resolution holdout images, shader-adapted teacher fidelity; not original GUI output',
                 count=len(rows), split_contract_sha256=report['contract_sha256'], source_shape=list(source.shape),
                 metrics=metrics, degree_results={str(degree):dict(
                     mae_u8=float(np.mean([r['degrees'][j]['mae_u8'] for r in rows])),
                     max_endpoint_shader_abs=max(r['degrees'][j]['endpoint_shader_max_abs'] for r in rows))
                     for j,degree in enumerate(DEGREES)},
                 elapsed_seconds=round(time.monotonic()-start,2),
                 quality_status='requires_visual_review', rows=rows)
    (folder/'evaluation.json').write_text(json.dumps(summary,indent=2))
    if visuals: cv2.imwrite(str(folder/'heldout.jpg'),np.vstack(visuals),[cv2.IMWRITE_JPEG_QUALITY,94])
    if degree_visuals:cv2.imwrite(str(folder/'degrees.jpg'),np.vstack(degree_visuals),[cv2.IMWRITE_JPEG_QUALITY,94])
    print(json.dumps({k:v for k,v in summary.items() if k!='rows'},indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pairs',type=Path,required=True)
    parser.add_argument('--exports',type=Path,default=ROOT/'exports')
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--model-suffix',default='v4-strength100',help='export filename suffix after preset')
    parser.add_argument('--presets',nargs='+',choices=list(KEYS),default=list(KEYS))
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--provider',choices=['CPUExecutionProvider','CUDAExecutionProvider'],default='CPUExecutionProvider')
    args=parser.parse_args();torch.set_num_threads(4);cv2.setNumThreads(2)
    if args.provider=='CUDAExecutionProvider' and os.environ.get('CUDA_VISIBLE_DEVICES')!='1':
        raise ValueError('this evaluator expects the now-free physical GPU1 for CUDA')
    for preset in args.presets:
        evaluate(preset,args.pairs.resolve(),args.exports/(preset+'-'+args.model_suffix+'.onnx'),args.out/preset,args.limit,args.provider)


if __name__=='__main__':main()
