#!/usr/bin/env python3
"""Full-resolution model-only evaluation of five explicit independent teacher features.

  python train/evaluate_feature.py --model exports/body.onnx --pairs data/body \
    --out evaluations/body --provider cpu

Roles: face_skin_unify/body_neutral_gray/body_skin_unify/flw (512²), eye_hxs (256²).
This tool calls raw ONNX directly; it does not relax SDK StudentEndpointModel policies.
Scores measure frozen teacher agreement, never human GT. Eye protection statistics
are dataset-mask diagnostics, not a claim that a model without side inputs preserves iris.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
import cv2
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from export_unet import file_sha, canonical_sha, FEATURE_POLICIES, validate_teacher_policy, validate_group_split
from train_unet import list_pairs
from evaluate_blemish import image_metrics, summarize, contact_sheet, select_examples

ROLES=('face_skin_unify','body_neutral_gray','eye_hxs','flw','body_skin_unify')


def verify_provenance(model,pairs,report_path=None,preset=None):
    model,pairs=Path(model).resolve(),Path(pairs).resolve()
    rp=Path(report_path).resolve() if report_path else model.with_suffix(model.suffix+'.export.json')
    report=json.loads(rp.read_text())
    if report.get('schema_version')!=1 or report.get('status')!='passed':raise ValueError('unqualified export report')
    numerical=report.get('numerical_validation',{})
    probes=numerical.get('probes',[])
    tolerance=numerical.get('max_abs_tolerance')
    if (not isinstance(tolerance,(int,float)) or not np.isfinite(tolerance) or not 0<tolerance<=1e-4 or
        not probes or any(not isinstance(p.get('max_abs'),(int,float)) or not np.isfinite(p['max_abs']) or
                          p['max_abs']>tolerance or p['max_abs']<0 for p in probes)):
        raise ValueError('export numerical fidelity report exceeds 1e-4 or is missing')
    role=preset or report.get('preset')
    if role not in ROLES or role!=report.get('preset'):raise ValueError('unknown/mismatched feature preset')
    if file_sha(model)!=report.get('onnx_sha256') or model.stat().st_size!=report.get('onnx_bytes'):
        raise ValueError('ONNX SHA/size mismatch')
    cp=Path(report['checkpoint']).resolve()
    if not cp.is_file() or file_sha(cp)!=report.get('checkpoint_sha256'):raise ValueError('checkpoint SHA mismatch')
    contract=report['split_contract']
    if canonical_sha(contract)!=report.get('contract_sha256'):raise ValueError('split SHA mismatch')
    train,val=contract.get('train',[]),contract.get('val',[])
    if (contract.get('schema_version')!=1 or contract.get('preset')!=role or
        not train or not val or len(set(train))!=len(train) or len(set(val))!=len(val) or set(train)&set(val)):
        raise ValueError('invalid/overlapping frozen split')
    if Path(contract['pairs']).resolve()!=pairs:raise ValueError('pairs differ from frozen absolute provenance')
    validate_group_split(contract)
    if role=='eye_hxs' and not contract.get('source_groups'):raise ValueError('eyes require frozen source groups')
    identity=report['teacher']
    if (identity!=contract.get('teacher') or Path(identity['manifest']).resolve()!=pairs/'manifest.json'
        or file_sha(pairs/'manifest.json')!=identity.get('sha256')):raise ValueError('teacher SHA/path mismatch')
    manifest=json.loads((pairs/'manifest.json').read_text())
    entry=manifest.get('teachers',{}).get(role,{})
    payload=entry.get('contract',{})
    if (manifest.get('schema')!=2 or payload.get('schema')!=2 or payload.get('preset')!=role or
        canonical_sha(payload)!=entry.get('signature') or entry.get('signature')!=report.get('teacher_signature')):
        raise ValueError('teacher signature mismatch')
    validate_teacher_policy(payload,role)
    verified_groups={} if contract.get('source_groups') else None
    verified=list_pairs(pairs,role,source_groups=verified_groups)
    if not set(train+val).issubset(verified):raise ValueError('split IDs missing verified complete commits')
    if verified_groups is not None and any(verified_groups.get(k)!=v for k,v in contract['source_groups'].items()):
        raise ValueError('commit source groups differ from frozen groups')
    records={}
    for key in val:
        rec=json.loads((pairs/'commits'/f'{key}.json').read_text())
        if rec.get('shape')!=[payload['size'],payload['size'],3]:raise ValueError('commit shape differs from teacher size')
        # list_pairs checks three core artifacts; verify every committed side-input (e.g. iris masks) as well.
        for rel,expected in rec.get('artifacts',{}).items():
            path=pairs/rel
            if pairs not in path.resolve().parents or path.is_symlink() or not path.is_file() or file_sha(path)!=expected:
                raise ValueError('committed extra artifact hash mismatch')
        records[key]=rec
    return report,entry,records,dict(model=str(model),pairs=str(pairs),export_report=str(rp),
        export_report_sha256=file_sha(rp),onnx_sha256=file_sha(model),teacher_manifest_sha256=identity['sha256'],
        checkpoint_sha256=file_sha(cp),split_sha256=canonical_sha(contract))


def read_image(path,size,mask=False):
    im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE if mask else cv2.IMREAD_COLOR)
    shape=(size,size) if mask else (size,size,3)
    if im is None or im.shape!=shape:raise ValueError(f'full-native image/mask shape mismatch: {path}')
    return im.astype(np.float32)/255 if mask else cv2.cvtColor(im,cv2.COLOR_BGR2RGB).astype(np.float32)/255


def degree_endpoint(source,endpoint,degree,role,mask):
    if degree not in (0,25,50,75,100):raise ValueError('unsupported degree')
    if degree==0:return source.copy()
    if degree==100:return endpoint.copy()
    if role=='body_neutral_gray':
        # Same cached m, alpha(d)/alpha(100); quantized stored mask approximates float producer m.
        a100=np.clip(2*mask,0,1)
        ratio=np.divide(np.clip(2*mask*(degree/100),0,1),a100,out=np.zeros_like(a100),where=a100>0)
        return source+(endpoint-source)*ratio[...,None]
    return source+(degree/100)*(endpoint-source)


def protected_stats(source,teacher,student,allow,iris=None,threshold=1/255):
    delta=np.abs(student-source);tdelta=np.abs(teacher-source)
    prohibited=allow==0
    def one(region):
        count=int(region.sum())
        return dict(pixels=count,student_mae=float(delta[region].mean()) if count else None,
            teacher_mae=float(tdelta[region].mean()) if count else None,
            student_nonzero_pixels=int((region&(delta.max(2)>0)).sum()),
            student_changed_pixels=int((region&(delta.max(2)>threshold)).sum()))
    return dict(dataset_allow_zero=one(prohibited),dataset_iris=one(iris>0) if iris is not None else None)


def make_session(path,provider,gpu):
    if provider=='cuda':
        if gpu not in ('0','1'):raise ValueError('explicit GPU must be 0 or 1')
        visible=os.environ.get('CUDA_VISIBLE_DEVICES')
        if visible not in (None,gpu):raise ValueError('CUDA_VISIBLE_DEVICES conflicts with --gpu')
        os.environ['CUDA_VISIBLE_DEVICES']=gpu
    import onnxruntime as ort
    opts=ort.SessionOptions();opts.intra_op_num_threads=2;opts.inter_op_num_threads=1;opts.log_severity_level=3
    providers=['CPUExecutionProvider']
    if provider=='cuda':
        if 'CUDAExecutionProvider' not in ort.get_available_providers():raise ValueError('CUDA provider unavailable')
        providers=[('CUDAExecutionProvider',{'device_id':0}),'CPUExecutionProvider']
    session=ort.InferenceSession(str(path),opts,providers=providers)
    if provider=='cuda' and 'CUDAExecutionProvider' not in session.get_providers():raise ValueError('CUDA initialization failed')
    return session


def infer(session,source):
    h,w=source.shape[:2];ph,pw=(-h)%16,(-w)%16
    padded=np.pad(source,((0,ph),(0,pw),(0,0)),mode='reflect')
    tensor=np.ascontiguousarray(padded.transpose(2,0,1)[None],dtype=np.float32)
    result=session.run(None,{session.get_inputs()[0].name:tensor})[0]
    if result.shape!=tensor.shape or not np.isfinite(result).all():raise ValueError('raw ONNX endpoint shape/finite failure')
    return result[0].transpose(1,2,0)[:h,:w].clip(0,1)


def main(argv=None):
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',type=Path,required=True);ap.add_argument('--pairs',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True);ap.add_argument('--preset',choices=ROLES)
    ap.add_argument('--export-report',type=Path);ap.add_argument('--provider',choices=['cpu','cuda'],default='cpu')
    ap.add_argument('--gpu',choices=['0','1'],default='1');ap.add_argument('--effect-threshold',type=float,default=1/255)
    args=ap.parse_args(argv)
    if not np.isfinite(args.effect_threshold) or args.effect_threshold<0:ap.error('threshold must be finite/nonnegative')
    import torch
    torch.set_num_threads(2);cv2.setNumThreads(2)
    report,entry,records,provenance=verify_provenance(args.model,args.pairs,args.export_report,args.preset)
    role=report['preset'];size=entry['contract']['size'];pairs=args.pairs.resolve()
    if args.out.exists() and any(args.out.iterdir()):raise ValueError('choose a new empty evaluation output')
    args.out.mkdir(parents=True,exist_ok=True)
    session=make_session(args.model,args.provider,args.gpu)
    rows=[]
    for i,key in enumerate(report['split_contract']['val']):
        source=read_image(pairs/role/'input'/f'{key}.png',size)
        teacher=read_image(pairs/role/'target'/f'{key}.png',size)
        mask=read_image(pairs/'masks'/f'{key}.png',size,True)
        student=infer(session,source)
        row=dict(id=key,**image_metrics(source,teacher,student,mask,args.effect_threshold))
        row['degrees']={}
        for degree in (0,25,50,75,100):
            mixed=degree_endpoint(source,student,degree,role,mask)
            target=degree_endpoint(source,teacher,degree,role,mask)
            if degree==0 and not np.array_equal(mixed,source):raise AssertionError('zero-degree not exact identity')
            row['degrees'][str(degree)]={'mae_to_teacher':float(np.abs(mixed-target).mean()),'source_mae':float(np.abs(mixed-source).mean())}
        if role=='eye_hxs':
            iris_path=f'iris_masks/{key}.png'
            iris=read_image(pairs/iris_path,size,True) if iris_path in records[key]['artifacts'] else None
            row['protection']=protected_stats(source,teacher,student,mask,iris,args.effect_threshold)
        rows.append(row)
        if i%20==0:print(f'{role} {i+1}/{len(records)} full {size}² evaluated',flush=True)
    selected=select_examples(rows);panels=[]
    for key in selected:
        src=read_image(pairs/role/'input'/f'{key}.png',size)
        panels.append((key,src,read_image(pairs/role/'target'/f'{key}.png',size),infer(session,src)))
    contact_sheet(args.out/'contact.jpg',panels)
    verify_provenance(args.model,args.pairs,args.export_report,args.preset)
    protection_summary={}
    if role=='eye_hxs':
        for region in ('dataset_allow_zero','dataset_iris'):
            values=[r['protection'][region] for r in rows if r['protection'][region] is not None]
            count=sum(v['pixels'] for v in values)
            protection_summary[region]=dict(pixels=count,
                student_mae=sum((v['student_mae'] or 0)*v['pixels'] for v in values)/count if count else None,
                teacher_mae=sum((v['teacher_mae'] or 0)*v['pixels'] for v in values)/count if count else None,
                student_nonzero_pixels=sum(v['student_nonzero_pixels'] for v in values),
                student_changed_pixels=sum(v['student_changed_pixels'] for v in values))
    result=dict(schema=1,preset=role,provenance=provenance,full_native_size=size,
        protection_summary=protection_summary,
        endpoint_scope='model-only raw ONNX -> pad16/crop/clip; SDK role policies unchanged',
        numerical_fidelity_scope='export report CPU serialization probes 1e-4; not fresh PyTorch equivalence or image quality',
        export_numerical_validation=report.get('numerical_validation'),
        degree_control=('saturate(2*m*d/100)/saturate(2*m), m reconstructed from stored uint8 PNG; quantized approximation of original float mask'
                        if role=='body_neutral_gray' else 'external source-to-endpoint interpolation'),
        eye_protection_scope='dataset allowance==0 / stored iris mask statistics only; model has no side inputs and strict-zero protection is NOT claimed',
        effect_threshold=args.effect_threshold,summary=summarize(rows),contact_ids=selected,rows=rows,
        provider=session.get_providers(),gpu=args.gpu if args.provider=='cuda' else None)
    (args.out/'evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result['summary'],indent=2))
    return 0


if __name__=='__main__':sys.exit(main())
