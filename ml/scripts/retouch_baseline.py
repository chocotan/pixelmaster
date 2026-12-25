"""Write a local validation baseline and an unsigned review plan. No training or deployment."""
import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

import cv2
import torch
import onnxruntime as ort

ML = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ML / 'train'))
import train_retouch_candidate as trainer
import retouch_objective as objective
import retouch_quality as quality


class Endpoint(torch.nn.Module):
    def __init__(self, path, channels):
        super().__init__()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.s = ort.InferenceSession(str(path), sess_options=opts, providers=['CPUExecutionProvider'])
        self.s.disable_fallback()
        self.input, = self.s.get_inputs()
        out, = self.s.get_outputs()
        if (self.input.shape[1], out.shape[1]) != (channels, 3) or self.input.type != 'tensor(float)' or out.type != 'tensor(float)':
            raise ValueError('Expected FP32 RGB or RGB+mask endpoint')

    def forward(self, value):
        result, = self.s.run(None, {self.input.name: value.numpy()})
        return torch.from_numpy(result)


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def reference(path):
    return dict(path=str(path.relative_to(ML)), sha256=sha(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--feature', required=True)
    parser.add_argument('--sources', required=True, nargs='+')
    parser.add_argument('--mask-kind', required=True)
    parser.add_argument('--in-ch', type=int, choices=(3,4), default=4)
    parser.add_argument('--native-size', type=int, required=True)
    parser.add_argument('--act-thr-u8', type=float, required=True)
    parser.add_argument('--quick', type=int, metavar='N', help='Stratified diagnostics only: no training contract or ranking')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--independence-evidence', help='ML-relative independent split review, not a self-declaration')
    parser.add_argument('--candidate', help='Optional separate candidate ONNX relative to ml/runs/retouch_candidate')
    args = parser.parse_args()
    if os.getenv('CUDA_VISIBLE_DEVICES') != '' or any(not re.fullmatch('[a-zA-Z0-9][a-zA-Z0-9_.-]*',k) for k in (args.feature,args.run_id)):
        parser.error('CPU only: set CUDA_VISIBLE_DEVICES empty and supply unambiguous IDs')
    if args.quick is not None and (args.quick < 1 or args.independence_evidence):
        parser.error('--quick requires a positive count and cannot attest independence')
    if any(k in args.feature.lower() for k in ('qyg','blemish')):
        parser.error('Externally managed')
    cv2.setNumThreads(1); torch.set_num_threads(1)
    paths = json.loads((ML.parent / 'config/model-paths.json').read_bytes())
    deployed = trainer.ml_path(ML.parent / paths['retouchModelsDir'] / paths['retouchModels'][args.feature]['model'])
    if not deployed.is_relative_to(ML/'exports/retouch'):
        raise ValueError('Not an organized local deployment')
    models = {'deployed':deployed}
    if args.candidate:
        root=ML/'runs/retouch_candidate'
        path=trainer.ml_path(root/args.candidate)
        if not path.is_relative_to(root) or path.name != args.feature+'.onnx':
            raise ValueError('Candidate must be a separate run for the same feature')
        models['candidate']=path
    train,val,sources=trainer.split_records(args)
    if args.quick is not None and args.quick >= len(val):
        parser.error('--quick must be smaller than the validation population; omit it for full evaluation')
    task=quality.requirements(args,sources,val,train)
    evidence=None
    exposed=sum(r['exposure'] for r in val)
    exposed_keys={(r['source_id'],r['key']) for r in val if r['exposure']}
    if args.independence_evidence:
        evidence=reference(trainer.ml_path(ML / args.independence_evidence))
        quality.check_independence(evidence,task,reference(deployed),exposed)
    out=ML/'evaluations/retouch_baseline'/args.run_id
    out.mkdir(parents=True,exist_ok=False)
    reports={}
    for tag,path in models.items():
        ref=reference(path)
        net=Endpoint(path,args.in_ch)
        metrics=objective.evaluate_val(net,torch.device('cpu'),val,args.native_size,args.in_ch,args.act_thr_u8/255.,
                                       max_eval=args.quick,seed=args.seed,expected=task)
        if metrics['full_validation'] != (args.quick is None) or metrics['max_eval'] != args.quick or sha(path)!=ref['sha256']:
            raise RuntimeError('Validation mode or ONNX changed')
        if args.quick is None:
            objective.require_full(metrics,task)
        elif metrics['selection_score'] is not None or metrics['val_n'] != args.quick:
            raise RuntimeError('Unexpected ranking or subset size for quick diagnostics')
        if tag=='candidate' and args.quick is None:
            trainer.comparison_sheets(net,torch.device('cpu'),val,args,out)
        selected_exposure = exposed if args.quick is None else sum(
            (r['source_id'], r['key']) in exposed_keys for r in metrics['selected'])
        metrics.update(task=task,split='val',independent=evidence is not None,selection_score=None,
                       diagnostic_only=args.quick is not None,validation_exposure=exposed,
                       independence_evidence=evidence,source_exposure=selected_exposure,provider='CPUExecutionProvider',
                       script=reference(Path(__file__).resolve()),ort=ort.__version__,**{tag:ref})
        reports[tag]=metrics
        trainer.save_json(out/f'{tag}.json',metrics)
    if sources!=trainer.split_records(args)[2]:raise ValueError('Changed inputs')
    if 'candidate' in reports:
        for scope in ('all', *task['evaluation_sources']):
            a, b = (r if scope == 'all' else r['by_source'][scope]
                    for r in (reports['deployed'], reports['candidate']))
            for k in ('val_active', 'val_inactive', 'active_pixels', 'inactive_pixels', 'zero_mask_pixels', 'baseline_mae_all_u8'):
                if a[k] != b[k]:
                    raise ValueError(f'Unpaired results: {scope}/{k}')
        for k in ('selection_sha256', 'group_sha256', 'selected'):
            if reports['candidate'][k] != reports['deployed'][k]:
                raise ValueError('Unpaired results: ' + k)
    if args.quick is not None:
        print(out, 'diagnostic only', args.quick, 'of',len(val), 'seed',args.seed,'exposed',selected_exposure)
        return
    limits={name:None for name in (*quality.LIMITS,'min_positive_groups','min_negative_groups')}
    plan=dict(version=1,task=task,baseline=reference(out/'deployed.json'),
              thresholds={k:limits for k in ['all',*task['evaluation_sources']]})
    trainer.save_json(out/'unsigned.json',dict(plan=plan,reviews={k:None for k in quality.ROLES}))
    print(out, 'validation',len(val),'exposure',exposed,'independence evidence',bool(evidence))

if __name__=='__main__':main()
