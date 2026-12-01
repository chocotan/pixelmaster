#!/usr/bin/env python3
"""Collect the three completed degree100 student candidates with their verified lineage.

This manifest records finite research acceptance, not original GUI parity or license
clearance. Does not retrain, re-export or alter checkpoints. Runtime construction
uses the same sidecar/teacher checks as turing_sdk.student.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from turing_sdk.student import StudentEndpointModel

CANDIDATES = [
    ('textured', 'textured-v4-strength100-10k-5090.onnx',
     'evaluations/v4-strength100-10k-5090/textured/evaluation.json'),
    ('neutral_gray', 'neutral_gray-v4-strength100-10k-5090.onnx',
     'evaluations/v4-strength100-10k-5090/neutral_gray/evaluation.json'),
    ('blemish', 'blemish-v6-strength100-effectcrop128-3080.onnx',
     'evaluations/v6-blemish100-effectcrop128-3080/evaluation.json'),
]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def build():
    rows = []
    for preset, filename, relative_eval in CANDIDATES:
        path = ROOT / 'exports' / filename
        model = StudentEndpointModel(path, preset=preset)
        report = model.report
        assert not model.session_loaded
        numerical = report['numerical_validation']['probes']
        if max(p['max_abs'] for p in numerical) > 1e-4:
            raise ValueError('Failed serialization probe')
        evpath = ROOT / relative_eval
        evaluation = json.loads(evpath.read_text())
        metrics = evaluation.get('metrics', evaluation.get('summary'))
        if preset == 'blemish':
            tests = dict(effect_improved20=metrics['effect_mae'] <= .8*metrics['identity_effect_mae'],
                         full_mae_bounded=metrics['l1']*255 <= .25,
                         background_mae_bounded=metrics['background_mae']*255 <= .1)
            quality = dict(scope='FFHQ512 engineering-teacher, sparse-effect research acceptance',
                           tests=tests, effect_mae_u8=metrics['effect_mae']*255,
                           identity_effect_mae_u8=metrics['identity_effect_mae']*255,
                           effect_improvement=1-metrics['effect_mae']/metrics['identity_effect_mae'],
                           full_mae_u8=metrics['l1']*255, background_mae_u8=metrics['background_mae']*255,
                           psnr=metrics['psnr'], identity_psnr=metrics['identity_psnr'],
                           caveat='Whole-image PSNR is worse than identity; extra small edits outside teacher effects remain.')
        else:
            tests = dict(psnr_gain_over3db=metrics['psnr'] >= metrics['identity_psnr']+3,
                         full_mae_under1u8=metrics['mae_u8'] <= 1)
            quality = dict(scope='FFHQ512 engineering-teacher endpoint fidelity', tests=tests,
                           psnr=metrics['psnr'], identity_psnr=metrics['identity_psnr'],
                           full_mae_u8=metrics['mae_u8'], ssim=metrics['ssim'])
        if not all(tests.values()):
            raise ValueError('Finite research checks did not pass: '+preset)
        row = dict(preset=preset, filename=filename, bytes=path.stat().st_size,
                   sha256=sha(path), status='research_candidate_validated',
                   export_report=dict(path=filename+'.export.json', sha256=sha(Path(str(path)+'.export.json'))),
                   checkpoint_sha256=report['checkpoint_sha256'],
                   split_contract_sha256=report['contract_sha256'],
                   training_images=len(report['split_contract']['train']),
                   validation_images=len(report['split_contract']['val']),
                   selected_epoch=report['epoch'], teacher=report['teacher'],
                   teacher_signature=report['teacher_signature'],
                   evaluation=dict(path=relative_eval, sha256=sha(evpath), metrics=quality),
                   tensor_contract=report['tensor_contract'],
                   serialization_max_abs=max(p['max_abs'] for p in numerical))
        rows.append(row)
    return dict(schema_version=1, status='three_students_trained_evaluated_exported',
                purpose='local SDK / PixelMaster research review', models=rows,
                runtime=dict(input='RGB HWC floating point [0,1] at Python boundary; float32 NCHW at ONNX boundary',
                             model_prediction='finished strength100 image, unclamped',
                             endpoint='clip(model(source),0,1)',
                             degree='source + (endpoint-source) * (degree/100)',
                             degree_range=[0,100], rerun_model_for_slider=False,
                             mask='already included in teacher endpoint; do not reapply',
                             spatial='edge pad to16, crop output back, no automatic resize'),
                review_paths=['STUDENT_MODELS.md','evaluations/v4-strength100/REVIEW.md',
                              'evaluations/v6-blemish100-effectcrop128-3080/REVIEW.md'],
                exclusions=['No original Windows GUI pixel parity claim',
                            'No complete RAW, body, multi-person or Qt production qualification',
                            'Teacher/data restrictions are not removed by distillation',
                            'No clinical treatment or universal real-blemish GT quality certification'])


def main():
    manifest=build()
    path=ROOT/'exports/student-models-strength100.json'
    text=json.dumps(manifest,indent=2,ensure_ascii=False)+'\n'
    if path.exists():
        if path.read_text()!=text:
            raise ValueError('Existing final manifest differs; review before replacing it')
    else:
        with path.open('x') as f:f.write(text)
    for row in manifest['models']:
        print(row['preset'],row['status'],row['sha256'])
    print('Final manifest:',path)


if __name__=='__main__':main()
