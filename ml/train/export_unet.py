#!/usr/bin/env python3
"""Export a provenance-bound trained LightUNet to dynamic ONNX for PixelMaster.

    python train/export_unet.py --checkpoint runs-v2/textured/ckpt/best.pt \
        --output exports/textured.onnx

Only current checkpoints with a frozen, disjoint split and a hash-matching schema-2
teacher manifest are accepted. Legacy/diagnostic checkpoints are explicitly rejected.
CPU numerical probes test serialization fidelity, NOT retouch quality or model training.
Output is the original, unclamped LightUNet.forward; consumers choose any final clipping.
Requires existing torch, onnx and onnxruntime; uses the legacy TorchScript ONNX exporter
(dynamo=False) and does not install packages, download weights, or launch training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from unet import LightUNet

PROBE_SHAPES = ((1, 3, 256, 256), (1, 3, 320, 384))
MAX_ABS_TOLERANCE = 1e-4


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_sha(obj: dict) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def is_sha(value) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


# Fixed policies derived from the committed feature manifests, not arbitrary hash maps.
# Legacy three-preset exports retain their original exact source-set requirement.
FEATURE_POLICIES = {
    'body_skin_unify': dict(sources={'body_tone', 'runtime'}, optional_sources=set(),
                           models={'native_body_skin_unify_v17', 'skin_full_seg'}, size=512,
                           degree_fields={'degree', 'body_skin_unify'}),
    'face_skin_unify': dict(sources={'face_tone', 'runtime'}, optional_sources=set(),
                           models={'face_color', 'skin_face_seg'}, size=512,
                           degree_fields={'degree', 'face_skin_unify'}),
    'body_neutral_gray': dict(sources={'body_neutral', 'blend', 'runtime'}, optional_sources=set(),
                             models={'zxh', 'skin_body_seg', 'skin_full_seg'}, size=512,
                             degree_fields={'neutral_gray'}),
    'eye_hxs': dict(sources={'eye_hxs', 'runtime'}, optional_sources={'generator', 'parser_rust'},
                    models={'hxs', 'engineering_parser22'}, size=256,
                    degree_fields={'eye_hxs'}),
    'flw': dict(sources={'flw', 'eye_hxs', 'runtime'}, optional_sources=set(),
                models={'flw', 'skin_face_seg'}, size=512,
                degree_fields={'degree', 'flw'}),
}
LEGACY_PRESETS = {'blemish', 'textured', 'neutral_gray'}


def validate_teacher_policy(payload, preset):
    sources = payload.get('source_sha256', {})
    if not isinstance(sources, dict) or not sources or not all(is_sha(h) for h in sources.values()):
        raise ValueError('teacher contract missing valid source hashes')
    models = payload.get('models')
    if not isinstance(models, dict) or not models or not all(isinstance(k,str) and k and is_sha(h) for k,h in models.items()):
        raise ValueError('teacher contract missing model hashes')
    params = payload.get('params')
    if not isinstance(params, dict) or not params or not isinstance(payload.get('size'), int):
        raise ValueError('teacher contract missing complete parameters/size')
    if preset in LEGACY_PRESETS:
        if set(sources) != {'retouch', 'runtime'}:
            raise ValueError('teacher contract missing runtime/retouch source hashes')
        return
    policy = FEATURE_POLICIES.get(preset)
    if policy is None:
        raise ValueError(f'unsupported teacher preset policy: {preset}')
    if not policy['sources'].issubset(sources) or not set(sources).issubset(policy['sources'] | policy['optional_sources']):
        raise ValueError(f'teacher feature source policy mismatch: {preset}')
    if not policy['models'].issubset(models):
        raise ValueError(f'teacher feature missing required model identity: {preset}')
    if payload['size'] != policy['size']:
        raise ValueError(f'teacher feature size mismatch: {preset}')
    if any(isinstance(params.get(name), bool) or params.get(name) != 100 for name in policy['degree_fields']):
        raise ValueError(f'teacher feature requires full degree100 endpoint: {preset}')
    if preset == 'body_skin_unify':
        if isinstance(params.get('twice_alpha'), bool) or params.get('twice_alpha') != 1:
            raise ValueError('native body skin unify requires twice_alpha=1 (not ZXH double alpha)')
        if 'body_color' in models or 'body_color_101' in models:
            raise ValueError('native body skin unify must not substitute SDK101 body_color')
        if payload.get('channel_order') != 'RGBengineering':
            raise ValueError('native body skin unify requires explicit RGBengineering channel adaptation')
        if (not isinstance(payload.get('mask_adaptation'), str) or
                not payload['mask_adaptation'].startswith('SKIN_FULL SDK32') or
                'body/full intersector stored mask' not in payload['mask_adaptation']):
            raise ValueError('native body skin unify mask adaptation must explicitly record SDK32/body-full stored mask')
        if not is_sha(payload.get('source_pairs_manifest_sha256')) or not is_sha(payload.get('generator_sha256')):
            raise ValueError('native body skin unify missing generator/source-pairs provenance hashes')
        if not isinstance(payload.get('mathematics'), str) or not payload['mathematics'].startswith('two native LUT stages;'):
            raise ValueError('native body skin unify must record two native LUT stages')


def validate_group_split(contract):
    groups = contract.get('source_groups')
    signature = contract.get('source_groups_sha256')
    if groups is None and signature is None: return
    if not isinstance(groups, dict) or not groups or not is_sha(signature) or canonical_sha(groups) != signature:
        raise ValueError('source group mapping/hash invalid')
    selected = set(contract['train'] + contract['val'])
    if set(groups) != selected or any(not isinstance(v,str) or not v.strip() for v in groups.values()):
        raise ValueError('source group membership missing/invalid')
    if {groups[k] for k in contract['train']} & {groups[k] for k in contract['val']}:
        raise ValueError('source group leakage across train/val: formal export refused')


def validate_checkpoint(checkpoint: dict) -> dict:
    """Fail closed on legacy, tampered, overlapping, or non-provenanced checkpoints.

    Returns a JSON-safe export identity. The external manifest is required to still
    exist and match the checkpoint hash, so a copied checkpoint alone is insufficient.
    """
    if not isinstance(checkpoint, dict):
        raise ValueError('legacy/invalid checkpoint: expected dictionary')
    contract = checkpoint.get('contract')
    if not isinstance(contract, dict) or not is_sha(checkpoint.get('contract_sha256')):
        raise ValueError('legacy checkpoint: missing frozen teacher/split contract; formal export refused')
    if checkpoint['contract_sha256'] != canonical_sha(contract):
        raise ValueError('checkpoint contract SHA-256 mismatch')
    if contract.get('schema_version') != 1:
        raise ValueError('unsupported split contract schema')
    for field in ('train', 'val'):
        ids = contract.get(field)
        if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids)
                or len(ids) != len(set(ids))):
            raise ValueError(f'invalid frozen split {field}: nonempty unique string IDs required')
    if set(contract['train']) & set(contract['val']):
        raise ValueError('train/val overlap: formal export refused')
    validate_group_split(contract)
    args = checkpoint.get('args')
    if not isinstance(args, dict) or not {'base', 'residual_scale', 'preset', 'crop'}.issubset(args):
        raise ValueError('checkpoint missing explicit architecture/training args')
    base, scale = args['base'], args['residual_scale']
    if isinstance(base, bool) or not isinstance(base, int) or not 1 <= base <= 256:
        raise ValueError('invalid LightUNet base channels')
    if isinstance(scale, bool) or not isinstance(scale, (float, int)) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('invalid LightUNet residual_scale')
    if args['preset'] != contract.get('preset') or args['crop'] != contract.get('crop'):
        raise ValueError('checkpoint args do not match frozen preset/crop')
    for field in ('epoch', 'step'):
        if isinstance(checkpoint.get(field), bool) or not isinstance(checkpoint.get(field), int) or checkpoint[field] < 1:
            raise ValueError(f'checkpoint has no completed training {field}; formal export refused')
    identity = contract.get('teacher')
    if not isinstance(identity, dict) or not is_sha(identity.get('sha256')) or not isinstance(identity.get('manifest'), str):
        raise ValueError('missing teacher manifest identity')
    manifest_path = Path(identity['manifest'])
    if not manifest_path.is_file() or file_sha(manifest_path) != identity['sha256']:
        raise ValueError('teacher manifest missing/changed; formal export refused')
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema') != 2:
        raise ValueError('legacy teacher manifest: schema-2 committed pair provenance required')
    entry = manifest.get('teachers', {}).get(args['preset'])
    if not isinstance(entry, dict) or not isinstance(entry.get('contract'), dict):
        raise ValueError('teacher manifest has no selected preset contract')
    payload = entry['contract']
    if not is_sha(entry.get('signature')) or entry['signature'] != canonical_sha(payload):
        raise ValueError('teacher preset signature mismatch')
    if payload.get('schema') != 2 or payload.get('preset') != args['preset']:
        raise ValueError('teacher preset/schema mismatch')
    validate_teacher_policy(payload, args['preset'])
    if not isinstance(checkpoint.get('model'), dict) or not checkpoint['model']:
        raise ValueError('checkpoint missing model state_dict')
    return dict(architecture=dict(name='LightUNet', in_ch=3, out_ch=3, base=base,
                                  residual_scale=float(scale)),
                preset=args['preset'], epoch=checkpoint['epoch'], step=checkpoint['step'],
                contract_sha256=checkpoint['contract_sha256'], teacher=identity,
                teacher_signature=entry['signature'], split_contract=contract)


def build_model(checkpoint: dict) -> LightUNet:
    """Load the exact saved architecture and all weights, with no clamp/wrapper."""
    args = checkpoint['args']
    model = LightUNet(base=args['base'], residual_scale=args['residual_scale'])
    model.load_state_dict(checkpoint['model'], strict=True)
    for name, value in model.state_dict().items():
        if not torch.isfinite(value).all():
            raise ValueError(f'nonfinite checkpoint tensor: {name}')
    return model.cpu().float().eval()


def numerical_checks(model, onnx_path: Path) -> list[dict]:
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.log_severity_level = 3
    session = ort.InferenceSession(str(onnx_path), options, providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(731)
    rows = []
    for shape in PROBE_SHAPES:
        # Random inputs are numerical serialization probes, never claimed as training data.
        x = rng.random(shape, dtype=np.float32)
        with torch.inference_mode():
            expected = model(torch.from_numpy(x)).cpu().numpy()
        actual = session.run(['output'], {'input': x})[0]
        if actual.shape != expected.shape or actual.shape != shape:
            raise ValueError(f'ONNX output shape mismatch at {shape}: {actual.shape}/{expected.shape}')
        if not np.isfinite(expected).all() or not np.isfinite(actual).all():
            raise ValueError(f'nonfinite numerical output at {shape}')
        delta = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        row = dict(input_shape=list(shape), output_shape=list(actual.shape),
                   max_abs=float(delta.max()), mean_abs=float(delta.mean()))
        rows.append(row)
        if row['max_abs'] > MAX_ABS_TOLERANCE:
            raise ValueError(f'ONNX fidelity failure: {row}; tolerance={MAX_ABS_TOLERANCE}')
    return rows


def export(checkpoint_path: Path, output: Path) -> dict:
    """Publish ONNX and its report only after checker and both CPU fidelity probes pass."""
    checkpoint_path, output = Path(checkpoint_path).resolve(), Path(output).resolve()
    report_path = output.with_suffix(output.suffix + '.export.json')
    if output.suffix.lower() != '.onnx': raise ValueError('--output must end in .onnx')
    if output == checkpoint_path or report_path == checkpoint_path:
        raise ValueError('output must not overwrite checkpoint')
    if output.exists() or report_path.exists():
        raise ValueError('export destination already exists; choose a new output/version')
    checkpoint_hash = file_sha(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    identity = validate_checkpoint(checkpoint)
    model = build_model(checkpoint)
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=output.parent, prefix='.', suffix='.tmp.onnx')
    os.close(fd)
    temp = Path(tmp_name)
    report_tmp = None
    try:
        sample = torch.zeros(PROBE_SHAPES[0], dtype=torch.float32)
        with torch.inference_mode():
            torch.onnx.export(model, sample, str(temp), dynamo=False,
                              input_names=['input'], output_names=['output'], opset_version=18,
                              do_constant_folding=True, export_params=True,
                              dynamic_axes={'input': {0: 'batch', 2: 'height', 3: 'width'},
                                            'output': {0: 'batch', 2: 'height', 3: 'width'}})
        import onnx
        onnx.checker.check_model(str(temp))
        checks = numerical_checks(model, temp)
        if file_sha(checkpoint_path) != checkpoint_hash:
            raise ValueError('checkpoint changed during export')
        # Also recheck teacher/split identity before publishing.
        validate_checkpoint(checkpoint)
        report = dict(schema_version=1, status='passed', checkpoint=str(checkpoint_path),
                      checkpoint_sha256=checkpoint_hash, onnx=str(output), onnx_sha256=file_sha(temp),
                      onnx_bytes=temp.stat().st_size, **identity,
                      numerical_validation=dict(provider='CPUExecutionProvider', probes=checks,
                                                max_abs_tolerance=MAX_ABS_TOLERANCE,
                                                scope='serialization fidelity only; not image quality evaluation'),
                      tensor_contract=dict(input='float32 NCHW RGB [0,1]', output='raw LightUNet.forward, unclamped',
                                           dynamic_axes=['batch', 'height', 'width'],
                                           qualified_spatial_sizes=[[256, 256], [320, 384]],
                                           recommended_spatial_multiple=16),
                      tooling=dict(torch=torch.__version__, onnx=onnx.__version__, dynamo=False, opset=18))
        fd, name = tempfile.mkstemp(dir=output.parent, prefix='.', suffix='.report.tmp')
        report_tmp = Path(name)
        with os.fdopen(fd, 'w') as f:
            json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
            f.flush(); os.fsync(f.fileno())
        os.replace(temp, output)
        os.replace(report_tmp, report_path)
        return report
    finally:
        if temp.exists(): temp.unlink()
        if report_tmp is not None and report_tmp.exists(): report_tmp.unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(argv)
    report = export(args.checkpoint, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
