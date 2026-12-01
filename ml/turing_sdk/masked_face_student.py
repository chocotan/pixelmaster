"""Lazy CPU consumer for the schema-3 head-local RGB+facemask FLW student.

This is a separate 4-input model, never a relabelled RGB3/body model. Supply an
already prepared head-local ROI and its matching facemask; there is no implicit
full-scene crop, resize or paste. The model clears mask-zero encoder colors and
bypasses original RGB to exact-zero output regions. Degree is ordinary external
source-to-endpoint interpolation, not Body ZXH's doubled/saturating formula.

No torch import/checkpoint deserialization, GPU selection, downloads or training.
Degree0 reads no model/report files and constructs no session. Positive calls
verify the export, parent/head teacher and frozen source-checkpoint lineage.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import threading

import numpy as np

from .student import PreparedEndpoint, _source_copy, _degree

ARCHITECTURE = 'MaskedFaceUNet-RGBMask4-RGB3-v1'
ROI_ADAPTER = 'face_skin_bbox_head_context1p4_resize512'
_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_SOURCE_REPORT = _ROOT / 'exports/flw-v9-strength100-committed7k.onnx.export.json'
_SOURCE_FILES = {name: _ROOT / 'turing_sdk' / (name + '.py') for name in ('flw', 'eye_hxs', 'runtime')}
_TENSOR = dict(input='float32 NCHW RGB[0,1]+facemask[0,1], 4 channels',
               output='3-channel RGB raw endpoint', spatial_multiple=16,
               zero_mask='torch.where exact RGB copy', soft_mask='condition only, no second multiply',
               encoder='mask-zero RGB cleared before convolution; original RGB output bypass')


def _sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _json(path):
    def reject(value): raise ValueError('nonfinite JSON constant: ' + value)
    try:
        result = json.loads(Path(path).read_text(), parse_constant=reject)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError('missing/invalid JSON provenance file: ' + str(path)) from exc
    if not isinstance(result, dict): raise ValueError('provenance JSON must be an object')
    return result


def _hash_file(path, expected, label):
    if not isinstance(path, (str, Path)) or not _valid_sha(expected):
        raise ValueError(label + ' path/SHA missing')
    path = Path(path).resolve()
    if not path.is_file() or _sha(path) != expected: raise ValueError(label + ' missing or SHA mismatch')
    return path


def _reference(value, label):
    if not isinstance(value, dict) or set(value) != {'path', 'sha256'}:
        raise ValueError(label + ' must contain exact path/SHA reference')
    return _hash_file(value['path'], value['sha256'], label)


def _groups(contract, label):
    train, val = contract.get('train'), contract.get('val')
    for ids in (train, val):
        if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i and '/' not in i and '\\' not in i and i not in ('.', '..') for i in ids)
                or len(ids) != len(set(ids))): raise ValueError(label + ' split IDs invalid')
    if set(train) & set(val): raise ValueError(label + ' train/val ID leakage')
    groups = contract.get('source_groups')
    if (not isinstance(groups, dict) or set(groups) != set(train + val)
            or any(not isinstance(g, str) or not g.strip() for g in groups.values())
            or _digest(groups) != contract.get('source_groups_sha256')):
        raise ValueError(label + ' source group coverage/SHA mismatch')
    if {groups[k] for k in train} & {groups[k] for k in val}: raise ValueError(label + ' source group leakage')
    return train, val, groups


def _teacher(manifest, label):
    entry = manifest.get('teachers', {}).get('flw', {})
    payload = entry.get('contract')
    if (manifest.get('schema') != 2 or not isinstance(payload, dict) or payload.get('schema') != 2
            or payload.get('preset') != 'flw' or payload.get('size') != 512
            or not _valid_sha(entry.get('signature')) or _digest(payload) != entry['signature']):
        raise ValueError(label + ' FLW teacher identity invalid')
    params, sources, models = payload.get('params'), payload.get('source_sha256'), payload.get('models')
    if not isinstance(params, dict) or any(isinstance(params.get(k), bool) or params.get(k) != 100 for k in ('degree', 'flw')):
        raise ValueError(label + ' FLW teacher must be degree100')
    if any(k in params and params[k] != 0 for k in ('neutral_gray','textured_smooth','blemish','qxc','hand_neutral_gray','uniform_skin_tone')):
        raise ValueError(label + ' teacher contains another active effect')
    if not isinstance(sources, dict) or set(sources) != set(_SOURCE_FILES) or not all(_valid_sha(h) for h in sources.values()):
        raise ValueError(label + ' FLW source policy mismatch')
    if not isinstance(models, dict) or not {'flw', 'skin_face_seg'}.issubset(models) or not all(_valid_sha(h) for h in models.values()):
        raise ValueError(label + ' FLW core model identities invalid')
    for name, path in _SOURCE_FILES.items(): _hash_file(path, sources[name], label + ' ' + name + ' source')
    return entry, payload


def verify_masked_face_report(model_path, report_path=None, source_report_path=None):
    """Read and hash provenance only; no torch/checkpoint deserialization or inference.

    source_report_path can relocate the old RGB3 FLW report. Its measured SHA is
    retained in the returned report, while its checkpoint/split/parent identities
    must exactly match the schema3 contract. The trainer does not currently store a
    source-export-report reference, so no nonexistent schema field is required.
    """
    model = Path(model_path).resolve()
    report_file = Path(report_path).resolve() if report_path else model.with_suffix('.onnx.export.json')
    report = _json(report_file)
    if (report.get('schema_version') != 3 or report.get('status') != 'passed'
            or report.get('feature') != 'flw' or report.get('architecture') != ARCHITECTURE):
        raise ValueError('expected schema3 head-local masked FLW4->RGB3 report')
    _hash_file(model, report.get('onnx_sha256'), 'masked face ONNX')
    _hash_file(report.get('checkpoint'), report.get('checkpoint_sha256'), 'masked face checkpoint')
    contract = report.get('contract')
    if not isinstance(contract, dict) or _digest(contract) != report.get('contract_sha256'):
        raise ValueError('masked face contract SHA mismatch')
    if (contract.get('schema_version') != 1 or contract.get('architecture') != ARCHITECTURE
            or contract.get('input_channels') != 4 or contract.get('output_channels') != 3
            or contract.get('preset') != 'flw' or isinstance(contract.get('degree_endpoint'), bool)
            or contract.get('degree_endpoint') != 100 or contract.get('roi_adaptername') != ROI_ADAPTER):
        raise ValueError('masked face architecture/degree/head ROI contract mismatch')
    if report.get('tensor_contract') != _TENSOR: raise ValueError('masked face tensor/encoder contract mismatch')
    train, val, groups = _groups(contract, 'head')
    source_checkpoint = _hash_file(contract.get('source_checkpoint'), contract.get('source_checkpoint_sha256'), 'source RGB FLW checkpoint')
    if not _valid_sha(contract.get('source_contract_sha256')): raise ValueError('source contract SHA missing')
    teacher = contract.get('teacher')
    if not isinstance(teacher, dict) or set(teacher) != {'manifest', 'sha256'}: raise ValueError('head teacher reference missing')
    child_path = _hash_file(teacher['manifest'], teacher['sha256'], 'head teacher manifest')
    child = _json(child_path); child_entry, child_payload = _teacher(child, 'head')
    if child_entry['signature'] != contract.get('teacher_signature'): raise ValueError('head teacher signature mismatch')
    parent_ref = contract.get('parent_manifest'); parent_path = _reference(parent_ref, 'parent manifest')
    if child.get('parent_manifest', child_payload.get('parent_manifest')) != parent_ref or child_payload.get('parent_manifest') != parent_ref:
        raise ValueError('head/contract parent reference mismatch')
    if child.get('roi_adaptername') != ROI_ADAPTER or child_payload.get('roi_adaptername') != ROI_ADAPTER:
        raise ValueError('unknown head ROI adapter')
    if not _valid_sha(child_payload.get('head_crop_generator_sha256')): raise ValueError('head crop generator identity missing')
    parent = _json(parent_path); parent_entry, parent_payload = _teacher(parent, 'parent')
    for key in ('source_sha256', 'models', 'params'):
        if child_payload[key] != parent_payload[key]: raise ValueError('head adapter changed parent ' + key)
    old_path = Path(source_report_path).resolve() if source_report_path else _DEFAULT_SOURCE_REPORT
    old = _json(old_path); old_split = old.get('split_contract')
    if (old.get('schema_version') != 1 or old.get('status') != 'passed' or old.get('preset') != 'flw'
            or old.get('checkpoint_sha256') != contract['source_checkpoint_sha256']
            or Path(old.get('checkpoint', '')).resolve() != source_checkpoint
            or not isinstance(old_split, dict) or _digest(old_split) != old.get('contract_sha256')
            or old.get('contract_sha256') != contract['source_contract_sha256']):
        raise ValueError('source RGB FLW export/checkpoint/contract identity mismatch')
    old_train, old_val, old_groups = _groups(old_split, 'parent')
    expected_parent = dict(manifest=str(parent_path), sha256=parent_ref['sha256'])
    if (old.get('teacher') != expected_parent or old_split.get('teacher') != expected_parent
            or old.get('teacher_signature') != parent_entry['signature']):
        raise ValueError('source export teacher does not match head parent')
    if train != old_train or val != old_val or groups != old_groups:
        raise ValueError('head split/groups changed from source RGB checkpoint')
    commits, parent_commits = contract.get('commit_sha256'), contract.get('parent_commit_sha256')
    ids = set(train + val)
    if not isinstance(commits, dict) or set(commits) != ids or not isinstance(parent_commits, dict) or set(parent_commits) != ids:
        raise ValueError('head/parent commit ID coverage mismatch')
    pairs = Path(contract.get('pairs', '')).resolve()
    if pairs != child_path.parent: raise ValueError('head pairs/teacher path mismatch')
    for key in ids:
        child_commit_path = _hash_file(pairs/'commits'/(key+'.json'), commits[key], 'head commit')
        parent_commit_path = _reference(parent_commits[key], 'parent commit')
        if parent_commit_path != (parent_path.parent/'commits'/(key+'.json')).resolve(): raise ValueError('parent commit path/ID mismatch')
        cc, pc = _json(child_commit_path), _json(parent_commit_path)
        if (cc.get('schema') != 2 or pc.get('schema') != 2 or cc.get('status') != 'complete' or pc.get('status') != 'complete'
                or cc.get('parent_commit') != parent_commits[key]
                or cc.get('source_group_id') != groups[key] or pc.get('source_group_id') != groups[key]
                or not _valid_sha(cc.get('source_sha256')) or cc.get('source_sha256') != pc.get('source_sha256')
                or cc.get('teacher_signatures', {}).get('flw') != child_entry['signature']
                or pc.get('teacher_signatures', {}).get('flw') != parent_entry['signature']):
            raise ValueError('head/parent commit lineage mismatch')
        roi = cc.get('parent_crop_xywh')
        if (not isinstance(roi, list) or len(roi) != 4 or any(isinstance(v, bool) or not isinstance(v, int) for v in roi)
                or min(roi[:2]) < 0 or min(roi[2:]) < 1 or roi[0]+roi[2] > 512 or roi[1]+roi[3] > 512):
            raise ValueError('head parent crop must be valid parent512 ROI')
    numerical = report.get('numerical_validation', {})
    tol = numerical.get('max_abs_tolerance'); probes = numerical.get('probes')
    if (numerical.get('provider') != 'CPUExecutionProvider' or isinstance(tol, bool)
            or not isinstance(tol, (float, int)) or not np.isfinite(tol) or not 0 < tol <= 1e-4
            or not isinstance(probes, list)):
        raise ValueError('invalid CPU numerical validation')
    required = {(256,256,0.0),(256,256,.25),(256,256,1.0),(320,384,0.0),(320,384,.25),(320,384,1.0)}
    found = set()
    for probe in probes:
        shape, error, m = probe.get('input_shape'), probe.get('max_abs'), probe.get('mask')
        if (not isinstance(shape, list) or len(shape) != 4 or shape[:2] != [1,4]
                or not all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in shape)
                or isinstance(error, bool) or not isinstance(error, (float,int)) or not np.isfinite(error) or not 0 <= error <= tol
                or isinstance(m, bool) or not isinstance(m, (float,int)) or not np.isfinite(m) or m not in (0,.25,1)):
            raise ValueError('invalid masked face numerical probe')
        found.add((shape[2], shape[3], m))
    if found != required: raise ValueError('six mask0/soft/1 numerical probes required')
    report['source_export_report_path'] = str(old_path.resolve())
    report['source_export_report_sha256'] = _sha(old_path)
    return report


def _facemask(value, shape):
    if value is None: raise ValueError('positive FLW degree requires explicit head-local facemask')
    mask = np.asarray(value)
    if mask.shape == shape[:2]: mask = mask[..., None]
    if mask.shape != shape[:2]+(1,) or mask.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('facemask must be matching HW/HW1 float32/float64')
    if not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1: raise ValueError('facemask must be finite [0,1]')
    return np.array(mask, copy=True, order='C')


class MaskedFaceStudent:
    """Head-local FLW model. Constructor is lazy; session_factory(path) supports fixtures.

    Caller owns the scene→head ROI adaptation and paste-back. Masked RGB is cleared
    internally by the exported architecture, not by this wrapper, which must retain
    original RGB for its output bypass. No implicit full-frame inference is performed.
    """
    def __init__(self, model_path, session_factory=None, report_path=None, source_report_path=None):
        self.model_path = Path(model_path).resolve()
        self.report_path, self.source_report_path = report_path, source_report_path
        self._factory, self._session, self._lock, self.report = session_factory, None, threading.Lock(), None

    @property
    def session_loaded(self): return self._session is not None

    def _get_session(self):
        with self._lock:
            if self._session is None:
                self.report = verify_masked_face_report(self.model_path, self.report_path, self.source_report_path)
                if self._factory is None:
                    import onnxruntime as ort
                    opts = ort.SessionOptions(); opts.intra_op_num_threads = 2; opts.inter_op_num_threads = 1; opts.log_severity_level = 3
                    session = ort.InferenceSession(str(self.model_path), opts, providers=['CPUExecutionProvider'])
                else: session = self._factory(str(self.model_path))
                ins, outs = session.get_inputs(), session.get_outputs()
                if len(ins) != 1 or len(outs) != 1: raise ValueError('masked face session needs one input/output')
                for value, channels in ((ins[0],4),(outs[0],3)):
                    if value.type != 'tensor(float)' or len(value.shape) != 4 or value.shape[1] != channels:
                        raise ValueError('masked face session requires float32 N4HW→N3HW')
                    if any(isinstance(v,int) for v in value.shape[2:]): raise ValueError('masked face spatial axes must be dynamic')
                self._input_name, self._output_name = ins[0].name, outs[0].name
                self._session = session
            return self._session

    def process(self, headrgb01, facemask01=None, degree=100):
        degree = _degree(degree)
        if degree == 0: return _source_copy(headrgb01)
        return self.prepare(headrgb01, facemask01).at(degree)

    def prepare(self, headrgb01, facemask01):
        source = _source_copy(headrgb01); mask = _facemask(facemask01, source.shape)
        height, width = source.shape[:2]; ph, pw = (-height)%16, (-width)%16
        rgb32 = source.astype(np.float32)
        padded_rgb = np.pad(rgb32, ((0,ph),(0,pw),(0,0)), mode='edge')
        padded_mask = np.pad(mask.astype(np.float32), ((0,ph),(0,pw),(0,0)), mode='constant')
        x = np.ascontiguousarray(np.concatenate([padded_rgb,padded_mask],axis=2).transpose(2,0,1)[None],dtype=np.float32)
        session = self._get_session()
        outputs = session.run([self._output_name], {self._input_name:x})
        if not isinstance(outputs,(list,tuple)) or len(outputs)!=1: raise ValueError('masked face returned invalid output list')
        raw = np.asarray(outputs[0])
        if raw.shape != (1,3,height+ph,width+pw) or raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError('masked face output shape/dtype/finite failure')
        hwc = raw[0].transpose(1,2,0); zero = padded_mask[...,0] == 0
        if not np.array_equal(hwc[zero],padded_rgb[zero]):
            raise ValueError('masked face model changed mask-zero RGB before clipping')
        endpoint = np.clip(hwc[:height,:width],0,1).astype(source.dtype)
        endpoint = np.where(mask > 0, endpoint, source)
        return PreparedEndpoint(source, endpoint, preset='flw')


__all__ = ['MaskedFaceStudent', 'verify_masked_face_report']
