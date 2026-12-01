"""Verified strength-100 student endpoints with an external degree slider.

The exported LightUNet predicts an *unclamped finished image*, not a raw 图灵 control
map. Its teacher mask is already baked into that image. Display first clips the
endpoint to [0, 1], then computes ``source + (endpoint-source) * degree/100``.
No second mask, LinearLight pass, input resize, or degree-conditioned inference is
applied here. This is the face/full-strength endpoint contract; it does not claim
original Body ZXH's doubled-strength/saturating-mask behavior.

Example (float32 HWC RGB in [0, 1], CPU inference by default)::

    model = StudentEndpointModel('exports/textured-v4-strength100.onnx', preset='textured')
    original = model.process(image, degree=0)    # exact copy; no ORT session loaded
    prepared = model.prepare(image)             # one inference, owns source/endpoint copies
    half = prepared.at(50)                     # cached endpoint; no inference
    full = prepared.at(100)

The sidecar ``<model>.onnx.export.json`` and its hash-matching teacher manifest are
required. Verification certifies artifact/provenance and the recorded serialization
checks, not visual quality. An identical relocated manifest may be supplied with
``teacher_manifest_path=...``; the original absolute ONNX path is informational.
"""
from __future__ import annotations

import hashlib
import json
import math
from numbers import Real
from pathlib import Path
import threading
from typing import Any, Callable

import numpy as np

_PRESET_FIELD = {'textured': 'textured_smooth', 'neutral_gray': 'neutral_gray', 'blemish': 'blemish'}
# Lightweight policy copy of train/export_unet.py; never import torch or teacher modules.
_FEATURE_POLICIES = {
    'body_skin_unify': dict(sources={'body_tone', 'runtime'}, optional_sources=set(),
                           models={'native_body_skin_unify_v17', 'skin_full_seg'}, size=512,
                           degree_fields={'degree', 'body_skin_unify'}),
    'face_skin_unify': dict(sources={'face_tone', 'runtime'}, optional_sources=set(),
                           models={'face_color', 'skin_face_seg'}, size=512, degree_fields={'degree', 'face_skin_unify'}),
    'body_neutral_gray': dict(sources={'body_neutral', 'blend', 'runtime'}, optional_sources=set(),
                             models={'zxh', 'skin_body_seg', 'skin_full_seg', 'skin_seg_native'}, size=512, degree_fields={'neutral_gray'}),
    'eye_hxs': dict(sources={'eye_hxs', 'runtime'}, optional_sources={'generator', 'parser_rust'},
                    models={'hxs', 'engineering_parser22'}, size=256, degree_fields={'eye_hxs'}),
    'flw': dict(sources={'flw', 'eye_hxs', 'runtime'}, optional_sources=set(),
                models={'flw', 'skin_face_seg'}, size=512, degree_fields={'degree', 'flw'}),
}
_ROOT = Path(__file__).resolve().parent.parent
_SOURCE_PATHS = {name: _ROOT / 'turing_sdk' / (name + '.py')
                 for name in ('face_tone', 'body_tone', 'body_neutral', 'blend', 'runtime', 'eye_hxs', 'flw')}
_SOURCE_PATHS.update(generator=_ROOT / 'tools/gen_eye_hxs_pairs.py',
                     parser_rust=_ROOT.parent / 'rust/pm-ai/src/parser.rs')
_EFFECT_FIELDS = ('neutral_gray', 'textured_smooth', 'blemish', 'qxc',
                  'hand_neutral_gray', 'uniform_skin_tone')
_INPUT_CONTRACT = 'float32 NCHW RGB [0,1]'
_OUTPUT_CONTRACT = 'raw LightUNet.forward, unclamped'


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _canonical_sha(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _reject_constant(value: str):
    raise ValueError(f'nonfinite JSON constant: {value}')


def _load_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding='utf-8'), parse_constant=_reject_constant)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f'cannot read JSON contract: {path}') from exc
    if not isinstance(data, dict):
        raise ValueError(f'JSON contract must be an object: {path}')
    return data


def _number(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(value, Real) and math.isfinite(float(value))


def _degree(value: Any) -> float:
    if not _number(value) or not 0 <= value <= 100:
        raise ValueError('degree must be a finite scalar in [0, 100]')
    return float(value)


def _source_copy(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError('image must be an HxWx3 RGB numpy array')
    if image.shape[0] < 1 or image.shape[1] < 1:
        raise ValueError('image height and width must be positive')
    if image.dtype not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('image must have float32 or float64 dtype with values in [0, 1]')
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('image values must be finite and in [0, 1]')
    return np.array(image, copy=True, order='C')


def _verify_blemish_attestation(payload: dict) -> None:
    """Verify the recorded research review is bound to the exact un-attested teacher.

    The generator signs a base payload with ``teacher_validation=None`` and stores
    that signature under the attestation's teacher_signatures. The final preset
    signature includes the attestation as well. This check follows that actual
    schema and also checks the referenced local evidence files, without importing
    any teacher code, evaluating images, or claiming universal visual correctness.
    """
    models = payload.get('models')
    if (not isinstance(models, dict) or set(models) != {'blemish', 'lama_inpaint', 'skin_full_seg'}
            or not all(_is_sha(value) for value in models.values())):
        raise ValueError('blemish teacher must bind blemish/LaMa/skin model hashes')
    sources = payload.get('source_sha256')
    if (not isinstance(sources, dict) or set(sources) != {'retouch', 'runtime'}
            or not all(_is_sha(value) for value in sources.values())):
        raise ValueError('blemish teacher must bind runtime/retouch source hashes')
    validation = payload.get('teacher_validation')
    if not isinstance(validation, dict) or validation.get('validated') is not True:
        raise ValueError('blemish teacher requires a validated research attestation')
    if not _number(validation.get('degree')) or validation['degree'] != 100:
        raise ValueError('blemish attestation degree must be 100')
    if validation.get('preset', 'blemish') != 'blemish':
        raise ValueError('blemish attestation preset mismatch')
    scope = validation.get('scope')
    if not isinstance(scope, str) or not scope.strip():
        raise ValueError('blemish attestation must state its review scope')
    base_payload = dict(payload, teacher_validation=None)
    signatures = validation.get('teacher_signatures')
    if (not isinstance(signatures, dict) or set(signatures) != {'blemish'}
            or not _is_sha(signatures.get('blemish'))
            or signatures['blemish'] != _canonical_sha(base_payload)):
        raise ValueError('blemish attestation base teacher signature mismatch')
    evidence = validation.get('evidence')
    if not isinstance(evidence, list) or not evidence:
        raise ValueError('blemish attestation requires nonempty evidence records')
    for item in evidence:
        if (not isinstance(item, dict) or not isinstance(item.get('path'), str)
                or not item['path'].strip() or not _is_sha(item.get('sha256'))):
            raise ValueError('blemish attestation evidence must contain path and SHA-256')
        path = Path(item['path'])
        if not path.is_file() or _sha256(path) != item['sha256']:
            raise ValueError('blemish attestation evidence is missing or its SHA-256 changed')


def _verify_groups(split: dict, required: bool = False) -> None:
    groups, signature = split.get('source_groups'), split.get('source_groups_sha256')
    if groups is None and signature is None and not required:
        return
    if not isinstance(groups, dict) or not groups or not _is_sha(signature) or _canonical_sha(groups) != signature:
        raise ValueError('source group mapping/hash invalid')
    selected = set(split['train'] + split['val'])
    if set(groups) != selected or any(not isinstance(v, str) or not v.strip() for v in groups.values()):
        raise ValueError('source group ID coverage invalid')
    if {groups[k] for k in split['train']} & {groups[k] for k in split['val']}:
        raise ValueError('source group leakage across train/val')


def _verify_feature(payload: dict, preset: str) -> None:
    policy = _FEATURE_POLICIES[preset]
    sources, models, params = payload.get('source_sha256'), payload.get('models'), payload.get('params')
    if (not isinstance(sources, dict) or not policy['sources'].issubset(sources)
            or not set(sources).issubset(policy['sources'] | policy['optional_sources'])
            or not all(_is_sha(v) for v in sources.values())):
        raise ValueError('teacher feature source policy mismatch')
    if (not isinstance(models, dict) or not policy['models'].issubset(models)
            or not all(isinstance(k, str) and k and _is_sha(v) for k, v in models.items())):
        raise ValueError('teacher feature required model identities missing/invalid')
    if isinstance(payload.get('size'), bool) or payload.get('size') != policy['size']:
        raise ValueError('teacher feature size mismatch')
    if not isinstance(params, dict) or any(not _number(params.get(k)) or params[k] != 100 for k in policy['degree_fields']):
        raise ValueError('teacher feature requires degree 100')
    selected = 'neutral_gray' if preset == 'body_neutral_gray' else None
    if any(k in params and k != selected and (not _number(params[k]) or params[k] != 0) for k in _EFFECT_FIELDS):
        raise ValueError('teacher feature has another active effect')
    if preset == 'body_skin_unify':
        if not _number(params.get('twice_alpha')) or params['twice_alpha'] != 1:
            raise ValueError('body skin unify requires twice_alpha=1, not ZXH double alpha')
        if 'body_color' in models or 'body_color_101' in models:
            raise ValueError('native body skin unify must not substitute SDK101 body_color')
        if payload.get('channel_order') != 'RGBengineering':
            raise ValueError('body skin unify requires explicit RGBengineering adaptation')
        adaptation = payload.get('mask_adaptation')
        if (not isinstance(adaptation, str) or not adaptation.startswith('SKIN_FULL SDK32')
                or 'body/full intersector stored mask' not in adaptation):
            raise ValueError('body skin unify mask adaptation must record SDK32/body-full stored mask')
        if not _is_sha(payload.get('generator_sha256')) or not _is_sha(payload.get('source_pairs_manifest_sha256')):
            raise ValueError('body skin unify missing generator/source-pairs provenance hashes')
        math_contract = payload.get('mathematics')
        if not isinstance(math_contract, str) or not math_contract.startswith('two native LUT stages;'):
            raise ValueError('body skin unify must record two native LUT stages')
    for name, expected in sources.items():
        path = _SOURCE_PATHS[name]
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError('teacher feature source file missing/changed: ' + name)


def _verify_report(model_path: Path, report_path: Path, preset: str,
                   teacher_manifest_path: Path | None) -> dict:
    report = _load_json(report_path)
    if report.get('schema_version') != 1 or report.get('status') != 'passed':
        raise ValueError('export report must have schema_version=1 and status=passed')
    if report.get('preset') != preset:
        raise ValueError('export preset does not match requested preset')
    expected_sha = report.get('onnx_sha256')
    if not _is_sha(expected_sha) or not model_path.is_file() or _sha256(model_path) != expected_sha:
        raise ValueError('ONNX file is missing or its SHA-256 does not match export report')
    size = report.get('onnx_bytes')
    if isinstance(size, bool) or not isinstance(size, int) or size != model_path.stat().st_size:
        raise ValueError('ONNX byte size does not match export report')
    if not _is_sha(report.get('checkpoint_sha256')):
        raise ValueError('export report is missing checkpoint SHA-256')
    for field in ('epoch', 'step'):
        v = report.get(field)
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError(f'export report has no completed training {field}')

    architecture = report.get('architecture')
    if not isinstance(architecture, dict) or (architecture.get('name'), architecture.get('in_ch'),
                                             architecture.get('out_ch')) != ('LightUNet', 3, 3):
        raise ValueError('export architecture must be a three-channel LightUNet')
    tensor = report.get('tensor_contract')
    if not isinstance(tensor, dict) or tensor.get('input') != _INPUT_CONTRACT or tensor.get('output') != _OUTPUT_CONTRACT:
        raise ValueError('unsupported export tensor contract')
    if tensor.get('recommended_spatial_multiple') != 16:
        raise ValueError('export must declare spatial multiple 16')
    axes = tensor.get('dynamic_axes')
    if not isinstance(axes, list) or not {'height', 'width'}.issubset(axes):
        raise ValueError('export must declare dynamic spatial axes')
    numerical = report.get('numerical_validation')
    if not isinstance(numerical, dict) or numerical.get('provider') != 'CPUExecutionProvider':
        raise ValueError('export must include CPU serialization validation')
    tolerance = numerical.get('max_abs_tolerance')
    probes = numerical.get('probes')
    if not _number(tolerance) or not 0 < tolerance <= 1e-4 or not isinstance(probes, list) or not probes:
        raise ValueError('invalid export numerical validation')
    for probe in probes:
        if (not isinstance(probe, dict) or not _number(probe.get('max_abs'))
                or not 0 <= probe['max_abs'] <= tolerance):
            raise ValueError('export numerical probe did not pass its tolerance')

    split = report.get('split_contract')
    if not isinstance(split, dict) or report.get('contract_sha256') != _canonical_sha(split):
        raise ValueError('export frozen split contract SHA-256 mismatch')
    if split.get('schema_version') != 1 or split.get('preset') != preset:
        raise ValueError('export split schema/preset mismatch')
    for field in ('train', 'val'):
        ids = split.get(field)
        if (not isinstance(ids, list) or not ids or not all(isinstance(i, str) and i for i in ids)
                or len(ids) != len(set(ids))):
            raise ValueError('export split must contain nonempty unique train/val IDs')
    if set(split['train']) & set(split['val']):
        raise ValueError('export train/val IDs overlap')
    _verify_groups(split, required=preset in _FEATURE_POLICIES)
    teacher = report.get('teacher')
    if (not isinstance(teacher, dict) or not isinstance(teacher.get('manifest'), str)
            or not _is_sha(teacher.get('sha256')) or split.get('teacher') != teacher):
        raise ValueError('export teacher identity is missing or inconsistent')
    manifest_path = teacher_manifest_path if teacher_manifest_path is not None else Path(teacher['manifest'])
    if not manifest_path.is_file() or _sha256(manifest_path) != teacher['sha256']:
        raise ValueError('teacher manifest is missing or its SHA-256 changed')
    manifest = _load_json(manifest_path)
    if manifest.get('schema') != 2:
        raise ValueError('teacher manifest must use schema 2')
    teachers = manifest.get('teachers')
    entry = teachers.get(preset) if isinstance(teachers, dict) else None
    payload = entry.get('contract') if isinstance(entry, dict) else None
    if not isinstance(payload, dict) or payload.get('schema') != 2 or payload.get('preset') != preset:
        raise ValueError('teacher manifest has no matching preset contract')
    signature = entry.get('signature')
    if (not _is_sha(signature) or signature != _canonical_sha(payload)
            or report.get('teacher_signature') != signature):
        raise ValueError('teacher preset signature mismatch')
    if preset in _FEATURE_POLICIES:
        _verify_feature(payload, preset)
    else:
        params = payload.get('params')
        if not isinstance(params, dict) or not _number(params.get(_PRESET_FIELD[preset])) or params[_PRESET_FIELD[preset]] != 100:
            raise ValueError('teacher Params must specify degree 100 for the selected preset')
        if preset != 'blemish' and params.get('blend_mode') != 'linear_light_opaque_candidate':
            raise ValueError('teacher must use the recovered opaque LinearLight contract')
        if any(not _number(params.get(k)) or params[k] != 0 for k in _EFFECT_FIELDS if k != _PRESET_FIELD[preset]):
            raise ValueError('teacher Params must contain only the selected full-strength effect')
        if preset == 'blemish':
            _verify_blemish_attestation(payload)
    return report


class PreparedEndpoint:
    """An owned source snapshot and clipped endpoint; ``at`` never runs a network.

    ``source`` and ``endpoint`` properties return copies, so neither mutation of the
    original image nor a returned array can change future slider results.
    """
    __slots__ = ('_source', '_endpoint', 'preset')

    def __init__(self, source: np.ndarray, endpoint: np.ndarray, *, preset: str):
        self._source = _source_copy(source)
        endpoint = np.asarray(endpoint)
        if endpoint.shape != self._source.shape or not np.isfinite(endpoint).all():
            raise ValueError('endpoint must be finite and have the same HxWx3 shape as source')
        self._endpoint = np.array(np.clip(endpoint, 0, 1), dtype=self._source.dtype, copy=True, order='C')
        self._source.setflags(write=False)
        self._endpoint.setflags(write=False)
        self.preset = preset

    @property
    def source(self) -> np.ndarray:
        return self._source.copy()

    @property
    def endpoint(self) -> np.ndarray:
        return self._endpoint.copy()

    def at(self, degree: float = 100) -> np.ndarray:
        degree = _degree(degree)
        if degree == 0:
            return self._source.copy()
        if degree == 100:
            return self._endpoint.copy()
        amount = self._source.dtype.type(degree / 100.0)
        return self._source + (self._endpoint - self._source) * amount


def _mask_copy(mask, source_shape, name):
    value = np.asarray(mask, dtype=np.float32)
    if value.shape != source_shape[:2] + (1,) or not np.isfinite(value).all() or value.min() < 0 or value.max() > 1:
        raise ValueError(name + ' must be finite HxWx1 in [0,1]')
    return value.copy()


class PreparedBodyEndpoint(PreparedEndpoint):
    """Three-channel body candidate with caller-supplied SAME teacher blend mask.

    Endpoint100 already contains sat(2*m). For d, use sat(2*m*d/100)/sat(2*m),
    never ordinary lerp or a second multiplication by the soft mask. Mask must be
    the combined Body*Full*(1-Navels) in exactly the supplied crop coordinates;
    the three-channel student does not infer it and is not a four-channel model.
    """
    __slots__ = ('_blend_mask',)

    def __init__(self, source, endpoint, blend_mask):
        source = _source_copy(source)
        mask = _mask_copy(blend_mask, source.shape, 'body blend_mask')
        endpoint = np.asarray(endpoint)
        if endpoint.shape != source.shape or not np.isfinite(endpoint).all():
            raise ValueError('body endpoint must be finite matching HxWx3')
        # Gate exact zero support, without attenuating nonzero soft mask a second time.
        endpoint = np.where(mask == 0, source, np.clip(endpoint, 0, 1))
        super().__init__(source, endpoint, preset='body_neutral_gray')
        mask.setflags(write=False)
        self._blend_mask = mask

    @property
    def blend_mask(self):
        return self._blend_mask.copy()

    def at(self, degree=100):
        degree = _degree(degree)
        if degree == 0: return self._source.copy()
        if degree == 100: return self._endpoint.copy()
        full = np.clip(2*self._blend_mask, 0, 1)
        active = np.clip(2*self._blend_mask*np.float32(degree/100), 0, 1)
        ratio = np.divide(active, full, out=np.zeros_like(active), where=full > 0)
        return self._source + (self._endpoint-self._source)*ratio


def create_body_prepared(source, endpoint100, blend_mask):
    """Construct a body cache only with the explicit same-coordinate blend mask."""
    return PreparedBodyEndpoint(source, endpoint100, blend_mask)


class StudentEndpointModel:
    """Lazy CPU ONNX inference for a provenance-verified degree-100 student.

    ``preset`` is required. In addition to the original textured/neutral_gray/blemish
    roles, fixed policies support face_skin_unify, body_skin_unify, body_neutral_gray, eye_hxs and flw.
    Blemish requires a hash-bound local research review/evidence attestation; new
    features require immutable source files and source-group-isolated split records.
    Body positive calls require ``mask=combined_body_blend_mask``. Body neutral uses
    saturating PreparedBodyEndpoint; body skin unify uses standard linear PreparedEndpoint
    with an exact zero-mask background gate. Neither reapplies a nonzero soft mask.
    Raw eye calls alone do not certify iris protection.
    Session construction is deferred until a positive-degree call or ``prepare``. An optional
    factory receives ``(model_path, providers=['CPUExecutionProvider'])``; this is also
    the narrow injection point for tests. No GPU provider is selected by default.
    """

    def __init__(self, model_path: str | Path, *, preset: str,
                 report_path: str | Path | None = None,
                 teacher_manifest_path: str | Path | None = None,
                 session_factory: Callable[..., Any] | None = None):
        if preset not in _PRESET_FIELD and preset not in _FEATURE_POLICIES:
            raise ValueError('unsupported student preset')
        self.model_path = Path(model_path).resolve()
        self.preset = preset
        report_file = Path(report_path).resolve() if report_path is not None else Path(str(self.model_path) + '.export.json')
        manifest_file = Path(teacher_manifest_path).resolve() if teacher_manifest_path is not None else None
        self._report_path, self._manifest_override = report_file, manifest_file
        self._report = _verify_report(self.model_path, report_file, preset, manifest_file)
        self._factory = session_factory
        self._session = None
        self._session_lock = threading.Lock()

    @property
    def session_loaded(self) -> bool:
        """Whether lazy inference initialization has happened (degree0 leaves it false)."""
        return self._session is not None

    @property
    def report(self) -> dict:
        """Independent copy of the verified export report, not a quality certificate."""
        return json.loads(json.dumps(self._report))

    def _get_session(self):
        with self._session_lock:
            if self._session is None:
                if _sha256(self.model_path) != self._report['onnx_sha256']:
                    raise ValueError('ONNX SHA-256 changed before session load')
                if self.preset in _FEATURE_POLICIES:
                    _verify_report(self.model_path, self._report_path, self.preset, self._manifest_override)
                factory = self._factory
                if factory is None:
                    import onnxruntime as ort
                    factory = ort.InferenceSession
                session = factory(str(self.model_path), providers=['CPUExecutionProvider'])
                inputs, outputs = session.get_inputs(), session.get_outputs()
                if len(inputs) != 1 or len(outputs) != 1:
                    raise ValueError('student session must have one input and one output')
                for value in (inputs[0], outputs[0]):
                    if (value.type != 'tensor(float)' or len(value.shape) != 4
                            or value.shape[1] != 3):
                        raise ValueError('student session requires float32 NCHW with three channels')
                    if any(isinstance(d, int) for d in value.shape[2:]):
                        raise ValueError('student session must have dynamic spatial dimensions')
                self._input_name, self._output_name = inputs[0].name, outputs[0].name
                self._session = session
            return self._session

    def prepare(self, image: np.ndarray, mask=None) -> PreparedEndpoint:
        """Run once at native image size (pad to 16, no resize), returning a cached endpoint."""
        source = _source_copy(image)
        if self.preset in ('body_neutral_gray', 'body_skin_unify'):
            if mask is None: raise ValueError('body student requires explicit combined blend mask')
            mask = _mask_copy(mask, source.shape, 'body blend_mask')
        elif mask is not None:
            raise ValueError('mask argument is reserved for body; eye protection uses prepare_masked')
        height, width = source.shape[:2]
        ph, pw = (-height) % 16, (-width) % 16
        padded = np.pad(source, ((0, ph), (0, pw), (0, 0)), mode='edge')
        tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
        session = self._get_session()
        predictions = session.run([self._output_name], {self._input_name: tensor})
        if not isinstance(predictions, (list, tuple)) or len(predictions) != 1:
            raise ValueError('student session returned an invalid output list')
        raw = np.asarray(predictions[0])
        if raw.shape != tensor.shape or raw.dtype != np.float32 or not np.isfinite(raw).all():
            raise ValueError('student output must be finite float32 with the padded input shape')
        endpoint = raw[0, :, :height, :width].transpose(1, 2, 0)
        if self.preset == 'body_neutral_gray':
            return create_body_prepared(source, endpoint, mask)
        if self.preset == 'body_skin_unify':
            # Degree100 endpoint already bakes the soft body mask. Only zero support
            # is restored here; ordinary degree/100 (no ZXH x2) remains external.
            endpoint = np.where(mask == 0, source, np.clip(endpoint, 0, 1))
        return PreparedEndpoint(source, endpoint, preset=self.preset)

    def prepare_masked(self, image, allow_mask, preserved_mask=None):
        """Optional hard protection for eye_hxs/flw/face_skin_unify linear endpoints.

        Caller masks are explicit engineering qualifiers: zero allowance and positive
        preserved support stay exactly source. Nonzero allowance is not multiplied
        twice because the endpoint already includes its teacher soft mask. The raw
        prepare/process APIs remain unchanged and do not certify regional protection.
        Body endpoints must use their separate prepare(mask=...) paths instead.
        """
        if self.preset not in ('eye_hxs', 'flw', 'face_skin_unify'):
            raise ValueError('prepare_masked is only for eye_hxs, flw or face_skin_unify')
        source = _source_copy(image)
        allow = _mask_copy(allow_mask, source.shape, 'allow_mask')
        preserved = np.zeros_like(allow) if preserved_mask is None else _mask_copy(preserved_mask, source.shape, 'preserved_mask')
        result = self.prepare(source)
        endpoint = np.where((allow == 0) | (preserved > 0), source, result.endpoint)
        return PreparedEndpoint(source, endpoint, preset=self.preset)

    def process(self, image: np.ndarray, degree: float = 100, **kwargs) -> np.ndarray:
        """Return a fresh result; degree 0 is exact identity and never loads/runs a session."""
        if kwargs and (self.preset not in ('body_neutral_gray', 'body_skin_unify') or set(kwargs) != {'mask'}):
            raise TypeError('only body_neutral_gray/body_skin_unify process accepts a mask keyword')
        degree = _degree(degree)
        if degree == 0:
            return _source_copy(image)
        return self.prepare(image, **kwargs).at(degree)


__all__ = ['StudentEndpointModel', 'PreparedEndpoint', 'PreparedBodyEndpoint', 'create_body_prepared']
