"""SDK115 HXS eye-red-vessel teacher: Shader705 pass1 opaque-RGB mathematics.

Network: f33755df6ad74a149c7928ea656e3aab, key ``hxs``. The shader consumes
its sigmoid output as a neutral-.5 control layer, not direct repaired RGB.

``skin_mask`` is REQUIRED and has the exact _SkinMode=1 polarity: HIGH PROTECTS,
so allowance = 1-skin_mask. ``full_mask`` is also REQUIRED; HIGH ALLOWS. If an
engineering sclera allowance mask is available, pass ``skin_mask=1-allowance``.
No automatic eye-white/iris mask is guessed. The original WholeMask producer is
not recovered. Arrays here are masks already sampled into the eye ROI; shader
_SkinRect coordinate mapping remains the caller's responsibility.

``teacher_eye`` is a bounded engineering adaptation: caller supplies a single-eye
RGB crop, RGB01, max-side320 (no upscale), reflect101 pad32, then crop/linear
resize control back. Original106-point crop/paste and texture sRGB/alpha boundaries
are not fully qualified. Opaque-alpha formulas below are recovered from actual
pass1 DXBC, including double-LL, difference weight, pow and 5% border fade; they
must not be replaced with the simpler face135/145 blend.

Evidence: _re/tl/investigation/mapping/eye_hxs_contract_findings.md
No legacy retouch/runtime file is changed by this module.
"""
from __future__ import annotations

import math
import cv2
import numpy as np

from .runtime import pad_to_multiple, to_nchw

EYE_HXS_CONTRACT = {
    'sdk': 115,
    'key': 'hxs',
    'guid': 'f33755df6ad74a149c7928ea656e3aab',
    'model_sha256': 'a7e444bc31040a6af731159d5dae483182cd3a47d4c4b55121e65117cda455b0',
    'shader': 'SkinBeauty/SkinBeauty_Wrinkle_LinearBlend',
    'shader_path_id': 705,
    'shader_pass': 1,
    'fragment_dxbc_sha256': 'a5128bbcf664b761ead6128ecc450712609cac7cdf47f97a74e25678c9d834d3',
    'degree': 'external degree/100; degree0 returns bottom without inference',
    'tensor_adaptation': 'single-eye RGB01 float32 NCHW; max-side320 no upscale; reflect101 pad32',
    'mask_contract': 'skin_mask high protects (SkinMode1); full_mask high allows; explicit caller masks',
    'mask_producer': 'engineering input; original WholeMask/iris/sclera producer unresolved',
    'scope': 'recovered opaque shader math plus explicit engineering ROI/color adaptation; not original GUI parity',
}


def _rgb(value, name):
    a = np.asarray(value)
    if (a.ndim != 3 or a.shape[2] != 3 or not a.shape[0] or not a.shape[1]
            or a.dtype not in (np.dtype('float32'), np.dtype('float64'))):
        raise ValueError(f'{name} must be nonempty HxWx3 float32/float64 RGB')
    if not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError(f'{name} must be finite RGB in [0,1]; values are never silently clipped')
    return a


def _unit(value, name):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be a finite number in [0,1]')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f'{name} must be a finite number in [0,1]') from None
    if not math.isfinite(v) or not 0 <= v <= 1:
        raise ValueError(f'{name} must be a finite number in [0,1]')
    return v


def _degree(value):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError('degree must be finite in [0,100]')
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError('degree must be finite in [0,100]') from None
    if not math.isfinite(v) or not 0 <= v <= 100:
        raise ValueError('degree must be finite in [0,100]')
    return v


def _mask(value, shape, name, dtype):
    if value is None:
        raise ValueError(f'{name} must be explicitly supplied; original mask producer is unresolved')
    a = np.asarray(value)
    if a.ndim == 2:
        a = a[..., None]
    if a.shape not in ((), (1,), (1, 1, 1), shape[:2] + (1,)):
        raise ValueError(f'{name} must be scalar, HxW or HxWx1, not a guessed RGB mask')
    if a.dtype.kind not in 'bufi' or not np.isfinite(a).all() or a.min() < 0 or a.max() > 1:
        raise ValueError(f'{name} must be finite in [0,1]')
    return np.asarray(a, dtype=dtype)


def eye_edge_fade(height: int, width: int, *, dtype=np.float32):
    """DXBC lines17-28: 5% ROI fade, sampled at pixel-center UV (engineering raster mapping)."""
    if height < 1 or width < 1:
        raise ValueError('empty eye ROI')
    if np.dtype(dtype) not in (np.dtype('float32'), np.dtype('float64')):
        raise ValueError('edge dtype must be float32/float64')
    def ramp(n):
        uv = (np.arange(n, dtype=dtype) + .5) / n
        a = np.clip(uv * 20, 0, 1)
        b = np.clip((1 - uv) * 20, 0, 1)
        return a*a*(3-2*a) * b*b*(3-2*b)
    return (ramp(height)[:, None] * ramp(width)[None, :])[..., None]


def _linear_light(source, control):
    # pass1 lines31-39/57-63: literal channel branch, saturated before later blend.
    low = np.maximum(source + 2*control - 1, 0)
    high = np.minimum(source + 2*(control-.5), 1)
    return np.where(control < .5, low, high)


def blend_eye_hxs(effect_original, bottom, control, *, skin_mask, full_mask,
                  degree=100, full_intensity=1, edge_mask=None):
    """Return Shader705pass1 opaque RGB O from original-effect C, current B and R.

    Inputs are same-size HWC RGB [0,1]. _SkinMode is fixed to the actually observed1:
    ``skin_mask=1`` fully protects; ``full_mask=0`` fully protects. ``edge_mask``
    may provide pre-rasterized UV edge fade; None uses pixel-center 5% ROI fade.
    Only literal shader saturations are applied. Invalid inputs are rejected rather
    than clipped. Degree0 returns a fresh exact B copy without reading C/R/masks.
    """
    bottom = _rgb(bottom, 'bottom')
    amount = _degree(degree) / 100
    if amount == 0:
        return bottom.copy()
    original = _rgb(effect_original, 'effect_original')
    control = _rgb(control, 'control')
    if original.shape != bottom.shape or control.shape != bottom.shape:
        raise ValueError('effect_original, bottom and control shapes must match')
    dtype = np.result_type(original.dtype, bottom.dtype, control.dtype)
    original, bottom, control = (np.asarray(a, dtype=dtype) for a in (original, bottom, control))
    skin = _mask(skin_mask, bottom.shape, 'skin_mask', dtype)
    full = _mask(full_mask, bottom.shape, 'full_mask', dtype)
    full_intensity = _unit(full_intensity, 'full_intensity')
    edge = (eye_edge_fade(*bottom.shape[:2], dtype=dtype) if edge_mask is None
            else _mask(edge_mask, bottom.shape, 'edge_mask', dtype))

    # pass1 lines29-51: apply control R to the original model-input crop C.
    p = _linear_light(original, control)
    # lines52-78: neutral-.5 bypass applies to Q=LL(B,R), not to P.
    neutral = np.all(np.abs(control-.5) < .002, axis=2, keepdims=True)
    q = np.where(neutral, bottom, _linear_light(bottom, control))
    # lines79-95: difference-adaptive scalar weight; all intermediate clamps
    # correspond to explicit min/max/saturate instructions in the bytecode.
    d, e = np.abs(p-original), np.abs(q-p)
    a = np.max(np.minimum(d + 3*e*np.minimum(20*d, 1), 1), axis=2, keepdims=True)
    k = np.minimum(2*(1-(1-a)**4), 1)
    k = k*k*(3-2*k)
    # lines96-101: remap between current/original LL, then the actual small pow.
    x = q + k*(p-q)
    x = np.power(x, 1-.01*k)
    # lines102-127: _SkinMode1 inverse sampled mask, full mask, strength and edge.
    weight = np.clip(edge * full * full_intensity * amount * (1-skin), 0, 1)
    return bottom + weight*(x-bottom)


def _run_control(rt, eye_rgb):
    """Own explicit adaptation; do not silently clamp model outputs via from_nchw."""
    height, width = eye_rgb.shape[:2]
    size = max(height, width)
    x = np.asarray(eye_rgb, dtype=np.float32)
    if size > 320:
        scale = 320 / size
        x = cv2.resize(x, (max(1, round(width*scale)), max(1, round(height*scale))),
                       interpolation=cv2.INTER_AREA)
    small_h, small_w = x.shape[:2]
    padded, _ = pad_to_multiple(x, multiple=32, mode='reflect')
    output = np.asarray(rt.run('hxs', to_nchw(padded)))
    if output.shape != (1, 3, *padded.shape[:2]) or output.dtype not in (np.float32, np.float64):
        raise ValueError('HXS must return finite 1x3xHxW float control at padded input size')
    control = output[0, :, :small_h, :small_w].transpose(1, 2, 0)
    _rgb(control, 'HXS raw control')
    if (small_h, small_w) != (height, width):
        control = cv2.resize(control, (width, height), interpolation=cv2.INTER_LINEAR)
    return control


def teacher_eye(rt, eye_rgb, *, skin_mask, full_mask, degree=100, bottom=None,
                full_intensity=1, edge_mask=None):
    """Run SDK115 on ONE caller-cropped eye and return its completed RGB endpoint.

    Required explicit mask polarity: high skin_mask PROTECTS, high full_mask ALLOWS.
    ``bottom`` defaults to the input crop (C=B). Degree0 returns bottom/input exactly
    and does not call rt.run. No eye detector, mask segmentation or global paste is
    guessed. Caller's teacher manifest must include this module, adaptation, model
    hash and actual mask producer. EYE_HXS_CONTRACT records known/unknown boundaries.
    """
    eye_rgb = _rgb(eye_rgb, 'eye_rgb')
    base = eye_rgb if bottom is None else _rgb(bottom, 'bottom')
    if base.shape != eye_rgb.shape:
        raise ValueError('bottom must match eye_rgb')
    degree = _degree(degree)
    if degree == 0:
        return base.copy()
    # Validate masks before loading the network, so missing/invalid protection
    # cannot cause accidental inference or silently produce an unprotected target.
    _mask(skin_mask, eye_rgb.shape, 'skin_mask', eye_rgb.dtype)
    _mask(full_mask, eye_rgb.shape, 'full_mask', eye_rgb.dtype)
    _unit(full_intensity, 'full_intensity')
    if edge_mask is not None:
        _mask(edge_mask, eye_rgb.shape, 'edge_mask', eye_rgb.dtype)
    control = _run_control(rt, eye_rgb)
    return blend_eye_hxs(eye_rgb, base, control, skin_mask=skin_mask, full_mask=full_mask,
                         degree=degree, full_intensity=full_intensity, edge_mask=edge_mask)


__all__ = ['EYE_HXS_CONTRACT', 'eye_edge_fade', 'blend_eye_hxs', 'teacher_eye']
