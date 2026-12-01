"""Face skin-tone unification: recovered SDK110 opaque LinearLight pass1.

Evidence: ../_re/tl/investigation/mapping/skin_tone_contract_findings.md and
skin_tone_contract/shader_500_2.asm. The actual SkinUnifyFace selector is110,
not All139 or native BodySkinUnify. Source/result alpha are assumed1.

The strict three-channel neutral deadzone is applied to raw RGB control R before
mask/degree mixing. The production chip, brush/segment producers and graphics
color domain remain unqualified. This module uses an explicitly documented
engineering adapter: whole supplied RGB as face ROI, skin_face_seg as segment,
brush=1 and edge=1. Explicit masks can replace these adaptations. Neither frozen
retouch.py nor runtime.py is modified by this independent teacher implementation.
"""
from __future__ import annotations

import math
import numbers

import numpy as np

from .runtime import run_dynamic

EVIDENCE_PATH = '_re/tl/investigation/mapping/skin_tone_contract_findings.md'
FACE_MODEL_KEY = 'face_color'
MASK_MODEL_KEY = 'skin_face_seg'


def _rgb(value, name):
    x = np.asarray(value)
    if (x.ndim != 3 or x.shape[2] != 3 or not x.shape[0] or not x.shape[1]
            or not np.issubdtype(x.dtype, np.floating)):
        raise ValueError(f'{name} must be a nonempty HxWx3 floating RGB array')
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError(f'{name} must be finite RGB in [0,1]')
    return x


def _degree(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError('degree must be a finite number in [0,100]')
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 100:
        raise ValueError('degree must be a finite number in [0,100]')
    return value


def _mask(value, source, name):
    x = np.asarray(value)
    if x.ndim == 0:
        if not np.issubdtype(x.dtype, np.number):
            raise ValueError(f'{name} must be numeric')
    elif x.shape == source.shape[:2]:
        x = x[..., None]
    elif x.shape != source.shape[:2] + (1,):
        raise ValueError(f'{name} must be scalar, HxW or HxWx1')
    if not np.issubdtype(x.dtype, np.number) or np.iscomplexobj(x):
        raise ValueError(f'{name} must be real numeric')
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise ValueError(f'{name} must be finite in [0,1]')
    return x.astype(source.dtype, copy=False)


def blend_face_tone(source, control, degree=100, segment=1, brush=1, edge=1):
    """Blend SDK110 control via the recovered opaque shader500 pass1 subset.

    R-neutral iff all three abs(R-.5)<.002; otherwise L=clip(S+2R-1).
    The final weight is saturate(segment*brush*degree/100*edge). Return a fresh
    array, preserving source floating dtype. No extra gain, chroma processing,
    mask thresholding, resizing or nonlinear degree mapping is performed.
    """
    s = _rgb(source, 'source')
    r = _rgb(control, 'control')
    if r.shape != s.shape:
        raise ValueError('control shape must match source')
    degree = _degree(degree)
    segment = _mask(segment, s, 'segment')
    brush = _mask(brush, s, 'brush')
    edge = _mask(edge, s, 'edge')
    if degree == 0:
        return s.copy()
    # shader arithmetic has float constants; retain source precision at the API.
    r = r.astype(s.dtype, copy=False)
    neutral = np.all(np.abs(r - s.dtype.type(.5)) < s.dtype.type(.002), axis=2, keepdims=True)
    layer = np.clip(s + s.dtype.type(2) * r - s.dtype.type(1), 0, 1)
    layer = np.where(neutral, s, layer)
    weight = np.clip(segment * brush * s.dtype.type(degree / 100) * edge, 0, 1)
    return np.asarray(s + weight * (layer - s), dtype=s.dtype)


def face_tone_teacher(rt, image, degree=100, mask=None):
    """Execute raw Face_Color110 at native supplied size, then opaque pass1.

    image is RGB HWC floating [0,1]. run_dynamic pads to32 and crops back,
    max_side=None (no downscale). With mask=None, skin_face_seg supplies an
    engineering face-protection mask; brush/edge remain1. A supplied scalar,
    HxW or HxWx1 mask replaces only that segment mask. Degree0 returns an exact
    fresh source copy and never runs either model.
    """
    source = _rgb(image, 'image')
    degree = _degree(degree)
    if mask is not None:
        mask = _mask(mask, source, 'mask')
    if degree == 0:
        return source.copy()
    control = run_dynamic(rt, FACE_MODEL_KEY, source, multiple=32, max_side=None)
    if mask is None:
        mask = run_dynamic(rt, MASK_MODEL_KEY, source, multiple=32, max_side=None)
    return blend_face_tone(source, control, degree, segment=mask, brush=1, edge=1)


__all__ = ['blend_face_tone', 'face_tone_teacher', 'FACE_MODEL_KEY', 'MASK_MODEL_KEY', 'EVIDENCE_PATH']
