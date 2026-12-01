"""Opaque-RGB subset of the recovered Unity LinearLight compositing shader.

Scope: source and control sampled RGB values in [0,1], source alpha=1.
Face644 DXBC ps_4_0: LL=clamp(source+2*control-1,0,1), then
lerp(source, LL, saturate(face_mask*full_mask*strength)).
Body878 additionally multiplies by (1-navels_mask). Host UV/ROI/mask production
and nonopaque-alpha paths are outside this helper's contract.
"""
import numpy as np


def linear_light_opaque(source, control, strength, face_mask=1.0, full_mask=1.0, navels_mask=0.0):
    """Blend normalized RGB with normalized strength; no heuristic gain/chroma filtering.

    Masks are scalars or HxWx1 arrays. strength is normalized (e.g. slider70→0.7).
    Clamping the LinearLight layer BEFORE interpolation is semantically required.
    """
    source = np.asarray(source, dtype=np.float32)
    control = np.asarray(control, dtype=np.float32)
    if source.ndim != 3 or source.shape[-1] != 3 or control.shape != source.shape:
        raise ValueError('source/control must have identical HxWx3 shapes')
    values = [source, control, strength, face_mask, full_mask, navels_mask]
    if not all(np.isfinite(v).all() for v in map(np.asarray, values)):
        raise ValueError('blend inputs must be finite')
    alpha = np.asarray(face_mask, dtype=np.float32) * np.asarray(full_mask, dtype=np.float32)
    alpha = alpha * np.float32(strength) * (np.float32(1) - np.asarray(navels_mask, dtype=np.float32))
    alpha = np.clip(alpha, 0, 1)
    layer = np.clip(source + np.float32(2)*control - np.float32(1), 0, 1)
    return source * (np.float32(1)-alpha) + layer * alpha
