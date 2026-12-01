"""Fixed 512² body-only HLSmooth9 numerical research reference.

The original host's C tables, bilateral loop, pyramid kernel and body output
formula were recovered statically. Sampling uses an explicit engineering choice:
linear filtering, clamp after the shader's single UV mirror, texture pixel-center
coordinates, and float32 temporaries. Original intermediate formats/rounding and
mask production are not established. This is NOT original GUI pixel parity.
No frozen retouch/runtime/teacher implementation is changed by this module.
"""
from __future__ import annotations

import math
import numpy as np

_RAW_C = {
    '-100_0': (0, 0, 0, 0, -28, -30, -28, -43, -36),
    '0_0': (0, 0, 0, 0, 0, 0, 0, 0, 0),
    '100_0': (0, 0, 0, 0, -3, -33, 7, 34, 47),
    '-100_100': (-80, -70, 56, -46, -38, -31, -44, -42, -35),
    '0_100': (-80, -70, 56, -46, -35, -27, -16, 2, 1),
    '100_100': (-80, -70, 56, -46, -38, -31, 7, 36, 52),
}
_PYR_WEIGHTS = np.asarray((.05, .25, .4, .25, .05), dtype=np.float32)
# Actual 25-entry immediate buffer, rather than rounded products of one vector.
_PYR_KERNEL = np.asarray((
    (.0025, .0125, .02, .0125, .0025),
    (.0125, .0625, .1, .0625, .0125),
    (.02, .1, .16, .1, .02),
    (.0125, .0625, .1, .0625, .0125),
    (.0025, .0125, .02, .0125, .0025)), dtype=np.float32)

BODY_HLSMOOTH_CONTRACT = {
    'schema': 1,
    'name': 'body_hlsmooth9_fixed512_original_kernels_engineering_reference',
    'status': 'research_reference_requires_qualification',
    'source': 'ET.Effect_4_78_9_HLSmooth; Resources effect_4_78_9_hlsmooth path_id1068',
    'input': 'opaque RGB HWC float32/float64 [0,1], exactly512x512',
    'body_mask': 'explicit512x512 or512x512x1 probability [0,1]; producer unknown/engineering supplied',
    'business_parameters': {'smooth': 100, 'highlight': 30, 'low_threshold': 40},
    'ET_parameters': {'smooth': 1.0, 'highlight': .30, 'low_threshold': .20, 'guass_recorded': 10},
    'body_only': 'face/mouth/nostril/eye/eyebrow masks absent; their Gaussian protection branches skipped',
    'pixel_smoothing': {'shader_pass': 9, 'offset_indices': [-8, 8], 'space_sigma': 30.,
                        'color_sigma': .17, 'radius': 15.5, 'Offs': .5,
                        'sample_offset_pixels': 'index * radius * Offs / 8',
                        'space_weight': 'exp(-(i*i+j*j)/(2*space_sigma*space_sigma))',
                        'color_weight': 'exp(-RGBA_squared_distance/(2*color_sigma*color_sigma))',
                        'alpha': 'constant1; RGBA distance reduces to RGB because alpha difference0',
                        'UV_mirror': 'abs(where(q>1,2-q,q)), once only'},
    'pyramid': {'downsample_levels': 8, 'items': 9, 'order': 'G8,L7,L6,L5,L4,L3,L2,L1,L0',
                'sizes': [2, 4, 8, 16, 32, 64, 128, 256, 512],
                'kernel5x5': _PYR_KERNEL.tolist(), 'Offs': .5,
                'mix': '(1-C[j])*blurLap[j]+C[j]*originalLap[j]',
                'signed_intermediate': True},
    'raw_C_anchors': {k: list(v) for k, v in _RAW_C.items()},
    'C_remap': '-1+(raw+100)/200*4; piecewise bilinear over high=-100,0,100 and low=0,100',
    'C_high_size_polynomial': 'q=.5; clip(.8478540182113647*q*q-1.2741600275039673*q+1.1141899824142456,0,1)',
    'full_endpoint': 'clip(source+body_mask*(reconstruction-source),0,1)',
    'degree': 'external source+(full_endpoint-source)*degree/100; network/filters rerun only for endpoint',
    'engineering_assumptions': ['linear clamp sampler with pixel-center UV',
                                'float32 intermediate arrays instead of original texture formats',
                                'final normalized RGB clamp', 'explicit externally supplied body mask'],
    'unqualified': ['original GUI parity', 'original body mask producer', 'original temporary texture precision',
                    'RAW color management', 'non512 extents', 'multi-person association'],
}


def _f(value):
    return np.float32(value)


def _anchor(key):
    raw = np.asarray(_RAW_C[key], dtype=np.float32)
    # Preserve the actual helper's subtract/divide/multiply/add order.
    return _f(-1) + ((raw - _f(-100)) / _f(200)) * _f(4)


def _cvalues(high, low):
    high, low = _f(high), _f(low)
    if not np.isfinite(high) or not np.isfinite(low):
        raise ValueError('C inputs must be finite')
    y = np.clip(low / _f(100), _f(0), _f(1))
    if high >= 0:
        x = np.clip(high / _f(100), _f(0), _f(1))
        keys = ('0_0', '100_0', '0_100', '100_100')
    else:
        x = np.clip((high + _f(100)) / _f(100), _f(0), _f(1))
        keys = ('-100_0', '0_0', '-100_100', '0_100')
    a, b, c, d = [_anchor(key) for key in keys]
    return ((_f(1)-y)*((_f(1)-x)*a+x*b) + y*((_f(1)-x)*c+x*d)).astype(np.float32)


def _default_cvalues():
    q = _f(.5)  # fixed512 host working dimensions /1024
    scale = _f(.8478540182113647) * q
    scale = scale * q
    scale = scale - q * _f(1.2741600275039673)
    scale = np.clip(scale + _f(1.1141899824142456), _f(0), _f(1))
    high = _f(30) * _f(.01)
    low = (_f(40) * _f(.5)) * _f(.01)
    return _cvalues((high * _f(100)) * scale, low * _f(100))


def _pixel_uv(height, width):
    u = (np.arange(width, dtype=np.float32) + _f(.5)) / _f(width)
    v = (np.arange(height, dtype=np.float32) + _f(.5)) / _f(height)
    return np.meshgrid(u, v)


def _mirror_once(q):
    """Exactly one shader mirror operation; sampler clamps anything still outside."""
    q = np.asarray(q, dtype=np.float32)
    return np.abs(np.where(q > _f(1), _f(2)-q, q))


def _sample_linear_clamp(image, u, v):
    """Linear texture sample with edge clamp and texel centers at (i+.5)/size."""
    image = np.asarray(image, dtype=np.float32)
    h, w, _ = image.shape
    u, v = np.broadcast_arrays(np.asarray(u, np.float32), np.asarray(v, np.float32))
    x, y = u * _f(w) - _f(.5), v * _f(h) - _f(.5)
    xf, yf = np.floor(x), np.floor(y)
    fx, fy = (x-xf)[..., None], (y-yf)[..., None]
    x0, y0 = np.clip(xf, 0, w-1).astype(np.intp), np.clip(yf, 0, h-1).astype(np.intp)
    x1, y1 = np.clip(xf+1, 0, w-1).astype(np.intp), np.clip(yf+1, 0, h-1).astype(np.intp)
    top = image[y0, x0] * (_f(1)-fx) + image[y0, x1] * fx
    bottom = image[y1, x0] * (_f(1)-fx) + image[y1, x1] * fx
    return (top * (_f(1)-fy) + bottom * fy).astype(np.float32)


def _resize_linear(image, height, width):
    u, v = _pixel_uv(height, width)
    return _sample_linear_clamp(image, u, v)


def _shader_exp(x):
    return np.exp2(np.asarray(x, np.float32) * _f(1.44269502)).astype(np.float32)


def _bilateral_opaque(image):
    """Original fixed289-sample RGBA bilateral math; alpha is explicitly constant1.

    Supports tiny fixtures as well as the512 public input, with identical index
    loops. Offs remains the fixed512 value .5, even for tiny numerical fixtures.
    """
    image = np.asarray(image, dtype=np.float32)
    h, w, channels = image.shape
    if channels != 3:
        raise ValueError('opaque bilateral expects three RGB channels and implicit alpha1')
    u, v = _pixel_uv(h, w)
    center = _sample_linear_clamp(image, u, v)
    result = np.zeros_like(image)
    total = np.zeros((h, w), dtype=np.float32)
    space_den = _f(2) * _f(30) * _f(30)
    color_den = _f(2) * _f(.17) * _f(.17)
    step = (_f(15.5) * _f(.5)) * _f(.125)
    for i in range(-8, 9):
        for j in range(-8, 9):
            qu = _mirror_once(u + (_f(j) * step) / _f(w))
            qv = _mirror_once(v + (_f(i) * step) / _f(h))
            sample = _sample_linear_clamp(image, qu, qv)
            delta = center - sample
            # DP4 includes alpha; alpha(center)-alpha(sample)=1-1=0.
            color_sq = np.sum(delta * delta, axis=2, dtype=np.float32)
            sw = _shader_exp(_f(-(i*i+j*j)) / space_den)
            cw = _shader_exp(-color_sq / color_den)
            weight = cw * sw
            result += sample * weight[..., None]
            total += weight
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise FloatingPointError('invalid bilateral normalization')
    return (result / total[..., None]).astype(np.float32)


def _pyr_down(image, offs=.5):
    image = np.asarray(image, dtype=np.float32)
    h, w, _ = image.shape
    oh, ow = h//2, w//2
    if min(oh, ow) < 1:
        raise ValueError('cannot create zero-size pyramid texture')
    u, v = _pixel_uv(oh, ow)
    result = np.zeros((oh, ow, image.shape[2]), dtype=np.float32)
    # The original pass is a full5x5 loop with its exact immediate coefficient buffer.
    for i in range(-2, 3):
        for j in range(-2, 3):
            sample = _sample_linear_clamp(image, u+_f(j)*_f(offs)/_f(w), v+_f(i)*_f(offs)/_f(h))
            result += sample * _PYR_KERNEL[i+2, j+2]
    return result


def _laplacian_pyramid(image, levels=8):
    gaussian = [np.asarray(image, dtype=np.float32)]
    for _ in range(levels):
        gaussian.append(_pyr_down(gaussian[-1]))
    bands = [gaussian[-1].copy()]
    for level in range(levels-1, -1, -1):
        current = gaussian[level]
        up = _resize_linear(gaussian[level+1], *current.shape[:2])
        bands.append(current-up)  # signed, deliberately no clip
    return bands


def _mix_pyramids(original, blurred, coefficients):
    coefficients = np.asarray(coefficients, dtype=np.float32)
    if len(original) != len(blurred) or len(original) != len(coefficients):
        raise ValueError('pyramid/coefficients length mismatch')
    return [(_f(1)-c)*b+c*a for a, b, c in zip(original, blurred, coefficients)]


def _reconstruct(bands):
    result = np.asarray(bands[0], dtype=np.float32).copy()
    for band in bands[1:]:
        result = _resize_linear(result, *band.shape[:2]) + band
    return result


def _reconstruction(image):
    original = _laplacian_pyramid(image)
    blurred = _laplacian_pyramid(_bilateral_opaque(image))
    return _reconstruct(_mix_pyramids(original, blurred, _default_cvalues()))


def body_hlsmooth_teacher(image, body_mask, degree=100):
    """Return the limited fixed512 body-only research endpoint or its external mix.

    ``body_mask`` is required and supplied explicitly. No mask model, face guess,
    navel inference, resizing, dependency installation or GPU session occurs here.
    Degree0 and all-zero masks return an exact source copy without heavy filters.
    """
    source = np.asarray(image)
    if source.shape != (512, 512, 3) or source.dtype not in (np.float32, np.float64):
        raise ValueError('image must be512x512x3 float32/float64 RGB')
    if not np.isfinite(source).all() or source.min() < 0 or source.max() > 1:
        raise ValueError('image must contain finite RGB values in[0,1]')
    mask = np.asarray(body_mask)
    if mask.shape == (512, 512):
        mask = mask[..., None]
    if mask.shape != (512, 512, 1) or not np.issubdtype(mask.dtype, np.number):
        raise ValueError('body_mask must be512x512 or512x512x1 numeric probabilities')
    if not np.isfinite(mask).all() or mask.min() < 0 or mask.max() > 1:
        raise ValueError('body_mask must contain finite probabilities in[0,1]')
    if isinstance(degree, (bool, np.bool_)):
        raise ValueError('degree must be a finite number in[0,100]')
    try:
        degree = float(degree)
    except (ValueError, TypeError):
        raise ValueError('degree must be a finite number in[0,100]') from None
    if not math.isfinite(degree) or not 0 <= degree <= 100:
        raise ValueError('degree must be a finite number in[0,100]')
    if degree == 0 or not np.any(mask):
        return source.copy()
    work = source.astype(np.float32, copy=True)
    reconstructed = _reconstruction(work)
    # Keep the public source dtype at the final boundary so exact zero-mask
    # pixels also remain exact for float64 callers; filters remain float32.
    endpoint = np.clip(source + mask.astype(source.dtype)*(reconstructed.astype(source.dtype)-source), 0, 1)
    if not np.isfinite(endpoint).all():
        raise FloatingPointError('nonfinite body HLSmooth endpoint')
    endpoint = endpoint.astype(source.dtype, copy=False)
    if degree == 100:
        return endpoint.copy()
    amount = source.dtype.type(degree/100.)
    return source + (endpoint-source)*amount


__all__ = ['BODY_HLSMOOTH_CONTRACT', 'body_hlsmooth_teacher']
