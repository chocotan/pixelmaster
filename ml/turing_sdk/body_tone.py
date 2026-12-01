"""Bounded native BodySkinUnify mathematical reconstruction (research only).

Observed contract: image C0/C1/C2 + caller SKIN_FULL mask, 8U -> /255, short
side256/other floor32, two network passes,12 interleaved17^3 LUTs, softmaxed
attention sampled align-corners, and native positive8U output truncation.

This module returns the native-style finished image D, NOT a LinearLight control
map and NOT the Unity final degree/mask/deadzone blend. Caller must supply src_mask;
this code neither detects a reference face nor invents an all-ones mask. The only
accepted color declaration is 'RGBengineering': a deliberate ordinary RGB adapter,
not proof of the original CvMat color domain/order. Original ROI, graphics formats,
GPU native path and full host equivalence remain unqualified. See native findings.
"""
from pathlib import Path
import hashlib
import numpy as np
import cv2

MODEL_SHA256 = 'f1325aa25c8fd69440dcee78a26bff52d2cdd059bd1096ec93bebc14fc288ca3'
MODEL_PATH = (Path(__file__).resolve().parents[1] / '_re/tl/investigation/opaque/decoded/BodySkinUnify_v17.onnx')


def _float01(value, name, ndim=None):
    a = np.asarray(value)
    if a.dtype.kind != 'f' or (ndim is not None and a.ndim != ndim):
        raise ValueError(f'{name} must be a floating point array of the required rank')
    if not a.size or not np.isfinite(a).all() or np.min(a) < 0 or np.max(a) > 1:
        raise ValueError(f'{name} must be nonempty finite values in [0,1]')
    return np.asarray(a, dtype=np.float32)


def native_resize_shape(height, width):
    """Native positive source geometry: return (Hnet,Wnet), short256, other floor32."""
    if not isinstance(height, (int, np.integer)) or not isinstance(width, (int, np.integer)):
        raise ValueError('integer dimensions required')
    if min(height, width) < 256:
        raise ValueError('native BodySkinUnify requires both source dimensions >=256')
    if width <= height:
        return max(32, int(height * 256.0 / width) // 32 * 32), 256
    return 256, max(32, int(width * 256.0 / height) // 32 * 32)


def input_u8(rgb01):
    """Engineering float source -> native8U input (nearest-even); not an NN output quantizer."""
    a = _float01(rgb01, 'source', 3)
    if a.shape[-1] != 3:
        raise ValueError('source must be HxWx3')
    return np.rint(a * np.float32(255)).astype(np.uint8)


def output_u8(image01):
    """Native8U LUT write: saturate then truncate positive float, CVTTSS2SI."""
    a = np.asarray(image01, dtype=np.float32)
    if not np.isfinite(a).all():
        raise ValueError('LUT result must be finite')
    return (np.clip(a, 0, 1) * np.float32(255)).astype(np.uint8)


def pack_body_input(source_u8, mask_u8):
    """Already resized native8U source+single-plane mask -> [1,4,H,W], no inversion."""
    s, m = np.asarray(source_u8), np.asarray(mask_u8)
    if s.dtype != np.uint8 or s.ndim != 3 or s.shape[-1] != 3:
        raise ValueError('source_u8 must be HxWx3 uint8')
    if m.dtype != np.uint8 or m.shape != s.shape[:2]:
        raise ValueError('mask_u8 must be same-size HxW uint8')
    tensor = np.empty((1, 4, *m.shape), dtype=np.float32)
    tensor[0, :3] = s.transpose(2, 0, 1).astype(np.float32) / np.float32(255)
    tensor[0, 3] = m.astype(np.float32) / np.float32(255)
    return tensor


def canonical_luts(luts, dimension=17):
    """Return KxD(C2)xD(C1)xD(C0)x3. Native output is Kx(3D^3), interleaved C012."""
    a = np.asarray(luts, dtype=np.float32)
    if a.ndim == 3 and a.shape[0] == 1:
        a = a[0]
    if a.ndim == 2 and a.shape[1] == 3 * dimension ** 3:
        a = a.reshape(a.shape[0], dimension, dimension, dimension, 3)
    if a.ndim != 5 or a.shape[1:] != (dimension, dimension, dimension, 3) or a.shape[0] < 1:
        raise ValueError('expected Kx(3D^3) or KxDxDxDx3 interleaved LUTs')
    if not np.isfinite(a).all():
        raise ValueError('LUT values must be finite')
    return a


def _sample_lut(image, lut):
    d = lut.shape[0]
    coordinates = image * np.float32(d - 1)
    lower = np.minimum(np.floor(coordinates).astype(np.int64), d - 2)
    frac = coordinates - lower.astype(np.float32)
    out = np.zeros_like(image, dtype=np.float32)
    # Native flat index = C0 + D*C1 + D^2*C2; each entry stores C0/C1/C2.
    for z in (0, 1):
        for y in (0, 1):
            for x in (0, 1):
                weight = ((frac[..., 0] if x else 1-frac[..., 0]) *
                          (frac[..., 1] if y else 1-frac[..., 1]) *
                          (frac[..., 2] if z else 1-frac[..., 2]))
                out += lut[lower[..., 2]+z, lower[..., 1]+y, lower[..., 0]+x] * weight[..., None]
    return out


def trilinear_lut(image01, lut, dimension=17):
    """Sample one LUT; values are not clipped so caller controls native quantization stage."""
    image = _float01(image01, 'image', 3)
    if image.shape[-1] != 3:
        raise ValueError('image must be HxWx3')
    a = canonical_luts(np.asarray(lut)[None] if np.asarray(lut).ndim == 4 else lut, dimension)
    if len(a) != 1:
        raise ValueError('single LUT required')
    return _sample_lut(image, a[0])


def canonical_attention(attention, channels):
    """Accept N1,K,H,W or K,H,W; weights already softmaxed, never renormalize."""
    a = np.asarray(attention, dtype=np.float32)
    if a.ndim == 4 and a.shape[0] == 1:
        a = a[0]
    if a.ndim != 3 or a.shape[0] != channels or min(a.shape[1:]) < 1:
        raise ValueError('attention must be KxHxW with matching LUT count')
    if not np.isfinite(a).all() or a.min() < -1e-7 or not np.allclose(a.sum(axis=0), 1, atol=5e-4, rtol=0):
        raise ValueError('attention must already be finite, nonnegative, sum-to-one weights')
    return a


def bilinear_attention(attention, output_shape, row_slice=None):
    """KHW -> HWK, align-corners positions; optional output row slice bounds memory."""
    a = np.asarray(attention, dtype=np.float32)
    if a.ndim != 3 or not a.size or not np.isfinite(a).all():
        raise ValueError('finite KHW attention required')
    height, width = output_shape
    if min(height, width) < 1:
        raise ValueError('positive output dimensions required')
    start, stop = (0, height) if row_slice is None else row_slice
    if not 0 <= start < stop <= height:
        raise ValueError('invalid output row slice')
    yy = np.zeros(stop-start, np.float32) if height == 1 else np.arange(start, stop, dtype=np.float32) * np.float32((a.shape[1]-1)/(height-1))
    xx = np.zeros(width, np.float32) if width == 1 else np.arange(width, dtype=np.float32) * np.float32((a.shape[2]-1)/(width-1))
    y0 = np.floor(yy).astype(np.int64); x0 = np.floor(xx).astype(np.int64)
    y1 = np.minimum(y0+1, a.shape[1]-1); x1 = np.minimum(x0+1, a.shape[2]-1)
    fy, fx = yy-y0, xx-x0
    v00 = a[:, y0[:, None], x0[None, :]].transpose(1,2,0)
    v01 = a[:, y0[:, None], x1[None, :]].transpose(1,2,0)
    v10 = a[:, y1[:, None], x0[None, :]].transpose(1,2,0)
    v11 = a[:, y1[:, None], x1[None, :]].transpose(1,2,0)
    top = v00*(1-fx)[None,:,None] + v01*fx[None,:,None]
    bottom = v10*(1-fx)[None,:,None] + v11*fx[None,:,None]
    return np.asarray(top*(1-fy)[:,None,None]+bottom*fy[:,None,None], dtype=np.float32)


def apply_lut_attention(image01, luts, attention, *, dimension=17, chunk_rows=32):
    """Sum K LUT samples times spatial attention. Result is float, not yet quantized."""
    image = _float01(image01, 'image', 3)
    if image.shape[-1] != 3 or chunk_rows < 1:
        raise ValueError('HxWx3 image and positive chunk_rows required')
    table = canonical_luts(luts, dimension)
    weights = canonical_attention(attention, len(table))
    h,w = image.shape[:2]
    output = np.zeros_like(image, dtype=np.float32)
    for begin in range(0, h, chunk_rows):
        end = min(h, begin+chunk_rows)
        mask = bilinear_attention(weights, (h,w), (begin,end))
        for k,lut in enumerate(table):
            output[begin:end] += _sample_lut(image[begin:end], lut) * mask[..., k, None]
    return output


def compose_two_stages(image01, luts1, attention1, luts2, attention2):
    """Native final twice_alpha=1: second LUT samples *first* color, not original source.

    Full-res first color clips0..1 before second grid lookup, without intermediate
    byte quantization. Only the small pass1 image feeding network2 is quantized.
    Return finished8U-equivalent float image, no Unity outer blend.
    """
    first = apply_lut_attention(image01, luts1, attention1)
    second = apply_lut_attention(np.clip(first, 0, 1), luts2, attention2)
    return output_u8(second).astype(np.float32) / np.float32(255)


class NativeBodySkinUnify:
    """Lazy CPU ORT mathematical reconstruction; src_mask is mandatory SKIN_FULL input.

    ``session`` injection must implement run(output_names, {'input': tensor}) and
    is intended for CPU fixtures. No original DLL is loaded. Original native/host
    colors and masks are not fully production-qualified; caller explicitly selects
    channel_order='RGBengineering'. No degree or twice_alpha parameter is trained.
    """
    def __init__(self, model_path=MODEL_PATH, *, session=None):
        self.model_path = Path(model_path)
        self._session = session

    def _get_session(self):
        if self._session is None:
            h = hashlib.sha256()
            with self.model_path.open('rb') as f:
                for chunk in iter(lambda:f.read(1024*1024), b''):h.update(chunk)
            if h.hexdigest() != MODEL_SHA256:
                raise ValueError('native BodySkinUnify model SHA mismatch')
            import onnxruntime as ort
            options = ort.SessionOptions(); options.intra_op_num_threads = 2; options.log_severity_level = 3
            self._session = ort.InferenceSession(str(self.model_path), options, providers=['CPUExecutionProvider'])
        return self._session

    def _predict(self, image_u8, mask_u8):
        outputs = self._get_session().run(['luts', 'attentions_scaled'], {'input':pack_body_input(image_u8, mask_u8)})
        if not isinstance(outputs, (list,tuple)) or len(outputs) != 2:
            raise ValueError('predictor must return luts and attentions_scaled')
        luts = canonical_luts(outputs[0]); attention = canonical_attention(outputs[1], len(luts))
        if len(luts) != 12 or attention.shape[1:] != image_u8.shape[:2]:
            raise ValueError('expected12 LUTs and full input-size attention')
        return luts,attention

    def process(self, source_rgb01, src_mask, *, channel_order):
        """Return native-style D for required source+mask, at fixed twice_alpha=1.

        Caller must run the separately recovered outer shader if needed. All-zero
        source/mask is rejected as a meaningless body-tone research sample; no
        claim that the original native API rejects black images is intended.
        """
        if channel_order != 'RGBengineering':
            raise ValueError("explicit channel_order='RGBengineering' required")
        source = _float01(source_rgb01, 'source', 3)
        if source.shape[-1] != 3:
            raise ValueError('source must be HxWx3')
        height,width = source.shape[:2]
        net_h,net_w = native_resize_shape(height,width)
        mask = _float01(src_mask, 'src_mask')
        if mask.ndim == 3 and mask.shape[-1] == 1:mask = mask[...,0]
        if mask.shape != source.shape[:2]:
            raise ValueError('src_mask must be HxW or HxWx1 matching source')
        if not np.any(source) or not np.any(mask):
            raise ValueError('all-zero source/mask is not a useful body-tone sample')
        source_u8 = input_u8(source)
        mask_u8 = np.rint(mask*np.float32(255)).astype(np.uint8)
        if not np.any(mask_u8):
            raise ValueError('mask is empty after native8U quantization')
        small = cv2.resize(source_u8,(net_w,net_h),interpolation=cv2.INTER_LINEAR)
        small_mask = cv2.resize(mask_u8,(net_w,net_h),interpolation=cv2.INTER_LINEAR)
        lut1,att1 = self._predict(small,small_mask)
        intermediate = output_u8(apply_lut_attention(small.astype(np.float32)/np.float32(255),lut1,att1))
        lut2,att2 = self._predict(intermediate,small_mask)
        return compose_two_stages(source_u8.astype(np.float32)/np.float32(255),lut1,att1,lut2,att2)
