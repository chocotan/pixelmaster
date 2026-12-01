"""SDK113 FLW degree100 teacher with Shader705 pass1 and FORWARD skin allowance.

Original workflow uses per-person FloatGroup.value (not LR two degrees), .01*value,
ParamRatio1, OrgRect -> square ROI and NetSize512. This module takes caller-supplied
RGB face crop: max-side512 (no upscale), reflect101 pad32, and resize control back.
Whole FFHQ512 can be used only as an explicitly named OrgRect ENGINEERING ADAPTATION.

SkinMode0: HIGH face_skin_mask ALLOWS. HXS has inverse SkinMode1; we convert once to
its protection-mask convention solely to reuse the identical Shader705pass1 math.
No HXS network or eye ROI code runs. Full mask HIGH ALLOWS; explicit masks required.
The original skin/106-point mask producer, texture color domain and ROI raster are
not fully recovered. A face soft segmentation is NOT an original nasolabial polygon.
"""
from __future__ import annotations
import cv2
import numpy as np
from .runtime import pad_to_multiple, to_nchw
from .eye_hxs import blend_eye_hxs, _rgb, _mask, _degree, _unit

FLW_CONTRACT = {
    'sdk': 113, 'key': 'flw', 'guid': '1da1b780377f4a55ae05d55100d7f67c',
    'model_sha256': '721178ba200727f5dd035f69827c3e28b9608307280e8ce78cecb8c7a52bcb7a',
    'shader': 'SkinBeauty/SkinBeauty_Wrinkle_LinearBlend', 'shader_path_id': 705,
    'shader_pass': 1, 'skin_mode': 0, 'param_ratio': 1,
    'shader_serialized_sha256': 'f2299705ef8cac435815b3a63cb8cb228a456396f19c7efb6eb4b4a29af27b91',
    'mask_polarity': 'face_skin_mask high ALLOWS (SkinMode0); full_mask high ALLOWS',
    'degree': 'single per-person float; external degree/100; no neural degree input',
    'adaptation': 'caller face RGB01; max-side512 no upscale; reflect101 pad32; linear control resize back',
    'limitations': 'original OrgRect/106 mask producer/texture color and complete affine unresolved; no GUI parity',
}


def blend_flw(effect_original, bottom, control, *, face_skin_mask, full_mask,
              degree=100, full_intensity=1, edge_mask=None):
    """Opaque Shader705pass1; SkinMode0 forward allowance, never raw-RGB lerp.

    Bottom/effect_original/control share HWC RGB01 dimensions. Degree0 is an exact
    fresh bottom copy and does not read control/masks. Pixel-center5% edge fade is
    the shared engineering raster; caller can supply exact edge_mask if available.
    """
    base = _rgb(bottom, 'bottom')
    degree = _degree(degree)
    if degree == 0:
        return base.copy()
    skin = _mask(face_skin_mask, base.shape, 'face_skin_mask', base.dtype)
    # Only borrow mathematics: HXS's high-protects mask must be complemented to
    # implement FLW's observed high-allows SkinMode0. Do not invert network RGB.
    return blend_eye_hxs(effect_original, base, control, skin_mask=1-skin,
                         full_mask=full_mask, degree=degree,
                         full_intensity=full_intensity, edge_mask=edge_mask)


def _run_control(rt, face_rgb):
    height, width = face_rgb.shape[:2]
    x = np.asarray(face_rgb, dtype=np.float32)
    if max(height, width) > 512:
        scale = 512 / max(height, width)
        x = cv2.resize(x, (max(1, round(width*scale)), max(1, round(height*scale))), interpolation=cv2.INTER_AREA)
    sh, sw = x.shape[:2]
    padded, _ = pad_to_multiple(x, multiple=32, mode='reflect')
    output = np.asarray(rt.run('flw', to_nchw(padded)))
    if output.shape != (1, 3, *padded.shape[:2]) or output.dtype not in (np.float32, np.float64):
        raise ValueError('FLW must return finite 1x3xHxW float sigmoid control at padded size')
    control = output[0, :, :sh, :sw].transpose(1, 2, 0)
    _rgb(control, 'FLW raw sigmoid control')
    if (sh, sw) != (height, width):
        control = cv2.resize(control, (width, height), interpolation=cv2.INTER_LINEAR)
    return control


def teacher_flw(rt, face_rgb, *, face_skin_mask, full_mask, degree=100,
                bottom=None, full_intensity=1, edge_mask=None):
    """Produce completed FLW endpoint for one explicit caller face ROI.

    Generator fixes effect_original=bottom=input, degree100, wholeFFHQ512 adapted
    OrgRect and SDK24 face-skin allowance. Original left/right polygon not guessed.
    """
    image = _rgb(face_rgb, 'face_rgb')
    base = image if bottom is None else _rgb(bottom, 'bottom')
    if base.shape != image.shape:
        raise ValueError('bottom must match face_rgb')
    degree = _degree(degree)
    if degree == 0:
        return base.copy()
    _mask(face_skin_mask, image.shape, 'face_skin_mask', image.dtype)
    _mask(full_mask, image.shape, 'full_mask', image.dtype)
    _unit(full_intensity, 'full_intensity')
    if edge_mask is not None:
        _mask(edge_mask, image.shape, 'edge_mask', image.dtype)
    control = _run_control(rt, image)
    return blend_flw(image, base, control, face_skin_mask=face_skin_mask,
                     full_mask=full_mask, degree=degree, full_intensity=full_intensity,
                     edge_mask=edge_mask)


__all__ = ['FLW_CONTRACT', 'blend_flw', 'teacher_flw']
