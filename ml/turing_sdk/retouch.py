"""Retouch research SDK over recovered 图灵 models.

Textured135 and ZXH145 default to the recovered opaque LinearLight shader subset:
L=clamp(S+2R-1); O=lerp(S,L,saturate(mask*strength/100)). Raw RGB output becomes
result texture RGB with alpha1 in the examined Sentis conversion path. ROI, actual
texture formats/sRGB state and original mask producers are still engineering adaptations.
Legacy amplified gain/chroma arithmetic is diagnostic only, never a qualified teacher.
Defect detection + masked LaMa is experimental; the old detection-map subtraction is
retained solely for reproducing failed experiments and must not generate training targets.
Other models' compositing contracts are not established by the Textured/ZXH evidence.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .runtime import Runtime, default_runtime, imread_rgb, imwrite_rgb, run_dynamic, run_tiled, to_nchw


# ---------------------------------------------------------------------------------------------
# Parameter blocks (0..100 like the 图灵 UI)
# ---------------------------------------------------------------------------------------------

@dataclass
class Params:
    neutral_gray: float = 0.0          # 中性灰 (SDK 145, face+body share GUID; body uses 2× in the UI)
    textured_smooth: float = 0.0       # 质感磨皮 (SDK 135)
    blemish: float = 0.0               # 祛瑕疵 (SDK 100)
    qxc: float = 0.0                   # 去瑕疵 (SDK 125) — residual style
    hand_neutral_gray: float = 0.0     # 手部中性灰 (SDK 114)
    uniform_skin_tone: float = 0.0     # 均肤 (SDK 139)
    # gains: model residual → pixel units at strength=100 (calibrated on a 450x300 test portrait).
    # The residuals carry ~1/255 of per-channel noise at their native amplitude, so chroma noise
    # scales linearly with gain (measured: 1/255 @gain 10 → 4/255 @gain 40, visible as blotches).
    # Defaults keep the effect visible while chroma noise stays ≲1.5/255; raise at your own risk.
    gain_neutral_gray: float = 15.0
    gain_textured: float = 20.0
    gain_qxc: float = 15.0
    gain_uniform: float = 6.0           # uniform_skin_tone residual std ≈ 1e-2 (10× larger) — keep low
    blemish_gain: float = 0.8           # blemish map is 0..0.68 with p99≈0.001; ×0.8 keeps peaks < 0.6
    blemish_clamp: float = 0.6          # hard cap on the subtracted delta per pixel
    # residual colour handling: neutral gray / smoothing are luminance ops by definition; keep `lum_keep`
    # of the luminance component and `chroma_keep` of the colour component (0 = purely luminance).
    lum_keep: float = 1.0
    chroma_keep: float = 0.25
    # masks
    feather: int = 9                   # blur kernel for mask feathering
    protect: bool = True               # exclude eyes/lips/nostrils/hair via the face-skin matting model
    skin_thresh: float = 0.5
    # engine
    max_side: int | None = 1600        # downscale before inference (None = full res)
    tile: int | None = None            # tiled inference tile (None = single pass)
    feather_skin_mask: bool = True
    # Explicit research candidate only: raw model output is assumed to be opaque shader control R.
    # Tensor→texture conversion / original ROI and masks are not fully recovered.
    blend_mode: str = 'linear_light_opaque_candidate'  # opaque RGB/SDK mask adaptation; original ROI/color domain unqualified


# ---------------------------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------------------------

def skin_mask(rt: Runtime, rgb01: np.ndarray, region: str = 'auto', params: Params = Params()) -> np.ndarray:
    """Soft skin mask HxWx1 in [0,1]. `region`: 'face' | 'full' | 'auto' (face ∪ body via full-skin model)."""
    if region == 'face':
        m = run_dynamic(rt, 'skin_face_seg', rgb01, max_side=params.max_side)
    elif region == 'full':
        m = run_dynamic(rt, 'skin_full_seg', rgb01, max_side=params.max_side)
    else:
        m = run_dynamic(rt, 'skin_full_seg', rgb01, max_side=params.max_side)
    m = np.clip(m, 0, 1)
    if params.feather_skin_mask and params.feather > 1:
        m = _feather(m, params.feather)
    return m


def _feather(m: np.ndarray, k: int) -> np.ndarray:
    """Gaussian blur that never drops a trailing single channel."""
    if k <= 1:
        return m
    out = cv2.GaussianBlur(m, (k, k), 0)
    return out[..., None] if out.ndim == 2 else out


# ---------------------------------------------------------------------------------------------
# Residual ops
# ---------------------------------------------------------------------------------------------

def _apply_residual(rgb01: np.ndarray, residual01: np.ndarray, strength: float, gain: float, mask: np.ndarray | None,
                    lum_keep: float = 1.0, chroma_keep: float = 0.25) -> np.ndarray:
    """delta = gain·(r−0.5); split into luminance (mean over RGB) and chroma, scale each, then mask."""
    s = float(strength) / 100.0 * gain
    delta = (residual01 - 0.5) * s
    if delta.shape[2] == 3 and chroma_keep != 1.0:
        lum = delta.mean(axis=2, keepdims=True)
        delta = lum * lum_keep + (delta - lum) * chroma_keep
    if mask is not None:
        delta = delta * mask
    return np.clip(rgb01 + delta, 0.0, 1.0)


def neutral_gray(rt: Runtime, rgb01: np.ndarray, strength: float, params: Params = Params(), mask=None) -> np.ndarray:
    """中性灰 (Dodge&Burn) — SDK 145. Returns float RGB in [0,1]."""
    if strength <= 0:
        return rgb01
    runner = run_tiled if params.tile else run_dynamic
    kw = dict(multiple=32, tile=params.tile) if params.tile else dict(multiple=32, max_side=params.max_side)
    r = runner(rt, 'zxh', rgb01, **kw)
    if mask is None and params.protect:
        mask = skin_mask(rt, rgb01, 'auto', params)
    if params.blend_mode == 'linear_light_opaque_candidate':
        from .blend import linear_light_opaque
        return linear_light_opaque(rgb01, r, strength / 100.0, mask if mask is not None else 1.0)
    if params.blend_mode != 'legacy_diagnostic':
        raise ValueError('unknown blend mode: ' + params.blend_mode)
    return _apply_residual(rgb01, r, strength, params.gain_neutral_gray, mask, params.lum_keep, params.chroma_keep)


def textured_smooth(rt: Runtime, rgb01: np.ndarray, strength: float, params: Params = Params(), mask=None) -> np.ndarray:
    """质感磨皮 — SDK 135 (texture-preserving smoothing as a high-frequency residual)."""
    if strength <= 0:
        return rgb01
    runner = run_tiled if params.tile else run_dynamic
    kw = dict(multiple=32, tile=params.tile) if params.tile else dict(multiple=32, max_side=params.max_side)
    r = runner(rt, 'textured_skin_smoothing', rgb01, **kw)
    if mask is None and params.protect:
        mask = skin_mask(rt, rgb01, 'auto', params)
    if params.blend_mode == 'linear_light_opaque_candidate':
        from .blend import linear_light_opaque
        return linear_light_opaque(rgb01, r, strength / 100.0, mask if mask is not None else 1.0)
    if params.blend_mode != 'legacy_diagnostic':
        raise ValueError('unknown blend mode: ' + params.blend_mode)
    return _apply_residual(rgb01, r, strength, params.gain_textured, mask, params.lum_keep, params.chroma_keep)


def blemish_remove(rt: Runtime, rgb01: np.ndarray, strength: float, params: Params = Params(), mask=None) -> np.ndarray:
    """祛瑕疵 (祛斑祛痘) — SDK 100 sparse defect map + SDK 125 residual, subtracted from the input."""
    if strength <= 0:
        return rgb01
    runner = run_tiled if params.tile else run_dynamic
    kw = dict(multiple=32, tile=params.tile) if params.tile else dict(multiple=32, max_side=params.max_side)
    d = runner(rt, 'blemish', rgb01, **kw)
    if mask is None and params.protect:
        mask = skin_mask(rt, rgb01, 'auto', params)
    s = float(strength) / 100.0 * params.blemish_gain
    delta = np.minimum(d * s, params.blemish_clamp)       # never subtract more than the clamp
    if params.qxc > 0:
        r = runner(rt, 'qxc', rgb01, **kw)
        delta = delta + (r - 0.5) * (params.qxc / 100.0) * params.gain_qxc
    if mask is not None:
        delta = delta * mask
    return np.clip(rgb01 - delta, 0.0, 1.0)


def blemish_inpaint(rt: Runtime, rgb01: np.ndarray, strength: float = 80.0, params: Params = Params(),
                    mask=None, *, thresh: float = 0.25, dilate: int = 5, feather: int = 3) -> np.ndarray:
    """Experimental defect detection plus inpainting; not certified as the original UI pipeline.

    Native AIInpaint evidence: binary mask high values identify holes; hole image bytes are
    cleared before image/mask normalization by 1/255, then packed as three image planes + mask.
    Threshold scaling, dilation, edge padding and feathering below are SDK engineering choices.
    Images without enough detected defect pixels return unchanged.
    """
    if strength <= 0:
        return rgb01
    thr = thresh * (1.0 - 0.6 * (float(strength) - 80.0) / 20.0) if strength > 80 else thresh
    thr = float(min(max(thr, 0.05), 0.9))
    d = run_dynamic(rt, 'blemish', rgb01, multiple=32, max_side=params.max_side)[..., 0]
    if mask is not None:
        d = d * mask[..., 0]
    hole = (d > thr).astype(np.uint8)
    if hole.sum() < 4:
        return rgb01
    if dilate > 0:
        hole = cv2.dilate(hole, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate, dilate)))
    # LaMa likes multiples of 8
    H, W = rgb01.shape[:2]
    ph, pw = (8 - H % 8) % 8, (8 - W % 8) % 8
    cleared = rgb01.copy()
    cleared[hole != 0] = 0.0
    x = np.pad(cleared, ((0, ph), (0, pw), (0, 0)), mode='edge')
    hm = np.pad(hole.astype(np.float32), ((0, ph), (0, pw)), mode='constant')
    inp = np.concatenate([x, hm[..., None]], axis=2)              # HxWx4
    y = rt.run('lama_inpaint', to_nchw(inp))[0].transpose(1, 2, 0)[:H, :W]
    y = np.clip(y, 0.0, 1.0)
    soft = _feather(hole.astype(np.float32)[..., None], feather) if feather > 1 else hole[..., None]
    soft = soft * hole[..., None]  # retain source exactly outside the requested hole support
    if mask is not None:
        soft = soft * mask
    return rgb01 * (1.0 - soft) + y * soft


def qxc_remove(rt: Runtime, rgb01: np.ndarray, strength: float, params: Params = Params(), mask=None) -> np.ndarray:
    """去瑕疵 residual variant — SDK 125."""
    if strength <= 0:
        return rgb01
    r = run_dynamic(rt, 'qxc', rgb01, multiple=32, max_side=params.max_side)
    if mask is None and params.protect:
        mask = skin_mask(rt, rgb01, 'auto', params)
    return _apply_residual(rgb01, r, strength, params.gain_qxc, mask, params.lum_keep, params.chroma_keep)


def uniform_skin_tone(rt: Runtime, rgb01: np.ndarray, strength: float, params: Params = Params(), mask=None) -> np.ndarray:
    """均肤 — SDK 139."""
    if strength <= 0:
        return rgb01
    r = run_dynamic(rt, 'uniform_skin_tone', rgb01, multiple=32, max_side=params.max_side)
    if mask is None:
        mask = skin_mask(rt, rgb01, 'auto', params)
    return _apply_residual(rgb01, r, strength, params.gain_uniform, mask, params.lum_keep, params.chroma_keep)


def hand_neutral_gray(rt: Runtime, rgb01: np.ndarray, strength: float, params: Params = Params()) -> np.ndarray:
    """手部中性灰 — SDK 114 (applied globally; the UI limits it with a hand mask we don't have)."""
    if strength <= 0:
        return rgb01
    r = run_dynamic(rt, 'hand_neutral_gray', rgb01, multiple=32, max_side=params.max_side)
    return _apply_residual(rgb01, r, strength, params.gain_neutral_gray, None, params.lum_keep, params.chroma_keep)


# ---------------------------------------------------------------------------------------------
# Native high/low-pass smoothing (pure algorithm, no model) — a fallback / baseline
# ---------------------------------------------------------------------------------------------

def highlow_smooth(rgb01: np.ndarray, strength: float, radius: float = 8.0, texture_keep: float = 0.35, mask=None) -> np.ndarray:
    """Classic high/low-frequency split: low = bilateral/edge-preserving, high = in − low.
    out = low + high * (1 − s) * keep. `strength` 0..100. No trained weights."""
    if strength <= 0:
        return rgb01
    img = (rgb01 * 255).astype(np.uint8)
    low = cv2.bilateralFilter(img, d=0, sigmaColor=40 + 60 * strength / 100, sigmaSpace=radius)
    low = low.astype(np.float32) / 255.0
    s = strength / 100.0
    out = low + (rgb01 - low) * (1.0 - s * (1.0 - texture_keep))
    if mask is not None:
        out = rgb01 * (1 - mask) + out * mask
    return np.clip(out, 0.0, 1.0)


# ---------------------------------------------------------------------------------------------
# Facade
# ---------------------------------------------------------------------------------------------

class TuringRetoucher:
    """Loads models lazily and applies 图灵精修 retouch steps to RGB float images.

    Usage:
        r = TuringRetoucher()
        out = r.process(img_rgb01, Params(blemish=70, textured_smooth=60, neutral_gray=40))
    """

    def __init__(self, params: Params | None = None, threads: int | None = None, provider: str | None = None):
        self.rt = Runtime(threads=threads, provider=provider)
        self.params = params or Params()

    # -- single ops ------------------------------------------------------------------------
    def skin_mask(self, rgb01, region='auto'):
        return skin_mask(self.rt, rgb01, region, self.params)

    def neutral_gray(self, rgb01, strength, mask=None):
        return neutral_gray(self.rt, rgb01, strength, self.params, mask)

    def textured_smooth(self, rgb01, strength, mask=None):
        return textured_smooth(self.rt, rgb01, strength, self.params, mask)

    def blemish_remove(self, rgb01, strength, mask=None):
        """Experimental defect detection plus LaMa inpainting; requires visual qualification."""
        return blemish_inpaint(self.rt, rgb01, strength, self.params, mask)

    def blemish_subtract(self, rgb01, strength, mask=None):
        return blemish_remove(self.rt, rgb01, strength, self.params, mask)

    def qxc_remove(self, rgb01, strength, mask=None):
        return qxc_remove(self.rt, rgb01, strength, self.params, mask)

    def uniform_skin_tone(self, rgb01, strength, mask=None):
        return uniform_skin_tone(self.rt, rgb01, strength, self.params, mask)

    def hand_neutral_gray(self, rgb01, strength):
        return hand_neutral_gray(self.rt, rgb01, strength, self.params)

    # -- pipeline (图灵 order: 祛瑕疵 → 磨皮/中性灰 → 均肤) -----------------------------------
    def process(self, rgb01: np.ndarray, params: Params | None = None, return_steps: bool = False):
        p = params or self.params
        steps = [('src', rgb01)]
        out = rgb01
        mask = None
        if p.protect and any([p.blemish, p.qxc, p.textured_smooth, p.neutral_gray, p.uniform_skin_tone]):
            mask = skin_mask(self.rt, out, 'auto', p)
        if p.blemish > 0 or p.qxc > 0:
            out = blemish_inpaint(self.rt, out, p.blemish, p, mask) if p.blemish > 0 else qxc_remove(self.rt, out, p.qxc, p, mask)
            steps.append(('blemish', out))  # blemish_remove = detect(SDK100)+LaMa inpaint
        if p.textured_smooth > 0:
            out = textured_smooth(self.rt, out, p.textured_smooth, p, mask)
            steps.append(('textured_smooth', out))
        if p.neutral_gray > 0:
            out = neutral_gray(self.rt, out, p.neutral_gray, p, mask)
            steps.append(('neutral_gray', out))
        if p.uniform_skin_tone > 0:
            out = uniform_skin_tone(self.rt, out, p.uniform_skin_tone, p, mask)
            steps.append(('uniform_skin_tone', out))
        if p.hand_neutral_gray > 0:
            out = hand_neutral_gray(self.rt, out, p.hand_neutral_gray, p)
            steps.append(('hand_neutral_gray', out))
        return (out, steps) if return_steps else out

    # -- files ------------------------------------------------------------------------------
    def process_file(self, src: str | Path, dst: str | Path, params: Params | None = None, quality: int = 95) -> np.ndarray:
        rgb = imread_rgb(src).astype(np.float32) / 255.0
        out = self.process(rgb, params)
        imwrite_rgb(dst, (out * 255.0 + 0.5).astype(np.uint8), quality=quality)
        return out
