"""Onnxruntime session cache and image ↔ tensor helpers.

All 图灵 models consume **RGB float32 NCHW in [0,1]** (no mean/std normalisation) — verified by
matching the Sentis-twin output of P01 SkinSegmenter against the native ONNX bit-for-bit.

Two output conventions are used by the DeepRetouch family (SDK 100–148):
  * 3-channel Sigmoid output centred on 0.5  → *residual / offset map* (中性灰, 质感磨皮, …)
  * 1-channel output, mostly zero            → *sparse defect map* (祛瑕疵) or *binary mask* (segmentation)
"""
from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from .models import ModelSpec, get

cv2.setNumThreads(max(1, cv2.getNumThreads()))


# ---------------------------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------------------------

def _make_session(path: Path, threads: int | None = None, provider: str | None = None):
    so = ort.SessionOptions()
    so.log_severity_level = 3
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    if provider is None:
        provider = 'CUDAExecutionProvider' if 'CUDAExecutionProvider' in ort.get_available_providers() else 'CPUExecutionProvider'
    providers = [provider] if provider == 'CPUExecutionProvider' else [provider, 'CPUExecutionProvider']
    return ort.InferenceSession(str(path), so, providers=providers)


class Runtime:
    """Lazily-created, cached ORT sessions keyed by model key."""

    def __init__(self, threads: int | None = None, provider: str | None = None):
        self.threads = threads
        self.provider = provider
        self._sessions: dict[str, ort.InferenceSession] = {}

    def session(self, key: str) -> ort.InferenceSession:
        if key not in self._sessions:
            spec: ModelSpec = get(key)
            self._sessions[key] = _make_session(spec.path, self.threads, self.provider)
        return self._sessions[key]

    def spec(self, key: str) -> ModelSpec:
        return get(key)

    def run(self, key: str, tensor: np.ndarray, input_index: int = 0) -> np.ndarray:
        sess = self.session(key)
        name = sess.get_inputs()[input_index].name
        return sess.run(None, {name: tensor})[0]

    def input_size(self, key: str) -> tuple[int | None, int | None]:
        """(H, W) if the model has a fixed input size, else (None, None)."""
        shape = self.session(key).get_inputs()[0].shape
        h = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else None
        w = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else None
        return h, w

    def output_channels(self, key: str) -> int:
        shape = self.session(key).get_outputs()[0].shape
        return shape[1] if len(shape) == 4 and isinstance(shape[1], int) else 1


_default_runtime: Runtime | None = None


def default_runtime() -> Runtime:
    global _default_runtime
    if _default_runtime is None:
        _default_runtime = Runtime()
    return _default_runtime


# ---------------------------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------------------------

def imread_rgb(path: str | Path) -> np.ndarray:
    """Read an image as uint8 RGB (16-bit → 8-bit, alpha dropped, non-ASCII paths OK)."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)  # always 3-channel BGR, EXIF-agnostic
    if img is None:
        raise ValueError(f'cannot read image: {path}')
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def imwrite_rgb(path: str | Path, rgb: np.ndarray, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bgr = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode('.jpg' if path.suffix.lower() in ('.jpg', '.jpeg') else path.suffix or '.png', bgr,
                           [cv2.IMWRITE_JPEG_QUALITY, quality] if path.suffix.lower() in ('.jpg', '.jpeg') else [])
    if not ok:
        raise RuntimeError(f'encode failed: {path}')
    buf.tofile(str(path))


def to_nchw(rgb01: np.ndarray) -> np.ndarray:
    """HxWx3 float [0,1] → 1x3xHxW float32."""
    return np.ascontiguousarray(rgb01.transpose(2, 0, 1)[None], dtype=np.float32)


def from_nchw(t: np.ndarray) -> np.ndarray:
    """1xCxHxW → HxWxC float [0,1] (channel axis always kept, also for C=1)."""
    a = np.ascontiguousarray(t[0].transpose(1, 2, 0), dtype=np.float32)
    return np.clip(a, 0.0, 1.0)


def _resize_hwc(img: np.ndarray, wh: tuple[int, int], interp=cv2.INTER_LINEAR) -> np.ndarray:
    """cv2.resize that never drops a trailing single channel."""
    out = cv2.resize(img, wh, interpolation=interp)
    return out[..., None] if out.ndim == 2 else out


def pad_to_multiple(img: np.ndarray, multiple: int = 32, mode: str = 'reflect'):
    """Pad HxWxC to a multiple of `multiple` (the 82/316-chain U-Nets have 5 stride-2 pools)."""
    h, w = img.shape[:2]
    ph = (multiple - h % multiple) % multiple
    pw = (multiple - w % multiple) % multiple
    if ph == 0 and pw == 0:
        return img, (0, 0)
    if mode == 'reflect':
        out = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    else:
        out = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
    return out, (ph, pw)


def unpad(img: np.ndarray, pad_hw: tuple[int, int]) -> np.ndarray:
    ph, pw = pad_hw
    if ph == 0 and pw == 0:
        return img
    h, w = img.shape[:2]
    return img[:h - ph, :w - pw]


def run_dynamic(rt: Runtime, key: str, rgb01: np.ndarray, *, multiple: int = 32, max_side: int | None = None,
                fixed_size: tuple[int, int] | None = None) -> np.ndarray:
    """Run a dynamic-shape model on an HxWx3 image and return HxWxC float output (same H,W as input).

    If `fixed_size` (H,W) is given the image is resized to it, run, and resized back.
    """
    H, W = rgb01.shape[:2]
    if fixed_size is not None:
        x = cv2.resize(rgb01, (fixed_size[1], fixed_size[0]), interpolation=cv2.INTER_AREA)
        y = from_nchw(rt.run(key, to_nchw(x)))
        return _resize_hwc(y, (W, H))
    scale = 1.0
    if max_side is not None and max(H, W) > max_side:
        scale = max_side / max(H, W)
        rgb01 = cv2.resize(rgb01, (int(round(W * scale)), int(round(H * scale))), interpolation=cv2.INTER_AREA)
    padded, pad_hw = pad_to_multiple(rgb01, multiple)
    y = from_nchw(rt.run(key, to_nchw(padded)))
    y = unpad(y, pad_hw)
    if scale != 1.0:
        y = _resize_hwc(y, (W, H))
    return y


# ---------------------------------------------------------------------------------------------
# Tiled inference for large images (keeps memory bounded, blends seams)
# ---------------------------------------------------------------------------------------------

def run_tiled(rt: Runtime, key: str, rgb01: np.ndarray, tile: int = 512, overlap: int = 64,
              multiple: int = 32) -> np.ndarray:
    """Run a fully-convolutional dynamic model over overlapping tiles and blend with a cosine window."""
    if tile <= 0 or overlap < 0 or overlap >= tile:
        raise ValueError('tile must be positive and 0 <= overlap < tile')
    H, W = rgb01.shape[:2]
    if max(H, W) <= tile:
        return run_dynamic(rt, key, rgb01, multiple=multiple)
    ch = None
    out = None
    wsum = None
    step = tile - overlap
    ys = list(range(0, max(H - tile, 0) + 1, step)) or [0]
    xs = list(range(0, max(W - tile, 0) + 1, step)) or [0]
    if ys[-1] + tile < H:
        ys.append(H - tile)
    if xs[-1] + tile < W:
        xs.append(W - tile)
    for y0 in ys:
        for x0 in xs:
            crop = rgb01[y0:y0 + tile, x0:x0 + tile]
            pred = run_dynamic(rt, key, crop, multiple=multiple)
            if ch is None:
                ch = pred.shape[2]
                out = np.zeros((H, W, ch), np.float32)
                wsum = np.zeros((H, W, 1), np.float32)
            # Positive weights cover every border and overlap; never discard tile rims.
            wy = _window(crop.shape[0]); wx = _window(crop.shape[1])
            wgt = (wy[:, None] * wx[None, :])[..., None]
            out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] += pred * wgt
            wsum[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] += wgt
    if out is None or not np.all(wsum > 0):
        raise RuntimeError('tiled inference did not cover the full image')
    return out / wsum


@lru_cache(maxsize=32)
def _window(n: int) -> np.ndarray:
    return np.hanning(n).astype(np.float32) + 1e-3
