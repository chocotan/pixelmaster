"""Portable rectangle RGB01 inputs for the independent 11-ID local student.

Integer bbox crops use double half-pixel bilinear sampling, clamped inside the
crop, then half-up u8 rounding. This own protocol does not claim identical host
crop rounding or teacher OpenCV resize. The model owns mean/std normalization.
"""
from __future__ import annotations

import numpy as np

VERSION = "pm_body_shaping_local_inputs_v1"
HEIGHT, WIDTH = 512, 384
MAX_MASK_SIDE = 512
_INV_255 = np.float32(1.0 / 255.0)


def _image_plane(rgb: np.ndarray, crop: tuple[int, int, int, int]) -> np.ndarray:
    """Direct rectangle -> CHW u8 [3,512,384], without intermediate resizing."""
    x0, y0, width, height = crop
    xs = x0 + (np.arange(WIDTH, dtype=np.float64) + 0.5) * width / WIDTH - 0.5
    ys = y0 + (np.arange(HEIGHT, dtype=np.float64) + 0.5) * height / HEIGHT - 0.5
    xs = np.clip(xs, x0, x0 + width - 1)
    ys = np.clip(ys, y0, y0 + height - 1)
    ix, iy = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    nx, ny = np.minimum(ix + 1, x0 + width - 1), np.minimum(iy + 1, y0 + height - 1)
    fx, fy = (xs - ix)[None, :, None], (ys - iy)[:, None, None]
    top = (rgb[iy[:, None], ix[None, :]].astype(np.float64) * (1.0 - fx)
           + rgb[iy[:, None], nx[None, :]].astype(np.float64) * fx)
    bottom = (rgb[ny[:, None], ix[None, :]].astype(np.float64) * (1.0 - fx)
              + rgb[ny[:, None], nx[None, :]].astype(np.float64) * fx)
    values = top * (1.0 - fy) + bottom * fy
    return np.ascontiguousarray(np.moveaxis(np.floor(values + 0.5).astype(np.uint8), -1, 0))


def prepare_inputs(rgb: np.ndarray, bbox: list[float] | np.ndarray) -> dict:
    """Return image, (x0,y0,w,h) crop and independent mask/source axis mapping.

    Bbox becomes f32, truncates to i32, then clips to [0,W]/[0,H]. Mask size
    preserves aspect ratio with max side 512 and never enlarges a small crop.
    Psource = Pmask * source_from_mask + roi_origin. Invalid inputs raise
    ValueError; RGB and bbox are never modified.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3):
        raise ValueError("rgb must be uint8 [H,W,3]")
    height, width = rgb.shape[:2]
    if min(width, height) <= 0 or max(width, height) > 2147483647:
        raise ValueError("rgb dimensions must be positive i32")
    try:
        box = np.asarray(bbox)
        if box.shape != (4,) or box.dtype.kind not in "fiu":
            raise ValueError("bbox must contain four numeric coordinates")
        with np.errstate(over="ignore", invalid="ignore"):
            box = box.astype(np.float32)
    except (TypeError, OverflowError) as error:
        raise ValueError("bbox must contain four numeric coordinates") from error
    truncated = np.trunc(box.astype(np.float64))
    if (not np.isfinite(truncated).all() or (truncated < -2147483648).any()
            or (truncated > 2147483647).any()):
        raise ValueError("bbox coordinates must be finite and fit i32 after truncation")
    x1, y1, x2, y2 = (int(value) for value in box)
    x1, x2 = (min(max(x, 0), width) for x in (x1, x2))
    y1, y2 = (min(max(y, 0), height) for y in (y1, y2))
    w, h = x2 - x1, y2 - y1
    if w <= 0 or h <= 0:
        raise ValueError("bbox must have positive width and height after clipping")
    crop = (x1, y1, w, h)
    scale = min(1.0, 512.0 / max(w, h))
    mw, mh = (max(1, int(np.floor(size * scale + 0.5))) for size in (w, h))
    image = _image_plane(rgb, crop).astype(np.float32) * _INV_255
    return {
        "image": image,
        "crop": crop,
        "mask_width": mw,
        "mask_height": mh,
        "source_from_mask": np.array([w / mw, h / mh], dtype=np.float32),
        "roi_origin": np.array([x1, y1], dtype=np.float32),
    }
