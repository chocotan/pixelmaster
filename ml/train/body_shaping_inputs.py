"""Portable student-only body_shaping_v1 inputs (NumPy; no model or teacher I/O).

VERSION identifies this own distance-coverage encoding, not OpenCV AA. Bbox
coordinates are float32, truncated to i32, then clipped to continuous ROI bounds
[0, width] / [0, height]. Crop geometry is shared by image, skeleton and flow, including black
padding. Output tensors are contiguous float32 CHW, in [0, 1].
"""
from __future__ import annotations

import numpy as np

VERSION = "pm_body_shaping_inputs_v1"
SIZE = 256
FEATURE_SIZE = 512
_BONES = (
    (6, 5), (5, 11), (6, 12), (12, 11), (11, 13), (13, 15),
    (12, 14), (14, 16), (5, 7), (7, 9), (6, 8), (8, 10), (18, 17),
)
_INV_255 = np.float32(1.0 / 255.0)


def _valid_coordinates(values: np.ndarray) -> bool:
    truncated = np.trunc(values.astype(np.float64))
    return bool(np.isfinite(truncated).all()
                and (truncated >= -2147483648).all()
                and (truncated <= 2147483647).all())


def _crop(width: int, height: int, bbox: np.ndarray) -> tuple[int, int, int]:
    x1, y1, x2, y2 = (int(value) for value in bbox)
    x1, x2 = (min(max(x, 0), width) for x in (x1, x2))
    y1, y2 = (min(max(y, 0), height) for y in (y1, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox must have positive width and height after clipping")
    half = int(1.25 * max(x2 - x1, y2 - y1)) // 2
    side = 2 * half
    if side <= 0 or side > 2147483647:
        raise ValueError("bbox must produce a positive i32 crop side")
    return (x1 + x2) // 2 - half, (y1 + y2) // 2 - half, side


def _round_away(values: np.ndarray) -> np.ndarray:
    magnitude = np.abs(values)
    whole = np.floor(magnitude)
    # Comparing the fraction avoids rounding a value just below .5 up to a tie.
    return np.copysign(whole + (magnitude - whole >= 0.5), values)


def _feature_points(keypoints: np.ndarray, crop: tuple[int, int, int]) -> np.ndarray:
    x0, y0, side = crop
    scale = 512.0 / float(side)
    translation = np.array([-float(x0) * scale, -float(y0) * scale], np.float64)
    xy = keypoints[:, :2].astype(np.float64) * scale + translation
    points = np.empty((19, 3), np.float32)
    points[:17, :2] = (_round_away(xy * 100.0) / 100.0).astype(np.float32)
    points[:17, 2] = keypoints[:, 2]
    with np.errstate(over="ignore", invalid="ignore"):
        points[17] = (points[5] + points[6]) / np.float32(2.0)
        points[18] = (points[0] + points[17]) / np.float32(2.0)
    if not np.isfinite(points).all() or not _valid_coordinates(points[:, :2]):
        raise ValueError("keypoints must produce finite scores and i32 feature coordinates")
    return points


def _skeleton_planes(points: np.ndarray) -> np.ndarray:
    planes = np.zeros((14, FEATURE_SIZE, FEATURE_SIZE), np.uint8)
    for channel, (a, b) in enumerate(_BONES):
        if not (points[a, 2] > np.float32(0.3) and points[b, 2] > np.float32(0.3)):
            continue
        ax, ay = (float(int(value)) for value in points[a, :2])
        bx, by = (float(int(value)) for value in points[b, :2])
        left, right = max(0, int(min(ax, bx)) - 6), min(511, int(max(ax, bx)) + 6)
        top, bottom = max(0, int(min(ay, by)) - 6), min(511, int(max(ay, by)) + 6)
        if left > right or top > bottom:
            continue
        yy, xx = np.mgrid[top:bottom + 1, left:right + 1].astype(np.float64)
        vx, vy = bx - ax, by - ay
        length_squared = vx * vx + vy * vy
        if length_squared == 0.0:
            dx, dy = xx - ax, yy - ay
        else:
            fraction = np.clip(((xx - ax) * vx + (yy - ay) * vy) / length_squared, 0.0, 1.0)
            dx, dy = xx - (ax + fraction * vx), yy - (ay + fraction * vy)
        distance = np.sqrt(dx * dx + dy * dy)
        coverage = np.clip(5.5 - distance, 0.0, 1.0)
        planes[channel, top:bottom + 1, left:right + 1] = np.floor(255.0 * coverage + 0.5).astype(np.uint8)
    planes[13] = np.any(planes[:13] == 255, axis=0).astype(np.uint8) * np.uint8(255)
    return planes


def _image_plane(rgb: np.ndarray, crop: tuple[int, int, int]) -> np.ndarray:
    x0, y0, side = crop
    coordinates = np.arange(FEATURE_SIZE, dtype=np.float64) * float(side) / 512.0
    xs, ys = float(x0) + coordinates, float(y0) + coordinates
    ix, iy = np.floor(xs).astype(np.int64), np.floor(ys).astype(np.int64)
    fx, fy = (xs - ix)[None, :, None], (ys - iy)[:, None, None]
    height, width = rgb.shape[:2]

    def at(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        valid = ((y >= 0) & (y < height))[:, None] & ((x >= 0) & (x < width))[None, :]
        pixels = rgb[np.clip(y, 0, height - 1)[:, None], np.clip(x, 0, width - 1)[None, :]]
        return pixels.astype(np.float64) * valid[:, :, None]

    top = at(ix, iy) * (1.0 - fx) + at(ix + 1, iy) * fx
    bottom = at(ix, iy + 1) * (1.0 - fx) + at(ix + 1, iy + 1) * fx
    values = top * (1.0 - fy) + bottom * fy
    return np.moveaxis(np.floor(values + 0.5).astype(np.uint8), -1, 0)


def _downsample_2x(planes: np.ndarray) -> np.ndarray:
    values = planes.astype(np.uint16)
    total = (values[:, 0::2, 0::2] + values[:, 0::2, 1::2]
             + values[:, 1::2, 0::2] + values[:, 1::2, 1::2])
    return ((total + np.uint16(2)) // np.uint16(4)).astype(np.uint8)


def prepare_inputs(rgb: np.ndarray, bbox: list[float] | np.ndarray,
                   keypoints: np.ndarray) -> dict[str, np.ndarray | tuple[int, int, int]]:
    """Prepare the independent student protocol; invalid inputs raise ValueError.

    Keypoints must be float32 [17,3]. Finite, out-of-image coordinates are valid
    within i32 range; feature coordinates must also fit i32. Scores are preserved
    (not rounded); virtual points average x/y/score with float32 sum then /2.
    The double M512 transform multiplies by 512/side then adds -origin*scale.
    Flow matrices are evaluated in double, then stored as float32. A flow pixel
    q samples source origin + (q + .25)*side/256 after the 2x2 average, so the
    forward translation includes -.25 (it is not simply M512/2).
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
    if not _valid_coordinates(box):
        raise ValueError("bbox coordinates must be finite and fit i32 after truncation")
    if (not isinstance(keypoints, np.ndarray) or keypoints.dtype != np.float32
            or keypoints.shape != (17, 3)):
        raise ValueError("keypoints must be float32 [17,3]")
    if not np.isfinite(keypoints).all() or not _valid_coordinates(keypoints[:, :2]):
        raise ValueError("keypoints must be finite with i32 coordinates after truncation")
    crop = _crop(width, height, box)
    points = _feature_points(keypoints, crop)
    image = _downsample_2x(_image_plane(rgb, crop)).astype(np.float32) * _INV_255
    skeleton = _downsample_2x(_skeleton_planes(points)).astype(np.float32) * _INV_255
    x0, y0, side = crop
    scale = 256.0 / float(side)
    return {
        "image": np.ascontiguousarray(image),
        "skeleton": skeleton,
        "flow_from_source": np.array([scale, 0.0, -float(x0) * 256.0 / float(side) - 0.25,
                                       0.0, scale, -float(y0) * 256.0 / float(side) - 0.25], np.float32),
        "source_from_flow": np.array([float(side) / 256.0, 0.0, 0.0, float(side) / 256.0], np.float32),
        "crop": crop,
    }
