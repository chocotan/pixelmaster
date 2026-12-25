"""Own upright RGB8 + SDK/SCRFD-order five-point -> RGB01 CHW96 protocol.

No MNN/teacher dependency. Closed-form f64 orientation-preserving least squares
is mathematically equivalent to the similarity fit, not bitwise to SDK SVD/pinv.
See the model README for the explicit f32 orientation/concat and pixel order.
"""
from __future__ import annotations

import math
import numpy as np

VERSION = "pm_body_condition_inputs_v1"
SIZE = 96
TEMPLATE = ((19.200000000000003, 38.400000000000006),
            (76.80000000000001, 38.400000000000006),
            (48.0, 57.599999999999994), (48.0, 72.0), (48.0, 81.6))
INV_255 = np.float32(1.0 / 255.0)


def matrix_dest_to_source(points, width: int, height: int) -> np.ndarray:
    """Return row-major f32 [2,3]; only direction=0 (decoder already upright)."""
    if any(type(value) is not int or not 0 < value <= 2147483647 for value in (width, height)):
        raise ValueError("source dimensions must be positive i32")
    try:
        values = np.asarray(points)
        if values.shape != (5, 2) or values.dtype.kind not in "fiu":
            raise ValueError("points must be five numeric SDK-order xy pairs")
        with np.errstate(over="ignore", invalid="ignore"):
            values = values.astype(np.float32)
            total = np.zeros(2, np.float32)
            for point in values:
                total = total + point
            modified = values.copy()
            modified[3] = total / np.float32(5.0)
            modified[2] = (values[0] + values[1]) * np.float32(0.5)
    except (TypeError, OverflowError) as error:
        raise ValueError("points must be five finite f32 xy pairs") from error
    if not np.isfinite(modified).all() or not np.isfinite(values).all():
        raise ValueError("points and v2 rewrite must be finite f32")
    if (values == values[0]).all():
        raise ValueError("degenerate coincident source points")
    # Scalar accumulation order is shared with Rust, including the f32 rewrite.
    tx = ty = ux = uy = 0.0
    for (x, y), (u, v) in zip(TEMPLATE, modified):
        tx += x
        ty += y
        ux += float(u)
        uy += float(v)
    tx, ty, ux, uy = tx / 5.0, ty / 5.0, ux / 5.0, uy / 5.0
    denominator = real = imaginary = 0.0
    for (x, y), (u, v) in zip(TEMPLATE, modified):
        x, y, u, v = x - tx, y - ty, float(u) - ux, float(v) - uy
        denominator += x*x + y*y
        real += x*u + y*v
        imaginary += x*v - y*u
    a, b = real / denominator, imaginary / denominator
    scale = math.sqrt(a*a + b*b)
    span = 96.0*scale - 1.0
    if not math.isfinite(scale) or scale <= 1e-12 or abs(span) <= 1e-12:
        raise ValueError("degenerate similarity/chip span")
    shift_x, shift_y = ux - (a*tx - b*ty), uy - (b*tx + a*ty)
    center_x = (a*48.0 - b*48.0) + shift_x
    center_y = (b*48.0 + a*48.0) + shift_y
    step = span / 95.0
    r, i = a / scale, b / scale
    xx, xy, yx, yy = step*r, step*(-i), step*i, step*r
    chip = np.array([[xx, xy, center_x - (xx*47.5 + xy*47.5)],
                     [yx, yy, center_y - (yx*47.5 + yy*47.5)]], np.float32)
    matrix = np.empty((2, 3), np.float32)
    # Recover direction-0 f32 reciprocal/scale, inverse, then double concat.
    for row, dimension in enumerate((width, height)):
        reciprocal = np.float32(np.float32(1.0) / np.float32(dimension))
        orientation = np.float32(float(reciprocal) * float(np.float32(dimension)))
        inverse = np.float32(1.0 / float(orientation))
        for column in range(3):
            matrix[row, column] = np.float32(float(inverse) * float(chip[row, column]))
        matrix[row, 2] = np.float32(matrix[row, 2] + np.float32(0.0))
    if not np.isfinite(matrix).all():
        raise ValueError("non-finite sampling matrix")
    return matrix


def sample_rgb96(rgb: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """CHW u8: integer destination -> f64 affine -> clamp -> bilinear -> half-up."""
    height, width = rgb.shape[:2]
    y, x = np.indices((SIZE, SIZE), dtype=np.float64)
    m = matrix.astype(np.float64)
    sx = np.clip((m[0, 0]*x + m[0, 1]*y) + m[0, 2], 0.0, width - 1.0)
    sy = np.clip((m[1, 0]*x + m[1, 1]*y) + m[1, 2], 0.0, height - 1.0)
    ix, iy = np.floor(sx).astype(np.int64), np.floor(sy).astype(np.int64)
    nx, ny = np.minimum(ix + 1, width - 1), np.minimum(iy + 1, height - 1)
    fx, fy = (sx - ix)[..., None], (sy - iy)[..., None]
    top = rgb[iy, ix].astype(np.float64)*(1.0-fx) + rgb[iy, nx].astype(np.float64)*fx
    bottom = rgb[ny, ix].astype(np.float64)*(1.0-fx) + rgb[ny, nx].astype(np.float64)*fx
    pixels = np.floor(top*(1.0-fy) + bottom*fy + 0.5).astype(np.uint8)
    return np.ascontiguousarray(pixels.transpose(2, 0, 1))


def prepare_inputs(rgb: np.ndarray, points) -> dict:
    """No bbox, fake points or no-face default. Invalid input raises ValueError."""
    if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8
            or rgb.ndim != 3 or rgb.shape[2] != 3):
        raise ValueError("rgb must be uint8 [H,W,3]")
    height, width = rgb.shape[:2]
    matrix = matrix_dest_to_source(points, int(width), int(height))
    pixels = sample_rgb96(rgb, matrix)
    return {"image": pixels.astype(np.float32)*INV_255, "image_u8": pixels, "matrix": matrix}
