//! Shared Jacobian determinant metrics, fold-guard thresholds, and 5×5 box smoother.

pub(super) const CENTRAL_DET_MIN: f32 = 0.30;
pub(super) const INTERIOR_POST_DET_MIN: f32 = 0.25;
pub(super) const CORNER_DET_MIN: f32 = 0.20;
pub(super) const HARMONIC_MAX_PASSES: u32 = 40;
pub(super) const CORNER_MAX_PASSES: u32 = 32;
pub(super) const GLOBAL_ATTEN_MAX_STEPS: usize = 48;
pub(super) const TINY_ATTEN_MAX_STEPS: usize = 24;
pub(super) const GLOBAL_ATTEN_FACTOR: f32 = 0.75;
pub(super) const CORNER_DAMP_FACTOR: f32 = 0.94;
pub(super) const CORNER_DAMP_START_PASS: u32 = 8;
pub(super) const PAR_CELL_THRESHOLD: usize = 16_384;
pub(super) const BOX_5X5_INV: f32 = 1.0 / 25.0;

#[derive(Clone, Copy)]
pub(super) struct CentralGrid {
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) inv_2sx: f32,
    pub(super) inv_2sy: f32,
}

impl CentralGrid {
    #[inline]
    pub(super) fn new(w: usize, h: usize, step_x: f32, step_y: f32) -> Self {
        Self {
            w,
            h,
            inv_2sx: 0.5 / step_x.max(1e-3),
            inv_2sy: 0.5 / step_y.max(1e-3),
        }
    }

    #[inline]
    pub(super) fn is_bad(self, buf: &[f32], x: usize, y: usize) -> bool {
        is_central_bad(buf, self.w, x, y, self.inv_2sx, self.inv_2sy, CENTRAL_DET_MIN)
    }
}

/// Central-difference Jacobian determinant `det(I + ∇u)` at interior cell `(x, y)`.
#[inline]
pub(super) fn central_det(
    buf: &[f32],
    w: usize,
    x: usize,
    y: usize,
    inv_2sx: f32,
    inv_2sy: f32,
) -> f32 {
    let row = y * w;
    let il = (row + x - 1) * 2;
    let ir = (row + x + 1) * 2;
    let iu = ((y - 1) * w + x) * 2;
    let id = ((y + 1) * w + x) * 2;
    let ddx_dx = (buf[ir] - buf[il]) * inv_2sx;
    let ddx_dy = (buf[id] - buf[iu]) * inv_2sy;
    let ddy_dx = (buf[ir + 1] - buf[il + 1]) * inv_2sx;
    let ddy_dy = (buf[id + 1] - buf[iu + 1]) * inv_2sy;
    (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx
}

/// Returns `true` when the central-difference Jacobian at `(x, y)` is below `threshold` or non-finite.
#[inline]
pub(super) fn is_central_bad(
    buf: &[f32],
    w: usize,
    x: usize,
    y: usize,
    inv_2sx: f32,
    inv_2sy: f32,
    threshold: f32,
) -> bool {
    let det = central_det(buf, w, x, y, inv_2sx, inv_2sy);
    det < threshold || !det.is_finite()
}

/// Post-relaxation interior central-difference fold check (`INTERIOR_POST_DET_MIN`).
#[inline]
pub(super) fn is_interior_central_bad(
    buf: &[f32],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    inv_2sx: f32,
    inv_2sy: f32,
) -> bool {
    if x == 0 || y == 0 || x + 1 >= w || y + 1 >= h {
        return false;
    }
    is_central_bad(buf, w, x, y, inv_2sx, inv_2sy, INTERIOR_POST_DET_MIN)
}

/// Evaluates the bilinear map Jacobian at all 4 corners of cell `(x, y) .. (x+1, y+1)`.
#[inline]
pub(super) fn cell_has_corner_fold(
    buf: &[f32],
    w: usize,
    x: usize,
    y: usize,
    inv_sx: f32,
    inv_sy: f32,
) -> bool {
    let i00 = (y * w + x) * 2;
    let i10 = i00 + 2;
    let i01 = ((y + 1) * w + x) * 2;
    let i11 = i01 + 2;
    let (dx00, dy00) = (buf[i00], buf[i00 + 1]);
    let (dx10, dy10) = (buf[i10], buf[i10 + 1]);
    let (dx01, dy01) = (buf[i01], buf[i01 + 1]);
    let (dx11, dy11) = (buf[i11], buf[i11 + 1]);
    let ax0 = 1.0 + (dx10 - dx00) * inv_sx;
    let bx0 = (dy10 - dy00) * inv_sx;
    let ax1 = 1.0 + (dx11 - dx01) * inv_sx;
    let bx1 = (dy11 - dy01) * inv_sx;
    let ay0 = (dx01 - dx00) * inv_sy;
    let by0 = 1.0 + (dy01 - dy00) * inv_sy;
    let ay1 = (dx11 - dx10) * inv_sy;
    let by1 = 1.0 + (dy11 - dy10) * inv_sy;
    let d00 = ax0 * by0 - ay0 * bx0;
    let d10 = ax0 * by1 - ay1 * bx0;
    let d01 = ax1 * by0 - ay0 * bx1;
    let d11 = ax1 * by1 - ay1 * bx1;
    d00 < CORNER_DET_MIN
        || !d00.is_finite()
        || d10 < CORNER_DET_MIN
        || !d10.is_finite()
        || d01 < CORNER_DET_MIN
        || !d01.is_finite()
        || d11 < CORNER_DET_MIN
        || !d11.is_finite()
}

/// Bit-exact 5×5 box average of interleaved `(dx, dy)` at interior cell `(x, y)`.
#[inline]
pub(super) fn box_smooth_5x5_cell(snap: &[f32], w: usize, x: usize, y: usize) -> [f32; 2] {
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    for dy in -2i32..=2 {
        let row = (y as i32 + dy) as usize * w;
        for dx in -2i32..=2 {
            let idx = (row + (x as i32 + dx) as usize) * 2;
            sx += snap[idx];
            sy += snap[idx + 1];
        }
    }
    [sx * BOX_5X5_INV, sy * BOX_5X5_INV]
}
