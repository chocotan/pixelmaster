//! Spot and Patch solve a harmonic correction C before adding it to the
//! original source texture S. Boundary samples supply C = destination - S.
//! Only the correction field is downsampled.

pub(super) const BOUNDARY_ALPHA: f32 = 0.02;
const MIN_WARM_EDGE: usize = 16;

#[derive(Clone, Copy)]
struct GridLayout {
    step: usize,
    width: usize,
    height: usize,
}

impl GridLayout {
    fn new(width: usize, height: usize) -> Self {
        let step = match width.max(height) {
            0..=160 => 1,
            161..=320 => 2,
            _ => 4,
        };
        Self {
            step,
            width: width.div_ceil(step).max(2),
            height: height.div_ceil(step).max(2),
        }
    }
}

pub(super) struct CorrectionGrid {
    layout: GridLayout,
    values: Vec<[f32; 3]>,
}

impl CorrectionGrid {
    #[cfg(feature = "wgpu-backend")]
    pub(super) fn reserved_bytes(width: u32, height: u32) -> u64 {
        // Keep the existing export allowance for warm-start levels and scratch.
        let grid = GridLayout::new(width as usize, height as usize);
        (grid.width as u64) * (grid.height as u64) * 48 + 65_536
    }

    /// The callback reads full-resolution cells in row order. It may skip
    /// source reads in the interior, where only the brush alpha matters.
    pub(super) fn solve<E>(
        rw: usize,
        rh: usize,
        brush_radius_px: f32,
        mut pixel: impl FnMut(usize, usize) -> Result<(f32, [f32; 3], [f32; 3]), E>,
    ) -> Result<Self, E> {
        let layout = GridLayout::new(rw, rh);
        let GridLayout {
            step,
            width,
            height,
        } = layout;
        let n = width * height;
        // The output allocation doubles as the boundary accumulator. Each
        // working cell covers at most 4 × 4 input pixels, so u8 counts are exact.
        let mut values = vec![[0.0f32; 3]; n];
        let mut count = vec![0u8; n];
        let mut boundary_sum = [0.0f32; 3];
        let mut boundary_count = 0.0f32;
        for y in 0..rh {
            let row = (y / step) * width;
            for x in 0..rw {
                let (alpha, dest, sampled) = pixel(x, y)?;
                if alpha < BOUNDARY_ALPHA {
                    let i = row + x / step;
                    for c in 0..3 {
                        let delta = dest[c] - sampled[c];
                        values[i][c] += delta;
                        boundary_sum[c] += delta;
                    }
                    count[i] += 1;
                    boundary_count += 1.0;
                }
            }
        }

        // Preserve the original f32 division for the global initial guess
        // and reciprocal multiplication for each fixed grid cell.
        let mean = if boundary_count > 0.0 {
            boundary_sum.map(|v| v / boundary_count)
        } else {
            [0.0; 3]
        };
        let mut is_interior = vec![false; n];
        let mut has_interior = false;
        for y in 0..height {
            for x in 0..width {
                let i = y * width + x;
                if count[i] > 0 {
                    let inv = 1.0 / f32::from(count[i]);
                    values[i] = values[i].map(|v| v * inv);
                } else {
                    // A brush touching the image edge can leave outer cells
                    // without samples. Hold those cells at the mean.
                    values[i] = mean;
                    let interior = x > 0 && y > 0 && x + 1 < width && y + 1 < height;
                    is_interior[i] = interior;
                    has_interior |= interior;
                }
            }
        }
        drop(count);

        if has_interior {
            if width >= MIN_WARM_EDGE && height >= MIN_WARM_EDGE {
                warm_start_coarse(&mut values, &is_interior, width, height, 0);
            }
            let radius = (brush_radius_px / step as f32).max(2.0);
            let iterations = ((radius * 1.45).round() as usize).clamp(32, 96);
            relax(&mut values, &is_interior, width, height, iterations, 1.78);
        }
        Ok(Self { layout, values })
    }

    #[inline]
    pub(super) fn corrected(&self, x: usize, y: usize, source: [f32; 3]) -> [f32; 3] {
        let GridLayout {
            step,
            width,
            height,
        } = self.layout;
        let correction = if step == 1 {
            self.values[y * width + x]
        } else {
            let fx = (x as f32 + 0.5) / step as f32 - 0.5;
            let fy = (y as f32 + 0.5) / step as f32 - 0.5;
            sample_rgb3_bilinear(&self.values, width, height, fx, fy)
        };
        std::array::from_fn(|c| (source[c] + correction[c]).clamp(0.0, 1.0))
    }
}

/// Red-black SOR. Both resolutions visit the same checkerboard in the same
/// direction. Keep the left, right, up, down addition order for replay.
fn relax(
    c_field: &mut [[f32; 3]],
    is_interior: &[bool],
    gw: usize,
    gh: usize,
    iterations: usize,
    omega: f32,
) {
    let one_minus_omega = 1.0 - omega;
    let quarter_omega = 0.25 * omega;

    for _ in 0..iterations {
        for parity in 0..2 {
            for gy in 1..(gh - 1) {
                let row = gy * gw;
                let start_x = 1 + ((gy + parity) & 1);
                let mut gx = start_x;
                while gx < gw - 1 {
                    let i = row + gx;
                    if is_interior[i] {
                        let l = c_field[i - 1];
                        let r = c_field[i + 1];
                        let u = c_field[i - gw];
                        let d = c_field[i + gw];
                        let cur = c_field[i];
                        c_field[i] = [
                            one_minus_omega * cur[0] + quarter_omega * (l[0] + r[0] + u[0] + d[0]),
                            one_minus_omega * cur[1] + quarter_omega * (l[1] + r[1] + u[1] + d[1]),
                            one_minus_omega * cur[2] + quarter_omega * (l[2] + r[2] + u[2] + d[2]),
                        ];
                    }
                    gx += 2;
                }
            }
        }
    }
}

fn warm_start_coarse(
    c_field: &mut [[f32; 3]],
    is_interior: &[bool],
    gw: usize,
    gh: usize,
    depth: u8,
) {
    let cw = gw.div_ceil(2).max(2);
    let ch = gh.div_ceil(2).max(2);
    let mut c_coarse = vec![[0.0f32; 3]; cw * ch];
    let mut int_coarse = vec![false; cw * ch];

    for cy in 0..ch {
        for cx in 0..cw {
            let mut sum = [0.0f32; 3];
            let mut b_cnt = 0.0f32;
            for dy in 0..2 {
                let gy = (cy * 2 + dy).min(gh - 1);
                for dx in 0..2 {
                    let gx = (cx * 2 + dx).min(gw - 1);
                    let gi = gy * gw + gx;
                    if !is_interior[gi] {
                        sum[0] += c_field[gi][0];
                        sum[1] += c_field[gi][1];
                        sum[2] += c_field[gi][2];
                        b_cnt += 1.0;
                    }
                }
            }
            let ci = cy * cw + cx;
            if b_cnt > 0.0 {
                let inv = 1.0 / b_cnt;
                c_coarse[ci] = [sum[0] * inv, sum[1] * inv, sum[2] * inv];
            } else {
                c_coarse[ci] = c_field[(cy * 2).min(gh - 1) * gw + (cx * 2).min(gw - 1)];
                int_coarse[ci] = cx > 0 && cy > 0 && cx + 1 < cw && cy + 1 < ch;
            }
        }
    }

    if depth < 3 && cw >= MIN_WARM_EDGE && ch >= MIN_WARM_EDGE {
        warm_start_coarse(&mut c_coarse, &int_coarse, cw, ch, depth + 1);
    }

    relax(&mut c_coarse, &int_coarse, cw, ch, 48, 1.72);
    for gy in 1..gh - 1 {
        let fy = (gy as f32 + 0.5) * 0.5 - 0.5;
        for gx in 1..gw - 1 {
            let i = gy * gw + gx;
            if is_interior[i] {
                let fx = (gx as f32 + 0.5) * 0.5 - 0.5;
                c_field[i] = sample_rgb3_bilinear(&c_coarse, cw, ch, fx, fy);
            }
        }
    }
}

#[inline]
fn sample_rgb3_bilinear(buf: &[[f32; 3]], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let sx = x.clamp(0.0, (w - 1) as f32);
    let sy = y.clamp(0.0, (h - 1) as f32);
    let x0 = sx.floor() as usize;
    let y0 = sy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = sx - x0 as f32;
    let ty = sy - y0 as f32;
    let c00 = buf[y0 * w + x0];
    let c10 = buf[y0 * w + x1];
    let c01 = buf[y1 * w + x0];
    let c11 = buf[y1 * w + x1];
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let top = c00[c] + (c10[c] - c00[c]) * tx;
        let bot = c01[c] + (c11[c] - c01[c]) * tx;
        out[c] = top + (bot - top) * ty;
    }
    out
}
