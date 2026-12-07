/// Smooth Hermite interpolation between `edge0` and `edge1`.
#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0).max(1e-5)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// BT.601 sRGB luminance in `[0, 1]`.
#[inline]
pub(crate) fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

/// Safe HSV saturation in `[0, 1]` with low-luma floor.
#[inline]
pub(crate) fn hsv_sat(r: f32, g: f32, b: f32) -> f32 {
    let mx = r.max(g).max(b);
    let mn = r.min(g).min(b);
    (mx - mn) / mx.max(0.05)
}

/// Rasterize a smooth-edged ellipse onto a single-channel `edge x edge` grid using max-blend.
pub(crate) fn fill_smooth_ellipse(
    grid: &mut [f32],
    edge: usize,
    cx: f32,
    cy: f32,
    rx: f32,
    ry: f32,
    peak: f32,
) {
    if rx <= 0.5 || ry <= 0.5 {
        return;
    }
    let pad = 1.25f32;
    let x0 = ((cx - rx * pad).floor() as isize).max(0) as usize;
    let x1 = ((cx + rx * pad).ceil() as isize).min(edge as isize - 1) as usize;
    let y0 = ((cy - ry * pad).floor() as isize).max(0) as usize;
    let y1 = ((cy + ry * pad).ceil() as isize).min(edge as isize - 1) as usize;
    for y in y0..=y1 {
        let dy = (y as f32 + 0.5 - cy) / ry;
        let row = y * edge;
        for x in x0..=x1 {
            let dx = (x as f32 + 0.5 - cx) / rx;
            let d = (dx * dx + dy * dy).sqrt();
            if d < 1.22 {
                let w = if d <= 0.85 {
                    peak
                } else {
                    let t = ((1.22 - d) / 0.37).clamp(0.0, 1.0);
                    peak * t * t * (3.0 - 2.0 * t)
                };
                if w > grid[row + x] {
                    grid[row + x] = w;
                }
            }
        }
    }
}
