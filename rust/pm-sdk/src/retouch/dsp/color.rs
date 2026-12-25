/// Smooth Hermite interpolation between `edge0` and `edge1`.
/// Returns `0.0` at `edge0` and `1.0` at `edge1` for both ascending (`edge0 < edge1`)
/// and descending (`edge0 > edge1`) transitions.
#[inline]
pub(crate) fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    let denom = edge1 - edge0;
    let t = if denom.abs() <= 1e-6 {
        if (denom >= 0.0 && x >= edge1) || (denom < 0.0 && x <= edge1) {
            1.0
        } else {
            0.0
        }
    } else {
        ((x - edge0) / denom).clamp(0.0, 1.0)
    };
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

#[inline]
fn srgb_to_linear(v: f32) -> f32 {
    let c = v.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn lab_f(t: f32) -> f32 {
    if t > 0.008856452 {
        t.cbrt()
    } else {
        7.787037 * t + (16.0 / 116.0)
    }
}

/// Convert sRGB `[0, 1]` to D65 CIELAB `(L* in [0, 100], a*, b*)`.
#[inline]
pub(crate) fn srgb_to_lab(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let lr = srgb_to_linear(r);
    let lg = srgb_to_linear(g);
    let lb = srgb_to_linear(b);
    let x = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047;
    let y = 0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb;
    let z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883;
    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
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
    let x0 = (cx - rx * pad).floor() as usize;
    let y0 = (cy - ry * pad).floor() as usize;
    let x1 = cx + rx * pad;
    let y1 = cy + ry * pad;
    if x0 >= edge || y0 >= edge || x1 < 0.0 || y1 < 0.0 {
        return;
    }
    let x1 = (x1.ceil() as usize).min(edge - 1);
    let y1 = (y1.ceil() as usize).min(edge - 1);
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

#[cfg(test)]
mod tests {
    use super::smoothstep;

    #[test]
    fn smoothstep_handles_ascending_and_descending_edges() {
        assert!((smoothstep(2.0, 10.0, 2.0) - 0.0).abs() < 1e-6);
        assert!((smoothstep(2.0, 10.0, 6.0) - 0.5).abs() < 1e-6);
        assert!((smoothstep(2.0, 10.0, 10.0) - 1.0).abs() < 1e-6);
        assert!((smoothstep(10.0, 2.0, 10.0) - 0.0).abs() < 1e-6);
        assert!((smoothstep(10.0, 2.0, 6.0) - 0.5).abs() < 1e-6);
        assert!((smoothstep(10.0, 2.0, 2.0) - 1.0).abs() < 1e-6);
        assert!((smoothstep(10.0, 2.0, 1.0) - 1.0).abs() < 1e-6);
        assert!((smoothstep(10.0, 2.0, 11.0) - 0.0).abs() < 1e-6);
    }
}
