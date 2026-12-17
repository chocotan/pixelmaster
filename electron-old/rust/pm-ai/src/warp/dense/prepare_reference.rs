//! Pre-optimization scalar reference; preserves f32 order and all 40 safety passes.

pub(super) fn box_blur_f32(buf: &mut [f32], w: usize, h: usize, radius: usize) {
    if radius == 0 || w < 2 || h < 2 {
        return;
    }
    let mut tmp = vec![0.0f32; w * h];
    let inv = 1.0 / (2 * radius + 1) as f32;
    // Horizontal pass
    for y in 0..h {
        let row = y * w;
        let mut sum = buf[row] * (radius + 1) as f32;
        for i in 1..=radius {
            sum += buf[row + i.min(w - 1)];
        }
        for x in 0..w {
            tmp[row + x] = sum * inv;
            let add_x = (x + radius + 1).min(w - 1);
            let sub_x = x.saturating_sub(radius);
            sum += buf[row + add_x] - buf[row + sub_x];
        }
    }
    // Vertical pass
    for x in 0..w {
        let mut sum = tmp[x] * (radius + 1) as f32;
        for i in 1..=radius {
            sum += tmp[i.min(h - 1) * w + x];
        }
        for y in 0..h {
            buf[y * w + x] = sum * inv;
            let add_y = (y + radius + 1).min(h - 1);
            let sub_y = y.saturating_sub(radius);
            sum += tmp[add_y * w + x] - tmp[sub_y * w + x];
        }
    }
}

pub(super) fn enforce_jacobian_safety(xy: &mut [f32], w: usize, h: usize, step_x: f32, step_y: f32) {
    if w < 3 || h < 3 {
        return;
    }
    let inv_2sx = 0.5 / step_x.max(1e-3);
    let inv_2sy = 0.5 / step_y.max(1e-3);
    let mut bad = Vec::new();
    for _pass in 0..40 {
        bad.clear();
        for y in 1..(h - 1) {
            for x in 1..(w - 1) {
                let il = (y * w + (x - 1)) * 2;
                let ir = (y * w + (x + 1)) * 2;
                let iu = ((y - 1) * w + x) * 2;
                let id = ((y + 1) * w + x) * 2;
                let ddx_dx = (xy[ir] - xy[il]) * inv_2sx;
                let ddx_dy = (xy[id] - xy[iu]) * inv_2sy;
                let ddy_dx = (xy[ir + 1] - xy[il + 1]) * inv_2sx;
                let ddy_dy = (xy[id + 1] - xy[iu + 1]) * inv_2sy;
                let det = (1.0 + ddx_dx) * (1.0 + ddy_dy) - ddx_dy * ddy_dx;
                if det < 0.30 {
                    bad.push((x, y));
                }
            }
        }
        if bad.is_empty() {
            break;
        }
        let snap = xy.to_vec();
        // Dilate relaxation by 3 cells around each folding cell and apply 5×5 harmonic smoothing.
        let mut mark = vec![false; w * h];
        for &(x, y) in &bad {
            for dy in -3i32..=3 {
                for dx in -3i32..=3 {
                    let nx = (x as i32 + dx).clamp(2, (w - 3) as i32) as usize;
                    let ny = (y as i32 + dy).clamp(2, (h - 3) as i32) as usize;
                    mark[ny * w + nx] = true;
                }
            }
        }
        for y in 2..(h - 2) {
            for x in 2..(w - 2) {
                if !mark[y * w + x] {
                    continue;
                }
                let mut sx = 0.0f32;
                let mut sy = 0.0f32;
                for dy in -2i32..=2 {
                    for dx in -2i32..=2 {
                        let nx = (x as i32 + dx) as usize;
                        let ny = (y as i32 + dy) as usize;
                        let idx = (ny * w + nx) * 2;
                        sx += snap[idx];
                        sy += snap[idx + 1];
                    }
                }
                let idx = (y * w + x) * 2;
                xy[idx] = sx * (1.0 / 25.0);
                xy[idx + 1] = sy * (1.0 / 25.0);
            }
        }
    }
}
