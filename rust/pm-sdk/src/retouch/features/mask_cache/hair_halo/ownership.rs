//! Prevent corrections from crossing a neighbor's hair boundary.
use crate::retouch::dsp::box_blur_gray_2d;

/// Two-pass chamfer distance transform on a small square grid (`g x g`).
fn chamfer_dist_from_mask(mask: &[f32], g: usize, thr: f32) -> Vec<f32> {
    const INF: f32 = 1.0e6;
    const ORTHO: f32 = 1.0;
    const DIAG: f32 = std::f32::consts::SQRT_2;
    let mut dist = vec![INF; g * g];
    for (d, &m) in dist.iter_mut().zip(mask.iter()) {
        if m >= thr {
            *d = 0.0;
        }
    }
    // Forward pass (top-left -> bottom-right)
    for y in 0..g {
        let row = y * g;
        for x in 0..g {
            let mut v = dist[row + x];
            if x > 0 {
                v = v.min(dist[row + x - 1] + ORTHO);
            }
            if y > 0 {
                let prev = (y - 1) * g;
                v = v.min(dist[prev + x] + ORTHO);
                if x > 0 {
                    v = v.min(dist[prev + x - 1] + DIAG);
                }
                if x + 1 < g {
                    v = v.min(dist[prev + x + 1] + DIAG);
                }
            }
            dist[row + x] = v;
        }
    }
    // Backward pass (bottom-right -> top-left)
    for y in (0..g).rev() {
        let row = y * g;
        for x in (0..g).rev() {
            let mut v = dist[row + x];
            if x + 1 < g {
                v = v.min(dist[row + x + 1] + ORTHO);
            }
            if y + 1 < g {
                let next = (y + 1) * g;
                v = v.min(dist[next + x] + ORTHO);
                if x > 0 {
                    v = v.min(dist[next + x - 1] + DIAG);
                }
                if x + 1 < g {
                    v = v.min(dist[next + x + 1] + DIAG);
                }
            }
            dist[row + x] = v;
        }
    }
    dist
}

/// Multi-person Voronoi hair protection: suppresses pixels that are closer to another person's
/// hair mass than to the target slot's own hair so overlapping group portraits never cross-erase.
/// Returns `None` immediately (zero cost) when no other person's hair is present in the ROI.
pub(super) fn voronoi_other_hair_protection(
    self_hair: &[f32],
    other_hair: &[f32],
    edge: usize,
) -> Option<Vec<f32>> {
    if edge < 16 || !other_hair.iter().any(|&v| v > 0.15) {
        return None;
    }
    let g = edge.min(128);
    let mut self_small = vec![0.0f32; g * g];
    let mut other_small = vec![0.0f32; g * g];
    let scale = edge as f32 / g as f32;
    for sy in 0..g {
        let y0 = ((sy as f32) * scale).floor() as usize;
        let y1 = (((sy + 1) as f32) * scale).ceil() as usize;
        let y1 = y1.clamp(y0 + 1, edge);
        for sx in 0..g {
            let x0 = ((sx as f32) * scale).floor() as usize;
            let x1 = (((sx + 1) as f32) * scale).ceil() as usize;
            let x1 = x1.clamp(x0 + 1, edge);
            let mut ms = 0.0f32;
            let mut mo = 0.0f32;
            for y in y0..y1 {
                let row = y * edge;
                for x in x0..x1 {
                    ms = ms.max(self_hair[row + x]);
                    mo = mo.max(other_hair[row + x]);
                }
            }
            self_small[sy * g + sx] = ms;
            other_small[sy * g + sx] = mo;
        }
    }

    let d_self = chamfer_dist_from_mask(&self_small, g, 0.20);
    let d_other = chamfer_dist_from_mask(&other_small, g, 0.20);
    let max_reach = (g as f32 * 0.375).max(8.0);
    let mut prot_small = vec![0.0f32; g * g];
    for i in 0..g * g {
        if d_other[i] < max_reach && d_other[i] <= d_self[i] + 1.5 {
            prot_small[i] = 1.0;
        }
    }
    let prot_blur = box_blur_gray_2d(&prot_small, g, 2);

    if g == edge {
        return Some(prot_blur);
    }
    Some(super::upsample(&prot_blur, g, edge, |value| {
        value.clamp(0.0, 1.0)
    }))
}
