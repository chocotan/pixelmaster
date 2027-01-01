//! Eye coverage and eyewear overlap, in canonical 768-grid units.
use super::{EyeSymSemanticStats, SemanticWarpGuard};
use crate::anatomy::{lm106, lm194};
use crate::Face;

/// Half-face 15-vertex eye-mask split polygons on 194-point facial landmarks.
const LM194_LEFT_HALF_FACE: [usize; 15] =
    [163, 1, 2, 3, 4, 190, 54, 55, 56, 57, 58, 64, 115, 165, 166];
const LM194_RIGHT_HALF_FACE: [usize; 15] = [
    143, 10, 11, 12, 13, 190, 54, 55, 56, 57, 58, 71, 135, 189, 188,
];
const GLASSES_OVERLAP_THRESH: f32 = 0.001;

const HALF_ROI_CANONICAL_PX: f32 = 175.0;

fn canonical_scale(chin: [f32; 2], bridge: [f32; 2]) -> Option<f32> {
    const CANONICAL_EDGE_PX: f32 = 768.0;
    const CHIN_BRIDGE_FRACTION: f32 = 12.0 / 19.0;
    let distance = (chin[0] - bridge[0]).hypot(chin[1] - bridge[1]);
    if !distance.is_finite() || distance < 1.0 {
        return None;
    }
    Some(CHIN_BRIDGE_FRACTION * (CANONICAL_EDGE_PX / distance))
}

/// Compatibility eyes share one axis and radius in source pixels. The
/// sign at each pupil selects its half of the shared disk integration.
struct EyePair {
    radius_src: f32,
    midpoint: [f32; 2],
    axis: [f32; 2],
    source_size: [f32; 2],
}

impl SemanticWarpGuard {
    /// Compute canonical 768x768 left/right eye semantic coverage sums (for wink/occlusion/FP gating)
    /// and per-eye eyewear ROI overlap for one face.
    pub(in crate::warp) fn eye_symmetry_stats(
        &self,
        face: &Face,
        sw: f32,
        sh: f32,
    ) -> Option<EyeSymSemanticStats> {
        if sw < 2.0 || sh < 2.0 || self.w == 0 || self.h == 0 {
            return None;
        }
        let fscale_x = self.w as f32 / sw;
        let fscale_y = self.h as f32 / sh;
        let cell_src_area = (sw / self.w as f32) * (sh / self.h as f32);

        let lm194 = face
            .landmarks_194
            .as_deref()
            .filter(|pts| pts.len() == lm194::TOTAL && pts.iter().flatten().all(|v| v.is_finite()));

        let (s768, sum_l_raw, sum_r_raw, eye_l_c, eye_r_c) = if let Some(p194) = lm194 {
            let s768 = canonical_scale(p194[lm194::CHIN_TIP], p194[lm194::NOSE_BRIDGE_TOP])?;
            let poly_l: [[f32; 2]; 15] = std::array::from_fn(|i| {
                let p = p194[LM194_LEFT_HALF_FACE[i]];
                [(p[0] + 0.5) * fscale_x - 0.5, (p[1] + 0.5) * fscale_y - 0.5]
            });
            let poly_r: [[f32; 2]; 15] = std::array::from_fn(|i| {
                let p = p194[LM194_RIGHT_HALF_FACE[i]];
                [(p[0] + 0.5) * fscale_x - 0.5, (p[1] + 0.5) * fscale_y - 0.5]
            });
            let sum_l = self.integrate_poly(&self.shapes().eyes_raw, &poly_l);
            let sum_r = self.integrate_poly(&self.shapes().eyes_raw, &poly_r);
            (
                s768,
                sum_l,
                sum_r,
                p194[lm194::LEFT_EYE_ANCHOR],
                p194[lm194::RIGHT_EYE_ANCHOR],
            )
        } else {
            if face.landmarks.len() != lm106::COUNT {
                return None;
            }
            let lm = &face.landmarks;

            let s768 = canonical_scale(lm[lm106::CHIN_TIP], lm[lm106::NOSE_BRIDGE_TOP])?;
            let le = lm[lm106::LEFT_EYE_PUPIL];
            let re = lm[lm106::RIGHT_EYE_PUPIL];
            let iod = (re[0] - le[0]).hypot(re[1] - le[1]).max(2.0);
            let ex = [(re[0] - le[0]) / iod, (re[1] - le[1]) / iod];
            let mid = [0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1])];
            let pair = EyePair {
                radius_src: 0.48 * iod,
                midpoint: mid,
                axis: ex,
                source_size: [sw, sh],
            };
            let sum_l = self.integrate_eye_disk(&pair, le, -1.0);
            let sum_r = self.integrate_eye_disk(&pair, re, 1.0);
            (s768, sum_l, sum_r, le, re)
        };

        let scale_to_768 = 255.0 * cell_src_area * s768 * s768;
        let sum_l_768 = sum_l_raw * scale_to_768;
        let sum_r_768 = sum_r_raw * scale_to_768;

        let has_eyewear = self
            .eyewear
            .eye_glasses_lock
            .as_ref()
            .map_or(self.eyewear.has_glasses, |m| !m.is_empty());
        let glass_overlap = if has_eyewear {
            let half_roi_src = HALF_ROI_CANONICAL_PX / s768;
            let cov_l = self.roi_glasses_fraction(eye_l_c, half_roi_src, fscale_x, fscale_y);
            let cov_r = self.roi_glasses_fraction(eye_r_c, half_roi_src, fscale_x, fscale_y);
            cov_l.max(cov_r) > GLASSES_OVERLAP_THRESH
        } else {
            false
        };

        Some(EyeSymSemanticStats {
            sum_l_768,
            sum_r_768,
            glass_overlap,
        })
    }

    fn integrate_poly(&self, buf: &[f32], poly: &[[f32; 2]]) -> f32 {
        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for &[px, py] in poly {
            min_x = min_x.min(px);
            max_x = max_x.max(px);
            min_y = min_y.min(py);
            max_y = max_y.max(py);
        }
        let x0 = (min_x.floor() as isize).clamp(0, self.w as isize - 1) as usize;
        let x1 = (max_x.ceil() as isize).clamp(0, self.w as isize - 1) as usize;
        let y0 = (min_y.floor() as isize).clamp(0, self.h as isize - 1) as usize;
        let y1 = (max_y.ceil() as isize).clamp(0, self.h as isize - 1) as usize;
        let mut acc = 0.0f64;
        for y in y0..=y1 {
            let fy = y as f32;
            let row = y * self.w;
            for x in x0..=x1 {
                if point_in_poly(x as f32, fy, poly) {
                    acc += buf[row + x] as f64;
                }
            }
        }
        acc as f32
    }

    fn integrate_eye_disk(&self, pair: &EyePair, center: [f32; 2], side_sign: f32) -> f32 {
        let EyePair {
            radius_src: rad_src,
            midpoint: mid,
            axis: ex,
            source_size: [sw, sh],
        } = *pair;
        let buf = &self.shapes().eyes_raw;
        let fscale_x = self.w as f32 / sw;
        let fscale_y = self.h as f32 / sh;
        let x0 = (((center[0] - rad_src) * fscale_x).floor() as isize).clamp(0, self.w as isize - 1)
            as usize;
        let x1 = (((center[0] + rad_src) * fscale_x).ceil() as isize).clamp(0, self.w as isize - 1)
            as usize;
        let y0 = (((center[1] - rad_src) * fscale_y).floor() as isize).clamp(0, self.h as isize - 1)
            as usize;
        let y1 = (((center[1] + rad_src) * fscale_y).ceil() as isize).clamp(0, self.h as isize - 1)
            as usize;
        let r2 = rad_src * rad_src;
        let step_x = sw / self.w as f32;
        let step_y = sh / self.h as f32;
        let mut acc = 0.0f64;
        for y in y0..=y1 {
            let sy = (y as f32 + 0.5) * step_y - 0.5;
            let dy = sy - center[1];
            let row = y * self.w;
            for x in x0..=x1 {
                let sx = (x as f32 + 0.5) * step_x - 0.5;
                let dx = sx - center[0];
                if dx * dx + dy * dy <= r2 {
                    let proj = (sx - mid[0]) * ex[0] + (sy - mid[1]) * ex[1];
                    if proj * side_sign >= 0.0 {
                        acc += buf[row + x] as f64;
                    }
                }
            }
        }
        acc as f32
    }

    fn roi_glasses_fraction(
        &self,
        center_src: [f32; 2],
        half_roi_src: f32,
        fscale_x: f32,
        fscale_y: f32,
    ) -> f32 {
        let x0 = (((center_src[0] - half_roi_src) * fscale_x).floor() as isize)
            .clamp(0, self.w as isize - 1) as usize;
        let x1 = (((center_src[0] + half_roi_src) * fscale_x).ceil() as isize)
            .clamp(0, self.w as isize - 1) as usize;
        let y0 = (((center_src[1] - half_roi_src) * fscale_y).floor() as isize)
            .clamp(0, self.h as isize - 1) as usize;
        let y1 = (((center_src[1] + half_roi_src) * fscale_y).ceil() as isize)
            .clamp(0, self.h as isize - 1) as usize;
        if x1 < x0 || y1 < y0 {
            return 0.0;
        }
        let mut hits = 0usize;
        let mut total = 0usize;
        for y in y0..=y1 {
            let row = y * self.w;
            for x in x0..=x1 {
                total += 1;
                if self.eyewear.glasses_bin[row + x] > 0.5 {
                    hits += 1;
                }
            }
        }
        hits as f32 / total.max(1) as f32
    }
}

#[inline]
fn point_in_poly(px: f32, py: f32, poly: &[[f32; 2]]) -> bool {
    let n = poly.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let [xi, yi] = poly[i];
        let [xj, yj] = poly[j];
        let crosses = (yi > py) != (yj > py);
        if crosses {
            let denom = yj - yi;
            if denom.abs() > 1e-8 && px < (xj - xi) * (py - yi) / denom + xi {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}
