//! Hair part filling. The deployed RGBM endpoint learned a full-strength
//! composite. Restore enclosed partings in its hair input and constrain the
//! output to the selected face's crown before the common preview/export cache.

use super::{Context, Roi};
use crate::masks::hlf::fill_polygon_u8;
use crate::retouch::dsp::{bilinear, box_blur_gray_2d, dilate_blur_2d, smoothstep};
use crate::retouch::guards::{face_landmarks_in_roi, HeadFrame};
use pm_ai::anatomy::lm194;
use pm_ai::body_parser::{FineSemantic, LocalToneSemantic as Sem};
use rayon::prelude::*;
use std::collections::VecDeque;

const SIZE: usize = 256;

// The reference projects this 17-vertex polygon in the native face crop.
// Here the 256² grid belongs to the student's square head crop. Keep the
// projected vertices continuous so reflections use the same pixel centers.
fn crown_mask(points: &[[f32; 2]], edge: usize) -> Vec<f32> {
    let scale = SIZE as f32 / edge as f32;
    let rim: [[f32; 2]; 12] = std::array::from_fn(|i| {
        [0, 1].map(|c| (2. * points[166 + 2 * i][c] - points[142 + 2 * i][c]) * scale)
    });
    let extend = |a: usize, b: usize| [0, 1].map(|c| 2.5 * rim[a][c] - 1.5 * rim[b][c]);
    let mut polygon = Vec::with_capacity(17);
    polygon.push(extend(0, 1));
    polygon.extend([116, 192, 134].map(|i| points[i].map(|v| v * scale)));
    polygon.push(extend(11, 10));
    polygon.extend(rim.into_iter().rev());

    let mut grid = vec![0u8; SIZE * SIZE];
    fill_polygon_u8(&mut grid, SIZE, SIZE, &polygon, 1);
    let mask: Vec<_> = grid.into_iter().map(f32::from).collect();
    dilate_blur_2d(&mask, SIZE, 10, 27)
}

impl Context {
    /// The two-stage reference can warp visible scalp inside the crown.
    /// A raw hair probability can instead fall to zero in the middle of a
    /// large part, leaving a bright island even at full strength. Flood the
    /// exterior at the SDK's full-opacity threshold so an open forehead or
    /// the background is never filled in along with the enclosed scalp.
    pub(super) fn hair_part_support(
        &self,
        roi: Roi,
        rect: [u32; 4],
        edge: usize,
        mut mask: Vec<f32>,
    ) -> Vec<f32> {
        const OPAQUE: f32 = 0.8;
        let Some(points) =
            face_landmarks_in_roi(self, roi, rect, edge).filter(|p| p.len() == lm194::TOTAL)
        else {
            return mask;
        };
        let Some(frame) = HeadFrame::from_landmarks(&points, points[192], points[lm194::CHIN_TIP])
        else {
            return mask;
        };
        let mut outside = vec![false; mask.len()];
        let mut queue = VecDeque::new();
        let mut push = |i: usize, queue: &mut VecDeque<usize>| {
            if mask[i] < OPAQUE && !outside[i] {
                outside[i] = true;
                queue.push_back(i);
            }
        };
        for p in 0..edge {
            for i in [p, (edge - 1) * edge + p, p * edge, (p + 1) * edge - 1] {
                push(i, &mut queue);
            }
        }
        while let Some(i) = queue.pop_front() {
            let (x, y) = (i % edge, i / edge);
            if x > 0 {
                push(i - 1, &mut queue);
            }
            if x + 1 < edge {
                push(i + 1, &mut queue);
            }
            if y > 0 {
                push(i - edge, &mut queue);
            }
            if y + 1 < edge {
                push(i + edge, &mut queue);
            }
        }
        // The support should fade towards the center of a broad gap. Use the
        // same angular window as the 55x55 crown blur rather than flooding
        // an entire bare scalp with the opacity of its perimeter.
        let nearby = box_blur_gray_2d(&mask, edge, 27 * edge / SIZE);
        let top = frame.proj_v(points[lm194::FOREHEAD_TOP]).min(-1.);
        for (i, value) in mask.iter_mut().enumerate() {
            if *value >= OPAQUE || outside[i] {
                continue;
            }
            let depth = frame.proj_v([(i % edge) as f32 + 0.5, (i / edge) as f32 + 0.5]);
            *value += (nearby[i].min(OPAQUE) - *value).max(0.) * smoothstep(0., top, depth);
        }
        mask
    }

    pub(super) fn protect_hair_part(
        &self,
        roi: Roi,
        rect: [u32; 4],
        edge: usize,
        delta: &mut [f32],
    ) {
        let Some(points) =
            face_landmarks_in_roi(self, roi, rect, edge).filter(|p| p.len() == lm194::TOTAL)
        else {
            delta.fill(0.);
            return;
        };
        let Some(frame) = HeadFrame::from_landmarks(&points, points[192], points[lm194::CHIN_TIP])
        else {
            delta.fill(0.);
            return;
        };
        let crown = crown_mask(&points, edge);
        let [l, t, r, b] = rect;
        let sx = f64::from(r - l) / edge as f64;
        let sy = f64::from(b - t) / edge as f64;
        let scale = SIZE as f64 / edge as f64;
        let pixel = |u: f64, v: f64| {
            self.semantic_point(
                f64::from(l + self.origin[0]) + u * sx - 0.5,
                f64::from(t + self.origin[1]) + v * sy - 0.5,
            )
        };
        // On a bowed head the mid-forehead anchor can still be inside
        // solid hair. Follow that coverage up to the glabella, retaining
        // the full part instead of cutting a notch across its lower end.
        let [mx, my] = points[192].map(f64::from);
        let hair = pixel(mx, my).mask(roi.slot, Sem::Hair as usize);
        let bottom =
            frame.proj_v(points[lm194::GLABELLA_CENTER]).max(0.) * smoothstep(0.1, 0.35, hair);
        let forehead = bottom + frame.proj_v(points[lm194::FOREHEAD_TOP]).min(-1.);
        // The input dilation can extend into forehead skin. Restore that
        // margin on the output, without vetoing skin inside an open part.
        let mut skin = vec![0.; edge * edge];
        skin.par_chunks_exact_mut(edge)
            .enumerate()
            .for_each(|(y, row)| {
                for (x, value) in row.iter_mut().enumerate() {
                    let u = x as f32 + 0.5;
                    let v = y as f32 + 0.5;
                    let depth = frame.proj_v([u, v]);
                    if depth >= forehead && depth < bottom + 10. {
                        let at = pixel(u.into(), v.into());
                        *value = at.mask(roi.slot, Sem::FaceSkin as usize)
                            * (1. - at.mask(roi.slot, Sem::Hair as usize));
                    }
                }
            });
        let skin = dilate_blur_2d(&skin, edge, 5, 5);
        delta
            .par_chunks_exact_mut(3 * edge)
            .enumerate()
            .for_each(|(y, row)| {
                let v = y as f64 + 0.5;
                for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                    if rgb == [0.; 3] {
                        continue;
                    }
                    let u = x as f64 + 0.5;
                    // Use the forehead midline and the rotated head axis, not
                    // canvas Y. The part may be classified as skin above the
                    // hairline, so it must remain eligible there.
                    let depth = frame.proj_v([u as f32, v as f32]);
                    if depth >= bottom {
                        rgb.fill(0.);
                        continue;
                    }
                    let at = pixel(u, v);
                    let veto = at
                        .protection(roi.slot)
                        .max(at.others(roi.slot))
                        .max(at.fine_mask(roi.slot, FineSemantic::LeftHand))
                        .max(at.fine_mask(roi.slot, FineSemantic::RightHand))
                        .max(at.fine_mask(roi.slot, FineSemantic::EyeGlasses))
                        .max(at.mask(roi.slot, Sem::Clothes as usize));
                    let weight = bilinear(u * scale - 0.5, v * scale - 0.5, SIZE, SIZE, |a, b| {
                        crown[b * SIZE + a]
                    });
                    let transition = smoothstep(forehead, bottom, depth);
                    let keep = weight
                        * (1. - transition)
                        * (1. - smoothstep(0.1, 0.35, skin[y * edge + x]))
                        * (1. - (veto * 1.4).min(1.));
                    for c in rgb {
                        *c *= keep;
                    }
                }
            });
    }
}
