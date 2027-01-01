//! Head / hand protection mask for the AI body-reshape displacement lattice.
//!
//! Raw head and hand regions are dilated with a disk kernel wide enough (`>= 2.4 * sigma`) that
//! the subsequent sigma-5 Gaussian feather reaches `>= 0.98` across thin fingers and convex mask
//! boundaries while remaining smooth outside; per-person flow is multiplied by `1 - mask`.
//! Region sources, all already part of `PhotoAnalysis` (no extra model):
//! - face: `AllFace` plane of the local tone bank,
//! - hair: `Hair` plane, only above the shoulder line of the person whose head it belongs to
//!   (long hair that falls below the shoulders keeps following the torso),
//! - head circle: pose face keypoints, never below the shoulder line,
//! - hands: classes 5/6 of each person's independent `body_shaping_local_v1` mask, with a
//!   wrist-circle fallback when that mask is unavailable.

use super::body_field::gaussian_blur;
use crate::analyzer::PhotoAnalysis;
use crate::body_parser::LocalToneSemantic;
use crate::pose::PoseInstance;

const KEYPOINT_CONFIDENCE: f32 = 0.3;
const DILATE_KERNEL_1024: f32 = 19.0;
const BLUR_SIGMA_1024: f32 = 4.0;
/// Both AI stages process the same silhouette. Keep the transition local to the
/// canonical sampling lattice so a nearby line does not travel with the torso.
pub(super) const SILHOUETTE_RADIUS: usize = 2;
const SILHOUETTE_SIGMA: f32 = 1.3;

/// Head placement of one pose in source pixels.
struct HeadFrame {
    cx: f32,
    cy: f32,
    radius: f32,
    /// Mean shoulder y when both shoulders are confident.
    shoulder_y: Option<f32>,
}

impl HeadFrame {
    fn from_pose(pose: &PoseInstance, long_edge: f32) -> Option<Self> {
        let confident = |i: usize| (pose.keypoints[i][2] > KEYPOINT_CONFIDENCE).then(|| pose.keypoints[i]);
        let head: Vec<_> = (0..5).filter_map(confident).collect();
        if head.is_empty() {
            return None;
        }
        let n = head.len() as f32;
        let (cx, cy) = (head.iter().map(|k| k[0]).sum::<f32>() / n, head.iter().map(|k| k[1]).sum::<f32>() / n);
        let min_radius = long_edge * 0.0156;
        let (radius, shoulder_y) = match (confident(5), confident(6)) {
            (Some(l), Some(r)) => {
                let width = (l[0] - r[0]).hypot(l[1] - r[1]);
                let y = 0.5 * (l[1] + r[1]);
                let radius = (0.45 * width).max((y - cy).abs() * 0.72).min(long_edge * 0.22).max(min_radius);
                (radius, Some(y))
            }
            _ => {
                let extent = |axis: usize| {
                    let (lo, hi) = head.iter().fold((f32::MAX, f32::MIN), |(lo, hi), k| (lo.min(k[axis]), hi.max(k[axis])));
                    hi - lo
                };
                ((extent(0).max(extent(1)) * 1.4).max(min_radius), None)
            }
        };
        Some(Self { cx, cy, radius, shoulder_y })
    }

    /// Lowest y that still belongs to the head (hair below it follows the body).
    fn head_limit(&self) -> f32 {
        self.shoulder_y.map_or(self.cy + 1.3 * self.radius, |y| y - 0.1 * self.radius)
    }

    fn hair_window(&self, x: f32, y: f32) -> bool {
        (x - self.cx).abs() <= 1.8 * self.radius && y <= self.head_limit()
    }

    fn circle(&self, x: f32, y: f32) -> bool {
        let inside = (x - self.cx).hypot(y - self.cy) <= 1.05 * self.radius;
        inside && self.shoulder_y.is_none_or(|limit| y <= limit)
    }
}

/// Wrist-centred circle used when a person has no local hand mask.
fn wrist_circles(pose: &PoseInstance, long_edge: f32) -> Vec<(f32, f32, f32)> {
    let k = &pose.keypoints;
    let shoulder_width = (k[5][2] > KEYPOINT_CONFIDENCE && k[6][2] > KEYPOINT_CONFIDENCE)
        .then(|| (k[5][0] - k[6][0]).hypot(k[5][1] - k[6][1]));
    let radius = shoulder_width.map_or(long_edge * 0.03, |w| (0.15 * w).clamp(long_edge * 0.01, long_edge * 0.05));
    [(9usize, 7usize), (10, 8)]
        .into_iter()
        .filter(|&(wrist, _)| k[wrist][2] > KEYPOINT_CONFIDENCE)
        .map(|(wrist, elbow)| {
            let (mut x, mut y) = (k[wrist][0], k[wrist][1]);
            if k[elbow][2] > KEYPOINT_CONFIDENCE {
                // a palm sits slightly past the wrist along the forearm
                x += 0.18 * (x - k[elbow][0]);
                y += 0.18 * (y - k[elbow][1]);
            }
            (x, y, radius)
        })
        .collect()
}

/// Keep the anatomical lock separate so that expanding silhouettes can pull
/// foreground into a transition pixel without unlocking a face or a hand.
pub(super) struct BodyProtection {
    pub(super) head_hand: Vec<f32>,
    pub(super) with_background: Option<Vec<f32>>,
}

impl BodyProtection {
    pub(super) fn guard(&self) -> &[f32] {
        self.with_background.as_deref().unwrap_or(&self.head_hand)
    }
}

/// Soft protection mask on the `lw x lh` lattice (`1` = protected). `None` without any pose.
pub(super) fn build_protection(
    analysis: &PhotoAnalysis,
    lw: usize,
    lh: usize,
    bg_protect: bool,
) -> Option<BodyProtection> {
    let poses = &analysis.context.poses;
    if poses.is_empty() {
        return None;
    }
    let (sw, sh) = (analysis.source_width as f32, analysis.source_height as f32);
    let long_edge = sw.max(sh);
    let heads: Vec<Option<HeadFrame>> = poses.iter().map(|pose| HeadFrame::from_pose(pose, long_edge)).collect();
    let to_source = |i: usize, j: usize| ((i as f32 + 0.5) * sw / lw as f32 - 0.5, (j as f32 + 0.5) * sh / lh as f32 - 0.5);

    let bank = analysis.bank();
    let active_heads: Vec<&HeadFrame> = heads.iter().flatten().collect();

    let mut raw = vec![false; lw * lh];
    for j in 0..lh {
        for i in 0..lw {
            let (x, y) = to_source(i, j);
            let protected = if let Some(bank) = bank {
                // When semantic parsing is present, protect exact face and above-shoulder hair
                // across all semantic slots rather than stamping a coarse keypoint circle across
                // upper torso/chest pixels, so multi-person / >4-person hair boundaries stay locked.
                let pw = analysis.proxy_width as usize;
                let ph = analysis.proxy_height as usize;
                let px = (((i as f32 + 0.5) * pw as f32 / lw as f32) as usize).min(pw - 1);
                let py = (((j as f32 + 0.5) * ph as f32 / lh as f32) as usize).min(ph - 1);
                let cell = py * pw + px;
                let mut any_face = false;
                let mut any_hair = false;
                for slot in 0..bank.slots() {
                    let values = bank.slot(cell, slot);
                    if values[LocalToneSemantic::AllFace as usize] >= 128 {
                        any_face = true;
                        break;
                    }
                    if values[LocalToneSemantic::Hair as usize] >= 128 {
                        any_hair = true;
                    }
                }
                any_face || (any_hair && active_heads.iter().any(|h| h.hair_window(x, y)))
            } else {
                heads
                    .iter()
                    .enumerate()
                    .filter(|&(idx, _)| {
                        poses.len() == 1
                            || poses[idx].face_index.is_some()
                            || poses[idx].score >= 0.5
                    })
                    .filter_map(|(_, head)| head.as_ref())
                    .any(|head| head.circle(x, y))
            };
            raw[j * lw + i] = protected;
        }
    }
    for (index, pose) in poses.iter().enumerate() {
        let mask = analysis.body_shaping_materials.get(index).and_then(|m| m.local_mask.as_ref());
        match mask {
            Some(mask) => {
                for j in 0..lh {
                    for i in 0..lw {
                        let (x, y) = to_source(i, j);
                        if mask.is_protected_at_source(x, y).unwrap_or(false) {
                            raw[j * lw + i] = true;
                        }
                    }
                }
            }
            None => {
                for (cx, cy, r) in wrist_circles(pose, long_edge) {
                    for j in 0..lh {
                        for i in 0..lw {
                            let (x, y) = to_source(i, j);
                            if (x - cx).hypot(y - cy) <= r {
                                raw[j * lw + i] = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // 11x11 ellipse dilation and 81x81 sigma-5 blur, both defined in 1024-px space.
    let scale = lw.max(lh) as f32 / 1024.0;
    let kernel = ((DILATE_KERNEL_1024 * scale).round() as usize).max(3) | 1;
    let dilated = dilate_disk(&raw, lw, lh, (kernel - 1) / 2);
    let mut soft: Vec<f32> = dilated.iter().map(|&on| f32::from(u8::from(on))).collect();
    gaussian_blur(&mut soft, lw, lh, 1, BLUR_SIGMA_1024 * scale);
    soft.iter_mut().for_each(|v| *v = v.clamp(0.0, 1.0));
    let mut with_background = None;
    if bg_protect {
        if let Some(bank) = bank {
            let pw = analysis.proxy_width as usize;
            let ph = analysis.proxy_height as usize;
            let slots = bank.slots();
            if pw > 0 && ph > 0 && slots > 0 {
                let mut fg_union = vec![false; lw * lh];
                let mut any_fg = false;
                for j in 0..lh {
                    let py = (((j as f32 + 0.5) * ph as f32 / lh as f32) as usize).min(ph - 1);
                    for i in 0..lw {
                        let px = (((i as f32 + 0.5) * pw as f32 / lw as f32) as usize).min(pw - 1);
                        let cell = py * pw + px;
                        let is_fg = (0..slots).any(|slot| {
                            let v = bank.slot(cell, slot);
                            v[LocalToneSemantic::WholePerson as usize] >= 64
                                || v[LocalToneSemantic::AllFace as usize] >= 64
                        });
                        if is_fg {
                            fg_union[j * lw + i] = true;
                            any_fg = true;
                        }
                    }
                }
                if any_fg {
                    let fg_dilated = dilate_disk(&fg_union, lw, lh, SILHOUETTE_RADIUS);
                    let mut fg_soft: Vec<f32> =
                        fg_dilated.iter().map(|&on| f32::from(u8::from(on))).collect();
                    gaussian_blur(&mut fg_soft, lw, lh, 1, SILHOUETTE_SIGMA);
                    for (fg, &lock) in fg_soft.iter_mut().zip(&soft) {
                        *fg = lock.max(1.0 - fg.clamp(0.0, 1.0));
                    }
                    with_background = Some(fg_soft);
                }
            }
        }
    }
    Some(BodyProtection { head_hand: soft, with_background })
}

/// Binary dilation with a disk of `radius` cells (a `MORPH_ELLIPSE` with equal axes).
fn dilate_disk(src: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let r = radius as i64;
    let half_widths: Vec<i64> = (-r..=r).map(|dy| (((r * r - dy * dy) as f32).sqrt() + 0.5) as i64).collect();
    for y in 0..h {
        for x in 0..w {
            if !src[y * w + x] {
                continue;
            }
            for (k, dy) in (-r..=r).enumerate() {
                let yy = y as i64 + dy;
                if yy < 0 || yy >= h as i64 {
                    continue;
                }
                let (x0, x1) = ((x as i64 - half_widths[k]).max(0), (x as i64 + half_widths[k]).min(w as i64 - 1));
                out[yy as usize * w + x0 as usize..=yy as usize * w + x1 as usize].fill(true);
            }
        }
    }
    out
}
