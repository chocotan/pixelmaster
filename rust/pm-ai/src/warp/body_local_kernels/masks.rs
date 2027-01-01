//! Cached soft anatomical & foreground protection masks for analytic local body warps.
//!
//! Built once per `(PhotoAnalysis, bg_protect)` on a compact canonical lattice (`<= 384px`
//! long edge) so every local body warp shares smooth, fold-free protection for faces, hands,
//! arms, and background straight lines without injecting hard-pinned Delaunay vertices.

mod boundary;

use std::sync::{Arc, Mutex, OnceLock};

use pm_cache::SmallLru;

use super::super::dense::warp_analysis_identity;
use super::super::neck_anchors::resolve_valid_lm194;
use crate::anatomy::lm194;
use crate::analyzer::PhotoAnalysis;
use crate::body_parser::LocalToneSemantic;

const MASK_MAX_EDGE: u32 = 384;
const MASK_CACHE_CAPACITY: usize = 6;

/// Controls how much space the inverse solver may use outside a silhouette.
/// Actual background reconstruction is decided separately by the moving stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ForegroundBand {
    None,
    Tight,
    Wide,
}

impl ForegroundBand {
    pub(super) fn for_direction(inward: bool) -> Self {
        if inward { Self::Tight } else { Self::Wide }
    }
}

/// The arm may be the target, an adjacent moving surface (e.g. clothing),
/// or a separate limb crossing a waist correction. The same weight is used
/// by the integration step estimator and the final inverse sampler.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LimbProtection {
    Hands,
    ArmsAndHands,
    StationaryArms,
}

impl LimbProtection {
    #[inline]
    pub(super) fn keep(self, coverage: f32) -> f32 {
        match self {
            Self::Hands => 1. - 0.92 * coverage,
            Self::ArmsAndHands => 1. - 0.90 * coverage,
            Self::StationaryArms => {
                let t = ((coverage - 0.02) / 0.32).clamp(0., 1.);
                1. - t * t * (3. - 2. * t)
            }
        }
    }
}

/// Soft `[0, 1]` protection masks on a compact lattice (`1.0` = fully protected / foreground).
pub(crate) struct BodyProtectMasks {
    boundary: boundary::Boundary,
    sw: f32,
    sh: f32,
    w: usize,
    h: usize,
    has_face: bool,
    has_hand: bool,
    has_arm_hand: bool,
    has_fg: bool,
    /// `1.0` over face/jawline cores, `0.0` outside.
    face: Vec<f32>,
    /// `1.0` over detected hands (local classes 5 & 6), `0.0` outside.
    hand: Vec<f32>,
    /// `1.0` over detected arms/hands (local classes 1..=6), `0.0` outside.
    arm_hand: Vec<f32>,
    /// Tight foreground keep mask (`1.0` inside person + narrow halo, `0.0` in background) for slimming.
    fg_slim: Vec<f32>,
    /// Slightly wider foreground keep mask for outward expansion & torso lengthening.
    fg_expand: Vec<f32>,
    /// Per-slot soft person masks (populated only when `bank.slots() > 1`) for multi-person isolation.
    slot_person: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MaskCacheKey {
    analysis_id: [u64; 2],
    sw: u32,
    sh: u32,
    bg_protect: bool,
}

impl BodyProtectMasks {
    pub(crate) fn cached(analysis: &PhotoAnalysis, bg_protect: bool) -> Arc<Self> {
        let key = MaskCacheKey {
            analysis_id: warp_analysis_identity(analysis),
            sw: analysis.source_width,
            sh: analysis.source_height,
            bg_protect,
        };
        static CACHE: OnceLock<Mutex<SmallLru<MaskCacheKey, Arc<BodyProtectMasks>>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(SmallLru::new(MASK_CACHE_CAPACITY)));
        SmallLru::get_or_insert_with(cache, key, || Arc::new(Self::build(analysis, bg_protect)))
    }

    fn build(analysis: &PhotoAnalysis, bg_protect: bool) -> Self {
        let sw = analysis.source_width.max(1) as f32;
        let sh = analysis.source_height.max(1) as f32;
        let scale = (MASK_MAX_EDGE as f32 / sw.max(sh)).min(1.0);
        let w = ((sw * scale).round() as usize).max(2);
        let h = ((sh * scale).round() as usize).max(2);
        let len = w * h;

        let mut face_bin = vec![false; len];
        let mut hand_bin = vec![false; len];
        let mut arm_hand_bin = vec![false; len];
        let mut fg_bin = vec![false; len];

        let sx_to_grid = w as f32 / sw;
        let sy_to_grid = h as f32 / sh;

        // 1. Face outer contours from 194-pt landmarks.
        let mut face_f32 = vec![0.0f32; len];
        for face in &analysis.context.faces {
            if let Some(lm) = resolve_valid_lm194(face, sw, sh) {
                let poly: Vec<[f32; 2]> = lm[lm194::OUTER_CONTOUR]
                    .iter()
                    .map(|p| [(p[0] + 0.5) * sx_to_grid - 0.5, (p[1] + 0.5) * sy_to_grid - 0.5])
                    .collect();
                rasterize_polygon(&mut face_f32, w, h, &poly);
            }
        }
        for (dst, &v) in face_bin.iter_mut().zip(&face_f32) {
            if v > 0.5 {
                *dst = true;
            }
        }

        // 2. Semantic bank (`AllFace` fallback + `WholePerson` foreground union + per-slot masks).
        let mut any_fg = false;
        let mut slot_bins: Vec<Vec<bool>> = Vec::new();
        if let Some(bank) = analysis.bank() {
            let pw = analysis.proxy_width as usize;
            let ph = analysis.proxy_height as usize;
            let slots = bank.slots();
            if pw > 0 && ph > 0 && slots > 0 {
                if slots > 1 {
                    slot_bins = vec![vec![false; len]; slots];
                }
                for y in 0..h {
                    let py = (((y as f32 + 0.5) * ph as f32 / h as f32) as usize).min(ph - 1);
                    for x in 0..w {
                        let px = (((x as f32 + 0.5) * pw as f32 / w as f32) as usize).min(pw - 1);
                        let cell = py * pw + px;
                        let idx = y * w + x;
                        for slot in 0..slots {
                            let vals = bank.slot(cell, slot);
                            if vals[LocalToneSemantic::AllFace as usize] >= 128 {
                                face_bin[idx] = true;
                            }
                            if vals[LocalToneSemantic::WholePerson as usize] >= 96
                                || vals[LocalToneSemantic::AllFace as usize] >= 96
                            {
                                fg_bin[idx] = true;
                                any_fg = true;
                                if slots > 1 {
                                    slot_bins[slot][idx] = true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Per-pose local masks for hands (classes 5 & 6) and arms (classes 1..=4).
        let mut any_hand = false;
        let mut any_arm_hand = false;
        for m in &analysis.body_shaping_materials {
            let Some(mask) = m.local_mask.as_ref() else {
                continue;
            };
            if mask.validate().is_err() {
                continue;
            }
            let x0 = ((mask.roi_origin[0] * sx_to_grid).floor() as isize).clamp(0, w as isize - 1)
                as usize;
            let y0 = ((mask.roi_origin[1] * sy_to_grid).floor() as isize).clamp(0, h as isize - 1)
                as usize;
            let x1 = (((mask.roi_origin[0] + mask.source_from_mask[0] * mask.width as f32)
                * sx_to_grid)
                .ceil() as isize)
                .clamp(x0 as isize, w as isize - 1) as usize;
            let y1 = (((mask.roi_origin[1] + mask.source_from_mask[1] * mask.height as f32)
                * sy_to_grid)
                .ceil() as isize)
                .clamp(y0 as isize, h as isize - 1) as usize;
            for y in y0..=y1 {
                let src_y = (y as f32 + 0.5) * sh / h as f32 - 0.5;
                for x in x0..=x1 {
                    let src_x = (x as f32 + 0.5) * sw / w as f32 - 0.5;
                    if let Ok(Some(cls)) = mask.sample_source_class(src_x, src_y) {
                        if matches!(cls, 5 | 6) {
                            hand_bin[y * w + x] = true;
                            arm_hand_bin[y * w + x] = true;
                            any_hand = true;
                            any_arm_hand = true;
                        } else if matches!(cls, 1..=4) {
                            arm_hand_bin[y * w + x] = true;
                            any_arm_hand = true;
                        }
                    }
                }
            }
        }

        let unit_s = (w.min(h) as f32 / 384.0).max(0.5);
        let has_face = face_bin.iter().any(|&v| v);

        let face = if has_face {
            soften_binary(&face_bin, w, h, (3.0 * unit_s).round() as usize, 3.5 * unit_s)
        } else {
            vec![0.0; len]
        };
        let hand = if any_hand {
            soften_binary(&hand_bin, w, h, (3.0 * unit_s).round() as usize, 4.0 * unit_s)
        } else {
            vec![0.0; len]
        };
        let arm_hand = if any_arm_hand {
            soften_binary(&arm_hand_bin, w, h, (2.0 * unit_s).round() as usize, 3.0 * unit_s)
        } else {
            vec![0.0; len]
        };

        let has_fg = bg_protect && any_fg;
        let (fg_slim, fg_expand) = if has_fg {
            // Tight halo for inward slimming keeps adjacent background lines straight;
            // slightly wider halo for outward expansion lets contours expand cleanly without
            // disturbing far/mid background lines.
            let slim = soften_binary(
                &fg_bin,
                w,
                h,
                (3.0 * unit_s).round().clamp(2.0, 6.0) as usize,
                2.5 * unit_s,
            );
            let expand = soften_binary(
                &fg_bin,
                w,
                h,
                (7.0 * unit_s).round().clamp(4.0, 12.0) as usize,
                4.2 * unit_s,
            );
            (slim, expand)
        } else {
            (vec![1.0; len], vec![1.0; len])
        };

        let slot_person: Vec<Vec<f32>> = if slot_bins.len() > 1 {
            let dil = (2.0 * unit_s).round().clamp(1.0, 4.0) as usize;
            let sig = 2.5 * unit_s;
            slot_bins
                .iter()
                .map(|bin| {
                    if bin.iter().any(|&v| v) {
                        soften_binary(bin, w, h, dil, sig)
                    } else {
                        vec![0.0; len]
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        Self {
            boundary: boundary::Boundary::build(analysis, &fg_bin, &hand_bin, w, h, has_fg),
            sw,
            sh,
            w,
            h,
            has_face,
            has_hand: any_hand,
            has_arm_hand: any_arm_hand,
            has_fg,
            face,
            hand,
            arm_hand,
            fg_slim,
            fg_expand,
            slot_person,
        }
    }

    #[inline]
    pub(crate) fn bg_protect_enabled(&self) -> bool {
        self.has_fg
    }

    #[inline]
    pub(crate) fn face_at(&self, px: f32, py: f32) -> f32 {
        if !self.has_face {
            return 0.0;
        }
        self.sample(&self.face, px, py)
    }

    #[inline]
    pub(crate) fn hand_at(&self, px: f32, py: f32) -> f32 {
        if !self.has_hand {
            return 0.0;
        }
        self.sample(&self.hand, px, py)
    }

    #[inline]
    pub(crate) fn arm_hand_at(&self, px: f32, py: f32) -> f32 {
        if !self.has_arm_hand {
            return 0.0;
        }
        self.sample(&self.arm_hand, px, py)
    }

    #[inline]
    fn foreground_plane(&self, band: ForegroundBand) -> Option<&[f32]> {
        if !self.has_fg {
            return None;
        }
        match band {
            ForegroundBand::None => None,
            ForegroundBand::Tight => Some(&self.fg_slim),
            ForegroundBand::Wide => Some(&self.fg_expand),
        }
    }

    #[inline]
    pub(super) fn foreground_keep(&self, band: ForegroundBand, px: f32, py: f32) -> f32 {
        self.foreground_plane(band).map_or(1.0, |plane| self.sample(plane, px, py))
    }

    #[inline]
    pub(crate) fn has_multi_slots(&self) -> bool {
        self.slot_person.len() > 1
    }

    /// A neighboring sleeve can fit between the contour probes. Limit the
    /// whole cosine disk before evaluation, allowing a cell diagonal for
    /// interpolation, so it tapers smoothly to zero before the other person.
    pub(crate) fn limit_radius_to_owner(&self, owner: usize, center: [f32; 2], radius: f32) -> f32 {
        if !self.has_multi_slots() || owner >= self.slot_person.len() {
            return radius;
        }
        let others = self
            .slot_person
            .iter()
            .enumerate()
            .filter_map(|(slot, person)| (slot != owner).then_some(person.as_slice()));
        self.limit_radius_to_masks(center, radius, others, 0.5)
    }

    fn limit_radius_to_masks<'a>(
        &self,
        [x, y]: [f32; 2],
        radius: f32,
        masks: impl Iterator<Item = &'a [f32]>,
        threshold: f32,
    ) -> f32 {
        let sx = self.sw / self.w as f32;
        let sy = self.sh / self.h as f32;
        let margin = sx.hypot(sy);
        let reach = radius + margin;
        let (x0, y0, x1, y1) = self.grid_range([x - reach, y - reach, x + reach, y + reach]);
        let mut nearest_sq = reach * reach;
        for mask in masks {
            for iy in y0..=y1 {
                let dy = (iy as f32 + 0.5) * sy - 0.5 - y;
                for ix in x0..=x1 {
                    if mask[iy * self.w + ix] >= threshold {
                        let dx = (ix as f32 + 0.5) * sx - 0.5 - x;
                        nearest_sq = nearest_sq.min(dx * dx + dy * dy);
                    }
                }
            }
        }
        (nearest_sq.sqrt() - margin).clamp(0.0, radius)
    }

    /// Soft `[0, 1]` weight indicating a pixel belongs to another person's slot (not `owner_slot`).
    #[inline]
    pub(crate) fn other_slot_person_at(&self, owner_slot: usize, px: f32, py: f32) -> f32 {
        if self.slot_person.len() <= 1 || owner_slot >= self.slot_person.len() {
            return 0.0;
        }
        let own = self.sample(&self.slot_person[owner_slot], px, py);
        if own >= 0.999 {
            return 0.0;
        }
        let mut other = 0.0_f32;
        for (s, buf) in self.slot_person.iter().enumerate() {
            if s != owner_slot {
                other = other.max(self.sample(buf, px, py));
            }
        }
        (other * (1.0 - own)).clamp(0.0, 1.0)
    }

    pub(crate) fn max_grad_other_slot_in(&self, owner_slot: usize, bounds: [f32; 4]) -> f32 {
        if self.slot_person.len() <= 1 || owner_slot >= self.slot_person.len() {
            return 0.0;
        }
        let mut g = self.max_grad_in_bounds(&self.slot_person[owner_slot], bounds);
        for (s, buf) in self.slot_person.iter().enumerate() {
            if s != owner_slot {
                g = g.max(self.max_grad_in_bounds(buf, bounds));
            }
        }
        g
    }

    pub(crate) fn has_hand_in_bounds(&self, bounds: [f32; 4]) -> bool {
        if !self.has_hand {
            return false;
        }
        let (x0, y0, x1, y1) = self.grid_range(bounds);
        for y in y0..=y1 {
            let row = y * self.w;
            for x in x0..=x1 {
                if self.hand[row + x] > 1e-4 {
                    return true;
                }
            }
        }
        false
    }

    pub(crate) fn max_grad_hand_in(&self, bounds: [f32; 4]) -> f32 {
        if !self.has_hand {
            return 0.0;
        }
        self.max_grad_in_bounds(&self.hand, bounds)
    }

    pub(crate) fn max_grad_fg_slim_in(&self, bounds: [f32; 4]) -> f32 {
        if !self.has_fg {
            return 0.0;
        }
        self.max_grad_in_bounds(&self.fg_slim, bounds)
    }

    pub(crate) fn max_grad_fg_expand_in(&self, bounds: [f32; 4]) -> f32 {
        if !self.has_fg {
            return 0.0;
        }
        self.max_grad_in_bounds(&self.fg_expand, bounds)
    }

    fn grid_range(&self, bounds: [f32; 4]) -> (usize, usize, usize, usize) {
        let max_x = (self.w - 1) as isize;
        let max_y = (self.h - 1) as isize;
        let x0 = (((bounds[0] + 0.5) * self.w as f32 / self.sw - 0.5).floor() as isize)
            .clamp(0, max_x) as usize;
        let y0 = (((bounds[1] + 0.5) * self.h as f32 / self.sh - 0.5).floor() as isize)
            .clamp(0, max_y) as usize;
        let x1 = (((bounds[2] + 0.5) * self.w as f32 / self.sw - 0.5).ceil() as isize)
            .clamp(x0 as isize, max_x) as usize;
        let y1 = (((bounds[3] + 0.5) * self.h as f32 / self.sh - 0.5).ceil() as isize)
            .clamp(y0 as isize, max_y) as usize;
        (x0, y0, x1, y1)
    }

    /// Maximum discrete gradient magnitude (in `1 / source_px`) of the actual combined weight
    /// `border_taper(x, y, edge_frac) * protect(x, y)` inside `bounds`, avoiding conservative
    /// over-summing of spatially disjoint border/face/hand/foreground edges.
    pub(super) fn max_combined_weight_grad_in(
        &self,
        bounds: [f32; 4],
        edge_frac: f32,
        face: bool,
        limbs: LimbProtection,
        foreground: ForegroundBand,
    ) -> f32 {
        if self.w < 2 || self.h < 2 {
            return 0.0;
        }
        let band = (edge_frac * self.sw.min(self.sh)).max(3.0);
        let touches_border = bounds[0] < band
            || bounds[1] < band
            || bounds[2] > self.sw - band
            || bounds[3] > self.sh - band;
        let use_face = face && self.has_face;
        let use_arm = limbs != LimbProtection::Hands && self.has_arm_hand;
        let use_hand = limbs == LimbProtection::Hands && self.has_hand;
        let foreground = self.foreground_plane(foreground);
        if !touches_border && !use_face && !use_arm && !use_hand && foreground.is_none() {
            return 0.0;
        }
        let (x0, y0, x1, y1) = self.grid_range(bounds);
        let xe = x1.min(self.w - 2);
        let ye = y1.min(self.h - 2);
        let xs = x0.min(xe);
        let ys = y0.min(ye);
        let sx = self.sw / self.w as f32;
        let sy = self.sh / self.h as f32;
        let inv_dx = 1.0 / sx.max(1e-3);
        let inv_dy = 1.0 / sy.max(1e-3);
        let eval_cell = |cx: usize, cy: usize| -> f32 {
            let mut w = 1.0_f32;
            if touches_border {
                let px = (cx as f32 + 0.5) * sx - 0.5;
                let py = (cy as f32 + 0.5) * sy - 0.5;
                let d = px.min(self.sw - px).min(py).min(self.sh - py).max(0.0);
                let t = (d / band).clamp(0.0, 1.0);
                w *= t * t * (3.0 - 2.0 * t);
                if w <= 1e-6 {
                    return 0.0;
                }
            }
            let idx = cy * self.w + cx;
            if use_face {
                w *= 1.0 - self.face[idx];
            }
            if use_arm {
                w *= limbs.keep(self.arm_hand[idx]);
            } else if use_hand {
                w *= limbs.keep(self.hand[idx]);
            }
            if let Some(plane) = foreground {
                w *= plane[idx];
            }
            w.clamp(0.0, 1.0)
        };
        let mut max_g2 = 0.0_f32;
        for y in ys..=ye {
            for x in xs..=xe {
                let v00 = eval_cell(x, y);
                let v10 = eval_cell(x + 1, y);
                let v01 = eval_cell(x, y + 1);
                let v11 = eval_cell(x + 1, y + 1);
                let gx0 = (v10 - v00) * inv_dx;
                let gy0 = (v01 - v00) * inv_dy;
                let gx1 = (v11 - v01) * inv_dx;
                let gy1 = (v11 - v10) * inv_dy;
                max_g2 = max_g2
                    .max(gx0 * gx0 + gy0 * gy0)
                    .max(gx1 * gx1 + gy1 * gy1);
            }
        }
        max_g2.sqrt()
    }

    /// Maximum discrete gradient magnitude (in `1 / source_px`) inside `bounds`, used to size
    /// adaptive diffeomorphic substep counts tightly without guessing mask steepness.
    fn max_grad_in_bounds(&self, buf: &[f32], bounds: [f32; 4]) -> f32 {
        if self.w < 2 || self.h < 2 {
            return 0.0;
        }
        let (x0, y0, x1, y1) = self.grid_range(bounds);
        let xe = x1.min(self.w - 2);
        let ye = y1.min(self.h - 2);
        let xs = x0.min(xe);
        let ys = y0.min(ye);
        let inv_dx = self.w as f32 / self.sw.max(1.0);
        let inv_dy = self.h as f32 / self.sh.max(1.0);
        let mut max_g2 = 0.0_f32;
        for y in ys..=ye {
            let r0 = y * self.w;
            let r1 = (y + 1) * self.w;
            for x in xs..=xe {
                let v00 = buf[r0 + x];
                let v10 = buf[r0 + x + 1];
                let v01 = buf[r1 + x];
                let v11 = buf[r1 + x + 1];
                let gx0 = (v10 - v00) * inv_dx;
                let gy0 = (v01 - v00) * inv_dy;
                let gx1 = (v11 - v01) * inv_dx;
                let gy1 = (v11 - v10) * inv_dy;
                max_g2 = max_g2
                    .max(gx0 * gx0 + gy0 * gy0)
                    .max(gx1 * gx1 + gy1 * gy1);
            }
        }
        max_g2.sqrt()
    }

    #[inline]
    fn sample(&self, buf: &[f32], px: f32, py: f32) -> f32 {
        self.sample_raw(buf, px, py).clamp(0.,1.)
    }

    #[inline]
    fn sample_raw(&self, buf: &[f32], px: f32, py: f32) -> f32 {
        let fx = ((px + 0.5) * self.w as f32 / self.sw - 0.5).clamp(0.0, (self.w - 1) as f32);
        let fy = ((py + 0.5) * self.h as f32 / self.sh - 0.5).clamp(0.0, (self.h - 1) as f32);
        let x0 = fx.floor() as usize;
        let y0 = fy.floor() as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let r0 = y0 * self.w;
        let r1 = y1 * self.w;
        let top = buf[r0 + x0] + (buf[r0 + x1] - buf[r0 + x0]) * tx;
        let bot = buf[r1 + x0] + (buf[r1 + x1] - buf[r1 + x0]) * tx;
        top + (bot - top) * ty
    }
}

fn soften_binary(src: &[bool], w: usize, h: usize, dilate_r: usize, sigma: f32) -> Vec<f32> {
    let dilated = if dilate_r > 0 {
        dilate_disk(src, w, h, dilate_r)
    } else {
        src.to_vec()
    };
    let mut out: Vec<f32> = dilated.iter().map(|&on| if on { 1.0 } else { 0.0 }).collect();
    gaussian_blur_1ch(&mut out, w, h, sigma);
    for v in &mut out {
        *v = v.clamp(0.0, 1.0);
    }
    out
}

fn dilate_disk(src: &[bool], w: usize, h: usize, radius: usize) -> Vec<bool> {
    let mut out = vec![false; w * h];
    let r = radius as i64;
    let half_w: Vec<i64> = (-r..=r)
        .map(|dy| (((r * r - dy * dy) as f32).sqrt() + 0.5) as i64)
        .collect();
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if !src[row + x] {
                continue;
            }
            for (k, dy) in (-r..=r).enumerate() {
                let yy = y as i64 + dy;
                if yy < 0 || yy >= h as i64 {
                    continue;
                }
                let x0 = (x as i64 - half_w[k]).max(0) as usize;
                let x1 = (x as i64 + half_w[k]).min(w as i64 - 1) as usize;
                out[yy as usize * w + x0..=yy as usize * w + x1].fill(true);
            }
        }
    }
    out
}

fn gaussian_blur_1ch(buf: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma < 0.35 || w == 0 || h == 0 {
        return;
    }
    let radius = (3.0 * sigma).ceil() as usize;
    let mut kernel: Vec<f32> = (0..=2 * radius)
        .map(|k| {
            let d = k as f32 - radius as f32;
            (-0.5 * d * d / (sigma * sigma)).exp()
        })
        .collect();
    let total: f32 = kernel.iter().sum();
    for k in &mut kernel {
        *k /= total;
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut sum = 0.0f32;
            for (k, &wt) in kernel.iter().enumerate() {
                let xx = (x + k).saturating_sub(radius).min(w - 1);
                sum += wt * buf[row + xx];
            }
            tmp[row + x] = sum;
        }
    }
    for y in 0..h {
        let row = y * w;
        buf[row..row + w].fill(0.0);
        for (k, &wt) in kernel.iter().enumerate() {
            let yy = (y + k).saturating_sub(radius).min(h - 1);
            let srow = yy * w;
            for x in 0..w {
                buf[row + x] += wt * tmp[srow + x];
            }
        }
    }
}

fn rasterize_polygon(buf: &mut [f32], w: usize, h: usize, poly: &[[f32; 2]]) {
    if poly.len() < 3 {
        return;
    }
    let mut min_y = f32::INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for p in poly {
        min_y = min_y.min(p[1]);
        max_y = max_y.max(p[1]);
    }
    let y0 = (min_y.floor() as isize).clamp(0, h as isize - 1) as usize;
    let y1 = (max_y.ceil() as isize).clamp(0, h as isize - 1) as usize;
    let mut xs = Vec::with_capacity(16);
    for y in y0..=y1 {
        let yf = y as f32 + 0.5;
        xs.clear();
        let n = poly.len();
        for i in 0..n {
            let a = poly[i];
            let b = poly[(i + 1) % n];
            if (a[1] <= yf && b[1] > yf) || (b[1] <= yf && a[1] > yf) {
                let t = (yf - a[1]) / (b[1] - a[1]);
                xs.push(a[0] + t * (b[0] - a[0]));
            }
        }
        xs.sort_by(|a, b| a.total_cmp(b));
        for pair in xs.chunks_exact(2) {
            let x0 = (pair[0].ceil() as isize).clamp(0, w as isize) as usize;
            let x1 = (pair[1].floor() as isize).clamp(-1, w as isize - 1);
            if x1 >= x0 as isize {
                let row = y * w;
                for x in x0..=(x1 as usize) {
                    buf[row + x] = 1.0;
                }
            }
        }
    }
}
