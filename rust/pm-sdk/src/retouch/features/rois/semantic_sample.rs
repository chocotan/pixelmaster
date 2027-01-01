use pm_ai::body_parser::FineSemantic;
use pm_render_contract::math::bilinear_mix_f32;
use pm_render_contract::semantics::{
    LocalToneSemantic, HAIR_HALO_GATE_EXCLUSION, HAIR_PERSON_HALO_GATE_EXCLUSION,
};
pub(super) use pm_render_contract::semantics::FACE_PROTECTION as FACIAL_FEATURE_PROTECTION;

const FOOT_VETO: u8 = 26;
const FOOTWEAR: [FineSemantic; 4] = [
    FineSemantic::LeftShoe,
    FineSemantic::RightShoe,
    FineSemantic::LeftSock,
    FineSemantic::RightSock,
];

use super::face_eye::eye_sclera_and_iris_core;
use crate::retouch::dsp::{bilinear, smoothstep};
use crate::retouch::features::{Context, FootSide, MaskMode, Roi};

const EYE_SCLERA_EXCLUSION: [LocalToneSemantic; 4] = [
    LocalToneSemantic::FaceSkin,
    LocalToneSemantic::Hair,
    LocalToneSemantic::Brows,
    LocalToneSemantic::Background,
];

const UPPER_EYELID_EXCLUSION: [LocalToneSemantic; 4] = [
    LocalToneSemantic::Eyes,
    LocalToneSemantic::EyeWhite,
    LocalToneSemantic::Iris,
    LocalToneSemantic::Brows,
];

impl Context {
    pub(crate) fn is_makeup_protect_enabled(&self) -> bool {
        self.makeup_protect && !self.makeup_proxy.is_empty()
    }

    pub(in crate::retouch::features) fn semantic_point(&self, x: f64, y: f64) -> SemanticPoint<'_> {
        let a = &self.analysis;
        let xy = self.output_to_warped_source(x, y);
        let (w, h) = (a.proxy_width as usize, a.proxy_height as usize);
        let mx = (xy[0] * w as f64 / a.source_width as f64 - 0.5).clamp(0.0, (w - 1) as f64);
        let my = (xy[1] * h as f64 / a.source_height as f64 - 0.5).clamp(0.0, (h - 1) as f64);
        let (ix, iy) = (mx.floor() as usize, my.floor() as usize);
        SemanticPoint {
            context: self,
            indices: [
                iy * w + ix,
                iy * w + (ix + 1).min(w - 1),
                (iy + 1).min(h - 1) * w + ix,
                (iy + 1).min(h - 1) * w + (ix + 1).min(w - 1),
            ],
            tx: (mx - ix as f64) as f32,
            ty: (my - iy as f64) as f32,
        }
    }

    pub(in crate::retouch::features) fn face_occluders(&self, [l, t, r, b]: [usize; 4]) -> Vec<usize> {
        let overlaps = |[x0, y0, x1, y1]: [usize; 4]| {
            x0 < x1 && y0 < y1 && x0 < r && y0 < b && x1 > l && y1 > t
        };
        (0..self.slot_count()).filter(|&s| {
            let [clothes, _, _, hair] = self.raw_bounds[s];
            overlaps(hair) || overlaps(clothes) || self.analysis.fine_masks[s].as_ref()
                .is_some_and(|m| overlaps(m.rect.map(|v| v as usize)))
        }).collect()
    }

    pub(in crate::retouch::features) fn face_occlusion_pixel(
        &self, slot: usize, candidates: &[usize], p: usize,
    ) -> f32 {
        use FineSemantic::{LeftHand, LeftLowArm, RightHand, RightLowArm};
        let w = self.analysis.proxy_width as usize;
        let (x, y) = ((p % w) as u32, (p / w) as u32);
        let (mut own_arm, mut other) = (0u8, 0u8);
        for &s in candidates {
            let pixel = self.slot_pixel(p, s);
            other = other.max(pixel[LocalToneSemantic::Hair as usize])
                .max(pixel[LocalToneSemantic::Clothes as usize]);
            if let Some(fine) = &self.analysis.fine_masks[s] {
                let arm = [LeftHand, RightHand, LeftLowArm, RightLowArm].into_iter()
                    .map(|part| fine.sample(x, y, part)).max().unwrap();
                if s == slot { own_arm = arm; } else { other = other.max(arm); }
            }
        }
        // Each part is already person-limited. Require stronger local evidence across owners.
        smoothstep(0.50, 0.90, own_arm as f32 / 255.0)
            .max(smoothstep(0.70, 0.95, other as f32 / 255.0))
    }

    /// Require a majority of the fine parser's probability on one anatomical side.
    pub(super) fn foot_pixel(&self, slot: usize, i: usize) -> Option<(FootSide, u8)> {
        use FineSemantic::*;
        use LocalToneSemantic as Sem;
        let px = self.slot_pixel(i, slot);
        let body = px[Sem::BodySkin as usize];
        if body <= 12 { return None; }
        let fine = self.analysis.fine_masks[slot].as_deref()?;
        let w = self.analysis.proxy_width as usize;
        let sample = |part| fine.sample((i % w) as u32, (i / w) as u32, part);
        let left = sample(LeftFoot).saturating_add(sample(LeftLowLeg));
        let right = sample(RightFoot).saturating_add(sample(RightLowLeg));
        if left.max(right) < 128 || left == right { return None; }

        // Veto either side's footwear, including crossed legs, before interpolating coverage.
        if FOOTWEAR.into_iter().chain([UpperCloth, LowerCloth]).any(|part| sample(part) >= FOOT_VETO)
            || [Sem::Clothes, Sem::Hair, Sem::AllFace].into_iter().any(|s| px[s as usize] >= FOOT_VETO)
            || (0..self.slot_count()).any(|s| {
                s != slot && self.slot_pixel(i, s)[Sem::WholePerson as usize] >= FOOT_VETO
            })
        {
            return None;
        }
        let side = if left > right { FootSide::Left } else { FootSide::Right };
        Some((side, body.min(left.max(right))))
    }

    // x/y are output pixel indices in the full canvas, including region origin.
    pub(crate) fn mask(&self, x: f64, y: f64, slot: usize, semantic: usize) -> f32 {
        self.semantic_point(x, y).mask(slot, semantic)
    }

    #[cfg(test)]
    pub(in crate::retouch::features) fn protection(&self, x: f64, y: f64, slot: usize) -> f32 {
        self.semantic_point(x, y).protection(slot)
    }

    pub(crate) fn makeup_protection(&self, x: f64, y: f64) -> f32 {
        if !self.makeup_protect || self.makeup_proxy.is_empty() {
            return 0.0;
        }
        let a = &self.analysis;
        let xy = self.output_to_warped_source(x, y);
        let mx = xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5;
        let my = xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5;
        let pw = a.proxy_width as usize;
        let ph = a.proxy_height as usize;
        bilinear(mx, my, pw, ph, |px, py| self.makeup_proxy[py * pw + px])
    }

    fn max_masks(&self, x: f64, y: f64, slot: usize, semantics: &[LocalToneSemantic]) -> f32 {
        semantics
            .iter()
            .fold(0.0f32, |acc, &sem| acc.max(self.mask(x, y, slot, sem.as_usize())))
    }

    fn other_person_mask(&self, x: f64, y: f64, exclude_slot: usize) -> f32 {
        self.semantic_point(x, y).others(exclude_slot)
    }

    pub(in crate::retouch::features) fn allowed(&self, x: f64, y: f64, roi: Roi) -> f32 {
        if matches!(
            roi.mode,
            MaskMode::Standard
                | MaskMode::StrictMole
                | MaskMode::BlemishVisibleEyeSafe
                | MaskMode::FaceSkinNoMakeupProtect
        ) {
            let point = self.semantic_point(x, y);
            let m = point.mask(roi.slot, roi.semantic);
            return if roi.iris && point.mask(roi.slot, LocalToneSemantic::Iris as usize) > 0.0 {
                0.0
            } else if roi.semantic == LocalToneSemantic::BodySkin as usize {
                let face_excl =
                    (point.mask(roi.slot, LocalToneSemantic::AllFace as usize) * 1.25).clamp(0.0, 1.0);
                (m * (1.0 - face_excl)).clamp(0.0, 1.0)
            } else if roi.semantic == LocalToneSemantic::FaceSkin as usize
                || roi.semantic == LocalToneSemantic::AllSkin as usize
            {
                let raw_prot = point.protection(roi.slot);
                if roi.mode == MaskMode::BlemishVisibleEyeSafe && raw_prot >= 0.30 {
                    return 0.0;
                }
                let scale = if roi.mode == MaskMode::StrictMole { 2.0 } else { 1.35 };
                let mut prot = (raw_prot * scale).clamp(0.0, 1.0);
                if roi.mode == MaskMode::BlemishVisibleEyeSafe {
                    if let Some(face) = usize::try_from(self.slot_faces[roi.slot])
                        .ok()
                        .and_then(|id| self.analysis.context.faces.get(id))
                    {
                        let lm: Option<&[[f32; 2]]> = face
                            .landmarks_194
                            .as_deref()
                            .filter(|p| p.len() >= pm_ai::anatomy::lm194::BASE_142)
                            .or_else(|| {
                                (face.landmarks.len() == pm_ai::anatomy::lm106::COUNT)
                                    .then_some(face.landmarks.as_slice())
                            });
                        if let Some(lm) = lm {
                            let xy = self.output_to_warped_source(x, y);
                            let lash = crate::retouch::guards::eyelash_rim_protection_at_source_point(
                                lm,
                                [xy[0] as f32, xy[1] as f32],
                            );
                            if lash >= 0.35 {
                                return 0.0;
                            }
                            prot = prot.max(lash);
                        }
                    }
                    let w = self.analysis.proxy_width as usize;
                    let [first, _, _, last] = point.indices;
                    let candidates = self.face_occluders([first % w, first / w, last % w + 1, last / w + 1]);
                    prot = prot.max(point.interpolate(|p| self.face_occlusion_pixel(roi.slot, &candidates, p)));
                }
                (m * (1.0 - prot)).clamp(0.0, 1.0)
            } else {
                m
            };
        }
        let point = self.semantic_point(x, y);
        let mut m = point.mask(roi.slot, roi.semantic);
        match roi.mode {
            MaskMode::FootLowerLegClean(side) => point.foot_lower_leg(roi.slot, side),
            MaskMode::ArmpitFold => if point.armpit_allowed(roi.slot) { m } else { 0.0 },
            MaskMode::ClavicleChest => if point.clavicle_parts(roi.slot).0 { m } else { 0.0 },
            // The student learned from a soft guide. Keep protection at native resolution.
            MaskMode::StretchMarks => m,
            MaskMode::BodyBlemish => {
                // Subtract hair on the byte skin map before resizing it into
                // the tile. Keep the face exclusion separate from this step.
                let skin = point.interpolate(|i| {
                    let px = self.slot_pixel(i, roi.slot);
                    let body = f32::from(px[LocalToneSemantic::BodySkin as usize]);
                    let hair = f32::from(px[LocalToneSemantic::Hair as usize]);
                    (body - 1.2 * hair).max(0.0).round() / 255.0
                });
                let face = point.mask(roi.slot, LocalToneSemantic::AllFace as usize);
                skin * (1.0 - (face * 1.25).clamp(0.0, 1.0))
            }
            MaskMode::IncludeLips => {
                // Lip wrinkle model (cw) uses face_seg mask that includes lips while excluding hair and background.
                let lips = self
                    .mask(x, y, roi.slot, LocalToneSemantic::Lips as usize)
                    .max(self.mask(x, y, roi.slot, LocalToneSemantic::Teeth as usize));
                let hair = self.mask(x, y, roi.slot, LocalToneSemantic::Hair as usize);
                m = m.max(lips) * (1.0 - hair);
                m.clamp(0.0, 1.0)
            }
            MaskMode::TeethDilated(_) | MaskMode::HairDilated(_) | MaskMode::HairGloss
            | MaskMode::HairGray | MaskMode::HairColorUnify => m.clamp(0.0, 1.0),
            MaskMode::HairHalo => {
                let face_excl = self.max_masks(x, y, roi.slot, &HAIR_HALO_GATE_EXCLUSION);
                let clothes_excl = self.mask(x, y, roi.slot, LocalToneSemantic::Clothes as usize);
                let other_excl = self.other_person_mask(x, y, roi.slot);
                let excl = face_excl.max(clothes_excl).max(other_excl);
                (m * (1.0 - (excl * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0)
            }
            MaskMode::HairPersonHalo => {
                let face_excl = self.max_masks(x, y, roi.slot, &HAIR_PERSON_HALO_GATE_EXCLUSION);
                let other_excl = self.other_person_mask(x, y, roi.slot);
                let excl = face_excl.max(other_excl);
                (m * (1.0 - (excl * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0)
            }
            MaskMode::EyeSclera => {
                let iris = self.mask(x, y, roi.slot, LocalToneSemantic::Iris as usize);
                let excl = self.max_masks(x, y, roi.slot, &EYE_SCLERA_EXCLUSION);
                eye_sclera_and_iris_core(m, iris, excl).0
            }
            MaskMode::UpperEyelidOnly => {
                // Strictly gate eyelid-tape removal (`Sypt`) to the bilateral upper-eyelid arc
                // above `regions.eye_l` / `regions.eye_r`, excluding sclera/iris/eyes/brows so
                // mouth, beard, nose, and cheeks are guaranteed 0.0000 leakage.
                let face_id = self.slot_faces[roi.slot];
                let Some(regions) = usize::try_from(face_id)
                    .ok()
                    .and_then(|id| self.analysis.context.faces.get(id))
                    .and_then(|f| f.regions)
                else {
                    return 0.0;
                };
                let xy = self.output_to_warped_source(x, y);
                let (sx, sy) = (xy[0] as f32, xy[1] as f32);
                let mut band = 0.0f32;
                for [cx, cy, r] in [regions.eye_l, regions.eye_r] {
                    if r <= 1.0 {
                        continue;
                    }
                    let dx = (sx - cx).abs();
                    let dy = sy - cy;
                    // Smooth horizontal span |dx| <= 1.55*r, vertical span [-1.45*r, +0.18*r]
                    let wx = 1.0 - smoothstep(1.25 * r, 1.60 * r, dx);
                    let wy_top = smoothstep(-1.50 * r, -1.15 * r, dy);
                    let wy_bot = 1.0 - smoothstep(-0.08 * r, 0.20 * r, dy);
                    band = band.max(wx * wy_top * wy_bot);
                }
                if band <= 1e-4 {
                    return 0.0;
                }
                let eye_excl = self.max_masks(x, y, roi.slot, &UPPER_EYELID_EXCLUSION);
                let skin = m.max(self.mask(x, y, roi.slot, LocalToneSemantic::AllFace as usize));
                (skin * band * (1.0 - (eye_excl * 1.35).clamp(0.0, 1.0))).clamp(0.0, 1.0)
            }
            MaskMode::EyelidCrease => {
                let sclera = self
                    .mask(x, y, roi.slot, LocalToneSemantic::EyeWhite as usize)
                    .max(self.mask(x, y, roi.slot, LocalToneSemantic::Iris as usize));
                let brow = self.mask(x, y, roi.slot, LocalToneSemantic::Brows as usize);
                let excl = sclera.max(brow);
                let skin = m.max(self.mask(x, y, roi.slot, LocalToneSemantic::AllFace as usize));
                (skin * (1.0 - (excl * 1.35).clamp(0.0, 1.0))).clamp(0.0, 1.0)
            }
            MaskMode::BodySkinFillInkHoles => {
                let face_excl =
                    (self.mask(x, y, roi.slot, LocalToneSemantic::AllFace as usize) * 1.25)
                        .clamp(0.0, 1.0);
                (m * (1.0 - face_excl)).clamp(0.0, 1.0)
            }
            MaskMode::MakeupRemoval => {
                let strict_excl = self
                    .mask(x, y, roi.slot, LocalToneSemantic::EyeWhite as usize)
                    .max(self.mask(x, y, roi.slot, LocalToneSemantic::Iris as usize))
                    .max(self.mask(x, y, roi.slot, LocalToneSemantic::Teeth as usize))
                    .max(self.mask(x, y, roi.slot, LocalToneSemantic::OralCavity as usize));
                let eyes = self.mask(x, y, roi.slot, LocalToneSemantic::Eyes as usize);
                let excl = (strict_excl * 1.25).max(eyes * 0.90).clamp(0.0, 1.0);
                let hair = self.mask(x, y, roi.slot, LocalToneSemantic::Hair as usize);
                (m * (1.0 - excl) * (1.0 - hair)).clamp(0.0, 1.0)
            }
            MaskMode::NeckSkinClean => {
                let point = self.semantic_point(x, y);
                let excl = point
                    .mask(roi.slot, LocalToneSemantic::Hair as usize)
                    .max(point.mask(roi.slot, LocalToneSemantic::Clothes as usize))
                    .max(point.mask(roi.slot, LocalToneSemantic::AllFace as usize))
                    .max(point.others(roi.slot));
                let keep = 1.0 - smoothstep(0.08, 0.45, excl);
                (m * keep).clamp(0.0, 1.0)
            }
            MaskMode::BodySkinClean | MaskMode::BodySkinUnify => {
                let point = self.semantic_point(x, y);
                let body = point.mask(roi.slot, LocalToneSemantic::BodySkin as usize);
                if body <= 0.0 {
                    return 0.0;
                }
                // Only smoothing excludes the merged neck. The body color
                // reference is the face, and the visible neck is a target.
                let pure_body = if roi.mode == MaskMode::BodySkinClean && self.analysis.fine_masks[roi.slot].is_some() {
                    let torso = point.fine_mask(roi.slot, FineSemantic::Torso);
                    let neck = point.mask(roi.slot, LocalToneSemantic::NeckSkin as usize);
                    torso.max((body - neck).max(0.0)).min(body)
                } else {
                    body
                };
                if pure_body < 0.05 {
                    return 0.0;
                }
                let face = point.mask(roi.slot, LocalToneSemantic::AllFace as usize);
                let hair = point.mask(roi.slot, LocalToneSemantic::Hair as usize);
                let clothes = point.mask(roi.slot, LocalToneSemantic::Clothes as usize);
                let other = point.others(roi.slot);
                let v = (pure_body
                    * (1.0 - face).clamp(0.0, 1.0)
                    * (1.0 - hair).clamp(0.0, 1.0)
                    * (1.0 - clothes).clamp(0.0, 1.0)
                    * (1.0 - other).clamp(0.0, 1.0))
                    .clamp(0.0, 1.0);
                if v < 0.05 { 0.0 } else { v }
            }
            MaskMode::FaceRefClean => {
                let point = self.semantic_point(x, y);
                let face = point.mask(roi.slot, LocalToneSemantic::AllFace as usize);
                let hair = point.mask(roi.slot, LocalToneSemantic::Hair as usize);
                let v = (face * (1.0 - hair).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                if v < 0.05 { 0.0 } else { v }
            }
            MaskMode::Standard
            | MaskMode::StrictMole
            | MaskMode::BlemishVisibleEyeSafe
            | MaskMode::FaceSkinNoMakeupProtect => unreachable!(),
        }
    }
}

pub(in crate::retouch::features) struct SemanticPoint<'a> {
    context: &'a Context,
    indices: [usize; 4],
    tx: f32,
    ty: f32,
}

impl SemanticPoint<'_> {
    /// Use the same source-space veto for fresh and restored tattoo patches.
    pub(in crate::retouch::features) fn tattoo_allowed(&self, slot: usize) -> bool {
        use LocalToneSemantic as Sem;
        let body = self.mask(slot, Sem::BodySkin as usize);
        if (body < 0.15 && self.mask(slot, Sem::WholePerson as usize) <= 0.50)
            || self.mask(slot, Sem::Clothes as usize) >= 0.25
            || self.others(slot) >= 0.5
        {
            return false;
        }
        let head = self.mask(slot, Sem::AllFace as usize).max(self.mask(slot, Sem::Hair as usize));
        let hands = self.context.tattoo_hand_mask();
        (head * 255.).round() < 33.
            && (hands.is_empty() || self.interpolate(|i| f32::from(hands[i])).round() < 33.)
    }

    /// Chest edits use neck and torso. The RGB context also includes the
    /// owner's clothing, hair and limbs, but never a face or a bystander.
    pub(in crate::retouch::features) fn clavicle_parts(&self, slot: usize) -> (bool, bool) {
        use FineSemantic::*;
        use LocalToneSemantic as Sem;
        let nearest = usize::from(self.tx >= 0.5) + 2 * usize::from(self.ty >= 0.5);
        let i = self.indices[nearest];
        let px = self.context.slot_pixel(i, slot);
        if px[Sem::WholePerson as usize] < 115 || px[Sem::AllFace as usize] >= 128
            || self.others(slot) >= 0.5
        {
            return (false, false);
        }
        // A fine strand crossing bare skin can have high torso confidence
        // and sub-majority hair. Match the chest teacher's nonzero hair veto.
        if px[Sem::BodySkin as usize] < 128 || px[Sem::Clothes as usize] >= 128
            || px[Sem::Hair as usize] != 0
        {
            return (false, true);
        }
        let w = self.context.analysis.proxy_width as usize;
        let chest = self.context.analysis.fine_masks[slot].as_ref().is_some_and(|f| {
            let at = |part| f.sample((i % w) as u32, (i / w) as u32, part);
            // The fine parser combines neck with face. Recover the separate
            // neck plane before thresholding, or the ridge is cut in half.
            let torso = at(Torso);
            torso.saturating_add(px[Sem::NeckSkin as usize]) > 50
                && (torso >= 128 || [LeftHand, RightHand, LeftLowArm, RightLowArm, LeftUpArm,
                    RightUpArm, LeftUpLeg, RightUpLeg, LeftLowLeg, RightLowLeg]
                    .into_iter().all(|part| at(part) < 128))
        });
        (chest, true)
    }

    /// The analysis bank holds soft coverages after upsampling and hair fusion.
    /// Require a skin majority in the proxy cell. Use a categorical garment
    /// map before the model-grid dilation, like the parser's discrete labels.
    pub(in crate::retouch::features) fn armpit_allowed(&self, slot: usize) -> bool {
        use FineSemantic::{LeftHand, LeftLowArm, RightHand, RightLowArm};
        use LocalToneSemantic as Sem;
        let nearest = usize::from(self.tx >= 0.5) + 2 * usize::from(self.ty >= 0.5);
        let i = self.indices[nearest];
        let px = self.context.slot_pixel(i, slot);
        let garment = px[Sem::Clothes as usize] >= 128;
        if garment || px[Sem::BodySkin as usize] < 128
            || px[Sem::Hair as usize] >= 128 || px[Sem::AllFace as usize] >= 128
        {
            return false;
        }
        let width = self.context.analysis.proxy_width as usize;
        let arm = self.context.analysis.fine_masks[slot].as_ref().is_some_and(|f| {
            [LeftHand, RightHand, LeftLowArm, RightLowArm].into_iter().any(|part| {
                f.sample((i % width) as u32, (i / width) as u32, part) >= 128
            })
        });
        !arm && self.others(slot) < 0.5
    }

    /// Keep the model input unchanged. A skin pixel bordering a sock or strap
    /// can mix into footwear when the canonical correction is area-resampled.
    /// Apply the same footwear veto to the center and corners of its footprint.
    pub(in crate::retouch::features) fn foot_output_allowed(
        &self, slot: usize, side: FootSide, x: f64, y: f64,
    ) -> bool {
        let nearest = usize::from(self.tx >= 0.5) + 2 * usize::from(self.ty >= 0.5);
        if !matches!(self.context.foot_pixel(slot, self.indices[nearest]), Some((s, _)) if s == side) {
            return false;
        }
        let Some(fine) = self.context.analysis.fine_masks[slot].as_deref() else { return false };
        let w = self.context.analysis.proxy_width as usize;
        let clear = |pt: &SemanticPoint<'_>| {
            let shoe = pt.interpolate(|i| {
                FOOTWEAR.into_iter().map(|part| fine.sample((i % w) as u32, (i / w) as u32, part))
                    .max().unwrap_or_default() as f32
            });
            shoe.round() < f32::from(FOOT_VETO)
        };
        clear(self) && [(-0.5, -0.5), (0.5, -0.5), (-0.5, 0.5), (0.5, 0.5)]
            .into_iter().all(|(dx, dy)| clear(&self.context.semantic_point(x + dx, y + dy)))
    }

    pub(in crate::retouch::features) fn stretch_allowed(&self, slot: usize) -> bool {
        let nearest = usize::from(self.tx >= 0.5) + 2 * usize::from(self.ty >= 0.5);
        self.context.stretch_marks().allows(slot, self.indices[nearest])
    }

    fn foot_lower_leg(&self, slot: usize, side: FootSide) -> f32 {
        let values = self.indices.map(|i| match self.context.foot_pixel(slot, i) {
            Some((owner_side, coverage)) if owner_side == side => coverage as f32 / 255.0,
            _ => 0.0,
        });
        // Bilinear filtering must not extend support over a protected proxy pixel.
        let nearest = usize::from(self.tx >= 0.5) + 2 * usize::from(self.ty >= 0.5);
        if values[nearest] == 0.0 { return 0.0; }
        let [a, b, c, d] = values;
        bilinear_mix_f32(a, b, c, d, self.tx, self.ty)
    }

    pub(in crate::retouch::features) fn garment(&self, planes: &[[u8; 3]]) -> [u8; 3] {
        let nearest = usize::from(self.tx >= 0.5) + 2 * usize::from(self.ty >= 0.5);
        if planes[self.indices[nearest]][0] == 0 {
            return [0; 3];
        }
        let [a, b, c, d] = self.indices.map(|i| planes[i]);
        let [x, y] = [self.tx, self.ty].map(|t| (t * 2048.0).round_ties_even() as u32);
        let row = |l: u8, r: u8| (u32::from(l) * (2048 - x) + u32::from(r) * x) >> 4;
        std::array::from_fn(|k| {
            let top = (row(a[k], b[k]) * (2048 - y)) >> 16;
            let bottom = (row(c[k], d[k]) * y) >> 16;
            ((top + bottom + 2) >> 2) as u8
        })
    }

    fn interpolate(&self, sample: impl Fn(usize) -> f32) -> f32 {
        let [a, b, c, d] = self.indices;
        bilinear_mix_f32(sample(a), sample(b), sample(c), sample(d), self.tx, self.ty)
    }

    pub(in crate::retouch::features) fn mask(&self, slot: usize, semantic: usize) -> f32 {
        if semantic == LocalToneSemantic::Background.as_usize() && !self.context.background.is_empty() {
            return self.interpolate(|p| self.context.background[p] as f32 / 255.0);
        }
        self.interpolate(|p| self.context.slot_pixel(p, slot)[semantic] as f32 / 255.0)
    }

    pub(in crate::retouch::features) fn fine_mask(&self, slot: usize, part: FineSemantic) -> f32 {
        let Some(fine) = self.context.analysis.fine_masks[slot].as_deref() else {
            return 0.0;
        };
        let w = self.context.analysis.proxy_width as usize;
        if w == 0 {
            return 0.0;
        }
        self.interpolate(|p| fine.sample((p % w) as u32, (p / w) as u32, part) as f32 / 255.0)
    }

    pub(in crate::retouch::features) fn face_occlusion(
        &self, coverage: &impl Fn(usize) -> f32, half_extent: [f32; 2],
    ) -> f32 {
        let analysis = &self.context.analysis;
        let w = analysis.proxy_width as usize;
        let soft = self.interpolate(coverage);
        if soft >= 1.0 { return soft; }
        // Include proxy centers on cell boundaries despite f32 rounding of the offset and extent.
        let [rx, ry] = half_extent.map(|r| r as f64 + (1.0 + r as f64) * f32::EPSILON as f64);
        let cx = (self.indices[0] % w) as f64 + self.tx as f64;
        let cy = (self.indices[0] / w) as f64 + self.ty as f64;
        let x1 = ((cx + rx) as usize).min(w - 1);
        let y1 = ((cy + ry) as usize).min(analysis.proxy_height as usize - 1);
        for y in (cy - ry).ceil() as usize..=y1 {
            for x in (cx - rx).ceil() as usize..=x1 {
                if coverage(y * w + x) >= 1.0 { return 1.0; }
            }
        }
        soft
    }

    pub(in crate::retouch::features) fn others(&self, exclude_slot: usize) -> f32 {
        (0..self.context.slot_count()).filter(|&s| s != exclude_slot)
            .map(|s| self.mask(s, LocalToneSemantic::WholePerson.as_usize()))
            .fold(0.0, f32::max)
    }

    pub(in crate::retouch::features) fn protection(&self, slot: usize) -> f32 {
        self.interpolate(|p| {
            let pixel = self.context.slot_pixel(p, slot);
            FACIAL_FEATURE_PROTECTION
                .into_iter()
                .map(|semantic| pixel[semantic.as_usize()])
                .max()
                .unwrap() as f32
                / 255.0
        })
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(in crate::retouch::features) fn makeup_protection(&self) -> f32 {
        if self.context.is_makeup_protect_enabled() {
            self.interpolate(|p| self.context.makeup_proxy[p])
        } else {
            0.0
        }
    }
}
