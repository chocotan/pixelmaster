//! Output pixel centres map once into the semantic proxy. All channels at a
//! point use the same clamped stencil, including samples from other people.
mod body;
mod face;

use pm_ai::body_parser::{FineMasks, FineSemantic};
use pm_render_contract::math::bilinear_mix_f32;
pub(super) use pm_render_contract::semantics::FACE_PROTECTION as FACIAL_FEATURE_PROTECTION;
use pm_render_contract::semantics::{
    LocalToneSemantic as Sem, HAIR_HALO_GATE_EXCLUSION, HAIR_PERSON_HALO_GATE_EXCLUSION,
};

use crate::retouch::dsp::{bilinear, smoothstep};
use crate::retouch::features::{Context, MaskMode, Roi};

const HANDS_AND_FOREARMS: [FineSemantic; 4] = [
    FineSemantic::LeftHand,
    FineSemantic::RightHand,
    FineSemantic::LeftLowArm,
    FineSemantic::RightLowArm,
];

pub(in crate::retouch::features) struct SemanticPoint<'a> {
    context: &'a Context,
    indices: [usize; 4],
    tx: f32,
    ty: f32,
}

/// Fine labels are stored per person in cropped proxy coordinates. Keeping
/// absence distinct from a zero-valued sample lets each gate choose its fallback.
struct FineMaskView<'a> {
    mask: &'a FineMasks,
    width: usize,
}

impl FineMaskView<'_> {
    fn sample(&self, index: usize, part: FineSemantic) -> u8 {
        self.mask.sample(
            (index % self.width) as u32,
            (index / self.width) as u32,
            part,
        )
    }

    fn max(&self, index: usize, parts: &[FineSemantic]) -> u8 {
        parts
            .iter()
            .map(|&part| self.sample(index, part))
            .max()
            .unwrap_or(0)
    }
}

impl Context {
    fn fine_view(&self, slot: usize) -> Option<FineMaskView<'_>> {
        let mask = self.analysis.fine_masks.get(slot)?.as_deref()?;
        let width = self.analysis.proxy_width as usize;
        (width != 0).then_some(FineMaskView { mask, width })
    }

    pub(crate) fn is_makeup_protect_enabled(&self) -> bool {
        self.makeup_protect && !self.makeup_proxy.is_empty()
    }

    pub(in crate::retouch) fn is_beard_protect_enabled(&self) -> bool {
        !self.beard_proxy.is_empty()
    }

    fn proxy_xy(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        let a = &self.analysis;
        [
            x * a.proxy_width as f64 / a.source_width as f64 - 0.5,
            y * a.proxy_height as f64 / a.source_height as f64 - 0.5,
        ]
    }

    /// x and y include the region origin and refer to full-canvas pixel indices.
    pub(in crate::retouch::features) fn semantic_point(&self, x: f64, y: f64) -> SemanticPoint<'_> {
        self.point_at_source(self.output_to_warped_source(x, y))
    }

    fn point_at_source(&self, source: [f64; 2]) -> SemanticPoint<'_> {
        let w = self.analysis.proxy_width as usize;
        let h = self.analysis.proxy_height as usize;
        let [mx, my] = self.proxy_xy(source);
        let mx = mx.clamp(0.0, (w - 1) as f64);
        let my = my.clamp(0.0, (h - 1) as f64);
        let (ix, iy) = (mx.floor() as usize, my.floor() as usize);
        let right = (ix + 1).min(w - 1);
        let bottom = (iy + 1).min(h - 1);
        SemanticPoint {
            context: self,
            indices: [
                iy * w + ix,
                iy * w + right,
                bottom * w + ix,
                bottom * w + right,
            ],
            tx: (mx - ix as f64) as f32,
            ty: (my - iy as f64) as f32,
        }
    }

    pub(crate) fn mask(&self, x: f64, y: f64, slot: usize, semantic: usize) -> f32 {
        self.semantic_point(x, y).mask(slot, semantic)
    }

    #[cfg(test)]
    pub(in crate::retouch::features) fn protection(&self, x: f64, y: f64, slot: usize) -> f32 {
        self.semantic_point(x, y).protection(slot)
    }

    pub(crate) fn makeup_protection(&self, x: f64, y: f64) -> f32 {
        if !self.is_makeup_protect_enabled() {
            return 0.0;
        }
        let [mx, my] = self.proxy_xy(self.output_to_warped_source(x, y));
        let pw = self.analysis.proxy_width as usize;
        let ph = self.analysis.proxy_height as usize;
        bilinear(mx, my, pw, ph, |px, py| self.makeup_proxy[py * pw + px])
    }

    pub(in crate::retouch) fn beard_protection(&self, x: f64, y: f64) -> f32 {
        if !self.is_beard_protect_enabled() {
            return 0.;
        }
        self.semantic_point(x, y).interpolate(|i| f32::from(self.beard_proxy[i]) / 255.)
    }

    pub(in crate::retouch::features) fn allowed(&self, x: f64, y: f64, roi: Roi) -> f32 {
        let source = self.output_to_warped_source(x, y);
        let point = self.point_at_source(source);
        let slot = roi.slot;
        let coverage = || point.mask(slot, roi.semantic);
        match roi.mode {
            MaskMode::Standard
            | MaskMode::StrictMole
            | MaskMode::BlemishVisibleEyeSafe
            | MaskMode::FaceSkinNoMakeupProtect => point.standard(roi, coverage(), source),
            MaskMode::EyeSclera => point.sclera_gate(slot, coverage()).0,
            MaskMode::UpperEyelidOnly => point.upper_eyelid(slot, coverage(), source),
            MaskMode::EyelidCrease => {
                let excl = point.max_mask(slot, &[Sem::EyeWhite, Sem::Iris, Sem::Brows]);
                let skin = coverage().max(point.mask(slot, Sem::AllFace as usize));
                (skin * (1.0 - (excl * 1.35).clamp(0.0, 1.0))).clamp(0.0, 1.0)
            }
            MaskMode::IncludeLips => {
                let lips = point.max_mask(slot, &[Sem::Lips, Sem::Teeth]);
                let hair = point.mask(slot, Sem::Hair as usize);
                (coverage().max(lips) * (1.0 - hair)).clamp(0.0, 1.0)
            }
            MaskMode::MakeupRemoval => {
                let strict = point.max_mask(
                    slot,
                    &[Sem::EyeWhite, Sem::Iris, Sem::Teeth, Sem::OralCavity],
                );
                let eyes = point.mask(slot, Sem::Eyes as usize);
                let excl = (strict * 1.25).max(eyes * 0.90).clamp(0.0, 1.0);
                let hair = point.mask(slot, Sem::Hair as usize);
                (coverage() * (1.0 - excl) * (1.0 - hair)).clamp(0.0, 1.0)
            }
            MaskMode::HairHalo | MaskMode::HairPersonHalo => {
                let owner_excl = if roi.mode == MaskMode::HairHalo {
                    point
                        .max_mask(slot, &HAIR_HALO_GATE_EXCLUSION)
                        .max(point.mask(slot, Sem::Clothes as usize))
                } else {
                    point.max_mask(slot, &HAIR_PERSON_HALO_GATE_EXCLUSION)
                };
                let excl = owner_excl.max(point.others(slot));
                (coverage() * (1.0 - (excl * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0)
            }
            MaskMode::TeethDilated(_)
            | MaskMode::HairDilated(_)
            | MaskMode::HairGloss
            | MaskMode::HairGray
            | MaskMode::HairColorUnify => coverage().clamp(0.0, 1.0),
            MaskMode::FootLowerLegClean(side) => point.foot_lower_leg(slot, side),
            MaskMode::ArmpitFold => {
                if point.armpit_allowed(slot) {
                    coverage()
                } else {
                    0.0
                }
            }
            MaskMode::ClavicleChest => {
                if point.clavicle_parts(slot).0 {
                    coverage()
                } else {
                    0.0
                }
            }
            // Preserve the soft model guide. The native output has a separate veto.
            MaskMode::StretchMarks => coverage(),
            MaskMode::BodyBlemish => point.body_blemish(slot),
            MaskMode::BodySkinFillInkHoles => point.exclude_face(slot, coverage()),
            MaskMode::NeckSkinClean => {
                let excl = point
                    .max_mask(slot, &[Sem::Hair, Sem::Clothes, Sem::AllFace])
                    .max(point.others(slot));
                (coverage() * (1.0 - smoothstep(0.08, 0.45, excl))).clamp(0.0, 1.0)
            }
            MaskMode::BodySkinClean | MaskMode::BodySkinUnify => point.body_skin(slot, roi.mode),
            MaskMode::FaceRefClean => {
                let face = point.mask(slot, Sem::AllFace as usize);
                let hair = point.mask(slot, Sem::Hair as usize);
                let v = (face * (1.0 - hair).clamp(0.0, 1.0)).clamp(0.0, 1.0);
                if v < 0.05 {
                    0.0
                } else {
                    v
                }
            }
        }
    }
}

impl SemanticPoint<'_> {
    /// Categorical decisions use the nearest proxy cell, with ties to the right and bottom.
    fn nearest_corner(&self) -> usize {
        usize::from(self.tx >= 0.5) + 2 * usize::from(self.ty >= 0.5)
    }

    fn nearest_index(&self) -> usize {
        self.indices[self.nearest_corner()]
    }

    fn interpolate(&self, sample: impl Fn(usize) -> f32) -> f32 {
        let [a, b, c, d] = self.indices;
        bilinear_mix_f32(sample(a), sample(b), sample(c), sample(d), self.tx, self.ty)
    }

    /// Background is shared for sparse banks. Legacy dense banks carry a
    /// background channel per slot, so retain the requested owner's value.
    pub(in crate::retouch::features) fn mask(&self, slot: usize, semantic: usize) -> f32 {
        if semantic == Sem::Background.as_usize() && !self.context.background.is_empty() {
            return self.interpolate(|p| self.context.background[p] as f32 / 255.0);
        }
        self.interpolate(|p| self.context.slot_pixel(p, slot)[semantic] as f32 / 255.0)
    }

    /// Interpolate each channel first. Facial protection uses the opposite order.
    pub(in crate::retouch::features) fn max_mask(&self, slot: usize, channels: &[Sem]) -> f32 {
        channels
            .iter()
            .map(|s| self.mask(slot, s.as_usize()))
            .fold(0.0, f32::max)
    }

    fn fine_value(&self, slot: usize, part: FineSemantic) -> Option<f32> {
        let fine = self.context.fine_view(slot)?;
        Some(self.interpolate(|p| fine.sample(p, part) as f32 / 255.0))
    }

    pub(in crate::retouch::features) fn fine_mask(&self, slot: usize, part: FineSemantic) -> f32 {
        self.fine_value(slot, part).unwrap_or(0.0)
    }

    pub(in crate::retouch::features) fn others(&self, exclude_slot: usize) -> f32 {
        (0..self.context.slot_count())
            .filter(|&s| s != exclude_slot)
            .map(|s| self.mask(s, Sem::WholePerson.as_usize()))
            .fold(0.0, f32::max)
    }

    fn exclude_face(&self, slot: usize, skin: f32) -> f32 {
        let face = self.mask(slot, Sem::AllFace as usize);
        (skin * (1.0 - (face * 1.25).clamp(0.0, 1.0))).clamp(0.0, 1.0)
    }

    pub(in crate::retouch::features) fn garment(&self, planes: &[[u8; 3]]) -> [u8; 3] {
        if planes[self.nearest_index()][0] == 0 {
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

    #[cfg(test)]
    pub(in crate::retouch::features) fn makeup_protection(&self) -> f32 {
        if self.context.is_makeup_protect_enabled() {
            self.interpolate(|p| self.context.makeup_proxy[p])
        } else {
            0.0
        }
    }
}
