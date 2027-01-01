//! Face protection and eye gates share a point but retain their distinct thresholds.
use super::{
    Context, MaskMode, Roi, Sem, SemanticPoint, FACIAL_FEATURE_PROTECTION, HANDS_AND_FOREARMS,
};
use crate::retouch::dsp::smoothstep;
use crate::retouch::features::bounds::BoundsClass;
use crate::retouch::features::rois::eye_sclera_and_iris_core;

const EYE_SCLERA_EXCLUSION: [Sem; 4] = [Sem::FaceSkin, Sem::Hair, Sem::Brows, Sem::Background];
const UPPER_EYELID_EXCLUSION: [Sem; 4] = [Sem::Eyes, Sem::EyeWhite, Sem::Iris, Sem::Brows];

impl Context {
    pub(in crate::retouch::features) fn face_for_slot(&self, slot: usize) -> Option<&pm_ai::Face> {
        let id = usize::try_from(*self.slot_faces.get(slot)?).ok()?;
        self.analysis.context.faces.get(id)
    }

    fn eyelash_protection(&self, slot: usize, source: [f64; 2]) -> f32 {
        let Some(face) = self.face_for_slot(slot) else {
            return 0.0;
        };
        let landmarks = face
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() >= pm_ai::anatomy::lm194::BASE_142)
            .or_else(|| {
                (face.landmarks.len() == pm_ai::anatomy::lm106::COUNT)
                    .then_some(face.landmarks.as_slice())
            });
        landmarks.map_or(0.0, |points| {
            crate::retouch::guards::eyelash_rim_protection_at_source_point(
                points,
                source.map(|v| v as f32),
            )
        })
    }

    pub(in crate::retouch::features) fn face_occluders(
        &self,
        [l, t, r, b]: [usize; 4],
    ) -> Vec<usize> {
        let overlaps = |[x0, y0, x1, y1]: [usize; 4]| {
            x0 < x1 && y0 < y1 && x0 < r && y0 < b && x1 > l && y1 > t
        };
        (0..self.slot_count())
            .filter(|&s| {
                let clothes = self.owner_bounds[s].rect(BoundsClass::Clothes).edges();
                let hair = self.owner_bounds[s].rect(BoundsClass::Hair).edges();
                overlaps(hair)
                    || overlaps(clothes)
                    || self.analysis.fine_masks[s]
                        .as_ref()
                        .is_some_and(|m| overlaps(m.rect.map(|v| v as usize)))
            })
            .collect()
    }

    pub(in crate::retouch::features) fn face_occlusion_pixel(
        &self,
        slot: usize,
        candidates: &[usize],
        p: usize,
    ) -> f32 {
        let (mut own_arm, mut other) = (0u8, 0u8);
        for &s in candidates {
            let pixel = self.slot_pixel(p, s);
            other = other
                .max(pixel[Sem::Hair as usize])
                .max(pixel[Sem::Clothes as usize]);
            if let Some(fine) = self.fine_view(s) {
                let arm = fine.max(p, &HANDS_AND_FOREARMS);
                if s == slot {
                    own_arm = arm;
                } else {
                    other = other.max(arm);
                }
            }
        }
        // Each part is already person-limited. Require stronger local evidence across owners.
        smoothstep(0.50, 0.90, own_arm as f32 / 255.0).max(smoothstep(
            0.70,
            0.95,
            other as f32 / 255.0,
        ))
    }
}

impl SemanticPoint<'_> {
    pub(super) fn standard(&self, roi: Roi, m: f32, source: [f64; 2]) -> f32 {
        let slot = roi.slot;
        if roi.iris && self.mask(slot, Sem::Iris as usize) > 0.0 {
            return 0.0;
        }
        if roi.semantic == Sem::BodySkin as usize {
            return self.exclude_face(slot, m);
        }
        if roi.semantic != Sem::FaceSkin as usize && roi.semantic != Sem::AllSkin as usize {
            return m;
        }
        let raw_prot = self.protection(slot);
        let scale = if roi.mode == MaskMode::StrictMole {
            2.0
        } else {
            1.35
        };
        let mut prot = (raw_prot * scale).clamp(0.0, 1.0);
        if roi.mode == MaskMode::BlemishVisibleEyeSafe {
            if raw_prot >= 0.30 {
                return 0.0;
            }
            let lash = self.context.eyelash_protection(slot, source);
            if lash >= 0.35 {
                return 0.0;
            }
            let w = self.context.analysis.proxy_width as usize;
            let [first, _, _, last] = self.indices;
            let candidates =
                self.context
                    .face_occluders([first % w, first / w, last % w + 1, last / w + 1]);
            prot = prot
                .max(lash)
                .max(self.interpolate(|p| self.context.face_occlusion_pixel(slot, &candidates, p)));
        }
        (m * (1.0 - prot)).clamp(0.0, 1.0)
    }

    pub(in crate::retouch::features) fn eye_sclera_and_iris(&self, slot: usize) -> (f32, f32) {
        self.sclera_gate(slot, self.mask(slot, Sem::EyeWhite as usize))
    }

    pub(super) fn sclera_gate(&self, slot: usize, base: f32) -> (f32, f32) {
        eye_sclera_and_iris_core(
            base,
            self.mask(slot, Sem::Iris as usize),
            self.max_mask(slot, &EYE_SCLERA_EXCLUSION),
        )
    }

    pub(super) fn upper_eyelid(&self, slot: usize, m: f32, source: [f64; 2]) -> f32 {
        let Some(regions) = self.context.face_for_slot(slot).and_then(|f| f.regions) else {
            return 0.0;
        };
        let [sx, sy] = source.map(|v| v as f32);
        let mut band = 0.0f32;
        for [cx, cy, r] in [regions.eye_l, regions.eye_r] {
            if r <= 1.0 {
                continue;
            }
            let dx = (sx - cx).abs();
            let dy = sy - cy;
            let wx = 1.0 - smoothstep(1.25 * r, 1.60 * r, dx);
            let wy_top = smoothstep(-1.50 * r, -1.15 * r, dy);
            let wy_bot = 1.0 - smoothstep(-0.08 * r, 0.20 * r, dy);
            band = band.max(wx * wy_top * wy_bot);
        }
        if band <= 1e-4 {
            return 0.0;
        }
        let eye_excl = self.max_mask(slot, &UPPER_EYELID_EXCLUSION);
        let skin = m.max(self.mask(slot, Sem::AllFace as usize));
        (skin * band * (1.0 - (eye_excl * 1.35).clamp(0.0, 1.0))).clamp(0.0, 1.0)
    }

    pub(in crate::retouch::features) fn face_occlusion(
        &self,
        coverage: &impl Fn(usize) -> f32,
        half_extent: [f32; 2],
    ) -> f32 {
        let analysis = &self.context.analysis;
        let w = analysis.proxy_width as usize;
        let soft = self.interpolate(coverage);
        if soft >= 1.0 {
            return soft;
        }
        // Include proxy centers on cell boundaries despite f32 rounding of the offset and extent.
        let [rx, ry] = half_extent.map(|r| r as f64 + (1.0 + r as f64) * f32::EPSILON as f64);
        let cx = (self.indices[0] % w) as f64 + self.tx as f64;
        let cy = (self.indices[0] / w) as f64 + self.ty as f64;
        let x1 = ((cx + rx) as usize).min(w - 1);
        let y1 = ((cy + ry) as usize).min(analysis.proxy_height as usize - 1);
        for y in (cy - ry).ceil() as usize..=y1 {
            for x in (cx - rx).ceil() as usize..=x1 {
                if coverage(y * w + x) >= 1.0 {
                    return 1.0;
                }
            }
        }
        soft
    }

    /// Maximize the protected byte channels at each corner before interpolation.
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
}
