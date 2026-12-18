use pm_render_contract::math::bilinear_mix_f32;
use pm_render_contract::semantics::{
    LocalToneSemantic, BANK_STRIDE, HAIR_HALO_GATE_EXCLUSION, HAIR_PERSON_HALO_GATE_EXCLUSION,
    PERSON_SLOTS, SEMANTICS_PER_SLOT,
};
pub(super) use pm_render_contract::semantics::FACE_PROTECTION as FACIAL_FEATURE_PROTECTION;

use super::face_eye::eye_sclera_and_iris_core;
use crate::retouch::dsp::{bilinear, smoothstep};
use crate::retouch::features::{Context, MaskMode, Roi};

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

    // x/y are output pixel indices in the full canvas, including region origin.
    pub(crate) fn mask(&self, x: f64, y: f64, slot: usize, semantic: usize) -> f32 {
        let a = &self.analysis;
        let xy = self.output_to_warped_source(x, y);
        let mx = xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5;
        let my = xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5;
        let bank = a.local_tone_bank.as_deref().unwrap();
        let w = a.proxy_width as usize;
        bilinear(mx, my, w, a.proxy_height as usize, |px, py| {
            bank[(py * w + px) * BANK_STRIDE + slot * SEMANTICS_PER_SLOT + semantic] as f32 / 255.0
        })
    }

    pub(in crate::retouch::features) fn protection(&self, x: f64, y: f64, slot: usize) -> f32 {
        let a = &self.analysis;
        let xy = self.output_to_warped_source(x, y);
        let mx = xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5;
        let my = xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5;
        let bank = a.local_tone_bank.as_deref().unwrap();
        let w = a.proxy_width as usize;
        bilinear(mx, my, w, a.proxy_height as usize, |px, py| {
            let base = (py * w + px) * BANK_STRIDE + slot * SEMANTICS_PER_SLOT;
            let mut p = 0u8;
            for semantic in FACIAL_FEATURE_PROTECTION {
                p = p.max(bank[base + semantic.as_usize()]);
            }
            p as f32 / 255.0
        })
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
        (0..PERSON_SLOTS)
            .filter(|&s| s != exclude_slot)
            .fold(0.0f32, |acc, s| {
                acc.max(self.mask(x, y, s, LocalToneSemantic::WholePerson.as_usize()))
            })
    }

    pub(in crate::retouch::features) fn allowed(&self, x: f64, y: f64, roi: Roi) -> f32 {
        if matches!(
            roi.mode,
            MaskMode::Standard
                | MaskMode::StrictMole
                | MaskMode::BlemishEyeSafe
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
                let scale = if roi.mode == MaskMode::StrictMole { 2.0 } else { 1.35 };
                let prot = (point.protection(roi.slot) * scale).clamp(0.0, 1.0);
                let mp = if roi.mode == MaskMode::FaceSkinNoMakeupProtect {
                    0.0
                } else {
                    point.makeup_protection()
                };
                (m * (1.0 - prot) * (1.0 - mp)).clamp(0.0, 1.0)
            } else {
                m
            };
        }
        let mut m = self.mask(x, y, roi.slot, roi.semantic);
        match roi.mode {
            MaskMode::IncludeLips => {
                // Lip wrinkle model (cw) uses face_seg mask that includes lips while excluding background.
                let lips = self
                    .mask(x, y, roi.slot, LocalToneSemantic::Lips as usize)
                    .max(self.mask(x, y, roi.slot, LocalToneSemantic::Teeth as usize));
                m = m.max(lips);
                m.clamp(0.0, 1.0)
            }
            MaskMode::TeethDilated(_) | MaskMode::HairDilated(_) => m.clamp(0.0, 1.0),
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
                let face_id = self.analysis.slot_faces.get(roi.slot).copied().unwrap_or(-1);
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
            MaskMode::Standard
            | MaskMode::StrictMole
            | MaskMode::BlemishEyeSafe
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
    fn interpolate(&self, sample: impl Fn(usize) -> f32) -> f32 {
        let [a, b, c, d] = self.indices;
        bilinear_mix_f32(sample(a), sample(b), sample(c), sample(d), self.tx, self.ty)
    }

    pub(in crate::retouch::features) fn mask(&self, slot: usize, semantic: usize) -> f32 {
        let bank = self.context.analysis.local_tone_bank.as_deref().unwrap();
        self.interpolate(|p| {
            bank[p * BANK_STRIDE + slot * SEMANTICS_PER_SLOT + semantic] as f32 / 255.0
        })
    }

    pub(in crate::retouch::features) fn protection(&self, slot: usize) -> f32 {
        let bank = self.context.analysis.local_tone_bank.as_deref().unwrap();
        self.interpolate(|p| {
            let base = p * BANK_STRIDE + slot * SEMANTICS_PER_SLOT;
            FACIAL_FEATURE_PROTECTION
                .into_iter()
                .map(|semantic| bank[base + semantic.as_usize()])
                .max()
                .unwrap() as f32
                / 255.0
        })
    }

    pub(in crate::retouch::features) fn makeup_protection(&self) -> f32 {
        if self.context.is_makeup_protect_enabled() {
            self.interpolate(|p| self.context.makeup_proxy[p])
        } else {
            0.0
        }
    }
}
