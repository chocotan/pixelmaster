//! S4 attribution uses the protected global skin sample and the owner bank.
//! The S3 Lab median's independent organ veto must not alter this population.
use crate::uniforms::skin::SkinToneStats;
use pm_render_contract::semantics::{face_selection_coverage, Bank, LocalToneSemantic, PERSON_SLOTS};

#[derive(Default, Clone, Copy)]
struct OwnerSamples {
    sum: f64,
    count: u32,
    face_count: u32,
}

pub(super) struct SkinOwners([OwnerSamples; PERSON_SLOTS]);

impl Default for SkinOwners {
    fn default() -> Self {
        Self([OwnerSamples::default(); PERSON_SLOTS])
    }
}

impl SkinOwners {
    pub(super) fn add(&mut self, bank: Bank<'_>, pixel: usize, value: f64) {
        let mut owner = None;
        for index in 0..bank.slots() {
            let slot = bank.slot(pixel, index);
            let face = slot[LocalToneSemantic::FaceSkin.as_usize()];
            let neck = slot[LocalToneSemantic::NeckSkin.as_usize()];
            let body = slot[LocalToneSemantic::BodySkin.as_usize()];
            if face_selection_coverage(face, neck).max(body) <= 127 {
                continue;
            }
            if owner.is_some() {
                // Two people claim this location. Keep it in the global mean only.
                return;
            }
            owner = Some((index, face > 127));
        }
        if let Some((index, is_face)) = owner {
            let samples = &mut self.0[index];
            samples.sum += value;
            samples.count += 1;
            samples.face_count += u32::from(is_face);
        }
    }

    pub(super) fn means(self, global: f32) -> Option<[f32; PERSON_SLOTS]> {
        let mut qualified = 0;
        let means = self.0.map(|samples| {
            // A detached body or a few face pixels cannot establish an owner.
            if samples.face_count < SkinToneStats::MIN_SAMPLES {
                return global;
            }
            qualified += 1;
            (samples.sum / f64::from(samples.count)) as f32
        });
        (qualified >= 2).then_some(means)
    }
}
