//! Bound HeadNarrow and FaceLift independently. Coordinates in the surgery
//! plan are normalized inverse displacements, not full-source pixel offsets.
use super::{
    draw_with_guard, margin, sample, taper_contact_motion, FaceSurgeryMesh, PhotoAnalysis,
    SemanticWarpGuard, MAX_FIELD_EDGE,
};
use crate::geometry::edt_sq_2d;
use crate::warp::dense::{
    face_field_dims, jacobian::enforce_corner_fold_and_convergence_guard_with_pin, DenseWarpField,
    LiftLimits,
};
use anyhow::Result;
use image::{GrayImage, Luma};
use pm_render_contract::semantics::LocalToneSemantic as Sem;

pub(super) struct LiftComparison<'a> {
    requested: Vec<f32>,
    size: [u32; 2],
    limits: Option<&'a LiftLimits>,
}

impl<'a> LiftComparison<'a> {
    pub(super) fn new(
        limits: Option<&'a LiftLimits>,
        size: [u32; 2],
        requested: Option<Vec<f32>>,
    ) -> Self {
        Self {
            requested: requested
                .unwrap_or_else(|| vec![0.; size[0] as usize * size[1] as usize * 2]),
            size,
            limits,
        }
    }

    /// Use the same accepted mesh and the same correction as the reference.
    /// Re-selecting mesh amplitude from the requested field would implicitly
    /// change HeadNarrow strength whenever the user moved FaceLift.
    pub(super) fn advance(
        &mut self,
        uncorrected: Option<&[f32]>,
        accepted: &[f32],
        mesh: &FaceSurgeryMesh,
        guard: &SemanticWarpGuard,
    ) {
        let [w, h] = self.size;
        let mut requested = draw_with_guard(&self.requested, mesh, w, h, Some(guard));
        taper_contact_motion(
            &self.requested,
            &mut requested,
            w as usize,
            h as usize,
            mesh,
        );
        if let Some(reference) = uncorrected {
            for ((v, &a), &b) in requested.iter_mut().zip(reference).zip(accepted) {
                if a != b {
                    *v = b + (*v - a);
                }
            }
        }
        self.requested = requested;
    }

    pub(super) fn finish(
        mut self,
        base: Vec<f32>,
        after: Option<&[f32]>,
        excluded: Option<&ExcludedFaces>,
    ) -> Result<Vec<f32>> {
        let [w, h] = self.size;
        if let Some(limits) = self.limits {
            let [sx, sy] = limits.grid_size().map(|n| n as f32);
            for (i, (dst, src)) in self
                .requested
                .chunks_exact_mut(2)
                .zip(base.chunks_exact(2))
                .enumerate()
            {
                if dst == src {
                    continue;
                }
                // Test the strand at its location in the nonzero reference
                // map. Convert both endpoints to the same guard lattice.
                let q = [
                    ((i as u32 % w) as f32 + 0.5) / w as f32 + src[0],
                    ((i as u32 / w) as f32 + 0.5) / h as f32 + src[1],
                ];
                let delta = [dst[0] - src[0], dst[1] - src[1]];
                let keep = limits.limit(
                    [q[0] * sx - 0.5, q[1] * sy - 0.5],
                    [delta[0] * sx, delta[1] * sy],
                );
                if keep < 1.0 {
                    dst[0] = src[0] + keep * delta[0];
                    dst[1] = src[1] + keep * delta[1];
                }
            }
            if let Some(after) = after {
                pin_sampled_strands(&mut self.requested, &base, after, self.size, limits);
            }
        }
        if let Some(excluded) = excluded {
            excluded.protect(&mut self.requested, self.size);
        }
        margin::accept_lift(base, self.requested, after, self.size)
    }
}

/// The after-layer shader samples four texels of the preceding map. If
/// their interpolation lands on a protected strand in A, preserve all four
/// contributors, then recheck the complete field and its cell corners.
fn pin_sampled_strands(
    requested: &mut [f32],
    base: &[f32],
    after: &[f32],
    [w, h]: [u32; 2],
    limits: &LiftLimits,
) {
    let [sx, sy] = limits.grid_size().map(|n| n as f32);
    for (i, motion) in after.chunks_exact(2).enumerate() {
        if motion[0] == 0. && motion[1] == 0. {
            continue;
        }
        let uv = [
            ((i as u32 % w) as f32 + 0.5) / w as f32 + motion[0],
            ((i as u32 / w) as f32 + 0.5) / h as f32 + motion[1],
        ];
        let reference = sample(base, w, h, uv);
        let q = [
            (uv[0] + reference[0]) * sx - 0.5,
            (uv[1] + reference[1]) * sy - 0.5,
        ];
        if !limits.pinned(q) {
            continue;
        }
        let x = ((uv[0] * w as f32 - 0.5) as u32).min(w - 1);
        let y = ((uv[1] * h as f32 - 0.5) as u32).min(h - 1);
        for row in y..=(y + 1).min(h - 1) {
            for col in x..=(x + 1).min(w - 1) {
                let k = 2 * (row * w + col) as usize;
                requested[k..k + 2].copy_from_slice(&base[k..k + 2]);
            }
        }
    }
}

/// Unselected and zero-role faces still provide occlusion evidence. Derive
/// the protection once at the face solver's resolution, never per mesh.
pub(super) struct ExcludedFaces {
    size: [usize; 2],
    room: Vec<f32>,
}

impl ExcludedFaces {
    pub(super) fn new(
        analysis: &PhotoAnalysis,
        active: Option<usize>,
        scales: Option<&[(usize, f32)]>,
    ) -> Option<Self> {
        let skipped: Vec<_> = analysis
            .context
            .faces
            .iter()
            .enumerate()
            .filter(|(i, _)| !crate::warp::dense::face_participates(*i, active, scales))
            .collect();
        if skipped.is_empty() {
            return None;
        }
        let [sw, sh] = [analysis.source_width, analysis.source_height];
        let (w, h) = face_field_dims(sw, sh, MAX_FIELD_EDGE);
        let mut core = GrayImage::new(w, h);
        let owners = analysis.slot_faces();
        let bank = analysis.bank();
        let [pw, ph] = [
            analysis.proxy_width as usize,
            analysis.proxy_height as usize,
        ];
        for (index, face) in skipped {
            let mut observed = false;
            if let Some(bank) = bank {
                for (slot, &owner) in owners.iter().take(bank.slots()).enumerate() {
                    if owner != index as i32 {
                        continue;
                    }
                    let [l, t, r, b] = bank.rect(slot);
                    for y in t..b {
                        for x in l..r {
                            let p = bank.slot(y * pw + x, slot);
                            let coverage = p[Sem::AllFace as usize]
                                .max(p[Sem::FaceSkin as usize])
                                .max(p[Sem::Hair as usize])
                                .max(p[Sem::WholePerson as usize]);
                            if coverage >= 128 {
                                let gx = (2 * x + 1) * w as usize / (2 * pw);
                                let gy = (2 * y + 1) * h as usize / (2 * ph);
                                core.put_pixel(gx as u32, gy as u32, Luma([255]));
                                observed = true;
                            }
                        }
                    }
                }
            }
            if !observed {
                let [l, t, r, b] = face.bbox;
                let sx = w as f32 / sw as f32;
                let sy = h as f32 / sh as f32;
                for y in (t * sy) as u32..((b * sy).ceil() as u32).min(h) {
                    for x in (l * sx) as u32..((r * sx).ceil() as u32).min(w) {
                        core.put_pixel(x, y, Luma([255]));
                    }
                }
            }
        }
        let mut room = edt_sq_2d(&core);
        let pad = std::f32::consts::SQRT_2 + 2. * (w as f32 / sw as f32).max(h as f32 / sh as f32);
        for value in &mut room {
            *value = (value.sqrt() - pad).max(0.);
        }
        Some(Self {
            size: [w as usize, h as usize],
            room,
        })
    }

    pub(super) fn protect(&self, field: &mut [f32], [w, h]: [u32; 2]) {
        self.constrain(field, [w, h], [1., 1.], None);
    }

    pub(super) fn protect_source_pixels(&self, field: &mut DenseWarpField) {
        let [w, h] = [field.width, field.height];
        let unit = [field.source_width as f32, field.source_height as f32];
        let mut pins = vec![0u8; w as usize * h as usize];
        if self.constrain(&mut field.xy, [w, h], unit, Some(&mut pins)) {
            enforce_corner_fold_and_convergence_guard_with_pin(
                &mut field.xy,
                w as usize,
                h as usize,
                unit[0] / w as f32,
                unit[1] / h as f32,
                Some(&pins),
            );
        }
    }

    fn constrain(
        &self,
        field: &mut [f32],
        [w, h]: [u32; 2],
        unit: [f32; 2],
        mut pins: Option<&mut [u8]>,
    ) -> bool {
        let [sx, sy] = self.size;
        let scale = [sx as f32 / unit[0], sy as f32 / unit[1]];
        let mut changed = false;
        for (i, d) in field.chunks_exact_mut(2).enumerate() {
            if pins.is_none() && d[0] == 0. && d[1] == 0. {
                continue;
            }
            let x = ((2 * (i % w as usize) + 1) * sx) / (2 * w as usize);
            let y = ((2 * (i / w as usize) + 1) * sy) / (2 * h as usize);
            let limit = 0.68 * self.room[y * sx + x];
            if let Some(pin) = &mut pins {
                pin[i] = u8::from(limit == 0.);
            }
            if d[0] == 0. && d[1] == 0. {
                continue;
            }
            let length = (d[0] * scale[0]).hypot(d[1] * scale[1]);
            if length > limit {
                d[0] *= limit / length;
                d[1] *= limit / length;
                changed = true;
            }
        }
        changed
    }
}
