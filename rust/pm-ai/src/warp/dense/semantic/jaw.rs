//! Jaw destination support, contact distances and source-side rejection.
use super::coverage::{Feathered, WholeFace};
use super::evidence::{Evidence, Scale};
use super::{box_blur_f32, dilate_max_f32, smoothstep, PhotoAnalysis};
use crate::anatomy::{lm106, lm194};

/// The reference width is the smallest selected face, measured in grid pixels.
/// Return dilation and box blur radii in the same grid. Apply the blur twice.
fn silhouette_radii(reference_width_grid_px: f32) -> (usize, usize) {
    const DILATE_FROM_GRID_PX: f32 = 110.0;
    const SECOND_RADIUS_FROM_GRID_PX: f32 = 90.0;
    let dilation = usize::from(reference_width_grid_px >= DILATE_FROM_GRID_PX);
    let blur = if reference_width_grid_px >= SECOND_RADIUS_FROM_GRID_PX {
        2
    } else {
        1
    };
    (dilation, blur)
}

pub(super) struct Jaw {
    pub(super) face_slim_allow: Vec<f32>,
    pub(super) face_slim_pin: Vec<u8>,
    pub(super) jaw_keep: Vec<u8>,
    pub(super) lift_contact: Vec<u8>,
    pub(super) head_narrow_keep: Vec<f32>,
}

/// Intermediate distances also feed the source-side check, after eyewear preparation.
pub(super) struct JawSupport {
    organ_slim: Vec<f32>,
    pub(super) face_slim_bg_keep: Vec<f32>,
    clearance: Vec<f32>,
    bg_clearance: Vec<f32>,
    pin_radius: f32,
}

impl JawSupport {
    pub(super) fn build(
        raw: &mut Evidence,
        scale: Scale,
        soft: &Feathered,
        analysis: &PhotoAnalysis,
        active_face: Option<usize>,
    ) -> Self {
        let field_w = raw.width;
        let field_h = raw.height;
        let n = raw.width * raw.height;
        let Scale {
            max_dim,
            slim_ref_px,
            fscale_from_src,
            ..
        } = scale;
        // Crisp 1px-feathered organ lock for face slimming so small/medium faces never lose jaw
        // amplitude while eyes, brows, lips and teeth remain pinned.
        let mut organ_slim = raw.organ_lock.clone();
        box_blur_f32(&mut organ_slim, field_w, field_h, 1);
        for i in 0..n {
            organ_slim[i] = raw.organ_lock[i].max(organ_slim[i]).clamp(0.0, 1.0);
        }

        // Soft feather on organ lock so eyes/brows/lips/teeth stay 100% locked with zero hard crease.
        let org_r = ((max_dim * 0.008).round() as usize).clamp(2, 7);
        let mut org_blur = raw.organ_lock.clone();
        box_blur_f32(&mut org_blur, field_w, field_h, org_r);
        box_blur_f32(&mut org_blur, field_w, field_h, org_r);
        for i in 0..n {
            raw.organ_lock[i] = raw.organ_lock[i].max(org_blur[i] * 1.35).clamp(0.0, 1.0);
        }

        // This silhouette is shared with face fluency. It includes hair by design.
        // The additional FaceLift-only hair constraints are applied to its own displacement.
        let mut fg_bin = vec![0.0f32; n];
        for i in 0..n {
            let fg_any = raw.person_fg[i]
                .max(raw.face_core_map[i])
                .max(raw.neck_map[i])
                .max(raw.hair_map[i]);
            fg_bin[i] = smoothstep(0.15, 0.55, fg_any);
        }

        // Use the smallest face width without the average-width floor.
        let (bg_dil_r, bg_blur_r) = silhouette_radii(slim_ref_px);
        let mut face_slim_bg_keep = dilate_max_f32(&fg_bin, field_w, field_h, bg_dil_r);
        box_blur_f32(&mut face_slim_bg_keep, field_w, field_h, bg_blur_r);
        box_blur_f32(&mut face_slim_bg_keep, field_w, field_h, bg_blur_r);

        // A fingertip touching the jaw may be classified as a sleeve, and an object
        // in front of the neck as background. Keep the unblurred evidence near neck
        // skin, without freezing the bare cheek/background silhouette or adjacent hair.
        let neck_reach = (slim_ref_px * 0.035).round().clamp(2.0, 6.0) as usize;
        let neck_neighbor = dilate_max_f32(&raw.neck_map, field_w, field_h, neck_reach);
        let mut neck_bg = image::GrayImage::new(field_w as u32, field_h as u32);
        // A bare cheek meeting the neck in profile is not a foreground
        // object. Background locks belong under the central chin, not at the
        // outer jaw angle. Restrict them to that neighborhood in face space.
        let chin_zones: Vec<_> = analysis
            .context
            .faces
            .iter()
            .enumerate()
            .filter_map(|(slot, face)| {
                if active_face.is_some_and(|selected| selected != slot) {
                    return None;
                }
                let chin = face
                    .landmarks_194
                    .as_ref()
                    .and_then(|p| p.get(lm194::CHIN_TIP))
                    .or_else(|| face.landmarks.get(lm106::CHIN_TIP))?;
                let r = (face.bbox[2] - face.bbox[0]) * fscale_from_src * 0.23;
                Some((
                    chin[0] * fscale_from_src,
                    chin[1] * field_h as f32 / analysis.source_height.max(1) as f32,
                    r * r,
                ))
            })
            .collect();
        let rigid = image::GrayImage::from_fn(field_w as u32, field_h as u32, |x, y| {
            let i = y as usize * field_w + x as usize;
            let contact =
                neck_neighbor[i] > 0.25 && raw.face_skin_map[i] < 0.40 && raw.hair_map[i] < 0.30;
            // Clothing can overlap the neck. Require evidence of a hand to extend its pin.
            let object = contact
                && soft.true_hand_blur[i] > 0.02
                && (raw.clothes_map[i] > 0.3 || raw.solid_guard_map[i] > 0.3);
            if contact
                && soft.true_hand_blur[i] < 0.02
                && raw.bg_map[i] > 0.30
                && chin_zones
                    .iter()
                    .any(|&(cx, cy, r2)| (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2) <= r2)
            {
                neck_bg.put_pixel(x, y, image::Luma([255]));
            }
            image::Luma([if raw.true_hand_map[i] > 0.15 || object {
                255
            } else {
                0
            }])
        });
        // Smooth decay before the contact is important. A hard cut in the middle of
        // a full-strength jaw vector can fold the field or produce a visible notch.
        let clearance = crate::geometry::edt_sq_2d(&rigid);
        let bg_clearance = crate::geometry::edt_sq_2d(&neck_bg);
        let pin_radius = (slim_ref_px * 0.025).clamp(1.5, 3.0);

        Self {
            organ_slim,
            face_slim_bg_keep,
            clearance,
            bg_clearance,
            pin_radius,
        }
    }

    pub(super) fn destination(
        &self,
        raw: &Evidence,
        scale: Scale,
        soft: &Feathered,
        whole: &WholeFace,
        analysis: &PhotoAnalysis,
    ) -> Jaw {
        let field_w = raw.width;
        let field_h = raw.height;
        let n = raw.width * raw.height;
        let Scale {
            slim_ref_px,
            fcore_ref_px,
            ..
        } = scale;
        // A fingertip has a narrow convex tip. Give it twice the transition width
        // of the neck silhouette so a tapered cheek does not reverse direction.
        let taper = (slim_ref_px * 0.22).clamp(2.0, 36.0);
        let mut face_slim_pin = vec![0u8; n];
        let mut jaw_keep = vec![0u8; n];
        let mut lift_contact = vec![0u8; n];
        let mut head_narrow_keep = if field_w == (analysis.source_width / 4) as usize
            && field_h == (analysis.source_height / 4) as usize
        {
            // The 222 radius can change by 10%. Use the width-relative
            // face feather here, without the frame-relative lower bound
            // that would also damp the eyes of small, distant subjects.
            let radius = whole
                .radius
                .min((fcore_ref_px * 0.048).round().max(1.0) as usize);
            let mut allowed = whole.small_face_allow.clone();
            box_blur_f32(&mut allowed, field_w, field_h, radius);
            box_blur_f32(&mut allowed, field_w, field_h, radius);
            allowed
        } else {
            Vec::new()
        };
        let mut face_slim_allow = vec![0.0f32; n];
        for i in 0..n {
            let clothes_shield = 1.0
                - 0.92
                    * smoothstep(0.22, 0.80, soft.clothes_soft[i])
                    * (1.0 - raw.face_core_map[i] * 0.85);
            let pure_bg_damp = 1.0
                - 0.94
                    * smoothstep(0.45, 0.88, raw.bg_smooth[i])
                    * (1.0 - (raw.face_skin_map[i] * 2.0).clamp(0.0, 1.0));
            let distance = self.clearance[i].sqrt();
            let background_distance = self.bg_clearance[i].sqrt();
            face_slim_pin[i] = u8::from(background_distance <= self.pin_radius);
            lift_contact[i] = (255.
                * (1. - smoothstep(0., self.pin_radius + 0.055 * slim_ref_px, distance)))
            .round() as u8;
            let keep =
                smoothstep(self.pin_radius, self.pin_radius + taper, distance).min(smoothstep(
                    self.pin_radius,
                    self.pin_radius + taper * 0.5,
                    background_distance,
                ));
            let jaw_clear = smoothstep(
                self.pin_radius,
                self.pin_radius + 0.30 * slim_ref_px,
                distance,
            )
            .min(smoothstep(
                self.pin_radius,
                self.pin_radius + 0.23 * slim_ref_px,
                background_distance,
            ));
            if let Some(k) = head_narrow_keep.get_mut(i) {
                // Limit the softened halo to the existing footprint, so
                // pure background and previously pinned cells stay fixed.
                // A gridded foreground object can be labelled as background
                // at its rim and neck through the holes. Carry the contact
                // across the non-face interior without pinning exposed skin.
                let clear = smoothstep(
                    self.pin_radius + 0.23 * slim_ref_px,
                    self.pin_radius + 0.30 * slim_ref_px,
                    background_distance,
                );
                let head = smoothstep(0.05, 0.40, whole.face_tight_env[i].max(soft.hair_smooth[i]));
                *k = k
                    .min(jaw_clear)
                    .min(2.0 * whole.small_face_allow[i])
                    .min(head.max(clear));
            }
            let lift_clear = smoothstep(
                self.pin_radius,
                self.pin_radius + 0.23 * slim_ref_px,
                background_distance,
            );
            jaw_keep[i] =
                (255. * lift_clear * (1. - self.organ_slim[i]) * (1. - raw.glasses_map[i])).round()
                    as u8;
            face_slim_allow[i] = (keep
                * clothes_shield
                * (1.0 - self.organ_slim[i])
                * self.face_slim_bg_keep[i]
                * pure_bg_damp)
                .clamp(0.0, 1.0);
        }

        Jaw {
            face_slim_allow,
            face_slim_pin,
            jaw_keep,
            lift_contact,
            head_narrow_keep,
        }
    }

    pub(super) fn source(
        &self,
        raw: &Evidence,
        soft: &Feathered,
        glasses_lock: &[f32],
    ) -> Vec<f32> {
        let has_glasses = !glasses_lock.is_empty();
        let n = raw.width * raw.height;
        let mut face_slim_src_keep = vec![1.0f32; n];
        for i in 0..n {
            let clothes_src_k = if raw.clothes_map[i] > 0.22 {
                0.0
            } else {
                1.0 - smoothstep(0.08, 0.68, soft.clothes_soft[i])
            };
            let organ_src_k = 1.0 - smoothstep(0.12, 0.55, self.organ_slim[i]);
            let glass_src_k = if has_glasses {
                1.0 - glasses_lock[i]
            } else {
                1.0
            };
            let source_clear = smoothstep(
                0.0,
                self.pin_radius,
                self.clearance[i].min(self.bg_clearance[i]).sqrt(),
            );
            face_slim_src_keep[i] =
                (source_clear * clothes_src_k * organ_src_k * glass_src_k).clamp(0.0, 1.0);
        }

        face_slim_src_keep
    }
}
