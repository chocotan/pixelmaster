//! The 256 and 512 flow families deliberately use different support at the hairline.
use super::coverage::Feathered;
use super::evidence::{Evidence, Scale};
use super::sampling::gaussian_blur_f32;
use super::{dilate_max_f32, smoothstep};

pub(super) struct FlowMasks {
    pub(super) source_keep: Vec<f32>,
    pub(super) allow: Vec<f32>,
}

impl FlowMasks {
    pub(super) fn cheek(raw: &Evidence, scale: Scale) -> Self {
        let field_w = raw.width;
        let field_h = raw.height;
        let n = raw.width * raw.height;
        let Scale { slim_ref_px, .. } = scale;
        // Face-width-proportional cheek-zone mask (`cheek_zone_allow`) & source-occluder guard
        // (`cheek_src_keep`) for `face_smooth_flow`:
        // - Preserves strong, smooth amplitude across cheek/jaw skin and immediate contour edge
        //   without `contour_allow * soft.hair_smooth` double-damping.
        // - Uses unblurred pure-hair/pure-bg gating (before and outside a tight face-proportional
        //   feather ring after `cz_sigma`) so far hair and background stay strictly 0% leak while
        //   widened `cheek_solid_blur` / `cheek_clothes_blur` keep occluders smooth and fold-free.
        let cheek_skin_sigma = (slim_ref_px * 0.018).clamp(0.90, 3.0);
        let mut cheek_env = raw.face_skin_map.clone();
        gaussian_blur_f32(&mut cheek_env, field_w, field_h, cheek_skin_sigma);

        let cheek_solid_dil_r = ((slim_ref_px * 0.032).round() as usize).clamp(2, 6);
        let cheek_solid_sigma = (slim_ref_px * 0.040).clamp(2.2, 6.5);
        let mut cheek_solid_blur =
            dilate_max_f32(&raw.solid_guard_map, field_w, field_h, cheek_solid_dil_r);
        gaussian_blur_f32(&mut cheek_solid_blur, field_w, field_h, cheek_solid_sigma);

        let cheek_clothes_dil_r = ((slim_ref_px * 0.020).round() as usize).clamp(1, 4);
        let cheek_clothes_sigma = (slim_ref_px * 0.030).clamp(1.5, 5.0);
        let mut cheek_clothes_blur =
            dilate_max_f32(&raw.clothes_map, field_w, field_h, cheek_clothes_dil_r);
        gaussian_blur_f32(
            &mut cheek_clothes_blur,
            field_w,
            field_h,
            cheek_clothes_sigma,
        );

        let mut cheek_src_keep = vec![0.0f32; n];
        let mut cheek_zone_allow = vec![0.0f32; n];
        for i in 0..n {
            let solid_keep = if raw.solid_guard_map[i] > 0.15 {
                0.0
            } else {
                1.0 - smoothstep(0.02, 0.65, cheek_solid_blur[i])
            };
            let clothes_keep = if raw.clothes_map[i] > 0.20 {
                0.0
            } else {
                1.0 - smoothstep(0.04, 0.65, cheek_clothes_blur[i])
            };
            let organ_keep = 1.0 - smoothstep(0.18, 0.68, raw.organ_lock[i]);
            let src_k = (solid_keep * clothes_keep * organ_keep).clamp(0.0, 1.0);
            cheek_src_keep[i] = src_k;

            if src_k <= 1e-4 {
                continue;
            }
            let face_shield = (raw.face_skin_map[i] * 2.5).clamp(0.0, 1.0);
            let hair_pure = (raw.hair_map[i] * (1.0 - face_shield)).clamp(0.0, 1.0);
            let bg_pure = (raw.bg_map[i] * (1.0 - face_shield)).clamp(0.0, 1.0);
            let hair_keep = 1.0 - smoothstep(0.15, 0.55, hair_pure);
            let bg_keep = 1.0 - smoothstep(0.25, 0.70, bg_pure);
            let env_k = ((cheek_env[i] - 0.06) / 0.74).clamp(0.0, 1.0);
            let skin_k = env_k.max(smoothstep(0.18, 0.65, raw.face_skin_map[i]));
            cheek_zone_allow[i] = (skin_k * hair_keep * bg_keep * src_k).clamp(0.0, 1.0);
        }
        let cz_sigma = (slim_ref_px * 0.015).clamp(0.80, 2.4);
        gaussian_blur_f32(&mut cheek_zone_allow, field_w, field_h, cz_sigma);
        let ring_r = ((slim_ref_px * 0.016).round() as usize).clamp(1, 3);
        let face_ring = dilate_max_f32(&raw.face_skin_map, field_w, field_h, ring_r);
        for i in 0..n {
            if raw.solid_guard_map[i] > 0.15 || raw.clothes_map[i] > 0.20 {
                cheek_zone_allow[i] = 0.0;
                continue;
            }
            let ring_shield = (face_ring[i] * 2.5).clamp(0.0, 1.0);
            let hair_far = (raw.hair_map[i] * (1.0 - ring_shield)).clamp(0.0, 1.0);
            let bg_far = (raw.bg_map[i] * (1.0 - ring_shield)).clamp(0.0, 1.0);
            let far_keep =
                (1.0 - smoothstep(0.15, 0.55, hair_far)) * (1.0 - smoothstep(0.25, 0.70, bg_far));
            cheek_zone_allow[i] *= far_keep;
        }

        Self {
            source_keep: cheek_src_keep,
            allow: cheek_zone_allow,
        }
    }

    pub(super) fn fluency(
        raw: &Evidence,
        scale: Scale,
        soft: &Feathered,
        face_slim_bg_keep: &[f32],
        glasses_lock: &[f32],
    ) -> (Self, Vec<f32>) {
        let has_glasses = !glasses_lock.is_empty();
        let field_w = raw.width;
        let field_h = raw.height;
        let n = raw.width * raw.height;
        let Scale { slim_ref_px, .. } = scale;
        // Foreground-continuous contour-smoothing allow mask for 512² `face_fluency_flow`:
        // keeps cheek/jaw skin, neck, and the immediately adjacent hairline (scaled from
        // `raw.face_core_map`) movable so the jawline transitions cleanly with zero tearing/haloing,
        // while decaying pure outer hair to zero and strictly locking
        // hands/fingers, collars/clothes, inner organs, eyeglasses, and pure background.
        let mut f512_solid_raw = vec![0.0f32; n];
        for i in 0..n {
            f512_solid_raw[i] = raw.solid_guard_map[i].max(raw.true_hand_map[i]);
        }
        let f512_solid_dil_r = ((slim_ref_px * 0.014).round() as usize).clamp(1, 3);
        let f512_solid_sigma = (slim_ref_px * 0.024).clamp(1.2, 5.0);
        let mut f512_solid_blur =
            dilate_max_f32(&f512_solid_raw, field_w, field_h, f512_solid_dil_r);
        gaussian_blur_f32(&mut f512_solid_blur, field_w, field_h, f512_solid_sigma);

        let f512_clothes_dil_r = ((slim_ref_px * 0.010).round() as usize).clamp(1, 3);
        let f512_clothes_sigma = (slim_ref_px * 0.018).clamp(1.0, 3.5);
        let mut f512_clothes_blur =
            dilate_max_f32(&raw.clothes_map, field_w, field_h, f512_clothes_dil_r);
        gaussian_blur_f32(&mut f512_clothes_blur, field_w, field_h, f512_clothes_sigma);

        let f512_hair_dil_r = ((slim_ref_px * 0.035).round() as usize).clamp(1, 6);
        let f512_hair_sigma = (slim_ref_px * 0.032).clamp(1.2, 5.5);
        let mut f512_near_face =
            dilate_max_f32(&raw.face_core_map, field_w, field_h, f512_hair_dil_r);
        gaussian_blur_f32(&mut f512_near_face, field_w, field_h, f512_hair_sigma);

        let mut fluency_512_src_keep = vec![0.0f32; n];
        let mut fluency_512_allow = vec![0.0f32; n];
        for i in 0..n {
            let solid_k = if raw.solid_guard_map[i] > 0.15 || raw.true_hand_map[i] > 0.15 {
                0.0
            } else {
                1.0 - smoothstep(0.02, 0.55, f512_solid_blur[i])
            };
            let clothes_k = if raw.clothes_map[i] > 0.25 {
                0.0
            } else {
                1.0 - smoothstep(0.06, 0.65, f512_clothes_blur[i])
            };
            let organ_k = 1.0 - smoothstep(0.18, 0.68, raw.organ_lock[i]);
            let glass_k = if has_glasses {
                1.0 - glasses_lock[i]
            } else {
                1.0
            };
            let src_k = (solid_k * clothes_k * organ_k * glass_k).clamp(0.0, 1.0);
            fluency_512_src_keep[i] = src_k;
            if src_k <= 1e-4 {
                continue;
            }
            let pure_bg_damp = 1.0
                - 0.94
                    * smoothstep(0.45, 0.88, raw.bg_smooth[i])
                    * (1.0 - (raw.face_skin_map[i] * 2.0).clamp(0.0, 1.0));
            let face_or_neck = (raw.face_skin_map[i] * 2.0)
                .max(raw.face_core_map[i] * 1.5)
                .max(raw.neck_map[i] * 1.5)
                .clamp(0.0, 1.0);
            let hair_outer_raw =
                (raw.hair_map[i].max(soft.hair_smooth[i]) * (1.0 - face_or_neck)).clamp(0.0, 1.0);
            let near_hair_keep = smoothstep(0.06, 0.55, f512_near_face[i]);
            let hair_outer_damp =
                1.0 - smoothstep(0.15, 0.55, hair_outer_raw) * (1.0 - near_hair_keep);
            fluency_512_allow[i] =
                (face_slim_bg_keep[i] * pure_bg_damp * hair_outer_damp * src_k).clamp(0.0, 1.0);
        }

        (
            Self {
                source_keep: fluency_512_src_keep,
                allow: fluency_512_allow,
            },
            f512_solid_raw,
        )
    }
}
