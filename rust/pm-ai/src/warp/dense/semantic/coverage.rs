//! Shared occlusion evidence and the distinct contour and whole-face boundaries.
use super::evidence::{Evidence, Scale};
use super::sampling::gaussian_blur_f32;
use super::{box_blur_f32, dilate_max_f32, smoothstep};

pub(super) struct Feathered {
    pub(super) solid_blur: Vec<f32>,
    pub(super) true_hand_blur: Vec<f32>,
    pub(super) hand_occ_keep: Vec<f32>,
    pub(super) clothes_soft: Vec<f32>,
    pub(super) hair_smooth: Vec<f32>,

    pub(super) hand_pin_mask: Vec<u8>,
    pub(super) has_hand_pin: bool,
    tight_r: usize,
}

pub(super) struct WholeFace {
    pub(super) small_face_allow: Vec<f32>,
    pub(super) face_tight_env: Vec<f32>,

    pub(super) radius: usize,
}

impl Feathered {
    pub(super) fn build(raw: &mut Evidence, scale: Scale) -> Self {
        let field_w = raw.width;
        let field_h = raw.height;
        let n = raw.width * raw.height;
        let Scale {
            max_dim,
            face_ref_px,
            slim_ref_px,
            ..
        } = scale;
        let tight_r = ((face_ref_px * 0.018)
            .clamp(max_dim * 0.004, max_dim * 0.008)
            .round() as usize)
            .clamp(1, 5);
        let solid_r = ((max_dim * 0.010).round() as usize).clamp(2, 9);
        let mut solid_blur = raw.solid_guard_map.clone();
        box_blur_f32(&mut solid_blur, field_w, field_h, solid_r);
        box_blur_f32(&mut solid_blur, field_w, field_h, solid_r);

        // Dedicated true-hand/forearm shield from `fine_masks` + `local_mask` (classes 5/6):
        // never cancelled by `raw.face_core_map` so fingers resting on cheeks stay strictly rigid.
        let true_hand_dil_r = ((max_dim * 0.004).round() as usize).clamp(1, 3);
        let mut true_hand_blur =
            dilate_max_f32(&raw.true_hand_map, field_w, field_h, true_hand_dil_r);
        let true_hand_blur_r = ((max_dim * 0.006).round() as usize).clamp(1, 5);
        box_blur_f32(&mut true_hand_blur, field_w, field_h, true_hand_blur_r);

        // Face-width-proportional smooth hand/solid-occluder pre-taper (`hand_occ_keep`):
        // Never cancelled by `raw.face_core_map` so adjacent cheek displacement decays C1-smoothly
        // to 0 BEFORE reaching the hand boundary (`|du/dx| < 0.65`), preventing both source-side
        // finger pull-in and sharp Jacobian fold cliffs.
        let hand_occ_dil_r = ((slim_ref_px * 0.016).round() as usize).clamp(1, 5);
        let hand_occ_sigma = (slim_ref_px * 0.064).clamp(2.5, 26.0);
        let mut hand_occ_blur =
            dilate_max_f32(&raw.solid_guard_map, field_w, field_h, hand_occ_dil_r);
        gaussian_blur_f32(&mut hand_occ_blur, field_w, field_h, hand_occ_sigma);
        let mut hand_occ_keep = vec![1.0f32; n];
        let mut hand_pin_mask = vec![0u8; n];
        let mut has_hand_pin = false;
        for i in 0..n {
            if raw.solid_guard_map[i] > 0.15 || raw.true_hand_map[i] > 0.15 {
                hand_occ_keep[i] = 0.0;
                hand_pin_mask[i] = 1;
                has_hand_pin = true;
            } else {
                hand_occ_keep[i] = (1.0 - smoothstep(0.02, 0.46, hand_occ_blur[i])).clamp(0.0, 1.0);
            }
        }

        let clothes_r = ((face_ref_px * 0.065)
            .clamp(max_dim * 0.010, max_dim * 0.025)
            .round() as usize)
            .clamp(2, 13);
        let mut clothes_soft = raw.clothes_map.clone();
        box_blur_f32(&mut clothes_soft, field_w, field_h, clothes_r);
        box_blur_f32(&mut clothes_soft, field_w, field_h, clothes_r);

        let mut hair_smooth = raw.hair_map.clone();
        gaussian_blur_f32(&mut hair_smooth, field_w, field_h, max_dim * 0.006);

        let bg_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
        box_blur_f32(&mut raw.bg_smooth, field_w, field_h, bg_r);

        Self {
            solid_blur,
            true_hand_blur,
            hand_occ_keep,
            clothes_soft,
            hair_smooth,
            hand_pin_mask,
            has_hand_pin,
            tight_r,
        }
    }
}

pub(super) fn contour(raw: &Evidence, soft: &Feathered, scale: Scale) -> Vec<f32> {
    let field_w = raw.width;
    let field_h = raw.height;
    let n = raw.width * raw.height;
    let Scale {
        max_dim,
        face_ref_px,
        ..
    } = scale;
    let skin_r = ((face_ref_px * 0.028)
        .clamp(max_dim * 0.006, max_dim * 0.015)
        .round() as usize)
        .clamp(2, 8);
    let mut skin_env = raw.skin_map.clone();
    box_blur_f32(&mut skin_env, field_w, field_h, skin_r);
    box_blur_f32(&mut skin_env, field_w, field_h, skin_r);

    let mut skin_tight_env = raw.skin_map.clone();
    box_blur_f32(&mut skin_tight_env, field_w, field_h, soft.tight_r);

    // Dilated outer-ear rim guard so cheekbone/temple contour ops never pull exposed ears.
    let ear_dil_r = ((max_dim * 0.004).round() as usize).clamp(1, 3);
    let mut ear_blur = dilate_max_f32(&raw.ear_map, field_w, field_h, ear_dil_r);
    box_blur_f32(&mut ear_blur, field_w, field_h, 2);

    let mut contour_allow = vec![0.0f32; n];
    for i in 0..n {
        let near_skin = (skin_env[i] * 2.3).clamp(0.0, 1.0);
        let hair_pure = (raw.hair_map[i] * (1.0 - (raw.face_skin_map[i] * 2.0).clamp(0.0, 1.0)))
            .clamp(0.0, 1.0);
        let hair_gate = 1.0 - smoothstep(0.08, 0.46, hair_pure);
        let collar_keep = 1.0 - smoothstep(0.30, 0.85, soft.clothes_soft[i]);
        let near_hair_halo = raw.hair_map[i]
            * (1.0 - soft.solid_blur[i]).clamp(0.0, 1.0)
            * collar_keep
            * (skin_tight_env[i] * 1.4).clamp(0.0, 1.0)
            * 0.16;
        let carry = (near_skin * hair_gate).max(near_hair_halo);
        let bg_damp = 1.0 - 0.92 * smoothstep(0.35, 0.85, raw.bg_smooth[i]);
        let ear_shield = 1.0
            - 0.94
                * smoothstep(0.12, 0.55, ear_blur[i])
                * (1.0 - (raw.face_skin_map[i] * 2.0).clamp(0.0, 1.0));
        let clothes_shield = 1.0
            - 0.96
                * smoothstep(0.20, 0.84, soft.clothes_soft[i])
                * (1.0 - raw.face_core_map[i] * 0.85);
        contour_allow[i] = (carry * bg_damp * ear_shield * clothes_shield).clamp(0.0, 1.0);
    }
    let ca_smooth_r = ((face_ref_px * 0.018)
        .clamp(max_dim * 0.004, max_dim * 0.008)
        .round() as usize)
        .clamp(1, 5);
    box_blur_f32(&mut contour_allow, field_w, field_h, ca_smooth_r);
    box_blur_f32(&mut contour_allow, field_w, field_h, ca_smooth_r);

    contour_allow
}

impl WholeFace {
    pub(super) fn build(raw: &Evidence, soft: &Feathered, scale: Scale) -> Self {
        let field_w = raw.width;
        let field_h = raw.height;
        let n = raw.width * raw.height;
        let Scale {
            max_dim,
            face_ref_px,
            ..
        } = scale;
        // Dedicated smooth allow mask for conformal `SmallFaceField` and `UvMeshField::WholeFace`:
        // extend smoothly into upper neck below chin (`raw.neck_map * 0.72`) while gating pure braids
        // and fading smoothly across clothes collars with zero forehead/hair triangle seams.
        let sf_r = ((face_ref_px * 0.048)
            .clamp(max_dim * 0.009, max_dim * 0.022)
            .round() as usize)
            .clamp(2, 14);
        let mut face_env: Vec<f32> = (0..n)
            .map(|i| {
                raw.face_core_map[i]
                    .max(raw.neck_map[i] * 0.72)
                    .clamp(0.0, 1.0)
            })
            .collect();
        box_blur_f32(&mut face_env, field_w, field_h, sf_r);
        box_blur_f32(&mut face_env, field_w, field_h, sf_r);

        let mut face_tight_env = raw.face_core_map.clone();
        box_blur_f32(&mut face_tight_env, field_w, field_h, soft.tight_r);

        let mut small_face_allow = vec![0.0f32; n];
        for i in 0..n {
            let core = raw.face_core_map[i];
            let near_face = (face_env[i] * 2.2).clamp(0.0, 1.0);
            let hair_pure = (raw.hair_map[i]
                * (1.0 - (raw.face_skin_map[i] * 2.0).clamp(0.0, 1.0)))
            .clamp(0.0, 1.0);
            let hair_gate = 1.0 - smoothstep(0.08, 0.48, hair_pure);
            let collar_keep = 1.0 - smoothstep(0.30, 0.85, soft.clothes_soft[i]);
            let near_hair_halo = raw.hair_map[i]
                * (1.0 - soft.solid_blur[i]).clamp(0.0, 1.0)
                * collar_keep
                * (face_tight_env[i] * 1.4).clamp(0.0, 1.0)
                * 0.16;
            let allow_region = (core * hair_gate)
                .max(near_face * hair_gate)
                .max(near_hair_halo);
            let bg_damp = 1.0
                - 0.90 * smoothstep(0.35, 0.85, raw.bg_smooth[i]) * (1.0 - near_face * hair_gate);
            let generic_hand_shield =
                1.0 - 0.96 * smoothstep(0.14, 0.68, soft.solid_blur[i]) * (1.0 - core);
            let true_hand_shield = 1.0 - 0.99 * smoothstep(0.08, 0.45, soft.true_hand_blur[i]);
            let hand_shield = generic_hand_shield
                .min(true_hand_shield)
                .min(soft.hand_occ_keep[i]);
            let clothes_shield =
                1.0 - 0.96 * smoothstep(0.20, 0.84, soft.clothes_soft[i]) * (1.0 - core * 0.85);
            small_face_allow[i] =
                (allow_region * bg_damp * hand_shield * clothes_shield).clamp(0.0, 1.0);
        }
        let sf_smooth_r = ((face_ref_px * 0.018)
            .clamp(max_dim * 0.004, max_dim * 0.008)
            .round() as usize)
            .clamp(2, 6);
        box_blur_f32(&mut small_face_allow, field_w, field_h, sf_smooth_r);
        box_blur_f32(&mut small_face_allow, field_w, field_h, sf_smooth_r);
        // Keep pure unoccluded face interior locked at 1.0 so inner organs remain strictly conformal,
        // without re-sharpening edges bordering hair bangs, fingers/hands, or shirt collars.
        for i in 0..n {
            if raw.face_core_map[i] > 0.85
                && soft.hair_smooth[i] < 0.08
                && soft.clothes_soft[i] < 0.12
                && soft.true_hand_blur[i] < 0.06
                && soft.hand_occ_keep[i] > 0.94
            {
                small_face_allow[i] = small_face_allow[i].max(raw.face_core_map[i]);
            }
        }

        Self {
            small_face_allow,
            face_tight_env,
            radius: sf_r,
        }
    }
}
