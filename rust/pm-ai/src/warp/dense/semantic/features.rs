//! Head and feature locks. Eye effects have a distinct eyewear interpretation.
use super::coverage::Feathered;
use super::evidence::{Evidence, Scale};
use super::sampling::{gaussian_blur_f32, resample_area_or_bilerp};
use super::{box_blur_f32, dilate_max_f32, smoothstep};

const GLASSES_BIN_THRESH: f32 = 20.0 / 255.0;

pub(super) struct Head {
    pub(super) face_core_lock: Vec<f32>,
    pub(super) head_allow: Vec<f32>,
}

pub(super) struct Eyewear {
    pub(super) glasses_bin: Vec<f32>,
    pub(super) glasses_lock: Vec<f32>,
    pub(super) eye_glasses_lock: Option<Vec<f32>>,
    pub(super) has_glasses: bool,
}

impl Head {
    pub(super) fn build(raw: &Evidence, soft: &Feathered, scale: Scale) -> Self {
        let field_w = raw.width;
        let field_h = raw.height;
        let n = raw.width * raw.height;
        let Scale {
            max_dim,
            fcore_ref_px,
            ..
        } = scale;
        // Compute C1-smooth forehead/face-core lock (including ears and eyeglasses via `AllFace`)
        // with continuous resolution-proportional Gaussian blur across different grids.
        let fcore_sigma = (fcore_ref_px * 0.056).clamp(max_dim * 0.003, max_dim * 0.028);
        let mut face_core_lock = raw.face_core_map.clone();
        gaussian_blur_f32(&mut face_core_lock, field_w, field_h, fcore_sigma);
        for v in &mut face_core_lock {
            *v = ((*v - 0.01) / 0.28).clamp(0.0, 1.0);
        }

        let mut head_allow = vec![0.0f32; n];
        for i in 0..n {
            let head_raw = raw.face_core_map[i].max(raw.hair_map[i]);
            let bg_shield = 1.0
                - smoothstep(
                    0.15,
                    0.70,
                    raw.bg_map[i]
                        .max(soft.solid_blur[i])
                        .max(soft.clothes_soft[i]),
                );
            head_allow[i] = (head_raw * (0.20 + 0.80 * bg_shield)).clamp(0.0, 1.0);
        }
        let ha_r = ((max_dim * 0.009).round() as usize).clamp(2, 7);
        box_blur_f32(&mut head_allow, field_w, field_h, ha_r);
        box_blur_f32(&mut head_allow, field_w, field_h, ha_r);
        for i in 0..n {
            let pure_bg = smoothstep(0.45, 0.90, raw.bg_map[i])
                * (1.0 - soft.hair_smooth[i])
                * (1.0 - raw.face_core_map[i]);
            head_allow[i] *= (1.0 - pure_bg).clamp(0.0, 1.0);
        }

        Self {
            face_core_lock,
            head_allow,
        }
    }
}

pub(super) fn feather_teeth(raw: &mut Evidence, scale: Scale) {
    let field_w = raw.width;
    let field_h = raw.height;
    let n = raw.width * raw.height;
    let Scale { max_dim, .. } = scale;
    let teeth_r = ((max_dim * 0.008).round() as usize).clamp(2, 6);
    let mut teeth_blur = raw.teeth_lock.clone();
    box_blur_f32(&mut teeth_blur, field_w, field_h, teeth_r);
    box_blur_f32(&mut teeth_blur, field_w, field_h, teeth_r);
    for i in 0..n {
        raw.teeth_lock[i] = raw.teeth_lock[i].max(teeth_blur[i] * 1.85).clamp(0.0, 1.0);
    }
}

pub(super) fn feather_eyes(raw: &mut Evidence, scale: Scale) {
    let field_w = raw.width;
    let field_h = raw.height;
    let n = raw.width * raw.height;
    let Scale { max_dim, .. } = scale;
    let eye_r = ((max_dim * 0.007).round() as usize).clamp(2, 5);
    let mut eye_blur = raw.eye_lock.clone();
    box_blur_f32(&mut eye_blur, field_w, field_h, eye_r);
    for i in 0..n {
        raw.eye_lock[i] = raw.eye_lock[i].max(eye_blur[i] * 1.55).clamp(0.0, 1.0);
    }
}

impl Eyewear {
    pub(super) fn build(raw: &mut Evidence, scale: Scale) -> Self {
        let [pw, ph] = raw.proxy_size;
        let field_w = raw.width;
        let field_h = raw.height;
        let Scale { max_dim, .. } = scale;
        // Resolution-proportional feathered eyewear lock (`> 20/255` core + smooth Gaussian halo)
        // so eyeglasses rims and lenses stay rigid across both interactive drag and full-res fields.
        let eyewear = |map: &[f32]| {
            let bin: Vec<f32> = map
                .iter()
                .map(|&v| f32::from(v > GLASSES_BIN_THRESH))
                .collect();
            if !bin.contains(&1.0) {
                return (bin, Vec::new());
            }
            let radius = ((max_dim * 0.004).round() as usize).clamp(1, 3);
            let mut blur = dilate_max_f32(&bin, field_w, field_h, radius);
            gaussian_blur_f32(&mut blur, field_w, field_h, max_dim * 0.0085);
            for (v, &core) in blur.iter_mut().zip(&bin) {
                *v = (core * 0.99).max(*v * 1.25).clamp(0.0, 1.0);
            }
            (bin, blur)
        };
        let (mut glasses_bin, glasses_lock) = eyewear(&raw.glasses_map);
        let has_glasses = !glasses_lock.is_empty();
        // Preserve the conservative residual for non-eye consumers and old
        // analyses. Avoid suppressing a makeup edge as a spectacle frame.
        let eye_glasses_lock = raw.eye_glasses_proxy.take().map(|plane| {
            let map = resample_area_or_bilerp(&plane, pw, ph, field_w, field_h);
            let (bin, lock) = eyewear(&map);
            glasses_bin = bin;
            lock
        });

        // The smile mesh uses only the conservative eyewear lock. No eye-area integrals.
        if !raw.demand.complete() {
            glasses_bin = Vec::new();
        }
        Self {
            glasses_bin,
            glasses_lock,
            eye_glasses_lock,
            has_glasses,
        }
    }
}

pub(super) fn brows(raw: &Evidence, scale: Scale) -> Vec<f32> {
    let field_w = raw.width;
    let field_h = raw.height;
    let Scale { max_dim, .. } = scale;
    // Lightly dilated and feathered eyebrow lock so eye-symmetry ops never drag brow arches.
    let brow_dil_r = ((max_dim * 0.0026).round() as usize).clamp(1, 3);
    let mut brow_lock = dilate_max_f32(&raw.brows_map, field_w, field_h, brow_dil_r);
    let brow_blur_r = ((max_dim * 0.0026).round() as usize).clamp(1, 3);
    box_blur_f32(&mut brow_lock, field_w, field_h, brow_blur_r);

    brow_lock
}

pub(super) fn background(raw: &Evidence) -> Vec<f32> {
    raw.bg_smooth
        .iter()
        .map(|&v| 0.85 * smoothstep(0.35, 0.85, v))
        .collect()
}

pub(super) fn solid_occlusion(raw: &Evidence, scale: Scale) -> Vec<f32> {
    let field_w = raw.width;
    let field_h = raw.height;
    let n = raw.width * raw.height;
    let Scale { max_dim, .. } = scale;
    // Keep the dilated hand and finger occlusion separate from the softer chin boundary.
    let solid_dil_r = ((max_dim * 0.008).round() as usize).clamp(1, 6);
    let solid_dil = dilate_max_f32(&raw.solid_guard_map, field_w, field_h, solid_dil_r);
    let mut solid_occ = solid_dil;
    let solid_occ_blur_r = ((max_dim * 0.007).round() as usize).clamp(1, 5);
    box_blur_f32(&mut solid_occ, field_w, field_h, solid_occ_blur_r);
    for i in 0..n {
        solid_occ[i] = smoothstep(0.08, 0.52, solid_occ[i].max(raw.solid_guard_map[i]));
    }
    solid_occ
}

pub(super) fn chin_occlusion(raw: &mut Evidence, solid_occ: &[f32]) -> Vec<f32> {
    let mut chin_occ = std::mem::take(&mut raw.skin_map);
    for i in 0..chin_occ.len() {
        // A frame-sized dilation can cover the entire chin on small faces. Keep the
        // measured occluder and collar locked even where the face parser overlaps.
        let visible = smoothstep(0.55, 0.90, raw.face_skin_map[i]);
        let blocker = raw.solid_guard_map[i]
            .max(raw.clothes_map[i])
            .max(raw.bg_map[i]);
        chin_occ[i] = (solid_occ[i] * (1.0 - visible)).max(smoothstep(0.08, 0.20, blocker));
    }

    chin_occ
}

pub(super) fn feather_skin(raw: &mut Evidence, scale: Scale) {
    let field_w = raw.width;
    let field_h = raw.height;
    let Scale { max_dim, .. } = scale;
    let face_skin_r = ((max_dim * 0.004).round() as usize).clamp(1, 3);
    box_blur_f32(&mut raw.face_skin_map, field_w, field_h, face_skin_r);
}
