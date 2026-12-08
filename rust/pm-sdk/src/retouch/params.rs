//! Retouch parameter extraction, L1/L2/L3 parameter partitioning, and model-availability lookup.
use super::*;
use pm_ai::retouch_endpoint::RetouchPreset;

#[derive(Clone, Copy, Debug)]
pub(super) struct SparseSubParams {
    pub(super) wocan_keep: f32,
    pub(super) sxb_master: f32,
    pub(super) sxb_cd: f32,
    pub(super) sxb_yy: f32,
    pub(super) blemish_acne: f32,
    pub(super) blemish_spot: f32,
    pub(super) blemish_texture: f32,
    pub(super) flw_left: f32,
    pub(super) flw_right: f32,
    pub(super) sypt_left: f32,
    pub(super) sypt_right: f32,
    pub(super) huxu_protect: f32,
    pub(super) clothes_coarse_top: f32,
    pub(super) clothes_coarse_bottom: f32,
    pub(super) clothes_detail_top: f32,
    pub(super) clothes_detail_bottom: f32,
}

impl Default for SparseSubParams {
    fn default() -> Self {
        Self {
            wocan_keep: 0.0,
            sxb_master: 0.0,
            sxb_cd: 0.0,
            sxb_yy: 0.0,
            blemish_acne: 1.0,
            blemish_spot: 1.0,
            blemish_texture: 0.0,
            flw_left: 0.0,
            flw_right: 0.0,
            sypt_left: 0.0,
            sypt_right: 0.0,
            huxu_protect: 0.0,
            clothes_coarse_top: 0.0,
            clothes_coarse_bottom: 0.0,
            clothes_detail_top: 0.0,
            clothes_detail_bottom: 0.0,
        }
    }
}

impl SparseSubParams {
    pub(super) fn from_params(p: &AdjustParams) -> Self {
        Self {
            wocan_keep: (p.retouch_wocan_keep / 100.0).clamp(0.0, 1.0),
            sxb_master: (p.retouch_sxb / 100.0).clamp(0.0, 1.0),
            sxb_cd: (p.retouch_sxb_cd / 100.0).clamp(0.0, 1.0),
            sxb_yy: (p.retouch_sxb_yy / 100.0).clamp(0.0, 1.0),
            blemish_acne: (p.retouch_acne / 100.0).clamp(0.0, 1.0),
            blemish_spot: (p.retouch_spot / 100.0).clamp(0.0, 1.0),
            blemish_texture: (p.retouch_blemish_texture / 100.0).clamp(0.0, 1.0),
            flw_left: ((p.retouch_flw + p.retouch_flw_left) / 100.0).clamp(0.0, 1.0),
            flw_right: ((p.retouch_flw + p.retouch_flw_right) / 100.0).clamp(0.0, 1.0),
            sypt_left: ((p.retouch_sypt + p.retouch_sypt_left) / 100.0).clamp(0.0, 1.0),
            sypt_right: ((p.retouch_sypt + p.retouch_sypt_right) / 100.0).clamp(0.0, 1.0),
            huxu_protect: (p.retouch_huxu_protect / 100.0).clamp(0.0, 1.0),
            clothes_coarse_top: ((p.retouch_clothes_coarse + p.retouch_clothes_top_coarse) / 100.0)
                .clamp(0.0, 1.0),
            clothes_coarse_bottom: ((p.retouch_clothes_coarse + p.retouch_clothes_bottom_coarse)
                / 100.0)
                .clamp(0.0, 1.0),
            clothes_detail_top: ((p.retouch_clothes_detail + p.retouch_clothes_top_detail) / 100.0)
                .clamp(0.0, 1.0),
            clothes_detail_bottom: ((p.retouch_clothes_detail + p.retouch_clothes_bottom_detail)
                / 100.0)
                .clamp(0.0, 1.0),
        }
    }

    pub(super) fn cache_key(self) -> [u32; 16] {
        [
            (self.wocan_keep.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_master.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_cd.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sxb_yy.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_acne.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_spot.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.blemish_texture.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.flw_left.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.flw_right.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sypt_left.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.sypt_right.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.huxu_protect.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.clothes_coarse_top.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.clothes_coarse_bottom.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.clothes_detail_top.clamp(0.0, 1.0) * 1000.0).round() as u32,
            (self.clothes_detail_bottom.clamp(0.0, 1.0) * 1000.0).round() as u32,
        ]
    }
}

fn screen_combine(a: f32, b: f32) -> f32 {
    let a = a.clamp(0.0, 100.0);
    let b = b.clamp(0.0, 100.0);
    (100.0 - (100.0 - a) * (100.0 - b) / 100.0).clamp(0.0, 100.0)
}

pub(super) fn cached_retouch_model_exists(dir: &Path, key: &'static str) -> bool {
    static CACHE: std::sync::OnceLock<std::sync::Mutex<HashMap<(PathBuf, &'static str), bool>>> =
        std::sync::OnceLock::new();
    let map = CACHE.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let cache_key = (dir.to_path_buf(), key);
    if let Ok(guard) = map.lock() {
        if let Some(&exists) = guard.get(&cache_key) {
            return exists;
        }
    }
    let exists = pm_ai::model_paths::resolve_retouch_paths(dir, key)
        .model
        .is_file();
    if let Ok(mut guard) = map.lock() {
        if guard.len() > 512 {
            guard.clear();
        }
        guard.insert(cache_key, exists);
    }
    exists
}

pub(crate) fn hyq_model_available(dir: Option<&Path>) -> bool {
    dir.is_some_and(|d| cached_retouch_model_exists(d, "hyq"))
}

pub(crate) fn qyg_model_available(dir: Option<&Path>) -> bool {
    dir.is_some_and(|d| cached_retouch_model_exists(d, "qyg"))
}

pub(crate) fn eye_whiten_model_available(dir: Option<&Path>) -> bool {
    dir.is_some_and(|d| cached_retouch_model_exists(d, "eye_whiten"))
}

pub(super) fn batch_model_available(dir: Option<&Path>, preset: RetouchPreset) -> bool {
    if !preset.is_batch_masked_v3() {
        return true;
    }
    dir.is_none_or(|d| cached_retouch_model_exists(d, preset.key()))
}

pub(crate) fn degrees(p: &AdjustParams) -> [f32; COUNT] {
    degrees_with_dir(p, None)
}

pub(crate) fn degrees_with_dir(p: &AdjustParams, dir: Option<&Path>) -> [f32; COUNT] {
    let qyd = p.retouch_qyd;
    let qwc = if qyd > 0.0 {
        (qyd * 0.65 * (1.0 - (p.retouch_wocan_keep / 100.0).clamp(0.0, 1.0))).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let sxb = if p.retouch_sxb > 0.0 || p.retouch_sxb_cd > 0.0 || p.retouch_sxb_yy > 0.0 {
        p.retouch_sxb
            .max(p.retouch_sxb_cd)
            .max(if p.retouch_sxb_yy > 0.0 { 1.0 } else { 0.0 })
            .clamp(0.0, 100.0)
    } else {
        0.0
    };
    let qhq = screen_combine(p.retouch_huxu, p.retouch_qhq);
    let qhz = screen_combine(p.retouch_huxu, p.retouch_qhz);
    let hyq = if dir.is_some() && hyq_model_available(dir) {
        p.dark_circle
    } else {
        0.0
    };
    let qyg = if dir.is_some() && qyg_model_available(dir) {
        p.deoil
    } else {
        0.0
    };
    let eye_whiten = if dir.is_some() && eye_whiten_model_available(dir) {
        p.eye_red
    } else {
        0.0
    };
    let use_multihead_blemish =
        dir.is_some() && batch_model_available(dir, RetouchPreset::BlemishMultiHead);
    let blemish_legacy = if use_multihead_blemish {
        0.0
    } else {
        p.retouch_blemish
    };
    let blemish_mh = if use_multihead_blemish {
        p.retouch_blemish
    } else {
        0.0
    };
    let mut out = [
        blemish_legacy,
        p.retouch_textured,
        p.retouch_neutral_gray,
        p.retouch_flw
            .max(p.retouch_flw_left)
            .max(p.retouch_flw_right)
            .clamp(0.0, 100.0),
        p.retouch_face_skin_unify,
        p.retouch_body_hlsmooth,
        p.retouch_body_neutral_gray,
        p.retouch_eye_hxs,
        p.retouch_body_blemish,
        p.retouch_body_blemish_deep,
        if p.retouch_quzhi > 0.5 { 100.0 } else { 0.0 },
        p.retouch_ttw,
        p.retouch_yzw,
        hyq,
        qyd,
        qwc,
        p.retouch_cw,
        p.retouch_mow,
        p.retouch_czw,
        qhq,
        qhz,
        p.retouch_jw,
        sxb,
        p.retouch_furu,
        p.retouch_wg,
        p.retouch_lk,
        p.retouch_ycxc,
        if p.retouch_ycby > 0.5 {
            p.retouch_ycby.clamp(0.0, 100.0)
        } else {
            0.0
        },
        p.retouch_qsf,
        p.retouch_hair_smooth,
        p.retouch_hair_gloss,
        p.retouch_hair_gray,
        p.retouch_hair_part,
        p.retouch_hair_strand,
        p.retouch_hair_color_unify.max(0.0).clamp(0.0, 100.0),
        (-p.retouch_hair_color_unify).max(0.0).clamp(0.0, 100.0),
        p.retouch_clothes_detail
            .max(p.retouch_clothes_top_detail)
            .max(p.retouch_clothes_bottom_detail)
            .clamp(0.0, 100.0),
        p.retouch_clothes_coarse
            .max(p.retouch_clothes_top_coarse)
            .max(p.retouch_clothes_bottom_coarse)
            .clamp(0.0, 100.0),
        qyg,
        p.retouch_hand_veins,
        p.retouch_hand_neutral,
        p.retouch_bbw,
        p.retouch_ljw,
        p.retouch_zzw,
        p.retouch_yjfg,
        p.retouch_sypt
            .max(p.retouch_sypt_left)
            .max(p.retouch_sypt_right)
            .clamp(0.0, 100.0),
        blemish_mh,
        eye_whiten,
        p.body_skin_uniform,
        p.retouch_foot_veins,
        p.retouch_stretch_marks,
        p.retouch_tooth_repair,
        p.retouch_eyelid,
        p.retouch_makeup_removal,
        p.retouch_clavicle,
        p.retouch_plump,
        p.retouch_jawline,
        p.retouch_tattoo_remove,
    ];
    if dir.is_some() {
        for (i, d) in out.iter_mut().enumerate() {
            if *d > 0.0 && !batch_model_available(dir, STAGE_SPECS[i].preset) {
                *d = 0.0;
            }
        }
    }
    out
}

pub(crate) fn enabled_with_dir(p: &AdjustParams, dir: Option<&Path>) -> bool {
    degrees_with_dir(p, dir).iter().any(|&d| d != 0.0)
}

pub(crate) fn l1_params(p: &AdjustParams) -> AdjustParams {
    AdjustParams {
        crop: p.crop,
        rotate: p.rotate,
        zoom: p.zoom,
        pan_x: p.pan_x,
        pan_y: p.pan_y,
        distortion: p.distortion,
        chromatic_aberration: p.chromatic_aberration,
        keystone_v: p.keystone_v,
        keystone_h: p.keystone_h,
        active_face: p.active_face,
        face_slim: p.face_slim,
        face_slim_left: p.face_slim_left,
        face_slim_right: p.face_slim_right,
        face_fluency: p.face_fluency,
        face_small: p.face_small,
        v_face: p.v_face,
        chin_len: p.chin_len,
        chin_sharp: p.chin_sharp,
        eye_size: p.eye_size,
        eye_dist: p.eye_dist,
        nose_size: p.nose_size,
        mouth_size: p.mouth_size,
        mouth_width: p.mouth_width,
        quangu: p.quangu,
        hegu: p.hegu,
        face_width: p.face_width,
        temple: p.temple,
        dianxiaba: p.dianxiaba,
        shouxiaba: p.shouxiaba,
        eye_width: p.eye_width,
        eye_height: p.eye_height,
        eye_tilt: p.eye_tilt,
        eye_corner_in: p.eye_corner_in,
        eye_corner_out: p.eye_corner_out,
        eye_lid_down: p.eye_lid_down,
        nose_len: p.nose_len,
        nose_tip: p.nose_tip,
        nose_wing: p.nose_wing,
        nose_bridge: p.nose_bridge,
        nose_root: p.nose_root,
        mouth_pos: p.mouth_pos,
        upper_lip: p.upper_lip,
        lower_lip: p.lower_lip,
        brow_height: p.brow_height,
        brow_thick: p.brow_thick,
        brow_len: p.brow_len,
        brow_tilt: p.brow_tilt,
        brow_tail: p.brow_tail,
        hairline: p.hairline,
        hair_crown: p.hair_crown,
        hair_volume: p.hair_volume,
        hair_volume_left: p.hair_volume_left,
        hair_volume_right: p.hair_volume_right,
        sym_liquify: p.sym_liquify,
        smile: p.smile,
        body_slim: p.body_slim,
        body_slim_inc: p.body_slim_inc,
        body_height: p.body_height,
        little_head: p.little_head,
        neck_len: p.neck_len,
        slim_neck: p.slim_neck,
        swan_neck: p.swan_neck,
        right_shoulder: p.right_shoulder,
        slim_arm: p.slim_arm,
        slim_waist: p.slim_waist,
        hips: p.hips,
        thigh: p.thigh,
        calf: p.calf,
        pregnant_protect: p.pregnant_protect,
        long_legs: p.long_legs,
        v_face_left: p.v_face_left,
        v_face_right: p.v_face_right,
        temple_left: p.temple_left,
        temple_right: p.temple_right,
        face_width_left: p.face_width_left,
        face_width_right: p.face_width_right,
        quangu_left: p.quangu_left,
        quangu_right: p.quangu_right,
        hegu_left: p.hegu_left,
        hegu_right: p.hegu_right,
        chin_sharp_left: p.chin_sharp_left,
        chin_sharp_right: p.chin_sharp_right,
        short_face: p.short_face,
        chin_tuck: p.chin_tuck,
        philtrum: p.philtrum,
        mid_face: p.mid_face,
        lower_face: p.lower_face,
        forehead_width: p.forehead_width,
        forehead_height: p.forehead_height,
        pupil_size: p.pupil_size,
        eye_pos: p.eye_pos,
        nose_shift: p.nose_shift,
        mouth_shift: p.mouth_shift,
        mouth_m: p.mouth_m,
        mouth_tilt: p.mouth_tilt,
        brow_dist: p.brow_dist,
        brow_shape: p.brow_shape,
        body_fluency: p.body_fluency,
        chest_enlarge: p.chest_enlarge,
        chest_lift: p.chest_lift,
        shoulder_width: p.shoulder_width,
        waist_len: p.waist_len,
        upper_body_len: p.upper_body_len,
        long_legs_thigh: p.long_legs_thigh,
        long_legs_calf: p.long_legs_calf,
        eye_size_left: p.eye_size_left,
        eye_size_right: p.eye_size_right,
        pupil_size_left: p.pupil_size_left,
        pupil_size_right: p.pupil_size_right,
        eye_height_left: p.eye_height_left,
        eye_height_right: p.eye_height_right,
        eye_width_left: p.eye_width_left,
        eye_width_right: p.eye_width_right,
        eye_pos_left: p.eye_pos_left,
        eye_pos_right: p.eye_pos_right,
        eye_corner_in_left: p.eye_corner_in_left,
        eye_corner_in_right: p.eye_corner_in_right,
        eye_corner_out_left: p.eye_corner_out_left,
        eye_corner_out_right: p.eye_corner_out_right,
        eye_lid_down_left: p.eye_lid_down_left,
        eye_lid_down_right: p.eye_lid_down_right,
        eye_tilt_left: p.eye_tilt_left,
        eye_tilt_right: p.eye_tilt_right,
        brow_thick_left: p.brow_thick_left,
        brow_thick_right: p.brow_thick_right,
        brow_tilt_left: p.brow_tilt_left,
        brow_tilt_right: p.brow_tilt_right,
        brow_height_left: p.brow_height_left,
        brow_height_right: p.brow_height_right,
        brow_shape_left: p.brow_shape_left,
        brow_shape_right: p.brow_shape_right,
        brow_len_left: p.brow_len_left,
        brow_len_right: p.brow_len_right,
        brow_tail_left: p.brow_tail_left,
        brow_tail_right: p.brow_tail_right,
        gum_reduce: p.gum_reduce,
        gum_reduce_left: p.gum_reduce_left,
        gum_reduce_right: p.gum_reduce_right,
        eye_sym: p.eye_sym,
        eye_sym_hori: p.eye_sym_hori,
        eye_sym_size: p.eye_sym_size,
        eye_sym_ref: p.eye_sym_ref,
        face3d_pitch: p.face3d_pitch,
        face3d_yaw: p.face3d_yaw,
        face3d_roll: p.face3d_roll,
        smile_3d: p.smile_3d,
        ai_denoise_amount: p.ai_denoise_amount,
        profile_amount: p.profile_amount,
        ..AdjustParams::default()
    }
}

// Native queries/renders must not receive controls consumed by the SDK's ONNX stages.
pub(crate) fn native_params(p: &AdjustParams, dir: Option<&Path>) -> AdjustParams {
    let strengths = degrees_with_dir(p, dir);
    without_retouch_model_params(
        *p,
        strengths[StageId::Hyq.index()] > 0.0,
        strengths[StageId::Qyg.index()] > 0.0,
        strengths[StageId::EyeWhiten.index()] > 0.0,
        strengths[StageId::BodyHlSmooth.index()] > 0.0,
        strengths[StageId::BodySkinUnify.index()] > 0.0,
    )
}

pub(crate) fn without_retouch_model_params(
    mut p: AdjustParams,
    hyq_active: bool,
    qyg_active: bool,
    eye_whiten_active: bool,
    body_hl_active: bool,
    body_skin_unify_active: bool,
) -> AdjustParams {
    p.retouch_textured = 0.0;
    p.retouch_neutral_gray = 0.0;
    p.retouch_blemish = 0.0;
    p.retouch_acne = 100.0;
    p.retouch_spot = 100.0;
    p.retouch_blemish_texture = 0.0;
    p.retouch_flw = 0.0;
    p.retouch_flw_left = 0.0;
    p.retouch_flw_right = 0.0;
    p.retouch_face_skin_unify = 0.0;
    if body_hl_active {
        p.retouch_body_hlsmooth = 0.0;
        p.body_hl_high = 55.0;
        p.body_hl_low = 50.0;
    }
    p.retouch_body_neutral_gray = 0.0;
    p.retouch_eye_hxs = 0.0;
    p.retouch_body_blemish = 0.0;
    p.retouch_body_blemish_deep = 0.0;
    p.retouch_quzhi = 0.0;
    p.makeup_protect = 0.0;
    p.retouch_ttw = 0.0;
    p.retouch_yzw = 0.0;
    p.retouch_qyd = 0.0;
    p.retouch_wocan_keep = 0.0;
    p.retouch_cw = 0.0;
    p.retouch_jw = 0.0;
    p.retouch_sxb = 0.0;
    p.retouch_sxb_cd = 0.0;
    p.retouch_sxb_yy = 0.0;
    p.retouch_huxu = 0.0;
    p.retouch_huxu_protect = 0.0;
    p.retouch_qhq = 0.0;
    p.retouch_qhz = 0.0;
    p.retouch_mow = 0.0;
    p.retouch_czw = 0.0;
    p.retouch_furu = 0.0;
    p.retouch_wg = 0.0;
    p.retouch_lk = 0.0;
    p.retouch_ycxc = 0.0;
    p.retouch_ycby = 0.0;
    p.retouch_qsf = 0.0;
    p.retouch_hair_smooth = 0.0;
    p.retouch_hair_gloss = 0.0;
    p.retouch_hair_gray = 0.0;
    p.retouch_hair_part = 0.0;
    p.retouch_hair_strand = 0.0;
    p.retouch_hair_color_unify = 0.0;
    p.retouch_clothes_detail = 0.0;
    p.retouch_clothes_coarse = 0.0;
    p.retouch_clothes_top_coarse = 0.0;
    p.retouch_clothes_top_detail = 0.0;
    p.retouch_clothes_bottom_coarse = 0.0;
    p.retouch_clothes_bottom_detail = 0.0;
    p.retouch_hand_veins = 0.0;
    p.retouch_hand_neutral = 0.0;
    p.retouch_bbw = 0.0;
    p.retouch_ljw = 0.0;
    p.retouch_zzw = 0.0;
    p.retouch_yjfg = 0.0;
    p.retouch_sypt = 0.0;
    p.retouch_sypt_left = 0.0;
    p.retouch_sypt_right = 0.0;
    p.retouch_foot_veins = 0.0;
    p.retouch_stretch_marks = 0.0;
    p.retouch_tooth_repair = 0.0;
    p.retouch_eyelid = 0.0;
    p.retouch_makeup_removal = 0.0;
    p.retouch_clavicle = 0.0;
    p.retouch_plump = 0.0;
    p.retouch_jawline = 0.0;
    p.retouch_tattoo_remove = 0.0;
    if body_skin_unify_active {
        p.body_skin_uniform = 0.0;
    }
    if hyq_active {
        p.dark_circle = 0.0;
    }
    if qyg_active {
        p.deoil = 0.0;
    }
    if eye_whiten_active {
        p.eye_red = 0.0;
    }
    p
}

pub(super) fn non_face_l1_params(p: &AdjustParams) -> AdjustParams {
    let mut nf = l1_params(p);
    // Zero face-local contour/feature warp sliders so body/hand/hair/clothes stages can be
    // carried over without re-running ONNX when only face sculpting sliders change.
    nf.face_slim = 0.0;
    nf.face_slim_left = 0.0;
    nf.face_slim_right = 0.0;
    nf.face_fluency = 0.0;
    nf.face_small = 0.0;
    nf.v_face = 0.0;
    nf.chin_len = 0.0;
    nf.chin_sharp = 0.0;
    nf.eye_size = 0.0;
    nf.eye_dist = 0.0;
    nf.nose_size = 0.0;
    nf.mouth_size = 0.0;
    nf.mouth_width = 0.0;
    nf.quangu = 0.0;
    nf.hegu = 0.0;
    nf.face_width = 0.0;
    nf.temple = 0.0;
    nf.dianxiaba = 0.0;
    nf.shouxiaba = 0.0;
    nf.eye_width = 0.0;
    nf.eye_height = 0.0;
    nf.eye_tilt = 0.0;
    nf.eye_corner_in = 0.0;
    nf.eye_corner_out = 0.0;
    nf.eye_lid_down = 0.0;
    nf.nose_len = 0.0;
    nf.nose_tip = 0.0;
    nf.nose_wing = 0.0;
    nf.nose_bridge = 0.0;
    nf.nose_root = 0.0;
    nf.mouth_pos = 0.0;
    nf.upper_lip = 0.0;
    nf.lower_lip = 0.0;
    nf.brow_height = 0.0;
    nf.brow_thick = 0.0;
    nf.brow_len = 0.0;
    nf.brow_tilt = 0.0;
    nf.brow_tail = 0.0;
    nf.sym_liquify = 0.0;
    nf.smile = 0.0;
    nf.v_face_left = 0.0;
    nf.v_face_right = 0.0;
    nf.temple_left = 0.0;
    nf.temple_right = 0.0;
    nf.face_width_left = 0.0;
    nf.face_width_right = 0.0;
    nf.quangu_left = 0.0;
    nf.quangu_right = 0.0;
    nf.hegu_left = 0.0;
    nf.hegu_right = 0.0;
    nf.chin_sharp_left = 0.0;
    nf.chin_sharp_right = 0.0;
    nf.short_face = 0.0;
    nf.chin_tuck = 0.0;
    nf.philtrum = 0.0;
    nf.mid_face = 0.0;
    nf.lower_face = 0.0;
    nf.forehead_width = 0.0;
    nf.forehead_height = 0.0;
    nf.pupil_size = 0.0;
    nf.eye_pos = 0.0;
    nf.nose_shift = 0.0;
    nf.mouth_shift = 0.0;
    nf.mouth_m = 0.0;
    nf.mouth_tilt = 0.0;
    nf.brow_dist = 0.0;
    nf.brow_shape = 0.0;
    nf.retouch_sxb = 0.0;
    nf.retouch_sxb_cd = 0.0;
    nf.eye_size_left = 0.0;
    nf.eye_size_right = 0.0;
    nf.pupil_size_left = 0.0;
    nf.pupil_size_right = 0.0;
    nf.eye_height_left = 0.0;
    nf.eye_height_right = 0.0;
    nf.eye_width_left = 0.0;
    nf.eye_width_right = 0.0;
    nf.eye_pos_left = 0.0;
    nf.eye_pos_right = 0.0;
    nf.eye_corner_in_left = 0.0;
    nf.eye_corner_in_right = 0.0;
    nf.eye_corner_out_left = 0.0;
    nf.eye_corner_out_right = 0.0;
    nf.eye_lid_down_left = 0.0;
    nf.eye_lid_down_right = 0.0;
    nf.eye_tilt_left = 0.0;
    nf.eye_tilt_right = 0.0;
    nf.brow_thick_left = 0.0;
    nf.brow_thick_right = 0.0;
    nf.brow_tilt_left = 0.0;
    nf.brow_tilt_right = 0.0;
    nf.brow_height_left = 0.0;
    nf.brow_height_right = 0.0;
    nf.brow_shape_left = 0.0;
    nf.brow_shape_right = 0.0;
    nf.brow_len_left = 0.0;
    nf.brow_len_right = 0.0;
    nf.brow_tail_left = 0.0;
    nf.brow_tail_right = 0.0;
    nf.hair_volume = 0.0;
    nf.hair_volume_left = 0.0;
    nf.hair_volume_right = 0.0;
    nf.gum_reduce = 0.0;
    nf.gum_reduce_left = 0.0;
    nf.gum_reduce_right = 0.0;
    nf.eye_sym = 0.0;
    nf.eye_sym_hori = 100.0;
    nf.eye_sym_size = 100.0;
    nf.eye_sym_ref = 0.0;
    nf.face3d_pitch = 0.0;
    nf.face3d_yaw = 0.0;
    nf.face3d_roll = 0.0;
    nf.smile_3d = 0.0;
    nf
}

pub(super) fn l1_cache_key(params: &AdjustParams, dcp_profile_path: Option<&Path>) -> Result<String> {
    Ok(serde_json::to_string(&(l1_params(params), dcp_profile_path))?)
}

pub(super) fn geometry_cache_key(
    params: &AdjustParams,
    revision: u64,
    dcp_profile_path: Option<&Path>,
) -> Result<String> {
    Ok(serde_json::to_string(&(
        revision,
        l1_params(params),
        dcp_profile_path,
    ))?)
}

pub(super) fn recipe_has_l3_grading(
    recipe: &Recipe,
    params: &AdjustParams,
    hyq_active: bool,
    qyg_active: bool,
    eye_whiten_active: bool,
    body_hl_active: bool,
    body_skin_unify_active: bool,
) -> Result<bool> {
    if !recipe.local_curves.is_empty() || recipe.curves != Recipe::default().curves {
        return Ok(true);
    }
    if params.exposure != 0.0
        || params.brightness != 0.0
        || params.contrast != 0.0
        || params.highlights != 0.0
        || params.shadows != 0.0
        || params.whites != 0.0
        || params.blacks != 0.0
        || params.temperature != 0.0
        || params.tint != 0.0
        || params.vibrance != 0.0
        || params.saturation != 0.0
        || params.clarity != 0.0
        || params.dehaze != 0.0
        || params.texture != 0.0
        || params.vignette != 0.0
        || params.skin_smooth != 0.0
        || params.skin_whiten != 0.0
        || params.skin_ruddy != 0.0
        || params.lt_exposure != 0.0
    {
        return Ok(true);
    }
    let l1_json = serde_json::to_vec(&l1_params(params))?;
    let l3_json = serde_json::to_vec(&without_retouch_model_params(
        *params,
        hyq_active,
        qyg_active,
        eye_whiten_active,
        body_hl_active,
        body_skin_unify_active,
    ))?;
    Ok(l1_json != l3_json)
}
