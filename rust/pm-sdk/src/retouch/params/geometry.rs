//! L1 selection, anatomical dependencies and invalidation share the same control groups.
use super::{AdjustParams, Path, Result, WarpZoneMask};
use crate::structured_hash::structured_hash;

const SMILE: WarpZoneMask = WarpZoneMask::MOUTH.union(WarpZoneMask::LOWER_JAW_CHEEK);
const FACE_FRAME: WarpZoneMask = SMILE
    .union(WarpZoneMask::EYE)
    .union(WarpZoneMask::NOSE)
    .union(WarpZoneMask::HAIR);

// Preserve the distinction between omitted side overrides and a present zero.
// Grouping by the affected anatomy also covers controls shared across zones.
macro_rules! warp_controls {
    ($($zones:expr => { $($field:ident: $neutral:expr),+ $(,)? }),+ $(,)?) => {
        fn copy_warp_controls(dst: &mut AdjustParams, src: &AdjustParams) {
            $($(dst.$field = src.$field;)+)+
        }

        fn retain_warp_zones(dst: &mut AdjustParams, keep: WarpZoneMask) {
            $(if !keep.intersects($zones) {
                $(dst.$field = $neutral;)+
            })+
        }
    };
}

warp_controls! {
    WarpZoneMask::EYE => {
        eye_size: 0.0,
        eye_dist: 0.0,
        eye_dist_left: None,
        eye_dist_right: None,
        eye_width: 0.0,
        eye_height: 0.0,
        eye_tilt: 0.0,
        eye_corner_in: 0.0,
        eye_corner_out: 0.0,
        eye_lid_down: 0.0,
        pupil_size: 0.0,
        eye_pos: 0.0,
        brow_height: 0.0,
        brow_thick: 0.0,
        brow_len: 0.0,
        brow_tilt: 0.0,
        brow_tail: 0.0,
        brow_dist: 0.0,
        brow_dist_left: None,
        brow_dist_right: None,
        brow_shape: 0.0,
        eye_size_left: 0.0,
        eye_size_right: 0.0,
        pupil_size_left: 0.0,
        pupil_size_right: 0.0,
        eye_height_left: 0.0,
        eye_height_right: 0.0,
        eye_width_left: 0.0,
        eye_width_right: 0.0,
        eye_pos_left: 0.0,
        eye_pos_right: 0.0,
        eye_corner_in_left: 0.0,
        eye_corner_in_right: 0.0,
        eye_corner_out_left: 0.0,
        eye_corner_out_right: 0.0,
        eye_lid_down_left: 0.0,
        eye_lid_down_right: 0.0,
        eye_tilt_left: 0.0,
        eye_tilt_right: 0.0,
        brow_thick_left: 0.0,
        brow_thick_right: 0.0,
        brow_tilt_left: 0.0,
        brow_tilt_right: 0.0,
        brow_height_left: 0.0,
        brow_height_right: 0.0,
        brow_shape_left: 0.0,
        brow_shape_right: 0.0,
        brow_len_left: 0.0,
        brow_len_right: 0.0,
        brow_tail_left: 0.0,
        brow_tail_right: 0.0,
        eye_sym: 0.0,
        eye_sym_hori: 100.0,
        eye_sym_size: 100.0,
        eye_sym_ref: 0.0,
    },
    WarpZoneMask::NOSE => {
        nose_size: 0.0,
        nose_len: 0.0,
        nose_tip: 0.0,
        nose_wing: 0.0,
        nose_bridge: 0.0,
        nose_root: 0.0,
        nose_shift: 0.0,
    },
    WarpZoneMask::MOUTH => {
        mouth_size: 0.0,
        mouth_width: 0.0,
        mouth_pos: 0.0,
        upper_lip: 0.0,
        lower_lip: 0.0,
        mouth_shift: 0.0,
        mouth_m: 0.0,
        mouth_tilt: 0.0,
        philtrum: 0.0,
        gum_reduce: 0.0,
        gum_reduce_left: 0.0,
        gum_reduce_right: 0.0,
    },
    SMILE => {
        smile: 0.0,
        smile_3d: 0.0,
    },
    FACE_FRAME => {
        face_small: 0.0,
    },
    WarpZoneMask::LOWER_JAW_CHEEK => {
        face_slim: 0.0,
        face_slim_left: 0.0,
        face_slim_right: 0.0,
        face_fluency: 0.0,
        v_face: 0.0,
        chin_len: 0.0,
        chin_sharp: 0.0,
        quangu: 0.0,
        hegu: 0.0,
        face_width: 0.0,
        temple: 0.0,
        dianxiaba: 0.0,
        shouxiaba: 0.0,
        sym_liquify: 0.0,
        v_face_left: 0.0,
        v_face_right: 0.0,
        temple_left: 0.0,
        temple_right: 0.0,
        face_width_left: 0.0,
        face_width_right: 0.0,
        quangu_left: 0.0,
        quangu_right: 0.0,
        hegu_left: 0.0,
        hegu_right: 0.0,
        chin_sharp_left: 0.0,
        chin_sharp_right: 0.0,
        short_face: 0.0,
        chin_tuck: 0.0,
        mid_face: 0.0,
        lower_face: 0.0,
        forehead_width: 0.0,
        forehead_width_left: None,
        forehead_width_right: None,
        forehead_height: 0.0,
        forehead_height_left: None,
        forehead_height_right: None,
        face3d_pitch: 0.0,
        face3d_yaw: 0.0,
        face3d_roll: 0.0,
    },
    WarpZoneMask::BODY => {
        body_slim: 0.0,
        body_slim_inc: 0.0,
        body_height: 0.0,
        little_head: 0.0,
        neck_len: 0.0,
        slim_neck: 0.0,
        swan_neck: 0.0,
        right_shoulder: 0.0,
        slim_arm: 0.0,
        slim_waist: 0.0,
        hips: 0.0,
        thigh: 0.0,
        calf: 0.0,
        pregnant_protect: 0.0,
        body_bg_protect: 1.0,
        long_legs: 0.0,
        body_fluency: 0.0,
        chest_enlarge: 0.0,
        chest_lift: 0.0,
        shoulder_width: 0.0,
        waist_len: 0.0,
        upper_body_len: 0.0,
        long_legs_thigh: 0.0,
        long_legs_calf: 0.0,
    },
    WarpZoneMask::HAIR => {
        hairline: 0.0,
        hair_crown: 0.0,
        hair_crown_top: 0.0,
        hair_volume: 0.0,
        hair_volume_left: 0.0,
        hair_volume_right: 0.0,
    },
}

pub(crate) fn l1_params(p: &AdjustParams) -> AdjustParams {
    let mut out = AdjustParams {
        crop: p.crop,
        rotate: p.rotate,
        zoom: p.zoom,
        pan_x: p.pan_x,
        pan_y: p.pan_y,
        distortion: p.distortion,
        chromatic_aberration: p.chromatic_aberration,
        keystone_v: p.keystone_v,
        keystone_h: p.keystone_h,
        lens_profile_mode: p.lens_profile_mode,
        lens_distortion_amount: p.lens_distortion_amount,
        lens_tca_amount: p.lens_tca_amount,
        lens_vignette_amount: p.lens_vignette_amount,
        lens_auto_crop: p.lens_auto_crop,
        active_face: p.active_face,
        role_beauty_enabled: p.role_beauty_enabled,
        active_role_filter: p.active_role_filter,
        face_role_overrides: p.face_role_overrides,
        reshape_sides_version: p.reshape_sides_version,
        ai_denoise_amount: p.ai_denoise_amount,
        profile_amount: p.profile_amount,
        ..AdjustParams::default()
    };
    copy_warp_controls(&mut out, p);
    out.normalize_reshape_key();
    out
}

pub(crate) fn l1_params_for_zones(p: &AdjustParams, zones: WarpZoneMask) -> AdjustParams {
    let mut out = l1_params(p);
    if !zones.intersects(WarpZoneMask::GLOBAL_FRAME) {
        out.crop = crate::CropSettings::default();
        out.rotate = 0.0;
        out.zoom = 1.0;
        out.pan_x = 0.0;
        out.pan_y = 0.0;
        out.distortion = 0.0;
        out.chromatic_aberration = 0.0;
        out.keystone_v = 0.0;
        out.keystone_h = 0.0;
        let def = AdjustParams::default();
        out.lens_profile_mode = def.lens_profile_mode;
        out.lens_distortion_amount = def.lens_distortion_amount;
        out.lens_tca_amount = def.lens_tca_amount;
        out.lens_vignette_amount = def.lens_vignette_amount;
        out.lens_auto_crop = def.lens_auto_crop;
        out.ai_denoise_amount = 0.0;
        out.profile_amount = 0.0;
        out.lens_blur_amount = 0.0;
        out.lens_blur_focus = 0.5;
        out.lens_blur_range = 0.2;
        out.lens_blur_catseye = 0.0;
    }
    retain_warp_zones(&mut out, zones);
    if !zones.intersects(WarpZoneMask::LOWER_JAW_CHEEK) {
        out.retouch_double_chin = 0.0;
        out.retouch_double_chin_fold = 100.0;
        out.retouch_double_chin_shadow = 0.0;
    }
    out.normalize_reshape_key();
    out
}

pub(in crate::retouch) fn non_face_l1_params(p: &AdjustParams) -> AdjustParams {
    let mut nf = l1_params_for_zones(
        p,
        WarpZoneMask::GLOBAL_FRAME
            .union(WarpZoneMask::BODY)
            .union(WarpZoneMask::HAIR),
    );
    nf.hair_volume = 0.0;
    nf.hair_volume_left = 0.0;
    nf.hair_volume_right = 0.0;
    nf
}

/// Return a copy of `p` with all face/body/hair liquify warp sliders reset to defaults while
/// preserving every L3 grading, crop/lens, retouch strength, and overlay parameter.
pub(in crate::retouch) fn strip_liquify_params(p: &AdjustParams) -> AdjustParams {
    let mut out = *p;
    retain_warp_zones(&mut out, WarpZoneMask::NONE);
    out.reshape_sides_version = None;
    out
}

fn same_frame(a: &AdjustParams, b: &AdjustParams) -> bool {
    a.crop == b.crop
        && a.rotate.to_bits() == b.rotate.to_bits()
        && a.zoom.to_bits() == b.zoom.to_bits()
        && a.pan_x.to_bits() == b.pan_x.to_bits()
        && a.pan_y.to_bits() == b.pan_y.to_bits()
        && a.distortion.to_bits() == b.distortion.to_bits()
        && a.chromatic_aberration.to_bits() == b.chromatic_aberration.to_bits()
        && a.keystone_v.to_bits() == b.keystone_v.to_bits()
        && a.keystone_h.to_bits() == b.keystone_h.to_bits()
        && a.lens_profile_mode.to_bits() == b.lens_profile_mode.to_bits()
        && a.lens_distortion_amount.to_bits() == b.lens_distortion_amount.to_bits()
        && a.lens_tca_amount.to_bits() == b.lens_tca_amount.to_bits()
        && a.lens_vignette_amount.to_bits() == b.lens_vignette_amount.to_bits()
        && a.lens_auto_crop.to_bits() == b.lens_auto_crop.to_bits()
        && a.ai_denoise_amount.to_bits() == b.ai_denoise_amount.to_bits()
        && a.profile_amount.to_bits() == b.profile_amount.to_bits()
}

pub(in crate::retouch) fn same_non_liquify_frame_transform(
    a: &AdjustParams,
    b: &AdjustParams,
) -> bool {
    a.active_face.to_bits() == b.active_face.to_bits()
        && crate::retouch::role_routing::role_policy_key(a)
            == crate::retouch::role_routing::role_policy_key(b)
        && same_frame(a, b)
}

/// A failed serialization cannot prove that either cached input is reusable.
fn same_zone(a: &AdjustParams, b: &AdjustParams, zone: WarpZoneMask) -> bool {
    let digest = |p: &AdjustParams| structured_hash(&l1_params_for_zones(p, zone));
    matches!((digest(a), digest(b)), (Ok(old), Ok(new)) if old == new)
}

pub(crate) fn warp_delta_mask(a: &AdjustParams, b: &AdjustParams) -> WarpZoneMask {
    if (a.active_face - b.active_face).abs() > 1e-4
        || crate::retouch::role_routing::role_policy_key(a)
            != crate::retouch::role_routing::role_policy_key(b)
    {
        return WarpZoneMask::ALL;
    }
    let full_frame_matches = same_frame(a, b)
        && a.body_height.to_bits() == b.body_height.to_bits()
        && a.long_legs.to_bits() == b.long_legs.to_bits()
        && a.long_legs_thigh.to_bits() == b.long_legs_thigh.to_bits()
        && a.long_legs_calf.to_bits() == b.long_legs_calf.to_bits();
    let mut delta = if full_frame_matches {
        WarpZoneMask::NONE
    } else {
        WarpZoneMask::GLOBAL_FRAME
    };
    for zone in [
        WarpZoneMask::EYE,
        WarpZoneMask::NOSE,
        WarpZoneMask::MOUTH,
        WarpZoneMask::LOWER_JAW_CHEEK,
        WarpZoneMask::BODY,
        WarpZoneMask::HAIR,
    ] {
        if !same_zone(a, b, zone) {
            delta = delta.union(zone);
        }
    }
    delta
}

pub(in crate::retouch) fn l1_cache_key(
    params: &AdjustParams,
    dcp_profile_path: Option<&Path>,
    lens_profile_override: Option<&str>,
) -> Result<String> {
    Ok(format!(
        "{:016x}",
        structured_hash(&(l1_params(params), dcp_profile_path, lens_profile_override,))?
    ))
}

pub(in crate::retouch) fn geometry_cache_key(
    params: &AdjustParams,
    revision: u64,
    dcp_profile_path: Option<&Path>,
    lens_profile_override: Option<&str>,
) -> Result<String> {
    Ok(format!(
        "{:016x}",
        structured_hash(&(
            revision,
            l1_params(params),
            dcp_profile_path,
            lens_profile_override,
        ))?
    ))
}
