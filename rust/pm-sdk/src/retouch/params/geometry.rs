//! L1 selection, anatomical dependencies and invalidation share the same control groups.
use super::{AdjustParams, Path, Result, WarpZoneMask};
use crate::structured_hash::structured_hash;

const SMILE: WarpZoneMask = WarpZoneMask::MOUTH.union(WarpZoneMask::LOWER_JAW_CHEEK);
const FACE_FRAME: WarpZoneMask = SMILE
    .union(WarpZoneMask::EYE)
    .union(WarpZoneMask::NOSE)
    .union(WarpZoneMask::HAIR);

// Preserve optional overrides and the exact float identity used by the cache.
fn control_bits(value: impl Into<Option<f32>>) -> Option<u32> {
    value.into().map(f32::to_bits)
}

// Region keys and invalidation must agree on every control's footprint.
macro_rules! warp_controls {
    ($($zones:expr => { $($field:ident),+ $(,)? }),+ $(,)?) => {
        fn copy_warp_controls(dst: &mut AdjustParams, src: &AdjustParams, keep: WarpZoneMask) {
            $(if keep.intersects($zones) {
                $(dst.$field = src.$field;)+
            })+
        }

        fn changed_warp_zones(a: &AdjustParams, b: &AdjustParams) -> WarpZoneMask {
            let mut delta = WarpZoneMask::NONE;
            $(if $(control_bits(a.$field) != control_bits(b.$field))||+ {
                delta = delta.union($zones);
            })+
            delta
        }
    };
}

warp_controls! {
    WarpZoneMask::EYE => {
        eye_size, eye_dist, eye_dist_left, eye_dist_right, eye_width, eye_height, eye_tilt,
        eye_corner_in, eye_corner_out, eye_lid_down, pupil_size, eye_pos, brow_height,
        brow_thick, brow_len, brow_tilt, brow_tail, brow_dist, brow_dist_left,
        brow_dist_right, brow_shape, eye_size_left, eye_size_right, pupil_size_left,
        pupil_size_right, eye_height_left, eye_height_right, eye_width_left, eye_width_right,
        eye_pos_left, eye_pos_right, eye_corner_in_left, eye_corner_in_right,
        eye_corner_out_left, eye_corner_out_right, eye_lid_down_left, eye_lid_down_right,
        eye_tilt_left, eye_tilt_right, brow_thick_left, brow_thick_right, brow_tilt_left,
        brow_tilt_right, brow_height_left, brow_height_right, brow_shape_left,
        brow_shape_right, brow_len_left, brow_len_right, brow_tail_left, brow_tail_right,
        eye_sym, eye_sym_hori, eye_sym_size, eye_sym_ref,
    },
    WarpZoneMask::NOSE => {
        nose_size, nose_len, nose_tip, nose_wing, nose_bridge, nose_root, nose_shift,
    },
    WarpZoneMask::MOUTH => {
        mouth_size, mouth_width, mouth_pos, upper_lip, lower_lip, mouth_shift, mouth_m,
        mouth_tilt, philtrum, gum_reduce, gum_reduce_left, gum_reduce_right,
    },
    SMILE => {
        smile, smile_3d,
    },
    FACE_FRAME => {
        face_small,
    },
    WarpZoneMask::LOWER_JAW_CHEEK => {
        face_slim, face_slim_left, face_slim_right, face_fluency, v_face, chin_len,
        chin_sharp, quangu, hegu, face_width, temple, dianxiaba, shouxiaba, sym_liquify,
        v_face_left, v_face_right, temple_left, temple_right, face_width_left,
        face_width_right, quangu_left, quangu_right, hegu_left, hegu_right, chin_sharp_left,
        chin_sharp_right, short_face, chin_tuck, mid_face, lower_face, forehead_width,
        forehead_width_left, forehead_width_right, forehead_height, forehead_height_left,
        forehead_height_right, face3d_pitch, face3d_yaw, face3d_roll,
    },
    WarpZoneMask::BODY => {
        body_slim, body_slim_inc, body_height, little_head, neck_len, slim_neck, swan_neck,
        right_shoulder, right_shoulder_left, right_shoulder_right, slim_arm, slim_waist, hips,
        thigh, calf, pregnant_protect, body_bg_protect, long_legs, body_fluency,
        chest_enlarge, chest_lift, shoulder_width, shoulder_width_left, shoulder_width_right,
        waist_len, upper_body_len, long_legs_thigh, long_legs_calf,
    },
    WarpZoneMask::HAIR => {
        hairline, hair_crown, hair_crown_top, hair_volume, hair_volume_left,
        hair_volume_right,
    },
}

macro_rules! frame_controls {
    ($($field:ident),+ $(,)?) => {
        fn copy_frame(dst: &mut AdjustParams, src: &AdjustParams) {
            dst.crop = src.crop;
            $(dst.$field = src.$field;)+
        }

        fn same_frame(a: &AdjustParams, b: &AdjustParams) -> bool {
            a.crop == b.crop $(&& a.$field.to_bits() == b.$field.to_bits())+
        }
    };
}

frame_controls! {
    rotate, zoom, pan_x, pan_y, distortion, chromatic_aberration, keystone_v, keystone_h,
    lens_profile_mode, lens_distortion_amount, lens_tca_amount, lens_vignette_amount,
    lens_auto_crop, ai_denoise_amount, profile_amount,
}

pub(crate) fn l1_params(p: &AdjustParams) -> AdjustParams {
    l1_params_for_zones(p, WarpZoneMask::ALL)
}

pub(crate) fn l1_params_for_zones(p: &AdjustParams, zones: WarpZoneMask) -> AdjustParams {
    let mut out = AdjustParams {
        active_face: p.active_face,
        role_beauty_enabled: p.role_beauty_enabled,
        active_role_filter: p.active_role_filter,
        face_role_overrides: p.face_role_overrides,
        // Regional cache keys exclude the source color profile.
        profile_amount: 0.0,
        ..*AdjustParams::defaults()
    };
    if zones.intersects(WarpZoneMask::GLOBAL_FRAME) {
        copy_frame(&mut out, p);
    }
    copy_warp_controls(&mut out, p, zones);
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
    copy_warp_controls(&mut out, AdjustParams::defaults(), WarpZoneMask::ALL);
    out.reshape_sides_version = None;
    out
}

fn same_portrait_target(a: &AdjustParams, b: &AdjustParams) -> bool {
    matches!((a.face_selection(), b.face_selection()), (Ok(old), Ok(new)) if old == new)
        && a.role_selection() == b.role_selection()
}

pub(in crate::retouch) fn same_non_liquify_frame_transform(
    a: &AdjustParams,
    b: &AdjustParams,
) -> bool {
    same_portrait_target(a, b) && same_frame(a, b)
}

/// Compare the two normalized L1 snapshots directly. One pass covers shared
/// controls such as smile and small face without serializing six recipe pairs.
pub(crate) fn warp_delta_mask(a: &AdjustParams, b: &AdjustParams) -> WarpZoneMask {
    if !same_portrait_target(a, b) {
        return WarpZoneMask::ALL;
    }
    let full_frame_matches = same_frame(a, b)
        && a.body_height.to_bits() == b.body_height.to_bits()
        && a.long_legs.to_bits() == b.long_legs.to_bits()
        && a.long_legs_thigh.to_bits() == b.long_legs_thigh.to_bits()
        && a.long_legs_calf.to_bits() == b.long_legs_calf.to_bits();
    let delta = changed_warp_zones(a, b);
    if full_frame_matches {
        delta
    } else {
        delta.union(WarpZoneMask::GLOBAL_FRAME)
    }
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
