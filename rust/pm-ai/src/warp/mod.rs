//! Landmark-derived facial reshape kernels for the GPU/CPU warp pipeline.
//! Uses InsightFace 2D-106 topology and an eye-aligned face coordinate frame,
//! porting Native's `EyeRefine_Liquid`, `Local_Warp` (Scale & Translate),
//! and `USE_MASK_SRC_PROTECT` anatomical feature protection.

use self::kernel::{add2, dot, len, mul, sub, LocalFrame};
use crate::Face;
use anyhow::{bail, Result};
use pm_render_contract::MAX_WARP_ANCHORS;

mod analytic;
use analytic::{AnalyticWarp, EyeAxis, EyeMotion, Motion, WarpOp};
use pm_render_contract::gpu_abi::{warp_mode_b as wire, WarpProtectMask as Protect};

// Public names retained for callers that still exchange raw 64-row anchor blocks.
pub use pm_render_contract::gpu_abi::warp_mode_b::{
    HEADER_ROWS as NATIVE_HEADER_ROWS, MAX_OPS as NATIVE_MAX_OPS,
    OP_ANISO_SCALE as NATIVE_OP_ANISO_SCALE, OP_PUSH as NATIVE_OP_PUSH,
    OP_ROTATE as NATIVE_OP_ROTATE, OP_SCALE as NATIVE_OP_SCALE,
    SENTINEL as NATIVE_MODE_SENTINEL,
};
pub const PROTECT_NONE: u32 = Protect::NONE.bits();
pub const PROTECT_EYES: u32 = Protect::EYES.bits();
pub const PROTECT_NOSE: u32 = Protect::NOSE.bits();
pub const PROTECT_MOUTH: u32 = Protect::MOUTH.bits();
pub const PROTECT_SOFT_65: u32 = Protect::SOFT_65.bits();
pub const PROTECT_SEM_TEETH: u32 = Protect::SEM_TEETH.bits();
pub const PROTECT_SEM_EYES: u32 = Protect::SEM_EYES.bits();
pub const PROTECT_SEM_HEAD: u32 = Protect::SEM_HEAD.bits();
pub const PROTECT_SEM_GLASSES: u32 = Protect::SEM_GLASSES.bits();
pub const PROTECT_SEM_BROWS: u32 = Protect::SEM_BROWS.bits();
pub const PROTECT_SEM_BG: u32 = Protect::SEM_BG.bits();

pub(crate) mod body_local_kernels;
pub mod body_shaping_controls;
pub mod body_shaping_geometry;
pub mod body_shaping_height;
pub mod body_shaping_height_items;
pub mod body_shaping_legs;
pub mod body_shaping_mesh;
pub mod body_shaping_program;
pub mod dense;
mod face;
pub mod gingiva;
mod head_narrow;
mod kernel;
mod subdiv2d;
pub(crate) mod neck_anchors;
pub(crate) mod neck_local_warp;
mod uv_mesh;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod routing_tests;

pub use dense::{prewarm_semantic_guard, register_analysis_warp_identity, build_dense_warp_field,
    build_dense_warp_field_with_max_edge, build_dense_warp_with_report,
    build_dense_warp_with_role_policy, DenseWarpBuild, DenseWarpField};
pub use body_shaping_program::{BodyFeatureSupport, BodySupportReport, BodySupportStatus, PreparedBodyProgram};
pub use face::{build_anchors, build_geometry_table, build_geometry_tables};

/// Each anchor is a row of four little-endian f32 coordinates. The count
/// excludes padding that may be required by the receiving backend.
#[derive(Clone, Debug, PartialEq)]
pub struct WarpAnchorTable {
    pub anchor_count: u32,
    pub rgba_f32: Vec<u8>,
}

impl WarpAnchorTable {
    pub fn from_anchors<I>(anchors: I) -> Result<Self>
    where
        I: IntoIterator<Item = ([f32; 2], [f32; 2])>,
    {
        let mut rgba_f32 = Vec::new();
        let mut anchor_count = 0u32;
        for (origin, target) in anchors {
            if anchor_count >= MAX_WARP_ANCHORS {
                bail!("warp anchor capacity exceeds {MAX_WARP_ANCHORS}");
            }
            let row = [origin[0], origin[1], target[0], target[1]];
            if !row.into_iter().all(f32::is_finite) {
                bail!("warp anchor metadata contains a non-finite coordinate");
            }
            for value in row {
                rgba_f32.extend_from_slice(&value.to_le_bytes());
            }
            anchor_count += 1;
        }
        Ok(Self {
            anchor_count,
            rgba_f32,
        })
    }
}

/// Face controls already sampled by the SDK's image-space gingiva pass.
/// The following geometry stage still needs their forward landmark map.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GingivaPrefix {
    pub smile: f32,
    pub smile_3d: f32,
    pub upper_lip: f32,
}

/// Facial & body reshape params (all -100..100 or 0..100; `body_bg_protect` defaults to `1.0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LiquifyParams {
    pub face_slim: f32,
    pub face_slim_left: f32,
    pub face_slim_right: f32,
    pub face_fluency: f32,
    pub face_small: f32,
    pub v_face: f32,
    pub chin_len: f32,
    pub chin_sharp: f32,
    pub eye_size: f32,
    pub eye_dist: f32,
    pub eye_dist_left: Option<f32>,
    pub eye_dist_right: Option<f32>,
    pub nose_size: f32,
    pub mouth_size: f32,
    pub mouth_width: f32,
    pub body_slim: f32,
    // Extended facial contour
    pub quangu: f32,
    pub hegu: f32,
    pub face_width: f32,
    pub temple: f32,
    pub dianxiaba: f32,
    pub shouxiaba: f32,
    pub sym_liquify: f32,
    // Extended eyes
    pub eye_width: f32,
    pub eye_height: f32,
    pub eye_tilt: f32,
    pub eye_corner_in: f32,
    pub eye_corner_out: f32,
    pub eye_lid_down: f32,
    // Extended nose
    pub nose_len: f32,
    pub nose_tip: f32,
    pub nose_wing: f32,
    pub nose_bridge: f32,
    pub nose_root: f32,
    // Extended mouth & expression
    pub mouth_pos: f32,
    pub upper_lip: f32,
    pub lower_lip: f32,
    pub smile: f32,
    // Brows
    pub brow_height: f32,
    pub brow_thick: f32,
    pub brow_len: f32,
    pub brow_tilt: f32,
    pub brow_tail: f32,
    // Hairline, crown & lateral volume
    pub hairline: f32,
    pub hair_crown: f32,
    pub hair_crown_top: f32,
    pub hair_volume: f32,
    pub hair_volume_left: f32,
    pub hair_volume_right: f32,
    // Extended body
    pub body_slim_inc: f32,
    pub body_height: f32,
    pub long_legs: f32,
    pub little_head: f32,
    pub neck_len: f32,
    pub slim_neck: f32,
    pub swan_neck: f32,
    pub right_shoulder: f32,
    pub right_shoulder_left: f32,
    pub right_shoulder_right: f32,
    pub slim_arm: f32,
    pub slim_waist: f32,
    pub hips: f32,
    pub thigh: f32,
    pub calf: f32,
    pub pregnant_protect: f32,
    pub body_bg_protect: f32,
    // Submental double-chin contour tuck (driven by retouch_sxb / retouch_sxb_cd)
    pub double_chin: f32,
    // Left/right facial contour splits
    pub v_face_left: f32,
    pub v_face_right: f32,
    pub temple_left: f32,
    pub temple_right: f32,
    pub face_width_left: f32,
    pub face_width_right: f32,
    pub quangu_left: f32,
    pub quangu_right: f32,
    pub hegu_left: f32,
    pub hegu_right: f32,
    pub chin_sharp_left: f32,
    pub chin_sharp_right: f32,
    // Extended face proportions & features
    pub short_face: f32,
    pub chin_tuck: f32,
    pub philtrum: f32,
    pub mid_face: f32,
    pub lower_face: f32,
    pub forehead_width: f32,
    pub forehead_width_left: Option<f32>,
    pub forehead_width_right: Option<f32>,
    pub forehead_height: f32,
    pub forehead_height_left: Option<f32>,
    pub forehead_height_right: Option<f32>,
    pub pupil_size: f32,
    pub eye_pos: f32,
    pub nose_shift: f32,
    pub mouth_shift: f32,
    pub mouth_m: f32,
    pub mouth_tilt: f32,
    pub brow_dist: f32,
    pub brow_dist_left: Option<f32>,
    pub brow_dist_right: Option<f32>,
    pub brow_shape: f32,
    // Extended body sculpting
    pub body_fluency: f32,
    pub chest_enlarge: f32,
    pub chest_lift: f32,
    pub shoulder_width: f32,
    pub shoulder_width_left: f32,
    pub shoulder_width_right: f32,
    pub waist_len: f32,
    pub upper_body_len: f32,
    pub long_legs_thigh: f32,
    pub long_legs_calf: f32,
    // Left/right independent eye & brow sculpting splits
    pub eye_size_left: f32,
    pub eye_size_right: f32,
    pub pupil_size_left: f32,
    pub pupil_size_right: f32,
    pub eye_height_left: f32,
    pub eye_height_right: f32,
    pub eye_width_left: f32,
    pub eye_width_right: f32,
    pub eye_pos_left: f32,
    pub eye_pos_right: f32,
    pub eye_corner_in_left: f32,
    pub eye_corner_in_right: f32,
    pub eye_corner_out_left: f32,
    pub eye_corner_out_right: f32,
    pub eye_lid_down_left: f32,
    pub eye_lid_down_right: f32,
    pub eye_tilt_left: f32,
    pub eye_tilt_right: f32,
    pub brow_thick_left: f32,
    pub brow_thick_right: f32,
    pub brow_tilt_left: f32,
    pub brow_tilt_right: f32,
    pub brow_height_left: f32,
    pub brow_height_right: f32,
    pub brow_shape_left: f32,
    pub brow_shape_right: f32,
    pub brow_len_left: f32,
    pub brow_len_right: f32,
    pub brow_tail_left: f32,
    pub brow_tail_right: f32,
    // Gum reduction (#58b) & Eye symmetry (#68a)
    pub gum_reduce: f32,
    pub gum_reduce_left: f32,
    pub gum_reduce_right: f32,
    pub gingiva_prefix: Option<GingivaPrefix>,
    pub eye_sym: f32,
    pub eye_sym_hori: f32,
    pub eye_sym_size: f32,
    pub eye_sym_ref: f32,
    // 3D Face Reshape (#58c) & 3D Smile (#62d)
    pub face3d_pitch: f32,
    pub face3d_yaw: f32,
    pub face3d_roll: f32,
    pub smile_3d: f32,
}

impl Default for LiquifyParams {
    fn default() -> Self {
        Self {
            face_slim: 0.0,
            face_slim_left: 0.0,
            face_slim_right: 0.0,
            face_fluency: 0.0,
            face_small: 0.0,
            v_face: 0.0,
            chin_len: 0.0,
            chin_sharp: 0.0,
            eye_size: 0.0,
            eye_dist: 0.0,
            eye_dist_left: None,
            eye_dist_right: None,
            nose_size: 0.0,
            mouth_size: 0.0,
            mouth_width: 0.0,
            body_slim: 0.0,
            quangu: 0.0,
            hegu: 0.0,
            face_width: 0.0,
            temple: 0.0,
            dianxiaba: 0.0,
            shouxiaba: 0.0,
            sym_liquify: 0.0,
            eye_width: 0.0,
            eye_height: 0.0,
            eye_tilt: 0.0,
            eye_corner_in: 0.0,
            eye_corner_out: 0.0,
            eye_lid_down: 0.0,
            nose_len: 0.0,
            nose_tip: 0.0,
            nose_wing: 0.0,
            nose_bridge: 0.0,
            nose_root: 0.0,
            mouth_pos: 0.0,
            upper_lip: 0.0,
            lower_lip: 0.0,
            smile: 0.0,
            brow_height: 0.0,
            brow_thick: 0.0,
            brow_len: 0.0,
            brow_tilt: 0.0,
            brow_tail: 0.0,
            hairline: 0.0,
            hair_crown: 0.0,
            hair_crown_top: 0.0,
            hair_volume: 0.0,
            hair_volume_left: 0.0,
            hair_volume_right: 0.0,
            body_slim_inc: 0.0,
            body_height: 0.0,
            long_legs: 0.0,
            little_head: 0.0,
            neck_len: 0.0,
            slim_neck: 0.0,
            swan_neck: 0.0,
            right_shoulder: 0.0,
            right_shoulder_left: 0.0,
            right_shoulder_right: 0.0,
            slim_arm: 0.0,
            slim_waist: 0.0,
            hips: 0.0,
            thigh: 0.0,
            calf: 0.0,
            pregnant_protect: 0.0,
            body_bg_protect: 1.0,
            double_chin: 0.0,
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
            philtrum: 0.0,
            mid_face: 0.0,
            lower_face: 0.0,
            forehead_width: 0.0,
            forehead_width_left: None,
            forehead_width_right: None,
            forehead_height: 0.0,
            forehead_height_left: None,
            forehead_height_right: None,
            pupil_size: 0.0,
            eye_pos: 0.0,
            nose_shift: 0.0,
            mouth_shift: 0.0,
            mouth_m: 0.0,
            mouth_tilt: 0.0,
            brow_dist: 0.0,
            brow_dist_left: None,
            brow_dist_right: None,
            brow_shape: 0.0,
            body_fluency: 0.0,
            chest_enlarge: 0.0,
            chest_lift: 0.0,
            shoulder_width: 0.0,
            shoulder_width_left: 0.0,
            shoulder_width_right: 0.0,
            waist_len: 0.0,
            upper_body_len: 0.0,
            long_legs_thigh: 0.0,
            long_legs_calf: 0.0,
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
            gum_reduce: 0.0,
            gum_reduce_left: 0.0,
            gum_reduce_right: 0.0,
            gingiva_prefix: None,
            eye_sym: 0.0,
            eye_sym_hori: 0.0,
            eye_sym_size: 0.0,
            eye_sym_ref: 0.0,
            face3d_pitch: 0.0,
            face3d_yaw: 0.0,
            face3d_roll: 0.0,
            smile_3d: 0.0,
        }
    }
}

#[inline]
fn absolute_pair(master: f32, left: Option<f32>, right: Option<f32>) -> [f32; 2] {
    [left, right].map(|v| (v.unwrap_or(master) / 100.0).clamp(-1.0, 1.0))
}

#[inline]
fn split_strength_pair(all: f32, left: f32, right: f32) -> (f32, f32) {
    (
        ((all + left) / 100.0).clamp(-1.0, 1.0),
        ((all + right) / 100.0).clamp(-1.0, 1.0),
    )
}

impl LiquifyParams {
    /// Return a copy with all face-reshaping sliders scaled by `scale` in `[0, 1]`
    /// (used by per-role beauty routing so children receive `0.0x` face-slim / reshape,
    /// elders receive `0.15x`, males receive `0.25x`, and females receive `1.0x`).
    pub fn scale_face_controls(&self, scale: f32) -> Self {
        let s = scale.clamp(0.0, 1.0);
        if (s - 1.0).abs() < 1e-6 {
            return *self;
        }
        let mut out = *self;
        let sm = |v: &mut f32| *v *= s;
        let smo = |v: &mut Option<f32>| {
            if let Some(x) = v {
                *x *= s;
            }
        };
        sm(&mut out.face_slim);
        sm(&mut out.face_slim_left);
        sm(&mut out.face_slim_right);
        sm(&mut out.face_fluency);
        sm(&mut out.face_small);
        sm(&mut out.v_face);
        sm(&mut out.v_face_left);
        sm(&mut out.v_face_right);
        sm(&mut out.chin_len);
        sm(&mut out.chin_sharp);
        sm(&mut out.chin_sharp_left);
        sm(&mut out.chin_sharp_right);
        sm(&mut out.eye_size);
        sm(&mut out.eye_size_left);
        sm(&mut out.eye_size_right);
        sm(&mut out.eye_dist);
        smo(&mut out.eye_dist_left);
        smo(&mut out.eye_dist_right);
        sm(&mut out.nose_size);
        sm(&mut out.mouth_size);
        sm(&mut out.mouth_width);
        sm(&mut out.quangu);
        sm(&mut out.quangu_left);
        sm(&mut out.quangu_right);
        sm(&mut out.hegu);
        sm(&mut out.hegu_left);
        sm(&mut out.hegu_right);
        sm(&mut out.face_width);
        sm(&mut out.face_width_left);
        sm(&mut out.face_width_right);
        sm(&mut out.temple);
        sm(&mut out.temple_left);
        sm(&mut out.temple_right);
        sm(&mut out.dianxiaba);
        sm(&mut out.shouxiaba);
        sm(&mut out.sym_liquify);
        sm(&mut out.eye_width);
        sm(&mut out.eye_width_left);
        sm(&mut out.eye_width_right);
        sm(&mut out.eye_height);
        sm(&mut out.eye_height_left);
        sm(&mut out.eye_height_right);
        sm(&mut out.eye_tilt);
        sm(&mut out.eye_tilt_left);
        sm(&mut out.eye_tilt_right);
        sm(&mut out.eye_corner_in);
        sm(&mut out.eye_corner_in_left);
        sm(&mut out.eye_corner_in_right);
        sm(&mut out.eye_corner_out);
        sm(&mut out.eye_corner_out_left);
        sm(&mut out.eye_corner_out_right);
        sm(&mut out.eye_lid_down);
        sm(&mut out.eye_lid_down_left);
        sm(&mut out.eye_lid_down_right);
        sm(&mut out.nose_len);
        sm(&mut out.nose_tip);
        sm(&mut out.nose_wing);
        sm(&mut out.nose_bridge);
        sm(&mut out.nose_root);
        sm(&mut out.mouth_pos);
        sm(&mut out.upper_lip);
        sm(&mut out.lower_lip);
        sm(&mut out.smile);
        sm(&mut out.brow_height);
        sm(&mut out.brow_height_left);
        sm(&mut out.brow_height_right);
        sm(&mut out.brow_thick);
        sm(&mut out.brow_thick_left);
        sm(&mut out.brow_thick_right);
        sm(&mut out.brow_len);
        sm(&mut out.brow_len_left);
        sm(&mut out.brow_len_right);
        sm(&mut out.brow_tilt);
        sm(&mut out.brow_tilt_left);
        sm(&mut out.brow_tilt_right);
        sm(&mut out.brow_tail);
        sm(&mut out.brow_tail_left);
        sm(&mut out.brow_tail_right);
        sm(&mut out.hairline);
        sm(&mut out.hair_crown);
        sm(&mut out.hair_crown_top);
        sm(&mut out.double_chin);
        sm(&mut out.short_face);
        sm(&mut out.chin_tuck);
        sm(&mut out.philtrum);
        sm(&mut out.mid_face);
        sm(&mut out.lower_face);
        sm(&mut out.forehead_width);
        smo(&mut out.forehead_width_left);
        smo(&mut out.forehead_width_right);
        sm(&mut out.forehead_height);
        smo(&mut out.forehead_height_left);
        smo(&mut out.forehead_height_right);
        sm(&mut out.pupil_size);
        sm(&mut out.pupil_size_left);
        sm(&mut out.pupil_size_right);
        sm(&mut out.eye_pos);
        sm(&mut out.eye_pos_left);
        sm(&mut out.eye_pos_right);
        sm(&mut out.nose_shift);
        sm(&mut out.mouth_shift);
        sm(&mut out.mouth_m);
        sm(&mut out.mouth_tilt);
        sm(&mut out.brow_dist);
        smo(&mut out.brow_dist_left);
        smo(&mut out.brow_dist_right);
        sm(&mut out.brow_shape);
        sm(&mut out.brow_shape_left);
        sm(&mut out.brow_shape_right);
        sm(&mut out.eye_sym);
        sm(&mut out.face3d_pitch);
        sm(&mut out.face3d_yaw);
        sm(&mut out.face3d_roll);
        sm(&mut out.smile_3d);
        if let Some(prefix) = &mut out.gingiva_prefix {
            sm(&mut prefix.smile);
            sm(&mut prefix.smile_3d);
            sm(&mut prefix.upper_lip);
        }
        out
    }

    pub(crate) fn validate_reshape_sides(&self) -> anyhow::Result<()> {
        for (name, master, left, right) in [
            ("eye_dist", self.eye_dist, self.eye_dist_left, self.eye_dist_right),
            ("brow_dist", self.brow_dist, self.brow_dist_left, self.brow_dist_right),
            ("forehead_width", self.forehead_width, self.forehead_width_left, self.forehead_width_right),
            ("forehead_height", self.forehead_height, self.forehead_height_left, self.forehead_height_right),
        ] {
            anyhow::ensure!(
                [Some(master), left, right].into_iter().flatten()
                    .all(|v| (-100.0..=100.0).contains(&v)),
                "{name} values must be finite and in -100..=100"
            );
        }
        Ok(())
    }

    pub fn any_active(&self) -> bool {
        self.contour_active() || self.organ_active() || self.body_active()
    }

    /// True when any jawline/contour deformation is active.
    pub fn contour_active(&self) -> bool {
        self.face_small != 0.0 || self.mouth_m > 0.0 || [
            self.forehead_width_left.unwrap_or(self.forehead_width),
            self.forehead_width_right.unwrap_or(self.forehead_width),
            self.forehead_height_left.unwrap_or(self.forehead_height),
            self.forehead_height_right.unwrap_or(self.forehead_height),
            self.face_slim,
            self.face_slim_left,
            self.face_slim_right,
            self.face_fluency,
            self.v_face,
            self.v_face_left,
            self.v_face_right,
            self.chin_len,
            self.chin_sharp,
            self.chin_sharp_left,
            self.chin_sharp_right,
            self.face3d_pitch,
            self.face3d_yaw,
            self.face3d_roll,
            self.smile_3d,
            self.quangu,
            self.quangu_left,
            self.quangu_right,
            self.hegu,
            self.hegu_left,
            self.hegu_right,
            self.face_width,
            self.face_width_left,
            self.face_width_right,
            self.temple,
            self.temple_left,
            self.temple_right,
            self.dianxiaba,
            self.shouxiaba,
            self.sym_liquify,
            self.double_chin,
            self.short_face,
            self.chin_tuck,
            self.philtrum,
            self.mid_face,
            self.lower_face,
            self.hairline,
            self.hair_crown,
            self.hair_crown_top,
            self.hair_volume,
            self.hair_volume_left,
            self.hair_volume_right,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }

    /// True when any radial or local inner-feature warp uses Mode B analytic ops.
    pub fn organ_active(&self) -> bool {
        // Negative M is a local upper-lip push. Preserve fractional pupil inputs near neutral.
        if self.mouth_m < 0.0 || self.pupil_size != 0.0
            || self.pupil_size_left != 0.0 || self.pupil_size_right != 0.0
        {
            return true;
        }
        [
            self.eye_size,
            self.eye_dist_left.unwrap_or(self.eye_dist),
            self.eye_dist_right.unwrap_or(self.eye_dist),
            self.eye_width,
            self.eye_height,
            self.eye_tilt,
            self.eye_corner_in,
            self.eye_corner_out,
            self.eye_lid_down,
            self.eye_pos,
            self.nose_size,
            self.nose_len,
            self.nose_tip,
            self.nose_wing,
            self.nose_bridge,
            self.nose_root,
            self.nose_shift,
            self.mouth_size,
            self.mouth_width,
            self.mouth_pos,
            self.upper_lip,
            self.lower_lip,
            self.smile,
            self.mouth_shift,
            self.mouth_tilt,
            self.brow_height,
            self.brow_thick,
            self.brow_len,
            self.brow_tilt,
            self.brow_tail,
            self.brow_dist_left.unwrap_or(self.brow_dist),
            self.brow_dist_right.unwrap_or(self.brow_dist),
            self.brow_shape,
            self.eye_size_left,
            self.eye_size_right,
            self.eye_height_left,
            self.eye_height_right,
            self.eye_width_left,
            self.eye_width_right,
            self.eye_pos_left,
            self.eye_pos_right,
            self.eye_corner_in_left,
            self.eye_corner_in_right,
            self.eye_corner_out_left,
            self.eye_corner_out_right,
            self.eye_lid_down_left,
            self.eye_lid_down_right,
            self.eye_tilt_left,
            self.eye_tilt_right,
            self.brow_thick_left,
            self.brow_thick_right,
            self.brow_tilt_left,
            self.brow_tilt_right,
            self.brow_height_left,
            self.brow_height_right,
            self.brow_shape_left,
            self.brow_shape_right,
            self.brow_len_left,
            self.brow_len_right,
            self.brow_tail_left,
            self.brow_tail_right,
            self.gum_reduce,
            self.gum_reduce_left,
            self.gum_reduce_right,
            self.eye_sym,
            self.smile_3d,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }

    /// True when any pose-driven body geometry reshaping control is active.
    pub fn body_active(&self) -> bool {
        if self.slim_waist_requested() || self.shoulder_sides().iter().any(|v| v.abs() > 0.01) {
            return true;
        }
        [
            self.body_slim,
            self.body_slim_inc,
            self.body_height,
            self.long_legs,
            self.little_head,
            self.neck_len,
            self.slim_neck,
            self.swan_neck,
            self.right_shoulder,
            self.slim_arm,
            self.hips,
            self.thigh,
            self.calf,
            self.body_fluency,
            self.chest_enlarge,
            self.chest_lift,
            self.shoulder_width,
            self.waist_len,
            self.upper_body_len,
            self.long_legs_thigh,
            self.long_legs_calf,
        ]
        .iter()
        .any(|v| v.abs() > 0.01)
    }

    fn shoulder_angles(&self) -> [f32; 2] {
        [self.right_shoulder_left, self.right_shoulder_right]
            .map(|side| self.right_shoulder + side)
    }

    fn shoulder_widths(&self) -> [f32; 2] {
        [self.shoulder_width_left, self.shoulder_width_right]
            .map(|side| self.shoulder_width + side)
    }

    /// Additional source-image sides, in the same order for both geometry caches.
    fn shoulder_sides(&self) -> [f32; 4] {
        [
            self.right_shoulder_left,
            self.right_shoulder_right,
            self.shoulder_width_left,
            self.shoulder_width_right,
        ]
    }

    /// Original public 24-field signature. The grid also keys the process and shoulder sides.
    pub fn body_sig_bits(&self) -> [u32; 24] {
        [
            self.body_slim,
            self.body_slim_inc,
            self.body_height,
            self.long_legs,
            self.little_head,
            self.neck_len,
            self.slim_neck,
            self.swan_neck,
            self.right_shoulder,
            self.slim_arm,
            self.slim_waist,
            self.hips,
            self.thigh,
            self.calf,
            self.pregnant_protect,
            self.body_bg_protect,
            self.body_fluency,
            self.chest_enlarge,
            self.chest_lift,
            self.shoulder_width,
            self.waist_len,
            self.upper_body_len,
            self.long_legs_thigh,
            self.long_legs_calf,
        ]
        .map(f32::to_bits)
    }

    /// Deterministic signature of face/head/hair-only reshape controls (excludes body controls).
    pub fn face_sig_bits(&self) -> Vec<u32> {
        let mut p = *self;
        p.body_slim = 0.0;
        p.body_slim_inc = 0.0;
        p.body_height = 0.0;
        p.long_legs = 0.0;
        p.little_head = 0.0;
        p.neck_len = 0.0;
        p.slim_neck = 0.0;
        p.swan_neck = 0.0;
        p.right_shoulder = 0.0;
        p.right_shoulder_left = 0.0;
        p.right_shoulder_right = 0.0;
        p.slim_arm = 0.0;
        p.slim_waist = 0.0;
        p.hips = 0.0;
        p.thigh = 0.0;
        p.calf = 0.0;
        p.pregnant_protect = 0.0;
        p.body_bg_protect = 0.0;
        p.body_fluency = 0.0;
        p.chest_enlarge = 0.0;
        p.chest_lift = 0.0;
        p.shoulder_width = 0.0;
        p.shoulder_width_left = 0.0;
        p.shoulder_width_right = 0.0;
        p.waist_len = 0.0;
        p.upper_body_len = 0.0;
        p.long_legs_thigh = 0.0;
        p.long_legs_calf = 0.0;
        p.as_sig_vec().into_iter().map(f32::to_bits).collect()
    }

    /// Deterministic signature slice for geometry cache invalidation.
    pub fn as_sig_vec(&self) -> Vec<f32> {
        let mut signature = vec![
            self.face_slim,
            self.face_slim_left,
            self.face_slim_right,
            self.face_fluency,
            self.face_small,
            self.v_face,
            self.v_face_left,
            self.v_face_right,
            self.chin_len,
            self.chin_sharp,
            self.chin_sharp_left,
            self.chin_sharp_right,
            self.eye_size,
            self.eye_dist_left.unwrap_or(self.eye_dist),
            self.eye_dist_right.unwrap_or(self.eye_dist),
            self.nose_size,
            self.mouth_size,
            self.mouth_width,
            self.body_slim,
            self.quangu,
            self.quangu_left,
            self.quangu_right,
            self.hegu,
            self.hegu_left,
            self.hegu_right,
            self.face_width,
            self.face_width_left,
            self.face_width_right,
            self.temple,
            self.temple_left,
            self.temple_right,
            self.dianxiaba,
            self.shouxiaba,
            self.sym_liquify,
            self.eye_width,
            self.eye_height,
            self.eye_tilt,
            self.eye_corner_in,
            self.eye_corner_out,
            self.eye_lid_down,
            self.pupil_size,
            self.eye_pos,
            self.nose_len,
            self.nose_tip,
            self.nose_wing,
            self.nose_bridge,
            self.nose_root,
            self.nose_shift,
            self.mouth_pos,
            self.upper_lip,
            self.lower_lip,
            self.smile,
            self.mouth_shift,
            self.mouth_m,
            self.mouth_tilt,
            self.brow_height,
            self.brow_thick,
            self.brow_len,
            self.brow_tilt,
            self.brow_tail,
            self.brow_dist_left.unwrap_or(self.brow_dist),
            self.brow_dist_right.unwrap_or(self.brow_dist),
            self.brow_shape,
            self.hairline,
            self.hair_crown,
            self.hair_crown_top,
            self.hair_volume,
            self.hair_volume_left,
            self.hair_volume_right,
            self.short_face,
            self.chin_tuck,
            self.philtrum,
            self.mid_face,
            self.lower_face,
            self.forehead_width_left.unwrap_or(self.forehead_width),
            self.forehead_width_right.unwrap_or(self.forehead_width),
            self.forehead_height_left.unwrap_or(self.forehead_height),
            self.forehead_height_right.unwrap_or(self.forehead_height),
            self.body_slim_inc,
            self.body_height,
            self.long_legs,
            self.little_head,
            self.neck_len,
            self.slim_neck,
            self.swan_neck,
            self.right_shoulder,
            self.slim_arm,
            self.slim_waist,
            self.hips,
            self.thigh,
            self.calf,
            self.pregnant_protect,
            self.body_bg_protect,
            self.double_chin,
            self.body_fluency,
            self.chest_enlarge,
            self.chest_lift,
            self.shoulder_width,
            self.waist_len,
            self.upper_body_len,
            self.long_legs_thigh,
            self.long_legs_calf,
            self.eye_size_left,
            self.eye_size_right,
            self.pupil_size_left,
            self.pupil_size_right,
            self.eye_height_left,
            self.eye_height_right,
            self.eye_width_left,
            self.eye_width_right,
            self.eye_pos_left,
            self.eye_pos_right,
            self.eye_corner_in_left,
            self.eye_corner_in_right,
            self.eye_corner_out_left,
            self.eye_corner_out_right,
            self.eye_lid_down_left,
            self.eye_lid_down_right,
            self.eye_tilt_left,
            self.eye_tilt_right,
            self.brow_thick_left,
            self.brow_thick_right,
            self.brow_tilt_left,
            self.brow_tilt_right,
            self.brow_height_left,
            self.brow_height_right,
            self.brow_shape_left,
            self.brow_shape_right,
            self.brow_len_left,
            self.brow_len_right,
            self.brow_tail_left,
            self.brow_tail_right,
            self.gum_reduce,
            self.gum_reduce_left,
            self.gum_reduce_right,
            self.eye_sym,
            self.eye_sym_hori,
            self.eye_sym_size,
            self.eye_sym_ref,
            self.face3d_pitch,
            self.face3d_yaw,
            self.face3d_roll,
            self.smile_3d,
        ];
        signature.extend(self.shoulder_sides());
        if let Some(prefix) = self.gingiva_prefix {
            signature.extend([prefix.smile, prefix.smile_3d, prefix.upper_lip]);
        }
        signature
    }
}

struct ChinPush {
    center: [f32; 2],
    radius: f32,
    delta: [f32; 2],
}

fn chin_sharp_pushes(face: &Face, frame: &FaceFrame, p: &LiquifyParams) -> Vec<ChinPush> {
    let (left, right) = split_strength_pair(p.chin_sharp, p.chin_sharp_left, p.chin_sharp_right);
    if left == 0.0 && right == 0.0 {
        return Vec::new();
    }
    let Some(pts) = uv_mesh::resolve_194_points(face, Some(frame)) else {
        return Vec::new();
    };
    let jaw = &pts[crate::anatomy::lm194::JAW];
    let mut pushes = Vec::with_capacity(8);
    for (strength, indices) in [(left, [12, 13, 14, 15]), (right, [20, 19, 18, 17])] {
        if strength == 0.0 {
            continue;
        }
        // Type 1015 (ParamList, FactorList), ordered from the jaw toward the tip.
        let (degree, weights) = if strength > 0.0 {
            (0.85 * strength, [(0.06, 0.06), (0.11, 0.09), (0.08, 0.11), (0.04, 0.04)])
        } else {
            (-strength, [(0.0, 0.0), (0.10, -0.09), (0.08, -0.08), (0.08, -0.04)])
        };
        for (idx, (param, factor)) in indices.into_iter().zip(weights) {
            let center = jaw[idx];
            let toward_root = mul(sub(pts[54], center), 2.0 * param);
            // End each kernel at the tip's midline so adjacent pushes cannot move jaw[16].
            let radius = len(toward_root).min(dot(sub(center, jaw[16]), frame.ex).abs());
            if radius > 1e-4 {
                pushes.push(ChinPush {
                    center,
                    radius,
                    delta: mul(toward_root, degree * degree * factor),
                });
            }
        }
    }
    pushes
}

fn mean_pts(lm: &[[f32; 2]], indices: &[usize]) -> [f32; 2] {
    let mut sx = 0.0f32;
    let mut sy = 0.0f32;
    let n = indices.len().max(1) as f32;
    for &i in indices {
        sx += lm[i][0];
        sy += lm[i][1];
    }
    [sx / n, sy / n]
}

#[derive(Clone, Copy, Debug)]
struct FaceFrame {
    ex: [f32; 2],
    ey: [f32; 2],
    le: [f32; 2],
    re: [f32; 2],
    iod: f32,
    bw: f32,
    fh: f32,
    left_scale: f32,
    right_scale: f32,
    yaw_l: f32,
    yaw_r: f32,
    yaw_mid: f32,
    mouth_center: [f32; 2],
    mouth_half_w: f32,
    mouth_half_h: f32,
    nose_center: [f32; 2],
    nose_w: f32,
    nose_h: f32,
    face_center: [f32; 2],
    prot_eyes: [f32; 4],  // [cx_px, cy_px, rx_px, ry_px]
    prot_nose: [f32; 4],
    prot_mouth: [f32; 4],
}

impl FaceFrame {
    fn from_face(face: &Face) -> Option<Self> {
        if face.landmarks.len() != 106
            || !face
                .landmarks
                .iter()
                .flatten()
                .chain(face.kps.iter().flatten())
                .all(|v| v.is_finite())
        {
            return None;
        }
        let lm = &face.landmarks;

        let l_corners = mul(add2(lm[35], lm[39]), 0.5);
        let l_lids = mul(add2(lm[40], lm[33]), 0.5);
        let le = add2(mul(lm[38], 0.5), mul(add2(l_corners, l_lids), 0.25));

        let r_corners = mul(add2(lm[89], lm[93]), 0.5);
        let r_lids = mul(add2(lm[94], lm[87]), 0.5);
        let re = add2(mul(lm[88], 0.5), mul(add2(r_corners, r_lids), 0.25));

        let eye_vec = sub(re, le);
        let iod = len(eye_vec);
        if !iod.is_finite() || iod < 2.0 {
            return None;
        }
        let ex = [eye_vec[0] / iod, eye_vec[1] / iod];
        let ey = kernel::normal(ex);
        let eye_mid = mul(add2(le, re), 0.5);
        let local = LocalFrame { origin: eye_mid, ex, ey };
        let to_local = |p| local.local(p);
        let to_world = |x, y| add2(eye_mid, local.vector([x, y]));

        let inner_mid = mul(add2(lm[39], lm[89]), 0.5);
        let midline = add2(mul(inner_mid, 0.6), mul(lm[73], 0.4));

        const LEFT_CONTOUR: [usize; 11] = [1, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3];
        const RIGHT_CONTOUR: [usize; 11] = [17, 25, 26, 27, 28, 29, 30, 31, 32, 18, 19];

        let mut w_left = 0.5 * iod;
        for i in LEFT_CONTOUR {
            w_left = w_left.max(dot(sub(midline, lm[i]), ex));
        }
        let mut w_right = 0.5 * iod;
        for i in RIGHT_CONTOUR {
            w_right = w_right.max(dot(sub(lm[i], midline), ex));
        }
        let bw = (w_left + w_right).max(1.4 * iod);
        if !bw.is_finite() || bw < 4.0 {
            return None;
        }
        let half_bw = 0.5 * bw;
        let left_scale = (w_left / half_bw).clamp(0.45, 1.35);
        let right_scale = (w_right / half_bw).clamp(0.45, 1.35);
        let smooth_yaw = |r: f32| -> f32 {
            let t = ((r - 0.35) / (0.85 - 0.35)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let yaw_ratio_l = (w_left / half_bw).clamp(0.0, 1.5);
        let yaw_ratio_r = (w_right / half_bw).clamp(0.0, 1.5);
        let yaw_l = smooth_yaw(yaw_ratio_l).max(0.12);
        let yaw_r = smooth_yaw(yaw_ratio_r).max(0.12);
        let yaw_mid = (yaw_ratio_l.min(yaw_ratio_r) / yaw_ratio_l.max(yaw_ratio_r).max(1e-3))
            .clamp(0.0, 1.0)
            .sqrt();

        let chin_tip = mean_pts(lm, &[8, 0, 24]);
        let fh_eyes_chin = dot(sub(chin_tip, eye_mid), ey).max(0.75 * iod);
        let fh = (fh_eyes_chin * 1.38).max(bw * 0.95);

        let mouth_center = mean_pts(lm, &[52, 61, 66, 62]);
        let mouth_half_w = (0.5 * len(sub(lm[61], lm[52]))).max(0.22 * iod);
        let mouth_half_h = (0.5 * dot(sub(lm[53], lm[63]), ey).abs()).max(0.08 * iod);

        let nose_center = mul(add2(lm[86], mul(add2(lm[78], lm[84]), 0.5)), 0.5);
        let nose_w = len(sub(lm[83], lm[77])).max(0.28 * iod);
        let nose_h = dot(sub(lm[80], lm[72]), ey).abs().max(0.35 * iod);

        let face_center = add2(mul(lm[73], 0.45), mul(lm[86], 0.55));

        // Protect zone 0: both eyes, eyebrows, and upper nasal radix.
        let (mut ex0, mut ex1, mut ey0, mut ey1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for i in (33..=51).chain([72, 75, 81]).chain(87..=105) {
            let [lx, ly] = to_local(lm[i]);
            ex0 = ex0.min(lx);
            ex1 = ex1.max(lx);
            ey0 = ey0.min(ly);
            ey1 = ey1.max(ly);
        }
        let pe_c = to_world(0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1));
        let pe_rx = (0.5 * (ex1 - ex0) * 1.04).clamp(0.45 * iod, 0.40 * bw);
        let pe_ry = (0.5 * (ey1 - ey0) * 1.08).clamp(0.13 * fh, 0.24 * fh);

        // Protect zone 1: nose bridge, tip, and alar wings, ending strictly above upper lip
        // even at the 1.42x outer feather boundary so mouth vertical translation never flattens lips.
        let (mut nx0, mut nx1, mut ny0, mut ny1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for i in [73, 74, 76, 77, 78, 79, 80, 82, 83, 84, 85, 86] {
            let [lx, ly] = to_local(lm[i]);
            nx0 = nx0.min(lx);
            nx1 = nx1.max(lx);
            ny0 = ny0.min(ly);
            ny1 = ny1.max(ly);
        }
        let upper_lip_y = to_local(mean_pts(lm, &[63, 71, 67]))[1];
        let pn_cy_l = 0.5 * (ny0 + ny1);
        let gap_to_lip = (upper_lip_y - pn_cy_l).max(0.25 * nose_h);
        let pn_c = to_world(0.5 * (nx0 + nx1), pn_cy_l);
        let pn_rx = (0.5 * (nx1 - nx0) * 1.06).clamp(0.42 * nose_w, 0.28 * bw);
        let pn_ry = (0.5 * (ny1 - ny0) * 1.05)
            .min(0.54 * gap_to_lip)
            .clamp(0.22 * nose_h, 0.26 * fh);

        // Protect zone 2: tight around mouth and lips so the outer feather finishes cleanly
        // outside lip corners without creating a hard shear wall inside the cheeks.
        let (mut mx0, mut mx1, mut my0, mut my1) =
            (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for i in 52..=71 {
            let [lx, ly] = to_local(lm[i]);
            mx0 = mx0.min(lx);
            mx1 = mx1.max(lx);
            my0 = my0.min(ly);
            my1 = my1.max(ly);
        }
        let mc_l = [0.5 * (mx0 + mx1), 0.5 * (my0 + my1)];
        let cheek_clear_l = dot(sub(to_world(mc_l[0], mc_l[1]), mean_pts(lm, &[15, 16])), ex).abs();
        let cheek_clear_r = dot(sub(mean_pts(lm, &[31, 32]), to_world(mc_l[0], mc_l[1])), ex).abs();
        let cheek_clear = cheek_clear_l.min(cheek_clear_r).max(mouth_half_w);
        let nose_bottom_y = to_local(lm[80])[1];
        let up_clear = (mc_l[1] - nose_bottom_y).max(mouth_half_h);
        let pm_c = to_world(mc_l[0], mc_l[1]);
        let pm_rx = (0.5 * (mx1 - mx0) * 0.96)
            .min(0.52 * cheek_clear)
            .max(0.82 * mouth_half_w);
        let pm_ry = (0.5 * (my1 - my0) * 1.02)
            .min(0.65 * up_clear)
            .max(0.92 * mouth_half_h);

        Some(Self {
            ex,
            ey,
            le,
            re,
            iod,
            bw,
            fh,
            left_scale,
            right_scale,
            yaw_l,
            yaw_r,
            yaw_mid,
            mouth_center,
            mouth_half_w,
            mouth_half_h,
            nose_center,
            nose_w,
            nose_h,
            face_center,
            prot_eyes: [pe_c[0], pe_c[1], pe_rx, pe_ry],
            prot_nose: [pn_c[0], pn_c[1], pn_rx, pn_ry],
            prot_mouth: [pm_c[0], pm_c[1], pm_rx, pm_ry],
        })
    }
}
