//! Project-owned, mask/pose guided **local** control-point selection.
//!
//! This is not a recovery of the SDK's complex upstream builders. Photo semantics
//! and real pose/Face106/194 geometry select guides; `body_shaping_mesh` supplies
//! the separately recovered f32 ExpectedPosition/densification arithmetic. Our
//! endpoint recipes use roughly 10–20% of measured widths (not original SDK
//! constants). No old body tables, radial kernels, fixed-band fallback, inference,
//! triangulation, rasterization, global displacement cap or anti-fold lives here.
//!
//! All P/To/Back/Fixed points are SOURCE image-boundary pixels, top-left origin.
//! Pose/Face pixel centers explicitly gain .5. The local mask's cell intervals
//! already use its source ROI/step geometry. Bank sampling uses the analyzer's
//! align-corners source/proxy transform, with the same explicit center conversion.
//! The parent forwards ALL these coordinates through AI before preparing a mesh,
//! then consumes local -> long-leg -> height. Do not multiply intensity into
//! points: inner strength is 1, and normalized intensity is supplied once per zone.
//!
//! WholePerson follows the selected face or pose owner, including headless poses.
//! Bboxes and distances to all reliable skeletons additionally guard ownership;
//! ambiguous/cropped silhouettes are
//! unavailable. Local class 0 is never treated as background/person. Limb pairs
//! 1/3, 2/4, 7/9, 8/10 are selected by bone proximity, never by guessed side IDs.
//! Length recipes redistribute length between local fixed rails; they neither
//! stretch an entire image row nor replace the parent's long-leg/height stages.
//!
//! Hand guards use both IDs 5/6, each largest 4-connected component, with at most
//! 106 exposed-edge samples each. This bounded sampler is our alternative, not
//! a claim of identical findContours / 0.02-perimeter simplification. Image/ROI,
//! hands, protected heads and unselected-person guards are our additions, not an
//! assertion that the original upstream chain called `_addBoundaryPoints`.

mod geom;
mod guards;
mod head_neck;
mod materials;
mod templates;
mod torso_limbs;

use std::sync::{Arc, Mutex, OnceLock};

use pm_cache::SmallLru;

use super::body_shaping_mesh::MeshPoint;
use super::LiquifyParams;
use crate::analyzer::PhotoAnalysis;
use templates::{
    build_local_control_templates, canvas_and_selection_valid, CachedFeatureTemplate,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureKey {
    LittleHead,
    NeckLen,
    SlimNeck,
    SwanNeck,
    RightShoulder,
    SlimArm,
    SlimWaist,
    Hips,
    Thigh,
    Calf,
    BodyFluency,
    ChestEnlarge,
    ChestLift,
    ShoulderWidth,
    WaistLen,
    UpperBodyLen,
}

// The existing support report has one signed amount. An average would
// incorrectly report a pair of opposite width adjustments as inactive.
fn dominant_side([left, right]: [f32; 2]) -> f32 {
    if right.abs() > left.abs() { right } else { left }
}

impl FeatureKey {
    pub const ALL: [Self; 16] = [
        Self::LittleHead,
        Self::NeckLen,
        Self::SlimNeck,
        Self::SwanNeck,
        Self::RightShoulder,
        Self::SlimArm,
        Self::SlimWaist,
        Self::Hips,
        Self::Thigh,
        Self::Calf,
        Self::BodyFluency,
        Self::ChestEnlarge,
        Self::ChestLift,
        Self::ShoulderWidth,
        Self::WaistLen,
        Self::UpperBodyLen,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::LittleHead => "littleHead",
            Self::NeckLen => "neckLen",
            Self::SlimNeck => "slimNeck",
            Self::SwanNeck => "swanNeck",
            Self::RightShoulder => "rightShoulder",
            Self::SlimArm => "slimArm",
            Self::SlimWaist => "slimWaist",
            Self::Hips => "hips",
            Self::Thigh => "thigh",
            Self::Calf => "calf",
            Self::BodyFluency => "bodyFluency",
            Self::ChestEnlarge => "chestEnlarge",
            Self::ChestLift => "chestLift",
            Self::ShoulderWidth => "shoulderWidth",
            Self::WaistLen => "waistLen",
            Self::UpperBodyLen => "upperBodyLen",
        }
    }

    pub(super) fn raw(self, p: &LiquifyParams) -> f32 {
        match self {
            Self::LittleHead => p.little_head,
            Self::NeckLen => p.neck_len,
            Self::SlimNeck => p.slim_neck,
            Self::SwanNeck => p.swan_neck,
            Self::RightShoulder => dominant_side(p.shoulder_angles()),
            Self::SlimArm => p.slim_arm,
            Self::SlimWaist => p.slim_waist,
            Self::Hips => p.hips,
            Self::Thigh => p.thigh,
            Self::Calf => p.calf,
            Self::BodyFluency => p.body_fluency,
            Self::ChestEnlarge => p.chest_enlarge,
            Self::ChestLift => p.chest_lift,
            Self::ShoulderWidth => dominant_side(p.shoulder_widths()),
            Self::WaistLen => p.waist_len,
            Self::UpperBodyLen => p.upper_body_len,
        }
    }

    pub(super) fn supports_negative(self) -> bool {
        matches!(
            self,
            Self::LittleHead
                | Self::NeckLen
                | Self::SlimNeck
                | Self::SlimArm
                | Self::Thigh
                | Self::Calf
                | Self::ChestEnlarge
                | Self::ShoulderWidth
                | Self::WaistLen
                | Self::UpperBodyLen
        )
    }

    pub(super) fn uses_analytic_kernel(self) -> bool {
        matches!(
            self,
            Self::LittleHead
                | Self::SwanNeck
                | Self::RightShoulder
                | Self::ShoulderWidth
                | Self::SlimArm
                | Self::SlimWaist
                | Self::Hips
                | Self::Thigh
                | Self::Calf
                | Self::BodyFluency
                | Self::ChestEnlarge
                | Self::ChestLift
                | Self::WaistLen
                | Self::UpperBodyLen
        )
    }

    fn intensity(self, raw: f32) -> f32 {
        let min = if self.supports_negative() { -1.0 } else { 0.0 };
        let t = (raw / 100.0).clamp(min, 1.0);
        // Neck lengthening uses asymmetric [-0.5, 0, +1.0] scaling to avoid chin compression.
        if self == Self::NeckLen && t < 0.0 {
            t * 0.5
        } else {
            t
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlOwner {
    pub pose_index: Option<usize>,
    pub face_index: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct ZoneDescriptor {
    pub feature_key: FeatureKey,
    pub owner: ControlOwner,
    /// Variable points and local fixed rails/joints, in deterministic guide order.
    pub points: Vec<MeshPoint>,
    /// Fixed material protection points, forwarded through AI with main points.
    pub guards: Vec<MeshPoint>,
    /// Positions of structural canvas-edge anchors within guards; keep these on the canvas.
    pub canvas_anchors: Vec<[f32; 2]>,
    pub intensity: f32,
}

#[derive(Debug, Clone)]
pub struct FeatureSupport {
    pub feature_key: FeatureKey,
    /// Unmodified user parameter, even when unavailable or outside its domain.
    pub requested_value: f32,
    pub applicable: bool,
    pub reason: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct LocalControls {
    /// FeatureKey::ALL order, then detector pose order, then face-only owners.
    /// Zero intensity emits no descriptor; support still describes available material.
    pub zones: Vec<ZoneDescriptor>,
    pub support: Vec<FeatureSupport>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct LocalControlsCacheKey {
    analysis_id: [u64; 2],
    source_w: u32,
    source_h: u32,
    proxy_w: u32,
    proxy_h: u32,
    active_face: Option<usize>,
}

fn cached_local_control_templates(
    a: &PhotoAnalysis,
    active_face: Option<usize>,
) -> Arc<Vec<CachedFeatureTemplate>> {
    let key = LocalControlsCacheKey {
        analysis_id: super::dense::warp_analysis_identity(a),
        source_w: a.source_width,
        source_h: a.source_height,
        proxy_w: a.proxy_width,
        proxy_h: a.proxy_height,
        active_face,
    };
    const LOCAL_CONTROLS_CACHE_CAPACITY: usize = 4;
    static CACHE: OnceLock<Mutex<SmallLru<LocalControlsCacheKey, Arc<Vec<CachedFeatureTemplate>>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(SmallLru::new(LOCAL_CONTROLS_CACHE_CAPACITY)));
    SmallLru::get_or_insert_with(cache, key, || {
        Arc::new(build_local_control_templates(a, active_face))
    })
}

/// Pure material -> descriptors and UI support, without mutating input parameters.
/// None selects all detected owners, Some(face_index) selects exactly that face's
/// associated pose(s) and its head. Faceless poses remain usable with None.
/// Applicability describes geometry, independently of zero parameter values.
pub fn build_local_controls(
    a: &PhotoAnalysis,
    p: &LiquifyParams,
    active_face: Option<usize>,
) -> LocalControls {
    let mut result = LocalControls::default();
    let (valid_canvas, selection_valid) = canvas_and_selection_valid(a, active_face);
    let templates = cached_local_control_templates(a, active_face);
    for tmpl in templates.iter() {
        let feature = tmpl.feature_key;
        let raw = feature.raw(p);
        if !valid_canvas {
            result.support.push(FeatureSupport {
                feature_key: feature,
                requested_value: raw,
                applicable: false,
                reason: "invalid source dimensions",
            });
            continue;
        }
        if !selection_valid {
            result.support.push(FeatureSupport {
                feature_key: feature,
                requested_value: raw,
                applicable: false,
                reason: "invalid active face or excessive owner count",
            });
            continue;
        }
        if !raw.is_finite() || !p.pregnant_protect.is_finite() {
            result.support.push(FeatureSupport {
                feature_key: feature,
                requested_value: raw,
                applicable: false,
                reason: "non-finite local parameter",
            });
            continue;
        }
        if p.pregnant_protect > 0.5
            && matches!(
                feature,
                FeatureKey::SlimWaist
                    | FeatureKey::BodyFluency
                    | FeatureKey::WaistLen
                    | FeatureKey::UpperBodyLen
            )
        {
            result.support.push(FeatureSupport {
                feature_key: feature,
                requested_value: raw,
                applicable: false,
                reason: "disabled by requested pregnant protection",
            });
            continue;
        }
        let intensity = feature.intensity(raw);
        if intensity != 0.0 {
            for z in &tmpl.zones {
                let zone = result.zones.len();
                let mut points = z.points.clone();
                let mut guards = z.guards.clone();
                for pt in points.iter_mut().chain(&mut guards) {
                    pt.zone = zone;
                }
                result.zones.push(ZoneDescriptor {
                    feature_key: feature,
                    owner: z.owner,
                    points,
                    guards,
                    canvas_anchors: z.canvas_anchors.clone(),
                    intensity,
                });
            }
        }
        result.support.push(FeatureSupport {
            feature_key: feature,
            requested_value: raw,
            applicable: tmpl.applicable,
            reason: tmpl.reason,
        });
    }
    result
}
