use pm_engine::{project::PhotoEntry, AdjustParams};
pub(in crate::app) use pm_sdk::RelightFaceAnchor;
use pm_sdk::{BackgroundCacheHandle, LoadedPhotoInfo};

/// The active photo's summary carries the primary face only. Other selected faces
/// need the full analysis. A cache miss leaves the anchor for the SDK to resolve.
pub(super) fn photo_anchor(
    cache: Option<&BackgroundCacheHandle>,
    photo: &PhotoEntry,
    info: Option<&LoadedPhotoInfo>,
) -> Option<RelightFaceAnchor> {
    let selected = photo.params.active_face;
    if let Some(analysis) = cache.and_then(|c| c.cached_analysis_for_path(&photo.path)) {
        return Some(RelightFaceAnchor::from_analysis(&analysis, selected));
    }
    if !matches!(selected, -1.0 | 0.0) {
        return None;
    }
    let anchor = info?.ai_analysis.as_ref()?.active_relight_anchor?;
    Some(RelightFaceAnchor {
        anchor,
        has_valid_yaw: anchor[3].is_finite(),
    })
}

fn wrap_azimuth_deg(azimuth: f32) -> f32 {
    let mut wrapped = (azimuth + 180.0).rem_euclid(360.0) - 180.0;
    if wrapped <= -180.0 {
        wrapped += 360.0;
    }
    wrapped.clamp(-180.0, 180.0)
}

fn effective_relight_yaw(yaw: f32, crop: &pm_engine::crop::CropSettings) -> f32 {
    let turns = crop.quarter_turns % 4;
    if turns % 2 == 1 {
        return 0.0;
    }
    let sign = if crop.flip_h ^ (turns == 2) {
        -1.0
    } else {
        1.0
    };
    sign * (crop.straighten as f32).to_radians().cos() * yaw
}

pub(super) fn apply_relight_semantic_sync(
    dst: &mut AdjustParams,
    src_anchor: RelightFaceAnchor,
    dst_anchor: RelightFaceAnchor,
    src_crop: &pm_engine::crop::CropSettings,
) {
    dst.relight_anchor = Some(dst_anchor.anchor);
    if src_anchor.has_valid_yaw && dst_anchor.has_valid_yaw {
        let yaw_a = effective_relight_yaw(src_anchor.anchor[3], src_crop);
        let yaw_b = effective_relight_yaw(dst_anchor.anchor[3], &dst.crop);
        let delta_az = (yaw_b - yaw_a) * 0.5;
        if delta_az.is_finite() && delta_az.abs() > 1e-4 {
            for slot in &mut dst.relight_lights {
                slot.azimuth = wrap_azimuth_deg(slot.azimuth + delta_az);
            }
        }
    }
}
