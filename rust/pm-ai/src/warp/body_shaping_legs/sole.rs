//! Sole measurements use source pixel centers. Pose evaluation receives
//! already forwarded boundaries and must not add this offset again.

use super::{detect_orientation, distance, mid, sub, LegOrientation, PoseInstance, KP_CONFIDENCE};
use crate::body_parser::LocalToneSemantic;
use pm_render_contract::semantics::Bank;

/// Measure one pose's farthest whole-person mask point beyond its ankles in source top-left
/// coordinates (continuous boundary convention `+0.5` applied), ready to be forwarded through
/// upstream warp stages before leg preparation.
pub fn measure_pose_sole_point(
    pose: &PoseInstance,
    bank: &[u8],
    proxy_dims: [u32; 2],
    source_dims: [u32; 2],
) -> Option<[f32; 2]> {
    let bank = Bank::new(bank, proxy_dims[0] as usize, proxy_dims[1] as usize)?;
    measure_sole(pose, bank, None, proxy_dims, source_dims)
}

pub(in crate::warp) fn measure_sole(
    pose: &PoseInstance,
    bank: Bank<'_>,
    owner: Option<usize>,
    proxy_dims: [u32; 2],
    source_dims: [u32; 2],
) -> Option<[f32; 2]> {
    let (pw, ph) = (proxy_dims[0] as usize, proxy_dims[1] as usize);
    let (sw, sh) = (source_dims[0] as f32, source_dims[1] as f32);
    if pw == 0 || ph == 0 || sw <= 0.0 || sh <= 0.0 {
        return None;
    }
    if [5, 6, 11, 12, 13, 14, 15, 16]
        .iter()
        .any(|&i| !pose.keypoints[i][2].is_finite() || pose.keypoints[i][2] <= KP_CONFIDENCE)
    {
        return None;
    }
    let pt = |i: usize| [pose.keypoints[i][0] + 0.5, pose.keypoints[i][1] + 0.5];
    let (lsh, rsh) = (pt(5), pt(6));
    let (lh, rh) = (pt(11), pt(12));
    let (lk, rk) = (pt(13), pt(14));
    let (la, ra) = (pt(15), pt(16));
    let msh = mid(lsh, rsh);
    let mhp = mid(lh, rh);
    let torso_len = distance(msh, mhp);
    if !torso_len.is_finite() || torso_len <= 1e-3 {
        return None;
    }
    let orientation = detect_orientation(sub(mhp, msh), sub(la, lh), sub(ra, rh), torso_len)?;
    let calf_len = distance(lk, la).max(distance(rk, ra));
    let canvas = [sw, sh];
    let la_o = orientation.to_oriented(la, canvas);
    let ra_o = orientation.to_oriented(ra, canvas);
    let cross_pad = 0.6_f32 * calf_len;
    let c_lo = (la_o[0].min(ra_o[0]) - cross_pad).max(0.0);
    let c_hi = (la_o[0].max(ra_o[0]) + cross_pad).min(orientation.cross_len(canvas));
    let a_hi = la_o[1].max(ra_o[1]).min(orientation.axis_len(canvas));
    if a_hi <= 0.0 || c_hi <= c_lo {
        return None;
    }
    let whole_person = LocalToneSemantic::WholePerson as usize;
    let is_person = |px: usize, py: usize| -> bool {
        let pixel = py * pw + px;
        match owner {
            Some(slot) => bank.slot(pixel, slot)[whole_person] >= 128,
            None => (0..bank.slots()).any(|slot| bank.slot(pixel, slot)[whole_person] >= 128),
        }
    };
    let mut best_along = f32::INFINITY;
    let mut best_cross = 0.5 * (la_o[0] + ra_o[0]);
    match orientation {
        LegOrientation::VerticalDown => {
            let x0 = ((c_lo * pw as f32 / sw).floor() as isize).clamp(0, pw as isize - 1) as usize;
            let x1 = ((c_hi * pw as f32 / sw).ceil() as isize).clamp(x0 as isize + 1, pw as isize)
                as usize;
            let y0 = (((sh - a_hi) * ph as f32 / sh).floor() as isize).clamp(0, ph as isize - 1)
                as usize;
            for py in (y0..ph).rev() {
                if let Some(px) = (x0..x1).find(|&px| is_person(px, py)) {
                    let y_src = (py + 1) as f32 * sh / ph as f32;
                    best_along = sh - y_src;
                    best_cross = (px as f32 + 0.5) * sw / pw as f32;
                    break;
                }
            }
        }
        LegOrientation::VerticalUp => {
            let x0 = ((c_lo * pw as f32 / sw).floor() as isize).clamp(0, pw as isize - 1) as usize;
            let x1 = ((c_hi * pw as f32 / sw).ceil() as isize).clamp(x0 as isize + 1, pw as isize)
                as usize;
            let y1 = ((a_hi * ph as f32 / sh).ceil() as isize).clamp(1, ph as isize) as usize;
            for py in 0..y1 {
                if let Some(px) = (x0..x1).find(|&px| is_person(px, py)) {
                    best_along = py as f32 * sh / ph as f32;
                    best_cross = (px as f32 + 0.5) * sw / pw as f32;
                    break;
                }
            }
        }
        LegOrientation::HorizontalRight => {
            let y0 = ((c_lo * ph as f32 / sh).floor() as isize).clamp(0, ph as isize - 1) as usize;
            let y1 = ((c_hi * ph as f32 / sh).ceil() as isize).clamp(y0 as isize + 1, ph as isize)
                as usize;
            let x0 = (((sw - a_hi) * pw as f32 / sw).floor() as isize).clamp(0, pw as isize - 1)
                as usize;
            for px in (x0..pw).rev() {
                if let Some(py) = (y0..y1).find(|&py| is_person(px, py)) {
                    let x_src = (px + 1) as f32 * sw / pw as f32;
                    best_along = sw - x_src;
                    best_cross = (py as f32 + 0.5) * sh / ph as f32;
                    break;
                }
            }
        }
        LegOrientation::HorizontalLeft => {
            let y0 = ((c_lo * ph as f32 / sh).floor() as isize).clamp(0, ph as isize - 1) as usize;
            let y1 = ((c_hi * ph as f32 / sh).ceil() as isize).clamp(y0 as isize + 1, ph as isize)
                as usize;
            let x1 = ((a_hi * pw as f32 / sw).ceil() as isize).clamp(1, pw as isize) as usize;
            for px in 0..x1 {
                if let Some(py) = (y0..y1).find(|&py| is_person(px, py)) {
                    best_along = px as f32 * sw / pw as f32;
                    best_cross = (py as f32 + 0.5) * sh / ph as f32;
                    break;
                }
            }
        }
    }
    if !best_along.is_finite() {
        return None;
    }
    Some(orientation.from_oriented([best_cross, best_along], canvas))
}
