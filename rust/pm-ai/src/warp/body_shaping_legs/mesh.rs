//! Convert resolved targets to a validated strip. Keep the all-person
//! overlap checks after mesh construction so topology errors take priority.
use super::{
    mid,
    motion::{Plan, Targets},
    selection::Segments,
    GeometryError, HorizontalControlLine, LegNotApplicable, LegTopology, LongLegStripMesh, Scene,
    KP_CONFIDENCE, MAX_BACKGROUND_EXPANSION,
};

const MAX_TORSO_OVERLAP_RATIO: f32 = 0.20_f32;
const MAX_TORSO_STRETCH_RATIO: f32 = 0.01_f32;

pub(super) fn build(
    scene: &Scene<'_>,
    segments: &Segments,
    plan: &Plan,
    target: &Targets,
) -> Result<Option<LongLegStripMesh>, LegNotApplicable> {
    let signed = plan.topology == LegTopology::SignedFixedBottom;
    let ankle_low_along = segments.geometry.lowest_ankle;
    let hip_along = segments.geometry.hip_y;
    let knee_along = segments.geometry.knee_y;
    let ankle_along = segments.geometry.ankle_y;
    let axis_len = segments.axis_len;
    let hip_target = target.hip;
    let knee_target = target.knee;
    let ankle_target = target.ankle;
    let down_shift = target.down_shift;
    // Build validated oriented triangle-strip mesh (5 rows + optional head_row / sole_row).
    let near_target = if signed {
        if ankle_low_along <= 0.0 || ankle_along <= 0.0 || ankle_target <= 0.0 {
            return Err(LegNotApplicable::InvalidTopology(GeometryError(
                "long-leg ankle crosses fixed bottom boundary",
            )));
        }
        0.0_f32
    } else {
        -down_shift
    };
    let far_edge = if axis_len > hip_target {
        axis_len
    } else {
        hip_target + 1.0_f32
    };
    let rows = [
        HorizontalControlLine {
            source_y: far_edge,
            target_y: far_edge,
        },
        HorizontalControlLine {
            source_y: hip_along,
            target_y: hip_target,
        },
        HorizontalControlLine {
            source_y: knee_along,
            target_y: knee_target,
        },
        HorizontalControlLine {
            source_y: ankle_along,
            target_y: ankle_target,
        },
        HorizontalControlLine {
            source_y: 0.0_f32,
            target_y: near_target,
        },
    ];
    if rows.iter().all(|r| r.source_y == r.target_y) {
        return Ok(None);
    }
    let head_row = head_row(segments, target, far_edge);
    let sole_row = sole_row(segments, plan.topology, target);
    let mesh = LongLegStripMesh::new_with_head_and_sole(
        scene.canvas,
        segments.orientation,
        rows,
        head_row,
        sole_row,
        plan.budget,
    )
    .map_err(LegNotApplicable::InvalidTopology)?;
    guard_faces(scene, segments, ankle_target)?;
    guard_torsos(scene, segments, &mesh)?;
    Ok(Some(mesh))
}

fn head_row(segments: &Segments, target: &Targets, far_edge: f32) -> Option<HorizontalControlLine> {
    let hip_along = segments.geometry.hip_y;
    let hip_target = target.hip;
    let head_band_along = target.head_band_along;
    let up_shift = target.up_shift;
    if target.use_headroom {
        let head_target = head_band_along + up_shift;
        if head_band_along > hip_along + 1.0
            && head_band_along < far_edge - 1.0
            && head_target > hip_target + 1.0
            && head_target < far_edge - 1.0
        {
            Some(HorizontalControlLine {
                source_y: head_band_along,
                target_y: head_target,
            })
        } else {
            None
        }
    } else {
        None
    }
}

fn sole_row(
    segments: &Segments,
    topology: LegTopology,
    target: &Targets,
) -> Option<HorizontalControlLine> {
    let ankle_target = target.ankle;
    let ankle_along = segments.geometry.ankle_y;
    let sole_along = segments.sole_along;
    if topology == LegTopology::SignedFixedBottom && target.has_sole_row {
        // Keep the shoe span rigid, allowing the empty floor to expand.
        let ankle_lift = ankle_target - ankle_along;
        // Clamp floor stretch ratio safely when soles sit very close to the bottom frame border.
        let safe_sole_lift =
            ankle_lift.min((sole_along * MAX_BACKGROUND_EXPANSION).max(ankle_lift * 0.85));
        let sole_target = sole_along + safe_sole_lift;
        if sole_target > 0.0 && sole_target < ankle_target - 1.0 {
            Some(HorizontalControlLine {
                source_y: sole_along,
                target_y: sole_target,
            })
        } else {
            None
        }
    } else {
        None
    }
}

fn guard_faces(
    scene: &Scene<'_>,
    segments: &Segments,
    ankle_target: f32,
) -> Result<(), LegNotApplicable> {
    let faces = scene.faces;
    let canvas = scene.canvas;
    let orientation = segments.orientation;
    let hip_along = segments.geometry.hip_y;
    // Face interval overlap guard across ALL detected faces (rejects partial AND full enclosure).
    let band_low = ankle_target.min(hip_along);
    let band_high = ankle_target.max(hip_along);
    for (face_index, face) in faces.iter().enumerate() {
        let c0 = orientation.to_oriented([face.bbox[0], face.bbox[1]], canvas)[1];
        let c1 = orientation.to_oriented([face.bbox[2], face.bbox[3]], canvas)[1];
        let f_low = c0.min(c1);
        let f_high = c0.max(c1);
        if f_high.min(band_high) > f_low.max(band_low) {
            return Err(LegNotApplicable::FaceProtection { face_index });
        }
    }
    Ok(())
}

fn guard_torsos(
    scene: &Scene<'_>,
    segments: &Segments,
    mesh: &LongLegStripMesh,
) -> Result<(), LegNotApplicable> {
    let poses = scene.poses;
    let canvas = scene.canvas;
    let orientation = segments.orientation;
    let axis_len = segments.axis_len;
    let calf_active = segments.calf_active;
    let hip_along = segments.geometry.hip_y;
    let knee_along = segments.geometry.knee_y;
    let ankle_along = segments.geometry.ankle_y;
    // Torso contour overlap & stretch guard across ALL confident poses in the scene.
    let active_stretch_low = if calf_active { ankle_along } else { knee_along };
    for (pose_index, pose) in poses.iter().enumerate() {
        if [5, 6, 11, 12]
            .iter()
            .any(|&i| !pose.keypoints[i][2].is_finite() || pose.keypoints[i][2] <= KP_CONFIDENCE)
        {
            continue;
        }
        let msh = mid(
            [pose.keypoints[5][0], pose.keypoints[5][1]],
            [pose.keypoints[6][0], pose.keypoints[6][1]],
        );
        let mhp = mid(
            [pose.keypoints[11][0], pose.keypoints[11][1]],
            [pose.keypoints[12][0], pose.keypoints[12][1]],
        );
        let sh_a = orientation.to_oriented(msh, canvas)[1];
        let hp_a = orientation.to_oriented(mhp, canvas)[1];
        if !(0.0..=axis_len).contains(&sh_a) || !(0.0..=axis_len).contains(&hp_a) {
            continue;
        }
        let span = sh_a - hp_a;
        if span <= 0.05_f32 * axis_len {
            continue;
        }
        let overlap = (sh_a.min(hip_along) - hp_a.max(active_stretch_low)).max(0.0) / span;
        let mapped_span = mesh.forward_axis(sh_a) - mesh.forward_axis(hp_a);
        let stretch = (mapped_span / span - 1.0_f32).abs();
        if overlap > MAX_TORSO_OVERLAP_RATIO || stretch > MAX_TORSO_STRETCH_RATIO {
            return Err(LegNotApplicable::TorsoOverlap { pose_index });
        }
    }
    Ok(())
}
