//! Adapt installed native analysis to the slots actually consumed by 1009.
use super::{validate_input, Landmarks};
use crate::{analyzer::PhotoAnalysis, anatomy::lm194};
use anyhow::{ensure, Context, Result};
use pm_render_contract::{geometry::OralMask, semantics::LocalToneSemantic};

pub fn inputs(analysis: &PhotoAnalysis, face_index: usize) -> Result<Landmarks> {
    let face = analysis
        .context
        .faces
        .get(face_index)
        .context("unknown native face")?;
    let points = face
        .landmarks_194
        .as_deref()
        .context("missing native 142+52 landmarks")?;
    ensure!(
        points.len() == lm194::TOTAL && points.iter().flatten().all(|v| v.is_finite()),
        "invalid native 142+52 landmarks"
    );
    let visibility = face
        .visibility_142
        .as_deref()
        .context("missing native visibility_142")?;
    ensure!(
        visibility.len() == lm194::BASE_142 && visibility.iter().all(|v| (0.0..=1.0).contains(v)),
        "invalid native visibility_142"
    );
    let pose = face.pose_euler.context("missing native pose_euler")?;
    ensure!(
        pose.iter().all(|v| v.is_finite()) && (0.0..=1.0).contains(&face.score),
        "invalid native pose or detection score"
    );

    // Q is raw storage with its first coordinate at F+8. P is prepared storage:
    // lips retain order at 74; contour starts at 115 after seven mouth supports.
    let mut q = [[0.0; 2]; 143];
    q[1..].copy_from_slice(&points[..142]);
    let mut p = [[0.0; 2]; 144];
    p[58] = points[57];
    p[74..108].copy_from_slice(&points[73..107]);
    p[115..144].copy_from_slice(&points[109..138]);
    let data = Landmarks {
        q,
        p,
        // Native detector confidence is a percentage; original F+1690 parity
        // is unverified. Do not substitute a constant passing quality value.
        confidence: (face.score * 100.0).floor() as i32,
        visibility: std::array::from_fn(|i| visibility[if i < 11 { 73 + i } else { 95 + i - 11 }]),
        yaw_radians: pose[1].to_radians(),
        oral: oral_mask(analysis, face_index)?,
    };
    validate_input(&data)?;
    Ok(data)
}

fn oral_mask(analysis: &PhotoAnalysis, face_index: usize) -> Result<Option<OralMask>> {
    let bank = analysis
        .bank()
        .context("missing owned oral semantic bank")?;
    let slots = analysis.slot_faces();
    let mut owners = slots
        .iter()
        .enumerate()
        .filter(|(_, id)| **id == face_index as i32);
    let (slot, _) = owners.next().context("missing oral face owner")?;
    ensure!(owners.next().is_none(), "ambiguous oral face owner");
    let [width, height] = [
        analysis.proxy_width as usize,
        analysis.proxy_height as usize,
    ];
    // Mouth and Teeth partition the oral interior. A majority tooth prediction
    // is opaque even when the parser spreads some mass to the adjacent lip.
    // Keep the feather on mixed pixels and never use the aggregate Mouth label.
    let coverage = |pixel| {
        let parts = bank.slot(pixel, slot);
        let teeth = parts[LocalToneSemantic::Teeth as usize];
        let oral = parts[LocalToneSemantic::OralCavity as usize];
        teeth.saturating_add(oral.max(teeth))
    };
    let [left, top, right, bottom] = bank.rect(slot);
    let mut bounds = [width, height, 0, 0];
    for y in top..bottom {
        for x in left..right {
            if coverage(y * width + x) != 0 {
                bounds = [
                    bounds[0].min(x),
                    bounds[1].min(y),
                    bounds[2].max(x + 1),
                    bounds[3].max(y + 1),
                ];
            }
        }
    }
    if bounds[2] == 0 {
        return Ok(None);
    }
    // A zero border preserves clamp sampling outside the nonzero coverage.
    let [x0, y0, x1, y1] = bounds;
    let [w, h] = [x1 - x0 + 2, y1 - y0 + 2];
    let mut rgba = vec![0; w * h * 4];
    for y in y0..y1 {
        for x in x0..x1 {
            rgba[((y - y0 + 1) * w + x - x0 + 1) * 4 + 1] = coverage(y * width + x);
        }
    }
    Ok(Some(OralMask {
        size: [w as u32, h as u32],
        rgba: rgba.into(),
        uv_rows: [
            [
                width as f32 / w as f32,
                0.0,
                (1.0 - x0 as f32) / w as f32,
                0.0,
            ],
            [
                0.0,
                height as f32 / h as f32,
                (1.0 - y0 as f32) / h as f32,
                0.0,
            ],
        ],
    }))
}
