//! Pinned template inputs and the mapping between source, output and aligned pixels.
use super::{Points194, Similarity};
use crate::retouch::features::Context;
use anyhow::{Context as _, Result};
use sha2::{Digest, Sha256};
use std::path::PathBuf;

// SXB also accepts jawline_enhance.template.bin as its 1536 template.
pub(in crate::retouch::features) const JAWLINE_TEMPLATE_SHA256: &str =
    "47dac2f50869a85a6ecea8431af81a3fe616bd4b32249f699b3a089d828ec2cc";

pub(in crate::retouch::features) fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// Each adapter resolves its own installed paths and reports its expected ABI.
/// Binary validation and decoding belong to the model catalog.
pub(in crate::retouch::features) fn load_template(
    path: Option<PathBuf>,
    sha256: &str,
    missing: &'static str,
    requirement: &'static str,
) -> Result<Points194> {
    let path = path.context(missing)?;
    pm_ai::model_paths::load_pinned_lm194(&path, sha256)
        .with_context(|| format!("{requirement} ({})", path.display()))
}

/// Native adapters already have full-size landmarks on an unedited canvas.
pub(in crate::retouch::features) fn map_native_points(
    ctx: &Context,
    full: (u32, u32),
    points: &mut [[f32; 2]],
) -> Result<()> {
    if !ctx.geometry.is_identity() {
        for p in points {
            let (u, v) = ctx.geometry.source_to_output_norm(p[0] + 0.5, p[1] + 0.5)?;
            *p = [u * full.0 as f32 - 0.5, v * full.1 as f32 - 0.5];
        }
    }
    Ok(())
}

/// Proxy adapters scale on the identity path. SXB uses the upright source
/// axes for this scale, which can differ from the output dimensions.
pub(in crate::retouch::features) fn projected_lm194(
    ctx: &Context,
    full: (u32, u32),
    [sx, sy]: [f32; 2],
    landmarks: &[[f32; 2]],
) -> Result<Points194> {
    let mut points = Points194::try_from(landmarks)?;
    if ctx.geometry.is_identity() {
        for [x, y] in &mut points {
            *x *= sx;
            *y *= sy;
        }
    } else {
        map_native_points(ctx, full, &mut points)?;
    }
    Ok(points)
}

/// The f64 template fits include the last floored sample. A reflected
/// center maps to N-1-x, whereas a half-open edge maps to N-x. Round up
/// and offset the clip limits on those axes to keep skin masks registered.
pub(in crate::retouch::features) fn projected_roi(
    fit: Similarity,
    [width, height]: [f64; 2],
    full: (u32, u32),
    reversed: [bool; 2],
) -> [u32; 4] {
    let inv = fit.inverse().as_affine();
    let corners = [
        inv.apply(0., 0.),
        inv.apply(0., height),
        inv.apply(width, 0.),
        inv.apply(width, height),
    ];
    clip_template_corners(corners, full, reversed)
}

pub(in crate::retouch::features) fn clip_template_corners(
    corners: [[f64; 2]; 4],
    full: (u32, u32),
    reversed: [bool; 2],
) -> [u32; 4] {
    let last = [i64::from(full.0) - 1, i64::from(full.1) - 1];
    let mut rect = [last[0], last[1], 0, 0];
    for point in corners {
        for (axis, value) in point.into_iter().enumerate() {
            let p = if reversed[axis] {
                value.ceil()
            } else {
                value.floor()
            } as i64;
            rect[axis] = rect[axis].min(p);
            rect[axis + 2] = rect[axis + 2].max(p + 1);
        }
    }
    std::array::from_fn(|i| {
        let offset = i64::from(reversed[i % 2]);
        rect[i].clamp(offset, last[i % 2] + offset) as u32
    })
}
