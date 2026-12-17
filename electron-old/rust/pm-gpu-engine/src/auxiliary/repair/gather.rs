use super::{
    source::{bilinear, sample},
    AcceptedRepairs, LinearSource, PreparedRepair, RepairTask,
};
use anyhow::{ensure, Context, Result};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct GatheredPixel {
    pub base: [f32; 4],
    pub sampled: [f32; 4],
}

/// Exact native source/atlas replay and required sample locations. Pixel repair,
/// Gaussian healing, pupil detection and diagnostics execute in WGSL. No proxy
/// substitution for the original source; bounded uploads avoid a full-source GPU image.
pub fn gather(
    prepared: &PreparedRepair,
    source: &LinearSource<'_>,
    accepted: Option<&AcceptedRepairs<'_>>,
    encoded_display: Option<&[u8]>,
    allowance: u64,
) -> Result<Vec<GatheredPixel>> {
    prepared.plan.validate_allowance(allowance)?;
    ensure!(
        source.epoch == prepared.epoch
            && source.extent() == [prepared.params.extent[2], prepared.params.extent[3]],
        "source epoch/extent changed after repair preparation"
    );
    if let Some(a) = accepted {
        ensure!(
            a.epoch == prepared.epoch
                && [a.header.source_width, a.header.source_height] == source.extent(),
            "accepted atlas does not match source/repair epoch"
        );
    }
    let p = &prepared.params;
    let visualize = p.operation[3] == 5;
    ensure!(
        visualize == encoded_display.is_some(),
        "visualization requires encoded post-tone RGBA8 only"
    );
    if let Some(input) = encoded_display {
        ensure!(
            input.len() as u64 == prepared.plan.output_bytes,
            "encoded diagnostic input length mismatch"
        );
    }
    let mut out = Vec::new();
    out.try_reserve_exact((prepared.plan.gather_bytes / 32) as usize)
        .context("repair gather allocation failed")?;
    for y in 0..p.gather[3] {
        for x in 0..p.gather[2] {
            let gx = x + p.gather[0];
            let gy = y + p.gather[1];
            let mut sampled = [0.0; 4];
            let base = if visualize {
                let i = (y * p.gather[2] + x) as usize * 4;
                std::array::from_fn(|c| encoded_display.unwrap()[i + c] as f32 / 255.0)
            } else if p.operation[3] == 4 {
                let sx = (x as f32 + 0.5) * source.width as f32 / p.extent[0] as f32;
                let sy = (y as f32 + 0.5) * source.height as f32 / p.extent[1] as f32;
                let mut pixel = bilinear(source, accepted, sx, sy)?;
                for value in &mut pixel[..3] {
                    let v = value.max(0.0);
                    *value = (if v <= 0.0031308 {
                        v * 12.92
                    } else {
                        1.055 * v.powf(1.0 / 2.4) - 0.055
                    })
                    .clamp(0.0, 1.0);
                }
                pixel
            } else {
                let pixel = sample(source, accepted, gx, gy)?;
                if p.operation[3] == 0 {
                    // diff() repeats the boundary BEFORE applying the source offset.
                    let xx = gx.clamp(0, source.width as i32 - 1) as f32 + 0.5;
                    let yy = gy.clamp(0, source.height as i32 - 1) as f32 + 0.5;
                    sampled =
                        bilinear(source, accepted, xx + p.offset_eye[0], yy + p.offset_eye[1])?;
                }
                pixel
            };
            out.push(GatheredPixel { base, sampled });
        }
    }
    if let RepairTask::Patch(op) = &prepared.task {
        if op.mode >= 3 {
            let eye = op.eye.as_ref().unwrap();
            for y in 0..40 {
                for x in 0..40 {
                    let dx = (x as f32 + 0.5) / 20.0 - 1.0;
                    let dy = (y as f32 + 0.5) / 20.0 - 1.0;
                    let sx = op.points[0][0] + dx * op.radius;
                    let sy = op.points[0][1] + dy * eye.radius_y;
                    let valid = dx * dx + dy * dy <= 1.0
                        && sx >= 0.0
                        && sy >= 0.0
                        && sx < source.width as f32
                        && sy < source.height as f32;
                    let mut base = sample(source, accepted, sx as i32, sy as i32)?;
                    base[3] = f32::from(valid);
                    out.push(GatheredPixel {
                        base,
                        sampled: [sx, sy, 0.0, 0.0],
                    });
                }
            }
        }
    }
    ensure!(
        out.len() as u64 * 32 == prepared.plan.gather_bytes,
        "internal repair gather plan mismatch"
    );
    Ok(out)
}
