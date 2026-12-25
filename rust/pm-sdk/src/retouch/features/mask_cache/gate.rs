use anyhow::Result;
use pm_ai::body_parser::LocalToneSemantic;
use rayon::prelude::*;

use super::modes::eyelid_crease_excluded;
use crate::retouch::features::{Context, MaskMode, Roi};

pub(super) fn build_roi_gate(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    mask_grid: &[f32],
    use_grid_gate: bool,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
) -> Result<Vec<u8>> {
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let origin = context.origin;
    let mut gate_roi = vec![0u8; rw * rh];
    if use_grid_gate {
        let edge_f = edge as f64;
        let rw_f = rw as f64;
        let rh_f = rh as f64;
        let xs: Vec<(usize, usize, f32)> = (0..rw)
            .map(|lx| {
                let fx = ((lx as f64 + 0.5) * edge_f / rw_f - 0.5).clamp(0.0, (edge - 1) as f64);
                let ix = fx.floor() as usize;
                (ix, (ix + 1).min(edge - 1), (fx - ix as f64) as f32)
            })
            .collect();
        gate_roi
            .par_chunks_exact_mut(rw)
            .enumerate()
            .try_for_each(|(ly, row)| -> Result<()> {
                checkpoint()?;
                let fy = ((ly as f64 + 0.5) * edge_f / rh_f - 0.5).clamp(0.0, (edge - 1) as f64);
                let iy = fy.floor() as usize;
                let ty = (fy - iy as f64) as f32;
                let row0 = &mask_grid[iy * edge..][..edge];
                let row1 = &mask_grid[(iy + 1).min(edge - 1) * edge..][..edge];
                for (lx, (gate, &(x0, x1, tx))) in row.iter_mut().zip(&xs).enumerate() {
                    let top = row0[x0] * (1.0 - tx) + row0[x1] * tx;
                    let bottom = row1[x0] * (1.0 - tx) + row1[x1] * tx;
                    let mut active = top * (1.0 - ty) + bottom * ty > 0.0;
                    if active && matches!(roi.mode, MaskMode::EyelidCrease) {
                        let gx = (l + lx as u32 + origin[0]) as f64;
                        let gy = (t + ly as u32 + origin[1]) as f64;
                        let pt = context.semantic_point(gx, gy);
                        if eyelid_crease_excluded(&pt, roi.slot, 0.18, 0.12) {
                            active = false;
                        }
                    } else if active && matches!(roi.mode, MaskMode::BodySkinFillInkHoles) {
                        let gx = (l + lx as u32 + origin[0]) as f64;
                        let gy = (t + ly as u32 + origin[1]) as f64;
                        let pt = context.semantic_point(gx, gy);
                        let hard_excl = pt
                            .mask(roi.slot, LocalToneSemantic::Clothes as usize)
                            .max(pt.mask(roi.slot, LocalToneSemantic::Hair as usize))
                            .max(pt.mask(roi.slot, LocalToneSemantic::AllFace as usize));
                        let bg_excl = (1.0
                            - pt.mask(roi.slot, LocalToneSemantic::WholePerson as usize)
                                .max(pt.mask(roi.slot, LocalToneSemantic::BodySkin as usize)))
                        .clamp(0.0, 1.0);
                        if hard_excl >= 0.25
                            || (bg_excl >= 0.50
                                && pt.mask(roi.slot, LocalToneSemantic::BodySkin as usize) < 0.15)
                        {
                            active = false;
                        }
                    }
                    *gate = u8::from(active);
                }
                Ok(())
            })?;
    } else {
        gate_roi
            .par_chunks_exact_mut(rw)
            .enumerate()
            .try_for_each(|(ly, row)| -> Result<()> {
                checkpoint()?;
                let gy = (t + ly as u32 + origin[1]) as f64;
                for (lx, gate) in row.iter_mut().enumerate() {
                    let gx = (l + lx as u32 + origin[0]) as f64;
                    *gate = u8::from(context.allowed(gx, gy, roi) > 0.0);
                }
                Ok(())
            })?;
    }
    Ok(gate_roi)
}
