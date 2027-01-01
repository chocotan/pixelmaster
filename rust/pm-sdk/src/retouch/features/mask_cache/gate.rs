//! Output support is either a resampled model mask, optionally guarded
//! at full resolution, or an exact semantic decision at every output pixel.
use super::{eye::CreaseGuard, MaskRequest};
use crate::retouch::features::FootSide;
use anyhow::Result;
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub(super) enum Gate {
    Grid(GridGuard),
    Exact(PixelGate),
}

#[derive(Clone, Copy)]
pub(super) enum GridGuard {
    None,
    Eyelid,
    Tattoo,
}

#[derive(Clone, Copy)]
pub(super) enum PixelGate {
    Semantic,
    Stretch,
    Foot(FootSide),
}

impl Gate {
    pub(super) fn build(self, request: MaskRequest<'_>, mask_grid: &[f32]) -> Result<Vec<u8>> {
        let MaskRequest {
            context,
            roi,
            edge,
            checkpoint,
            ..
        } = request;
        let grid = request.grid();
        let (rw, rh) = (grid.rw, grid.rh);
        let mut gate_roi = vec![0u8; rw * rh];
        match self {
            Self::Grid(guard) => {
                let xs: Vec<_> = (0..rw).map(|x| grid.taps(x, rw)).collect();
                gate_roi.par_chunks_exact_mut(rw).enumerate().try_for_each(
                    |(ly, row)| -> Result<()> {
                        checkpoint()?;
                        let (y0, y1, ty) = grid.taps(ly, rh);
                        let row0 = &mask_grid[y0 * edge..][..edge];
                        let row1 = &mask_grid[y1 * edge..][..edge];
                        for (lx, (gate, &(x0, x1, tx))) in row.iter_mut().zip(&xs).enumerate() {
                            let top = row0[x0] * (1.0 - tx) + row0[x1] * tx;
                            let bottom = row1[x0] * (1.0 - tx) + row1[x1] * tx;
                            let active = top * (1.0 - ty) + bottom * ty > 0.0;
                            let point = || {
                                let [gx, gy] = grid.canvas_pixel(lx, ly);
                                context.semantic_point(gx, gy)
                            };
                            let active = active
                                && match guard {
                                    GridGuard::None => true,
                                    GridGuard::Eyelid => {
                                        CreaseGuard::INPUT.support(&point(), roi.slot).is_some()
                                    }
                                    GridGuard::Tattoo => point().tattoo_allowed(roi.slot),
                                };
                            *gate = u8::from(active);
                        }
                        Ok(())
                    },
                )?;
            }
            Self::Exact(policy) => {
                gate_roi.par_chunks_exact_mut(rw).enumerate().try_for_each(
                    |(ly, row)| -> Result<()> {
                        checkpoint()?;
                        for (lx, gate) in row.iter_mut().enumerate() {
                            let [gx, gy] = grid.canvas_pixel(lx, ly);
                            *gate = u8::from(match policy {
                                PixelGate::Stretch => {
                                    context.semantic_point(gx, gy).stretch_allowed(roi.slot)
                                }
                                PixelGate::Foot(side) => context
                                    .semantic_point(gx, gy)
                                    .foot_output_allowed(roi.slot, side, gx, gy),
                                PixelGate::Semantic => context.allowed(gx, gy, roi) > 0.0,
                            });
                        }
                        Ok(())
                    },
                )?;
            }
        }
        Ok(gate_roi)
    }
}
