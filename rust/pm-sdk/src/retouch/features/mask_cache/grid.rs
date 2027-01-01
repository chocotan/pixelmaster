//! Model-grid sampling in canvas coordinates. The ROI rectangle is local
//! to the current view, while semantic queries include the view origin.
use super::{Checkpoint, MaskRequest};
use crate::retouch::features::{rois::SemanticPoint, Context};
use anyhow::Result;
use rayon::prelude::*;

#[derive(Clone, Copy)]
pub(super) struct RoiGrid {
    x0: u32,
    y0: u32,
    pub(super) rw: usize,
    pub(super) rh: usize,
    edge: usize,
}

impl RoiGrid {
    pub(super) fn new(rect: [u32; 4], origin: [u32; 2], edge: usize) -> Self {
        Self {
            x0: rect[0] + origin[0],
            y0: rect[1] + origin[1],
            rw: (rect[2] - rect[0]) as usize,
            rh: (rect[3] - rect[1]) as usize,
            edge,
        }
    }

    #[inline]
    pub(super) fn x(self, ix: usize) -> f64 {
        self.x0 as f64 + (ix as f64 + 0.5) * self.rw as f64 / self.edge as f64 - 0.5
    }

    #[inline]
    pub(super) fn y(self, iy: usize) -> f64 {
        self.y0 as f64 + (iy as f64 + 0.5) * self.rh as f64 / self.edge as f64 - 0.5
    }

    /// Sample the model mask back at a view pixel. This is the reverse of
    /// x()/y() with clamped edge taps, and uses f64 until the final mix.
    pub(super) fn taps(self, pixel: usize, extent: usize) -> (usize, usize, f32) {
        let at = ((pixel as f64 + 0.5) * self.edge as f64 / extent as f64 - 0.5)
            .clamp(0.0, (self.edge - 1) as f64);
        let left = at.floor() as usize;
        (
            left,
            (left + 1).min(self.edge - 1),
            (at - left as f64) as f32,
        )
    }

    pub(super) fn canvas_pixel(self, x: usize, y: usize) -> [f64; 2] {
        [(self.x0 + x as u32) as f64, (self.y0 + y as u32) as f64]
    }

    pub(super) fn proxy_half_extent(self, context: &Context, x: f64, y: f64) -> [f32; 2] {
        let dx = self.rw as f64 / (2.0 * self.edge as f64);
        let dy = self.rh as f64 / (2.0 * self.edge as f64);
        let left = context.output_to_warped_source(x - dx, y);
        let right = context.output_to_warped_source(x + dx, y);
        let top = context.output_to_warped_source(x, y - dy);
        let bottom = context.output_to_warped_source(x, y + dy);
        let a = &context.analysis;
        let span = |i: usize| (right[i] - left[i]).abs() + (bottom[i] - top[i]).abs();
        [
            (span(0) * 0.5 * a.proxy_width as f64 / a.source_width as f64) as f32,
            (span(1) * 0.5 * a.proxy_height as f64 / a.source_height as f64) as f32,
        ]
    }

    /// Visit only non-zero decoded RGB deltas. Reuse one semantic projection
    /// per active model cell without changing its source-space footprint.
    pub(super) fn visit_delta(
        self,
        context: &Context,
        delta: &mut [f32],
        checkpoint: Checkpoint<'_>,
        apply: impl Fn(usize, [f64; 2], &SemanticPoint<'_>, &mut [f32]) + Sync,
    ) -> Result<()> {
        delta
            .par_chunks_exact_mut(self.edge * 3)
            .enumerate()
            .try_for_each(|(y, row)| {
                checkpoint()?;
                let py = self.y(y);
                for (x, rgb) in row.chunks_exact_mut(3).enumerate() {
                    if rgb == [0.0; 3] {
                        continue;
                    }
                    let px = self.x(x);
                    apply(
                        y * self.edge + x,
                        [px, py],
                        &context.semantic_point(px, py),
                        rgb,
                    );
                }
                Ok(())
            })
    }
}

impl MaskRequest<'_> {
    pub(super) fn grid(self) -> RoiGrid {
        RoiGrid::new(self.rect, self.context.origin, self.edge)
    }

    pub(super) fn sample_pair(
        self,
        sample_px: impl Fn(&SemanticPoint<'_>) -> (f32, f32) + Sync,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let Self {
            context,
            edge,
            checkpoint,
            ..
        } = self;
        let grid = self.grid();
        let (mut a, mut b) = (vec![0.0f32; edge * edge], vec![0.0f32; edge * edge]);
        a.par_chunks_exact_mut(edge)
            .zip(b.par_chunks_exact_mut(edge))
            .enumerate()
            .try_for_each(|(y, (ra, rb))| -> Result<()> {
                checkpoint()?;
                let py = grid.y(y);
                for x in 0..edge {
                    let (va, vb) = sample_px(&context.semantic_point(grid.x(x), py));
                    ra[x] = va;
                    rb[x] = vb;
                }
                Ok(())
            })?;
        Ok((a, b))
    }
}
