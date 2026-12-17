//! Cached per-`16x16`-block displacement extrema for `DenseWarpBuild` instances.

use crate::masks::constants::{DISP_BLOCK, DISP_STATS_CACHE_LIMIT, IDENTITY_EPS};
use pm_ai::warp::DenseWarpBuild;
use pm_cache::WeakOwnerCache;
use rayon::prelude::*;
use std::sync::{Arc, Mutex, OnceLock};

/// Displacement extrema `[min_dx, max_dx, min_dy, max_dy]` in source pixels over a block span.
#[derive(Clone, Copy)]
pub(super) struct DispExtrema {
    pub(super) min_dx: f32,
    pub(super) max_dx: f32,
    pub(super) min_dy: f32,
    pub(super) max_dy: f32,
}

impl DispExtrema {
    const EMPTY: Self = Self {
        min_dx: f32::INFINITY,
        max_dx: f32::NEG_INFINITY,
        min_dy: f32::INFINITY,
        max_dy: f32::NEG_INFINITY,
    };

    #[inline]
    fn merge_block(&mut self, blk: [f32; 4]) {
        if blk[0] < self.min_dx {
            self.min_dx = blk[0];
        }
        if blk[1] > self.max_dx {
            self.max_dx = blk[1];
        }
        if blk[2] < self.min_dy {
            self.min_dy = blk[2];
        }
        if blk[3] > self.max_dy {
            self.max_dy = blk[3];
        }
    }

    #[inline]
    pub(super) fn is_finite(self) -> bool {
        self.min_dx.is_finite()
            && self.max_dx.is_finite()
            && self.min_dy.is_finite()
            && self.max_dy.is_finite()
    }

    #[inline]
    pub(super) fn is_exact_zero(self) -> bool {
        self.min_dx == 0.0 && self.max_dx == 0.0 && self.min_dy == 0.0 && self.max_dy == 0.0
    }

    #[inline]
    pub(super) fn max_abs(self) -> f32 {
        self.min_dx
            .abs()
            .max(self.max_dx.abs())
            .max(self.min_dy.abs())
            .max(self.max_dy.abs())
    }
}

pub(super) struct CachedFieldDispStats {
    pub(super) is_identity: bool,
    pub(super) max_disp_px: [f32; 2],
    bw: usize,
    bh: usize,
    /// Per `16x16` block `[min_dx, max_dx, min_dy, max_dy]` in source pixels.
    blocks: Vec<[f32; 4]>,
}

impl CachedFieldDispStats {
    /// Return the block rows covering dense-field scanlines `y0` and `y1`.
    #[inline]
    pub(super) fn row_pair_slices(&self, y0: usize, y1: usize) -> (&[[f32; 4]], &[[f32; 4]]) {
        if self.bw > 0 && self.bh > 0 {
            let by0 = (y0 / DISP_BLOCK).min(self.bh - 1);
            let by1 = (y1 / DISP_BLOCK).min(self.bh - 1);
            (
                &self.blocks[by0 * self.bw..(by0 + 1) * self.bw],
                &self.blocks[by1 * self.bw..(by1 + 1) * self.bw],
            )
        } else {
            (&[], &[])
        }
    }

    /// Query aggregated displacement extrema across block coordinates `[bx0..=bx1] x [by0..=by1]`.
    #[inline]
    pub(super) fn query_block_extrema(
        &self,
        bx0: usize,
        bx1: usize,
        by0: usize,
        by1: usize,
    ) -> Option<DispExtrema> {
        if self.bw == 0 || self.bh == 0 {
            return None;
        }
        let bx0 = bx0.min(self.bw - 1);
        let bx1 = bx1.min(self.bw - 1);
        let by0 = by0.min(self.bh - 1);
        let by1 = by1.min(self.bh - 1);
        if bx0 > bx1 || by0 > by1 {
            return None;
        }
        let mut extrema = DispExtrema::EMPTY;
        for by in by0..=by1 {
            let row = by * self.bw;
            for bx in bx0..=bx1 {
                extrema.merge_block(self.blocks[row + bx]);
            }
        }
        extrema.is_finite().then_some(extrema)
    }

    /// Query displacement extrema over the `16x16` blocks covering normalized rectangle
    /// `[u0, v0, u1, v1]`, optionally expanded by `texel_pad` dense-field texels on each side.
    #[inline]
    pub(super) fn extrema_in_norm_rect(
        &self,
        field_w: usize,
        field_h: usize,
        [u0, v0, u1, v1]: [f32; 4],
        texel_pad: isize,
    ) -> Option<DispExtrema> {
        if self.is_identity || self.bw == 0 || self.bh == 0 || field_w == 0 || field_h == 0 {
            return None;
        }
        let max_x = field_w as isize - 1;
        let max_y = field_h as isize - 1;
        let gx0 = ((u0 * field_w as f32).floor() as isize - texel_pad).clamp(0, max_x) as usize;
        let gx1 = ((u1 * field_w as f32).ceil() as isize + texel_pad).clamp(0, max_x) as usize;
        let gy0 = ((v0 * field_h as f32).floor() as isize - texel_pad).clamp(0, max_y) as usize;
        let gy1 = ((v1 * field_h as f32).ceil() as isize + texel_pad).clamp(0, max_y) as usize;
        self.query_block_extrema(
            gx0 / DISP_BLOCK,
            gx1 / DISP_BLOCK,
            gy0 / DISP_BLOCK,
            gy1 / DISP_BLOCK,
        )
    }

    /// Maximum absolute source-pixel displacement (`|dx|` or `|dy|`) across the `16x16`
    /// blocks covering normalized rectangle `[u0, v0, u1, v1]`.
    #[inline]
    pub(super) fn max_disp_in_norm_rect(
        &self,
        field_w: usize,
        field_h: usize,
        u0: f32,
        v0: f32,
        u1: f32,
        v1: f32,
    ) -> f32 {
        self.extrema_in_norm_rect(field_w, field_h, [u0, v0, u1, v1], 0)
            .map_or(0.0, DispExtrema::max_abs)
    }
}

/// Merge displacement extrema across a horizontal block range `[bx0..=bx1]` in two block rows.
#[inline]
pub(super) fn merge_row_pair_extrema(
    disp_row0: &[[f32; 4]],
    disp_row1: &[[f32; 4]],
    bx0: usize,
    bx1: usize,
) -> Option<DispExtrema> {
    if bx0 > bx1 || bx1 >= disp_row0.len().min(disp_row1.len()) {
        return None;
    }
    let mut extrema = DispExtrema::EMPTY;
    for bx in bx0..=bx1 {
        extrema.merge_block(disp_row0[bx]);
        extrema.merge_block(disp_row1[bx]);
    }
    extrema.is_finite().then_some(extrema)
}

/// Compute or reuse cached `16x16` block displacement statistics keyed by `Arc<DenseWarpBuild>`.
pub(super) fn cached_field_disp_stats(field: &Arc<DenseWarpBuild>) -> Arc<CachedFieldDispStats> {
    let f = &field.field;
    if f.width <= 1 && f.height <= 1 {
        static ID_STATS: OnceLock<Arc<CachedFieldDispStats>> = OnceLock::new();
        return ID_STATS
            .get_or_init(|| {
                Arc::new(CachedFieldDispStats {
                    is_identity: true,
                    max_disp_px: [0.0, 0.0],
                    bw: 0,
                    bh: 0,
                    blocks: Vec::new(),
                })
            })
            .clone();
    }
    static CACHE: OnceLock<Mutex<WeakOwnerCache<DenseWarpBuild, Arc<CachedFieldDispStats>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(WeakOwnerCache::new(DISP_STATS_CACHE_LIMIT)));
    WeakOwnerCache::get_or_insert_with(cache, field, || {
        let fw = f.width as usize;
        let fh = f.height as usize;
        let bw = fw.div_ceil(DISP_BLOCK);
        let bh = fh.div_ceil(DISP_BLOCK);
        let mut blocks =
            vec![[f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY]; bw * bh];
        let xy = f.xy.as_slice();
        blocks
            .par_chunks_exact_mut(bw)
            .enumerate()
            .for_each(|(by_idx, blk_row)| {
                let y0 = by_idx * DISP_BLOCK;
                let y1 = (y0 + DISP_BLOCK).min(fh);
                for y in y0..y1 {
                    let row = y * fw * 2;
                    for (bx, blk) in blk_row.iter_mut().enumerate() {
                        let x0 = bx * DISP_BLOCK;
                        let x1 = (x0 + DISP_BLOCK).min(fw);
                        let (mut bmin_x, mut bmax_x, mut bmin_y, mut bmax_y) =
                            (blk[0], blk[1], blk[2], blk[3]);
                        for x in x0..x1 {
                            let i = row + x * 2;
                            let dx = xy[i];
                            let dy = xy[i + 1];
                            if dx < bmin_x {
                                bmin_x = dx;
                            }
                            if dx > bmax_x {
                                bmax_x = dx;
                            }
                            if dy < bmin_y {
                                bmin_y = dy;
                            }
                            if dy > bmax_y {
                                bmax_y = dy;
                            }
                        }
                        blk[0] = bmin_x;
                        blk[1] = bmax_x;
                        blk[2] = bmin_y;
                        blk[3] = bmax_y;
                    }
                }
            });
        let mut max_dx = 0.0f32;
        let mut max_dy = 0.0f32;
        for blk in &blocks {
            let ax = blk[0].abs().max(blk[1].abs());
            let ay = blk[2].abs().max(blk[3].abs());
            if ax > max_dx {
                max_dx = ax;
            }
            if ay > max_dy {
                max_dy = ay;
            }
        }
        let is_identity = max_dx < IDENTITY_EPS && max_dy < IDENTITY_EPS;
        Arc::new(CachedFieldDispStats {
            is_identity,
            max_disp_px: [max_dx, max_dy],
            bw: if is_identity { 0 } else { bw },
            bh: if is_identity { 0 } else { bh },
            blocks: if is_identity { Vec::new() } else { blocks },
        })
    })
}
