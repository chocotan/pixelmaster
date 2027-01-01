//! Quantized bilinear warps for aligned RGB images and support masks.
use super::{bilinear_taps, fixed, Affine, Similarity, SAMPLE_ROUND, WEIGHT_BITS, WEIGHT_ROUND};
use anyhow::{ensure, Result};
use rayon::prelude::*;

/// Round the column and row separately on the full grid, even when only
/// sampling a subwindow. Store O(width + height) coordinates per transform.
pub(in crate::retouch::features) struct FixedGrid {
    cols: Vec<(i64, i64)>,
    rows: Vec<(i64, i64)>,
}

impl FixedGrid {
    fn new([a, b, tx, c, d, ty]: Affine, [x, y, w, h]: [usize; 4]) -> Self {
        Self {
            cols: (x..x + w)
                .map(|i| (fixed(a * i as f64), fixed(c * i as f64)))
                .collect(),
            rows: (y..y + h)
                .map(|j| {
                    (
                        fixed(b * j as f64 + tx) + SAMPLE_ROUND,
                        fixed(d * j as f64 + ty) + SAMPLE_ROUND,
                    )
                })
                .collect(),
        }
    }

    /// HYQ and Jawline bound absolute row and column contributions
    /// independently before sampling any pixel of the destination window.
    pub(in crate::retouch::features) fn checked(
        to_source: Affine,
        window @ [x, y, w, h]: [usize; 4],
        feature: &'static str,
    ) -> Result<Self> {
        let [a, b, tx, c, d, ty] = to_source;
        for (p, q, t) in [(a, b, tx), (c, d, ty)] {
            let dx = fixed(p * (x + w - 1) as f64).unsigned_abs();
            for j in [y, y + h - 1] {
                let row = fixed(q * j as f64 + t).saturating_add(SAMPLE_ROUND);
                ensure!(
                    dx.saturating_add(row.unsigned_abs()) < 1 << 31,
                    "{feature} affine coordinate overflow"
                );
            }
        }
        Ok(Self::new(to_source, window))
    }

    /// Qyd allows the row and column to cancel. Check the final coordinate
    /// at each end of every row. Rounded affine columns are monotone, so all
    /// interior sums fall between these endpoints, even on reflected axes.
    pub(in crate::retouch::features) fn checked_sums(
        fit: Similarity,
        [w, h]: [usize; 2],
        feature: &'static str,
    ) -> Result<Self> {
        let grid = Self::new(fit.inverse().as_affine().coefficients(), [0, 0, w, h]);
        if w > 0 {
            for &(ox, oy) in &grid.rows {
                for (dx, dy) in [grid.cols[0], grid.cols[w - 1]] {
                    ensure!(
                        ox.saturating_add(dx).unsigned_abs() < 1 << 31
                            && oy.saturating_add(dy).unsigned_abs() < 1 << 31,
                        "{feature} affine coordinate overflow"
                    );
                }
            }
        }
        Ok(grid)
    }

    #[inline]
    pub(in crate::retouch::features) fn taps(&self, x: usize, y: usize) -> [(i64, i64, u32); 4] {
        let (dx, dy) = self.cols[x];
        let (ox, oy) = self.rows[y];
        bilinear_taps(ox + dx, oy + dy)
    }

    /// Center a smaller window on a zero-filled canvas. The constant
    /// border applies to missing source samples inside this window only.
    pub(in crate::retouch::features) fn warp_u8<const C: usize>(
        &self,
        src: &[u8],
        [sw, sh]: [usize; 2],
        [dw, dh]: [usize; 2],
        border: u8,
    ) -> Vec<u8> {
        let (w, h) = (self.cols.len(), self.rows.len());
        let mut out = vec![0; dw * dh * C];
        out.par_chunks_exact_mut(dw * C)
            .skip((dh - h) / 2)
            .take(h)
            .enumerate()
            .for_each(|(y, row)| {
                let left = (dw - w) / 2 * C;
                for (x, pixel) in row[left..left + w * C].chunks_exact_mut(C).enumerate() {
                    let mut acc = [WEIGHT_ROUND; C];
                    for (i, j, weight) in self.taps(x, y) {
                        if (i as usize) < sw && (j as usize) < sh {
                            let start = (j as usize * sw + i as usize) * C;
                            for c in 0..C {
                                acc[c] += u32::from(src[start + c]) * weight;
                            }
                        } else {
                            for value in &mut acc {
                                *value += u32::from(border) * weight;
                            }
                        }
                    }
                    pixel.copy_from_slice(&acc.map(|v| (v >> WEIGHT_BITS) as u8));
                }
            });
        out
    }
}

/// Most adapters supply a forward landmark fit.
pub(in crate::retouch::features) fn warp_u8<const C: usize>(
    fit: Similarity,
    src: &[u8],
    source: [usize; 2],
    target: [usize; 2],
    border: u8,
) -> Vec<u8> {
    warp_u8_inverse::<C>(fit.inverse(), src, source, target, border)
}

/// A destination-to-source map must not be inverted a second time.
pub(in crate::retouch::features) fn warp_u8_inverse<const C: usize>(
    to_source: Similarity,
    src: &[u8],
    source: [usize; 2],
    target @ [w, h]: [usize; 2],
    border: u8,
) -> Vec<u8> {
    FixedGrid::new(to_source.as_affine().coefficients(), [0, 0, w, h])
        .warp_u8::<C>(src, source, target, border)
}
