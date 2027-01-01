//! Reproject the native residual with the same sample locations and
//! accumulation order for byte frames and floating-point RGB strips.
use super::Wrinkles323Stage;
use crate::{CancellationToken, Frame};
use anyhow::{ensure, Result};
use rayon::prelude::*;

/// Only the destination format changes. Keep native integer addition exact
/// and convert resampled deltas after the f64 accumulation.
trait Channel: Send {
    const CHANNELS: usize;
    fn add_exact(&mut self, output: u8, source: u8);
    fn add_resampled(&mut self, delta: f64);
}

impl Channel for u8 {
    const CHANNELS: usize = 4;

    #[inline]
    fn add_exact(&mut self, output: u8, source: u8) {
        let d = i32::from(output) - i32::from(source);
        if d != 0 {
            *self = (i32::from(*self) + d).clamp(0, 255) as u8;
        }
    }

    #[inline]
    fn add_resampled(&mut self, delta: f64) {
        *self = (f64::from(*self) + delta).round().clamp(0.0, 255.0) as u8;
    }
}

impl Channel for f32 {
    const CHANNELS: usize = 3;

    #[inline]
    fn add_exact(&mut self, output: u8, source: u8) {
        let d = f32::from(output) - f32::from(source);
        if d != 0.0 {
            *self = (*self + d * (1.0 / 255.0)).clamp(0.0, 1.0);
        }
    }

    #[inline]
    fn add_resampled(&mut self, delta: f64) {
        *self = (*self + delta as f32 * (1.0 / 255.0)).clamp(0.0, 1.0);
    }
}

impl Wrinkles323Stage {
    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        self.project_into(
            &mut frame.rgba,
            (frame.width as usize, frame.height as usize),
            canvas,
            origin,
            Some(cancel),
        )
    }

    pub(in crate::retouch) fn project_rgb_f32(
        &self,
        rgb: &mut [f32],
        width: usize,
        y_start: usize,
        rows: usize,
        canvas: [u32; 2],
        origin: [u32; 2],
    ) -> Result<()> {
        let row_origin = origin[1].saturating_add(y_start as u32);
        self.project_into(rgb, (width, rows), canvas, [origin[0], row_origin], None)
    }

    fn project_into<T: Channel>(
        &self,
        pixels: &mut [T],
        (fw, fh): (usize, usize),
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: Option<&CancellationToken>,
    ) -> Result<()> {
        ensure!(
            canvas[0] > 0 && canvas[1] > 0,
            "empty WrinklesMain323 canvas"
        );
        if fw == 0 || fh == 0 {
            return Ok(());
        }
        let sx = self.full[0] as f64 / canvas[0] as f64;
        let sy = self.full[1] as f64 / canvas[1] as f64;
        let exact = canvas == self.full;
        let area_down = sx > 1.001 || sy > 1.001;
        let inv_area = 1.0 / (sx * sy);
        for f in &self.faces {
            if let Some(cancel) = cancel {
                cancel.check()?;
            }
            let [l, t, r, b] = f.rect;
            if r <= l || b <= t {
                continue;
            }
            let (rw, rh) = ((r - l) as usize, (b - t) as usize);
            let left = origin[0].max((l as f64 / sx).floor() as u32);
            let right = (origin[0] + fw as u32).min((r as f64 / sx).ceil() as u32);
            let top = origin[1].max((t as f64 / sy).floor() as u32);
            let bottom = (origin[1] + fh as u32).min((b as f64 / sy).ceil() as u32);
            if right <= left || bottom <= top {
                continue;
            }
            let y_start = (top - origin[1]) as usize;
            let row_count = (bottom - top) as usize;
            let strip =
                &mut pixels[y_start * fw * T::CHANNELS..(y_start + row_count) * fw * T::CHANNELS];
            if exact {
                strip
                    .par_chunks_exact_mut(fw * T::CHANNELS)
                    .enumerate()
                    .for_each(|(dy, row)| {
                        let y = top + dy as u32;
                        let row_q = (y - t) as usize * rw;
                        for x in left..right {
                            let j = (x - origin[0]) as usize * T::CHANNELS;
                            let q = (row_q + (x - l) as usize) * 3;
                            for c in 0..3 {
                                row[j + c].add_exact(f.out_roi[q + c], f.roi_src[q + c]);
                            }
                        }
                    });
                continue;
            }
            if area_down {
                let x_cols: Vec<(usize, u32, u32, Vec<f64>)> = (left..right)
                    .map(|x| {
                        let (x0, x1) = (x as f64 * sx, (x + 1) as f64 * sx);
                        let px0 = l.max(x0.floor() as u32);
                        let px1 = r.min(x1.ceil() as u32);
                        let wxs = (px0..px1)
                            .map(|px| (x1.min((px + 1) as f64) - x0.max(px as f64)).max(0.0))
                            .collect();
                        ((x - origin[0]) as usize * T::CHANNELS, px0, px1, wxs)
                    })
                    .collect();
                strip
                    .par_chunks_exact_mut(fw * T::CHANNELS)
                    .enumerate()
                    .for_each(|(dy, row)| {
                        let y = top + dy as u32;
                        let (y0, y1) = (y as f64 * sy, (y + 1) as f64 * sy);
                        let py0 = t.max(y0.floor() as u32);
                        let py1 = b.min(y1.ceil() as u32);
                        let wys: Vec<f64> = (py0..py1)
                            .map(|py| (y1.min((py + 1) as f64) - y0.max(py as f64)).max(0.0))
                            .collect();
                        for (j, px0, px1, wxs) in &x_cols {
                            let mut sum = [0.0_f64; 3];
                            for (yi, py) in (py0..py1).enumerate() {
                                let wy = wys[yi];
                                let row_q = (py - t) as usize * rw;
                                for (xi, px) in (*px0..*px1).enumerate() {
                                    let weight = wy * wxs[xi];
                                    let q = (row_q + (px - l) as usize) * 3;
                                    for (c, total) in sum.iter_mut().enumerate() {
                                        *total += weight
                                            * (f64::from(f.out_roi[q + c])
                                                - f64::from(f.roi_src[q + c]));
                                    }
                                }
                            }
                            for c in 0..3 {
                                if sum[c] != 0.0 {
                                    row[*j + c].add_resampled(sum[c] * inv_area);
                                }
                            }
                        }
                    });
                continue;
            }
            strip
                .par_chunks_exact_mut(fw * T::CHANNELS)
                .enumerate()
                .for_each(|(dy, row)| {
                    let y = top + dy as u32;
                    let py = (y as f64 + 0.5) * sy - 0.5 - t as f64;
                    if py < -0.5 || py > rh as f64 - 0.5 {
                        return;
                    }
                    let py_c = py.clamp(0.0, (rh - 1) as f64);
                    let iy0 = py_c.floor() as usize;
                    let iy1 = (iy0 + 1).min(rh - 1);
                    let fy = py_c - iy0 as f64;
                    let row0 = iy0 * rw;
                    let row1 = iy1 * rw;
                    for x in left..right {
                        let px = (x as f64 + 0.5) * sx - 0.5 - l as f64;
                        if px < -0.5 || px > rw as f64 - 0.5 {
                            continue;
                        }
                        let px_c = px.clamp(0.0, (rw - 1) as f64);
                        let ix0 = px_c.floor() as usize;
                        let ix1 = (ix0 + 1).min(rw - 1);
                        let fx = px_c - ix0 as f64;
                        let w00 = (1.0 - fx) * (1.0 - fy);
                        let w10 = fx * (1.0 - fy);
                        let w01 = (1.0 - fx) * fy;
                        let w11 = fx * fy;
                        let q00 = (row0 + ix0) * 3;
                        let q10 = (row0 + ix1) * 3;
                        let q01 = (row1 + ix0) * 3;
                        let q11 = (row1 + ix1) * 3;
                        let j = (x - origin[0]) as usize * T::CHANNELS;
                        for c in 0..3 {
                            let d00 = f64::from(f.out_roi[q00 + c]) - f64::from(f.roi_src[q00 + c]);
                            let d10 = f64::from(f.out_roi[q10 + c]) - f64::from(f.roi_src[q10 + c]);
                            let d01 = f64::from(f.out_roi[q01 + c]) - f64::from(f.roi_src[q01 + c]);
                            let d11 = f64::from(f.out_roi[q11 + c]) - f64::from(f.roi_src[q11 + c]);
                            let d = w00 * d00 + w10 * d10 + w01 * d01 + w11 * d11;
                            if d != 0.0 {
                                row[j + c].add_resampled(d);
                            }
                        }
                    }
                });
        }
        Ok(())
    }
}
