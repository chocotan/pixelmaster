//! Lipline projects the difference of two rounded byte images. Keep
//! unrounded fractional coverage until writing each destination channel.
use super::{source_mip::project_source_mip, CwV6, FaceCwV6};
use crate::CancellationToken;
use anyhow::{ensure, Result};
use pm_engine::Frame;
use std::{ops::Range, sync::Arc};

const LINEAR_SCALE_LIMIT: f64 = 1.001;

struct Projection {
    sx: f64,
    sy: f64,
    downsample: bool,
    inv_area: f64,
}

impl Projection {
    fn new(full: [u32; 2], canvas: [u32; 2]) -> Self {
        let sx = full[0] as f64 / canvas[0] as f64;
        let sy = full[1] as f64 / canvas[1] as f64;
        Self {
            sx,
            sy,
            downsample: sx > LINEAR_SCALE_LIMIT || sy > LINEAR_SCALE_LIMIT,
            inv_area: 1. / (sx * sy),
        }
    }

    fn visible_range(
        &self,
        [lo, hi]: [u32; 2],
        scale: f64,
        origin: u32,
        size: usize,
    ) -> Range<usize> {
        let (first, last) = if self.downsample {
            (lo as f64 / scale, hi as f64 / scale)
        } else {
            (
                (lo as f64 - 0.5) / scale - 0.5,
                (hi as f64 + 0.5) / scale + 0.5,
            )
        };
        let clip = |v: f64| (v as isize - origin as isize).clamp(0, size as isize) as usize;
        clip(first.floor())..clip(last.ceil())
    }

    /// The frame and RGB strips use the same grid, including the half-pixel
    /// halo at 1:1. Keep strip rows relative to the viewport origin.
    fn project_face(
        &self,
        face: &FaceCwV6,
        origin: [u32; 2],
        width: usize,
        rows: Range<usize>,
        mut write: impl FnMut(usize, usize, [f64; 3]),
    ) {
        let [l, t, r, b] = face.rect;
        let (rw, rh) = ((r - l) as usize, (b - t) as usize);
        let cols = self.visible_range([l, r], self.sx, origin[0], width);
        if rw == 0 || rh == 0 || rows.is_empty() || cols.is_empty() {
            return;
        }
        let get = |x: usize, y: usize, c: usize| {
            let k = (y * rw + x) * 3 + c;
            f64::from(face.out_roi[k]) - f64::from(face.roi_src[k])
        };
        if self.downsample {
            let cols: Vec<_> = cols
                .filter_map(|x| {
                    let start = (origin[0] as f64 + x as f64) * self.sx - l as f64;
                    let taps = area_taps(start, self.sx, rw)?;
                    Some((x, taps.collect::<Vec<_>>()))
                })
                .collect();
            for y in rows {
                let start = (origin[1] as f64 + y as f64) * self.sy - t as f64;
                let Some(taps) = area_taps(start, self.sy, rh) else {
                    continue;
                };
                let ys: Vec<_> = taps.collect();
                for (x, xs) in &cols {
                    let d = area_sample(xs.iter().copied(), ys.iter().copied(), self.inv_area, get);
                    write(*x, y, d);
                }
            }
        } else {
            for y in rows {
                let py = (origin[1] as f64 + y as f64 + 0.5) * self.sy - 0.5 - t as f64;
                if py <= -1. || py >= rh as f64 {
                    continue;
                }
                for x in cols.clone() {
                    let px = (origin[0] as f64 + x as f64 + 0.5) * self.sx - 0.5 - l as f64;
                    if px > -1. && px < rw as f64 {
                        write(x, y, sample_delta_bilinear(rw, rh, px, py, get));
                    }
                }
            }
        }
    }
}

/// Integrate only the overlapping part. The divisor remains the area of
/// the whole footprint because the delta outside the face is zero.
fn area_taps(
    start: f64,
    scale: f64,
    length: usize,
) -> Option<impl Iterator<Item = (usize, f64)> + Clone> {
    let end = start + scale;
    if end <= 0. || start >= length as f64 {
        return None;
    }
    let first = start.max(0.).floor() as usize;
    let last = (end.min(length as f64).ceil() as usize).min(length);
    Some((first..last).map(move |i| {
        let w = (end.min(i as f64 + 1.) - start.max(i as f64)).max(0.);
        (i, w)
    }))
}

fn area_sample(
    xs: impl Iterator<Item = (usize, f64)> + Clone,
    ys: impl Iterator<Item = (usize, f64)>,
    inv_area: f64,
    get: impl Fn(usize, usize, usize) -> f64,
) -> [f64; 3] {
    let mut sum = [0.0; 3];
    for (iy, wy) in ys {
        for (ix, wx) in xs.clone() {
            let w = wy * wx;
            for (c, value) in sum.iter_mut().enumerate() {
                *value += w * get(ix, iy, c);
            }
        }
    }
    sum.map(|v| v * inv_area)
}

impl CwV6 {
    /// Build exact native-ROI signed deltas (in u8 units, matching [`Self::apply`] rounding)
    /// for HD high-pass restoration under L3 grading or mixed-stage compositing.
    pub(in crate::retouch) fn hd_face_deltas(&self, degree_01: f32) -> Vec<([u32; 4], Arc<[f32]>)> {
        let strength = degree_01.clamp(0.0, 1.0);
        let mut out = Vec::new();
        for f in &self.faces {
            let f_strength = strength * f.role_scale;
            if f_strength <= 0.005 {
                continue;
            }
            let mut any_nonzero = false;
            let mut delta_u8 = vec![0.0_f32; f.roi_src.len()];
            for (i, dst) in delta_u8.iter_mut().enumerate() {
                let s = i32::from(f.roi_src[i]);
                let out_u8 = (s as f32 + f.delta_roi[i] * f_strength)
                    .round_ties_even()
                    .clamp(0.0, 255.0) as i32;
                let d = (out_u8 - s) as f32;
                if d != 0.0 {
                    any_nonzero = true;
                    *dst = d;
                }
            }
            if any_nonzero {
                out.push((f.rect, Arc::from(delta_u8)));
            }
        }
        out
    }

    /// Sample a native-ROI signed delta buffer (`rw * rh * 3`, u8 units) at global canvas pixel
    /// `(gx, gy)` on `canvas`, using exact fractional area integration when downsampling
    /// (`sx > 1.001 || sy > 1.001`) and bilinear interpolation at 1:1 or upsampling.
    pub(in crate::retouch) fn sample_rect_delta_f32(
        delta_u8: &[f32],
        rect: [u32; 4],
        full: [u32; 2],
        canvas: [u32; 2],
        gx: u32,
        gy: u32,
    ) -> [f32; 3] {
        let [l, t, r, b] = rect;
        let rw = r.saturating_sub(l) as usize;
        let rh = b.saturating_sub(t) as usize;
        if rw == 0 || rh == 0 || canvas[0] == 0 || canvas[1] == 0 {
            return [0.0; 3];
        }
        let projection = Projection::new(full, canvas);
        let get = |x, y, c| f64::from(delta_u8[(y * rw + x) * 3 + c]);
        let delta = if projection.downsample {
            let x0 = gx as f64 * projection.sx - l as f64;
            let y0 = gy as f64 * projection.sy - t as f64;
            let Some(xs) = area_taps(x0, projection.sx, rw) else {
                return [0.; 3];
            };
            let Some(ys) = area_taps(y0, projection.sy, rh) else {
                return [0.; 3];
            };
            area_sample(
                xs.filter(|&(_, w)| w > 0.),
                ys.filter(|&(_, w)| w > 0.),
                projection.inv_area,
                get,
            )
        } else {
            let px = (gx as f64 + 0.5) * projection.sx - 0.5 - l as f64;
            let py = (gy as f64 + 0.5) * projection.sy - 0.5 - t as f64;
            sample_delta_bilinear(rw, rh, px, py, get)
        };
        delta.map(|v| v as f32)
    }

    pub(in crate::retouch) fn project(
        &self,
        frame: &mut Frame,
        canvas: [u32; 2],
        origin: [u32; 2],
        cancel: &CancellationToken,
    ) -> Result<()> {
        ensure!(canvas[0] > 0 && canvas[1] > 0, "empty CW v6 canvas");
        let (width, height) = (frame.width as usize, frame.height as usize);
        let projection = Projection::new(self.full, canvas);
        for face in &self.faces {
            cancel.check()?;
            // Full preview mips repeat odd edges and composite in linear light.
            if projection.downsample && canvas == [frame.width, frame.height] && origin == [0, 0] {
                if let Some(axes) = self.source_mip_axes {
                    project_source_mip(face, self.full, frame, axes);
                    continue;
                }
            }
            let [_, t, _, b] = face.rect;
            let rows = projection.visible_range([t, b], projection.sy, origin[1], height);
            projection.project_face(face, origin, width, rows, |x, y, delta| {
                let i = (y * width + x) * 4;
                for (c, d) in delta.into_iter().enumerate() {
                    if d != 0. {
                        frame.rgba[i + c] =
                            (f64::from(frame.rgba[i + c]) + d).round().clamp(0., 255.) as u8;
                    }
                }
            });
        }
        Ok(())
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
        ensure!(canvas[0] > 0 && canvas[1] > 0, "empty CW v6 canvas");
        let projection = Projection::new(self.full, canvas);
        let inv255 = 1.0_f32 / 255.0_f32;
        for face in &self.faces {
            projection.project_face(
                face,
                origin,
                width,
                y_start..y_start + rows,
                |x, y, delta| {
                    let i = ((y - y_start) * width + x) * 3;
                    for (c, v) in delta.into_iter().enumerate() {
                        let d = v as f32;
                        if d != 0. {
                            rgb[i + c] = (rgb[i + c] + d * inv255).clamp(0., 1.);
                        }
                    }
                },
            );
        }
        Ok(())
    }
}

#[inline]
fn sample_delta_bilinear(
    rw: usize,
    rh: usize,
    px: f64,
    py: f64,
    get: impl Fn(usize, usize, usize) -> f64,
) -> [f64; 3] {
    if px <= -1.0 || px >= rw as f64 || py <= -1.0 || py >= rh as f64 {
        return [0.0; 3];
    }
    let x0 = px.floor() as isize;
    let y0 = py.floor() as isize;
    let fx = px - x0 as f64;
    let fy = py - y0 as f64;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let rw_i = rw as isize;
    let rh_i = rh as isize;
    let tap = |ix: isize, iy: isize, c: usize| -> f64 {
        if ix >= 0 && ix < rw_i && iy >= 0 && iy < rh_i {
            get(ix as usize, iy as usize, c)
        } else {
            0.0
        }
    };
    let mut out = [0.0; 3];
    for c in 0..3 {
        let mut acc = 0.0;
        if w00 > 0.0 {
            acc += w00 * tap(x0, y0, c);
        }
        if w10 > 0.0 {
            acc += w10 * tap(x0 + 1, y0, c);
        }
        if w01 > 0.0 {
            acc += w01 * tap(x0, y0 + 1, c);
        }
        if w11 > 0.0 {
            acc += w11 * tap(x0 + 1, y0 + 1, c);
        }
        out[c] = acc;
    }
    out
}
