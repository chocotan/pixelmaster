//! Mesh grid export, differential warp composition, displacement bounds, and RGBA8 warp
//! application with bilinear (interactive) and 16-tap Catmull-Rom (high-quality) resampling.

use rayon::prelude::*;

use super::field::DISPLACEMENT_ACTIVE_EPSILON;
use super::LiquifyState;

const RGBA_CHANNELS: usize = 4;
const CHANNEL_MAX_F32: f32 = 255.0;
const WARP_GRID_MIN_EDGE: u32 = 16;
const WARP_GRID_MAX_EDGE: u32 = 512;
const WARP_BOUND_RANGE: (f32, f32) = (-0.5, 1.5);

impl LiquifyState {
    /// Differential warp-field composition with boundary clamping.
    #[inline]
    pub(super) fn compose_warp(
        &self,
        u: f32,
        v: f32,
        src_u: f32,
        src_v: f32,
        dst_u: f32,
        dst_v: f32,
    ) -> (f32, f32) {
        let (cu, cv) = (dst_u.clamp(0.0, 1.0), dst_v.clamp(0.0, 1.0));
        let (fdu, fdv) = self.sample_field_bilinear(cu, cv);
        let mut res_u = cu + fdu;
        let mut res_v = cv + fdv;
        if dst_u >= 1.0 || dst_u <= 0.0 {
            res_u = src_u - (u - dst_u);
        }
        if dst_v >= 1.0 || dst_v <= 0.0 {
            res_v = src_v - (v - dst_v);
        }
        // Keep field finite and bounded.
        (
            res_u.clamp(WARP_BOUND_RANGE.0, WARP_BOUND_RANGE.1),
            res_v.clamp(WARP_BOUND_RANGE.0, WARP_BOUND_RANGE.1),
        )
    }

    /// Export a compact interleaved `(du, dv)` RG32F warp grid suitable for real-time WebGL2
    /// preview and mesh visualization. Returns `None` only when uninitialized.
    pub fn export_warp_grid(&self, max_edge: u32) -> Option<(u32, u32, Vec<f32>)> {
        if self.width == 0 || self.height == 0 {
            return None;
        }
        let cap = max_edge.clamp(WARP_GRID_MIN_EDGE, WARP_GRID_MAX_EDGE);
        let long_edge = self.width.max(self.height);
        let (gw, gh) = if long_edge <= cap {
            (self.width, self.height)
        } else {
            let scale = cap as f64 / long_edge as f64;
            (
                (self.width as f64 * scale)
                    .round()
                    .clamp(WARP_GRID_MIN_EDGE as f64, cap as f64) as u32,
                (self.height as f64 * scale)
                    .round()
                    .clamp(WARP_GRID_MIN_EDGE as f64, cap as f64) as u32,
            )
        };
        let mut out = vec![0.0f32; (gw as usize) * (gh as usize) * 2];
        if self.is_active() {
            let (inv_w, inv_h) = (1.0 / gw as f32, 1.0 / gh as f32);
            for y in 0..gh as usize {
                let v = (y as f32 + 0.5) * inv_h;
                for x in 0..gw as usize {
                    let u = (x as f32 + 0.5) * inv_w;
                    let (du, dv) = self.sample_field_bilinear(u, v);
                    let off = (y * gw as usize + x) * 2;
                    out[off] = du;
                    out[off + 1] = dv;
                }
            }
        }
        Some((gw, gh, out))
    }

    /// Maximum absolute UV displacement across the warp field, used to pad 100% region tiles
    /// so cross-tile pixels are sampled seamlessly without clamping artifacts.
    pub fn max_displacement_uv(&self) -> (f32, f32) {
        if !self.is_active() {
            return (0.0, 0.0);
        }
        let (mut max_du, mut max_dv) = (0.0f32, 0.0f32);
        for (&dx, &dy) in self.dx.iter().zip(self.dy.iter()) {
            let (adx, ady) = (dx.abs(), dy.abs());
            if adx > max_du {
                max_du = adx;
            }
            if ady > max_dv {
                max_dv = ady;
            }
        }
        (max_du, max_dv)
    }

    /// Project a single normalized display coordinate into pre-liquify repair space.
    #[inline]
    pub fn map_display_to_repair(&self, uv: [f32; 2]) -> [f32; 2] {
        if !self.is_active() {
            return [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)];
        }
        let u = uv[0].clamp(0.0, 1.0);
        let v = uv[1].clamp(0.0, 1.0);
        let (du, dv) = self.sample_field_bilinear(u, v);
        [(u + du).clamp(0.0, 1.0), (v + dv).clamp(0.0, 1.0)]
    }

    /// Project a display-space normalized box `[x0, y0, x1, y1]` into a bounding box in pre-liquify
    /// repair space by sampling all four edges (handles nonlinear liquify warp curvature).
    pub fn map_display_box_to_repair(&self, rect: [f32; 4]) -> [f32; 4] {
        let (lx, rx) = (rect[0].min(rect[2]).clamp(0.0, 1.0), rect[0].max(rect[2]).clamp(0.0, 1.0));
        let (ty, by) = (rect[1].min(rect[3]).clamp(0.0, 1.0), rect[1].max(rect[3]).clamp(0.0, 1.0));
        if !self.is_active() {
            return [lx, ty, rx, by];
        }
        const STEPS: usize = 8;
        let mut min_x = 1.0f32;
        let mut min_y = 1.0f32;
        let mut max_x = 0.0f32;
        let mut max_y = 0.0f32;
        let mut visit = |u: f32, v: f32| {
            let [ru, rv] = self.map_display_to_repair([u, v]);
            min_x = min_x.min(ru);
            min_y = min_y.min(rv);
            max_x = max_x.max(ru);
            max_y = max_y.max(rv);
        };
        for i in 0..=STEPS {
            let t = i as f32 / STEPS as f32;
            let u = lx + (rx - lx) * t;
            let v = ty + (by - ty) * t;
            visit(u, ty);
            visit(u, by);
            visit(lx, v);
            visit(rx, v);
        }
        [min_x, min_y, max_x.max(min_x), max_y.max(min_y)]
    }

    /// Project a pre-liquify repair-space box `[x0, y0, x1, y1]` into display space for UI overlays.
    pub fn map_repair_box_to_display(&self, rect: [f32; 4]) -> [f32; 4] {
        let (lx, rx) = (rect[0].min(rect[2]).clamp(0.0, 1.0), rect[0].max(rect[2]).clamp(0.0, 1.0));
        let (ty, by) = (rect[1].min(rect[3]).clamp(0.0, 1.0), rect[1].max(rect[3]).clamp(0.0, 1.0));
        if !self.is_active() {
            return [lx, ty, rx, by];
        }
        let (max_du, max_dv) = self.max_displacement_uv();
        let sx0 = (lx - max_du).clamp(0.0, 1.0);
        let sy0 = (ty - max_dv).clamp(0.0, 1.0);
        let sx1 = (rx + max_du).clamp(0.0, 1.0);
        let sy1 = (by + max_dv).clamp(0.0, 1.0);
        const GRID: usize = 32;
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for gy in 0..=GRID {
            let v = sy0 + (sy1 - sy0) * (gy as f32 / GRID as f32);
            for gx in 0..=GRID {
                let u = sx0 + (sx1 - sx0) * (gx as f32 / GRID as f32);
                let [ru, rv] = self.map_display_to_repair([u, v]);
                if ru >= lx && ru <= rx && rv >= ty && rv <= by {
                    min_x = min_x.min(u);
                    min_y = min_y.min(v);
                    max_x = max_x.max(u);
                    max_y = max_y.max(v);
                }
            }
        }
        if min_x.is_finite() {
            [min_x, min_y, max_x.max(min_x), max_y.max(min_y)]
        } else {
            [lx, ty, rx, by]
        }
    }

    /// Warp an entire RGBA8 frame using the accumulated differential warp field.
    /// Uses Catmull-Rom 16-tap when `high_quality == true`, fast bilinear when interactive.
    #[cfg(feature = "wgpu-backend")]
    pub(crate) fn warp_rgba_sampled(
        &self,
        origin: [u32; 2],
        extent: [u32; 2],
        full: [u32; 2],
        mut pixel: impl FnMut(u32, u32) -> anyhow::Result<[u8; 4]>,
    ) -> anyhow::Result<Vec<u8>> {
        let mut out = vec![0; extent[0] as usize * extent[1] as usize * RGBA_CHANNELS];
        let (inv_w, inv_h) = (1. / full[0] as f32, 1. / full[1] as f32);
        for y in 0..extent[1] {
            for x in 0..extent[0] {
                let (gx, gy) = (origin[0] + x, origin[1] + y);
                let (u, v) = ((gx as f32 + 0.5) * inv_w, (gy as f32 + 0.5) * inv_h);
                let (du, dv) = self.sample_field_bilinear(u, v);
                let rgba = if du.abs() < DISPLACEMENT_ACTIVE_EPSILON
                    && dv.abs() < DISPLACEMENT_ACTIVE_EPSILON
                {
                    pixel(gx, gy)?
                } else {
                    let sx = ((u + du).clamp(0., 1.) * full[0] as f32 - 0.5)
                        .clamp(0., (full[0] - 1) as f32);
                    let sy = ((v + dv).clamp(0., 1.) * full[1] as f32 - 0.5)
                        .clamp(0., (full[1] - 1) as f32);
                    sample_rgba_catmull_rom_with(
                        full[0] as usize,
                        full[1] as usize,
                        sx,
                        sy,
                        |x, y| pixel(x as u32, y as u32),
                    )?
                };
                let at = ((y * extent[0] + x) * RGBA_CHANNELS as u32) as usize;
                out[at..at + RGBA_CHANNELS].copy_from_slice(&rgba);
            }
        }
        Ok(out)
    }

    pub fn warp_rgba_full(
        &self,
        src: &[u8],
        width: u32,
        height: u32,
        high_quality: bool,
    ) -> Vec<u8> {
        if !self.is_active() || width == 0 || height == 0 {
            return src.to_vec();
        }
        self.warp_rgba_region(src, width, height, 0, 0, width, height, high_quality)
    }

    /// Warp a cropped region `[origin_x..origin_x+w, origin_y..origin_y+h]` of a full frame
    /// whose total extent is `(full_w, full_h)`. Coordinates are clamped cleanly to `src`.
    pub fn warp_rgba_region(
        &self,
        src: &[u8],
        width: u32,
        height: u32,
        origin_x: u32,
        origin_y: u32,
        full_w: u32,
        full_h: u32,
        high_quality: bool,
    ) -> Vec<u8> {
        if !self.is_active() || width == 0 || height == 0 || full_w == 0 || full_h == 0 {
            return src.to_vec();
        }
        let (w, h) = (width as usize, height as usize);
        let mut out = vec![0u8; w * h * RGBA_CHANNELS];
        let (inv_fw, inv_fh) = (1.0 / full_w as f32, 1.0 / full_h as f32);
        let (ox, oy) = (origin_x as f32, origin_y as f32);
        let (fw_f, fh_f) = (full_w as f32, full_h as f32);

        out.par_chunks_exact_mut(w * RGBA_CHANNELS)
            .enumerate()
            .for_each(|(y, row)| {
                let v = (oy + y as f32 + 0.5) * inv_fh;
                for x in 0..w {
                    let u = (ox + x as f32 + 0.5) * inv_fw;
                    let (du, dv) = self.sample_field_bilinear(u, v);
                    let dst_off = x * RGBA_CHANNELS;
                    let src_off = (y * w + x) * RGBA_CHANNELS;
                    if du.abs() < DISPLACEMENT_ACTIVE_EPSILON
                        && dv.abs() < DISPLACEMENT_ACTIVE_EPSILON
                    {
                        row[dst_off..dst_off + RGBA_CHANNELS]
                            .copy_from_slice(&src[src_off..src_off + RGBA_CHANNELS]);
                        continue;
                    }
                    let su = (u + du).clamp(0.0, 1.0);
                    let sv = (v + dv).clamp(0.0, 1.0);
                    let lx = (su * fw_f - ox - 0.5).clamp(0.0, (w - 1) as f32);
                    let ly = (sv * fh_f - oy - 0.5).clamp(0.0, (h - 1) as f32);
                    let rgba = if high_quality {
                        sample_rgba_catmull_rom(src, w, h, lx, ly)
                    } else {
                        sample_rgba_bilinear(src, w, h, lx, ly)
                    };
                    row[dst_off..dst_off + RGBA_CHANNELS].copy_from_slice(&rgba);
                }
            });
        out
    }
}

#[inline]
fn sample_rgba_bilinear(src: &[u8], w: usize, h: usize, x: f32, y: f32) -> [u8; 4] {
    let (x0, y0) = (x.floor() as usize, y.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
    let (tx, ty) = (x - x0 as f32, y - y0 as f32);
    let o00 = (y0 * w + x0) * RGBA_CHANNELS;
    let o10 = (y0 * w + x1) * RGBA_CHANNELS;
    let o01 = (y1 * w + x0) * RGBA_CHANNELS;
    let o11 = (y1 * w + x1) * RGBA_CHANNELS;
    let mut out = [0u8; RGBA_CHANNELS];
    for c in 0..RGBA_CHANNELS {
        let top = src[o00 + c] as f32 + (src[o10 + c] as f32 - src[o00 + c] as f32) * tx;
        let bot = src[o01 + c] as f32 + (src[o11 + c] as f32 - src[o01 + c] as f32) * tx;
        out[c] = (top + (bot - top) * ty).round().clamp(0.0, CHANNEL_MAX_F32) as u8;
    }
    out
}

#[inline]
fn catmull_rom_weights(f: f32) -> [f32; 4] {
    let f2 = f * f;
    let f3 = f2 * f;
    [
        -0.5 * f + f2 - 0.5 * f3,
        1.0 - 2.5 * f2 + 1.5 * f3,
        0.5 * f + 2.0 * f2 - 1.5 * f3,
        -0.5 * f2 + 0.5 * f3,
    ]
}

#[inline]
fn sample_rgba_catmull_rom(src: &[u8], w: usize, h: usize, x: f32, y: f32) -> [u8; 4] {
    sample_rgba_catmull_rom_with(w, h, x, y, |sx, sy| {
        let at = (sy * w + sx) * RGBA_CHANNELS;
        Ok(src[at..at + RGBA_CHANNELS].try_into().unwrap())
    })
    .expect("validated in-memory liquify samples")
}

fn sample_rgba_catmull_rom_with(
    w: usize,
    h: usize,
    x: f32,
    y: f32,
    mut pixel: impl FnMut(usize, usize) -> anyhow::Result<[u8; 4]>,
) -> anyhow::Result<[u8; 4]> {
    let (ix, iy) = (x.floor() as i32, y.floor() as i32);
    let wx = catmull_rom_weights(x - ix as f32);
    let wy = catmull_rom_weights(y - iy as f32);
    let (max_x, max_y) = ((w as i32) - 1, (h as i32) - 1);
    let mut acc = [0.0f32; RGBA_CHANNELS];
    for (ky, &wy_k) in wy.iter().enumerate() {
        let sy = (iy + ky as i32 - 1).clamp(0, max_y) as usize;
        for (kx, &wx_k) in wx.iter().enumerate() {
            let sx = (ix + kx as i32 - 1).clamp(0, max_x) as usize;
            let weight = wx_k * wy_k;
            let rgba = pixel(sx, sy)?;
            acc[0] += rgba[0] as f32 * weight;
            acc[1] += rgba[1] as f32 * weight;
            acc[2] += rgba[2] as f32 * weight;
            acc[3] += rgba[3] as f32 * weight;
        }
    }
    Ok([
        acc[0].round().clamp(0.0, CHANNEL_MAX_F32) as u8,
        acc[1].round().clamp(0.0, CHANNEL_MAX_F32) as u8,
        acc[2].round().clamp(0.0, CHANNEL_MAX_F32) as u8,
        acc[3].round().clamp(0.0, CHANNEL_MAX_F32) as u8,
    ])
}
