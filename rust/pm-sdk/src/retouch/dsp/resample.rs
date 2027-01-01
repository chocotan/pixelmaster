#[cfg(test)]
#[path = "resample_tests.rs"]
mod tests;

use anyhow::Result;
use pm_ai::retouch_endpoint::SourceRgb;
use pm_engine::Frame;
use rayon::prelude::*;

#[inline]
pub(crate) fn bilinear(
    x: f64,
    y: f64,
    w: usize,
    h: usize,
    sample: impl Fn(usize, usize) -> f32,
) -> f32 {
    let (x, y) = (x.clamp(0.0, (w - 1) as f64), y.clamp(0.0, (h - 1) as f64));
    let (ix, iy) = (x.floor() as usize, y.floor() as usize);
    let (tx, ty) = ((x - ix as f64) as f32, (y - iy as f64) as f32);
    let top = sample(ix, iy) * (1.0 - tx) + sample((ix + 1).min(w - 1), iy) * tx;
    let bottom = sample(ix, (iy + 1).min(h - 1)) * (1.0 - tx)
        + sample((ix + 1).min(w - 1), (iy + 1).min(h - 1)) * tx;
    top * (1.0 - ty) + bottom * ty
}

/// Fast parallel bilinear crop+resize of an `[l, t, r, b]` ROI from a full-frame `f32` RGB canvas.
pub(crate) fn resize_roi_from_rgb(
    full_rgb: &[f32],
    full_w: usize,
    rect: [u32; 4],
    edge: usize,
) -> Result<SourceRgb> {
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let mut pixels = vec![0.0f32; edge * edge * 3];
    let mut x_idx0 = Vec::with_capacity(edge);
    let mut x_idx1 = Vec::with_capacity(edge);
    let mut x_t = Vec::with_capacity(edge);
    let rw_f = rw as f64;
    let edge_f = edge as f64;
    let max_x = rw - 1;
    for x in 0..edge {
        let fx = ((x as f64 + 0.5) * rw_f / edge_f - 0.5).clamp(0.0, max_x as f64);
        let ix0 = fx.floor() as usize;
        let ix1 = (ix0 + 1).min(max_x);
        x_idx0.push((l as usize + ix0) * 3);
        x_idx1.push((l as usize + ix1) * 3);
        x_t.push((fx - ix0 as f64) as f32);
    }
    let rh_f = rh as f64;
    let max_y = rh - 1;
    pixels
        .par_chunks_exact_mut(edge * 3)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let fy = ((y as f64 + 0.5) * rh_f / edge_f - 0.5).clamp(0.0, max_y as f64);
            let iy0 = fy.floor() as usize;
            let iy1 = (iy0 + 1).min(max_y);
            let ty = (fy - iy0 as f64) as f32;
            let ity = 1.0 - ty;
            let row0 = (t as usize + iy0) * full_w * 3;
            let row1 = (t as usize + iy1) * full_w * 3;
            for x in 0..edge {
                let tx = x_t[x];
                let itx = 1.0 - tx;
                let p00 = row0 + x_idx0[x];
                let p10 = row0 + x_idx1[x];
                let p01 = row1 + x_idx0[x];
                let p11 = row1 + x_idx1[x];
                let d = x * 3;
                for c in 0..3 {
                    let top = full_rgb[p00 + c] * itx + full_rgb[p10 + c] * tx;
                    let bot = full_rgb[p01 + c] * itx + full_rgb[p11 + c] * tx;
                    dst_row[d + c] = top * ity + bot * ty;
                }
            }
        });
    SourceRgb::new(edge, edge, pixels)
}

/// Resize an RGBA8 `Frame` to `target_w x target_h` using exact separable box/area averaging
/// whenever downscaling (preventing aliasing/moire) and bilinear interpolation when upscaling.
pub(crate) fn fit_frame_to(frame: Frame, target_w: u32, target_h: u32) -> Frame {
    let w = target_w.max(1);
    let h = target_h.max(1);
    if (w, h) == (frame.width, frame.height) {
        return frame;
    }
    fit_frame_ref(&frame, w, h)
}

/// Borrow the resident full-size pixels. Only the output buffer must be owned.
pub(in crate::retouch) fn fit_frame_ref(frame: &Frame, w: u32, h: u32) -> Frame {
    debug_assert!(w > 0 && h > 0);
    let sw = frame.width as usize;
    let sh = frame.height as usize;
    let dw = w as usize;
    let dh = h as usize;
    let src = &frame.rgba;
    if dw < sw || dh < sh {
        let mut tmp = vec![0.0f32; sh * dw * 4];
        if dw < sw {
            let scale_x = sw as f64 / dw as f64;
            let mut spans: Vec<(usize, usize, f32, f32, f32)> = Vec::with_capacity(dw);
            for dx in 0..dw {
                let x0 = dx as f64 * scale_x;
                let x1 = (dx + 1) as f64 * scale_x;
                let ix0 = (x0.floor() as usize).min(sw - 1);
                let ix1 = ((x1 - 1e-9).floor().max(0.0) as usize).min(sw - 1);
                let w_first = ((ix0 + 1) as f64).min(x1) - x0;
                let w_last = if ix1 > ix0 { x1 - ix1 as f64 } else { 0.0 };
                spans.push((
                    ix0,
                    ix1,
                    w_first as f32,
                    w_last as f32,
                    (1.0 / scale_x) as f32,
                ));
            }
            tmp.par_chunks_exact_mut(dw * 4)
                .enumerate()
                .for_each(|(sy, trow)| {
                    let srow = sy * sw * 4;
                    for (dx, &(ix0, ix1, wf, wl, inv)) in spans.iter().enumerate() {
                        let mut acc = [0.0f32; 4];
                        let p0 = srow + ix0 * 4;
                        for c in 0..4 {
                            acc[c] += src[p0 + c] as f32 * wf;
                        }
                        if ix1 > ix0 {
                            for ix in (ix0 + 1)..ix1 {
                                let p = srow + ix * 4;
                                for c in 0..4 {
                                    acc[c] += src[p + c] as f32;
                                }
                            }
                            let p1 = srow + ix1 * 4;
                            for c in 0..4 {
                                acc[c] += src[p1 + c] as f32 * wl;
                            }
                        }
                        let d = dx * 4;
                        for c in 0..4 {
                            trow[d + c] = acc[c] * inv;
                        }
                    }
                });
        } else {
            let max_x = sw.saturating_sub(1);
            let mut xs = Vec::with_capacity(dw);
            for dx in 0..dw {
                let fx =
                    ((dx as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).clamp(0.0, max_x as f64);
                let ix = fx.floor() as usize;
                xs.push((ix * 4, (ix + 1).min(max_x) * 4, (fx - ix as f64) as f32));
            }
            tmp.par_chunks_exact_mut(dw * 4)
                .enumerate()
                .for_each(|(sy, trow)| {
                    let srow = sy * sw * 4;
                    for (dx, &(x0, x1, wx)) in xs.iter().enumerate() {
                        let iwx = 1.0 - wx;
                        let d = dx * 4;
                        for c in 0..4 {
                            trow[d + c] =
                                src[srow + x0 + c] as f32 * iwx + src[srow + x1 + c] as f32 * wx;
                        }
                    }
                });
        }
        let mut out = vec![0u8; dw * dh * 4];
        if dh < sh {
            let scale_y = sh as f64 / dh as f64;
            let inv_y = (1.0 / scale_y) as f32;
            out.par_chunks_exact_mut(dw * 4)
                .enumerate()
                .for_each(|(dy, drow)| {
                    let y0 = dy as f64 * scale_y;
                    let y1 = (dy + 1) as f64 * scale_y;
                    let iy0 = (y0.floor() as usize).min(sh - 1);
                    let iy1 = ((y1 - 1e-9).floor().max(0.0) as usize).min(sh - 1);
                    let wf = (((iy0 + 1) as f64).min(y1) - y0) as f32;
                    let wl = if iy1 > iy0 {
                        (y1 - iy1 as f64) as f32
                    } else {
                        0.0
                    };
                    let r0 = iy0 * dw * 4;
                    for x in 0..dw * 4 {
                        let mut v = tmp[r0 + x] * wf;
                        if iy1 > iy0 {
                            for iy in (iy0 + 1)..iy1 {
                                v += tmp[iy * dw * 4 + x];
                            }
                            v += tmp[iy1 * dw * 4 + x] * wl;
                        }
                        drow[x] = (v * inv_y).round().clamp(0.0, 255.0) as u8;
                    }
                });
        } else {
            let max_y = sh.saturating_sub(1);
            out.par_chunks_exact_mut(dw * 4)
                .enumerate()
                .for_each(|(dy, drow)| {
                    let fy =
                        ((dy as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).clamp(0.0, max_y as f64);
                    let iy = fy.floor() as usize;
                    let wy = (fy - iy as f64) as f32;
                    let iwy = 1.0 - wy;
                    let r0 = iy * dw * 4;
                    let r1 = (iy + 1).min(max_y) * dw * 4;
                    for x in 0..dw * 4 {
                        drow[x] = (tmp[r0 + x] * iwy + tmp[r1 + x] * wy)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                });
        }
        return Frame {
            width: w,
            height: h,
            rgba: out,
            gpu_ms: frame.gpu_ms,
            mip: 0,
        };
    }

    let mut out = vec![0u8; dw * dh * 4];
    let mut x0s = Vec::with_capacity(dw);
    let mut x1s = Vec::with_capacity(dw);
    let mut xws = Vec::with_capacity(dw);
    let max_x = sw.saturating_sub(1);
    for dx in 0..dw {
        let fx = ((dx as f64 + 0.5) * sw as f64 / dw as f64 - 0.5).clamp(0.0, max_x as f64);
        let ix = fx.floor() as usize;
        x0s.push(ix * 4);
        x1s.push((ix + 1).min(max_x) * 4);
        xws.push(((fx - ix as f64) * 256.0).round() as u32);
    }
    let max_y = sh.saturating_sub(1);
    out.par_chunks_exact_mut(dw * 4)
        .enumerate()
        .for_each(|(dy, dst_row)| {
            let fy = ((dy as f64 + 0.5) * sh as f64 / dh as f64 - 0.5).clamp(0.0, max_y as f64);
            let iy = fy.floor() as usize;
            let wy = ((fy - iy as f64) * 256.0).round() as u32;
            let iwy = 256 - wy;
            let row0 = iy * sw * 4;
            let row1 = (iy + 1).min(max_y) * sw * 4;
            for dx in 0..dw {
                let wx = xws[dx];
                let iwx = 256 - wx;
                let p00 = row0 + x0s[dx];
                let p10 = row0 + x1s[dx];
                let p01 = row1 + x0s[dx];
                let p11 = row1 + x1s[dx];
                let d = dx * 4;
                for c in 0..4 {
                    let top = src[p00 + c] as u32 * iwx + src[p10 + c] as u32 * wx;
                    let bot = src[p01 + c] as u32 * iwx + src[p11 + c] as u32 * wx;
                    dst_row[d + c] = ((top * iwy + bot * wy + 32768) >> 16) as u8;
                }
            }
        });
    Frame {
        width: w,
        height: h,
        rgba: out,
        gpu_ms: frame.gpu_ms,
        mip: 0,
    }
}
