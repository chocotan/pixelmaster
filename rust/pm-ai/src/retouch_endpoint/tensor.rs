use super::{SourceMask, SourceRgb};
use anyhow::{ensure, Context, Result};
use ndarray::Array4;
use rayon::prelude::*;

pub(super) fn padded_shape(source: &SourceRgb) -> Result<(usize, usize)> {
    padded_shape_multiple(source, 16)
}

pub(super) fn padded_shape_multiple(source: &SourceRgb, multiple: usize) -> Result<(usize, usize)> {
    ensure!(multiple > 0, "padding multiple must be positive");
    let h = source
        .height
        .checked_add(multiple - 1)
        .context("height padding overflow")?
        / multiple
        * multiple;
    let w = source
        .width
        .checked_add(multiple - 1)
        .context("width padding overflow")?
        / multiple
        * multiple;
    h.checked_mul(w)
        .and_then(|n| n.checked_mul(4))
        .context("padded tensor overflow")?;
    Ok((h, w))
}

fn fill_rgb_planes(source: &SourceRgb, h: usize, w: usize, item_slice: &mut [f32]) -> Result<()> {
    let plane = h * w;
    ensure!(item_slice.len() >= plane * 3, "noncontiguous NCHW allocation");
    let (r_plane, rest) = item_slice.split_at_mut(plane);
    let (g_plane, rest2) = rest.split_at_mut(plane);
    let b_plane = &mut rest2[..plane];
    let sw = source.width;
    let sh = source.height;
    let pixels = &source.pixels;
    if sh * w >= 65_536 {
        r_plane[..sh * w]
            .par_chunks_exact_mut(w)
            .zip(g_plane[..sh * w].par_chunks_exact_mut(w))
            .zip(b_plane[..sh * w].par_chunks_exact_mut(w))
            .enumerate()
            .for_each(|(y, ((rr, gr), br))| {
                let src_row = &pixels[y * sw * 3..(y + 1) * sw * 3];
                for (x, rgb) in src_row.chunks_exact(3).enumerate() {
                    rr[x] = rgb[0];
                    gr[x] = rgb[1];
                    br[x] = rgb[2];
                }
                if w > sw {
                    let (er, eg, eb) = (rr[sw - 1], gr[sw - 1], br[sw - 1]);
                    rr[sw..w].fill(er);
                    gr[sw..w].fill(eg);
                    br[sw..w].fill(eb);
                }
            });
    } else {
        for y in 0..sh {
            let src_row = &pixels[y * sw * 3..(y + 1) * sw * 3];
            let dst = y * w;
            for (x, rgb) in src_row.chunks_exact(3).enumerate() {
                r_plane[dst + x] = rgb[0];
                g_plane[dst + x] = rgb[1];
                b_plane[dst + x] = rgb[2];
            }
            if w > sw {
                let last = dst + sw - 1;
                let (er, eg, eb) = (r_plane[last], g_plane[last], b_plane[last]);
                r_plane[dst + sw..dst + w].fill(er);
                g_plane[dst + sw..dst + w].fill(eg);
                b_plane[dst + sw..dst + w].fill(eb);
            }
        }
    }
    if h > sh {
        let last_row = (sh - 1) * w;
        for y in sh..h {
            let dst = y * w;
            r_plane.copy_within(last_row..last_row + w, dst);
            g_plane.copy_within(last_row..last_row + w, dst);
            b_plane.copy_within(last_row..last_row + w, dst);
        }
    }
    Ok(())
}

pub(super) fn pack_nchw(source: &SourceRgb) -> Result<Array4<f32>> {
    let (h, w) = padded_shape(source)?;
    // Match Python mode='edge'; never resize or interpolate input pixels.
    let mut array = Array4::<f32>::zeros((1, 3, h, w));
    let slice = array.as_slice_mut().context("noncontiguous NCHW allocation")?;
    fill_rgb_planes(source, h, w, slice)?;
    Ok(array)
}

fn fill_masked_planes(
    source: &SourceRgb,
    mask: &SourceMask,
    h: usize,
    w: usize,
    item_slice: &mut [f32],
) -> Result<()> {
    mask.validate_source(source)?;
    let plane = h * w;
    ensure!(item_slice.len() >= plane * 4, "noncontiguous masked NCHW allocation");
    fill_rgb_planes(source, h, w, &mut item_slice[..plane * 3])?;
    let m_plane = &mut item_slice[plane * 3..plane * 4];
    let sw = source.width;
    let sh = source.height;
    let mask_pixels = &mask.pixels;
    // Mask padding is zero, unlike the edge-repeated RGB channels.
    if sh * w >= 262_144 {
        m_plane[..sh * w]
            .par_chunks_exact_mut(w)
            .enumerate()
            .for_each(|(y, m_row)| {
                m_row[..sw].copy_from_slice(&mask_pixels[y * sw..(y + 1) * sw]);
            });
    } else {
        for y in 0..sh {
            let dst = y * w;
            m_plane[dst..dst + sw].copy_from_slice(&mask_pixels[y * sw..(y + 1) * sw]);
        }
    }
    Ok(())
}

pub(super) fn pack_masked_nchw(source: &SourceRgb, mask: &SourceMask) -> Result<Array4<f32>> {
    pack_masked_nchw_aligned(source, mask, 16)
}

pub(super) fn pack_masked_nchw_aligned(
    source: &SourceRgb,
    mask: &SourceMask,
    multiple: usize,
) -> Result<Array4<f32>> {
    mask.validate_source(source)?;
    let (h, w) = padded_shape_multiple(source, multiple)?;
    let mut array = Array4::<f32>::zeros((1, 4, h, w));
    let slice = array.as_slice_mut().context("noncontiguous NCHW allocation")?;
    fill_masked_planes(source, mask, h, w, slice)?;
    Ok(array)
}

#[inline]
fn bilinear_coord(dst_idx: usize, src_len: usize, dst_len: usize) -> (usize, usize, f32) {
    let coord = ((dst_idx as f32 + 0.5) * (src_len as f32) / (dst_len as f32) - 0.5)
        .clamp(0.0, (src_len - 1) as f32);
    let i0 = coord.floor() as usize;
    let i1 = (i0 + 1).min(src_len - 1);
    (i0, i1, coord - i0 as f32)
}

fn fill_resized_rgb_planes(
    source: &SourceRgb,
    target_h: usize,
    target_w: usize,
    signed_rgb: bool,
    item_slice: &mut [f32],
) -> Result<()> {
    let plane = target_h
        .checked_mul(target_w)
        .context("resized tensor shape overflow")?;
    ensure!(
        item_slice.len() >= plane * 3,
        "noncontiguous resized NCHW allocation"
    );
    let (r_plane, rest) = item_slice.split_at_mut(plane);
    let (g_plane, rest2) = rest.split_at_mut(plane);
    let b_plane = &mut rest2[..plane];
    let sw = source.width;
    let sh = source.height;
    let pixels = &source.pixels;
    let map_val = |v: f32| if signed_rgb { v * 2.0 - 1.0 } else { v };

    if sw == target_w && sh == target_h {
        let fill_row = |(y, ((rr, gr), br)): (usize, ((&mut [f32], &mut [f32]), &mut [f32]))| {
            let src_row = &pixels[y * sw * 3..(y + 1) * sw * 3];
            for (x, rgb) in src_row.chunks_exact(3).enumerate() {
                rr[x] = map_val(rgb[0]);
                gr[x] = map_val(rgb[1]);
                br[x] = map_val(rgb[2]);
            }
        };
        if plane >= 65_536 {
            r_plane
                .par_chunks_exact_mut(target_w)
                .zip(g_plane.par_chunks_exact_mut(target_w))
                .zip(b_plane.par_chunks_exact_mut(target_w))
                .enumerate()
                .for_each(fill_row);
        } else {
            r_plane
                .chunks_exact_mut(target_w)
                .zip(g_plane.chunks_exact_mut(target_w))
                .zip(b_plane.chunks_exact_mut(target_w))
                .enumerate()
                .for_each(fill_row);
        }
        return Ok(());
    }

    let x_map: Vec<(usize, usize, f32)> = (0..target_w)
        .map(|x| bilinear_coord(x, sw, target_w))
        .collect();
    let fill_row = |(y, ((rr, gr), br)): (usize, ((&mut [f32], &mut [f32]), &mut [f32]))| {
        let (y0, y1, fy) = bilinear_coord(y, sh, target_h);
        let row0 = &pixels[y0 * sw * 3..(y0 + 1) * sw * 3];
        let row1 = &pixels[y1 * sw * 3..(y1 + 1) * sw * 3];
        let wy0 = 1.0 - fy;
        for (x, &(x0, x1, fx)) in x_map.iter().enumerate() {
            let wx0 = 1.0 - fx;
            let w00 = wx0 * wy0;
            let w10 = fx * wy0;
            let w01 = wx0 * fy;
            let w11 = fx * fy;
            let p0 = x0 * 3;
            let p1 = x1 * 3;
            let r = row0[p0] * w00 + row0[p1] * w10 + row1[p0] * w01 + row1[p1] * w11;
            let g = row0[p0 + 1] * w00
                + row0[p1 + 1] * w10
                + row1[p0 + 1] * w01
                + row1[p1 + 1] * w11;
            let b = row0[p0 + 2] * w00
                + row0[p1 + 2] * w10
                + row1[p0 + 2] * w01
                + row1[p1 + 2] * w11;
            rr[x] = map_val(r);
            gr[x] = map_val(g);
            br[x] = map_val(b);
        }
    };
    if plane >= 65_536 {
        r_plane
            .par_chunks_exact_mut(target_w)
            .zip(g_plane.par_chunks_exact_mut(target_w))
            .zip(b_plane.par_chunks_exact_mut(target_w))
            .enumerate()
            .for_each(fill_row);
    } else {
        r_plane
            .chunks_exact_mut(target_w)
            .zip(g_plane.chunks_exact_mut(target_w))
            .zip(b_plane.chunks_exact_mut(target_w))
            .enumerate()
            .for_each(fill_row);
    }
    Ok(())
}

fn fill_resized_mask_plane(
    mask: &SourceMask,
    target_h: usize,
    target_w: usize,
    m_plane: &mut [f32],
) -> Result<()> {
    let plane = target_h
        .checked_mul(target_w)
        .context("resized mask shape overflow")?;
    ensure!(m_plane.len() == plane, "resized mask plane length mismatch");
    let sw = mask.width;
    let sh = mask.height;
    let pixels = &mask.pixels;
    if sw == target_w && sh == target_h {
        m_plane.copy_from_slice(pixels);
        return Ok(());
    }
    let x_map: Vec<(usize, usize, f32)> = (0..target_w)
        .map(|x| bilinear_coord(x, sw, target_w))
        .collect();
    let fill_row = |(y, out_row): (usize, &mut [f32])| {
        let (y0, y1, fy) = bilinear_coord(y, sh, target_h);
        let row0 = &pixels[y0 * sw..(y0 + 1) * sw];
        let row1 = &pixels[y1 * sw..(y1 + 1) * sw];
        let wy0 = 1.0 - fy;
        for (x, &(x0, x1, fx)) in x_map.iter().enumerate() {
            let wx0 = 1.0 - fx;
            let v = row0[x0] * (wx0 * wy0)
                + row0[x1] * (fx * wy0)
                + row1[x0] * (wx0 * fy)
                + row1[x1] * (fx * fy);
            out_row[x] = v.clamp(0.0, 1.0);
        }
    };
    if plane >= 65_536 {
        m_plane
            .par_chunks_exact_mut(target_w)
            .enumerate()
            .for_each(fill_row);
    } else {
        m_plane
            .chunks_exact_mut(target_w)
            .enumerate()
            .for_each(fill_row);
    }
    Ok(())
}

pub(super) fn pack_resized_rgb_nchw(
    source: &SourceRgb,
    target_h: usize,
    target_w: usize,
    signed_rgb: bool,
) -> Result<Array4<f32>> {
    let mut array = Array4::<f32>::zeros((1, 3, target_h, target_w));
    let slice = array
        .as_slice_mut()
        .context("noncontiguous resized RGB NCHW allocation")?;
    fill_resized_rgb_planes(source, target_h, target_w, signed_rgb, slice)?;
    Ok(array)
}

pub(super) fn pack_resized_mask_nchw(
    mask: &SourceMask,
    target_h: usize,
    target_w: usize,
) -> Result<Array4<f32>> {
    let mut array = Array4::<f32>::zeros((1, 1, target_h, target_w));
    let slice = array
        .as_slice_mut()
        .context("noncontiguous resized mask NCHW allocation")?;
    fill_resized_mask_plane(mask, target_h, target_w, slice)?;
    Ok(array)
}

pub(super) fn pack_resized_masked_nchw(
    source: &SourceRgb,
    mask: &SourceMask,
    target_h: usize,
    target_w: usize,
    signed_rgb: bool,
) -> Result<Array4<f32>> {
    mask.validate_source(source)?;
    let plane = target_h
        .checked_mul(target_w)
        .context("resized masked tensor shape overflow")?;
    let mut array = Array4::<f32>::zeros((1, 4, target_h, target_w));
    let slice = array
        .as_slice_mut()
        .context("noncontiguous resized masked NCHW allocation")?;
    fill_resized_rgb_planes(source, target_h, target_w, signed_rgb, &mut slice[..plane * 3])?;
    fill_resized_mask_plane(mask, target_h, target_w, &mut slice[plane * 3..plane * 4])?;
    Ok(array)
}

pub(super) fn pack_masked_batch_nchw(
    items: &[(&SourceRgb, &SourceMask, Option<&SourceMask>)],
    channels: usize,
    h: usize,
    w: usize,
) -> Result<Array4<f32>> {
    let batch = items.len();
    let item_len = channels * h * w;
    let mut array = Array4::<f32>::zeros((batch, channels, h, w));
    let slice = array.as_slice_mut().context("noncontiguous batched NCHW allocation")?;
    for (idx, (source, mask, _)) in items.iter().enumerate() {
        let item_slice = &mut slice[idx * item_len..(idx + 1) * item_len];
        if channels == 4 {
            fill_masked_planes(source, mask, h, w, item_slice)?;
        } else {
            fill_rgb_planes(source, h, w, item_slice)?;
        }
    }
    Ok(array)
}

pub(super) fn verify_and_unpack_item(
    source: &SourceRgb,
    mask_plane: Option<&[f32]>,
    h: usize,
    w: usize,
    data: &[f32],
) -> Result<Vec<f32>> {
    if let Some(m_plane) = mask_plane {
        // Check the exported exact-zero bypass before clipping/protection can hide a violation.
        let plane = h * w;
        if plane >= 65_536 {
            (0..h).into_par_iter().try_for_each(|y| -> Result<()> {
                let sy = y.min(source.height - 1);
                for x in 0..w {
                    if m_plane[y * w + x] == 0.0 {
                        let base = (sy * source.width + x.min(source.width - 1)) * 3;
                        for c in 0..3 {
                            ensure!(
                                data[c * plane + y * w + x] == source.pixels[base + c],
                                "masked retouch changed zero-mask RGB before clipping"
                            );
                        }
                    }
                }
                Ok(())
            })?;
        } else {
            for y in 0..h {
                let sy = y.min(source.height - 1);
                for x in 0..w {
                    if m_plane[y * w + x] == 0.0 {
                        let base = (sy * source.width + x.min(source.width - 1)) * 3;
                        for c in 0..3 {
                            ensure!(
                                data[c * plane + y * w + x] == source.pixels[base + c],
                                "masked retouch changed zero-mask RGB before clipping"
                            );
                        }
                    }
                }
            }
        }
    }
    unpack_endpoint(source, h, w, data)
}

pub(super) fn unpack_endpoint(source: &SourceRgb, h: usize, w: usize, data: &[f32]) -> Result<Vec<f32>> {
    let plane = h.checked_mul(w).context("endpoint shape overflow")?;
    ensure!(data.len() == plane.checked_mul(3).context("endpoint length overflow")?, "retouch output length mismatch");
    let all_finite = if data.len() >= 65_536 {
        data.par_iter().all(|x| x.is_finite())
    } else {
        data.iter().all(|x| x.is_finite())
    };
    ensure!(all_finite, "nonfinite padded retouch output");
    let (r_plane, rest) = data.split_at(plane);
    let (g_plane, b_plane) = rest.split_at(plane);
    let sw = source.width;
    let mut pixels = vec![0.0f32; source.pixels.len()];
    if plane >= 65_536 {
        pixels
            .par_chunks_exact_mut(sw * 3)
            .enumerate()
            .for_each(|(y, dst_row)| {
                let src = y * w;
                for (x, out) in dst_row.chunks_exact_mut(3).enumerate() {
                    out[0] = r_plane[src + x];
                    out[1] = g_plane[src + x];
                    out[2] = b_plane[src + x];
                }
            });
    } else {
        for y in 0..source.height {
            let src = y * w;
            let dst_row = &mut pixels[y * sw * 3..(y + 1) * sw * 3];
            for (x, out) in dst_row.chunks_exact_mut(3).enumerate() {
                out[0] = r_plane[src + x];
                out[1] = g_plane[src + x];
                out[2] = b_plane[src + x];
            }
        }
    }
    Ok(pixels)
}

fn ensure_all_finite(data: &[f32], label: &str) -> Result<()> {
    let ok = if data.len() >= 65_536 {
        data.par_iter().all(|x| x.is_finite())
    } else {
        data.iter().all(|x| x.is_finite())
    };
    ensure!(ok, "nonfinite {label}");
    Ok(())
}

/// Bilinearly resample a planar `[3, src_h, src_w]` delta buffer onto `source` and add with
/// exact zero-mask bypass (`mask == 0.0 -> source` unchanged).
fn apply_resized_planar_delta(
    source: &SourceRgb,
    mask: &SourceMask,
    delta_planar: &[f32],
    src_h: usize,
    src_w: usize,
) -> Vec<f32> {
    let sw = source.width;
    let sh = source.height;
    let src_plane = src_h * src_w;
    let (dr, rest) = delta_planar.split_at(src_plane);
    let (dg, db) = rest.split_at(src_plane);
    let x_map: Vec<(usize, usize, f32)> = (0..sw)
        .map(|x| bilinear_coord(x, src_w, sw))
        .collect();
    let mut pixels = vec![0.0f32; source.pixels.len()];
    let apply_row = |(y, out_row): (usize, &mut [f32])| {
        let (y0, y1, fy) = bilinear_coord(y, src_h, sh);
        let wy0 = 1.0 - fy;
        let r0 = y0 * src_w;
        let r1 = y1 * src_w;
        let src_row = &source.pixels[y * sw * 3..(y + 1) * sw * 3];
        let m_row = &mask.pixels[y * sw..(y + 1) * sw];
        for (x, &(x0, x1, fx)) in x_map.iter().enumerate() {
            let p3 = x * 3;
            if m_row[x] <= 0.0 {
                out_row[p3..p3 + 3].copy_from_slice(&src_row[p3..p3 + 3]);
                continue;
            }
            let wx0 = 1.0 - fx;
            let w00 = wx0 * wy0;
            let w10 = fx * wy0;
            let w01 = wx0 * fy;
            let w11 = fx * fy;
            let (i00, i10, i01, i11) = (r0 + x0, r0 + x1, r1 + x0, r1 + x1);
            let d0 = dr[i00] * w00 + dr[i10] * w10 + dr[i01] * w01 + dr[i11] * w11;
            let d1 = dg[i00] * w00 + dg[i10] * w10 + dg[i01] * w01 + dg[i11] * w11;
            let d2 = db[i00] * w00 + db[i10] * w10 + db[i01] * w01 + db[i11] * w11;
            out_row[p3] = (src_row[p3] + d0).clamp(0.0, 1.0);
            out_row[p3 + 1] = (src_row[p3 + 1] + d1).clamp(0.0, 1.0);
            out_row[p3 + 2] = (src_row[p3 + 2] + d2).clamp(0.0, 1.0);
        }
    };
    if sw * sh >= 16_384 {
        pixels
            .par_chunks_exact_mut(sw * 3)
            .enumerate()
            .for_each(apply_row);
    } else {
        pixels
            .chunks_exact_mut(sw * 3)
            .enumerate()
            .for_each(apply_row);
    }
    pixels
}

/// Decode 4-channel replacement + tanh-alpha output (`[1,4,H,W]`):
/// - `rep_01 = ((out[0..3] + 1) * 0.5).clamp(0, 1)`
/// - `alpha_01 = ((out[3] + 1) * 0.5).clamp(0, 1) * mask`
/// - `rgb_out = clamp(src * (1 - alpha_01) + rep_01 * alpha_01, 0, 1)`
pub(super) fn decode_rgba_tanh_replace(
    source: &SourceRgb,
    mask: &SourceMask,
    input_tensor: &[f32],
    h: usize,
    w: usize,
    data: &[f32],
) -> Result<Vec<f32>> {
    let plane = h.checked_mul(w).context("4ch output shape overflow")?;
    ensure!(
        data.len() == plane.checked_mul(4).context("4ch output length overflow")?,
        "4ch retouch output length mismatch"
    );
    ensure!(
        input_tensor.len() == plane * 4,
        "4ch input snapshot length mismatch"
    );
    ensure_all_finite(data, "4ch tanh-replace retouch output")?;

    let (r_out, rest) = data.split_at(plane);
    let (g_out, rest2) = rest.split_at(plane);
    let (b_out, a_out) = rest2.split_at(plane);

    if source.width == w && source.height == h {
        let mut pixels = vec![0.0f32; source.pixels.len()];
        let apply_row = |(y, out_row): (usize, &mut [f32])| {
            let row = y * w;
            let src_row = &source.pixels[row * 3..(row + w) * 3];
            let m_row = &mask.pixels[row..row + w];
            for x in 0..w {
                let p3 = x * 3;
                let m = m_row[x].clamp(0.0, 1.0);
                if m <= 0.0 {
                    out_row[p3..p3 + 3].copy_from_slice(&src_row[p3..p3 + 3]);
                    continue;
                }
                let i = row + x;
                let alp = ((a_out[i] + 1.0) * 0.5).clamp(0.0, 1.0) * m;
                let rr = ((r_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
                let gg = ((g_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
                let bb = ((b_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
                out_row[p3] = (src_row[p3] + (rr - src_row[p3]) * alp).clamp(0.0, 1.0);
                out_row[p3 + 1] = (src_row[p3 + 1] + (gg - src_row[p3 + 1]) * alp).clamp(0.0, 1.0);
                out_row[p3 + 2] = (src_row[p3 + 2] + (bb - src_row[p3 + 2]) * alp).clamp(0.0, 1.0);
            }
        };
        if plane >= 65_536 {
            pixels
                .par_chunks_exact_mut(w * 3)
                .enumerate()
                .for_each(apply_row);
        } else {
            pixels
                .chunks_exact_mut(w * 3)
                .enumerate()
                .for_each(apply_row);
        }
        return Ok(pixels);
    }

    let (r_in, in_rest) = input_tensor.split_at(plane);
    let (g_in, in_rest2) = in_rest.split_at(plane);
    let (b_in, m_in) = in_rest2.split_at(plane);
    let mut delta_planar = vec![0.0f32; plane * 3];
    let (dr, drest) = delta_planar.split_at_mut(plane);
    let (dg, db) = drest.split_at_mut(plane);
    for i in 0..plane {
        let m = m_in[i].clamp(0.0, 1.0);
        if m <= 0.0 {
            continue;
        }
        let alp = ((a_out[i] + 1.0) * 0.5).clamp(0.0, 1.0) * m;
        let sr = ((r_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let sg = ((g_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let sb = ((b_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let rr = ((r_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let gg = ((g_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let bb = ((b_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        dr[i] = (rr - sr) * alp;
        dg[i] = (gg - sg) * alp;
        db[i] = (bb - sb) * alp;
    }
    Ok(apply_resized_planar_delta(source, mask, &delta_planar, h, w))
}

/// Decode 4-channel residual-delta + sigmoid-alpha output (`[1,4,H,W]`):
/// - `w_eff = (out[3] * 1.2).clamp(0, 1) * mask`
/// - `delta_01 = (out[0..3].clamp(-1, 1) * 0.5) * w_eff` (`127.5 / 255.0 == 0.5`)
/// - `rgb_out = clamp(src + delta_01, 0, 1)`
pub(super) fn decode_rgba_residual_delta(
    source: &SourceRgb,
    mask: &SourceMask,
    mask_plane: &[f32],
    h: usize,
    w: usize,
    data: &[f32],
) -> Result<Vec<f32>> {
    let plane = h.checked_mul(w).context("4ch residual output shape overflow")?;
    ensure!(
        data.len() == plane.checked_mul(4).context("4ch residual output length overflow")?,
        "4ch residual retouch output length mismatch"
    );
    ensure!(mask_plane.len() == plane, "4ch residual mask length mismatch");
    ensure_all_finite(data, "4ch residual retouch output")?;

    let (r_out, rest) = data.split_at(plane);
    let (g_out, rest2) = rest.split_at(plane);
    let (b_out, a_out) = rest2.split_at(plane);

    if source.width == w && source.height == h {
        let mut pixels = vec![0.0f32; source.pixels.len()];
        let apply_row = |(y, out_row): (usize, &mut [f32])| {
            let row = y * w;
            let src_row = &source.pixels[row * 3..(row + w) * 3];
            let m_row = &mask.pixels[row..row + w];
            for x in 0..w {
                let p3 = x * 3;
                let m = m_row[x].clamp(0.0, 1.0);
                if m <= 0.0 {
                    out_row[p3..p3 + 3].copy_from_slice(&src_row[p3..p3 + 3]);
                    continue;
                }
                let i = row + x;
                let w_eff = (a_out[i] * 1.2).clamp(0.0, 1.0) * m;
                let scale = 0.5 * w_eff;
                out_row[p3] = (src_row[p3] + r_out[i].clamp(-1.0, 1.0) * scale).clamp(0.0, 1.0);
                out_row[p3 + 1] =
                    (src_row[p3 + 1] + g_out[i].clamp(-1.0, 1.0) * scale).clamp(0.0, 1.0);
                out_row[p3 + 2] =
                    (src_row[p3 + 2] + b_out[i].clamp(-1.0, 1.0) * scale).clamp(0.0, 1.0);
            }
        };
        if plane >= 65_536 {
            pixels
                .par_chunks_exact_mut(w * 3)
                .enumerate()
                .for_each(apply_row);
        } else {
            pixels
                .chunks_exact_mut(w * 3)
                .enumerate()
                .for_each(apply_row);
        }
        return Ok(pixels);
    }

    let mut delta_planar = vec![0.0f32; plane * 3];
    let (dr, drest) = delta_planar.split_at_mut(plane);
    let (dg, db) = drest.split_at_mut(plane);
    for i in 0..plane {
        let m = mask_plane[i].clamp(0.0, 1.0);
        if m <= 0.0 {
            continue;
        }
        let scale = 0.5 * (a_out[i] * 1.2).clamp(0.0, 1.0) * m;
        dr[i] = r_out[i].clamp(-1.0, 1.0) * scale;
        dg[i] = g_out[i].clamp(-1.0, 1.0) * scale;
        db[i] = b_out[i].clamp(-1.0, 1.0) * scale;
    }
    Ok(apply_resized_planar_delta(source, mask, &delta_planar, h, w))
}

#[inline]
fn reflect_idx(i: isize, len: usize) -> usize {
    if len <= 1 {
        0
    } else if i < 0 {
        (-i) as usize
    } else if i >= len as isize {
        (2 * len as isize - 2 - i) as usize
    } else {
        i as usize
    }
}

/// Decode dual-head `(alpha [1,1,H,W], pred_rgb [1,3,H,W])` body neutral-gray output:
/// - `w = avg_pool2d_3x3_reflect((alpha.clamp(0,1) * mask)).clamp(0, 1).min(mask)`
/// - `pred_01 = ((pred_rgb + 1) * 0.5).clamp(0, 1)`
/// - `rgb_out = clamp(src + (pred_01 - src) * w, 0, 1)`
pub(super) fn decode_dual_alpha_pred_rgb(
    source: &SourceRgb,
    mask: &SourceMask,
    input_tensor: &[f32],
    h: usize,
    w: usize,
    alpha: &[f32],
    pred_rgb: &[f32],
) -> Result<Vec<f32>> {
    let plane = h.checked_mul(w).context("dual-head output shape overflow")?;
    ensure!(
        alpha.len() == plane && pred_rgb.len() == plane.checked_mul(3).context("dual-head rgb overflow")?,
        "dual-head retouch output length mismatch"
    );
    ensure!(
        input_tensor.len() == plane * 4,
        "dual-head input snapshot length mismatch"
    );
    ensure_all_finite(alpha, "dual-head alpha output")?;
    ensure_all_finite(pred_rgb, "dual-head pred_rgb output")?;

    let m_in = &input_tensor[3 * plane..4 * plane];
    let am: Vec<f32> = alpha
        .iter()
        .zip(m_in)
        .map(|(&a, &m)| a.clamp(0.0, 1.0) * m.clamp(0.0, 1.0))
        .collect();
    let mut w_eff = vec![0.0f32; plane];
    let smooth_row = |(y, out_row): (usize, &mut [f32])| {
        let ym1 = reflect_idx(y as isize - 1, h) * w;
        let y0 = y * w;
        let yp1 = reflect_idx(y as isize + 1, h) * w;
        for (x, dst) in out_row.iter_mut().enumerate() {
            let m = m_in[y0 + x].clamp(0.0, 1.0);
            if m <= 0.0 {
                *dst = 0.0;
                continue;
            }
            let xm1 = reflect_idx(x as isize - 1, w);
            let xp1 = reflect_idx(x as isize + 1, w);
            let avg = (am[ym1 + xm1]
                + am[ym1 + x]
                + am[ym1 + xp1]
                + am[y0 + xm1]
                + am[y0 + x]
                + am[y0 + xp1]
                + am[yp1 + xm1]
                + am[yp1 + x]
                + am[yp1 + xp1])
                * (1.0 / 9.0);
            *dst = avg.clamp(0.0, 1.0).min(m);
        }
    };
    if plane >= 65_536 {
        w_eff.par_chunks_exact_mut(w).enumerate().for_each(smooth_row);
    } else {
        w_eff.chunks_exact_mut(w).enumerate().for_each(smooth_row);
    }

    let (r_out, rest) = pred_rgb.split_at(plane);
    let (g_out, b_out) = rest.split_at(plane);

    if source.width == w && source.height == h {
        let mut pixels = vec![0.0f32; source.pixels.len()];
        let apply_row = |(y, out_row): (usize, &mut [f32])| {
            let row = y * w;
            let src_row = &source.pixels[row * 3..(row + w) * 3];
            let m_row = &mask.pixels[row..row + w];
            for x in 0..w {
                let p3 = x * 3;
                let i = row + x;
                let wt = w_eff[i];
                if m_row[x] <= 0.0 || wt <= 0.0 {
                    out_row[p3..p3 + 3].copy_from_slice(&src_row[p3..p3 + 3]);
                    continue;
                }
                let pr = ((r_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
                let pg = ((g_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
                let pb = ((b_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
                out_row[p3] = (src_row[p3] + (pr - src_row[p3]) * wt).clamp(0.0, 1.0);
                out_row[p3 + 1] = (src_row[p3 + 1] + (pg - src_row[p3 + 1]) * wt).clamp(0.0, 1.0);
                out_row[p3 + 2] = (src_row[p3 + 2] + (pb - src_row[p3 + 2]) * wt).clamp(0.0, 1.0);
            }
        };
        if plane >= 65_536 {
            pixels.par_chunks_exact_mut(w * 3).enumerate().for_each(apply_row);
        } else {
            pixels.chunks_exact_mut(w * 3).enumerate().for_each(apply_row);
        }
        return Ok(pixels);
    }

    let (r_in, in_rest) = input_tensor.split_at(plane);
    let (g_in, in_rest2) = in_rest.split_at(plane);
    let b_in = &in_rest2[..plane];
    let mut delta_planar = vec![0.0f32; plane * 3];
    let (dr, drest) = delta_planar.split_at_mut(plane);
    let (dg, db) = drest.split_at_mut(plane);
    for i in 0..plane {
        let wt = w_eff[i];
        if wt <= 0.0 {
            continue;
        }
        let sr = ((r_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let sg = ((g_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let sb = ((b_in[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let pr = ((r_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let pg = ((g_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        let pb = ((b_out[i] + 1.0) * 0.5).clamp(0.0, 1.0);
        dr[i] = (pr - sr) * wt;
        dg[i] = (pg - sg) * wt;
        db[i] = (pb - sb) * wt;
    }
    Ok(apply_resized_planar_delta(source, mask, &delta_planar, h, w))
}

/// Decode 4-input reference-conditioned body skin unify `(affine9 [1,9,H,W], alpha_raw [1,1,H,W])`:
/// - `alpha = ((alpha_raw + 1) * 0.5).clamp(0, 1)`
/// - `out = clamp(src + alpha * (A @ src), 0, 1)` with exact zero-mask bypass (`mask <= 0 -> src`).
pub(super) fn decode_body_skin_unify_affine9(
    source: &SourceRgb,
    mask: &SourceMask,
    out_h: usize,
    out_w: usize,
    affine9: &[f32],
    alpha_raw: &[f32],
) -> Result<Vec<f32>> {
    let plane = out_h.checked_mul(out_w).context("body skin unify head shape overflow")?;
    ensure!(
        alpha_raw.len() == plane && affine9.len() == plane.checked_mul(9).context("affine9 overflow")?,
        "body skin unify output length mismatch"
    );
    ensure_all_finite(affine9, "body skin unify affine9 output")?;
    ensure_all_finite(alpha_raw, "body skin unify alpha_raw output")?;

    let alpha_01: Vec<f32> = alpha_raw
        .iter()
        .map(|&v| ((v + 1.0) * 0.5).clamp(0.0, 1.0))
        .collect();
    let sw = source.width;
    let sh = source.height;
    let mut pixels = vec![0.0f32; source.pixels.len()];

    if sw == out_w && sh == out_h {
        let apply_row = |(y, out_row): (usize, &mut [f32])| {
            let row = y * sw;
            let src_row = &source.pixels[row * 3..(row + sw) * 3];
            let m_row = &mask.pixels[row..row + sw];
            for x in 0..sw {
                let p3 = x * 3;
                let i = row + x;
                let alp = alpha_01[i];
                let (sr, sg, sb) = (src_row[p3], src_row[p3 + 1], src_row[p3 + 2]);
                if m_row[x] <= 0.0 || alp <= 0.0 {
                    out_row[p3] = sr;
                    out_row[p3 + 1] = sg;
                    out_row[p3 + 2] = sb;
                    continue;
                }
                let d0 = (affine9[i] * sr + affine9[plane + i] * sg + affine9[2 * plane + i] * sb) * alp;
                let d1 = (affine9[3 * plane + i] * sr + affine9[4 * plane + i] * sg + affine9[5 * plane + i] * sb) * alp;
                let d2 = (affine9[6 * plane + i] * sr + affine9[7 * plane + i] * sg + affine9[8 * plane + i] * sb) * alp;
                out_row[p3] = (sr + d0).clamp(0.0, 1.0);
                out_row[p3 + 1] = (sg + d1).clamp(0.0, 1.0);
                out_row[p3 + 2] = (sb + d2).clamp(0.0, 1.0);
            }
        };
        if plane >= 65_536 {
            pixels.par_chunks_exact_mut(sw * 3).enumerate().for_each(apply_row);
        } else {
            pixels.chunks_exact_mut(sw * 3).enumerate().for_each(apply_row);
        }
        return Ok(pixels);
    }

    let x_map: Vec<(usize, usize, f32)> = (0..sw)
        .map(|x| bilinear_coord(x, out_w, sw))
        .collect();
    let apply_row = |(y, out_row): (usize, &mut [f32])| {
        let (y0, y1, fy) = bilinear_coord(y, out_h, sh);
        let wy0 = 1.0 - fy;
        let r0 = y0 * out_w;
        let r1 = y1 * out_w;
        let src_row = &source.pixels[y * sw * 3..(y + 1) * sw * 3];
        let m_row = &mask.pixels[y * sw..(y + 1) * sw];
        for (x, &(x0, x1, fx)) in x_map.iter().enumerate() {
            let p3 = x * 3;
            let (sr, sg, sb) = (src_row[p3], src_row[p3 + 1], src_row[p3 + 2]);
            if m_row[x] <= 0.0 {
                out_row[p3] = sr;
                out_row[p3 + 1] = sg;
                out_row[p3 + 2] = sb;
                continue;
            }
            let wx0 = 1.0 - fx;
            let w00 = wx0 * wy0;
            let w10 = fx * wy0;
            let w01 = wx0 * fy;
            let w11 = fx * fy;
            let (i00, i10, i01, i11) = (r0 + x0, r0 + x1, r1 + x0, r1 + x1);
            let sample = |ch_plane: &[f32]| -> f32 {
                ch_plane[i00] * w00 + ch_plane[i10] * w10 + ch_plane[i01] * w01 + ch_plane[i11] * w11
            };
            let alp = sample(&alpha_01);
            if alp <= 0.0 {
                out_row[p3] = sr;
                out_row[p3 + 1] = sg;
                out_row[p3 + 2] = sb;
                continue;
            }
            let a00 = sample(&affine9[..plane]);
            let a01 = sample(&affine9[plane..2 * plane]);
            let a02 = sample(&affine9[2 * plane..3 * plane]);
            let a10 = sample(&affine9[3 * plane..4 * plane]);
            let a11 = sample(&affine9[4 * plane..5 * plane]);
            let a12 = sample(&affine9[5 * plane..6 * plane]);
            let a20 = sample(&affine9[6 * plane..7 * plane]);
            let a21 = sample(&affine9[7 * plane..8 * plane]);
            let a22 = sample(&affine9[8 * plane..9 * plane]);
            let d0 = (a00 * sr + a01 * sg + a02 * sb) * alp;
            let d1 = (a10 * sr + a11 * sg + a12 * sb) * alp;
            let d2 = (a20 * sr + a21 * sg + a22 * sb) * alp;
            out_row[p3] = (sr + d0).clamp(0.0, 1.0);
            out_row[p3 + 1] = (sg + d1).clamp(0.0, 1.0);
            out_row[p3 + 2] = (sb + d2).clamp(0.0, 1.0);
        }
    };
    if sw * sh >= 16_384 {
        pixels.par_chunks_exact_mut(sw * 3).enumerate().for_each(apply_row);
    } else {
        pixels.chunks_exact_mut(sw * 3).enumerate().for_each(apply_row);
    }
    Ok(pixels)
}

/// Continuous-value & continuous-slope highlight roll-off at `knee = max(src_255, 240.0)`.
#[inline]
fn apply_highlight_shoulder_01(src01: f32, delta01: f32) -> f32 {
    let src255 = src01 * 255.0;
    let knee = src255.max(240.0);
    let h = 255.0 - knee;
    let raw = src255 + 255.0 * delta01;
    let out255 = if raw > knee {
        let r = (raw - knee).max(0.0);
        knee + h * r / (h + r).max(1e-8)
    } else {
        raw
    };
    (out255 / 255.0).clamp(0.0, 1.0)
}

/// Decode 3-head residual affine transform (`alpha_raw [1,1,H,W]`, `B [1,3,H,W]`, `A [1,9,H,W]`)
/// upsampled bilinearly to full `source` resolution:
/// - `alpha = ((alpha_raw + 1) * 0.5).clamp(0, 1)`
/// - `delta = alpha * (A @ rgb + B)`
/// - `rgb_out = highlight_shoulder(rgb, delta)`
pub(super) fn decode_affine_3head(
    source: &SourceRgb,
    out_h: usize,
    out_w: usize,
    alpha_raw: &[f32],
    bias: &[f32],
    matrix: &[f32],
) -> Result<Vec<f32>> {
    let plane = out_h.checked_mul(out_w).context("affine head shape overflow")?;
    ensure!(
        alpha_raw.len() == plane && bias.len() == plane * 3 && matrix.len() == plane * 9,
        "affine 3-head output length mismatch"
    );
    ensure_all_finite(alpha_raw, "affine alpha_raw output")?;
    ensure_all_finite(bias, "affine B output")?;
    ensure_all_finite(matrix, "affine A output")?;

    let alpha_01: Vec<f32> = alpha_raw
        .iter()
        .map(|&v| ((v + 1.0) * 0.5).clamp(0.0, 1.0))
        .collect();
    let sw = source.width;
    let sh = source.height;
    let x_map: Vec<(usize, usize, f32)> = (0..sw)
        .map(|x| bilinear_coord(x, out_w, sw))
        .collect();
    let mut pixels = vec![0.0f32; source.pixels.len()];

    let apply_row = |(y, out_row): (usize, &mut [f32])| {
        let (y0, y1, fy) = bilinear_coord(y, out_h, sh);
        let wy0 = 1.0 - fy;
        let r0 = y0 * out_w;
        let r1 = y1 * out_w;
        let src_row = &source.pixels[y * sw * 3..(y + 1) * sw * 3];
        for (x, &(x0, x1, fx)) in x_map.iter().enumerate() {
            let wx0 = 1.0 - fx;
            let w00 = wx0 * wy0;
            let w10 = fx * wy0;
            let w01 = wx0 * fy;
            let w11 = fx * fy;
            let (i00, i10, i01, i11) = (r0 + x0, r0 + x1, r1 + x0, r1 + x1);
            let sample = |ch_plane: &[f32]| -> f32 {
                ch_plane[i00] * w00
                    + ch_plane[i10] * w10
                    + ch_plane[i01] * w01
                    + ch_plane[i11] * w11
            };
            let alp = sample(&alpha_01);
            let p3 = x * 3;
            let (sr, sg, sb) = (src_row[p3], src_row[p3 + 1], src_row[p3 + 2]);
            if alp <= 0.0 {
                out_row[p3] = sr;
                out_row[p3 + 1] = sg;
                out_row[p3 + 2] = sb;
                continue;
            }
            let b0 = sample(&bias[..plane]);
            let b1 = sample(&bias[plane..2 * plane]);
            let b2 = sample(&bias[2 * plane..3 * plane]);
            let a00 = sample(&matrix[..plane]);
            let a01 = sample(&matrix[plane..2 * plane]);
            let a02 = sample(&matrix[2 * plane..3 * plane]);
            let a10 = sample(&matrix[3 * plane..4 * plane]);
            let a11 = sample(&matrix[4 * plane..5 * plane]);
            let a12 = sample(&matrix[5 * plane..6 * plane]);
            let a20 = sample(&matrix[6 * plane..7 * plane]);
            let a21 = sample(&matrix[7 * plane..8 * plane]);
            let a22 = sample(&matrix[8 * plane..9 * plane]);
            let d0 = (a00 * sr + a01 * sg + a02 * sb + b0) * alp;
            let d1 = (a10 * sr + a11 * sg + a12 * sb + b1) * alp;
            let d2 = (a20 * sr + a21 * sg + a22 * sb + b2) * alp;
            out_row[p3] = apply_highlight_shoulder_01(sr, d0);
            out_row[p3 + 1] = apply_highlight_shoulder_01(sg, d1);
            out_row[p3 + 2] = apply_highlight_shoulder_01(sb, d2);
        }
    };
    if sw * sh >= 16_384 {
        pixels
            .par_chunks_exact_mut(sw * 3)
            .enumerate()
            .for_each(apply_row);
    } else {
        pixels
            .chunks_exact_mut(sw * 3)
            .enumerate()
            .for_each(apply_row);
    }
    Ok(pixels)
}
