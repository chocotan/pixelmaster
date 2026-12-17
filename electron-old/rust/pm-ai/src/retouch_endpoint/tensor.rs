use super::{SourceMask, SourceRgb};
use anyhow::{ensure, Context, Result};
use ndarray::Array4;
use rayon::prelude::*;

pub(super) fn padded_shape(source: &SourceRgb) -> Result<(usize, usize)> {
    let h = source.height.checked_add(15).context("height padding overflow")? / 16 * 16;
    let w = source.width.checked_add(15).context("width padding overflow")? / 16 * 16;
    h.checked_mul(w).and_then(|n| n.checked_mul(4)).context("padded tensor overflow")?;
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
    mask.validate_source(source)?;
    let (h, w) = padded_shape(source)?;
    let mut array = Array4::<f32>::zeros((1, 4, h, w));
    let slice = array.as_slice_mut().context("noncontiguous NCHW allocation")?;
    fill_masked_planes(source, mask, h, w, slice)?;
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
