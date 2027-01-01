//! Byte-space garment localization, two-stage inference and signed band composition.

#[path = "resample.rs"]
mod resample;

use std::path::Path;

use super::StandaloneTarget;
use anyhow::{ensure, Result};
use rayon::prelude::*;
use resample::{Filter, Rect, Size, View};

/// Degree-independent neural outputs from the dual `clothes_wrinkle` ONNX cascade
/// (`guide` + `repair`), plus lazily cached low-frequency pyramids for fast slider drag.
pub struct ClothesWrinkleModelOutput {
    width: usize,
    height: usize,
    source_rgb: Vec<u8>,
    repaired_rgb: Vec<u8>,
    lows: Option<(Vec<u8>, Vec<u8>)>,
}

impl ClothesWrinkleModelOutput {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn source_rgb(&self) -> &[u8] {
        &self.source_rgb
    }

    pub fn bytes(&self) -> u64 {
        let low_bytes = self
            .lows
            .as_ref()
            .map_or(0, |(a, b)| a.len() + b.len());
        (self.source_rgb.len() + self.repaired_rgb.len() + low_bytes) as u64
    }

    /// Blend the cached neural garment prediction using per-pixel `[coarse, detail]` byte weights.
    /// Produces bit-exact output matching [`render_on`] without re-running ONNX inference.
    pub fn compose_weights(&mut self, weights: &[[u8; 2]]) -> Result<Vec<u8>> {
        ensure!(
            weights.len() == self.width * self.height,
            "expected aligned garment weights"
        );
        if weights.iter().all(|&p| p == [0, 0]) {
            return Ok(self.source_rgb.clone());
        }
        let size = (self.width, self.height);
        let need_lows = weights.iter().any(|p| p[0] != p[1]);
        if need_lows && self.lows.is_none() {
            let (src, rep) = (&self.source_rgb, &self.repaired_rgb);
            let (la, lb) = rayon::join(
                || resample::pyramid_low(src, size),
                || resample::pyramid_low(rep, size),
            );
            self.lows = Some((la, lb));
        }
        let lows = need_lows.then(|| self.lows.as_ref().unwrap());
        let mut out = self.repaired_rgb.clone();
        compose_with_lows(&self.source_rgb, &mut out, weights, lows);
        Ok(out)
    }
}

/// Run the degree-independent dual-ONNX garment cascade (`locate -> guide -> repair`) once.
pub fn infer_on(
    models_dir: &Path,
    rgb: &[u8],
    width: usize,
    height: usize,
    cloth: &[u8],
    target: &mut StandaloneTarget,
) -> Result<ClothesWrinkleModelOutput> {
    ensure!(
        width > 0
            && height > 0
            && width.checked_mul(height) == Some(cloth.len())
            && cloth.len().checked_mul(3) == Some(rgb.len()),
        "expected aligned garment mask and RGB image"
    );
    let source_rgb = rgb.to_vec();
    let mut repaired_rgb = source_rgb.clone();
    if cloth.iter().any(|&c| c != 0) {
        let size = (width, height);
        let (tiles, roi) = locate(cloth, size);
        let source = View::<3>::new(rgb, size);
        let guide = guide_grid(models_dir, target, source, size, tiles)?;
        repair_roi(
            models_dir,
            target,
            source,
            &guide,
            size,
            roi,
            &mut repaired_rgb,
        )?;
    }
    Ok(ClothesWrinkleModelOutput {
        width,
        height,
        source_rgb,
        repaired_rgb,
        lows: None,
    })
}

pub fn render(
    models_dir: &Path,
    rgb: &[u8],
    width: usize,
    height: usize,
    cloth: &[u8],
    weights: &[[u8; 2]],
) -> Result<Vec<u8>> {
    StandaloneTarget::automatic(|target| {
        render_on(models_dir, rgb, width, height, cloth, weights, target)
    })
}

pub fn render_on(
    models_dir: &Path,
    rgb: &[u8],
    width: usize,
    height: usize,
    cloth: &[u8],
    weights: &[[u8; 2]],
    target: &mut StandaloneTarget,
) -> Result<Vec<u8>> {
    ensure!(
        width > 0
            && height > 0
            && width.checked_mul(height) == Some(cloth.len())
            && weights.len() == cloth.len()
            && cloth.len().checked_mul(3) == Some(rgb.len()),
        "expected aligned garment mask, weights and RGB image"
    );
    if weights.iter().all(|&p| p == [0, 0]) {
        return Ok(rgb.to_vec());
    }
    let size = (width, height);
    let (tiles, roi) = locate(cloth, size);
    let source = View::<3>::new(rgb, size);
    let guide = guide_grid(models_dir, target, source, size, tiles)?;
    let mut candidate = rgb.to_vec();
    repair_roi(
        models_dir,
        target,
        source,
        &guide,
        size,
        roi,
        &mut candidate,
    )?;
    compose(rgb, &mut candidate, size, weights);
    Ok(candidate)
}

fn scaled((w, h): Size, edge: usize) -> Size {
    let s = edge as f64 / w.max(h) as f64;
    let dim = |n: usize| ((n as f64 * s).round_ties_even() as usize).max(1);
    (dim(w), dim(h))
}

// Count all connected pixels above 128, but only pixels above 200 set the crop.
fn garment_bounds(mut mask: Vec<u8>, (w, h): Size) -> Option<Rect> {
    let band = (w / 8).max(1);
    let mut components = Vec::new();
    let mut stack = Vec::new();
    let mut largest = 0;
    for i in 0..mask.len() {
        if mask[i] <= 128 {
            continue;
        }
        stack.push((i, std::mem::take(&mut mask[i])));
        let mut area = 0;
        let mut edge = false;
        let mut bounds = [w, h, 0, 0];
        while let Some((j, value)) = stack.pop() {
            let (x, y) = (j % w, j / w);
            area += 1;
            edge |= x < band || x >= w - band;
            if value > 200 {
                bounds[0] = bounds[0].min(x);
                bounds[1] = bounds[1].min(y);
                bounds[2] = bounds[2].max(x + 1);
                bounds[3] = bounds[3].max(y + 1);
            }
            for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                for nx in x.saturating_sub(1)..=(x + 1).min(w - 1) {
                    let k = ny * w + nx;
                    if mask[k] > 128 {
                        stack.push((k, std::mem::take(&mut mask[k])));
                    }
                }
            }
        }
        largest = largest.max(area);
        components.push((area, edge, bounds));
    }
    let cutoff = (0.3 * largest as f64).round_ties_even() as usize;
    components
        .into_iter()
        .filter(|&(area, edge, _)| !edge || area >= cutoff)
        .map(|(_, _, bounds)| bounds)
        .filter(|b| b[0] < b[2])
        .reduce(|a, b| {
            [
                a[0].min(b[0]),
                a[1].min(b[1]),
                a[2].max(b[2]),
                a[3].max(b[3]),
            ]
        })
}

fn locate(cloth: &[u8], (w, h): Size) -> (Vec<Rect>, Rect) {
    let (gw, gh) = scaled((w, h), 512);
    let mask = View::<1>::new(cloth, (w, h)).resize((gw, gh), Filter::Area);
    let aligned = |n: usize| (n / 4 * 4).max(24).min(n);
    let fallback = [0, 0, aligned(w), aligned(h)];
    let Some([l, t, r, b]) = garment_bounds(mask, (gw, gh)) else {
        return (vec![[0, 0, w, h]], fallback);
    };
    let sx = w as f64 / gw as f64;
    let sy = h as f64 / gh as f64;
    let x = |i: usize| (i as f64 * sx) as usize;
    let y = |i: usize| (i as f64 * sy) as usize;
    let pad = (((r - l + b - t) as f64 * 0.5).round_ties_even() * 0.01) as usize;
    let mut repair = [
        x(l.saturating_sub(pad)) / 4 * 4,
        y(t.saturating_sub(pad)) / 4 * 4,
        x((r + pad).min(gw)) / 4 * 4,
        y((b + pad).min(gh)) / 4 * 4,
    ];
    if repair[2] - repair[0] < 24 || repair[3] - repair[1] < 24 {
        repair = fallback;
    }
    let left = x(l).saturating_sub(50);
    let top = y(t).saturating_sub(50);
    let right = (left + (x(r) - x(l)) + 100).min(w);
    let bottom = (top + (y(b) - y(t)) + 100).min(h);
    let guide = if right - left > 2 * (bottom - top) {
        let mid = (left + right) / 2;
        vec![[left, top, mid, bottom], [mid, top, right, bottom]]
    } else {
        vec![[left, top, right, bottom]]
    };
    (guide, repair)
}

fn paste(dst: &mut [u8], stride: usize, [l, t, r, b]: Rect, src: &[u8]) {
    for (y, row) in (t..b).zip(src.chunks_exact((r - l) * 3)) {
        dst[(y * stride + l) * 3..(y * stride + r) * 3].copy_from_slice(row);
    }
}

struct Canvas {
    bytes: Vec<u8>,
    size: Size,
    valid: Rect,
}

fn pad(image: View<3>, (w, h): Size, unit: usize, fill: u8, filter: Filter) -> Canvas {
    let pw = w.next_multiple_of(unit);
    let ph = h.next_multiple_of(unit);
    let l = (pw - w) / 2;
    let t = (ph - h) / 2;
    let valid = [l, t, l + w, t + h];
    let mut bytes = vec![fill; pw * ph * 3];
    paste(&mut bytes, pw, valid, &image.resize((w, h), filter));
    Canvas {
        bytes,
        size: (pw, ph),
        valid,
    }
}

fn nchw(bytes: &[u8], norm: impl Fn(f32) -> f32) -> Vec<f32> {
    let n = bytes.len() / 3;
    let mut data = vec![0.0; bytes.len()];
    for (i, p) in bytes.chunks_exact(3).enumerate() {
        for c in 0..3 {
            data[c * n + i] = norm(f32::from(p[c]));
        }
    }
    data
}

fn norm_rgb(x: f32) -> f32 {
    (x - 127.5) * (1.0 / 127.5)
}

fn eighth((w, h): Size) -> Size {
    ((w / 8).max(1), (h / 8).max(1))
}

fn guide_grid(
    models: &Path,
    target: &mut StandaloneTarget,
    src: View<3>,
    size: Size,
    tiles: Vec<Rect>,
) -> Result<Vec<u8>> {
    let mut full = vec![0; size.0 * size.1 * 3];
    for roi @ [l, t, r, b] in tiles {
        let extent = (r - l, b - t);
        let filter = if extent.0.max(extent.1) > 512 {
            Filter::Area
        } else {
            Filter::Linear
        };
        let image = pad(src.crop(roi), scaled(extent, 512), 256, 128, filter);
        let (w, h) = image.size;
        let [first, _, third] = super::guide(models, target, w, h, &nchw(&image.bytes, norm_rgb))?;
        let mut tile = vec![0; w * h * 3];
        for (i, p) in tile.chunks_exact_mut(3).enumerate() {
            p[0] = (first[i] * 255.0).round_ties_even() as u8;
            p[2] = (third[i] * 255.0).round_ties_even() as u8;
        }
        let projected = View::<3>::new(&tile, image.size)
            .crop(image.valid)
            .resize(extent, Filter::Linear);
        paste(&mut full, size.0, roi, &projected);
    }
    Ok(View::<3>::new(&full, size).resize(eighth(size), Filter::Linear))
}

fn repair_roi(
    models: &Path,
    target: &mut StandaloneTarget,
    src: View<3>,
    guide: &[u8],
    size: Size,
    roi @ [l, t, r, b]: Rect,
    candidate: &mut [u8],
) -> Result<()> {
    let extent = (r - l, b - t);
    let filter = if extent.0.max(extent.1) > 1024 {
        Filter::Area
    } else {
        Filter::Linear
    };
    let (rw, rh) = scaled(extent, 1024);
    let snap = |n| if (513..768).contains(&n) { 512 } else { n };
    let shape = (snap(rw), snap(rh));
    let image = pad(src.crop(roi), shape, 512, 0, filter);
    let (w, h) = image.size;

    // Crop and round on the guide grid independently of the RGB canvas padding.
    let (gw, gh) = eighth(extent);
    let crop = [l / 8, t / 8, l / 8 + gw, t / 8 + gh];
    let cond = View::<3>::new(guide, eighth(size)).crop(crop);
    let dim = |n: usize| ((n as f64 / 8.0).round_ties_even() as usize).max(1);
    let condition = pad(cond, (dim(shape.0), dim(shape.1)), 64, 0, filter);
    ensure!(
        condition.size == (w / 8, h / 8),
        "unaligned repair condition"
    );
    let y = super::repair(
        models,
        target,
        w,
        h,
        &nchw(&image.bytes, norm_rgb),
        &nchw(&condition.bytes, |v| v / 255.0),
    )?;
    let mut pred = vec![0; y.len()];
    for (i, p) in pred.chunks_exact_mut(3).enumerate() {
        for c in 0..3 {
            p[c] = ((y[c * w * h + i] + 1.0) * 127.5).round_ties_even() as u8;
        }
    }
    // Quantize each inverse resize before subtraction; resizing the delta changes it.
    let inverse = |bytes: &[u8]| {
        View::<3>::new(bytes, image.size)
            .crop(image.valid)
            .resize(extent, Filter::Area)
    };
    let input = inverse(&image.bytes);
    let output = inverse(&pred);
    for j in 0..extent.1 {
        let dst = &mut candidate[((j + t) * size.0 + l) * 3..][..extent.0 * 3];
        for (k, byte) in dst.iter_mut().enumerate() {
            let i = j * extent.0 * 3 + k;
            let delta = i16::from(output[i]) - i16::from(input[i]);
            *byte = (i16::from(*byte) + delta).clamp(0, 255) as u8;
        }
    }
    Ok(())
}

fn compose_with_lows(
    a: &[u8],
    b: &mut [u8],
    weights: &[[u8; 2]],
    lows: Option<&(Vec<u8>, Vec<u8>)>,
) {
    const CHUNK_PX: usize = 8192;
    // A neutral canvas must stay neutral after the RGB repair. Check all
    // source pixels so a small colored trim cannot be missed by a thumbnail.
    let monochrome = a.chunks_exact(3).all(|rgb| {
        rgb[0].max(rgb[1]).max(rgb[2]) - rgb[0].min(rgb[1]).min(rgb[2]) <= 1
    });
    b.par_chunks_mut(CHUNK_PX * 3)
        .enumerate()
        .for_each(|(chunk_idx, dst)| {
            let start_px = chunk_idx * CHUNK_PX;
            let count = dst.len() / 3;
            let w_slice = &weights[start_px..start_px + count];
            let a_slice = &a[start_px * 3..(start_px + count) * 3];
            let low_slices = lows.map(|(la, lb)| {
                (
                    &la[start_px * 3..(start_px + count) * 3],
                    &lb[start_px * 3..(start_px + count) * 3],
                )
            });
            for (i, &[coarse, detail]) in w_slice.iter().enumerate() {
                for c in 0..3 {
                    let j = i * 3 + c;
                    let src = i32::from(a_slice[j]);
                    let full = i32::from(dst[j]) - src;
                    let low = low_slices
                        .map_or(0, |(la, lb)| i32::from(lb[j]) - i32::from(la[j]));
                    let n = 255 * src + i32::from(coarse) * low + i32::from(detail) * (full - low);
                    dst[j] = (n as f32 * (1.0 / 255.0)).round_ties_even() as u8;
                }
                // The coarse band controls this pass, after saturation. A zero
                // weight or a detail-only edit must not normalize source color.
                if monochrome && coarse != 0 {
                    let p = &mut dst[i * 3..i * 3 + 3];
                    let sum = u16::from(p[0]) + u16::from(p[1]) + u16::from(p[2]);
                    p.fill((sum / 3) as u8);
                }
            }
        });
}

fn compose(a: &[u8], b: &mut [u8], size: Size, weights: &[[u8; 2]]) {
    // Equal weights cancel the low band exactly, including for fractional strengths.
    let lows = weights.iter().any(|p| p[0] != p[1]).then(|| {
        (
            resample::pyramid_low(a, size),
            resample::pyramid_low(b, size),
        )
    });
    compose_with_lows(a, b, weights, lows.as_ref());
}
