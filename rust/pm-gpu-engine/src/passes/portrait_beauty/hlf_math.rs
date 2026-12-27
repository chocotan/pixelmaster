//! Prepared RGB8 HLF mathematics. UI percentages use the project's /100 mapping;
//! native UI normalization, photo ROI and mask production are not certified here.
use anyhow::{ensure, Result};
use pm_render_contract::semantics::{FaceHlfRegion, HlfRegionKind};

pub const INV255: f32 = f32::from_bits(0x3b808081);
pub const LUT_BYTES: u64 = 256 * 256 * 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Preset { Face, Body }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Resolved {
    pub decomposition_radius: u32,
    pub processing: [u32; 2],
    pub radius: u32,
    pub range: u32,
}
/// One face HLF ROI projected into the active render window (`[rx, ry, rw, rh]`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlannedFaceHlfRegion {
    /// Local ROI rectangle `[rx, ry, rw, rh]` inside `CompositionPlan::size`.
    pub rect: [u32; 4],
    /// Full-resolution source ROI long side in pixels (`max(full_roi_w, full_roi_h)`).
    pub full_roi_side: u32,
    /// Single-face detection bbox area percentage of full source image (`0..=100`).
    pub face_area_pct: f32,
    /// 1-based owner ID (`1..=PERSON_SLOTS`, counted per `kind`) matching `hlf_mask.b`.
    pub face_id: u32,
    /// Face or Body pipeline instance (selects tables, plane and `detailScale` rule).
    pub kind: HlfRegionKind,
}
impl PlannedFaceHlfRegion {
    /// Preset (resolution tables) for this region's pipeline instance.
    pub fn preset(&self) -> Preset {
        match self.kind { HlfRegionKind::Face => Preset::Face, HlfRegionKind::Body => Preset::Body }
    }
}
/// Which plane of the HLF mask texture holds a region's data.
/// `0` = legacy single-plane face mask, `1` = face plane of a Face+Body atlas, `2` = body plane.
pub fn mask_plane(kind: HlfRegionKind, body_planned: bool) -> u32 {
    match (kind, body_planned) { (HlfRegionKind::Face, false) => 0, (HlfRegionKind::Face, true) => 1, (HlfRegionKind::Body, _) => 2 }
}
/// Face HLF execution strategy selected by `CompositionPlan`.
#[derive(Clone, Debug, PartialEq)]
pub enum FaceHlfPlan {
    /// Legacy full-frame prepared path (used only when no per-face HLF regions are supplied).
    LegacyFullFrame,
    /// Production per-face local ROI path anchored to full-resolution single-face dimensions.
    PerFaceRoi {
        regions: Vec<PlannedFaceHlfRegion>,
        /// Ratio of rendered canvas pixels to full-resolution source pixels (`(0, 1]`).
        canvas_scale: f32,
        /// Revision of the backing `hlf_mask` texture for cache invalidation.
        revision: u64,
        /// `true` when the mask texture is a Face+Body atlas (top half face, bottom half body) and
        /// Body HLF runs through per-person ROIs; `false` keeps the legacy full-frame Body path.
        body_planned: bool,
    },
}
fn interpolate(side: u32, knots: &[(u32, u32)]) -> f32 {
    if side <= knots[0].0 { return knots[0].1 as f32; }
    for pair in knots.windows(2) {
        let [(x0, y0), (x1, y1)] = [pair[0], pair[1]];
        if side <= x1 {
            return (y1 as f32 - y0 as f32) * ((side - x0) as f32 / (x1 - x0) as f32) + y0 as f32;
        }
    }
    knots.last().unwrap().1 as f32
}
pub fn resolve(size: [u32; 2], canvas: [u32; 2], preset: Preset, low: f32) -> Resolved {
    let side = canvas[0].max(canvas[1]);
    let (dec, radius, range, divisor) = match preset {
        Preset::Face => (
            interpolate(side, &[(384, 3), (768, 5), (2048, 13)]),
            interpolate(side, &[(384, 5), (768, 20), (2048, 40)]) as u32,
            15u32, interpolate(side, &[(768, 1), (769, 2)]) as u32),
        Preset::Body => (
            interpolate(side, &[(768, 3), (2048, 8)]),
            interpolate(side, &[(768, 8), (2048, 24)]) as u32,
            10u32, interpolate(side, &[(768, 1), (769, 2), (2047, 2), (2048, 3)]) as u32),
    };
    let d = low.clamp(0., 1.) - 0.5;
    Resolved {
        decomposition_radius: (dec + 0.5) as u32,
        processing: size.map(|v| (v / divisor).max(1)),
        radius: ((radius as f32 * d + radius as f32) as u32) / divisor,
        range: ((range as f32 * d + range as f32) as u32).min(255),
    }
}
/// Resolve HLF parameters anchored to the full-resolution single-person `1.125x` ROI long
/// side and scaled continuously by `canvas_scale = render_long / full_long`, unifying 2048px
/// previews and full-resolution exports to the same physical filter scales without divisor jumps.
pub fn resolve_for_roi(
    preset: Preset,
    roi_size: [u32; 2],
    full_roi_side: u32,
    canvas_scale: f32,
    low: f32,
) -> Resolved {
    let (dec_knots, rad_knots, range_base): (&[(u32, u32)], &[(u32, u32)], f32) = match preset {
        Preset::Face => (&[(384, 3), (768, 5), (2048, 13)], &[(384, 5), (768, 20), (2048, 40)], 15.0),
        Preset::Body => (&[(768, 3), (2048, 8)], &[(768, 8), (2048, 24)], 13.0),
    };
    let anchor = full_roi_side.max(1);
    let hi_scale = if anchor > 2048 {
        (anchor as f32 / 2048.0).min(1.35)
    } else {
        1.0
    };
    let dec_full_f = interpolate(anchor, dec_knots) * hi_scale;
    // Slight 1.15x spatial radius factor compensates for triangular spatial weighting in
    // `surface_joint_rgb_1d`, preserving full smoothing width while eliminating box-filter rings.
    let rad_full_f = interpolate(anchor, rad_knots) * hi_scale * 1.15;
    let d = low.clamp(0., 1.) - 0.5;
    let range = ((range_base * d + range_base) as u32).min(255);
    let scale = canvas_scale.clamp(1e-4, 1.0);
    let roi_long = roi_size[0].max(roi_size[1]).max(1);
    let proc_cap = 512u32;
    let processing = if roi_long <= proc_cap {
        roi_size
    } else {
        let s = proc_cap as f32 / roi_long as f32;
        [
            ((roi_size[0] as f32 * s).round() as u32).max(1),
            ((roi_size[1] as f32 * s).round() as u32).max(1),
        ]
    };
    let proc_long = processing[0].max(processing[1]).max(1) as f32;
    let phys_proc_scale = (proc_long / roi_long as f32) * scale;
    let dec = ((dec_full_f * scale).round() as u32).max(1);
    let radius = if rad_full_f <= 0.0 {
        0
    } else {
        (((rad_full_f * (1.0 + d)) * phys_proc_scale).round() as u32).clamp(1, 255)
    };
    Resolved {
        decomposition_radius: dec,
        processing,
        radius,
        range,
    }
}

/// Exact continuous `(work_size, dec_radius)` for a per-person ROI so small preview ROIs and
/// full-resolution exports share the same physical decomposition cutoff (`dec_r / work_long`).
pub fn resolve_roi_work_and_dec(
    preset: Preset,
    roi_size: [u32; 2],
    full_roi_side: u32,
    canvas_scale: f32,
) -> ([u32; 2], u32) {
    let dec_knots: &[(u32, u32)] = match preset {
        Preset::Face => &[(384, 3), (768, 5), (2048, 13)],
        Preset::Body => &[(768, 3), (2048, 8)],
    };
    let anchor = full_roi_side.max(1);
    let hi_scale = if anchor > 2048 {
        (anchor as f32 / 2048.0).min(1.35)
    } else {
        1.0
    };
    let dec_full_f = interpolate(anchor, dec_knots) * hi_scale;
    let scale = canvas_scale.clamp(1e-4, 1.0);
    let base_work = work_size(roi_size);
    let roi_long = roi_size[0].max(roi_size[1]).max(1) as f32;
    let base_long = base_work[0].max(base_work[1]).max(1) as f32;
    let ideal_r = (dec_full_f * scale) * (base_long / roi_long);
    let (work, dec_r) = if ideal_r < 4.0 && ideal_r > 1e-3 {
        let target_r = ideal_r.ceil().clamp(2.0, 4.0);
        let up = (target_r / ideal_r).clamp(1.0, 2.5);
        let ws = [
            ((base_work[0] as f32 * up).round() as u32).clamp(4, 2048),
            ((base_work[1] as f32 * up).round() as u32).clamp(4, 2048),
        ];
        (ws, target_r as u32)
    } else {
        (base_work, (ideal_r.round() as u32).clamp(1, 255))
    };
    (work, clipped_radius(dec_r, work).max(1))
}
/// Face-preset convenience wrapper for [`resolve_for_roi`].
pub fn resolve_for_face_roi(roi_size: [u32; 2], full_roi_side: u32, canvas_scale: f32, low: f32) -> Resolved {
    resolve_for_roi(Preset::Face, roi_size, full_roi_side, canvas_scale, low)
}
/// Body-preset convenience wrapper for [`resolve_for_roi`] (`state+0x318`-protected per-person ROI).
pub fn resolve_for_body_roi(roi_size: [u32; 2], full_roi_side: u32, canvas_scale: f32, low: f32) -> Resolved {
    resolve_for_roi(Preset::Body, roi_size, full_roi_side, canvas_scale, low)
}
/// Project one normalized source-space `FaceHlfRegion` into full output canvas pixel bounds `[x0, y0, x1, y1]`.
pub fn face_hlf_canvas_rect(
    region: &FaceHlfRegion,
    full_size: [u32; 2],
    canvas_size: [u32; 2],
    crop_affine: Option<[f32; 6]>,
) -> Option<[u32; 4]> {
    if !region.is_valid() || full_size[0] == 0 || full_size[1] == 0 || canvas_size[0] == 0 || canvas_size[1] == 0 {
        return None;
    }
    let [u0, v0, u1, v1] = region.roi_norm;
    let [cw, ch] = [canvas_size[0] as f32, canvas_size[1] as f32];
    let (min_x, min_y, max_x, max_y) = if let Some([a, b, c, d, e, f]) = crop_affine {
        let det = f64::from(a) * f64::from(e) - f64::from(b) * f64::from(d);
        if !det.is_finite() || det.abs() < 1e-9 {
            return None;
        }
        let [sw, sh] = [full_size[0] as f32, full_size[1] as f32];
        let corners = [
            (u0 * sw, v0 * sh),
            (u1 * sw, v0 * sh),
            (u0 * sw, v1 * sh),
            (u1 * sw, v1 * sh),
        ];
        let mut lo_x = f32::INFINITY;
        let mut lo_y = f32::INFINITY;
        let mut hi_x = f32::NEG_INFINITY;
        let mut hi_y = f32::NEG_INFINITY;
        for (sx, sy) in corners {
            let dx = f64::from(sx - c);
            let dy = f64::from(sy - f);
            let cu = ((f64::from(e) * dx - f64::from(b) * dy) / det) as f32;
            let cv = ((-f64::from(d) * dx + f64::from(a) * dy) / det) as f32;
            let cx = cu * cw;
            let cy = cv * ch;
            lo_x = lo_x.min(cx);
            lo_y = lo_y.min(cy);
            hi_x = hi_x.max(cx);
            hi_y = hi_y.max(cy);
        }
        (lo_x, lo_y, hi_x, hi_y)
    } else {
        (u0 * cw, v0 * ch, u1 * cw, v1 * ch)
    };
    let x0 = min_x.floor().clamp(0.0, cw) as u32;
    let y0 = min_y.floor().clamp(0.0, ch) as u32;
    let x1 = max_x.ceil().clamp(0.0, cw) as u32;
    let y1 = max_y.ceil().clamp(0.0, ch) as u32;
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
}
/// Project source-space `FaceHlfRegion`s into the active S3 render window and resolve `canvas_scale`.
pub fn project_face_hlf_regions(
    regions: &[FaceHlfRegion],
    full_size: [u32; 2],
    canvas_size: [u32; 2],
    roi_origin: [u32; 2],
    roi_size: [u32; 2],
    crop_affine: Option<[f32; 6]>,
    revision: u64,
    body_planned: bool,
) -> FaceHlfPlan {
    let canvas_scale = if let Some([a, b, _, d, e, _]) = crop_affine {
        let sx = a.hypot(d) / canvas_size[0].max(1) as f32;
        let sy = b.hypot(e) / canvas_size[1].max(1) as f32;
        let src_per_canvas = 0.5 * (sx + sy);
        if src_per_canvas.is_finite() && src_per_canvas > 1e-6 {
            (1.0 / src_per_canvas).clamp(1e-4, 1.0)
        } else {
            1.0
        }
    } else {
        let full_long = full_size[0].max(full_size[1]).max(1) as f32;
        let canvas_long = canvas_size[0].max(canvas_size[1]).max(1) as f32;
        (canvas_long / full_long).clamp(1e-4, 1.0)
    };
    let win_x1 = roi_origin[0].saturating_add(roi_size[0]);
    let win_y1 = roi_origin[1].saturating_add(roi_size[1]);
    let mut planned = Vec::with_capacity(regions.len());
    let mut owners = [0u32; 2];
    for region in regions {
        // Owner IDs are counted per kind in list order so skipped (off-window) regions keep their IDs.
        let slot = usize::from(region.kind == HlfRegionKind::Body);
        owners[slot] += 1;
        let owner = owners[slot];
        let Some([fx0, fy0, fx1, fy1]) =
            face_hlf_canvas_rect(region, full_size, canvas_size, crop_affine)
        else {
            continue;
        };
        let ix0 = fx0.max(roi_origin[0]);
        let iy0 = fy0.max(roi_origin[1]);
        let ix1 = fx1.min(win_x1);
        let iy1 = fy1.min(win_y1);
        let rw = ix1.saturating_sub(ix0);
        let rh = iy1.saturating_sub(iy0);
        if rw < 2 || rh < 2 {
            continue;
        }
        planned.push(PlannedFaceHlfRegion {
            rect: [ix0 - roi_origin[0], iy0 - roi_origin[1], rw, rh],
            full_roi_side: region.full_roi_side,
            face_area_pct: region.face_area_pct,
            face_id: owner,
            kind: region.kind,
        });
    }
    FaceHlfPlan::PerFaceRoi {
        regions: planned,
        canvas_scale,
        revision,
        body_planned,
    }
}
pub fn work_size(size: [u32; 2]) -> [u32; 2] {
    let [mut w, mut h] = size;
    if u64::from(w) * u64::from(h) > 9_000_000 {
        let aspect = f64::from(w) / f64::from(h);
        h = (9_000_000. / aspect).sqrt() as u32;
        w = (f64::from(h) * aspect + 0.5) as u32;
    }
    [((w >> 1) << 1) + 2, ((h >> 1) << 1) + 2]
}
pub fn clipped_radius(radius: u32, size: [u32; 2]) -> u32 {
    radius.min((size[0].min(size[1]) / 2).saturating_sub(1) / 2)
}
pub fn degree(amount: f32) -> f32 {
    let a = amount.clamp(0., 1.);
    if a <= 0.3 { a / 0.3 * 0.5 } else { 0.5 + (a - 0.3) / (1.0 - 0.3) * 0.5 }
}
pub fn area_gain(face_area_percent: f32) -> f32 {
    0.3 + ((face_area_percent - 1.) / 4.).clamp(0., 1.) * 0.4
}
pub fn high_byte(source: u8, low: u8) -> u8 {
    ((f32::from(source) - f32::from(low)) * 0.5 + 128.).clamp(0., 255.) as u8
}
pub fn recombine(source: u8, low: u8, high: u8, mask: u8, amount: f32, detail: f32, scale: f32) -> u8 {
    if mask == 0 || amount <= 0. { return source; }
    let gain = ((detail + detail) - 1.) * scale + 1.;
    let residual = f32::from(high) - 128.;
    let c = ((residual + residual) * gain + f32::from(low)).trunc().clamp(0., 255.);
    let d = degree(amount);
    let b = (f32::from(source) * (1. - d) + c * d).trunc();
    let p = f32::from(mask) * INV255;
    (f32::from(source) * (1. - p) + b * p).trunc() as u8
}
pub fn detail_blend(original: u8, corrected: u8, permission: u8) -> u8 {
    ((u32::from(corrected) * u32::from(permission) + u32::from(original) * (255 - u32::from(permission))) as f32 * INV255) as u8
}

/// CPU doubles construct the native spline once; GPU uses its exact LOW8 bytes.
/// Index 255 deliberately takes the original tangent-extrapolation branch.
pub fn brightness_lut(new_mean: u8, target: u8) -> [u8; 256] {
    let mut table = std::array::from_fn(|i| i as u8);
    if new_mean == 0 || new_mean == 255 { return table; }
    let x = f64::from(f32::from(new_mean) / 255.);
    let y = f64::from(f32::from(target) / 255.);
    let h = 1. - x;
    let s0 = y / x;
    let s1 = (1. - y) / h;
    let b = (s1 - s0) * 1.5;
    let third = f64::from_bits(0x3fd5555555555555);
    let a0 = b * third / x;
    let a1 = -b * third / h;
    let c0 = b * -third * x + s0;
    let c1 = (b + b) * -third * h + s1;
    let c2 = ((a1 * 3.) * h) * h + (b + b) * h + c1;
    for (index, out) in table.iter_mut().enumerate() {
        let u = index as f64 * f64::from_bits(0x3f70101010101027);
        let t = u - x;
        let e = u - 1.;
        let value = if u <= x { ((a0 * u) * u + c0) * u }
            else if u <= 1. { ((a1 * t + b) * t + c1) * t + y }
            else { c2 * e + 1. };
        *out = (value * 255.) as i32 as u8;
    }
    table
}
pub fn packed_brightness_lut() -> &'static [u32] {
    static TABLE: std::sync::OnceLock<Vec<u32>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut packed = Vec::with_capacity(LUT_BYTES as usize / 4);
        for mean in 0..=255u8 {
            for old in 0..=255u8 {
                let lut = brightness_lut(mean, old.saturating_add(2));
                packed.extend(lut.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())));
            }
        }
        packed
    })
}

/// Native RGB8 linear resize coefficients: binary64 center -> binary32 -> 11-bit nearest-even.
/// Stored per axis so WGSL never approximates binary64 coordinate construction.
pub fn resize_axes(source: [u32; 2], output: [u32; 2]) -> Vec<[i32; 4]> {
    let mut out = Vec::with_capacity((output[0] + output[1]) as usize);
    for axis in 0..2 {
        for i in 0..output[axis] {
            let p = ((f64::from(i) + 0.5) * (f64::from(source[axis]) / f64::from(output[axis])) - 0.5) as f32;
            let base = p.floor() as i32;
            let fraction = if axis == 0 && (base < 0 || base >= source[axis] as i32 - 1) { 0. } else { p - base as f32 };
            out.push([base, ((1. - fraction) * 2048.).round_ties_even() as i32, (fraction * 2048.).round_ties_even() as i32, 0]);
        }
    }
    out
}
pub fn resize_rgb(source: &[[u8; 3]], size: [u32; 2], output: [u32; 2]) -> Vec<[u8; 3]> {
    let axes = resize_axes(size, output);
    let at = |x: i32, y: i32, c: usize| i32::from(source[(y.clamp(0, size[1] as i32 - 1) as u32 * size[0] + x.clamp(0, size[0] as i32 - 1) as u32) as usize][c]);
    (0..output[0] * output[1]).map(|i| {
        let x = axes[(i % output[0]) as usize];
        let y = axes[(output[0] + i / output[0]) as usize];
        std::array::from_fn(|c| {
            if size == output.map(|v| 2 * v) {
                let xx = (i % output[0] * 2) as i32;
                let yy = (i / output[0] * 2) as i32;
                return ((at(xx, yy, c) + at(xx+1, yy, c) + at(xx, yy+1, c) + at(xx+1, yy+1, c) + 2) >> 2) as u8;
            }
            let left = x[0].clamp(0, size[0] as i32 - 1);
            let horizontal = |row| at(left, row, c) * x[1] + at(left+1, row, c) * x[2];
            let v0 = ((horizontal(y[0]) >> 4) * y[1]) >> 16;
            let v1 = ((horizontal(y[0]+1) >> 4) * y[2]) >> 16;
            ((v0 + v1 + 2) >> 2) as u8
        })
    }).collect()
}
pub fn triangular(source: &[[u8; 3]], size: [u32; 2], radius: u32, vertical: bool) -> Vec<[u8; 3]> {
    let r = radius as i32;
    (0..size[0] * size[1]).map(|i| std::array::from_fn(|c| {
        let x = (i % size[0]) as i32;
        let y = (i / size[0]) as i32;
        let sum: u32 = (-r..=r).map(|k| {
            let xx = (x + if vertical { 0 } else { k }).clamp(0, size[0] as i32 - 1);
            let yy = (y + if vertical { k } else { 0 }).clamp(0, size[1] as i32 - 1);
            (r + 1 - k.abs()) as u32 * u32::from(source[(yy as u32 * size[0] + xx as u32) as usize][c])
        }).sum();
        (sum / ((radius + 1) * (radius + 1))) as u8
    })).collect()
}
pub fn histogram_surface(source: &[[u8; 3]], size: [u32; 2], radius: u32, range: u32) -> Vec<[u8; 3]> {
    if radius == 0 { return source.to_vec(); }
    assert!((1..=255).contains(&range) && radius <= 255);
    let scale = 255. / (range as f32 * 2.5);
    let r = radius as i32;
    (0..size[0] * size[1]).map(|i| std::array::from_fn(|c| {
        let center = source[i as usize][c];
        let mut hist = [0u32; 256];
        for dy in -r..=r { for dx in -r..=r {
            let x = (i as i32 % size[0] as i32 + dx).clamp(0, size[0] as i32 - 1);
            let y = (i as i32 / size[0] as i32 + dy).clamp(0, size[1] as i32 - 1);
            hist[source[(y as u32 * size[0] + x as u32) as usize][c] as usize] += 1;
        }}
        let (mut numerator, mut denominator) = (0f32, 0f32);
        for (bin, &count) in hist.iter().enumerate() { if count != 0 {
            let w = (((bin as i32 - i32::from(center)).abs() as f32 * -INV255) * scale + 1.).max(0.);
            let weighted = count as f32 * w;
            numerator += bin as f32 * weighted;
            denominator += weighted;
        }}
        if denominator == 0. { center } else { (numerator / denominator).clamp(0., 255.) as u8 }
    })).collect()
}
fn means(source: &[[u8; 3]], mask: &[u8]) -> [u8; 3] {
    let mut sums = [0u64; 3]; let mut count = 0;
    for (rgb, m) in source.iter().zip(mask) { if *m >= 200 {
        count += 1; for c in 0..3 { sums[c] += u64::from(rgb[c]); }
    }}
    sums.map(|v| if count == 0 { 0 } else { (v / count) as u8 })
}
#[derive(Debug)]
pub struct PreparedStages {
    pub work_size: [u32; 2], pub work: Vec<[u8; 3]>, pub horizontal: Vec<[u8; 3]>,
    pub vertical: Vec<[u8; 3]>, pub low: Vec<[u8; 3]>, pub high: Vec<[u8; 3]>,
    pub filtered: Vec<[u8; 3]>, pub restored: Vec<[u8; 3]>, pub output: Vec<[u8; 3]>,
    pub before_mean: [u8; 3], pub after_mean: [u8; 3],
}
/// Independent scalar reference for one explicitly prepared ROI, including every byte boundary.
pub fn prepared(source: &[[u8; 3]], mask: &[u8], detail_permission: Option<&[u8]>, size: [u32; 2], resolved: Resolved, amount: f32, high: f32, scale: f32) -> Result<PreparedStages> {
    let pixels = u64::from(size[0]) * u64::from(size[1]);
    ensure!(size.iter().all(|v| *v > 0 && *v <= 16384) && pixels <= 100_000_000 && source.len() as u64 == pixels && mask.len() == source.len(), "invalid prepared RGB8/mask extent");
    ensure!(detail_permission.is_none_or(|m| m.len() == source.len()), "HLF detail permission extent mismatch");
    ensure!(resolved.processing.iter().all(|v| *v > 0 && *v <= 16384) && resolved.radius <= 255 && (1..=255).contains(&resolved.range) && resolved.decomposition_radius <= 255, "invalid resolved HLF parameters");
    ensure!([amount, high, scale].iter().all(|v| v.is_finite()) && (0. ..=1.).contains(&amount) && (0. ..=1.).contains(&high) && (0. ..=1.).contains(&scale), "invalid HLF coefficients");
    let work_size = work_size(size);
    let work = resize_rgb(source, size, work_size);
    let radius = clipped_radius(resolved.decomposition_radius, work_size);
    let horizontal = triangular(&work, work_size, radius, false);
    let vertical = triangular(&horizontal, work_size, radius, true);
    let low = resize_rgb(&vertical, work_size, size);
    let high_bytes: Vec<_> = source.iter().zip(&low).map(|(s, l)| std::array::from_fn(|c| high_byte(s[c], l[c]))).collect();
    let filtered = if resolved.radius == 0 { low.clone() } else {
        let small = if resolved.processing == size { low.clone() } else { resize_rgb(&low, size, resolved.processing) };
        let filtered = histogram_surface(&small, resolved.processing, resolved.radius, resolved.range);
        if resolved.processing == size { filtered } else { resize_rgb(&filtered, resolved.processing, size) }
    };
    let before_mean = means(&low, mask); let after_mean = means(&filtered, mask);
    let tables: [[u8; 256]; 3] = std::array::from_fn(|c| brightness_lut(after_mean[c], before_mean[c].saturating_add(2)));
    let restored: Vec<_> = filtered.iter().enumerate().map(|(i, rgb)| std::array::from_fn(|c| {
        let v = if resolved.radius == 0 || before_mean == after_mean { rgb[c] } else { tables[c][rgb[c] as usize] };
        if resolved.radius == 0 { v } else { detail_permission.map_or(v, |m| detail_blend(low[i][c], v, m[i])) }
    })).collect();
    let output = source.iter().enumerate().map(|(i, rgb)| std::array::from_fn(|c| recombine(rgb[c], restored[i][c], high_bytes[i][c], mask[i], amount, high, scale))).collect();
    Ok(PreparedStages { work_size, work, horizontal, vertical, low, high: high_bytes, filtered, restored, output, before_mean, after_mean })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn resolver_presets_and_integer_order() {
        assert_eq!(resolve([768, 600], [768, 600], Preset::Face, 0.5), Resolved { decomposition_radius: 5, processing: [768, 600], radius: 20, range: 15 });
        assert_eq!(resolve([769, 600], [769, 600], Preset::Face, 0.5), Resolved { decomposition_radius: 5, processing: [384, 300], radius: 10, range: 15 });
        assert_eq!(resolve([2048, 1024], [2048, 1024], Preset::Face, 1.), Resolved { decomposition_radius: 13, processing: [1024, 512], radius: 30, range: 22 });
        assert_eq!(resolve([2048, 1024], [2048, 1024], Preset::Body, 1.), Resolved { decomposition_radius: 8, processing: [682, 341], radius: 12, range: 15 });
        assert_eq!(work_size([4000, 3000]), [3466, 2600]);
        assert_eq!(work_size([3, 2]), [4, 4]);
        assert_eq!([degree(0.), degree(0.3), degree(1.)], [0., 0.5, 1.]);
        assert_eq!([area_gain(1.), area_gain(3.), area_gain(5.)], [0.3, 0.5, 0.70000005]);
    }
    #[test]
    fn integer_axes_and_lossy_high_are_observable() {
        let src = [[0; 3], [1; 3], [4; 3], [9; 3]];
        let horizontal = triangular(&src, [2, 2], 1, false);
        assert_eq!(horizontal, [[0; 3], [0; 3], [5; 3], [7; 3]]);
        assert_eq!(triangular(&horizontal, [2, 2], 1, true), [[1; 3], [1; 3], [3; 3], [5; 3]]);
        assert_eq!(high_byte(99, 100), 127);
        assert_eq!(high_byte(101, 100), 128);
        assert_eq!(recombine(99, 100, 127, 255, 1., 0.5, 1.), 98);
        assert_eq!(recombine(99, 100, 127, 0, 1., 0.5, 1.), 99);
        assert_eq!(recombine(99, 100, 127, 255, 0., 0.5, 1.), 99);
    }
    #[test]
    fn histogram_is_per_channel_replicated_and_not_skin_gated() {
        let src = [[10, 100, 230], [20, 110, 220], [30, 120, 210]];
        assert_eq!(histogram_surface(&src, [3, 1], 1, 10), [[12, 102, 227], [19, 109, 219], [27, 117, 212]]);
        let r = Resolved { decomposition_radius: 0, processing: [3, 1], radius: 1, range: 10 };
        let stages = prepared(&src, &[0; 3], None, [3, 1], r, 1., 0.5, 1.).unwrap();
        assert_eq!(stages.before_mean, [0; 3]); assert_eq!(stages.after_mean, [0; 3]);
        assert_eq!(stages.output, src); assert_ne!(stages.filtered, stages.low);
    }
    #[test]
    fn spline_mean_threshold_detail_and_stepwise_blend() {
        assert_eq!(brightness_lut(0, 80), std::array::from_fn(|i| i as u8));
        assert_eq!(brightness_lut(255, 80), std::array::from_fn(|i| i as u8));
        // Native normalized-f32 knots put this value just below 102 before truncation.
        assert_eq!(brightness_lut(100, 102)[100], 101);
        assert_eq!(means(&[[10, 20, 30], [200, 210, 220]], &[199, 200]), [200, 210, 220]);
        assert_eq!(detail_blend(17, 198, 0), 17); assert_eq!(detail_blend(17, 198, 255), 198);
        assert_eq!(detail_blend(17, 198, 128), 107);
        assert_eq!(recombine(101, 123, 120, 128, 0.3, 0.7, 0.5), 101);
        let src = [[90, 120, 140], [130, 160, 200], [200, 190, 180], [40, 90, 130]];
        let r = Resolved { decomposition_radius: 1, processing: [2, 2], radius: 1, range: 15 };
        let result = prepared(&src, &[255; 4], Some(&[0; 4]), [2, 2], r, 0.3, 0.55, 0.5).unwrap();
        assert_eq!(result.restored, result.low);
        assert!(prepared(&src, &[255; 3], None, [2, 2], r, 1., 0.5, 1.).is_err());
    }
}
