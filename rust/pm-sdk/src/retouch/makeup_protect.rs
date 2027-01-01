use crate::retouch::features::Context;
use crate::retouch::registry::{
    is_makeup_protected_stage, stage_exec_pos, StageId, COUNT, EXEC_ORDER, MAKEUP_PROTECT_ANCHOR,
};
use pm_ai::analyzer::PhotoAnalysis;
use rayon::prelude::*;

/// Silver pendants and dark painted chains can cross the forehead. The parser
/// often assigns their tips to skin. Require an elongated, connected ridge
/// anchored to hair or headwear. Keep the two polarities separate so a dark
/// border cannot connect unrelated highlights across a patch of skin.
fn protect_trim(
    rgb: &[f32],
    [w, h]: [usize; 2],
    hair: impl Fn(usize, usize) -> bool,
    mut protect: impl FnMut(usize, usize),
) {
    use super::dsp::smoothstep;
    let r = ((w.min(h) as f32 * 0.015).round() as usize).max(2);
    let mut ridges = vec![0u8; w * h];
    let channels = |i: usize| {
        let p = &rgb[i * 3..][..3];
        [
            p[0].min(p[1]).min(p[2]) * 255.,
            p[0].max(p[1]).max(p[2]) * 255.,
        ]
    };
    for bright in [true, false] {
        let value = |i| {
            let [low, high] = channels(i);
            if bright {
                low
            } else {
                255. - high
            }
        };
        for y in r..h - r {
            for x in r..w - r {
                let i = y * w + x;
                let [low, high] = channels(i);
                let mut neutral = smoothstep(64., 20., high - low);
                if bright {
                    neutral *= smoothstep(128., 192., low);
                }
                if neutral <= 0.2 {
                    continue;
                }
                let center = if bright { low } else { 255. - high };
                let ridge = [r, r * w, r * (w + 1), r * (w - 1)]
                    .into_iter()
                    .map(|d| center - value(i - d).max(value(i + d)))
                    .fold(0., f32::max);
                // A fine dark connector can be lower contrast than a bright
                // metal edge. Require greater elongation of the whole chain.
                let contrast = if bright {
                    smoothstep(8., 32., ridge)
                } else {
                    smoothstep(4., 16., ridge)
                };
                if neutral * contrast > 0.2 {
                    ridges[i] = if ridge > 64. { 2 } else { 1 };
                }
            }
        }
        mark_connected_trim(&mut ridges, [w, h], r, bright, &hair, &mut protect);
    }
}

fn mark_connected_trim(
    ridges: &mut [u8],
    [w, h]: [usize; 2],
    r: usize,
    bright: bool,
    hair: impl Fn(usize, usize) -> bool,
    mut protect: impl FnMut(usize, usize),
) {
    debug_assert_eq!(ridges.len(), w * h);
    let mut run = Vec::new();
    for start in 0..ridges.len() {
        if ridges[start] == 0 {
            continue;
        }
        let mut strong = usize::from(ridges[start] == 2);
        ridges[start] = 0;
        run.clear();
        run.push(start);
        let (mut left, mut top, mut right, mut bottom) = (w, h, 0, 0);
        let mut j = 0;
        while j < run.len() {
            let i = run[j];
            j += 1;
            let (x, y) = (i % w, i / w);
            left = left.min(x);
            right = right.max(x);
            top = top.min(y);
            bottom = bottom.max(y);
            // Candidates have at least r pixels of border on every side.
            for offset in [1, w - 1, w, w + 1] {
                for k in [i - offset, i + offset] {
                    let c = std::mem::take(&mut ridges[k]);
                    if c != 0 {
                        strong += usize::from(c == 2);
                        run.push(k);
                    }
                }
            }
        }
        let span = (right - left).max(bottom - top) + 1;
        let (min_aspect, denominator) = if bright { (3, 2) } else { (5, 3) };
        if span < 4 * r || span * span < min_aspect * run.len() || strong * denominator < run.len()
        {
            continue;
        }
        let contacts = run
            .iter()
            .filter(|&&i| {
                let (x, y) = (i % w, i / w);
                (y - r..=y + r).any(|v| (x - r..=x + r).any(|u| hair(u, v)))
            })
            .take(r)
            .count();
        if contacts < r {
            continue;
        }
        // Include the bilinear footprint, independent of the line length.
        for &i in &run {
            let (x, y) = (i % w, i / w);
            for v in y - 1..=y + 1 {
                for u in x - 1..=x + 1 {
                    protect(u, v);
                }
            }
        }
    }
}

/// No dedicated makeup segmentation model is shipped. Use the existing
/// per-face Lab paint guard when a decoded image is available. Its confidence
/// depends on the subject's skin and coherent strokes, not just anatomy.
pub(crate) fn makeup_field(
    analysis: &PhotoAnalysis,
    active_face: f32,
    decoded: Option<&pm_engine::DecodedImage>,
) -> Vec<f32> {
    use pm_render_contract::semantics::LocalToneSemantic;
    let Some(decoded) = decoded else {
        return build_makeup_protect_proxy(analysis, active_face);
    };
    let (pw, ph) = (
        analysis.proxy_width as usize,
        analysis.proxy_height as usize,
    );
    let mut field = vec![0.0f32; pw * ph];
    let Some(bank) = analysis.bank() else {
        return field;
    };
    let sx = pw as f32 / analysis.source_width.max(1) as f32;
    let sy = ph as f32 / analysis.source_height.max(1) as f32;
    for (slot, fid) in analysis
        .slot_faces()
        .into_iter()
        .take(bank.slots())
        .enumerate()
    {
        if active_face >= 0. && fid != active_face as i32 {
            continue;
        }
        let Some(face) = analysis.context.faces.get(fid as usize) else {
            continue;
        };
        let mut bounds = face.bbox;
        if let Some(lm) = face
            .landmarks_194
            .as_deref()
            .filter(|lm| lm.len() == 194 || lm.len() == 142)
        {
            bounds = [
                f32::INFINITY,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NEG_INFINITY,
            ];
            for &[x, y] in lm {
                bounds[0] = bounds[0].min(x);
                bounds[1] = bounds[1].min(y);
                bounds[2] = bounds[2].max(x);
                bounds[3] = bounds[3].max(y);
            }
        }
        if !bounds.iter().all(|v| v.is_finite()) {
            continue;
        }
        let [x0, y0, x1, y1] = bounds;
        let (l, t, r, b) = (
            (x0 * sx) as i32,
            (y0 * sy) as i32,
            (x1 * sx) as i32,
            (y1 * sy) as i32,
        );
        let clip_x = |v: i32| v.clamp(0, pw as i32) as usize;
        let clip_y = |v: i32| v.clamp(0, ph as i32) as usize;
        let pad = (clip_x(r).saturating_sub(clip_x(l)) as f32 * 0.1) as i32 + 2;
        let (l, t, r, b) = (
            clip_x(l.saturating_sub(pad)),
            clip_y(t.saturating_sub(pad)),
            clip_x(r.saturating_add(pad)),
            clip_y(b.saturating_add(pad)),
        );
        let (w, h) = (r.saturating_sub(l), b.saturating_sub(t));
        if w < 32 || h < 32 {
            continue;
        }
        let Some(rgb) = crate::masks::sample_decoded_srgb_f32_crop(decoded, pw, ph, l, t, w, h)
        else {
            continue;
        };
        // FaceSkin includes ears. Keep warm ear edges and the background
        // outside the 194-point face outline out of the pigment statistics.
        let mut support = vec![255; w * h];
        if let Some(lm) = face
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() == 194 && p.iter().flatten().all(|v| v.is_finite()))
        {
            let contour = lm[pm_ai::anatomy::lm194::OUTER_CONTOUR]
                .iter()
                .map(|&[x, y]| [x * sx - l as f32, y * sy - t as f32])
                .collect::<Vec<_>>();
            support.fill(0);
            crate::masks::hlf::fill_polygon_u8(&mut support, w, h, &contour, 255);
        }
        let mut skin = Vec::with_capacity(w * h);
        for y in t..b {
            for x in l..r {
                let raw = bank.slot(y * pw + x, slot)[LocalToneSemantic::FaceSkin.as_usize()];
                skin.push(f32::from(raw.min(support[skin.len()])) / 255.);
            }
        }
        protect_trim(
            &rgb,
            [w, h],
            |x, y| {
                let i = (t + y) * pw + l + x;
                bank.slot(i, slot)[LocalToneSemantic::Hair.as_usize()] >= 128
                    || analysis
                        .hat_mask
                        .as_ref()
                        .and_then(|m| m.get(i))
                        .is_some_and(|&v| v >= 128)
            },
            |x, y| {
                if support[y * w + x] != 0 && skin[y * w + x] > 0. {
                    field[(t + y) * pw + l + x] = 1.;
                }
            },
        );
        let Some((gw, gh, mut confidence)) =
            crate::retouch::refiners::face_skin_guard::makeup_guard_grid(&rgb, &skin, w, h)
        else {
            continue;
        };
        // Quantize the foreground plane before bilinear projection. Never
        // threshold the interpolated edge or divide by tiny skin probabilities.
        for p in &mut confidence {
            *p = if *p < 0.2 {
                0.
            } else if *p > 0.95 {
                255.
            } else {
                (*p * 255.).trunc()
            };
        }
        for y in 0..h {
            let fy = (y as f64 + 0.5) * gh as f64 / h as f64 - 0.5;
            for x in 0..w {
                if support[y * w + x] == 0 {
                    continue;
                }
                let fx = (x as f64 + 0.5) * gw as f64 / w as f64 - 0.5;
                let m = super::dsp::bilinear(fx, fy, gw, gh, |u, v| confidence[v * gw + u]).round()
                    / 255.;
                let dst = &mut field[(t + y) * pw + l + x];
                // Sequential restores to the same entry compose through transmittance.
                *dst += (1. - *dst) * m;
            }
        }
    }
    field
}

/// Legacy semantic-only fallback for analysis handles without decoded pixels.
pub(crate) fn build_makeup_protect_proxy(analysis: &PhotoAnalysis, active_face: f32) -> Vec<f32> {
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    let mut out = vec![0.0f32; pw * ph];
    let Some(bank) = analysis.bank() else {
        return out;
    };
    let faces = analysis.slot_faces();
    let mut hard = vec![0.0f32; pw * ph];
    for slot in 0..bank.slots() {
        if active_face >= 0.0 && faces[slot] != active_face as i32 {
            continue;
        }
        for i in crate::masks::slot_pixels(bank, pw, slot) {
            let pixel = bank.slot(i, slot);
            let p = pm_render_contract::semantics::FACE_PROTECTION
                .into_iter()
                .map(|sem| pixel[sem.as_usize()])
                .max()
                .unwrap_or(0);
            hard[i] = hard[i].max(p as f32 / 255.0);
        }
    }
    let rad = 3isize;
    for y in 0..ph {
        for x in 0..pw {
            let mut m = 0.0f32;
            let y0 = (y as isize - rad).max(0) as usize;
            let y1 = (y as isize + rad).min(ph as isize - 1) as usize;
            let x0 = (x as isize - rad).max(0) as usize;
            let x1 = (x as isize + rad).min(pw as isize - 1) as usize;
            for ny in y0..=y1 {
                for nx in x0..=x1 {
                    m = m.max(hard[ny * pw + nx]);
                }
            }
            out[y * pw + x] = m.clamp(0.0, 1.0);
        }
    }

    let sx = pw as f32 / (analysis.source_width.max(1) as f32);
    let sy = ph as f32 / (analysis.source_height.max(1) as f32);
    for (fid, face) in analysis.context.faces.iter().enumerate() {
        if active_face >= 0.0 && fid as i32 != active_face as i32 {
            continue;
        }
        let Some(regions) = face.regions else {
            continue;
        };
        let mut add_ellipse = |cx: f32,
                               cy: f32,
                               rx: f32,
                               ry: f32,
                               peak: f32,
                               falloff: f32,
                               max_y_fade: Option<(f32, f32)>| {
            if rx <= 1.0 || ry <= 1.0 {
                return;
            }
            let x0 = ((cx - rx * 1.8).floor() as isize).max(0) as usize;
            let x1 = ((cx + rx * 1.8).ceil() as isize).min(pw as isize - 1) as usize;
            let y0 = ((cy - ry * 1.8).floor() as isize).max(0) as usize;
            let y1_raw = (cy + ry * 1.8).ceil() as isize;
            let y1 = match max_y_fade {
                Some((limit_y, _)) => y1_raw.min(limit_y.ceil() as isize),
                None => y1_raw,
            }
            .clamp(0, ph as isize - 1) as usize;
            for py in y0..=y1 {
                let y_center = py as f32 + 0.5;
                let above = if let Some((limit_y, fade_span)) = max_y_fade {
                    if y_center >= limit_y {
                        continue;
                    }
                    ((limit_y - y_center) / fade_span).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let dy = (y_center - cy) / ry;
                for px in x0..=x1 {
                    let dx = (px as f32 + 0.5 - cx) / rx;
                    let d2 = dx * dx + dy * dy;
                    if d2 < 3.2 {
                        let w = peak * (-d2 * falloff).exp() * above;
                        let dst = &mut out[py * pw + px];
                        if w > *dst {
                            *dst = w;
                        }
                    }
                }
            }
        };

        let el = regions.eye_l;
        let er = regions.eye_r;
        for [ex, ey, er_src] in [el, er] {
            if er_src > 0.0 {
                // Clamp the upper-eyelid eyeshadow halo above the eye midline so it never spills
                // downward into the under-eye dark-circle / eyebag zone (`Hyq` / `Qyd`).
                let cx = ex * sx;
                let cy = (ey - 0.58 * er_src) * sy;
                add_ellipse(
                    cx,
                    cy,
                    er_src * 1.55 * sx,
                    er_src * 0.95 * sy,
                    0.94,
                    1.15,
                    Some((ey * sy, (er_src * 0.18 * sy).max(1.0))),
                );
            }
        }
        if el[2] > 0.0 && er[2] > 0.0 {
            let dx_e = er[0] - el[0];
            let dy_e = er[1] - el[1];
            let inter_eye = dx_e.hypot(dy_e).max(1.0);
            let ex = [dx_e / inter_eye, dy_e / inter_eye];
            let mut ey = [-ex[1], ex[0]];
            if regions.mouth[2] > 0.0 && regions.mouth[3] > 0.0 {
                let mid = [0.5 * (el[0] + er[0]), 0.5 * (el[1] + er[1])];
                // `FaceRegions::mouth` is `[cx, cy, rx, ry]` (center + half-extents).
                let mouth = [regions.mouth[0], regions.mouth[1]];
                if (mouth[0] - mid[0]) * ey[0] + (mouth[1] - mid[1]) * ey[1] < 0.0 {
                    ey = [-ey[0], -ey[1]];
                }
            } else if ey[1] < 0.0 {
                ey = [-ey[0], -ey[1]];
            }
            // Center blush ovals on the outer cheekbone below the dark-circle zone (d_rel >= 0.74)
            // so makeup_protect guards cheek blush without suppressing under-eye dark-circle removal.
            let rx_c = inter_eye * 0.36;
            let ry_c = inter_eye * 0.28;
            let lx = (el[0] - 0.30 * inter_eye * ex[0] + 0.68 * inter_eye * ey[0]) * sx;
            let ly = (el[1] - 0.30 * inter_eye * ex[1] + 0.68 * inter_eye * ey[1]) * sy;
            let rx_p = (er[0] + 0.30 * inter_eye * ex[0] + 0.68 * inter_eye * ey[0]) * sx;
            let ry_p = (er[1] + 0.30 * inter_eye * ex[1] + 0.68 * inter_eye * ey[1]) * sy;
            add_ellipse(lx, ly, rx_c * sx, ry_c * sy, 0.90, 1.50, None);
            add_ellipse(rx_p, ry_p, rx_c * sx, ry_c * sy, 0.90, 1.50, None);
        }
    }
    out
}

/// The acne/mole pair has its own entry image, separate from the later face group.
/// Boundaries are visited even if the last stage in a group is disabled.
pub(super) fn ends_group(stage: usize) -> bool {
    stage == StageId::FaceMole.index() || stage == MAKEUP_PROTECT_ANCHOR.index()
}

#[derive(Default)]
pub(super) struct GroupRestore {
    // Empty means this group starts at the original base. Otherwise save only
    // the current working extent (a strip on the streaming path).
    entry: Option<Vec<u8>>,
}

impl GroupRestore {
    pub(super) fn pending(&self) -> bool {
        self.entry.is_some()
    }

    /// Called before an active stage. The entry stays fixed between face edits.
    pub(super) fn begin(
        &mut self,
        stage: usize,
        strengths: &[f32; COUNT],
        ctx: Option<&Context>,
        rgb: &[f32],
    ) {
        if self.pending()
            || !is_makeup_protected_stage(stage)
            || !ctx.is_some_and(Context::is_makeup_protect_enabled)
        {
            return;
        }
        let prior = EXEC_ORDER[..stage_exec_pos(stage)]
            .iter()
            .any(|&s| strengths[s] != 0.);
        let mut entry = Vec::new();
        if prior {
            entry.resize(rgb.len() / 3 * 4, 0);
            entry
                .par_chunks_mut(8192 * 4)
                .zip(rgb.par_chunks(8192 * 3))
                .for_each(|(dst, src)| {
                    for (p, q) in dst.chunks_exact_mut(4).zip(src.chunks_exact(3)) {
                        for c in 0..3 {
                            p[c] = (q[c] * 255.).round() as u8;
                        }
                    }
                });
        }
        self.entry = Some(entry);
    }

    pub(super) fn finish(
        &mut self,
        stage: usize,
        ctx: Option<&Context>,
        rgb: &mut [f32],
        base: &[u8],
        width: usize,
        [x0, y0]: [usize; 2],
    ) {
        if !ends_group(stage) {
            return;
        }
        let (Some(entry), Some(ctx)) = (self.entry.take(), ctx) else {
            return;
        };
        let pre = if entry.is_empty() { base } else { &entry };
        if [x0, y0] == [0, 0] {
            apply_global_makeup_restore(rgb, pre, width, rgb.len() / (width * 3), ctx);
        } else {
            for (dy, (row, src)) in rgb
                .chunks_exact_mut(width * 3)
                .zip(pre.chunks_exact(width * 4))
                .enumerate()
            {
                apply_global_makeup_restore_row(row, src, [x0, y0 + dy], width, ctx);
            }
        }
    }
}

/// Restore the group entry pixels in the same byte domain as the SIMD RGB mix.
/// Preserve the exact source at full coverage: a residual negative LSB on an
/// opaque decoration is visible in the byte-exact protected-region check.
#[inline]
fn apply_global_makeup_restore_row(
    row_rgb: &mut [f32],
    row_base_rgba: &[u8],
    [x0, y]: [usize; 2],
    width: usize,
    context: &Context,
) {
    let ox = context.origin[0] as f64 + x0 as f64;
    let py = context.origin[1] as f64 + y as f64;
    for x in 0..width {
        let m = (context.makeup_protection(ox + x as f64, py) * 255.).round() as u8;
        if m == 0 {
            continue;
        }
        let m = if m == 255 { 256 } else { u32::from(m) };
        for c in 0..3 {
            let post = &mut row_rgb[x * 3 + c];
            let p = u32::from((*post * 255.).round() as u8);
            let b = u32::from(row_base_rgba[x * 4 + c]);
            if p != b {
                *post = (((256 - m) * p + m * b) >> 8) as f32 / 255.;
            }
        }
    }
}

/// Restore one completed group against its own entry, without touching image alpha.
pub(crate) fn apply_global_makeup_restore(
    rgb: &mut [f32],
    base_rgba: &[u8],
    width: usize,
    height: usize,
    context: &Context,
) {
    if !context.is_makeup_protect_enabled() {
        return;
    }
    debug_assert_eq!(rgb.len(), width * height * 3);
    debug_assert_eq!(base_rgba.len(), width * height * 4);
    rgb.par_chunks_exact_mut(width * 3)
        .zip(base_rgba.par_chunks_exact(width * 4))
        .enumerate()
        .for_each(|(y, (row_rgb, row_base))| {
            apply_global_makeup_restore_row(row_rgb, row_base, [0, y], width, context);
        });
}
