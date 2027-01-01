//! Physics- and morphology-based non-skin face color protection (`FaceSkinPaintGuard`).
//!
//! Automatically detects intentional non-skin facial coloration—cosplay cheek whiskers,
//! stage/opera blush, face paint (blue/green/purple/gold/magenta), and painted stickers—so
//! facial blemish removal, de-oil, skin unification, and smoothing never bleach or smear
//! cheek artwork, while preserving 100% efficacy on red acne, pimples, pores, and oil glare.

use super::{DeltaRefiner, RefineCtx};
use crate::retouch::dsp::bilinear;
use crate::retouch::registry::StageId;
use rayon::prelude::*;
use std::sync::LazyLock;

static SRGB_TO_LIN: LazyLock<[f32; 256]> = LazyLock::new(|| {
    std::array::from_fn(|i| {
        let v = i as f32 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    })
});

#[inline]
fn srgb_f32_to_lin(v: f32) -> f32 {
    let idx = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as usize;
    SRGB_TO_LIN[idx.min(255)]
}

#[inline]
fn lab_f(t: f32) -> f32 {
    if t > 0.008856452 {
        t.cbrt()
    } else {
        7.787037 * t + (16.0 / 116.0)
    }
}

/// Convert sRGB `[0..1]` to D65 CIELAB `(L in [0..100], a in [-128..127], b in [-128..127])`.
#[inline]
fn srgb_to_lab(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let lr = srgb_f32_to_lin(r);
    let lg = srgb_f32_to_lin(g);
    let lb = srgb_f32_to_lin(b);
    let x = (0.4124564 * lr + 0.3575761 * lg + 0.1804375 * lb) / 0.95047;
    let y = 0.2126729 * lr + 0.7151522 * lg + 0.0721750 * lb;
    let z = (0.0193339 * lr + 0.1191920 * lg + 0.9503041 * lb) / 1.08883;
    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let denom = e1 - e0;
    if denom.abs() < 1e-6 {
        return if x >= e1 { 1.0 } else { 0.0 };
    }
    let t = ((x - e0) / denom).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn box_blur_sep(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let r = radius as isize;
    let win = (2 * radius + 1) as f32;
    let inv = 1.0 / win;
    for y in 0..h {
        let row = y * w;
        let mut sum = 0.0f32;
        for dx in -r..=r {
            let sx = dx.clamp(0, w as isize - 1) as usize;
            sum += src[row + sx];
        }
        tmp[row] = sum * inv;
        for x in 1..w {
            let remove = (x as isize - r - 1).clamp(0, w as isize - 1) as usize;
            let add = (x as isize + r).clamp(0, w as isize - 1) as usize;
            sum += src[row + add] - src[row + remove];
            tmp[row + x] = sum * inv;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for x in 0..w {
        let mut sum = 0.0f32;
        for dy in -r..=r {
            let sy = dy.clamp(0, h as isize - 1) as usize;
            sum += tmp[sy * w + x];
        }
        out[x] = sum * inv;
        for y in 1..h {
            let remove = (y as isize - r - 1).clamp(0, h as isize - 1) as usize;
            let add = (y as isize + r).clamp(0, h as isize - 1) as usize;
            sum += tmp[add * w + x] - tmp[remove * w + x];
            out[y * w + x] = sum * inv;
        }
    }
    out
}

/// 2-pass separable box blur approximating a smooth Gaussian kernel.
fn smooth_blur_2d(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let b1 = box_blur_sep(src, w, h, radius);
    box_blur_sep(&b1, w, h, radius)
}

/// Separable min-erosion (`erode=true`) or max-dilation (`erode=false`) with square radius `r`.
fn morph_sep_2d(src: &[f32], w: usize, h: usize, radius: usize, erode: bool) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let r = radius as isize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min(w as isize - 1) as usize;
            let mut acc = src[row + x0];
            for sx in (x0 + 1)..=x1 {
                let v = src[row + sx];
                acc = if erode { acc.min(v) } else { acc.max(v) };
            }
            tmp[row + x] = acc;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = (y as isize - r).max(0) as usize;
        let y1 = (y as isize + r).min(h as isize - 1) as usize;
        let row = y * w;
        for x in 0..w {
            let mut acc = tmp[y0 * w + x];
            for sy in (y0 + 1)..=y1 {
                let v = tmp[sy * w + x];
                acc = if erode { acc.min(v) } else { acc.max(v) };
            }
            out[row + x] = acc;
        }
    }
    out
}

/// Isotropic disk geodesic dilation of `seed` gated by `gate`, avoiding axis-aligned square
/// artifacts when region-growing across broad cheek highlights or soft blush gradients.
fn geodesic_dilate_disk(
    seed: &mut [f32],
    gate: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    iters: usize,
) {
    if radius == 0 || iters == 0 || w == 0 || h == 0 {
        return;
    }
    let r = radius as isize;
    let r2 = r * r;
    let mut offsets = Vec::new();
    for dy in -r..=r {
        for dx in -r..=r {
            if dx * dx + dy * dy <= r2 {
                offsets.push((dx, dy));
            }
        }
    }
    let mut next = vec![0.0f32; w * h];
    for _ in 0..iters {
        next.copy_from_slice(seed);
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let i = row + x;
                let g = gate[i];
                if g <= 1e-4 {
                    continue;
                }
                let mut best = seed[i];
                for &(dx, dy) in &offsets {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0 && nx < w as isize && ny >= 0 && ny < h as isize {
                        best = best.max(seed[ny as usize * w + nx as usize]);
                    }
                }
                next[i] = seed[i].max(best * g);
            }
        }
        seed.copy_from_slice(&next);
    }
}

fn percentile_mut(vals: &mut [f32], p: f32) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let k = ((vals.len() - 1) as f32 * p.clamp(0.0, 1.0)).round() as usize;
    let (_, nth, _) = vals.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
    *nth
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PaintGuardMode {
    /// Standard paint/blush guard (`Blemish`, `NeutralGray`, `Textured`).
    PaintOnly,
    /// Preserve small painted ornaments in the optional makeup protection field.
    Makeup,
    /// Preserve detected paint cores under facial plumping.
    PaintCore,
    /// Diffuse redness is a target. Start colour protection from definite pigment.
    Unify,
    /// Legacy `StageId::FaceDeoil` guard (paint + darker chromatic patch guard).
    DeoilLegacy,
    /// Native `QygV21` paint + paint-gap closing guard (no `dark_colored` branch; early-returns
    /// `None` when no coherent paint exists so non-painted portraits remain 100% bit-exact).
    QygV21PaintGap,
}

/// Core `[0..1]` non-skin facial paint / blush / cheek-art protection field computed on a compact
/// `gw x gh` (up to 512px for makeup, 256px otherwise) grid from RGB `[0..1]` and face skin mask `[0..1]`.
fn compute_paint_guard_grid(
    rgb: &[f32],
    mask: &[f32],
    w: usize,
    h: usize,
    mode: PaintGuardMode,
) -> Option<(usize, usize, Vec<f32>)> {
    if w < 32 || h < 32 || rgb.len() != w * h * 3 || mask.len() != w * h {
        return None;
    }
    compute_paint_guard_grid_sampled(
        w,
        h,
        mode,
        |si| [rgb[si * 3], rgb[si * 3 + 1], rgb[si * 3 + 2]],
        |si| mask[si],
    )
}

/// Return the actual confidence plane before quantization or projection.
pub(in crate::retouch) fn makeup_guard_grid(
    rgb: &[f32],
    mask: &[f32],
    w: usize,
    h: usize,
) -> Option<(usize, usize, Vec<f32>)> {
    compute_paint_guard_grid(rgb, mask, w, h, PaintGuardMode::Makeup)
}

fn compute_paint_guard_grid_sampled(
    w: usize,
    h: usize,
    mode: PaintGuardMode,
    sample_rgb: impl Fn(usize) -> [f32; 3],
    sample_mask: impl Fn(usize) -> f32,
) -> Option<(usize, usize, Vec<f32>)> {
    if w < 32 || h < 32 {
        return None;
    }
    let max_dim = w.max(h);
    let limit = if mode == PaintGuardMode::Makeup { 512 } else { 256 };
    let scale = if max_dim > limit { limit as f64 / max_dim as f64 } else { 1.0 };
    let gw = ((w as f64 * scale).round() as usize).clamp(32, limit);
    let gh = ((h as f64 * scale).round() as usize).clamp(32, limit);
    let n = gw * gh;

    let mut l_arr = vec![0.0f32; n];
    let mut a_arr = vec![0.0f32; n];
    let mut b_arr = vec![0.0f32; n];
    let mut c_arr = vec![0.0f32; n];
    let mut hue_arr = vec![0.0f32; n];
    let mut w_skin = vec![0.0f32; n];
    let mut valid_idx = Vec::with_capacity(n / 2);

    let sx = w as f64 / gw as f64;
    let sy = h as f64 / gh as f64;
    for y in 0..gh {
        let y0 = ((y as f64 * sy).floor() as usize).min(h - 1);
        let y1 = (((y + 1) as f64 * sy).ceil() as usize).clamp(y0 + 1, h);
        for x in 0..gw {
            let x0 = ((x as f64 * sx).floor() as usize).min(w - 1);
            let x1 = (((x + 1) as f64 * sx).ceil() as usize).clamp(x0 + 1, w);
            let mut sr = 0.0f32;
            let mut sg = 0.0f32;
            let mut sb = 0.0f32;
            let mut sm = 0.0f32;
            let count = ((y1 - y0) * (x1 - x0)) as f32;
            for py in y0..y1 {
                let row = py * w;
                for px in x0..x1 {
                    let si = row + px;
                    let c = sample_rgb(si);
                    sr += c[0];
                    sg += c[1];
                    sb += c[2];
                    sm += sample_mask(si);
                }
            }
            let inv = 1.0 / count;
            let m = sm * inv;
            let dst_i = y * gw + x;
            let (l, a, b) = srgb_to_lab(sr * inv, sg * inv, sb * inv);
            let c = a.hypot(b);
            l_arr[dst_i] = l;
            a_arr[dst_i] = a;
            b_arr[dst_i] = b;
            c_arr[dst_i] = c;
            hue_arr[dst_i] = b.atan2(a).to_degrees();
            if m > 0.10 {
                w_skin[dst_i] = 1.0;
                if m > 0.35 {
                    valid_idx.push(dst_i);
                }
            }
        }
    }
    if valid_idx.len() < 64 {
        return None;
    }

    // Estimate base skin color from the lower-chroma 55% of actual face skin pixels so heavy
    // blush, face paint, or dense red acne never skew the base skin reference.
    let mut c_skin: Vec<f32> = valid_idx.iter().map(|&i| c_arr[i]).collect();
    let c_thr = percentile_mut(&mut c_skin, 0.55);
    let mut base_l = Vec::with_capacity(valid_idx.len());
    let mut base_a = Vec::with_capacity(valid_idx.len());
    let mut base_b = Vec::with_capacity(valid_idx.len());
    let mut base_c = Vec::with_capacity(valid_idx.len());
    for &i in &valid_idx {
        if c_arr[i] <= c_thr {
            base_l.push(l_arr[i]);
            base_a.push(a_arr[i]);
            base_b.push(b_arr[i]);
            base_c.push(c_arr[i]);
        }
    }
    if base_a.len() < 32 {
        base_l = valid_idx.iter().map(|&i| l_arr[i]).collect();
        base_a = valid_idx.iter().map(|&i| a_arr[i]).collect();
        base_b = valid_idx.iter().map(|&i| b_arr[i]).collect();
        base_c = valid_idx.iter().map(|&i| c_arr[i]).collect();
    }
    let l0 = percentile_mut(&mut base_l, 0.50);
    let a0 = percentile_mut(&mut base_a, 0.50);
    let b0 = percentile_mut(&mut base_b, 0.50);
    let c0 = percentile_mut(&mut base_c, 0.50);
    let hue0 = b0.atan2(a0).to_degrees();

    let mut d_ab = vec![0.0f32; n];
    let mut pink_shift = vec![0.0f32; n];
    let mut non_skin_hue = vec![0.0f32; n];
    let mut nsh_gate = vec![0.0f32; n];

    for i in 0..n {
        let ws = w_skin[i];
        if ws <= 0.0 {
            continue;
        }
        let da = a_arr[i] - a0;
        let db = b_arr[i] - b0;
        let dab = da.hypot(db);
        d_ab[i] = dab;
        pink_shift[i] = (da - 0.65 * db.max(0.0)).max(0.0);

        // 1. Alien non-skin hue strictly outside the human skin + crimson acne band [10°, 78°]
        // (protects blue/cyan/green/yellow-green/purple/violet/magenta face paint without
        // misfiring on inflamed red pimples).
        let hue = hue_arr[i];
        let hue_out = if (10.0..=78.0).contains(&hue) {
            0.0
        } else if (-90.0..10.0).contains(&hue) {
            10.0 - hue
        } else if hue > 78.0 {
            hue - 78.0
        } else {
            90.0
        };
        let hue_out_gate = if (20.0..=72.0).contains(&hue) {
            0.0
        } else if (-90.0..20.0).contains(&hue) {
            20.0 - hue
        } else if hue > 72.0 {
            hue - 72.0
        } else {
            90.0
        };
        non_skin_hue[i] = smoothstep(3.0, 10.0, hue_out)
            * smoothstep(10.0, 17.0, c_arr[i])
            * smoothstep(6.0, 12.0, dab);
        nsh_gate[i] = smoothstep(2.0, 8.0, hue_out_gate) * smoothstep(5.0, 11.0, dab);
    }

    // 2. Coherent cosmetic pink / blush / cheek-whisker strokes and vivid warm paint evaluated
    // directly on the clean area-averaged grid (no extra pre-blur before erosion so tiny skin
    // gaps inside dense cheek acne clusters are never bridged).
    let mut pink_cand = vec![0.0f32; n];
    let mut pink_gate = vec![0.0f32; n];
    let mut vivid_cand = vec![0.0f32; n];
    let mut vivid_gate = vec![0.0f32; n];
    for i in 0..n {
        if w_skin[i] <= 0.0 {
            continue;
        }
        let hue = hue_arr[i];
        let hc = (hue0 - hue).max(0.0);
        let ps = pink_shift[i];
        let mut pc = smoothstep(11.0, 17.5, ps)
            * smoothstep(33.5, 25.5, hue)
            * smoothstep(7.0, 14.0, hc);
        let mut pg = smoothstep(3.0, 8.0, ps)
            * smoothstep(42.0, 34.0, hue)
            * smoothstep(5.0, 11.0, hc);
        let mut vc = smoothstep(20.0, 30.0, d_ab[i]);
        let mut vg = smoothstep(10.0, 18.0, d_ab[i]);
        // Directional warm golden/tungsten lighting or bright specular shine on shadowed cheeks
        // raises L* well above base skin and inflates raw Lab `d_ab` along the natural human
        // warm-skin hue band `[20°, 66°]`. Attenuate warm-skin `vivid_cand`/`vivid_gate` in ALL
        // modes so warm sunlit/tungsten cheek highlights are never mistaken for face paint, while
        // keeping matte/mid-tone paint, pink/crimson blush (`pink_cand`), and alien-hue artwork
        // (`non_skin_hue`) fully protected.
        let spec_lit = if mode == PaintGuardMode::DeoilLegacy {
            smoothstep(3.0, 11.0, l_arr[i] - l0)
        } else {
            smoothstep(6.0, 14.0, l_arr[i] - l0)
        };
        let warm_skin_hue = smoothstep(20.0, 26.0, hue) * smoothstep(66.0, 58.0, hue);
        let warm_lit_keep = 1.0 - warm_skin_hue * spec_lit;
        vc *= warm_lit_keep;
        vg *= 0.20 + 0.80 * warm_lit_keep;
        if matches!(mode, PaintGuardMode::DeoilLegacy | PaintGuardMode::QygV21PaintGap) {
            // De-oil modes also attenuate `pink_cand` on bright specular shine so oil glare
            // sitting on top of blushed cheeks can still be removed cleanly.
            pc *= 1.0 - spec_lit;
            pg *= 1.0 - 0.75 * spec_lit;
        }
        if mode == PaintGuardMode::Makeup {
            // A cast shadow or white specular highlight can be far from the
            // skin reference in a*b* while losing chroma. Only permit compact
            // vivid seeds when there is also a local pigment gain.
            let gain = c_arr[i] - c0;
            // Warm skin shadows can gain saturation along the same hue.
            // Measure the component transverse to the face chroma axis as
            // well. A nearly neutral reference has no reliable axis.
            let axis = a0.hypot(b0);
            let transverse = (a_arr[i] * b0 - b_arr[i] * a0).abs() / axis.max(1.);
            let hue_weight = smoothstep(3.0, 10.0, axis);
            vc *= smoothstep(20.0, 30.0, gain) *
                (1. - hue_weight * (1. - smoothstep(10.0, 18.0, transverse)));
            vg *= smoothstep(10.0, 18.0, gain) *
                (1. - hue_weight * (1. - smoothstep(5.0, 11.0, transverse)));
            non_skin_hue[i] *= smoothstep(3.0, 10.0, gain);
            nsh_gate[i] *= smoothstep(1.0, 6.0, gain);
        }
        pink_cand[i] = pc;
        pink_gate[i] = pg;
        vivid_cand[i] = vc;
        vivid_gate[i] = vg;
    }

    // Morphological erosion (`r ≈ 0.85%` of ROI) destroys isolated pimples & dense acne dots
    // (which have skin gaps between spots) while preserving coherent paint strokes & blush.
    let min_g = gw.min(gh) as f32;
    let er_r = (0.0085 * min_g).round().max(2.0) as usize;
    let step_r = (0.015 * min_g).round().max(3.0) as usize;

    // A weak warm-colour seed can grow over a whole flushed cheek. For
    // unification require a coherent core at the existing saturation point,
    // but keep the soft gates that recover its blended edges.
    let seed = |lo, hi, v| {
        if mode == PaintGuardMode::Unify && v < hi {
            0.0
        } else {
            smoothstep(lo, hi, v)
        }
    };
    let mut pink_seed: Vec<f32> = morph_sep_2d(&pink_cand, gw, gh, er_r, true)
        .into_iter()
        .map(|v| seed(0.15, 0.45, v))
        .collect();
    let any_pink = pink_seed.iter().any(|&v| v > 1e-3);
    if any_pink {
        geodesic_dilate_disk(&mut pink_seed, &pink_gate, gw, gh, step_r, 4);
    }

    // A painted dot can disappear in the general acne-scale erosion. For
    // vivid pigment only, use the same compact spatial seed as thin strokes.
    let vivid_r = if mode == PaintGuardMode::Makeup { 1 } else { er_r };
    let mut vivid_seed: Vec<f32> = morph_sep_2d(&vivid_cand, gw, gh, vivid_r, true)
        .into_iter()
        .map(|v| seed(0.20, 0.50, v))
        .collect();
    let any_vivid = vivid_seed.iter().any(|&v| v > 1e-3);
    if any_vivid {
        geodesic_dilate_disk(&mut vivid_seed, &vivid_gate, gw, gh, step_r, 3);
    }

    // 1px erosion on alien hues suppresses 1px chromatic aberration speckles while preserving
    // even thin painted lines/stars, then geodesic dilation restores exact stroke edges.
    let mut nsh_seed: Vec<f32> = morph_sep_2d(&non_skin_hue, gw, gh, 1, true)
        .into_iter()
        .map(|v| smoothstep(0.15, 0.45, v))
        .collect();
    let any_nsh = nsh_seed.iter().any(|&v| v > 1e-3);
    if any_nsh {
        geodesic_dilate_disk(&mut nsh_seed, &nsh_gate, gw, gh, step_r, 3);
    }

    if !any_pink && !any_vivid && !any_nsh && mode != PaintGuardMode::DeoilLegacy {
        return None;
    }

    let mut raw = vec![0.0f32; n];
    let mut any_nonzero = false;
    if mode == PaintGuardMode::QygV21PaintGap {
        let mut paint = vec![0.0f32; n];
        for i in 0..n {
            if w_skin[i] > 0.0 {
                paint[i] = nsh_seed[i].max(pink_seed[i]).max(vivid_seed[i]) * w_skin[i];
            }
        }
        // Morphological closing bridges ONLY narrow non-specular skin strips trapped between
        // adjacent paint strokes (e.g. cosplay cheek whiskers) without expanding outward into
        // genuine nose/forehead highlights.
        let close_r = (0.045 * min_g).round().max(4.0) as usize;
        let closed = morph_sep_2d(
            &morph_sep_2d(&paint, gw, gh, close_r, false),
            gw,
            gh,
            close_r,
            true,
        );
        for i in 0..n {
            if w_skin[i] <= 0.0 {
                continue;
            }
            let non_glare = 1.0 - smoothstep(10.0, 16.0, l_arr[i] - l0);
            let g = paint[i].max(closed[i] * non_glare * w_skin[i]);
            if g > 1e-4 {
                any_nonzero = true;
                raw[i] = g;
            }
        }
    } else {
        for i in 0..n {
            if w_skin[i] <= 0.0 {
                continue;
            }
            let mut g = nsh_seed[i].max(pink_seed[i]).max(vivid_seed[i]);
            if mode == PaintGuardMode::DeoilLegacy {
                // Physically, oil specular glare increases luminance and reduces chroma. A patch
                // strictly darker AND more chromatic than base skin cannot be oil glare.
                let dark_colored =
                    smoothstep(-3.0, -10.0, l_arr[i] - l0) * smoothstep(6.0, 14.0, c_arr[i] - c0);
                g = g.max(dark_colored);
            }
            if g > 1e-4 {
                any_nonzero = true;
                raw[i] = g;
            }
        }
    }
    if !any_nonzero {
        return None;
    }
    // Gentle boundary halo + soft feather so crisp paint fringes stay seamlessly intact.
    let halo_r = match mode {
        PaintGuardMode::QygV21PaintGap => (0.008 * min_g).round().max(1.0) as usize,
        _ => (0.005 * min_g).round().max(1.0) as usize,
    };
    let dilated = morph_sep_2d(&raw, gw, gh, halo_r, false);
    let soft_r = match mode {
        PaintGuardMode::DeoilLegacy => (0.025 * min_g).round().max(4.0) as usize,
        PaintGuardMode::QygV21PaintGap => (0.012 * min_g).round().max(2.0) as usize,
        PaintGuardMode::PaintOnly
        | PaintGuardMode::Makeup
        | PaintGuardMode::PaintCore
        | PaintGuardMode::Unify => {
            (0.010 * min_g).round().max(2.0) as usize
        }
    };
    let mut guard = smooth_blur_2d(&dilated, gw, gh, soft_r);
    for i in 0..n {
        // Keep detected paint opaque under forehead/cheek highlights.
        // Only the outward edge needs feathering.
        if matches!(mode, PaintGuardMode::PaintCore | PaintGuardMode::Unify) {
            guard[i] = guard[i].max(dilated[i]);
        }
        guard[i] = (guard[i] * w_skin[i]).clamp(0.0, 1.0);
    }
    if mode == PaintGuardMode::Makeup && any_vivid {
        // Preserve the coherent saturated core through edge interpolation.
        // A soft halo alone would dilute a small forehead ornament.
        let solid = morph_sep_2d(&vivid_seed, gw, gh, halo_r, false);
        for i in 0..n {
            guard[i] = guard[i].max(solid[i] * w_skin[i]);
        }
    }
    Some((gw, gh, guard))
}

/// Attenuate an RGB8 ROI skin mask (`0..=255`) over detected non-skin cheek paint / blush
/// strokes so native face-smoothing stages (`SkinDbStage`) never bleach or smear makeup artwork.
pub(crate) fn attenuate_rgb_u8_mask_u8_for_paint(
    src_rgb_u8: &[u8],
    w: usize,
    h: usize,
    mask_u8: &mut [u8],
) {
    if w < 32 || h < 32 || src_rgb_u8.len() != w * h * 3 || mask_u8.len() != w * h {
        return;
    }
    let inv255 = 1.0f32 / 255.0;
    let Some((gw, gh, guard)) = compute_paint_guard_grid_sampled(
        w,
        h,
        PaintGuardMode::PaintOnly,
        |si| {
            [
                f32::from(src_rgb_u8[si * 3]) * inv255,
                f32::from(src_rgb_u8[si * 3 + 1]) * inv255,
                f32::from(src_rgb_u8[si * 3 + 2]) * inv255,
            ]
        },
        |si| f32::from(mask_u8[si]) * inv255,
    ) else {
        return;
    };
    let sx = gw as f64 / w as f64;
    let sy = gh as f64 / h as f64;
    mask_u8
        .par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) * sy - 0.5).clamp(0.0, (gh - 1) as f64);
            for (x, m) in row.iter_mut().enumerate() {
                if *m == 0 {
                    continue;
                }
                let fx = ((x as f64 + 0.5) * sx - 0.5).clamp(0.0, (gw - 1) as f64);
                let g = bilinear(fx, fy, gw, gh, |px, py| guard[py * gw + px]).clamp(0.0, 1.0);
                if g > 1e-4 {
                    *m = (f32::from(*m) * (1.0 - g)).round().clamp(0.0, 255.0) as u8;
                }
            }
        });
}

/// Attenuate an sRGB f32 `[0..1]` ROI skin mask (`0..=255`) over detected non-skin cheek paint /
/// blush strokes so GPU HLF and Moisturize face masks protect blush and cosplay makeup.
pub(crate) fn attenuate_rgb_f32_mask_u8_for_paint(
    src_rgb_f32: &[f32],
    w: usize,
    h: usize,
    mask_u8: &mut [u8],
) {
    if w < 32 || h < 32 || src_rgb_f32.len() != w * h * 3 || mask_u8.len() != w * h {
        return;
    }
    let inv255 = 1.0f32 / 255.0;
    let Some((gw, gh, guard)) = compute_paint_guard_grid_sampled(
        w,
        h,
        PaintGuardMode::PaintOnly,
        |si| {
            [
                src_rgb_f32[si * 3],
                src_rgb_f32[si * 3 + 1],
                src_rgb_f32[si * 3 + 2],
            ]
        },
        |si| f32::from(mask_u8[si]) * inv255,
    ) else {
        return;
    };
    let sx = gw as f64 / w as f64;
    let sy = gh as f64 / h as f64;
    for y in 0..h {
        let fy = ((y as f64 + 0.5) * sy - 0.5).clamp(0.0, (gh - 1) as f64);
        let row = &mut mask_u8[y * w..(y + 1) * w];
        for (x, m) in row.iter_mut().enumerate() {
            if *m == 0 {
                continue;
            }
            let fx = ((x as f64 + 0.5) * sx - 0.5).clamp(0.0, (gw - 1) as f64);
            let g = bilinear(fx, fy, gw, gh, |px, py| guard[py * gw + px]).clamp(0.0, 1.0);
            if g > 1e-4 {
                *m = (f32::from(*m) * (1.0 - g)).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

/// Attenuate native `QygV21` full-resolution ROI residual (`[-1, 1]` scale) over detected
/// non-skin cheek paint / blush strokes and narrow non-specular skin gaps trapped between them.
/// Returns immediately with zero modification whenever no coherent paint is present.
pub(crate) fn attenuate_qyg_v21_paint_gap_residual(
    src_rgb_u8: &[u8],
    mask_u8: &[u8],
    w: usize,
    h: usize,
    residual: &mut [f32],
) {
    if w < 32
        || h < 32
        || src_rgb_u8.len() != w * h * 3
        || mask_u8.len() != w * h
        || residual.len() != w * h * 3
    {
        return;
    }
    let inv255 = 1.0f32 / 255.0;
    let Some((gw, gh, guard)) = compute_paint_guard_grid_sampled(
        w,
        h,
        PaintGuardMode::QygV21PaintGap,
        |si| {
            [
                f32::from(src_rgb_u8[si * 3]) * inv255,
                f32::from(src_rgb_u8[si * 3 + 1]) * inv255,
                f32::from(src_rgb_u8[si * 3 + 2]) * inv255,
            ]
        },
        |si| f32::from(mask_u8[si]) * inv255,
    ) else {
        return;
    };
    let sx = gw as f64 / w as f64;
    let sy = gh as f64 / h as f64;
    residual
        .par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) * sy - 0.5).clamp(0.0, (gh - 1) as f64);
            for x in 0..w {
                let fx = ((x as f64 + 0.5) * sx - 0.5).clamp(0.0, (gw - 1) as f64);
                let g = bilinear(fx, fy, gw, gh, |px, py| guard[py * gw + px]).clamp(0.0, 1.0);
                if g > 1e-4 {
                    let keep = 1.0 - g;
                    let i = x * 3;
                    row[i] *= keep;
                    row[i + 1] *= keep;
                    row[i + 2] *= keep;
                }
            }
        });
}

fn attenuate_roi_delta_with_guard(
    ctx: &RefineCtx<'_>,
    delta_512: &mut [f32],
    mode: PaintGuardMode,
) {
    let edge = ctx.edge;
    let Some((gw, gh, guard)) =
        compute_paint_guard_grid(ctx.input_px, ctx.mask_px, edge, edge, mode)
    else {
        return;
    };
    // The affine colour field is resampled again on the way to the canvas.
    // Keep its bilinear neighbours out of a protected paint stroke.
    let guard = if mode == PaintGuardMode::Unify {
        morph_sep_2d(&guard, gw, gh, 1, false)
    } else {
        guard
    };
    let sx = gw as f64 / edge as f64;
    let sy = gh as f64 / edge as f64;
    delta_512
        .par_chunks_exact_mut(edge * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let fy = ((y as f64 + 0.5) * sy - 0.5).clamp(0.0, (gh - 1) as f64);
            for x in 0..edge {
                let fx = ((x as f64 + 0.5) * sx - 0.5).clamp(0.0, (gw - 1) as f64);
                let g = bilinear(fx, fy, gw, gh, |px, py| guard[py * gw + px]).clamp(0.0, 1.0);
                if g > 1e-4 {
                    let keep = 1.0 - g;
                    let i = x * 3;
                    row[i] *= keep;
                    row[i + 1] *= keep;
                    row[i + 2] *= keep;
                }
            }
        });
}

/// Attenuate a full-frame `FaceSkin` mask (`NeutralGray` / `Textured`) over detected non-skin
/// painted cheek art / blush within each detected face ROI bbox so smoothing never smears artwork.
pub(crate) fn attenuate_face_skin_mask_for_paint(
    base_rgba: &[u8],
    width: usize,
    height: usize,
    face_rois: &[[u32; 4]],
    origin: [u32; 2],
    face_mask: &mut [f32],
) {
    if width == 0
        || height == 0
        || base_rgba.len() != width * height * 4
        || face_mask.len() != width * height
    {
        return;
    }
    let inv255 = 1.0f32 / 255.0;
    for &full_rect in face_rois {
        let l = full_rect[0].saturating_sub(origin[0]) as usize;
        let t = full_rect[1].saturating_sub(origin[1]) as usize;
        let r = full_rect[2].saturating_sub(origin[0]).min(width as u32) as usize;
        let b = full_rect[3].saturating_sub(origin[1]).min(height as u32) as usize;
        if r <= l || b <= t {
            continue;
        }
        let rw = r - l;
        let rh = b - t;
        if rw < 32 || rh < 32 {
            continue;
        }
        let mut roi_rgb = vec![0.0f32; rw * rh * 3];
        let mut roi_mask = vec![0.0f32; rw * rh];
        for y in 0..rh {
            let src_row = (t + y) * width + l;
            let dst_row = y * rw;
            for x in 0..rw {
                let si = src_row + x;
                let di = dst_row + x;
                roi_rgb[di * 3] = base_rgba[si * 4] as f32 * inv255;
                roi_rgb[di * 3 + 1] = base_rgba[si * 4 + 1] as f32 * inv255;
                roi_rgb[di * 3 + 2] = base_rgba[si * 4 + 2] as f32 * inv255;
                roi_mask[di] = face_mask[si];
            }
        }
        let Some((gw, gh, guard)) =
            compute_paint_guard_grid(&roi_rgb, &roi_mask, rw, rh, PaintGuardMode::PaintOnly)
        else {
            continue;
        };
        let sx = gw as f64 / rw as f64;
        let sy = gh as f64 / rh as f64;
        for y in 0..rh {
            let fy = ((y as f64 + 0.5) * sy - 0.5).clamp(0.0, (gh - 1) as f64);
            let dst_row = (t + y) * width + l;
            for x in 0..rw {
                let fx = ((x as f64 + 0.5) * sx - 0.5).clamp(0.0, (gw - 1) as f64);
                let g = bilinear(fx, fy, gw, gh, |px, py| guard[py * gw + px]).clamp(0.0, 1.0);
                if g > 1e-4 {
                    face_mask[dst_row + x] *= 1.0 - g;
                }
            }
        }
    }
}

/// Refiner for `StageId::FaceSkinUnify` and `StageId::Plump`: preserves non-skin cheek paint /
/// blush / cosplay artwork without touching acne, spots, pores, or nose highlights.
pub(crate) struct FaceSkinPaintGuardRefiner;

impl DeltaRefiner for FaceSkinPaintGuardRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        let mode = if ctx.stage == StageId::FaceSkinUnify {
            PaintGuardMode::Unify
        } else {
            PaintGuardMode::PaintCore
        };
        attenuate_roi_delta_with_guard(ctx, delta_512, mode);
        None
    }
}

/// Refiner for `StageId::FaceDeoil` (de-oil): preserves non-skin cheek paint / blush AND matte colored
/// dark patches while keeping full specular highlight removal.
pub(crate) struct DeoilSpecularGuardRefiner;

impl DeltaRefiner for DeoilSpecularGuardRefiner {
    fn refine(&self, ctx: &RefineCtx<'_>, delta_512: &mut [f32]) -> Option<Vec<f32>> {
        attenuate_roi_delta_with_guard(ctx, delta_512, PaintGuardMode::DeoilLegacy);
        None
    }
}
