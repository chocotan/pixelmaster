//! Fused `#76b` Hair Color Selection + `#37c` Skin Tone Eyedropper overlay pass
//! and the `#37c` 64×64 ROI `>0.3` skin-mask color sampler.

use super::palettes::{rgb_to_luma_rec601, smoothstep, HAIR_COLOR_TARGETS, HAIR_PRESET_MAX};
use super::semantic_cache::{
    plane_bilinear_coords, sample_planes_at, sample_planes_masked_at, CachedSemanticBounds,
    CroppedPlane, FrameViewport, SlotSelection,
};
use crate::masks::{sample_bank_bilinear, semantic_bank};
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::body_parser::LocalToneSemantic;
use pm_engine::AdjustParams;
use rayon::prelude::*;
use std::sync::Arc;

const SKIN_PICKER_ROI_HALF: isize = 32;
const SKIN_PICKER_MIN_MASK: f32 = 0.30;
const SKIN_PICKER_MIN_PIXELS: usize = 16;

#[derive(Clone, Copy)]
struct HairPassConfig {
    slots: u64,
    bounds: (usize, usize, usize, usize),
    target_rgb: [f32; 3],
    luma_bias: f32,
    target_luma: f32,
}

#[derive(Clone, Copy)]
struct SkinPassConfig {
    slots: u64,
    bounds: (usize, usize, usize, usize),
    target_luma: f32,
    target_cb: f32,
    target_cr: f32,
}

/// Apply `#76b` Hair Color Selection and `#37c` Skin Tone Eyedropper in a single fused Rayon pass.
/// When both are active, `row_map.map_u` and `plane_bilinear_coords` are computed once per pixel
/// while preserving exact sequential Hair -> Skin blend order.
pub(super) fn apply_hair_and_skin_overlays(
    rgba: &mut [u8],
    bank: pm_render_contract::semantics::Bank<'_>,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
) {
    let hair_id = params.hair_color_preset.round() as i32;
    let hair_amt = (params.hair_color_amount / 100.0).clamp(0.0, 1.0);
    let hair_cfg = if (1..=HAIR_PRESET_MAX as i32).contains(&hair_id) && hair_amt > 1e-3 {
        let sem_hair = LocalToneSemantic::Hair as usize;
        let (hair_slots, hair_bounds) = table.slots_and_bounds(&[sem_hair], selection);
        hair_bounds.and_then(|[u0, v0, u1, v1]| {
            let bounds = viewport.project_source_box_to_frame(u0, v0, u1, v1);
            (bounds.0 < bounds.1 && bounds.2 < bounds.3).then(|| {
                let target = HAIR_COLOR_TARGETS[(hair_id - 1) as usize];
                let target_luma =
                    rgb_to_luma_rec601(target.rgb[0], target.rgb[1], target.rgb[2]).max(0.06);
                HairPassConfig {
                    slots: hair_slots,
                    bounds,
                    target_rgb: target.rgb,
                    luma_bias: target.luma_bias,
                    target_luma,
                }
            })
        })
    } else {
        None
    };

    let picker_amt = (params.skin_picker_amount / 100.0).clamp(0.0, 1.0);
    let skin_cfg = if picker_amt > 1e-3 {
        let sem_face = LocalToneSemantic::FaceSkin as usize;
        let sem_body = LocalToneSemantic::BodySkin as usize;
        let sem_neck = LocalToneSemantic::NeckSkin as usize;
        let (skin_slots, skin_bounds) =
            table.slots_and_bounds(&[sem_face, sem_body, sem_neck], selection);
        skin_bounds.and_then(|[u0, v0, u1, v1]| {
            let bounds = viewport.project_source_box_to_frame(u0, v0, u1, v1);
            (bounds.0 < bounds.1 && bounds.2 < bounds.3).then(|| {
                let tr = (params.skin_picker_r / 255.0).clamp(0.05, 0.98);
                let tg = (params.skin_picker_g / 255.0).clamp(0.05, 0.98);
                let tb = (params.skin_picker_b / 255.0).clamp(0.05, 0.98);
                let target_luma = rgb_to_luma_rec601(tr, tg, tb).max(0.08);
                SkinPassConfig {
                    slots: skin_slots,
                    bounds,
                    target_luma,
                    target_cb: tb - target_luma,
                    target_cr: tr - target_luma,
                }
            })
        })
    } else {
        None
    };

    if hair_cfg.is_none() && skin_cfg.is_none() {
        return;
    }

    let hair_planes: Vec<Arc<CroppedPlane>> = if let Some(cfg) = hair_cfg {
        table.collect_planes(bank, LocalToneSemantic::Hair as usize, cfg.slots)
    } else {
        Vec::new()
    };
    let hair_tiles: Option<&[u8]> = hair_cfg.map(|cfg| table.hair_tile_map(bank, cfg.slots));
    let skin_planes: Vec<Arc<CroppedPlane>> = if let Some(cfg) = skin_cfg {
        let mut v = Vec::with_capacity(12);
        for &sem in &[
            LocalToneSemantic::FaceSkin as usize,
            LocalToneSemantic::BodySkin as usize,
            LocalToneSemantic::NeckSkin as usize,
        ] {
            let sm = table.slot_mask[sem] & cfg.slots;
            if sm != 0 {
                v.extend(table.collect_planes(bank, sem, sm));
            }
        }
        v
    } else {
        Vec::new()
    };

    // Large groups can have up to 150 planes. Sample their cropped planes directly.
    let skin_pair = skin_cfg.filter(|_| skin_planes.len() <= u16::BITS as usize)
        .map(|cfg| table.skin_union_and_tiles(bank, cfg.slots));
    let skin_masks = skin_pair.as_deref().map(|p| p.0.as_slice());
    let skin_tiles = skin_pair.as_deref().map(|p| p.1.as_slice());
    let (uy0, uy1) = match (hair_cfg, skin_cfg) {
        (Some(h), Some(s)) => (h.bounds.2.min(s.bounds.2), h.bounds.3.max(s.bounds.3)),
        (Some(h), None) => (h.bounds.2, h.bounds.3),
        (None, Some(s)) => (s.bounds.2, s.bounds.3),
        (None, None) => return,
    };

    let row_bytes = viewport.row_bytes();
    let pw = viewport.pw;
    let ph = viewport.ph;
    let pw_f = pw as f32;
    let pw_max = (pw - 1) as f32;
    let ph_f = ph as f32;
    let ph_max = (ph - 1) as f32;
    const SPAN_W: usize = 32;
    const STRIP_ROWS: usize = 8;

    rgba[uy0 * row_bytes..uy1 * row_bytes]
        .par_chunks_mut(row_bytes * STRIP_ROWS)
        .enumerate()
        .for_each(|(strip_idx, strip)| {
            let strip_y0 = uy0 + strip_idx * STRIP_ROWS;
            for (dy, row) in strip.chunks_exact_mut(row_bytes).enumerate() {
                let y = strip_y0 + dy;
                let h_y = hair_cfg.filter(|h| y >= h.bounds.2 && y < h.bounds.3);
                let s_y = skin_cfg.filter(|s| y >= s.bounds.2 && y < s.bounds.3);
                if h_y.is_none() && s_y.is_none() {
                    continue;
                }
                let (rx0, rx1) = match (h_y, s_y) {
                    (Some(h), Some(s)) => (h.bounds.0.min(s.bounds.0), h.bounds.1.max(s.bounds.1)),
                    (Some(h), None) => (h.bounds.0, h.bounds.1),
                    (None, Some(s)) => (s.bounds.0, s.bounds.1),
                    (None, None) => continue,
                };
                let v_out = viewport.pixel_v(y);
                let row_map = viewport.mapper.row_mapper(v_out);
                let zero_v_coords = row_map.zero_disp_v().map(|sv| {
                    let fy = (sv * ph_f - 0.5).clamp(0.0, ph_max);
                    let y0 = fy.floor() as usize;
                    let y1 = (y0 + 1).min(ph - 1);
                    (y0, y1, fy - y0 as f32)
                });
                let apply_hair = |row: &mut [u8],
                                  x: usize,
                                  px0: usize,
                                  py0: usize,
                                  px1: usize,
                                  py1: usize,
                                  tx: f32,
                                  ty: f32| {
                    if let Some(h) = h_y {
                        if x >= h.bounds.0 && x < h.bounds.1 {
                            let m = sample_planes_at(&hair_planes, px0, py0, px1, py1, tx, ty);
                            if m > 0.01 {
                                let idx = x * 4;
                                let sr = row[idx] as f32 / 255.0;
                                let sg = row[idx + 1] as f32 / 255.0;
                                let sb = row[idx + 2] as f32 / 255.0;
                                let src_luma = rgb_to_luma_rec601(sr, sg, sb);
                                let sheen_keep = 1.0 - 0.55 * smoothstep(0.45, 0.85, src_luma);
                                let edge_m = m * m;
                                let w = (edge_m * hair_amt * sheen_keep).clamp(0.0, 1.0);
                                let desired_luma =
                                    (src_luma * (1.0 + (h.luma_bias - 1.0) * 0.45))
                                        .clamp(0.02, 0.88);
                                let ratio = (desired_luma / h.target_luma).clamp(0.18, 1.55);
                                let nr = (h.target_rgb[0] * ratio).clamp(0.0, 1.0);
                                let ng = (h.target_rgb[1] * ratio).clamp(0.0, 1.0);
                                let nb = (h.target_rgb[2] * ratio).clamp(0.0, 1.0);
                                row[idx] =
                                    ((sr * (1.0 - w) + nr * w) * 255.0 + 0.5).clamp(0.0, 255.0)
                                        as u8;
                                row[idx + 1] =
                                    ((sg * (1.0 - w) + ng * w) * 255.0 + 0.5).clamp(0.0, 255.0)
                                        as u8;
                                row[idx + 2] =
                                    ((sb * (1.0 - w) + nb * w) * 255.0 + 0.5).clamp(0.0, 255.0)
                                        as u8;
                            }
                        }
                    }
                };
                let apply_skin = |row: &mut [u8],
                                  x: usize,
                                  px0: usize,
                                  py0: usize,
                                  px1: usize,
                                  py1: usize,
                                  tx: f32,
                                  ty: f32| {
                    if let Some(s) = s_y {
                        if x >= s.bounds.0 && x < s.bounds.1 {
                            let m = if let Some(u_mask) = skin_masks {
                                let r0 = py0 * pw;
                                let r1 = py1 * pw;
                                let bits = u_mask[r0 + px0]
                                    | u_mask[r0 + px1]
                                    | u_mask[r1 + px0]
                                    | u_mask[r1 + px1];
                                if bits == 0 {
                                    return;
                                }
                                sample_planes_masked_at(
                                    &skin_planes,
                                    bits,
                                    px0,
                                    py0,
                                    px1,
                                    py1,
                                    tx,
                                    ty,
                                )
                            } else {
                                sample_planes_at(&skin_planes, px0, py0, px1, py1, tx, ty)
                            };
                            if m > 0.01 {
                                let idx = x * 4;
                                let sr = row[idx] as f32 / 255.0;
                                let sg = row[idx + 1] as f32 / 255.0;
                                let sb = row[idx + 2] as f32 / 255.0;
                                let sl = rgb_to_luma_rec601(sr, sg, sb);
                                let w = (m * picker_amt * 0.72).clamp(0.0, 0.85);
                                let out_l = sl + (s.target_luma - sl) * (w * 0.35);
                                let cur_cr = sr - sl;
                                let cur_cb = sb - sl;
                                let new_cr = cur_cr + (s.target_cr - cur_cr) * w;
                                let new_cb = cur_cb + (s.target_cb - cur_cb) * w;
                                let nr = (out_l + new_cr).clamp(0.0, 1.0);
                                let nb = (out_l + new_cb).clamp(0.0, 1.0);
                                let ng =
                                    ((out_l - 0.299 * nr - 0.114 * nb) / 0.587).clamp(0.0, 1.0);
                                row[idx] = (nr * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                row[idx + 1] = (ng * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                                row[idx + 2] = (nb * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                            }
                        }
                    }
                };
                let mut x0 = rx0;
                while x0 < rx1 {
                    let x1 = (x0 + SPAN_W).min(rx1);
                    let (do_hair, do_skin, zero_disp) = match row_map
                        .span_source_bounds(viewport.pixel_u(x0), viewport.pixel_u(x1 - 1))
                    {
                        Some(None) => {
                            x0 = x1;
                            continue;
                        }
                        Some(Some(([u_min, v_min, u_max, v_max], zd))) => {
                            let dh = h_y.is_some_and(|h| x0 < h.bounds.1 && x1 > h.bounds.0)
                                && hair_tiles.is_none_or(|t| {
                                    table.tile_any_nonzero(t, u_min, v_min, u_max, v_max)
                                });
                            let ds = s_y.is_some_and(|s| x0 < s.bounds.1 && x1 > s.bounds.0)
                                && skin_tiles.is_none_or(|t| {
                                    table.tile_any_nonzero(t, u_min, v_min, u_max, v_max)
                                });
                            (dh, ds, zd)
                        }
                        None => (
                            h_y.is_some_and(|h| x0 < h.bounds.1 && x1 > h.bounds.0),
                            s_y.is_some_and(|s| x0 < s.bounds.1 && x1 > s.bounds.0),
                            false,
                        ),
                    };
                    if !do_hair && !do_skin {
                        x0 = x1;
                        continue;
                    }
                    if zero_disp {
                        if let Some((py0, py1, ty)) = zero_v_coords {
                            for x in x0..x1 {
                                let Some(u) = row_map.zero_disp_u(viewport.pixel_u(x)) else {
                                    continue;
                                };
                                let fx = (u * pw_f - 0.5).clamp(0.0, pw_max);
                                let px0 = fx.floor() as usize;
                                let px1 = (px0 + 1).min(pw - 1);
                                let tx = fx - px0 as f32;
                                if do_hair {
                                    apply_hair(row, x, px0, py0, px1, py1, tx, ty);
                                }
                                if do_skin {
                                    apply_skin(row, x, px0, py0, px1, py1, tx, ty);
                                }
                            }
                        }
                    } else {
                        for x in x0..x1 {
                            let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                                continue;
                            };
                            let (px0, py0, px1, py1, tx, ty) = plane_bilinear_coords(pw, ph, u, v);
                            if do_hair {
                                apply_hair(row, x, px0, py0, px1, py1, tx, ty);
                            }
                            if do_skin {
                                apply_skin(row, x, px0, py0, px1, py1, tx, ty);
                            }
                        }
                    }
                    x0 = x1;
                }
            }
        });
}

/// `#37c` Exact 64×64 ROI `>0.3` nonzero skin-mask color sampler.
/// Samples the median/trimmed-mean RGB strictly over pixels inside the 64×64 patch around `(norm_x, norm_y)`
/// where `FaceSkin | BodySkin | NeckSkin > 0.3`. Returns `None` if fewer than 16 skin pixels exist in the ROI.
pub fn sample_skin_color_64_roi(
    rgba: &[u8],
    frame_w: u32,
    frame_h: u32,
    norm_x: f32,
    norm_y: f32,
    analysis: &PhotoAnalysis,
) -> Option<[u8; 3]> {
    let bank = semantic_bank(analysis)?;
    let pw = analysis.proxy_width as usize;
    let ph = analysis.proxy_height as usize;
    let fw = frame_w as usize;
    let fh = frame_h as usize;
    if fw == 0 || fh == 0 || rgba.len() < fw * fh * 4 {
        return None;
    }
    let cx = (norm_x.clamp(0.0, 1.0) * fw as f32).round() as isize;
    let cy = (norm_y.clamp(0.0, 1.0) * fh as f32).round() as isize;
    let x0 = (cx - SKIN_PICKER_ROI_HALF).max(0) as usize;
    let x1 = (cx + SKIN_PICKER_ROI_HALF).min(fw as isize) as usize;
    let y0 = (cy - SKIN_PICKER_ROI_HALF).max(0) as usize;
    let y1 = (cy + SKIN_PICKER_ROI_HALF).min(fh as isize) as usize;

    let sem_face = LocalToneSemantic::FaceSkin as usize;
    let sem_body = LocalToneSemantic::BodySkin as usize;
    let sem_neck = LocalToneSemantic::NeckSkin as usize;
    let mut sum_r = 0.0f64;
    let mut sum_g = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut weight_sum = 0.0f64;
    let mut count = 0usize;
    for y in y0..y1 {
        let v = (y as f32 + 0.5) / fh as f32;
        for x in x0..x1 {
            let u = (x as f32 + 0.5) / fw as f32;
            let m = sample_bank_bilinear(bank, pw, ph, u, v, sem_face, None)
                .max(sample_bank_bilinear(bank, pw, ph, u, v, sem_body, None))
                .max(sample_bank_bilinear(bank, pw, ph, u, v, sem_neck, None));
            if m <= SKIN_PICKER_MIN_MASK {
                continue;
            }
            let idx = (y * fw + x) * 4;
            let w = m as f64;
            sum_r += rgba[idx] as f64 * w;
            sum_g += rgba[idx + 1] as f64 * w;
            sum_b += rgba[idx + 2] as f64 * w;
            weight_sum += w;
            count += 1;
        }
    }
    if count < SKIN_PICKER_MIN_PIXELS || weight_sum <= 1e-6 {
        return None;
    }
    Some([
        (sum_r / weight_sum).round().clamp(0.0, 255.0) as u8,
        (sum_g / weight_sum).round().clamp(0.0, 255.0) as u8,
        (sum_b / weight_sum).round().clamp(0.0, 255.0) as u8,
    ])
}
