//! Hair color preparation and dye, followed by the skin tone eyedropper pass.

use super::hair_color_mask::{self, Rect};
use super::palettes::{rgb_to_luma_rec601, HAIR_COLOR_TARGETS};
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

use pm_render_contract::semantics::Bank;

// Rank on the complete proxy, so a viewport cannot switch the winning person.
fn no_face_mask(bank: Bank<'_>, slots: u64, people: u64, size: usize) -> Option<Vec<u8>> {
    let owners = || (0..bank.slots()).filter(|&s| slots & (1 << s) != 0);
    let hair = LocalToneSemantic::Hair as usize;
    let person = LocalToneSemantic::WholePerson as usize;
    let mut coverage = vec![0u8; size];
    for slot in owners() {
        for (i, v) in coverage.iter_mut().enumerate() {
            *v = (*v).max(bank.slot(i, slot)[hair]);
        }
    }
    let candidates = owners().map(|slot| {
        // Older hair-only banks have owner-local coverage but no instance plane.
        let channel = if people & (1 << slot) != 0 {
            person
        } else {
            hair
        };
        (
            slot,
            (0..size).map(|i| bank.slot(i, slot)[channel]).collect(),
        )
    });
    let (slot, mut selected) = hair_color_mask::select_no_face(&coverage, candidates)?;
    if people & (1 << slot) != 0 {
        for (v, h) in selected.iter_mut().zip(coverage) {
            *v = (*v as f32 * (h as f32 / 255.0)) as u8;
        }
    }
    Some(selected)
}

pub(super) fn apply_hair_color(
    rgba: &mut [u8],
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
) {
    let hair = LocalToneSemantic::Hair as usize;
    let (mut slots, bounds) = table.slots_and_bounds(&[hair], selection);
    let Some([u0, v0, u1, v1]) = bounds else {
        return;
    };
    let (x, right, y, bottom) = viewport.project_source_box_to_frame(u0, v0, u1, v1);
    if x >= right || y >= bottom {
        return;
    }
    let stride = viewport.row_bytes() / 4;
    let frame = Rect {
        x,
        y,
        w: right - x,
        h: bottom - y,
    }
    .pad(31, stride, rgba.len() / viewport.row_bytes());
    let faces = !analysis.context.faces.is_empty();
    let (pw, ph) = (viewport.pw, viewport.ph);
    let mut layers = Vec::new();
    let owners = analysis.slot_faces();
    while slots != 0 {
        let slot = slots.trailing_zeros() as usize;
        let (planes, selected, tiles) = if faces {
            slots &= slots - 1;
            if owners[slot] < 0 || owners[slot] as usize >= analysis.context.faces.len() {
                continue;
            }
            let bit = 1 << slot;
            (
                table.collect_planes(bank, hair, bit),
                None,
                Some(table.hair_tile_map(bank, bit)),
            )
        } else {
            let people = table.slot_mask[LocalToneSemantic::WholePerson as usize];
            let Some(mask) = no_face_mask(bank, slots, people, pw * ph) else {
                return;
            };
            slots = 0;
            (Vec::new(), Some(mask), None)
        };
        let mut mask = vec![0u8; frame.w * frame.h];
        mask.par_chunks_mut(frame.w)
            .enumerate()
            .for_each(|(j, row)| {
                let map = viewport.mapper.row_mapper(viewport.pixel_v(frame.y + j));
                for (i, m) in row.iter_mut().enumerate() {
                    let Some((u, v)) = map.map_u(viewport.pixel_u(frame.x + i)) else {
                        continue;
                    };
                    let (x0, y0, x1, y1, tx, ty) = plane_bilinear_coords(pw, ph, u, v);
                    if let Some(src) = &selected {
                        let at = |y: usize| {
                            src[y * pw + x0] as f32 * (1. - tx) + src[y * pw + x1] as f32 * tx
                        };
                        *m = (at(y0) * (1. - ty) + at(y1) * ty).round_ties_even() as u8;
                    } else if tiles.is_some_and(|t| table.tile_any_nonzero(t, u, v, u, v)) {
                        *m = (sample_planes_at(&planes, x0, y0, x1, y1, tx, ty) * 255.)
                            .round_ties_even() as u8;
                    }
                }
            });
        // PhotoAnalysis has no background-mistake plane; ordinary background is unrelated.
        if let Some(layer) = hair_color_mask::prepare(rgba, stride, frame, mask, faces, None) {
            layers.push(layer);
        }
    }
    // Temporary PM RGB targets indexed by new key. Legacy IDs keep their original target.
    const TARGETS: [usize; 13] = [13, 8, 6, 1, 4, 7, 2, 12, 11, 3, 5, 10, 9];
    let id = params.hair_color_preset as usize;
    let target_id = if params.hair_color_catalog == 2 {
        TARGETS[id - 1]
    } else {
        id
    };
    let target = HAIR_COLOR_TARGETS[target_id - 1];
    let [r, g, b] = target.rgb;
    let target_luma = rgb_to_luma_rec601(r, g, b).max(0.06);
    let degree = f64::from(params.hair_color_amount / 100.);
    for layer in layers {
        let rect = layer.rect;
        for (j, row) in layer.bytes.chunks_exact(rect.w).enumerate() {
            let start = 4 * ((rect.y + j) * stride + rect.x);
            for (px, &soft) in rgba[start..start + 4 * rect.w].chunks_exact_mut(4).zip(row) {
                if soft == 0 {
                    continue;
                }
                let amount = (f64::from(soft) * degree).round_ties_even() as u8;
                let weight = amount as f32 / 255.;
                let src = [px[0], px[1], px[2]].map(|v| v as f32 / 255.);
                let luma = rgb_to_luma_rec601(src[0], src[1], src[2]);
                let desired = (luma * (1. + (target.luma_bias - 1.) * 0.45)).clamp(0.02, 0.88);
                let ratio = (desired / target_luma).clamp(0.18, 1.55);
                for c in 0..3 {
                    let dye = (target.rgb[c] * ratio).clamp(0., 1.);
                    px[c] = ((src[c] * (1. - weight) + dye * weight) * 255. + 0.5) as u8;
                }
                if layer.mono {
                    let gray = hair_color_mask::gray([px[0], px[1], px[2]]);
                    px[..3].fill(gray);
                }
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SkinPassConfig {
    slots: u64,
    bounds: (usize, usize, usize, usize),
    target_luma: f32,
    target_cb: f32,
    target_cr: f32,
}

pub(super) fn apply_skin_overlay(
    rgba: &mut [u8],
    bank: pm_render_contract::semantics::Bank<'_>,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
) {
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

    let Some(cfg) = skin_cfg else { return };
    let skin_planes: Vec<Arc<CroppedPlane>> = {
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
    };

    // Large groups can have up to 150 planes. Sample their cropped planes directly.
    let skin_pair = skin_cfg
        .filter(|_| skin_planes.len() <= u16::BITS as usize)
        .map(|cfg| table.skin_union_and_tiles(bank, cfg.slots));
    let skin_masks = skin_pair.as_deref().map(|p| p.0.as_slice());
    let skin_tiles = skin_pair.as_deref().map(|p| p.1.as_slice());
    let (rx0, rx1, uy0, uy1) = cfg.bounds;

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
                let v_out = viewport.pixel_v(y);
                let row_map = viewport.mapper.row_mapper(v_out);
                let zero_v_coords = row_map.zero_disp_v().map(|sv| {
                    let fy = (sv * ph_f - 0.5).clamp(0.0, ph_max);
                    let y0 = fy.floor() as usize;
                    let y1 = (y0 + 1).min(ph - 1);
                    (y0, y1, fy - y0 as f32)
                });
                let apply_skin = |row: &mut [u8],
                                  x: usize,
                                  px0: usize,
                                  py0: usize,
                                  px1: usize,
                                  py1: usize,
                                  tx: f32,
                                  ty: f32| {
                    let s = cfg;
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
                        sample_planes_masked_at(&skin_planes, bits, px0, py0, px1, py1, tx, ty)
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
                        let ng = ((out_l - 0.299 * nr - 0.114 * nb) / 0.587).clamp(0.0, 1.0);
                        row[idx] = (nr * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        row[idx + 1] = (ng * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                        row[idx + 2] = (nb * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                };
                let mut x0 = rx0;
                while x0 < rx1 {
                    let x1 = (x0 + SPAN_W).min(rx1);
                    let (do_skin, zero_disp) = match row_map
                        .span_source_bounds(viewport.pixel_u(x0), viewport.pixel_u(x1 - 1))
                    {
                        Some(None) => {
                            x0 = x1;
                            continue;
                        }
                        Some(Some(([u_min, v_min, u_max, v_max], zd))) => {
                            let ds = skin_tiles.is_none_or(|t| {
                                table.tile_any_nonzero(t, u_min, v_min, u_max, v_max)
                            });
                            (ds, zd)
                        }
                        None => (true, false),
                    };
                    if !do_skin {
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
                                apply_skin(row, x, px0, py0, px1, py1, tx, ty);
                            }
                        }
                    } else {
                        for x in x0..x1 {
                            let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                                continue;
                            };
                            let (px0, py0, px1, py1, tx, ty) = plane_bilinear_coords(pw, ph, u, v);
                            apply_skin(row, x, px0, py0, px1, py1, tx, ty);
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
