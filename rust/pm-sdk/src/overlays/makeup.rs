//! Localized portrait makeup and eye-catchlight overlays:
//!   - `#68d` Eye Catchlight (12 procedural patterns, Screen-blended inside `LocalToneSemantic::Iris`)
//!   - `#42a` Cosmetic Makeup Suite (Theme + Lipstick + Cheek Blush + Contact Lenses)

use super::palettes::{
    eval_catchlight_pattern, rgb_to_luma_rec601, smoothstep, MakeupThemePreset, BLUSH_SHADES,
    BLUSH_SHADE_MAX, CONTACT_SHADES, CONTACT_SHADE_MAX, EYELIGHT_PRESET_MAX, LIPSTICK_SHADES,
    LIP_SHADE_MAX, MAKEUP_THEMES, MAKEUP_THEME_MAX,
};
use super::semantic_cache::{
    face_slot_mask, plane_bilinear_coords, sample_planes_at, CachedSemanticBounds, FrameViewport,
    SlotSelection,
};
use pm_render_contract::semantics::Bank;
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::body_parser::LocalToneSemantic;
use pm_engine::AdjustParams;
use rayon::prelude::*;

const RAYON_PIXEL_THRESHOLD: usize = 8_192;

#[derive(Clone, Copy)]
struct CheekTask {
    f_slots: u64,
    center_uv: [f32; 2],
    rx_u: f32,
    ry_v: f32,
    bounds: (usize, usize, usize, usize),
}

#[derive(Clone, Copy)]
struct EyeContactTask {
    f_slots: u64,
    cx_u: f32,
    cy_v: f32,
    ir_u: f32,
    ir_v: f32,
    bounds: (usize, usize, usize, usize),
}

#[inline]
fn dispatch_overlay_rows<F>(
    rgba: &mut [u8],
    row_bytes: usize,
    bounds: (usize, usize, usize, usize),
    apply_row: F,
) where
    F: Fn(usize, &mut [u8]) + Sync,
{
    let (fx0, fx1, fy0, fy1) = bounds;
    if (fx1 - fx0) * (fy1 - fy0) >= RAYON_PIXEL_THRESHOLD {
        rgba[fy0 * row_bytes..fy1 * row_bytes]
            .par_chunks_exact_mut(row_bytes)
            .enumerate()
            .for_each(|(dy, row)| apply_row(fy0 + dy, row));
    } else {
        for y in fy0..fy1 {
            apply_row(y, &mut rgba[y * row_bytes..(y + 1) * row_bytes]);
        }
    }
}

#[inline]
fn boxes_overlap(
    a: (usize, usize, usize, usize),
    b: (usize, usize, usize, usize),
) -> bool {
    a.0 < b.1 && b.0 < a.1 && a.2 < b.3 && b.2 < a.3
}

fn any_boxes_overlap<T>(
    items: &[T],
    bounds_of: impl Fn(&T) -> (usize, usize, usize, usize),
) -> bool {
    (0..items.len()).any(|i| {
        let a = bounds_of(&items[i]);
        (i + 1..items.len()).any(|j| boxes_overlap(a, bounds_of(&items[j])))
    })
}

fn resolve_shade_layers(
    palette: &[[f32; 3]],
    theme_layer: (usize, f32),
    individual_layer: (usize, f32),
) -> Vec<(f32, [f32; 3])> {
    [theme_layer, individual_layer]
        .into_iter()
        .filter(|&(id, amt)| (1..=palette.len()).contains(&id) && amt > 1e-3)
        .map(|(id, amt)| (amt, palette[id - 1]))
        .collect()
}

/// `#68d` Eye Catchlight Overlay (12 patterns, Screen blend strictly clipped to `LocalToneSemantic::Iris`).
pub(super) fn apply_eye_catchlight_overlay(
    rgba: &mut [u8],
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
) {
    let el_id = params.eyelight_preset.round() as i32;
    let el_master = (params.eyelight_amount / 100.0).clamp(0.0, 1.0);
    let deg_l = el_master * (params.eyelight_left / 100.0).clamp(0.0, 1.0);
    let deg_r = el_master * (params.eyelight_right / 100.0).clamp(0.0, 1.0);
    if !((1..=EYELIGHT_PRESET_MAX as i32).contains(&el_id)
        && el_master > 1e-3
        && (deg_l > 1e-3 || deg_r > 1e-3))
    {
        return;
    }

    let rot_rad = params.eyelight_rotation.clamp(-90.0, 90.0).to_radians();
    let (sin_r, cos_r) = rot_rad.sin_cos();
    let off_x = (params.eyelight_offset_x / 100.0).clamp(-0.5, 0.5);
    let off_y = (params.eyelight_offset_y / 100.0).clamp(-0.5, 0.5);
    let flip = params.eyelight_flip > 50.0;
    let sem_iris = LocalToneSemantic::Iris as usize;
    let (iris_slots, _) = table.slots_and_bounds(&[sem_iris], selection);
    if iris_slots == 0 {
        return;
    }

    let row_bytes = viewport.row_bytes();
    for (face_idx, face) in analysis.context.faces.iter().enumerate() {
        if params.active_face >= 0.0 && params.active_face.round() as usize != face_idx {
            continue;
        }
        let f_slots = face_slot_mask(analysis, face_idx, iris_slots);
        if f_slots == 0 {
            continue;
        }
        let iris_planes = table.collect_planes(bank, sem_iris, f_slots);
        let Some(reg) = face.regions else {
            continue;
        };
        let eyes = [(reg.eye_l, deg_l), (reg.eye_r, deg_r)];
        for (eye, deg) in eyes {
            if deg <= 1e-3 || eye[2] <= 1.0 {
                continue;
            }
            let cx_u = (eye[0] + 0.5) / viewport.src_wf;
            let cy_v = (eye[1] + 0.5) / viewport.src_hf;
            let iris_r_u = (eye[2] * 0.48) / viewport.src_wf;
            let iris_r_v = (eye[2] * 0.48) / viewport.src_hf;
            let pad_u = iris_r_u * (1.6 + off_x.abs() * 2.0);
            let pad_v = iris_r_v * (1.6 + off_y.abs() * 2.0);
            let bounds = viewport.project_source_box_to_frame(
                cx_u - pad_u,
                cy_v - pad_v,
                cx_u + pad_u,
                cy_v + pad_v,
            );
            let (fx0, fx1, fy0, fy1) = bounds;
            if fx0 >= fx1 || fy0 >= fy1 {
                continue;
            }
            dispatch_overlay_rows(rgba, row_bytes, bounds, |y, row| {
                let v_out = viewport.pixel_v(y);
                let row_map = viewport.mapper.row_mapper(v_out);
                for x in fx0..fx1 {
                    let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                        continue;
                    };
                    let (i00, i10, i01, i11, tx, ty) =
                        plane_bilinear_coords(viewport.pw, viewport.ph, u, v);
                    let iris_m = sample_planes_at(&iris_planes, i00, i10, i01, i11, tx, ty);
                    if iris_m <= 0.02 {
                        continue;
                    }
                    let mut lx = (u - cx_u) / iris_r_u.max(1e-5) - off_x * 2.0;
                    let ly = (v - cy_v) / iris_r_v.max(1e-5) - off_y * 2.0;
                    if flip {
                        lx = -lx;
                    }
                    let rx = lx * cos_r + ly * sin_r;
                    let ry = -lx * sin_r + ly * cos_r;
                    let light = eval_catchlight_pattern(el_id as usize, rx, ry);
                    if light <= 1e-4 {
                        continue;
                    }
                    let alpha = (light * deg * iris_m * 0.92).clamp(0.0, 1.0);
                    let idx = x * 4;
                    for c in 0..3 {
                        let base = row[idx + c] as f32 / 255.0;
                        // Screen blend keeps dark pupil rich while adding luminous specular catchlight
                        let screened = base + 1.0 - base * 1.0; // light color is pure white (1.0)
                        let out = base * (1.0 - alpha) + screened * alpha;
                        row[idx + c] = (out * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
                    }
                }
            });
        }
    }
}

/// `#42a` Cosmetic Makeup Suite (Theme + Lipstick + Blush + Contact Lenses, zero teeth/sclera bleed).
pub(super) fn apply_cosmetic_makeup_overlays(
    rgba: &mut [u8],
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
) {
    let theme_id = params.makeup_theme.round() as i32;
    let theme_amt = (params.makeup_theme_amount / 100.0).clamp(0.0, 1.0);
    let theme_cfg = if (1..=MAKEUP_THEME_MAX as i32).contains(&theme_id) && theme_amt > 1e-3 {
        Some(MAKEUP_THEMES[(theme_id - 1) as usize])
    } else {
        None
    };

    // Theme is a base layer; individual colors customize it instead of suppressing it.
    apply_lipstick_overlay(rgba, bank, table, viewport, selection, params, theme_cfg, theme_amt);
    apply_cheek_blush_overlay(
        rgba, bank, analysis, table, viewport, selection, params, theme_cfg, theme_amt,
    );
    apply_contact_lens_overlay(
        rgba, bank, analysis, table, viewport, selection, params, theme_cfg, theme_amt,
    );
}

fn apply_lipstick_overlay(
    rgba: &mut [u8],
    bank: Bank<'_>,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
    theme_cfg: Option<MakeupThemePreset>,
    theme_amt: f32,
) {
    let (lip_id, lip_amt) =
        if params.makeup_lip_color.round() >= 1.0 && params.makeup_lip_amount > 0.1 {
            (
                params
                    .makeup_lip_color
                    .round()
                    .clamp(1.0, LIP_SHADE_MAX as f32) as usize,
                (params.makeup_lip_amount / 100.0).clamp(0.0, 1.0),
            )
        } else {
            (0, 0.0)
        };
    let theme_lip = theme_cfg.map_or((0, 0.0), |t| {
        (t.lip_id, (theme_amt * t.lip_weight).clamp(0.0, 1.0))
    });
    let active_lip_layers = resolve_shade_layers(&LIPSTICK_SHADES, theme_lip, (lip_id, lip_amt));
    if active_lip_layers.is_empty() {
        return;
    }

    let sem_lips = LocalToneSemantic::Lips as usize;
    let sem_teeth = LocalToneSemantic::Teeth as usize;
    let (lip_slots, lip_sem_bounds) = table.slots_and_bounds(&[sem_lips], selection);
    let Some([lu0, lv0, lu1, lv1]) = lip_sem_bounds else {
        return;
    };
    let (teeth_slots, _) = table.slots_and_bounds(&[sem_teeth], selection);
    let lip_planes = table.collect_planes(bank, sem_lips, lip_slots);
    let teeth_planes = table.collect_planes(bank, sem_teeth, teeth_slots);
    let bounds = viewport.project_source_box_to_frame(lu0, lv0, lu1, lv1);
    let (bx0, bx1, by0, by1) = bounds;
    if bx0 >= bx1 || by0 >= by1 {
        return;
    }

    let row_bytes = viewport.row_bytes();
    dispatch_overlay_rows(rgba, row_bytes, bounds, |y, row| {
        let v_out = viewport.pixel_v(y);
        let row_map = viewport.mapper.row_mapper(v_out);
        for x in bx0..bx1 {
            let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                continue;
            };
            let (i00, i10, i01, i11, tx, ty) =
                plane_bilinear_coords(viewport.pw, viewport.ph, u, v);
            let lm = sample_planes_at(&lip_planes, i00, i10, i01, i11, tx, ty);
            if lm <= 0.02 {
                continue;
            }
            let tm = if teeth_planes.is_empty() {
                0.0
            } else {
                sample_planes_at(&teeth_planes, i00, i10, i01, i11, tx, ty)
            };
            let eff = (lm * (1.0 - tm)).clamp(0.0, 1.0);
            if eff <= 0.02 {
                continue;
            }
            for &(amt, shade) in &active_lip_layers {
                blend_lip(row, x * 4, eff, amt, shade);
            }
        }
    });
}

fn apply_cheek_blush_overlay(
    rgba: &mut [u8],
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
    theme_cfg: Option<MakeupThemePreset>,
    theme_amt: f32,
) {
    let (blush_id, blush_amt) =
        if params.makeup_blush_color.round() >= 1.0 && params.makeup_blush_amount > 0.1 {
            (
                params
                    .makeup_blush_color
                    .round()
                    .clamp(1.0, BLUSH_SHADE_MAX as f32) as usize,
                (params.makeup_blush_amount / 100.0).clamp(0.0, 1.0),
            )
        } else {
            (0, 0.0)
        };
    let theme_blush = theme_cfg.map_or((0, 0.0), |t| {
        (t.blush_id, (theme_amt * t.blush_weight).clamp(0.0, 1.0))
    });
    let active_blush_layers =
        resolve_shade_layers(&BLUSH_SHADES, theme_blush, (blush_id, blush_amt));
    if active_blush_layers.is_empty() {
        return;
    }

    let sem_face = LocalToneSemantic::FaceSkin as usize;
    let (face_slots, _) = table.slots_and_bounds(&[sem_face], selection);
    if face_slots == 0 {
        return;
    }

    let row_bytes = viewport.row_bytes();
    let mut cheek_tasks = Vec::new();
    for (face_idx, face) in analysis.context.faces.iter().enumerate() {
        if params.active_face >= 0.0 && params.active_face.round() as usize != face_idx {
            continue;
        }
        let f_slots = face_slot_mask(analysis, face_idx, face_slots);
        if f_slots == 0 {
            continue;
        }
        let Some(reg) = face.regions else {
            continue;
        };
        let dx = reg.eye_r[0] - reg.eye_l[0];
        let dy = reg.eye_r[1] - reg.eye_l[1];
        let iod = dx.hypot(dy).max(8.0);
        let ex = [dx / iod, dy / iod];
        let ey = [-ex[1], ex[0]];
        let cheeks = [
            [
                (reg.eye_l[0] + 0.5 - ex[0] * 0.18 * iod + ey[0] * 0.56 * iod) / viewport.src_wf,
                (reg.eye_l[1] + 0.5 - ex[1] * 0.18 * iod + ey[1] * 0.56 * iod) / viewport.src_hf,
            ],
            [
                (reg.eye_r[0] + 0.5 + ex[0] * 0.18 * iod + ey[0] * 0.56 * iod) / viewport.src_wf,
                (reg.eye_r[1] + 0.5 + ex[1] * 0.18 * iod + ey[1] * 0.56 * iod) / viewport.src_hf,
            ],
        ];
        let rx_u = (0.36 * iod) / viewport.src_wf;
        let ry_v = (0.28 * iod) / viewport.src_hf;
        for center_uv in cheeks {
            let bounds = viewport.project_source_box_to_frame(
                center_uv[0] - rx_u * 2.2,
                center_uv[1] - ry_v * 2.2,
                center_uv[0] + rx_u * 2.2,
                center_uv[1] + ry_v * 2.2,
            );
            if bounds.0 < bounds.1 && bounds.2 < bounds.3 {
                cheek_tasks.push(CheekTask {
                    f_slots,
                    center_uv,
                    rx_u,
                    ry_v,
                    bounds,
                });
            }
        }
    }

    let any_overlap =
        active_blush_layers.len() > 1 && any_boxes_overlap(&cheek_tasks, |t| t.bounds);
    let apply_cheek = |rgba: &mut [u8], task: CheekTask, layers: &[(f32, [f32; 3])]| {
        let face_planes = table.collect_planes(bank, sem_face, task.f_slots);
        let (fx0, fx1, _, _) = task.bounds;
        dispatch_overlay_rows(rgba, row_bytes, task.bounds, |y, row| {
            let v_out = viewport.pixel_v(y);
            let row_map = viewport.mapper.row_mapper(v_out);
            for x in fx0..fx1 {
                let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                    continue;
                };
                let ny = (v - task.center_uv[1]) / task.ry_v.max(1e-5);
                let nx = (u - task.center_uv[0]) / task.rx_u.max(1e-5);
                let d2 = nx * nx + ny * ny;
                if d2 > 4.5 {
                    continue;
                }
                let (i00, i10, i01, i11, tx, ty) =
                    plane_bilinear_coords(viewport.pw, viewport.ph, u, v);
                let fm = sample_planes_at(&face_planes, i00, i10, i01, i11, tx, ty);
                if fm <= 0.02 {
                    continue;
                }
                let g = (-0.55 * d2).exp();
                for &(amt, shade) in layers {
                    blend_blush(row, x * 4, fm, g, amt, shade);
                }
            }
        });
    };

    if any_overlap {
        for layer in &active_blush_layers {
            for &task in &cheek_tasks {
                apply_cheek(rgba, task, std::slice::from_ref(layer));
            }
        }
    } else {
        for &task in &cheek_tasks {
            apply_cheek(rgba, task, &active_blush_layers);
        }
    }
}

fn apply_contact_lens_overlay(
    rgba: &mut [u8],
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    params: &AdjustParams,
    theme_cfg: Option<MakeupThemePreset>,
    theme_amt: f32,
) {
    let (con_id, con_amt) =
        if params.makeup_contact_preset.round() >= 1.0 && params.makeup_contact_amount > 0.1 {
            (
                params
                    .makeup_contact_preset
                    .round()
                    .clamp(1.0, CONTACT_SHADE_MAX as f32) as usize,
                (params.makeup_contact_amount / 100.0).clamp(0.0, 1.0),
            )
        } else {
            (0, 0.0)
        };
    let theme_contact = theme_cfg.map_or((0, 0.0), |t| {
        (t.contact_id, (theme_amt * t.contact_weight).clamp(0.0, 1.0))
    });
    let active_contact_layers =
        resolve_shade_layers(&CONTACT_SHADES, theme_contact, (con_id, con_amt));
    if active_contact_layers.is_empty() {
        return;
    }

    let sem_iris = LocalToneSemantic::Iris as usize;
    let (iris_slots, _) = table.slots_and_bounds(&[sem_iris], selection);
    if iris_slots == 0 {
        return;
    }

    let row_bytes = viewport.row_bytes();
    let mut eye_tasks = Vec::new();
    for (face_idx, face) in analysis.context.faces.iter().enumerate() {
        if params.active_face >= 0.0 && params.active_face.round() as usize != face_idx {
            continue;
        }
        let f_slots = face_slot_mask(analysis, face_idx, iris_slots);
        if f_slots == 0 {
            continue;
        }
        let Some(reg) = face.regions else {
            continue;
        };
        for eye in [reg.eye_l, reg.eye_r] {
            if eye[2] <= 1.0 {
                continue;
            }
            let cx_u = (eye[0] + 0.5) / viewport.src_wf;
            let cy_v = (eye[1] + 0.5) / viewport.src_hf;
            let ir_u = (eye[2] * 0.48) / viewport.src_wf;
            let ir_v = (eye[2] * 0.48) / viewport.src_hf;
            let bounds = viewport.project_source_box_to_frame(
                cx_u - ir_u * 1.5,
                cy_v - ir_v * 1.5,
                cx_u + ir_u * 1.5,
                cy_v + ir_v * 1.5,
            );
            if bounds.0 < bounds.1 && bounds.2 < bounds.3 {
                eye_tasks.push(EyeContactTask {
                    f_slots,
                    cx_u,
                    cy_v,
                    ir_u,
                    ir_v,
                    bounds,
                });
            }
        }
    }

    let any_overlap =
        active_contact_layers.len() > 1 && any_boxes_overlap(&eye_tasks, |t| t.bounds);
    let apply_eye = |rgba: &mut [u8], task: EyeContactTask, layers: &[(f32, [f32; 3])]| {
        let iris_planes = table.collect_planes(bank, sem_iris, task.f_slots);
        let (fx0, fx1, _, _) = task.bounds;
        dispatch_overlay_rows(rgba, row_bytes, task.bounds, |y, row| {
            let v_out = viewport.pixel_v(y);
            let row_map = viewport.mapper.row_mapper(v_out);
            for x in fx0..fx1 {
                let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                    continue;
                };
                let (i00, i10, i01, i11, tx, ty) =
                    plane_bilinear_coords(viewport.pw, viewport.ph, u, v);
                let im = sample_planes_at(&iris_planes, i00, i10, i01, i11, tx, ty);
                if im <= 0.02 {
                    continue;
                }
                let r = ((u - task.cx_u) / task.ir_u.max(1e-5))
                    .hypot((v - task.cy_v) / task.ir_v.max(1e-5));
                // Keep central pupil dark & natural; tint annular iris band (0.34..0.92)
                let ring = smoothstep(0.26, 0.44, r) * (1.0 - smoothstep(0.80, 0.98, r));
                if ring <= 0.01 {
                    continue;
                }
                for &(amt, shade) in layers {
                    blend_contact(row, x * 4, im, ring, amt, shade);
                }
            }
        });
    };

    if any_overlap {
        for layer in &active_contact_layers {
            for &task in &eye_tasks {
                apply_eye(rgba, task, std::slice::from_ref(layer));
            }
        }
    } else {
        for &task in &eye_tasks {
            apply_eye(rgba, task, &active_contact_layers);
        }
    }
}

#[inline]
fn blend_lip(rgba: &mut [u8], idx: usize, eff: f32, lip_amt: f32, shade: [f32; 3]) {
    let sr = rgba[idx] as f32 / 255.0;
    let sg = rgba[idx + 1] as f32 / 255.0;
    let sb = rgba[idx + 2] as f32 / 255.0;
    let sl = rgb_to_luma_rec601(sr, sg, sb);
    // Preserve natural lip gloss highlights while tinting rich velvet pigment
    let gloss_keep = 1.0 - 0.42 * smoothstep(0.62, 0.92, sl);
    let w = (eff * lip_amt * 0.78 * gloss_keep).clamp(0.0, 0.85);
    // SoftLight + Multiply blend preserves lip texture & creases
    let blend = |s: f32, c: f32| -> f32 {
        let mul_v = s * (0.45 + 0.72 * c);
        let soft = (1.0 - 2.0 * c) * s * s + 2.0 * c * s;
        (0.55 * soft + 0.45 * mul_v).clamp(0.0, 1.0)
    };
    rgba[idx] = ((sr * (1.0 - w) + blend(sr, shade[0]) * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    rgba[idx + 1] =
        ((sg * (1.0 - w) + blend(sg, shade[1]) * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    rgba[idx + 2] =
        ((sb * (1.0 - w) + blend(sb, shade[2]) * w) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
}

#[inline]
fn blend_blush(rgba: &mut [u8], idx: usize, fm: f32, g: f32, blush_amt: f32, shade: [f32; 3]) {
    let w = (fm * g * blush_amt * 0.42).clamp(0.0, 0.50);
    for c in 0..3 {
        let s = rgba[idx + c] as f32 / 255.0;
        let mul_v = s * (0.65 + 0.55 * shade[c]);
        let out = (s * (1.0 - w) + mul_v * w).clamp(0.0, 1.0);
        rgba[idx + c] = (out * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
    }
}

#[inline]
fn blend_contact(rgba: &mut [u8], idx: usize, im: f32, ring: f32, con_amt: f32, shade: [f32; 3]) {
    let sr = rgba[idx] as f32 / 255.0;
    let sg = rgba[idx + 1] as f32 / 255.0;
    let sb = rgba[idx + 2] as f32 / 255.0;
    let sl = rgb_to_luma_rec601(sr, sg, sb);
    // Protect bright specular catchlights inside iris
    let spec_keep = 1.0 - smoothstep(0.68, 0.90, sl);
    let w = (im * ring * con_amt * 0.72 * spec_keep).clamp(0.0, 0.78);
    let boost = (0.35 + 1.45 * sl).clamp(0.25, 1.35);
    rgba[idx] = ((sr * (1.0 - w) + (shade[0] * boost).min(1.0) * w) * 255.0 + 0.5)
        .clamp(0.0, 255.0) as u8;
    rgba[idx + 1] = ((sg * (1.0 - w) + (shade[1] * boost).min(1.0) * w) * 255.0 + 0.5)
        .clamp(0.0, 255.0) as u8;
    rgba[idx + 2] = ((sb * (1.0 - w) + (shade[2] * boost).min(1.0) * w) * 255.0 + 0.5)
        .clamp(0.0, 255.0) as u8;
}
