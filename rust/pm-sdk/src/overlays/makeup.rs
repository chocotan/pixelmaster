//! Display-domain CPU makeup for the v1 swatch palettes.

use super::palettes::{
    rgb_to_luma_rec601, smoothstep, BLUSH_SHADES, CONTACT_SHADES, LIPSTICK_SHADES, MAKEUP_THEMES,
};
use super::semantic_cache::{
    face_slot_mask, plane_bilinear_coords, sample_planes_at, CachedSemanticBounds, FrameViewport,
    SlotSelection,
};
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::body_parser::LocalToneSemantic;
use pm_engine::AdjustParams;
use pm_render_contract::makeup_presets::{FilterType, OverrideState};
use pm_render_contract::semantics::Bank;
use rayon::prelude::*;

const RAYON_PIXEL_THRESHOLD: usize = 8_192;
const MASK_CUTOFF: f32 = 0.01;

#[derive(Clone, Copy)]
struct Layer {
    shade: [f32; 3],
    degree: f32,
    filter: FilterType,
}

pub(super) struct ResolvedMakeup {
    blush: Option<Layer>,
    contact: Option<Layer>,
    lip: Option<Layer>,
}

impl ResolvedMakeup {
    pub(super) fn new(p: &AdjustParams) -> Self {
        let theme = (p.makeup_theme.round() as usize)
            .checked_sub(1)
            .and_then(|i| MAKEUP_THEMES.get(i));
        let theme_degree = (p.makeup_theme_amount / 100.0).clamp(0.0, 1.0);
        let resolve =
            |palette: &[[f32; 3]], filter, child: Option<(usize, f32)>, id: f32, amount: f32| {
                // v1: an empty selector inherits even with a cached degree; a selected
                // swatch at zero degree explicitly disables this child.
                let state = match id.round() as usize {
                    0 => OverrideState::Unset,
                    _ if amount <= 0.0 => OverrideState::None,
                    id => OverrideState::Preset((id, (amount / 100.0).clamp(0.0, 1.0))),
                };
                let (id, degree) = state.resolve(child.map(|(id, w)| (id, theme_degree * w)))?;
                let shade = *palette.get(id.checked_sub(1)?)?;
                (degree > MASK_CUTOFF).then_some(Layer {
                    shade,
                    degree,
                    filter,
                })
            };
        Self {
            blush: resolve(
                &BLUSH_SHADES,
                FilterType::Multiply,
                theme.map(|t| (t.blush_id, t.blush_weight)),
                p.makeup_blush_color,
                p.makeup_blush_amount,
            ),
            contact: resolve(
                &CONTACT_SHADES,
                FilterType::Normal,
                theme.map(|t| (t.contact_id, t.contact_weight)),
                p.makeup_contact_preset,
                p.makeup_contact_amount,
            ),
            lip: resolve(
                &LIPSTICK_SHADES,
                FilterType::SoftLight,
                theme.map(|t| (t.lip_id, t.lip_weight)),
                p.makeup_lip_color,
                p.makeup_lip_amount,
            ),
        }
    }

    pub(super) fn is_active(&self) -> bool {
        self.blush.is_some() || self.contact.is_some() || self.lip.is_some()
    }

    pub(super) fn apply(
        self,
        rgba: &mut [u8],
        bank: Bank<'_>,
        analysis: &PhotoAnalysis,
        table: &CachedSemanticBounds,
        viewport: &FrameViewport,
        selection: SlotSelection,
    ) {
        if let Some(layer) = self.blush {
            apply_cheek_blush_overlay(rgba, bank, analysis, table, viewport, selection, layer);
        }
        if let Some(layer) = self.contact {
            apply_contact_lens_overlay(rgba, bank, analysis, table, viewport, selection, layer);
        }
        if let Some(layer) = self.lip {
            apply_lipstick_overlay(rgba, bank, table, viewport, selection, layer);
        }
    }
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
    if fx0 >= fx1 || fy0 >= fy1 {
        return;
    }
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

fn apply_lipstick_overlay(
    rgba: &mut [u8],
    bank: Bank<'_>,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    layer: Layer,
) {
    let sem_lips = LocalToneSemantic::Lips as usize;
    let (slots, lip_bounds) = table.slots_and_bounds(&[sem_lips], selection);
    let Some([u0, v0, u1, v1]) = lip_bounds else {
        return;
    };
    // Collect with identical slot bits: absent protection planes stay empty in place.
    let lips = table.collect_planes(bank, sem_lips, slots);
    let teeth = table.collect_planes(bank, LocalToneSemantic::Teeth as usize, slots);
    let oral = table.collect_planes(bank, LocalToneSemantic::OralCavity as usize, slots);
    let bounds = viewport.project_source_box_to_frame(u0, v0, u1, v1);
    dispatch_overlay_rows(rgba, viewport.row_bytes(), bounds, |y, row| {
        let row_map = viewport.mapper.row_mapper(viewport.pixel_v(y));
        for x in bounds.0..bounds.1 {
            let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                continue;
            };
            let (x0, y0, x1, y1, tx, ty) = plane_bilinear_coords(viewport.pw, viewport.ph, u, v);
            let sample =
                |plane| sample_planes_at(std::slice::from_ref(plane), x0, y0, x1, y1, tx, ty);
            // Choose the strongest raw lip owner before protection; never let a
            // weaker overlapping face paint through that owner's open mouth.
            let mut coverage = 0.0;
            let mut protection = 0.0;
            for (i, lip) in lips.iter().enumerate() {
                let lm = sample(lip);
                if lm <= MASK_CUTOFF || lm < coverage {
                    continue;
                }
                let guard = sample(&teeth[i]).max(sample(&oral[i]));
                protection = if lm == coverage {
                    guard.max(protection)
                } else {
                    guard
                };
                coverage = lm;
            }
            layer.blend(&mut row[x * 4..], &[protection], &[coverage], true);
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
    layer: Layer,
) {
    let sem_face = LocalToneSemantic::FaceSkin as usize;
    let (face_slots, _) = table.slots_and_bounds(&[sem_face], selection);
    for (face_idx, face) in analysis.context.faces.iter().enumerate() {
        let f_slots = face_slot_mask(analysis, face_idx, face_slots);
        if f_slots == 0 {
            continue;
        }
        let Some(reg) = face.regions else { continue };
        let face_planes = table.collect_planes(bank, sem_face, f_slots);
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
            dispatch_overlay_rows(rgba, viewport.row_bytes(), bounds, |y, row| {
                let row_map = viewport.mapper.row_mapper(viewport.pixel_v(y));
                for x in bounds.0..bounds.1 {
                    let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                        continue;
                    };
                    let ny = (v - center_uv[1]) / ry_v.max(1e-5);
                    let nx = (u - center_uv[0]) / rx_u.max(1e-5);
                    let d2 = nx * nx + ny * ny;
                    if d2 > 4.5 {
                        continue;
                    }
                    let (x0, y0, x1, y1, tx, ty) =
                        plane_bilinear_coords(viewport.pw, viewport.ph, u, v);
                    let fm = sample_planes_at(&face_planes, x0, y0, x1, y1, tx, ty);
                    let g = (-0.55 * d2).exp();
                    layer.blend(&mut row[x * 4..], &[fm], &[g], false);
                }
            });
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
    layer: Layer,
) {
    let sem_iris = LocalToneSemantic::Iris as usize;
    let (iris_slots, _) = table.slots_and_bounds(&[sem_iris], selection);
    for (face_idx, face) in analysis.context.faces.iter().enumerate() {
        let f_slots = face_slot_mask(analysis, face_idx, iris_slots);
        if f_slots == 0 {
            continue;
        }
        let Some(reg) = face.regions else { continue };
        let iris_planes = table.collect_planes(bank, sem_iris, f_slots);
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
            dispatch_overlay_rows(rgba, viewport.row_bytes(), bounds, |y, row| {
                let row_map = viewport.mapper.row_mapper(viewport.pixel_v(y));
                for x in bounds.0..bounds.1 {
                    let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                        continue;
                    };
                    let r = ((u - cx_u) / ir_u.max(1e-5)).hypot((v - cy_v) / ir_v.max(1e-5));
                    let ring = smoothstep(0.26, 0.44, r) * (1.0 - smoothstep(0.80, 0.98, r));
                    if ring <= MASK_CUTOFF {
                        continue;
                    }
                    let (x0, y0, x1, y1, tx, ty) =
                        plane_bilinear_coords(viewport.pw, viewport.ph, u, v);
                    let im = sample_planes_at(&iris_planes, x0, y0, x1, y1, tx, ty);
                    let pixel = &mut row[x * 4..];
                    let luma =
                        rgb_to_luma_rec601(pixel[0] as f32, pixel[1] as f32, pixel[2] as f32)
                            / 255.0;
                    let keep = 1.0 - smoothstep(0.68, 0.90, luma);
                    layer.blend(pixel, &[im], &[ring * keep], false);
                }
            });
        }
    }
}

impl Layer {
    /// Inputs contain only selected mask channels. FILPMASK flips the clamped primary only.
    #[inline]
    fn blend(self, dst: &mut [u8], primary: &[f32], extra: &[f32], filpmask: bool) {
        let mask = |channels: &[f32]| channels.iter().sum::<f32>().clamp(0.0, 1.0);
        let primary = mask(primary);
        let primary = if filpmask { 1.0 - primary } else { primary };
        let m = self.degree * primary * mask(extra);
        if m <= MASK_CUTOFF {
            return;
        }
        let base = std::array::from_fn(|i| f32::from(dst[i]) / 255.0);
        let out = filter_rgb(self.filter, base, self.shade);
        for i in 0..3 {
            dst[i] = ((base[i] * (1.0 - m) + out[i] * m) * 255.0).round() as u8;
        }
    }
}

fn filter_rgb(filter: FilterType, base: [f32; 3], source: [f32; 3]) -> [f32; 3] {
    use FilterType::*;
    fn overlay(x: f32, y: f32) -> f32 {
        if x < 0.5 {
            2.0 * x * y
        } else {
            1.0 - 2.0 * (1.0 - x) * (1.0 - y)
        }
    }
    fn burn(x: f32, y: f32) -> f32 {
        if y == 0.0 {
            0.0
        } else {
            (1.0 - (1.0 - x) / y).max(0.0)
        }
    }
    fn dodge(x: f32, y: f32) -> f32 {
        if y == 1.0 {
            1.0
        } else {
            (x / (1.0 - y)).min(1.0)
        }
    }
    fn lightness([r, g, b]: [f32; 3]) -> f32 {
        (r.max(g).max(b) + r.min(g).min(b)) * 0.5
    }
    if filter == Color {
        // At fixed H,S the RGB offsets from L scale with min(L, 1-L).
        let l = lightness(base);
        let s = lightness(source);
        let scale = l.min(1.0 - l) / s.min(1.0 - s).max(1e-7);
        return source.map(|v| l + (v - s) * scale);
    }
    std::array::from_fn(|i| {
        let (x, y) = (base[i], source[i]);
        match filter {
            Normal => y,
            Multiply => x * y,
            // Same branches as s6_common.wgsl::softlight.
            SoftLight if y < 0.5 => 2.0 * x * y + x * x * (1.0 - 2.0 * y),
            SoftLight => x.sqrt() * (2.0 * y - 1.0) + 2.0 * x * (1.0 - y),
            Lighten => x.max(y),
            Screen => 1.0 - (1.0 - x) * (1.0 - y),
            Overlay => overlay(x, y),
            ColorBurn => burn(x, y),
            VividLight if y < 0.5 => burn(x, 2.0 * y),
            VividLight => dodge(x, 2.0 * (y - 0.5)),
            Darken => x.min(y),
            HardLight => overlay(y, x),
            ColorDodge => dodge(x, y),
            Color => unreachable!(),
            LinearLight if y < 0.5 => (x + 2.0 * y - 1.0).max(0.0),
            LinearLight => (x + 2.0 * (y - 0.5)).min(1.0),
            Add => (x + y).min(1.0),
            PinLight if y < 0.5 => x.min(2.0 * y),
            PinLight => x.max(2.0 * (y - 0.5)),
        }
    })
}
