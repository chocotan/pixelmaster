//! Display-domain makeup. Legacy swatches and typed catalog choices share mask ownership.

mod geometry;

use super::palettes::{
    rgb_to_luma_rec601, smoothstep, BLUSH_SHADES, CONTACT_SHADES, LIPSTICK_SHADES, MAKEUP_THEMES,
};
use super::semantic_cache::{
    face_slot_mask, plane_bilinear_coords, sample_planes_at, CachedSemanticBounds, FrameViewport,
    SlotSelection,
};
use crate::{
    FilterId, FilterType, LayerChoice, LipChoice, LipFinish, MakeupPresetsV2, OverrideState,
};
use anyhow::{ensure, Context, Result};
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::body_parser::LocalToneSemantic;
use pm_engine::AdjustParams;
use pm_render_contract::eye_material::EyelightBank;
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

#[derive(Clone, Copy, Default)]
pub(crate) struct ResolvedMakeup {
    blush: Option<Layer>,
    contact: Option<Layer>,
    lip: Option<(Layer, Option<LipFinish>)>,
}

// Catalog keys in PM swatch order. Blush 10 is MUBL000000010; key 5 uses
// the blush swatch, never the legacy contour hint.
const THEME_IDS: [u8; 7] = [1, 2, 4, 13, 6, 12, 24];
const BLUSH_IDS: [u8; 7] = [10, 8, 5, 6, 3, 7, 9];
const CONTACT_IDS: [u8; 8] = [1, 3, 2, 5, 6, 7, 8, 4];
// The ten PM swatches retain their theme IDs. Fill the other three keys with
// original mulberry, apricot and cranberry pigments in display sRGB.
const LIP_IDS: [u8; 10] = [9, 5, 12, 10, 6, 8, 11, 13, 1, 2];

fn lip_layer(c: LipChoice) -> Result<Layer> {
    let id = c.shade.get();
    ensure!((0.0..=100.0).contains(&c.degree), "invalid lipstick degree");
    let percent = c
        .finish
        .clamp_degree(usize::from(id), c.degree)
        .context("invalid lipstick shade or degree")?;
    let shade = match id {
        3 => [0.49, 0.13, 0.29],
        4 => [0.90, 0.43, 0.32],
        7 => [0.69, 0.075, 0.22],
        _ => {
            LIPSTICK_SHADES[LIP_IDS
                .iter()
                .position(|&key| key == id)
                .context("missing lipstick pigment")?]
        }
    };
    Ok(Layer {
        shade,
        degree: percent / 100.0,
        filter: c.filter_type.map_or(FilterType::Color, FilterId::family),
    })
}

fn degree(value: f32) -> Result<f32> {
    ensure!(
        (0.0..=100.0).contains(&value),
        "makeup degree must be in [0,100]"
    );
    Ok(value / 100.0)
}

fn layer(
    choice: LayerChoice<u8>,
    ids: &[u8],
    palette: &[[f32; 3]],
    default: FilterType,
) -> Result<Layer> {
    let index = ids
        .iter()
        .position(|&id| id == choice.id)
        .with_context(|| format!("unknown makeup layer ID {}", choice.id))?;
    Ok(Layer {
        shade: palette[index],
        degree: degree(choice.degree)?,
        filter: choice.filter_type.map_or(default, FilterId::family),
    })
}

pub(crate) fn resolve_makeup(p: &AdjustParams) -> Result<ResolvedMakeup> {
    let Some(presets) = p.makeup_presets else {
        return Ok(ResolvedMakeup::legacy(p));
    };
    ensure!(
        [
            p.makeup_theme,
            p.makeup_theme_amount,
            p.makeup_lip_color,
            p.makeup_lip_amount,
            p.makeup_contact_preset,
            p.makeup_contact_amount,
            p.makeup_blush_color,
            p.makeup_blush_amount
        ]
        .iter()
        .all(|&v| v == 0.0),
        "makeupPresets conflicts with legacy makeup controls"
    );
    ResolvedMakeup::default().with_overrides(presets)
}

pub(crate) fn face_layers(
    session: &crate::Session,
    recipe: &crate::Recipe,
) -> Result<Vec<(usize, ResolvedMakeup)>> {
    if recipe.makeup_face_overrides.is_empty() {
        return Ok(Vec::new());
    }
    let snapshot = session.gingiva_snapshot()?;
    let analysis = session
        .doc
        .analysis
        .as_ref()
        .context("missing makeup analysis")?;
    let base = resolve_makeup(&recipe.params)?;
    let slots = analysis.slot_faces();
    let mut layers = vec![base; slots.len()];
    for entry in &recipe.makeup_face_overrides {
        let index = snapshot
            .face_ids()
            .iter()
            .position(|&id| id == entry.face_id)
            .with_context(|| format!("unknown makeup face {}", entry.face_id))?;
        let slot = slots
            .iter()
            .position(|&face| face == index as i32)
            .with_context(|| format!("unmapped makeup face {}", entry.face_id))?;
        layers[slot] = base.with_overrides(entry.makeup_presets)?;
    }
    let active = recipe.params.active_face;
    let mut selected = Vec::new();
    for (slot, &face) in slots.iter().enumerate() {
        if face >= 0 && (active < 0.0 || active.round() as i32 == face) {
            selected.push((slot, layers[slot]));
        }
    }
    Ok(selected)
}

impl ResolvedMakeup {
    fn with_overrides(mut self, presets: MakeupPresetsV2) -> Result<Self> {
        ensure!(
            presets.catalog_version == 2,
            "unsupported makeup catalog version"
        );
        match presets.theme {
            OverrideState::Unset => (),
            OverrideState::None => self = Self::default(),
            OverrideState::Preset(theme) => {
                let i = THEME_IDS
                    .iter()
                    .position(|&id| id == theme.id)
                    .context("unknown makeup theme")?;
                degree(theme.degree)?;
                let t = &MAKEUP_THEMES[i];
                self = Self::default().with_overrides(MakeupPresetsV2 {
                    blush: OverrideState::Preset(LayerChoice {
                        id: if t.blush_id == 8 {
                            5
                        } else {
                            BLUSH_IDS[t.blush_id - 1]
                        },
                        degree: theme.degree * t.blush_weight,
                        filter_type: None,
                    }),
                    contact: OverrideState::Preset(LayerChoice {
                        id: CONTACT_IDS[t.contact_id - 1],
                        degree: theme.degree * t.contact_weight,
                        filter_type: None,
                    }),
                    lip: OverrideState::Preset(LipChoice {
                        shade: LIP_IDS[t.lip_id - 1].try_into().expect("PM theme shade"),
                        finish: LipFinish::Satin,
                        degree: theme.degree * t.lip_weight,
                        filter_type: None,
                    }),
                    ..Default::default()
                })?;
            }
        }
        self.blush = match presets.blush {
            OverrideState::Unset => self.blush,
            OverrideState::None => None,
            OverrideState::Preset(c) => {
                Some(layer(c, &BLUSH_IDS, &BLUSH_SHADES, FilterType::Multiply)?)
            }
        }
        .filter(|l| l.degree > MASK_CUTOFF);
        self.contact = match presets.contact {
            OverrideState::Unset => self.contact,
            OverrideState::None => None,
            OverrideState::Preset(c) => {
                let mut lens = layer(c, &CONTACT_IDS, &CONTACT_SHADES, FilterType::Normal)?;
                // Catalog opacity is independent of the strength slider and texture alpha.
                if c.id <= 6 {
                    lens.degree *= 0.85;
                }
                Some(lens)
            }
        }
        .filter(|l| l.degree > MASK_CUTOFF);
        self.lip = match presets.lip {
            OverrideState::Unset => self.lip,
            OverrideState::None => None,
            OverrideState::Preset(c) => Some((lip_layer(c)?, Some(c.finish))),
        }
        .filter(|(layer, _)| layer.degree > MASK_CUTOFF);
        Ok(self)
    }

    fn legacy(p: &AdjustParams) -> Self {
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
            )
            .map(|layer| (layer, None)),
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
        let meshes = if (self.contact.is_some() || self.lip.is_some())
            && analysis
                .context
                .faces
                .iter()
                .any(|face| face.landmarks_194.is_some())
        {
            crate::masks::build_eyelight_bank(analysis)
        } else {
            None
        };
        if let Some(layer) = self.contact {
            apply_contact_lens_overlay(
                rgba,
                bank,
                analysis,
                table,
                viewport,
                selection,
                meshes.as_ref(),
                layer,
            );
        }
        if let Some(layer) = self.lip {
            apply_lipstick_overlay(
                rgba,
                bank,
                table,
                viewport,
                selection,
                meshes.as_ref(),
                layer,
            );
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
    meshes: Option<&EyelightBank>,
    (layer, finish): (Layer, Option<LipFinish>),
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
    // collect_planes enumerates set bits in ascending slot order, including gaps.
    let owners: Vec<_> = (0..bank.slots())
        .filter(|slot| slots & (1 << slot) != 0)
        .map(|slot| {
            meshes
                .and_then(|bank| bank.lips().iter().find(|lip| lip.slot as usize == slot))
                .map(|lip| (&lip.mesh, geometry::lip_edge_scale(&lip.mesh)))
        })
        .collect();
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
                let mouth = (sample(&teeth[i]) + sample(&oral[i])).min(1.);
                let guard = if mouth >= lm {
                    1.
                } else {
                    let clip = owners[i].map_or(1., |(lip, edge_scale)| {
                        geometry::lip_coverage(
                            lip,
                            edge_scale,
                            [u * viewport.pw as f32, v * viewport.ph as f32],
                        )
                    });
                    1. - clip * (1. - mouth)
                };
                protection = if lm == coverage {
                    guard.max(protection)
                } else {
                    guard
                };
                coverage = lm;
            }
            let m = layer.degree * (1.0 - protection.clamp(0.0, 1.0)) * coverage.clamp(0.0, 1.0);
            let position = [u * viewport.src_wf, v * viewport.src_hf];
            layer.blend(&mut row[x * 4..], m, finish.map(|f| (f, position)));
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
        let mask = face
            .landmarks_194
            .as_deref()
            .and_then(|p| geometry::CheekMask::new(p, viewport));
        let (rx, ry) = (0.36 * iod, 0.28 * iod);
        let du = 2.2 * rx / viewport.src_wf;
        let dv = 2.2 * rx / viewport.src_hf;
        let bounds = viewport.project_source_box_to_frame(
            cheeks[0][0].min(cheeks[1][0]) - du,
            cheeks[0][1].min(cheeks[1][1]) - dv,
            cheeks[0][0].max(cheeks[1][0]) + du,
            cheeks[0][1].max(cheeks[1][1]) + dv,
        );
        // Both cheeks form one material. Evaluate it in the face basis and
        // composite once even where the two lobes meet over the nose.
        let edge = (-0.55_f32 * 4.5).exp();
        dispatch_overlay_rows(rgba, viewport.row_bytes(), bounds, |y, row| {
            let row_map = viewport.mapper.row_mapper(viewport.pixel_v(y));
            for x in bounds.0..bounds.1 {
                let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                    continue;
                };
                let distance = |[cx, cy]: [f32; 2]| {
                    let dx = (u - cx) * viewport.src_wf;
                    let dy = (v - cy) * viewport.src_hf;
                    ((dx * ex[0] + dy * ex[1]) / rx).powi(2)
                        + ((dx * ey[0] + dy * ey[1]) / ry).powi(2)
                };
                let d2 = distance(cheeks[0]).min(distance(cheeks[1]));
                if d2 > 4.5 {
                    continue;
                }
                let (x0, y0, x1, y1, tx, ty) =
                    plane_bilinear_coords(viewport.pw, viewport.ph, u, v);
                let fm = sample_planes_at(&face_planes, x0, y0, x1, y1, tx, ty);
                let clip = mask.as_ref().map_or(1., |mask| {
                    let at = |y| mask.at(x0, y) * (1. - tx) + mask.at(x1, y) * tx;
                    at(y0) * (1. - ty) + at(y1) * ty
                });
                // The finite PM material must reach zero at its support edge.
                let g = ((-0.55 * d2).exp() - edge) / (1. - edge);
                layer.blend(
                    &mut row[x * 4..],
                    layer.degree * fm.clamp(0., 1.) * g * clip,
                    None,
                );
            }
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_contact_lens_overlay(
    rgba: &mut [u8],
    bank: Bank<'_>,
    analysis: &PhotoAnalysis,
    table: &CachedSemanticBounds,
    viewport: &FrameViewport,
    selection: SlotSelection,
    meshes: Option<&EyelightBank>,
    layer: Layer,
) {
    let sem_iris = LocalToneSemantic::Iris as usize;
    let (iris_slots, _) = table.slots_and_bounds(&[sem_iris], selection);
    for (face_idx, face) in analysis.context.faces.iter().enumerate() {
        let f_slots = face_slot_mask(analysis, face_idx, iris_slots);
        if f_slots == 0 {
            continue;
        }
        let iris_planes = table.collect_planes(bank, sem_iris, f_slots);
        for side in 0..2 {
            let mesh = meshes.and_then(|bank| {
                bank.eyes()
                    .iter()
                    .find(|eye| eye.face as usize == face_idx && eye.side == side)
            });
            // Only older analyses without native points use the compatibility
            // geometry. A missing mesh on a measured face includes a closed eye.
            let legacy = face
                .regions
                .map(|r| if side == 0 { r.eye_l } else { r.eye_r });
            let [l, t, r, b] = if let Some(eye) = mesh {
                geometry::lens_bounds(eye, viewport)
            } else if let Some([cx, cy, radius]) =
                legacy.filter(|p| face.landmarks_194.is_none() && p[2] > 1.)
            {
                let extent = 0.48 * radius;
                [
                    (cx + 0.5 - extent) / viewport.src_wf,
                    (cy + 0.5 - extent) / viewport.src_hf,
                    (cx + 0.5 + extent) / viewport.src_wf,
                    (cy + 0.5 + extent) / viewport.src_hf,
                ]
            } else {
                continue;
            };
            let bounds = viewport.project_source_box_to_frame(l, t, r, b);
            dispatch_overlay_rows(rgba, viewport.row_bytes(), bounds, |y, row| {
                let row_map = viewport.mapper.row_mapper(viewport.pixel_v(y));
                for x in bounds.0..bounds.1 {
                    let Some((u, v)) = row_map.map_u(viewport.pixel_u(x)) else {
                        continue;
                    };
                    let ring = if let Some(eye) = mesh {
                        geometry::lens_coverage(
                            eye,
                            [u * viewport.pw as f32, v * viewport.ph as f32],
                        )
                    } else {
                        geometry::lens_ring(
                            ((2. * u - l - r) / (r - l)).hypot((2. * v - t - b) / (b - t)),
                        )
                    };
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
                    layer.blend(pixel, layer.degree * im.clamp(0., 1.) * (ring * keep), None);
                }
            });
        }
    }
}

// Preserve the source's diffuse relief; the selected filter colors the stain
// only. Broad reflections saturate gently, a polished surface has a narrow knee.
fn lip_material(
    finish: LipFinish,
    base: [f32; 3],
    pigment: [f32; 3],
    [x, y]: [f32; 2],
) -> [f32; 3] {
    let luma = rgb_to_luma_rec601(base[0], base[1], base[2]);
    let broad = smoothstep(0.26, 0.86, luma);
    let (density, reflection) = match finish {
        LipFinish::Matte => {
            let neutral = rgb_to_luma_rec601(pigment[0], pigment[1], pigment[2]);
            return pigment
                .map(|p| ((p + 0.14 * (p - neutral)) * (1.0 - 0.22 * broad)).clamp(0., 1.));
        }
        LipFinish::Satin => (0.72, 0.085 * broad),
        LipFinish::Creamy => (0.88, 0.24 * broad / (0.65 + broad)),
        LipFinish::Glossy => (0.81, 0.64 * smoothstep(0.56, 0.81, luma).powi(2)),
        LipFinish::Shimmer => {
            // Smooth intersecting waves anchored to the source, never the tile.
            let glint = ((0.91 * x + 0.38 * y).sin()
                + (0.27 * x - 1.13 * y).sin()
                + (0.63 * x + 0.79 * y).cos())
                / 3.0;
            let sparkle = smoothstep(0.38, 0.94, glint) * smoothstep(0.43, 0.76, luma);
            (0.78, 0.10 * broad + 0.32 * sparkle)
        }
    };
    std::array::from_fn(|i| {
        let stain = base[i] + density * (pigment[i] - base[i]);
        stain + reflection * (1.0 - stain)
    })
}

impl Layer {
    #[inline]
    fn blend(self, dst: &mut [u8], m: f32, material: Option<(LipFinish, [f32; 2])>) {
        if m <= MASK_CUTOFF {
            return;
        }
        let base = std::array::from_fn(|i| f32::from(dst[i]) / 255.0);
        let pigment = filter_rgb(self.filter, base, self.shade);
        let out = match material {
            Some((finish, position)) => lip_material(finish, base, pigment, position),
            None => pigment,
        };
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
