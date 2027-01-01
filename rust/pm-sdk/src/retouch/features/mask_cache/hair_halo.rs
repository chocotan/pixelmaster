//! HairFlyaway edits the outer halo. HairStrand only edits the person surface.
mod anatomy;
mod ownership;

use super::MaskRequest;
use anatomy::PersonHaloAnatomyGuard;
use anyhow::Result;
use ownership::voronoi_other_hair_protection;
use pm_render_contract::math::bilinear_mix_f32;
use pm_render_contract::semantics::{
    FineSemantic, LocalToneSemantic, FACE_PROTECTION, HAIR_HALO_SAMPLE_EXCLUSION,
    HAIR_PERSON_HALO_FINE_EXCLUSION,
};
use rayon::prelude::*;

use crate::retouch::dsp::{dilate_blur_2d, smoothstep};
use crate::retouch::features::{Context, Roi};

pub(super) struct HairHaloChannels {
    hair: Vec<f32>,
    face_excl: Vec<f32>,
    clothes_excl: Vec<f32>,
    other_person: Vec<f32>,
}

/// Hair masks share one source projection and bilinear stencil per pixel; semantic arithmetic
/// stays identical to `Context::mask`, including byte-to-f32 conversion before interpolation.
pub(super) fn hair_mask_channels(context: &Context, x: f64, y: f64, slot: usize) -> [f32; 4] {
    let point = context.semantic_point(x, y);
    let sample = |sem: LocalToneSemantic| point.mask(slot, sem.as_usize());
    [
        sample(LocalToneSemantic::Hair),
        point.max_mask(slot, &HAIR_HALO_SAMPLE_EXCLUSION),
        sample(LocalToneSemantic::Clothes),
        point.others(slot),
    ]
}

/// Convert the face-scaled halo radius to model-grid pixels.
fn halo_radius(context: &Context, roi: Roi, rect: [u32; 4], edge: usize) -> usize {
    const HALO_FACE_RATIO: f64 = 0.28;
    const MIN_ROI_RATIO: f64 = 0.06;
    const MAX_ROI_RATIO: f64 = 0.22;
    let cw_f = context.canvas.0.max(1) as f64;
    let ch_f = context.canvas.1.max(1) as f64;
    let gl = (rect[0] + context.origin[0]) as f64;
    let gt = (rect[1] + context.origin[1]) as f64;
    let gr = (rect[2] + context.origin[0]) as f64;
    let gb = (rect[3] + context.origin[1]) as f64;
    let p0 = context
        .geometry
        .output_to_source_boundary([gl / cw_f, gt / ch_f]);
    let p1 = context
        .geometry
        .output_to_source_boundary([gr / cw_f, gb / ch_f]);
    let roi_src_edge = (p1[0] - p0[0]).abs().max((p1[1] - p0[1]).abs()).max(1.0);

    let face_size_src = context
        .face_for_slot(roi.slot)
        .and_then(|f| {
            let fw = (f.bbox[2] - f.bbox[0]).abs() as f64;
            let fh = (f.bbox[3] - f.bbox[1]).abs() as f64;
            (fw > 1.0 && fh > 1.0 && fw.is_finite() && fh.is_finite()).then_some(fw.max(fh))
        })
        .unwrap_or(roi_src_edge / super::super::flyaway::HEAD_TO_FACE_RATIO);

    let halo_src = (face_size_src * HALO_FACE_RATIO)
        .clamp(roi_src_edge * MIN_ROI_RATIO, roi_src_edge * MAX_ROI_RATIO);
    (halo_src * edge as f64 / roi_src_edge)
        .round()
        .clamp(20.0, 96.0) as usize
}

fn halo_seed(hair: &[f32]) -> Vec<f32> {
    hair.iter()
        .map(|&h| {
            if h >= 0.10 {
                (h / 0.40).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect()
}

pub(super) fn sample_hair_halo_channels(request: MaskRequest<'_>) -> Result<HairHaloChannels> {
    let MaskRequest {
        context,
        roi,
        edge,
        checkpoint,
        ..
    } = request;
    let grid = request.grid();
    let n = edge * edge;
    let mut hair = vec![0.0; n];
    let mut face_excl = vec![0.0; n];
    let mut clothes_excl = vec![0.0; n];
    let mut other_person = vec![0.0; n];
    hair.par_chunks_exact_mut(edge)
        .zip(face_excl.par_chunks_exact_mut(edge))
        .zip(clothes_excl.par_chunks_exact_mut(edge))
        .zip(other_person.par_chunks_exact_mut(edge))
        .enumerate()
        .try_for_each(|(y, (((h_row, f_row), c_row), o_row))| -> Result<()> {
            checkpoint()?;
            let py = grid.y(y);
            for x in 0..edge {
                let px = grid.x(x);
                let values = hair_mask_channels(context, px, py, roi.slot);
                h_row[x] = values[0];
                f_row[x] = values[1];
                c_row[x] = values[2];
                o_row[x] = values[3];
            }
            Ok(())
        })?;
    Ok(HairHaloChannels {
        hair,
        face_excl,
        clothes_excl,
        other_person,
    })
}

#[inline]
fn protect_keep(raw: f32, prot: f32) -> f32 {
    if raw >= 0.75 {
        0.0
    } else {
        1.0 - (prot * 1.25).clamp(0.0, 1.0)
    }
}

/// Morphological dilation and feathering for wide radii (`dil_r >= 6`) on `>= 512` grids:
/// 2x2 max-pool -> separable `dilate_blur_2d` at half resolution -> bilinear upsample.
fn dilate_blur_2d_fast(src: &[f32], edge: usize, dil_r: usize, blur_r: usize) -> Vec<f32> {
    if edge < 512 || !edge.is_multiple_of(2) || dil_r < 6 {
        return dilate_blur_2d(src, edge, dil_r, blur_r);
    }
    let half = edge / 2;
    let mut down = vec![0.0f32; half * half];
    for hy in 0..half {
        let r0 = (hy * 2) * edge;
        let r1 = r0 + edge;
        let dst = hy * half;
        for hx in 0..half {
            let x0 = hx * 2;
            down[dst + hx] = src[r0 + x0]
                .max(src[r0 + x0 + 1])
                .max(src[r1 + x0])
                .max(src[r1 + x0 + 1]);
        }
    }
    let small = dilate_blur_2d(&down, half, dil_r.div_ceil(2), blur_r.div_ceil(2));
    upsample(&small, half, edge, |v| {
        if v < 1.0 / 255.0 {
            0.0
        } else {
            v.clamp(0.0, 1.0)
        }
    })
}

/// Both halo dilation and neighboring-hair separation use model-grid pixel centers.
fn upsample(src: &[f32], side: usize, edge: usize, finish: impl Fn(f32) -> f32) -> Vec<f32> {
    let mut out = vec![0.0f32; edge * edge];
    let max_coord = (side - 1) as f32;
    let inv_s = side as f32 / edge as f32;
    for y in 0..edge {
        let fy = ((y as f32 + 0.5) * inv_s - 0.5).clamp(0.0, max_coord);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(side - 1);
        let ty = fy - y0 as f32;
        let r0 = y0 * side;
        let r1 = y1 * side;
        let dst = y * edge;
        for x in 0..edge {
            let fx = ((x as f32 + 0.5) * inv_s - 0.5).clamp(0.0, max_coord);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(side - 1);
            let tx = fx - x0 as f32;
            out[dst + x] = finish(bilinear_mix_f32(
                src[r0 + x0],
                src[r0 + x1],
                src[r1 + x0],
                src[r1 + x1],
                tx,
                ty,
            ));
        }
    }
    out
}

/// Outer silhouette. Strands inside the person silhouette use their own
/// support, seam and headwear rules in build_hair_person_halo_mask.
pub(super) fn build_hair_halo_mask(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    channels: &HairHaloChannels,
) -> Vec<f32> {
    let halo_r = halo_radius(context, roi, rect, edge);
    let clothes_r = (halo_r / 10).clamp(1, 3);
    let face_r = (halo_r / 8).clamp(2, 5);
    let other_r = (halo_r / 10).clamp(1, 3);
    let outer_seed = halo_seed(&channels.hair);
    let ((outer_halo, face_prot), (clothes_map, other_prot)) = rayon::join(
        || {
            rayon::join(
                || dilate_blur_2d_fast(&outer_seed, edge, halo_r, 4),
                || dilate_blur_2d(&channels.face_excl, edge, face_r, 2),
            )
        },
        || {
            rayon::join(
                || dilate_blur_2d_fast(&channels.clothes_excl, edge, clothes_r, 2),
                || dilate_blur_2d(&channels.other_person, edge, other_r, 2),
            )
        },
    );

    let mut halo = Vec::with_capacity(edge * edge);
    for i in 0..edge * edge {
        let keep_face = protect_keep(channels.face_excl[i], face_prot[i]);
        let keep_other = protect_keep(channels.other_person[i], other_prot[i]);
        let base = outer_halo[i].max(channels.hair[i]);
        let keep_clothes = protect_keep(channels.clothes_excl[i], clothes_map[i]);
        let v = (base * keep_face * keep_clothes * keep_other).clamp(0.0, 1.0);
        halo.push(if v < (1.0 / 255.0) { 0.0 } else { v });
    }
    halo
}

/// Sampled channels for `HairPersonHalo` (`StageId::HairStrand`):
/// preserves `FaceSkin`, `NeckSkin`, `BodySkin`, and lower `Clothes` inside `WholePerson` while
/// protecting facial organs (`FACE_PROTECTION`), landmark nose geometry, glasses (`EyeGlasses`),
/// headwear/accessories, and other person slots (including multi-person Voronoi hair boundary).
pub(super) struct HairPersonHaloChannels {
    hair: Vec<f32>,
    whole_person: Vec<f32>,
    person_surface: Vec<f32>,
    organ_excl: Vec<f32>,
    other_person: Vec<f32>,
    other_hair: Vec<f32>,
}

/// Parallel ROI-grid sampler for `HairPersonHalo`.
pub(super) fn sample_hair_person_halo_channels(
    request: MaskRequest<'_>,
) -> Result<HairPersonHaloChannels> {
    let MaskRequest {
        context,
        roi,
        edge,
        checkpoint,
        ..
    } = request;
    let grid = request.grid();
    let n = edge * edge;
    let slot = roi.slot;
    let slot_count = context.slot_count();
    let anatomy_guard = PersonHaloAnatomyGuard::for_slot(context, slot);

    let mut hair = vec![0.0; n];
    let mut whole_person = vec![0.0; n];
    let mut person_surface = vec![0.0; n];
    let mut organ_excl = vec![0.0; n];
    let mut other_person = vec![0.0; n];
    let mut other_hair = vec![0.0; n];
    hair.par_chunks_exact_mut(edge)
        .zip(whole_person.par_chunks_exact_mut(edge))
        .zip(person_surface.par_chunks_exact_mut(edge))
        .zip(organ_excl.par_chunks_exact_mut(edge))
        .zip(other_person.par_chunks_exact_mut(edge))
        .zip(other_hair.par_chunks_exact_mut(edge))
        .enumerate()
        .try_for_each(
            |(y, (((((h_row, p_row), s_row), o_row), op_row), oh_row))| -> Result<()> {
                checkpoint()?;
                let py = grid.y(y);
                for x in 0..edge {
                    let px = grid.x(x);
                    let point = context.semantic_point(px, py);
                    let sample = |sem: LocalToneSemantic| point.mask(slot, sem.as_usize());

                    let h_val = sample(LocalToneSemantic::Hair);
                    let wp_val = sample(LocalToneSemantic::WholePerson);
                    let clothes = sample(LocalToneSemantic::Clothes);
                    let face_organs = point.max_mask(slot, &FACE_PROTECTION);
                    let fine_excl = HAIR_PERSON_HALO_FINE_EXCLUSION
                        .into_iter()
                        .chain([FineSemantic::LeftHand, FineSemantic::RightHand])
                        .map(|part| point.fine_mask(slot, part))
                        .fold(0.0, f32::max);

                    // Protect unexplained non-skin/non-hair/non-clothes person accessories (bags, props)
                    // without triggering on hair/skin transitions where part probabilities sum to ~1.
                    let skin_sum = sample(LocalToneSemantic::AllSkin).max(
                        sample(LocalToneSemantic::FaceSkin)
                            + sample(LocalToneSemantic::BodySkin)
                            + sample(LocalToneSemantic::NeckSkin),
                    );
                    let known_sum = (h_val
                        + skin_sum
                        + clothes
                        + sample(LocalToneSemantic::AllFace)
                        + face_organs)
                        .clamp(0.0, 1.0);
                    let accessory_residual = smoothstep(0.35, 0.70, (wp_val - known_sum).max(0.0));

                    let (nose_prot, headwear_prot) = if let Some(guard) = anatomy_guard.as_ref() {
                        let src_xy = context.output_to_warped_source(px, py);
                        // Geometry returns source boundaries. Landmarks index pixel centers.
                        let (sx, sy) = ((src_xy[0] - 0.5) as f32, (src_xy[1] - 0.5) as f32);
                        let headwear = if clothes > 0.05 && guard.is_above_headwear_line(sx, sy) {
                            clothes
                        } else {
                            0.0
                        };
                        (guard.nose_protection(sx, sy), headwear)
                    } else {
                        (0.0, 0.0)
                    };

                    let o_hair = if slot_count > 1 {
                        (0..slot_count)
                            .filter(|&s| s != slot)
                            .map(|s| point.mask(s, LocalToneSemantic::Hair.as_usize()))
                            .fold(0.0, f32::max)
                    } else {
                        0.0
                    };

                    // Non-hair person surfaces (face/neck/body skin + below-eyeline clothes):
                    // restricts `HairStrand` strictly to interior person surfaces so outer hair-to-bg
                    // silhouettes belong exclusively to `HairFlyaway`.
                    let surface_clothes = if headwear_prot > 0.0 { 0.0 } else { clothes };
                    let surface_val =
                        smoothstep(0.25, 0.60, (skin_sum + surface_clothes).clamp(0.0, 1.0));

                    h_row[x] = h_val;
                    p_row[x] = wp_val;
                    s_row[x] = surface_val;
                    o_row[x] = face_organs
                        .max(fine_excl)
                        .max(nose_prot)
                        .max(headwear_prot)
                        .max(accessory_residual);
                    op_row[x] = point.others(slot);
                    oh_row[x] = o_hair;
                }
                Ok(())
            },
        )?;
    Ok(HairPersonHaloChannels {
        hair,
        whole_person,
        person_surface,
        organ_excl,
        other_person,
        other_hair,
    })
}

/// Person-surface flyaway halo mask for `StageId::HairStrand`:
/// 1. Small morphological opening on `WholePerson` removes wispy background protrusion spikes;
/// 2. Protects facial organs (`FACE_PROTECTION`), landmark nose geometry, glasses (`EyeGlasses`),
///    headwear/accessories, other person slots, and multi-person Voronoi hair boundaries;
/// 3. Strictly zero outside the opened `WholePerson` silhouette.
pub(super) fn build_hair_person_halo_mask(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    channels: &HairPersonHaloChannels,
) -> Vec<f32> {
    let outer_r = halo_radius(context, roi, rect, edge);
    let halo_r = (outer_r * 2 / 3).clamp(12, 64);
    let other_r = (halo_r / 8).clamp(1, 3);
    let surface_r = if edge >= 64 {
        (edge / 64).clamp(4, 8)
    } else {
        0
    };
    let outer_seed = halo_seed(&channels.hair);
    let ((hair_outer, (person_opened, surface_halo)), ((org_prot_raw, other_prot), voronoi_prot)) =
        rayon::join(
            || {
                rayon::join(
                    || dilate_blur_2d_fast(&outer_seed, edge, halo_r, 4),
                    || {
                        rayon::join(
                            || super::super::flyaway::open_person(&channels.whole_person, edge),
                            || {
                                if surface_r > 0 {
                                    Some(dilate_blur_2d_fast(
                                        &channels.person_surface,
                                        edge,
                                        surface_r,
                                        3,
                                    ))
                                } else {
                                    None
                                }
                            },
                        )
                    },
                )
            },
            || {
                rayon::join(
                    || {
                        rayon::join(
                            || dilate_blur_2d(&channels.organ_excl, edge, 4, 2),
                            || dilate_blur_2d(&channels.other_person, edge, other_r, 2),
                        )
                    },
                    || voronoi_other_hair_protection(&channels.hair, &channels.other_hair, edge),
                )
            },
        );

    let mut strand_mask = Vec::with_capacity(edge * edge);
    for i in 0..edge * edge {
        let org_prot = (org_prot_raw[i] * 1.35).clamp(0.0, 1.0);
        let keep_other = protect_keep(channels.other_person[i], other_prot[i]);
        let keep_voronoi = voronoi_prot
            .as_ref()
            .map_or(1.0, |vp| (1.0 - vp[i]).clamp(0.0, 1.0));
        let surf_gate = surface_halo.as_ref().map_or(1.0, |sh| sh[i]);
        let person_in =
            (person_opened[i] * surf_gate * (1.0 - org_prot) * keep_other * keep_voronoi)
                .clamp(0.0, 1.0);
        let v = (hair_outer[i] * person_in).clamp(0.0, 1.0);
        strand_mask.push(if v < (1.0 / 255.0) { 0.0 } else { v });
    }
    strand_mask
}
