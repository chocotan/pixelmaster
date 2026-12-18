use anyhow::Result;
use pm_render_contract::math::bilinear_mix_f32;
use pm_render_contract::semantics::{
    LocalToneSemantic, BANK_STRIDE, FACE_PROTECTION, HAIR_HALO_SAMPLE_EXCLUSION, PERSON_SLOTS,
    SEMANTICS_PER_SLOT,
};
use rayon::prelude::*;

use crate::retouch::dsp::dilate_blur_2d;
use crate::retouch::features::{Context, Roi};

pub(super) struct HairHaloChannels {
    pub(super) hair: Vec<f32>,
    pub(super) face_excl: Vec<f32>,
    pub(super) clothes_excl: Vec<f32>,
    pub(super) other_person: Vec<f32>,
}

/// Hair masks share one source projection and bilinear stencil per pixel; semantic arithmetic
/// stays identical to `Context::mask`, including byte-to-f32 conversion before interpolation.
pub(super) fn hair_mask_channels(context: &Context, x: f64, y: f64, slot: usize) -> [f32; 4] {
    let a = &context.analysis;
    let xy = context.output_to_warped_source(x, y);
    let w = a.proxy_width as usize;
    let h = a.proxy_height as usize;
    let mx =
        (xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5).clamp(0.0, (w - 1) as f64);
    let my =
        (xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5).clamp(0.0, (h - 1) as f64);
    let ix = mx.floor() as usize;
    let iy = my.floor() as usize;
    let tx = (mx - ix as f64) as f32;
    let ty = (my - iy as f64) as f32;
    let offsets = [
        (iy * w + ix) * BANK_STRIDE,
        (iy * w + (ix + 1).min(w - 1)) * BANK_STRIDE,
        ((iy + 1).min(h - 1) * w + ix) * BANK_STRIDE,
        ((iy + 1).min(h - 1) * w + (ix + 1).min(w - 1)) * BANK_STRIDE,
    ];
    let bank = a.local_tone_bank.as_deref().unwrap();
    let sample = |channel: usize| {
        bilinear_mix_f32(
            bank[offsets[0] + channel] as f32 / 255.0,
            bank[offsets[1] + channel] as f32 / 255.0,
            bank[offsets[2] + channel] as f32 / 255.0,
            bank[offsets[3] + channel] as f32 / 255.0,
            tx,
            ty,
        )
    };
    let base = slot * SEMANTICS_PER_SLOT;
    let face = HAIR_HALO_SAMPLE_EXCLUSION
        .into_iter()
        .map(|sem| sample(base + sem.as_usize()))
        .reduce(f32::max)
        .unwrap();
    let mut other = 0.0f32;
    for s in 0..PERSON_SLOTS {
        if s != slot {
            other = other.max(sample(LocalToneSemantic::channel_index(
                s,
                LocalToneSemantic::WholePerson,
            )));
        }
    }
    [
        sample(base + LocalToneSemantic::Hair.as_usize()),
        face,
        sample(base + LocalToneSemantic::Clothes.as_usize()),
        other,
    ]
}

/// Compute source/anatomical-scaled `(outer_halo_r, core_erode_r)` on the `edge x edge` grid for `HairHalo`.
fn hair_halo_radii(context: &Context, roi: Roi, rect: [u32; 4], edge: usize) -> (usize, usize) {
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

    let face_id = context
        .analysis
        .slot_faces
        .get(roi.slot)
        .copied()
        .unwrap_or(-1);
    let face_size_src = usize::try_from(face_id)
        .ok()
        .and_then(|id| context.analysis.context.faces.get(id))
        .and_then(|f| {
            let fw = (f.bbox[2] - f.bbox[0]).abs() as f64;
            let fh = (f.bbox[3] - f.bbox[1]).abs() as f64;
            (fw > 1.0 && fh > 1.0 && fw.is_finite() && fh.is_finite()).then_some(fw.max(fh))
        })
        .unwrap_or(roi_src_edge / 1.45);

    let halo_src = (face_size_src * 0.28).clamp(roi_src_edge * 0.06, roi_src_edge * 0.22);
    let core_src = (face_size_src * 0.022).clamp(roi_src_edge * 0.010, roi_src_edge * 0.045);
    let edge_f = edge as f64;
    let outer_r = (halo_src * edge_f / roi_src_edge)
        .round()
        .clamp(20.0, 96.0) as usize;
    let erode_r = (core_src * edge_f / roi_src_edge)
        .round()
        .clamp(3.0, 12.0) as usize;
    (outer_r, erode_r)
}

pub(super) fn sample_hair_halo_channels(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
) -> Result<HairHaloChannels> {
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let origin = context.origin;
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
            let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
            for x in 0..edge {
                let px =
                    (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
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

/// 4x faster morphological dilation+feathering for wide radii (`dil_r >= 6`) on `>= 512` grids:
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
    let mut out = vec![0.0f32; edge * edge];
    let max_h = (half - 1) as f32;
    for y in 0..edge {
        let fy = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, max_h);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(half - 1);
        let ty = fy - y0 as f32;
        let row0 = y0 * half;
        let row1 = y1 * half;
        let dst = y * edge;
        for x in 0..edge {
            let fx = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, max_h);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(half - 1);
            let tx = fx - x0 as f32;
            let v = bilinear_mix_f32(
                small[row0 + x0],
                small[row0 + x1],
                small[row1 + x0],
                small[row1 + x1],
                tx,
                ty,
            );
            out[dst + x] = if v < (1.0 / 255.0) { 0.0 } else { v.clamp(0.0, 1.0) };
        }
    }
    out
}

/// Shared morphology for `MaskMode::HairHalo` (`person_halo = false`, aligned with `qsf.onnx`)
/// and `MaskMode::HairPersonHalo` (`person_halo = true`, person-surface `retouchHairStrand`).
pub(super) fn build_hair_halo_mask(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    channels: &HairHaloChannels,
    person_halo: bool,
) -> Vec<f32> {
    let (outer_r, _erode_r) = hair_halo_radii(context, roi, rect, edge);
    let halo_r = if person_halo {
        (outer_r * 2 / 3).clamp(12, 64)
    } else {
        outer_r
    };
    let (clothes_r, clothes_blur) = if person_halo {
        ((halo_r / 2).clamp(6, 28), 3)
    } else {
        ((halo_r / 10).clamp(1, 3), 2)
    };
    let face_r = (halo_r / 8).clamp(2, 5);
    let other_r = if person_halo {
        (halo_r / 8).clamp(1, 3)
    } else {
        (halo_r / 10).clamp(1, 3)
    };
    let outer_seed: Vec<f32> = channels
        .hair
        .iter()
        .map(|&h| if h >= 0.10 { (h / 0.40).clamp(0.0, 1.0) } else { 0.0 })
        .collect();
    let ((outer_halo, face_prot), (clothes_map, other_prot)) = rayon::join(
        || {
            rayon::join(
                || dilate_blur_2d_fast(&outer_seed, edge, halo_r, 4),
                || dilate_blur_2d(&channels.face_excl, edge, face_r, 2),
            )
        },
        || {
            rayon::join(
                || dilate_blur_2d_fast(&channels.clothes_excl, edge, clothes_r, clothes_blur),
                || dilate_blur_2d(&channels.other_person, edge, other_r, 2),
            )
        },
    );

    let mut halo = Vec::with_capacity(edge * edge);
    for i in 0..edge * edge {
        let keep_face = protect_keep(channels.face_excl[i], face_prot[i]);
        let keep_other = protect_keep(channels.other_person[i], other_prot[i]);
        let base = outer_halo[i].max(channels.hair[i]);
        let v = if person_halo {
            let person_gate = clothes_map[i].clamp(0.15, 1.0);
            (base * person_gate * keep_face * keep_other).clamp(0.0, 1.0)
        } else {
            let keep_clothes = protect_keep(channels.clothes_excl[i], clothes_map[i]);
            (base * keep_face * keep_clothes * keep_other).clamp(0.0, 1.0)
        };
        halo.push(if v < (1.0 / 255.0) { 0.0 } else { v });
    }
    halo
}

/// Sampled channels for `HairPersonHalo` v2 (`StageId::HairStrand`, matching
/// `ml/scripts/gen_hair_flyaway_hd10k.py::build_flyaway_masks` 1:1):
/// preserves `FaceSkin`, `NeckSkin`, `BodySkin`, and `Clothes` inside `WholePerson` while
/// strictly protecting facial organs (`FACE_PROTECTION`) and other person slots.
#[allow(dead_code)]
pub(super) struct HairPersonHaloChannels {
    pub(super) hair: Vec<f32>,
    pub(super) whole_person: Vec<f32>,
    pub(super) organ_excl: Vec<f32>,
    pub(super) other_person: Vec<f32>,
}

/// Single-projection bilinear semantic sampler for `HairPersonHalo` v2, matching
/// `ml/scripts/gen_hair_flyaway_hd10k.py::build_flyaway_masks`:
/// returns `[hair, whole_person, organ_excl, other_person]` where
/// `organ_excl = max(Brows, Eyes, Lips, Teeth, Mouth, OralCavity, EyeWhite, Iris)`
/// (does NOT exclude `FaceSkin`, `NeckSkin`, `BodySkin`, or `Clothes`).
#[allow(dead_code)]
pub(super) fn hair_person_mask_channels(
    context: &Context,
    x: f64,
    y: f64,
    slot: usize,
) -> [f32; 4] {
    let a = &context.analysis;
    let xy = context.output_to_warped_source(x, y);
    let w = a.proxy_width as usize;
    let h = a.proxy_height as usize;
    let mx =
        (xy[0] * a.proxy_width as f64 / a.source_width as f64 - 0.5).clamp(0.0, (w - 1) as f64);
    let my =
        (xy[1] * a.proxy_height as f64 / a.source_height as f64 - 0.5).clamp(0.0, (h - 1) as f64);
    let ix = mx.floor() as usize;
    let iy = my.floor() as usize;
    let tx = (mx - ix as f64) as f32;
    let ty = (my - iy as f64) as f32;
    let offsets = [
        (iy * w + ix) * BANK_STRIDE,
        (iy * w + (ix + 1).min(w - 1)) * BANK_STRIDE,
        ((iy + 1).min(h - 1) * w + ix) * BANK_STRIDE,
        ((iy + 1).min(h - 1) * w + (ix + 1).min(w - 1)) * BANK_STRIDE,
    ];
    let bank = a.local_tone_bank.as_deref().unwrap();
    let sample = |channel: usize| {
        bilinear_mix_f32(
            bank[offsets[0] + channel] as f32 / 255.0,
            bank[offsets[1] + channel] as f32 / 255.0,
            bank[offsets[2] + channel] as f32 / 255.0,
            bank[offsets[3] + channel] as f32 / 255.0,
            tx,
            ty,
        )
    };
    let base = slot * SEMANTICS_PER_SLOT;
    let organ_excl = FACE_PROTECTION
        .into_iter()
        .map(|sem| sample(base + sem.as_usize()))
        .reduce(f32::max)
        .unwrap();
    let mut other = 0.0f32;
    for s in 0..PERSON_SLOTS {
        if s != slot {
            other = other.max(sample(LocalToneSemantic::channel_index(
                s,
                LocalToneSemantic::WholePerson,
            )));
        }
    }
    [
        sample(base + LocalToneSemantic::Hair.as_usize()),
        sample(base + LocalToneSemantic::WholePerson.as_usize()),
        organ_excl,
        other,
    ]
}

/// Parallel ROI-grid sampler for `HairPersonHalo` v2, matching
/// `ml/scripts/gen_hair_flyaway_hd10k.py::build_flyaway_masks`.
#[allow(dead_code)]
pub(super) fn sample_hair_person_halo_channels(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    checkpoint: &(dyn Fn() -> Result<()> + Sync),
) -> Result<HairPersonHaloChannels> {
    let [l, t, r, b] = rect;
    let rw = (r - l) as usize;
    let rh = (b - t) as usize;
    let origin = context.origin;
    let n = edge * edge;
    let mut hair = vec![0.0; n];
    let mut whole_person = vec![0.0; n];
    let mut organ_excl = vec![0.0; n];
    let mut other_person = vec![0.0; n];
    hair.par_chunks_exact_mut(edge)
        .zip(whole_person.par_chunks_exact_mut(edge))
        .zip(organ_excl.par_chunks_exact_mut(edge))
        .zip(other_person.par_chunks_exact_mut(edge))
        .enumerate()
        .try_for_each(|(y, (((h_row, p_row), o_row), op_row))| -> Result<()> {
            checkpoint()?;
            let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
            for x in 0..edge {
                let px =
                    (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                let values = hair_person_mask_channels(context, px, py, roi.slot);
                h_row[x] = values[0];
                p_row[x] = values[1];
                o_row[x] = values[2];
                op_row[x] = values[3];
            }
            Ok(())
        })?;
    Ok(HairPersonHaloChannels {
        hair,
        whole_person,
        organ_excl,
        other_person,
    })
}

/// Person-surface flyaway halo mask v2 for `StageId::HairStrand`, matching
/// `ml/scripts/gen_hair_flyaway_hd10k.py::build_flyaway_masks` 1:1:
/// `hair_outer = dilate_blur_2d_fast(outer_seed, edge, halo_r, 4)`,
/// `org_prot = (dilate_blur_2d(organ_excl, edge, 4, 2) * 1.35).clamp(0, 1)`,
/// `other_prot = dilate_blur_2d(other_person, edge, other_r, 2)`,
/// `person_in = whole_person * (1 - org_prot) * keep_other`,
/// `strand_mask = (hair_outer * person_in).clamp(0, 1)` (strictly zero outside `WholePerson`).
#[allow(dead_code)]
pub(super) fn build_hair_person_halo_mask_v2(
    context: &Context,
    roi: Roi,
    rect: [u32; 4],
    edge: usize,
    channels: &HairPersonHaloChannels,
) -> Vec<f32> {
    let (outer_r, _erode_r) = hair_halo_radii(context, roi, rect, edge);
    let halo_r = (outer_r * 2 / 3).clamp(12, 64);
    let other_r = (halo_r / 8).clamp(1, 3);
    let outer_seed: Vec<f32> = channels
        .hair
        .iter()
        .map(|&h| if h >= 0.10 { (h / 0.40).clamp(0.0, 1.0) } else { 0.0 })
        .collect();
    let (hair_outer, (org_prot_raw, other_prot)) = rayon::join(
        || dilate_blur_2d_fast(&outer_seed, edge, halo_r, 4),
        || {
            rayon::join(
                || dilate_blur_2d(&channels.organ_excl, edge, 4, 2),
                || dilate_blur_2d(&channels.other_person, edge, other_r, 2),
            )
        },
    );

    let mut strand_mask = Vec::with_capacity(edge * edge);
    for i in 0..edge * edge {
        let org_prot = (org_prot_raw[i] * 1.35).clamp(0.0, 1.0);
        let keep_other = protect_keep(channels.other_person[i], other_prot[i]);
        let person_in = (channels.whole_person[i] * (1.0 - org_prot) * keep_other).clamp(0.0, 1.0);
        let v = (hair_outer[i] * person_in).clamp(0.0, 1.0);
        strand_mask.push(if v < (1.0 / 255.0) { 0.0 } else { v });
    }
    strand_mask
}
