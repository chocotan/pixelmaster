use anyhow::Result;
use pm_render_contract::math::bilinear_mix_f32;
use pm_render_contract::semantics::{
    LocalToneSemantic, BANK_STRIDE, HAIR_HALO_SAMPLE_EXCLUSION, PERSON_SLOTS, SEMANTICS_PER_SLOT,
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
                || dilate_blur_2d(&outer_seed, edge, halo_r, 4),
                || dilate_blur_2d(&channels.face_excl, edge, face_r, 2),
            )
        },
        || {
            rayon::join(
                || dilate_blur_2d(&channels.clothes_excl, edge, clothes_r, clothes_blur),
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
