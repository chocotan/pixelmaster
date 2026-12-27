use anyhow::Result;
use pm_ai::anatomy::{lm106, lm194};
use pm_render_contract::math::bilinear_mix_f32;
use pm_render_contract::semantics::{
    LocalToneSemantic, FACE_PROTECTION, HAIR_HALO_SAMPLE_EXCLUSION,
    HAIR_PERSON_HALO_FINE_EXCLUSION,
};
use rayon::prelude::*;

use crate::retouch::dsp::blur::{box_blur_gray_2d, morph_extrema_2d};
use crate::retouch::dsp::{dilate_blur_2d, smoothstep};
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
    let point = context.semantic_point(x, y);
    let sample = |sem: LocalToneSemantic| point.mask(slot, sem.as_usize());
    [
        sample(LocalToneSemantic::Hair),
        HAIR_HALO_SAMPLE_EXCLUSION.into_iter().map(sample).fold(0.0, f32::max),
        sample(LocalToneSemantic::Clothes),
        point.others(slot),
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

    let face_id = context.slot_faces[roi.slot];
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

/// Source-space anatomical nose & headwear guard derived from the slot's detected face.
struct PersonHaloAnatomyGuard {
    nose_bridge_top: [f32; 2],
    nose_tip: [f32; 2],
    nose_center: [f32; 2],
    nose_u: [f32; 2],
    nose_v: [f32; 2],
    bridge_r: f32,
    alar_rx: f32,
    alar_ry: f32,
    eye_mid: [f32; 2],
    face_down: [f32; 2],
    headwear_up_margin: f32,
}

impl PersonHaloAnatomyGuard {
    fn for_slot(context: &Context, slot: usize) -> Option<Self> {
        let face_id = *context.slot_faces.get(slot)?;
        let face = usize::try_from(face_id)
            .ok()
            .and_then(|id| context.analysis.context.faces.get(id))?;
        let fw = (face.bbox[2] - face.bbox[0]).abs();
        let fh = (face.bbox[3] - face.bbox[1]).abs();
        if !fw.is_finite() || !fh.is_finite() || fw < 4.0 || fh < 4.0 {
            return None;
        }
        let finite2 = |p: [f32; 2]| p[0].is_finite() && p[1].is_finite();
        let (bridge_top, tip, subnasale, l_wing, r_wing, eye_mid, chin) = if let Some(lm) = face
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() >= lm194::BASE_142)
        {
            let le = lm[lm194::LEFT_EYE_TOP];
            let re = lm[lm194::RIGHT_EYE_TOP];
            (
                lm[lm194::NOSE_BRIDGE_TOP],
                lm[lm194::NOSE_TIP],
                lm[lm194::NOSE_SUBNASALE],
                lm[lm194::NOSE_LEFT_WING],
                lm[lm194::NOSE_RIGHT_WING],
                [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5],
                lm[lm194::CHIN_TIP],
            )
        } else if face.landmarks.len() == lm106::COUNT {
            let lm = &face.landmarks;
            let le = lm[lm106::LEFT_EYE_TOP];
            let re = lm[lm106::RIGHT_EYE_TOP];
            (
                lm[lm106::NOSE_BRIDGE_TOP],
                lm[lm106::NOSE_TIP],
                lm[lm106::NOSE_SUBNASALE],
                lm[lm106::NOSE_LEFT_WING],
                lm[lm106::NOSE_RIGHT_WING],
                [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5],
                lm[lm106::CHIN_TIP],
            )
        } else {
            let nose = face.kps[2];
            if !finite2(nose) {
                return None;
            }
            let le = face.kps[0];
            let re = face.kps[1];
            let eye_m = if finite2(le) && finite2(re) {
                [(le[0] + re[0]) * 0.5, (le[1] + re[1]) * 0.5]
            } else {
                [nose[0], nose[1] - fh * 0.16]
            };
            (
                [nose[0], nose[1] - fh * 0.14],
                nose,
                [nose[0], nose[1] + fh * 0.06],
                [nose[0] - fw * 0.11, nose[1] + fh * 0.03],
                [nose[0] + fw * 0.11, nose[1] + fh * 0.03],
                eye_m,
                [0.5 * (face.bbox[0] + face.bbox[2]), face.bbox[3]],
            )
        };
        if ![bridge_top, tip, subnasale, l_wing, r_wing, eye_mid, chin]
            .into_iter()
            .all(finite2)
        {
            return None;
        }

        let wing_dx = r_wing[0] - l_wing[0];
        let wing_dy = r_wing[1] - l_wing[1];
        let wing_w = wing_dx.hypot(wing_dy);
        let (nose_u, nose_v) = if wing_w > 1.5 {
            let ux = wing_dx / wing_w;
            let uy = wing_dy / wing_w;
            let (vx, vy) = (-uy, ux);
            let down_sign =
                if (subnasale[0] - bridge_top[0]) * vx + (subnasale[1] - bridge_top[1]) * vy >= 0.0
                {
                    1.0
                } else {
                    -1.0
                };
            ([ux, uy], [vx * down_sign, vy * down_sign])
        } else {
            ([1.0, 0.0], [0.0, 1.0])
        };

        let down_dx = chin[0] - eye_mid[0];
        let down_dy = chin[1] - eye_mid[1];
        let down_len = down_dx.hypot(down_dy);
        let face_down = if down_len > 2.0 {
            [down_dx / down_len, down_dy / down_len]
        } else {
            [0.0, 1.0]
        };

        let tip_to_sub = (subnasale[0] - tip[0]).hypot(subnasale[1] - tip[1]);
        let bridge_r = (wing_w * 0.24).max(fw * 0.055).max(1.5);
        let alar_rx = (wing_w * 0.62).max(fw * 0.115).max(2.5);
        let alar_ry = (tip_to_sub * 0.95).max(wing_w * 0.36).max(2.5);
        let nose_center = [
            0.25 * (tip[0] + subnasale[0] + l_wing[0] + r_wing[0]),
            0.25 * (tip[1] + subnasale[1] + l_wing[1] + r_wing[1]),
        ];

        Some(Self {
            nose_bridge_top: bridge_top,
            nose_tip: tip,
            nose_center,
            nose_u,
            nose_v,
            bridge_r,
            alar_rx,
            alar_ry,
            eye_mid,
            face_down,
            headwear_up_margin: (fh * 0.12).max(4.0),
        })
    }

    #[inline]
    fn nose_protection(&self, sx: f32, sy: f32) -> f32 {
        // Capsule distance to nose bridge segment (bridge_top -> tip)
        let bx = self.nose_tip[0] - self.nose_bridge_top[0];
        let by = self.nose_tip[1] - self.nose_bridge_top[1];
        let bl2 = bx * bx + by * by;
        let t = if bl2 > 1e-4 {
            (((sx - self.nose_bridge_top[0]) * bx + (sy - self.nose_bridge_top[1]) * by) / bl2)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = self.nose_bridge_top[0] + bx * t;
        let py = self.nose_bridge_top[1] + by * t;
        let d_bridge = (sx - px).hypot(sy - py) / self.bridge_r;

        // Oriented ellipse covering nose tip, alar wings, and nostrils
        let dx = sx - self.nose_center[0];
        let dy = sy - self.nose_center[1];
        let lu = (dx * self.nose_u[0] + dy * self.nose_u[1]) / self.alar_rx;
        let lv = (dx * self.nose_v[0] + dy * self.nose_v[1]) / self.alar_ry;
        let d_alar = lu.hypot(lv);

        let d_norm = d_bridge.min(d_alar);
        1.0 - smoothstep(0.85, 1.18, d_norm)
    }

    /// Returns true for points strictly above the eyebrow/forehead line where `Clothes` pixels
    /// represent hats, crowns, hairbands, or headpieces rather than collars/shirts.
    #[inline]
    fn is_above_headwear_line(&self, sx: f32, sy: f32) -> bool {
        let proj_down =
            (sx - self.eye_mid[0]) * self.face_down[0] + (sy - self.eye_mid[1]) * self.face_down[1];
        proj_down < -self.headwear_up_margin
    }
}

/// Sampled channels for `HairPersonHalo` v2 (`StageId::HairStrand`):
/// preserves `FaceSkin`, `NeckSkin`, `BodySkin`, and lower `Clothes` inside `WholePerson` while
/// protecting facial organs (`FACE_PROTECTION`), landmark nose geometry, glasses (`EyeGlasses`),
/// headwear/accessories, and other person slots (including multi-person Voronoi hair boundary).
pub(super) struct HairPersonHaloChannels {
    pub(super) hair: Vec<f32>,
    pub(super) whole_person: Vec<f32>,
    pub(super) person_surface: Vec<f32>,
    pub(super) organ_excl: Vec<f32>,
    pub(super) other_person: Vec<f32>,
    pub(super) other_hair: Vec<f32>,
}

/// Single-projection bilinear semantic sampler for `HairPersonHalo` v2:
/// returns `[hair, whole_person, organ_excl, other_person]` where
/// `organ_excl` covers `FACE_PROTECTION` plus `EyeGlasses` and unexplained accessory residuals.
#[allow(dead_code)]
pub(super) fn hair_person_mask_channels(
    context: &Context,
    x: f64,
    y: f64,
    slot: usize,
) -> [f32; 4] {
    let point = context.semantic_point(x, y);
    let sample = |sem: LocalToneSemantic| point.mask(slot, sem.as_usize());
    let face_organs = FACE_PROTECTION.into_iter().map(sample).fold(0.0, f32::max);
    let fine_excl = HAIR_PERSON_HALO_FINE_EXCLUSION
        .into_iter()
        .map(|part| point.fine_mask(slot, part))
        .fold(0.0, f32::max);
    [
        sample(LocalToneSemantic::Hair),
        sample(LocalToneSemantic::WholePerson),
        face_organs.max(fine_excl),
        point.others(slot),
    ]
}

/// Parallel ROI-grid sampler for `HairPersonHalo` v2.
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
        .try_for_each(|(y, (((((h_row, p_row), s_row), o_row), op_row), oh_row))| -> Result<()> {
            checkpoint()?;
            let py = (t + origin[1]) as f64 + (y as f64 + 0.5) * rh as f64 / edge as f64 - 0.5;
            for x in 0..edge {
                let px =
                    (l + origin[0]) as f64 + (x as f64 + 0.5) * rw as f64 / edge as f64 - 0.5;
                let point = context.semantic_point(px, py);
                let sample = |sem: LocalToneSemantic| point.mask(slot, sem.as_usize());

                let h_val = sample(LocalToneSemantic::Hair);
                let wp_val = sample(LocalToneSemantic::WholePerson);
                let clothes = sample(LocalToneSemantic::Clothes);
                let face_organs = FACE_PROTECTION.into_iter().map(sample).fold(0.0, f32::max);
                let fine_excl = HAIR_PERSON_HALO_FINE_EXCLUSION
                    .into_iter()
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
                    let (sx, sy) = (src_xy[0] as f32, src_xy[1] as f32);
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
                let surface_val = smoothstep(
                    0.25,
                    0.60,
                    (skin_sum + surface_clothes).clamp(0.0, 1.0),
                );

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
        })?;
    Ok(HairPersonHaloChannels {
        hair,
        whole_person,
        person_surface,
        organ_excl,
        other_person,
        other_hair,
    })
}

/// Fast 2-pass Chamfer 3-4 distance transform on a small square grid (`g x g`).
fn chamfer_dist_from_mask(mask: &[f32], g: usize, thr: f32) -> Vec<f32> {
    const INF: f32 = 1.0e6;
    const ORTHO: f32 = 1.0;
    const DIAG: f32 = 1.4142135;
    let mut dist = vec![INF; g * g];
    for (d, &m) in dist.iter_mut().zip(mask.iter()) {
        if m >= thr {
            *d = 0.0;
        }
    }
    // Forward pass (top-left -> bottom-right)
    for y in 0..g {
        let row = y * g;
        for x in 0..g {
            let mut v = dist[row + x];
            if x > 0 {
                v = v.min(dist[row + x - 1] + ORTHO);
            }
            if y > 0 {
                let prev = (y - 1) * g;
                v = v.min(dist[prev + x] + ORTHO);
                if x > 0 {
                    v = v.min(dist[prev + x - 1] + DIAG);
                }
                if x + 1 < g {
                    v = v.min(dist[prev + x + 1] + DIAG);
                }
            }
            dist[row + x] = v;
        }
    }
    // Backward pass (bottom-right -> top-left)
    for y in (0..g).rev() {
        let row = y * g;
        for x in (0..g).rev() {
            let mut v = dist[row + x];
            if x + 1 < g {
                v = v.min(dist[row + x + 1] + ORTHO);
            }
            if y + 1 < g {
                let next = (y + 1) * g;
                v = v.min(dist[next + x] + ORTHO);
                if x > 0 {
                    v = v.min(dist[next + x - 1] + DIAG);
                }
                if x + 1 < g {
                    v = v.min(dist[next + x + 1] + DIAG);
                }
            }
            dist[row + x] = v;
        }
    }
    dist
}

/// Multi-person Voronoi hair protection: suppresses pixels that are closer to another person's
/// hair mass than to the target slot's own hair so overlapping group portraits never cross-erase.
/// Returns `None` immediately (zero cost) when no other person's hair is present in the ROI.
fn voronoi_other_hair_protection(
    self_hair: &[f32],
    other_hair: &[f32],
    edge: usize,
) -> Option<Vec<f32>> {
    if edge < 16 || !other_hair.iter().any(|&v| v > 0.15) {
        return None;
    }
    let g = edge.min(128);
    let mut self_small = vec![0.0f32; g * g];
    let mut other_small = vec![0.0f32; g * g];
    let scale = edge as f32 / g as f32;
    for sy in 0..g {
        let y0 = ((sy as f32) * scale).floor() as usize;
        let y1 = (((sy + 1) as f32) * scale).ceil() as usize;
        let y1 = y1.clamp(y0 + 1, edge);
        for sx in 0..g {
            let x0 = ((sx as f32) * scale).floor() as usize;
            let x1 = (((sx + 1) as f32) * scale).ceil() as usize;
            let x1 = x1.clamp(x0 + 1, edge);
            let mut ms = 0.0f32;
            let mut mo = 0.0f32;
            for y in y0..y1 {
                let row = y * edge;
                for x in x0..x1 {
                    ms = ms.max(self_hair[row + x]);
                    mo = mo.max(other_hair[row + x]);
                }
            }
            self_small[sy * g + sx] = ms;
            other_small[sy * g + sx] = mo;
        }
    }

    let d_self = chamfer_dist_from_mask(&self_small, g, 0.20);
    let d_other = chamfer_dist_from_mask(&other_small, g, 0.20);
    let max_reach = (g as f32 * 0.375).max(8.0);
    let mut prot_small = vec![0.0f32; g * g];
    for i in 0..g * g {
        if d_other[i] < max_reach && d_other[i] <= d_self[i] + 1.5 {
            prot_small[i] = 1.0;
        }
    }
    let prot_blur = box_blur_gray_2d(&prot_small, g, 2);

    if g == edge {
        return Some(prot_blur);
    }
    let mut out = vec![0.0f32; edge * edge];
    let max_g = (g - 1) as f32;
    let inv_s = g as f32 / edge as f32;
    for y in 0..edge {
        let fy = ((y as f32 + 0.5) * inv_s - 0.5).clamp(0.0, max_g);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(g - 1);
        let ty = fy - y0 as f32;
        let r0 = y0 * g;
        let r1 = y1 * g;
        let dst = y * edge;
        for x in 0..edge {
            let fx = ((x as f32 + 0.5) * inv_s - 0.5).clamp(0.0, max_g);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(g - 1);
            let tx = fx - x0 as f32;
            out[dst + x] = bilinear_mix_f32(
                prot_blur[r0 + x0],
                prot_blur[r0 + x1],
                prot_blur[r1 + x0],
                prot_blur[r1 + x1],
                tx,
                ty,
            )
            .clamp(0.0, 1.0);
        }
    }
    Some(out)
}

/// Person-surface flyaway halo mask v2 for `StageId::HairStrand`:
/// 1. Small morphological opening on `WholePerson` removes wispy background protrusion spikes;
/// 2. Protects facial organs (`FACE_PROTECTION`), landmark nose geometry, glasses (`EyeGlasses`),
///    headwear/accessories, other person slots, and multi-person Voronoi hair boundaries;
/// 3. Strictly zero outside the opened `WholePerson` silhouette.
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
    let open_r = if edge >= 64 {
        (edge / 160).clamp(2, 3)
    } else {
        0
    };
    let surface_r = if edge >= 64 {
        (edge / 64).clamp(4, 8)
    } else {
        0
    };
    let outer_seed: Vec<f32> = channels
        .hair
        .iter()
        .map(|&h| if h >= 0.10 { (h / 0.40).clamp(0.0, 1.0) } else { 0.0 })
        .collect();
    let ((hair_outer, (person_opened, surface_halo)), ((org_prot_raw, other_prot), voronoi_prot)) =
        rayon::join(
            || {
                rayon::join(
                    || dilate_blur_2d_fast(&outer_seed, edge, halo_r, 4),
                    || {
                        rayon::join(
                            || {
                                if open_r > 0 {
                                    let eroded =
                                        morph_extrema_2d(&channels.whole_person, edge, open_r, false);
                                    morph_extrema_2d(&eroded, edge, open_r, true)
                                } else {
                                    channels.whole_person.clone()
                                }
                            },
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
        let person_in = (person_opened[i]
            * surf_gate
            * (1.0 - org_prot)
            * keep_other
            * keep_voronoi)
            .clamp(0.0, 1.0);
        let v = (hair_outer[i] * person_in).clamp(0.0, 1.0);
        strand_mask.push(if v < (1.0 / 255.0) { 0.0 } else { v });
    }
    strand_mask
}
