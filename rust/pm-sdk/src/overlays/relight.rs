//! Stage 0 3D Portrait Relighting sidecar generator:
//! - Reuses `overlays::lens_blur`'s `SHARED_DEPTH_ESTIMATOR` & `"pm-depth-async"` cache (zero duplicate ONNX sessions)
//! - Builds C² bilateral-smoothed `depth_r32f` (without person-mask cliffs or toggle sharpening)
//! - Builds `lm194_normal` (nose-bridge ridge and cheek dome in projected face coordinates)
//! - Builds `material_mask` (`R=Skin`, `G=Hair`, `B=Eyes/Lips/Teeth/Brows/Glasses`, `A=Person`)
//!   with a scene-wide analytic fallback only for the all-faces selection.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use anyhow::{ensure, Context, Result};
use pm_ai::{analyzer::PhotoAnalysis, anatomy::lm194, depth::DepthMap, Face};
use pm_render_contract::semantics::{ActiveFace, Bank, FineSemantic, LocalToneSemantic};
use rayon::prelude::*;

use crate::masks::{semantic_bank, slot_pixels};

pub(crate) struct RelightSidecarOwned {
    // Only the GPU upload and its contract tests retain the source planes.
    #[cfg(any(feature = "wgpu-backend", test))]
    pub width: u32,
    #[cfg(any(feature = "wgpu-backend", test))]
    pub height: u32,
    #[cfg(any(feature = "wgpu-backend", test))]
    pub depth_r32f: Vec<f32>,
    #[cfg(any(feature = "wgpu-backend", test))]
    pub lm194_normal: Vec<u8>,
    pub material_mask: Vec<u8>,
    pub content_hash: u64,
}

impl RelightSidecarOwned {
    pub(crate) fn validate_target(&self, active_face: f32) -> Result<()> {
        // The shader also lights the background. Uploading an empty selected
        // mask would still change the image, even though the subject is absent.
        ensure!(
            active_face == -1.0 || self.material_mask.chunks_exact(4).any(|px| px[3] != 0),
            "relighting face {active_face} requires a visible matching person mask"
        );
        Ok(())
    }

    #[cfg(any(feature = "wgpu-backend", test))]
    pub(crate) fn as_input(&self) -> pm_engine::backend::RelightSidecarInput<'_> {
        pm_engine::backend::RelightSidecarInput {
            width: self.width,
            height: self.height,
            depth_r32f: &self.depth_r32f,
            lm194_normal: &self.lm194_normal,
            material_mask: &self.material_mask,
            content_hash: self.content_hash,
        }
    }
}

/// Source-space light placement shared by rendering and cross-photo parameter transfer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelightFaceAnchor {
    /// Normalized center x, center y, face height, and yaw in degrees.
    pub anchor: [f32; 4],
    /// A measured frontal pose has valid yaw even when its angle is zero.
    pub has_valid_yaw: bool,
}

/// Only the explicit all-faces selection may inspect more than one face.
fn selected_faces(analysis: &PhotoAnalysis, active_face: f32) -> &[Face] {
    let faces = &analysis.context.faces;
    match ActiveFace::try_from(active_face) {
        Ok(ActiveFace::All) => faces,
        Ok(ActiveFace::Index(id)) => faces
            .get(id as usize)
            .map(std::slice::from_ref)
            .unwrap_or_default(),
        Err(_) => &[],
    }
}

impl RelightFaceAnchor {
    pub const fn fallback() -> Self {
        Self {
            anchor: pm_engine::DEFAULT_RELIGHT_ANCHOR,
            has_valid_yaw: false,
        }
    }

    /// All faces use the primary anchor. An unknown individual has no measured pose.
    pub fn from_analysis(analysis: &PhotoAnalysis, active_face: f32) -> Self {
        Self::measured(analysis, active_face).unwrap_or_else(Self::fallback)
    }

    fn measured(analysis: &PhotoAnalysis, active_face: f32) -> Option<Self> {
        let face = selected_faces(analysis, active_face).first()?;
        let sw = analysis.source_width.max(1) as f32;
        let sh = analysis.source_height.max(1) as f32;
        let [left, top, right, bottom] = face.bbox;
        if !face.bbox.iter().all(|v| v.is_finite())
            || right.min(sw) <= left.max(0.0)
            || bottom.min(sh) <= top.max(0.0)
        {
            return None;
        }
        let cx = ((left + right) * 0.5 / sw).clamp(0.05, 0.95);
        let cy = ((top + bottom) * 0.5 / sh).clamp(0.05, 0.95);
        let fh = ((bottom - top) / sh).clamp(0.08, 0.90);
        let yaw = face.pose_euler.map(|e| e[1]).filter(|v| v.is_finite());
        Some(Self {
            anchor: [cx, cy, fh, yaw.map_or(0.0, |y| y.clamp(-85.0, 85.0))],
            has_valid_yaw: yaw.is_some(),
        })
    }

    /// A studio fallback is suitable for a scene, but cannot identify a selected person.
    pub(crate) fn for_render(analysis: Option<&PhotoAnalysis>, active_face: f32) -> Result<Self> {
        if active_face == -1.0 {
            return Ok(
                analysis.map_or_else(Self::fallback, |a| Self::from_analysis(a, active_face))
            );
        }
        let analysis = analysis.context("selected-face relighting requires photo analysis")?;
        Self::measured(analysis, active_face).with_context(|| {
            format!("relighting face {active_face} is missing or has no visible bounds")
        })
    }
}

/// Analysis summaries carry the primary anchor before a recipe has been chosen.
pub(crate) fn relight_anchor_for_analysis(
    analysis: Option<&PhotoAnalysis>,
    active_face: f32,
) -> [f32; 4] {
    analysis
        .map_or_else(RelightFaceAnchor::fallback, |a| {
            RelightFaceAnchor::from_analysis(a, active_face)
        })
        .anchor
}

#[inline]
fn sample_depth_bilinear(dm: &DepthMap, u: f32, v: f32) -> f32 {
    let dw = dm.width.max(1) as usize;
    let dh = dm.height.max(1) as usize;
    let fx = (u * dw as f32 - 0.5).clamp(0.0, (dw - 1) as f32);
    let fy = (v * dh as f32 - 0.5).clamp(0.0, (dh - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(dw - 1);
    let y1 = (y0 + 1).min(dh - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let top = dm.values[y0 * dw + x0] * (1.0 - tx) + dm.values[y0 * dw + x1] * tx;
    let bot = dm.values[y1 * dw + x0] * (1.0 - tx) + dm.values[y1 * dw + x1] * tx;
    (top * (1.0 - ty) + bot * ty).clamp(0.0, 1.0)
}

fn edge_preserved_depth(dm: &DepthMap, w: u32, h: u32) -> Vec<f32> {
    let wi = w as usize;
    let hi = h as usize;
    let mut resampled = vec![0.0_f32; wi * hi];
    resampled
        .par_chunks_mut(wi)
        .enumerate()
        .for_each(|(y, row)| {
            let v = (y as f32 + 0.5) / h as f32;
            for (x, dst) in row.iter_mut().enumerate() {
                let u = (x as f32 + 0.5) / w as f32;
                *dst = sample_depth_bilinear(dm, u, v);
            }
        });

    // Smooth C² bilateral filtering to suppress flat-cheek quantization noise without polygonal facets.
    let mut smooth = vec![0.0_f32; wi * hi];
    let inv_two_sigma_s2 = 1.0_f32 / (2.0 * 2.4 * 2.4);
    let inv_two_sigma_r2 = 1.0_f32 / (2.0 * 0.08 * 0.08);
    smooth.par_chunks_mut(wi).enumerate().for_each(|(y, row)| {
        for (x, dst) in row.iter_mut().enumerate() {
            let dc = resampled[y * wi + x];
            let mut acc = 0.0_f32;
            let mut wsum = 0.0_f32;
            for dy in -3i32..=3 {
                let py = (y as i32 + dy).clamp(0, hi as i32 - 1) as usize;
                for dx in -3i32..=3 {
                    let px = (x as i32 + dx).clamp(0, wi as i32 - 1) as usize;
                    let dn = resampled[py * wi + px];
                    let ds2 = (dx * dx + dy * dy) as f32;
                    let dr = dn - dc;
                    let wt = (-ds2 * inv_two_sigma_s2 - dr * dr * inv_two_sigma_r2).exp();
                    acc += dn * wt;
                    wsum += wt;
                }
            }
            *dst = (acc / wsum.max(1e-6)).clamp(0.0, 1.0);
        }
    });
    smooth
}

#[inline]
fn sample_u8_bilinear(buf: &[u8], pw: usize, ph: usize, u: f32, v: f32) -> u8 {
    let fx = (u * pw as f32 - 0.5).clamp(0.0, (pw - 1) as f32);
    let fy = (v * ph as f32 - 0.5).clamp(0.0, (ph - 1) as f32);
    let x0 = fx.floor() as usize;
    let y0 = fy.floor() as usize;
    let x1 = (x0 + 1).min(pw - 1);
    let y1 = (y0 + 1).min(ph - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let top = f32::from(buf[y0 * pw + x0]) * (1.0 - tx) + f32::from(buf[y0 * pw + x1]) * tx;
    let bot = f32::from(buf[y1 * pw + x0]) * (1.0 - tx) + f32::from(buf[y1 * pw + x1]) * tx;
    (top * (1.0 - ty) + bot * ty).round().clamp(0.0, 255.0) as u8
}

fn build_lm194_normal(
    analysis: Option<&PhotoAnalysis>,
    active_face: f32,
    w: u32,
    h: u32,
) -> Vec<u8> {
    let wi = w as usize;
    let hi = h as usize;
    let mut out = vec![0u8; wi * hi * 4];
    for px in out.chunks_exact_mut(4) {
        px[0] = 128;
        px[1] = 128;
        px[2] = 255;
        px[3] = 0;
    }
    let Some(a) = analysis else {
        return out;
    };
    let sw = a.source_width.max(1) as f32;
    let sh = a.source_height.max(1) as f32;

    for face in selected_faces(a, active_face) {
        if !face.bbox.iter().all(|v| v.is_finite()) {
            continue;
        }
        let fx0 = (face.bbox[0] / sw).clamp(0.0, 1.0);
        let fy0 = (face.bbox[1] / sh).clamp(0.0, 1.0);
        let fx1 = (face.bbox[2] / sw).clamp(0.0, 1.0);
        let fy1 = (face.bbox[3] / sh).clamp(0.0, 1.0);
        if fx1 <= fx0 || fy1 <= fy0 {
            continue;
        }
        let fw = (fx1 - fx0).max(0.02);
        let fh = (fy1 - fy0).max(0.02);
        let cx = (fx0 + fx1) * 0.5;
        let cy = (fy0 + fy1) * 0.5;
        let rx = fw * 0.55;
        let ry = fh * 0.58;

        // Locate nose bridge top & tip in normalized source space (from lm194 when available).
        let (bridge_top, nose_tip) = if let Some(pts) = face
            .landmarks_194
            .as_deref()
            .filter(|p| p.len() >= lm194::BASE_142)
        {
            let top = pts[lm194::NOSE_BRIDGE_TOP];
            let tip = pts[lm194::NOSE_TIP];
            ([top[0] / sw, top[1] / sh], [tip[0] / sw, tip[1] / sh])
        } else {
            ([cx, fy0 + fh * 0.36], [cx, fy0 + fh * 0.58])
        };

        let px_min = (((cx - rx) * w as f32).floor() as i32).clamp(0, w as i32 - 1) as usize;
        let px_max = (((cx + rx) * w as f32).ceil() as i32).clamp(0, w as i32 - 1) as usize;
        let py_min = (((cy - ry) * h as f32).floor() as i32).clamp(0, h as i32 - 1) as usize;
        let py_max = (((cy + ry) * h as f32).ceil() as i32).clamp(0, h as i32 - 1) as usize;

        let bx = nose_tip[0] - bridge_top[0];
        let by = nose_tip[1] - bridge_top[1];
        let blen2 = (bx * bx + by * by).max(1e-6);
        let blen = blen2.sqrt();
        // Unit along nose bridge (+Y down in UV) and perpendicular (+X right in UV).
        let (along_x, along_y) = (bx / blen, by / blen);
        let (perp_x, perp_y) = (by / blen, -bx / blen);
        let nose_sigma = (fw * 0.14).max(0.01);
        let nose_mid_x = 0.5 * (bridge_top[0] + nose_tip[0]);
        let left = fx0 + fw * 0.15;
        let right = fx1 - fw * 0.15;
        let dome_cx = if left <= right {
            (cx * 0.30 + nose_mid_x * 0.70).clamp(left, right)
        } else {
            // A face cropped to a sliver may be narrower than the minimum dome.
            cx
        };

        for y in py_min..=py_max {
            let v = (y as f32 + 0.5) / h as f32;
            let dy_ell = (v - cy) / ry;
            for x in px_min..=px_max {
                let u = (x as f32 + 0.5) / w as f32;
                let dx_ell = (u - cx) / rx;
                let r2 = dx_ell * dx_ell + dy_ell * dy_ell;
                if r2 >= 1.0 {
                    continue;
                }
                // Nose-centered head-local dome in screen view coordinates (+X right, +Y up, +Z toward camera).
                let dx_dome = ((u - dome_cx) / rx).clamp(-1.3, 1.3);
                let dome_nx = dx_dome * 0.50;
                let dome_ny = -dy_ell * 0.45;
                let dome_nz = (1.0 - 0.55 * r2).max(0.25).sqrt();

                // Signed distance to nose-bridge segment; map ridge normal directly to screen (perp_x, -perp_y)
                // without re-applying 3D euler rotation (landmarks are already projected in 2D screen space).
                let t_seg = (((u - bridge_top[0]) * bx + (v - bridge_top[1]) * by) / blen2)
                    .clamp(-0.15, 1.15);
                let proj_x = bridge_top[0] + bx * t_seg;
                let proj_y = bridge_top[1] + by * t_seg;
                let sd_perp = (u - proj_x) * perp_x + (v - proj_y) * perp_y;
                let along_w = if t_seg < 0.0 {
                    (1.0 + t_seg / 0.15).clamp(0.0, 1.0)
                } else if t_seg > 1.0 {
                    (1.0 - (t_seg - 1.0) / 0.15).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let ridge_env =
                    (-(sd_perp * sd_perp) / (2.0 * nose_sigma * nose_sigma)).exp() * along_w;
                let ridge_mag = (sd_perp / nose_sigma).clamp(-1.6, 1.6) * 0.65 * ridge_env;
                let tip_slope = if t_seg > 0.85 { 0.30 * ridge_env } else { 0.0 };
                let ridge_nx = ridge_mag * perp_x + tip_slope * along_x;
                let ridge_ny = ridge_mag * (-perp_y) + tip_slope * (-along_y);

                let raw = [dome_nx + ridge_nx, dome_ny + ridge_ny, dome_nz.max(0.05)];
                let len = (raw[0] * raw[0] + raw[1] * raw[1] + raw[2] * raw[2])
                    .sqrt()
                    .max(1e-5);
                let rot = [raw[0] / len, raw[1] / len, raw[2] / len];
                let blend_w = ((1.0 - r2).powf(0.6) * 0.85 + ridge_env * 0.15).clamp(0.0, 1.0);
                let w_u8 = (blend_w * 255.0).round() as u8;
                let off = (y * wi + x) * 4;
                if w_u8 > out[off + 3] {
                    out[off] = ((rot[0] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    out[off + 1] = ((rot[1] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    out[off + 2] = ((rot[2] * 0.5 + 0.5) * 255.0).round().clamp(0.0, 255.0) as u8;
                    out[off + 3] = w_u8;
                }
            }
        }
    }
    out
}

/// A missing bank or missing owner is distinct from a request for every slot.
fn material_source(
    analysis: &PhotoAnalysis,
    active_face: f32,
) -> Option<(Bank<'_>, Option<usize>)> {
    let bank = semantic_bank(analysis)?;
    let selected = ActiveFace::try_from(active_face).ok()?;
    let Some(index) = selected.index() else { return Some((bank, None)) };
    analysis.context.faces.get(index)?;
    let slot = analysis
        .slot_faces()
        .iter()
        .take(bank.slots())
        .position(|&face| selected.includes_owner(face))?;
    Some((bank, Some(slot)))
}

fn build_material_mask(
    analysis: Option<&PhotoAnalysis>,
    active_face: f32,
    w: u32,
    h: u32,
    lm194_normal: &[u8],
) -> Vec<u8> {
    let wi = w as usize;
    let hi = h as usize;
    let mut out = vec![0u8; wi * hi * 4];

    if let Some(a) = analysis {
        if let Some((bank, selected_slot)) = material_source(a, active_face) {
            let pw = a.proxy_width as usize;
            let ph = a.proxy_height as usize;
            if pw > 0 && ph > 0 {
                let mut skin = vec![0u8; pw * ph];
                let mut hair = vec![0u8; pw * ph];
                let mut protect = vec![0u8; pw * ph];
                let mut person = vec![0u8; pw * ph];

                for slot in 0..bank.slots() {
                    if let Some(sel) = selected_slot {
                        if slot != sel {
                            continue;
                        }
                    }
                    for i in slot_pixels(bank, pw, slot) {
                        let px = bank.slot(i, slot);
                        let s = px[LocalToneSemantic::FaceSkin as usize]
                            .max(px[LocalToneSemantic::BodySkin as usize])
                            .max(px[LocalToneSemantic::AllSkin as usize])
                            .max(px[LocalToneSemantic::NeckSkin as usize]);
                        let hr = px[LocalToneSemantic::Hair as usize];
                        let pr = px[LocalToneSemantic::Eyes as usize]
                            .max(px[LocalToneSemantic::EyeWhite as usize])
                            .max(px[LocalToneSemantic::Iris as usize])
                            .max(px[LocalToneSemantic::Lips as usize])
                            .max(px[LocalToneSemantic::Teeth as usize])
                            .max(px[LocalToneSemantic::Brows as usize]);
                        let wp = px[LocalToneSemantic::WholePerson as usize];
                        skin[i] = skin[i].max(s);
                        hair[i] = hair[i].max(hr);
                        protect[i] = protect[i].max(pr);
                        person[i] = person[i].max(wp);
                    }
                }

                // Merge FineSemantic::EyeGlasses into feature protection (`B`).
                let sw = a.source_width.max(1) as f32;
                let sh = a.source_height.max(1) as f32;
                for (slot, fine_opt) in a.fine_masks.iter().enumerate() {
                    if let Some(sel) = selected_slot {
                        if slot != sel {
                            continue;
                        }
                    }
                    let Some(fine) = fine_opt else {
                        continue;
                    };
                    let Some(stride) = fine.pixel_stride() else {
                        continue;
                    };
                    let [rx0, ry0, rw, rh] = fine.rect;
                    if rw == 0 || rh == 0 {
                        continue;
                    }
                    for fy in 0..rh as usize {
                        let py = ((((ry0 as f32 + fy as f32 + 0.5) / sh) * ph as f32).floor()
                            as usize)
                            .min(ph - 1);
                        for fx in 0..rw as usize {
                            let px = ((((rx0 as f32 + fx as f32 + 0.5) / sw) * pw as f32).floor()
                                as usize)
                                .min(pw - 1);
                            let idx = (fy * rw as usize + fx) * stride
                                + FineSemantic::EyeGlasses as usize;
                            if idx < fine.data.len() {
                                let p_idx = py * pw + px;
                                protect[p_idx] = protect[p_idx].max(fine.data[idx]);
                            }
                        }
                    }
                }

                for y in 0..hi {
                    let v = (y as f32 + 0.5) / h as f32;
                    for x in 0..wi {
                        let u = (x as f32 + 0.5) / w as f32;
                        let s_val = sample_u8_bilinear(&skin, pw, ph, u, v);
                        let h_val = sample_u8_bilinear(&hair, pw, ph, u, v);
                        let pr_val = sample_u8_bilinear(&protect, pw, ph, u, v);
                        let p_val = sample_u8_bilinear(&person, pw, ph, u, v);
                        let dst_off = (y * wi + x) * 4;
                        out[dst_off] = s_val;
                        out[dst_off + 1] = h_val;
                        out[dst_off + 2] = pr_val;
                        out[dst_off + 3] = p_val.max(s_val).max(h_val).max(pr_val);
                    }
                }
                return out;
            }
        }
    }

    if active_face != -1.0 {
        // With a single confirmed subject, the selected face dome supplies a
        // bounded support. Do not infer a torso or borrow other owners' masks.
        // For a group, an unassigned face cannot establish ownership.
        if analysis.is_some_and(|a| {
            a.context.faces.len() == 1 && a.context.poses.len() <= 1 && a.person_count <= 1
        }) {
            for (px, n) in out.chunks_exact_mut(4).zip(lm194_normal.chunks_exact(4)) {
                px[0] = n[3];
                px[3] = n[3];
            }
        }
        return out;
    }

    // Scene-wide analytic fallback while PhotoAnalysis is warming up or absent.
    let anchors: Vec<[f32; 4]> = analysis
        .filter(|a| !a.context.faces.is_empty())
        .map(|a| {
            let sw = a.source_width.max(1) as f32;
            let sh = a.source_height.max(1) as f32;
            a.context
                .faces
                .iter()
                .map(|f| {
                    [
                        f.bbox[0] / sw,
                        f.bbox[1] / sh,
                        f.bbox[2] / sw,
                        f.bbox[3] / sh,
                    ]
                })
                .collect()
        })
        .unwrap_or_else(|| vec![[0.36, 0.22, 0.64, 0.60]]);

    for y in 0..hi {
        let ny = (y as f32 + 0.5) / h as f32;
        for x in 0..wi {
            let nx = (x as f32 + 0.5) / w as f32;
            let mut skin_w = 0.0_f32;
            let mut person_w = 0.0_f32;
            for fb in &anchors {
                let cx = (fb[0] + fb[2]) * 0.5;
                let cy = (fb[1] + fb[3]) * 0.5;
                let rx = ((fb[2] - fb[0]) * 0.55).max(0.06);
                let ry = ((fb[3] - fb[1]) * 0.62).max(0.08);
                let fx = (nx - cx) / rx;
                let fy = (ny - cy) / ry;
                let fw = (-(fx * fx + fy * fy) * 1.4).exp();
                skin_w = skin_w.max(fw);

                let tx = (nx - cx) / (rx * 1.9);
                let ty = (ny - (cy + ry * 1.6)) / (ry * 2.4);
                let tw = if ny >= cy {
                    (-(tx * tx + ty * ty) * 1.2).exp() * 0.90
                } else {
                    0.0
                };
                person_w = person_w.max(fw.max(tw));
            }
            let off = (y * wi + x) * 4;
            out[off] = (skin_w.clamp(0.0, 1.0) * 255.0).round() as u8;
            out[off + 1] = 0;
            out[off + 2] = 0;
            out[off + 3] = (person_w.clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    out
}

pub(crate) fn build_relight_sidecar(
    session: Option<&crate::Session>,
    analysis: Option<&PhotoAnalysis>,
    active_face: f32,
    allow_async_depth: bool,
) -> RelightSidecarOwned {
    let (sw, sh) = session
        .and_then(|s| s.doc.decoded.as_ref())
        .map(|d| (d.width.max(1), d.height.max(1)))
        .or_else(|| analysis.map(|a| (a.source_width.max(1), a.source_height.max(1))))
        .unwrap_or((512, 512));

    let max_side = sw.max(sh).max(1) as f32;
    let scale = (512.0 / max_side).min(1.0);
    let w = ((sw as f32 * scale).round() as u32).clamp(64, 512);
    let h = ((sh as f32 * scale).round() as u32).clamp(64, 512);

    let dm =
        super::lens_blur::acquire_raw_depth_map(session, analysis, &[], sw, sh, allow_async_depth);
    let depth_r32f = edge_preserved_depth(&dm, w, h);
    let lm194_normal = build_lm194_normal(analysis, active_face, w, h);
    let material_mask = build_material_mask(analysis, active_face, w, h, &lm194_normal);

    let mut hasher = DefaultHasher::new();
    w.hash(&mut hasher);
    h.hash(&mut hasher);
    for &d in &depth_r32f {
        d.to_bits().hash(&mut hasher);
    }
    lm194_normal.hash(&mut hasher);
    material_mask.hash(&mut hasher);
    let content_hash = hasher.finish();

    RelightSidecarOwned {
        #[cfg(any(feature = "wgpu-backend", test))]
        width: w,
        #[cfg(any(feature = "wgpu-backend", test))]
        height: h,
        #[cfg(any(feature = "wgpu-backend", test))]
        depth_r32f,
        #[cfg(any(feature = "wgpu-backend", test))]
        lm194_normal,
        material_mask,
        content_hash,
    }
}
