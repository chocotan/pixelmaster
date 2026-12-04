use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::warp::{build_body_geometry_tables, LiquifyParams};
use pm_engine::{AdjustParams, ProductHalideEngine};

/// Person-major `local_tone_bank` layout: 4 person slots × 17 semantic channels = 68 bytes/pixel.
const PERSON_SLOTS: usize = 4;
const SEMANTICS_PER_SLOT: usize = 17;
const BANK_STRIDE: usize = PERSON_SLOTS * SEMANTICS_PER_SLOT;

/// Named semantic channel indices inside each 17-channel slot of `PhotoAnalysis::local_tone_bank`.
mod semantic {
    pub const FACE_SKIN: usize = 3;
    pub const BODY_SKIN: usize = 4;
    pub const BACKGROUND: usize = 11;
    pub const NECK_OR_EXTRA_SKIN: usize = 13;
    /// Facial features protected during skin retouching (eyes, brows, lips, teeth, hair/accessories).
    pub const FACE_PROTECTION: [usize; 8] = [6, 7, 8, 9, 10, 14, 15, 16];
    /// Complete face mask channels (skin + facial features) for AI Face Freeze.
    pub const FACE_FREEZE: [usize; 10] = [3, 6, 7, 8, 9, 10, 13, 14, 15, 16];
}

fn under_eye_alpha(x: f32, y: f32, eye: [f32; 3], horizontal: [f32; 2]) -> u8 {
    if eye[2] <= 0.0 {
        return 0;
    }
    let dx = ((x - eye[0]) * horizontal[0] + (y - eye[1]) * horizontal[1]) / (eye[2] * 1.6);
    let dy = (-(x - eye[0]) * horizontal[1] + (y - eye[1]) * horizontal[0] - eye[2] * 0.9)
        / (eye[2] * 0.75);
    ((1.0 - ((dx * dx + dy * dy).sqrt() - 0.7) / 0.3).clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Build RGBA8 portrait mask bank (`[skin, protection, body, under_eye_pouch]`).
pub fn build_portrait_mask_rgba(
    analysis: &PhotoAnalysis,
    active_face: f32,
) -> Option<(u32, u32, Vec<u8>)> {
    if active_face < 0.0 {
        if let Some(rgba) = analysis.face_mask_rgba.as_ref() {
            if rgba.len() == (analysis.proxy_width as usize) * (analysis.proxy_height as usize) * 4
            {
                return Some((analysis.proxy_width, analysis.proxy_height, rgba.clone()));
            }
        }
    }
    let bank = analysis.local_tone_bank.as_deref()?;
    let width = analysis.proxy_width as usize;
    let height = analysis.proxy_height as usize;
    if bank.len() != width.checked_mul(height)?.checked_mul(BANK_STRIDE)? {
        return None;
    }
    let selected_slot = if active_face >= 0.0 {
        analysis
            .slot_faces
            .iter()
            .position(|face| *face == active_face as i32)
    } else {
        None
    };
    let eyes: Vec<_> = analysis
        .context
        .faces
        .iter()
        .enumerate()
        .filter(|(index, _)| active_face < 0.0 || *index == active_face as usize)
        .filter_map(|(_, face)| face.regions)
        .flat_map(|regions| {
            let dx = regions.eye_r[0] - regions.eye_l[0];
            let dy = regions.eye_r[1] - regions.eye_l[1];
            let length = dx.hypot(dy).max(1e-6);
            [
                (regions.eye_l, [dx / length, dy / length]),
                (regions.eye_r, [dx / length, dy / length]),
            ]
        })
        .collect();
    let mut rgba = vec![0u8; width * height * 4];
    for y in 0..height {
        for x in 0..width {
            let base = (y * width + x) * BANK_STRIDE;
            let mut coverage = 0u8;
            let mut body = 0u8;
            let mut protection = 0u8;
            for slot in 0..PERSON_SLOTS {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                let slot_base = base + slot * SEMANTICS_PER_SLOT;
                coverage = coverage
                    .max(bank[slot_base + semantic::FACE_SKIN])
                    .max(bank[slot_base + semantic::NECK_OR_EXTRA_SKIN]);
                body = body.max(bank[slot_base + semantic::BODY_SKIN]);
                for sem in semantic::FACE_PROTECTION {
                    protection = protection.max(bank[slot_base + sem]);
                }
            }
            let out = (y * width + x) * 4;
            let under_eye = if coverage == 0 {
                0
            } else {
                let sx = (x as f32 + 0.5) * analysis.source_width as f32 / width as f32 - 0.5;
                let sy = (y as f32 + 0.5) * analysis.source_height as f32 / height as f32 - 0.5;
                eyes.iter()
                    .map(|(eye, horizontal)| under_eye_alpha(sx, sy, *eye, *horizontal))
                    .max()
                    .unwrap_or(0)
            };
            rgba[out..out + 4].copy_from_slice(&[coverage, protection, body, under_eye]);
        }
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
}

/// Build visual ruby overlay RGBA for inspecting a local mask channel or semantic slot.
pub fn build_local_overlay_rgba(
    analysis: &PhotoAnalysis,
    mask: u8,
    semantic: u8,
) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    if mask >= 6 || semantic as usize >= SEMANTICS_PER_SLOT || bank.len() % BANK_STRIDE != 0 {
        return None;
    }
    let mut rgba = Vec::with_capacity(bank.len() / SEMANTICS_PER_SLOT);
    for pixel in bank.chunks_exact(BANK_STRIDE) {
        let coverage = match mask {
            0 => (0..PERSON_SLOTS)
                .map(|slot| pixel[slot * SEMANTICS_PER_SLOT + semantic as usize])
                .max()
                .unwrap_or(0),
            1 => pixel[semantic::BACKGROUND],
            _ => pixel[(mask as usize - 2) * SEMANTICS_PER_SLOT + semantic as usize],
        };
        let alpha = ((coverage as u16 * 140) / 255) as u8;
        rgba.extend_from_slice(&[255, 64, 96, alpha]);
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
}

/// Build single-channel `0..255` alpha mask covering all detected faces (skin + facial features)
/// for one-click AI Face Freeze inside manual Liquify.
pub fn build_face_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    if let Some(bank) = analysis.local_tone_bank.as_deref() {
        if bank.len() == w * h * BANK_STRIDE {
            let mut mask = vec![0u8; w * h];
            for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
                let mut v = 0u8;
                for slot in 0..PERSON_SLOTS {
                    let base = slot * SEMANTICS_PER_SLOT;
                    for sem in semantic::FACE_FREEZE {
                        v = v.max(pixel[base + sem]);
                    }
                }
                mask[i] = v;
            }
            if mask.iter().any(|&v| v > 8) {
                return Some((analysis.proxy_width, analysis.proxy_height, mask));
            }
        }
    }
    if let Some(rgba) = analysis.face_mask_rgba.as_deref() {
        if rgba.len() == w * h * 4 {
            let mask: Vec<u8> = rgba
                .chunks_exact(4)
                .map(|p| p[0].max(p[1]))
                .collect();
            if mask.iter().any(|&v| v > 8) {
                return Some((analysis.proxy_width, analysis.proxy_height, mask));
            }
        }
    }
    None
}

/// Build single-channel `0..255` alpha mask covering the background channel in `local_tone_bank`
/// for one-click AI Background Freeze inside manual Liquify.
pub fn build_background_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 || bank.len() != w * h * BANK_STRIDE {
        return None;
    }
    let mask: Vec<u8> = bank
        .chunks_exact(BANK_STRIDE)
        .map(|p| p[semantic::BACKGROUND])
        .collect();
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

pub fn liquify_params_from_adjust(params: &AdjustParams) -> LiquifyParams {
    LiquifyParams {
        face_slim: params.face_slim,
        face_small: params.face_small,
        v_face: params.v_face,
        chin_len: params.chin_len,
        chin_sharp: params.chin_sharp,
        eye_size: params.eye_size,
        eye_dist: params.eye_dist,
        nose_size: params.nose_size,
        mouth_size: params.mouth_size,
        mouth_width: params.mouth_width,
        body_slim: params.body_slim,
        quangu: params.quangu,
        hegu: params.hegu,
        face_width: params.face_width,
        temple: params.temple,
        dianxiaba: params.dianxiaba,
        shouxiaba: params.shouxiaba,
        sym_liquify: params.sym_liquify,
        eye_width: params.eye_width,
        eye_height: params.eye_height,
        eye_tilt: params.eye_tilt,
        eye_corner_in: params.eye_corner_in,
        eye_corner_out: params.eye_corner_out,
        eye_lid_down: params.eye_lid_down,
        nose_len: params.nose_len,
        nose_tip: params.nose_tip,
        nose_wing: params.nose_wing,
        nose_bridge: params.nose_bridge,
        nose_root: params.nose_root,
        mouth_pos: params.mouth_pos,
        upper_lip: params.upper_lip,
        lower_lip: params.lower_lip,
        smile: params.smile,
        brow_height: params.brow_height,
        brow_thick: params.brow_thick,
        brow_len: params.brow_len,
        brow_tilt: params.brow_tilt,
        brow_tail: params.brow_tail,
        hairline: params.hairline,
        hair_crown: params.hair_crown,
        body_slim_inc: params.body_slim_inc,
        body_height: params.body_height,
        little_head: params.little_head,
        neck_len: params.neck_len,
        slim_neck: params.slim_neck,
        swan_neck: params.swan_neck,
        right_shoulder: params.right_shoulder,
        slim_arm: params.slim_arm,
        slim_waist: params.slim_waist,
        hips: params.hips,
        thigh: params.thigh,
        calf: params.calf,
        pregnant_protect: params.pregnant_protect,
        double_chin: {
            let a = params.retouch_sxb.clamp(0.0, 100.0);
            let b = (params.retouch_sxb_cd * 0.85).clamp(0.0, 100.0);
            (100.0 - (100.0 - a) * (100.0 - b) / 100.0).clamp(0.0, 100.0)
        },
    }
}

pub fn build_geometry_tables_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Vec<[[f32; 4]; 64]> {
    let liquify = liquify_params_from_adjust(params);
    if !liquify.any_active() {
        return Vec::new();
    }
    let active_face = if params.active_face >= 0.0 {
        Some(params.active_face as usize)
    } else {
        None
    };
    let face_count = active_face
        .map_or(analysis.context.faces.len(), |idx| {
            (idx + 1).min(analysis.context.faces.len())
        })
        .min(8);
    let mut faces: Vec<[[f32; 4]; 64]> = Vec::with_capacity(face_count.min(8));
    for (idx, face) in analysis.context.faces.iter().take(face_count).enumerate() {
        if active_face.is_some_and(|sel| sel != idx) {
            continue;
        }
        for table in pm_ai::warp::build_geometry_tables(
            face,
            &liquify,
            analysis.source_width,
            analysis.source_height,
        ) {
            if faces.len() >= 8 {
                break;
            }
            faces.push(table);
        }
    }
    if liquify.body_active() {
        for pose in &analysis.context.poses {
            if faces.len() >= 8 {
                break;
            }
            if active_face.is_some_and(|sel| pose.face_index != Some(sel)) {
                continue;
            }
            for table in build_body_geometry_tables(
                pose,
                &liquify,
                analysis.source_width,
                analysis.source_height,
            ) {
                if faces.len() >= 8 {
                    break;
                }
                if table.iter().any(|row| row != &[0.0; 4]) {
                    faces.push(table);
                }
            }
        }
    }
    if faces
        .iter()
        .all(|face| face.iter().all(|anchor| anchor == &[0.0; 4]))
    {
        return Vec::new();
    }
    faces
}

pub fn upload_geometry_anchors(
    engine: &ProductHalideEngine,
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<()> {
    let faces = build_geometry_tables_for_params(analysis, params);
    engine.set_geometry_anchors(&faces)
}

/// Exact CPU mirror of Halide `warp_cache.cpp` Mode B (PixCake `OP_SCALE` + `OP_PUSH` with
/// two-sided organ protection) for generating real-time WebGL2 preview displacement grids.
fn eval_mode_b_inverse_warp(
    tables: &[[[f32; 4]; 64]],
    gx: f32,
    gy: f32,
    sw: f32,
    sh: f32,
) -> (f32, f32) {
    if tables.is_empty() {
        return (0.0, 0.0);
    }
    let min_ext = sw.min(sh).max(1.0);
    let mut px = gx;
    let mut py = gy;
    for table in tables {
        let hdr = table[0];
        if hdr[0] >= -5.0 {
            continue;
        }
        let n_ops = (hdr[1].round() as i32).clamp(0, 30) as usize;
        if n_ops == 0 {
            continue;
        }
        let rlen = hdr[2].hypot(hdr[3]);
        let (cos_t, sin_t) = if rlen > 1e-4 {
            (hdr[2] / rlen, hdr[3] / rlen)
        } else {
            (1.0, 0.0)
        };
        for op_idx in 0..n_ops {
            let row_a = table[4 + 2 * op_idx];
            let row_b = table[5 + 2 * op_idx];
            let op_type = row_a[0];
            let op_is_scale = (op_type - 1.0).abs() < 0.25;
            let op_is_push = (op_type - 2.0).abs() < 0.25;
            if !op_is_scale && !op_is_push {
                continue;
            }
            let cx = row_a[1] * sw;
            let cy = row_a[2] * sh;
            let pmask = (row_a[3].round() as i32).clamp(0, 15);
            let rx = (row_b[0].abs() * min_ext).max(1e-3);
            let ry = (row_b[1].abs() * min_ext).max(1e-3);
            let dxp = px - cx;
            let dyp = py - cy;
            let lx = dxp * cos_t + dyp * sin_t;
            let ly = -dxp * sin_t + dyp * cos_t;
            let inv_rx = 1.0 / rx;
            let inv_ry = 1.0 / ry;
            let u = lx * inv_rx;
            let v = ly * inv_ry;
            let r2 = u * u + v * v;
            if r2 >= 1.0 {
                continue;
            }
            let (rdx, rdy) = if op_is_scale {
                let strength = row_b[2].clamp(-0.25, 0.25);
                let edge_s = (1.0 - r2).max(0.0);
                let scale_delta = -strength * edge_s * edge_s;
                (dxp * scale_delta, dyp * scale_delta)
            } else {
                let push_dx = row_b[2] * min_ext;
                let push_dy = row_b[3] * min_ext;
                let plx = push_dx * cos_t + push_dy * sin_t;
                let ply = -push_dx * sin_t + push_dy * cos_t;
                let du = (plx * inv_rx).clamp(-0.40, 0.40);
                let dv = (ply * inv_ry).clamp(-0.40, 0.40);
                let edge_p = (1.0 - r2).max(0.0);
                let msq = (u - du) * (u - du) + (v - dv) * (v - dv);
                let factor = edge_p / (msq + edge_p + 1e-6);
                let w_push = factor * factor;
                (-w_push * push_dx, -w_push * push_dy)
            };
            let w_eff = if pmask % 8 != 0 {
                let eval_keep = |sx: f32, sy: f32| -> f32 {
                    let mut prod = 1.0f32;
                    for z in 0..3 {
                        if ((pmask >> z) & 1) == 0 {
                            continue;
                        }
                        let zrow = table[1 + z];
                        let zrx = zrow[2] * min_ext;
                        let zry = zrow[3] * min_ext;
                        if zrx <= 1e-4 || zry <= 1e-4 {
                            continue;
                        }
                        let zcx = zrow[0] * sw;
                        let zcy = zrow[1] * sh;
                        let zlx = (sx - zcx) * cos_t + (sy - zcy) * sin_t;
                        let zly = -(sx - zcx) * sin_t + (sy - zcy) * cos_t;
                        let zd2 = (zlx / zrx).powi(2) + (zly / zry).powi(2);
                        let zt = ((zd2 - 0.8464) / (2.0164 - 0.8464)).clamp(0.0, 1.0);
                        prod *= zt * zt * (3.0 - 2.0 * zt);
                    }
                    let prot_strength = if pmask >= 8 { 0.65 } else { 1.0 };
                    1.0 - prot_strength * (1.0 - prod)
                };
                let w_dst = eval_keep(px, py);
                let w_src = eval_keep(px + rdx * w_dst, py + rdy * w_dst);
                w_dst * w_src
            } else {
                1.0
            };
            let ddx = rdx * w_eff;
            let ddy = rdy * w_eff;
            if ddx.is_finite() && ddy.is_finite() {
                px += ddx;
                py += ddy;
            }
        }
    }
    let edge_pad = 16.0f32.min(min_ext * 0.015).max(1.0);
    let border_dist = gx.min(sw - 1.0 - gx).min(gy.min(sh - 1.0 - gy));
    let border_t = (border_dist / edge_pad).clamp(0.0, 1.0);
    let border_smooth = border_t * border_t * (3.0 - 2.0 * border_t);
    let raw_dx = (px - gx) * border_smooth;
    let raw_dy = (py - gy) * border_smooth;
    let mag = raw_dx.hypot(raw_dy);
    let max_move = (min_ext * 0.12).max(2.0);
    let scale = if mag > max_move { max_move / mag } else { 1.0 };
    (raw_dx * scale, raw_dy * scale)
}

/// Compute a compact `grid_w x grid_h` relative UV displacement field (`[du, dv]` pairs)
/// that warps an already-rendered `base_params` preview texture directly into `live_params`
/// in WebGL2 at 120 FPS without re-running ONNX or transferring full RGBA frames.
pub fn compute_relative_warp_grid(
    analysis: &PhotoAnalysis,
    base_params: &AdjustParams,
    live_params: &AdjustParams,
    grid_w: u32,
    grid_h: u32,
) -> Result<Vec<f32>> {
    use rayon::prelude::*;
    let gw = grid_w.clamp(16, 256) as usize;
    let gh = grid_h.clamp(16, 256) as usize;
    let base_tables = build_geometry_tables_for_params(analysis, base_params);
    let live_tables = build_geometry_tables_for_params(analysis, live_params);
    if base_tables.is_empty() && live_tables.is_empty() {
        return Ok(vec![0.0f32; gw * gh * 2]);
    }
    let sw = analysis.source_width.max(1) as f32;
    let sh = analysis.source_height.max(1) as f32;
    let crop = live_params
        .crop
        .frame(pm_engine::crop::SourceSize {
            width: analysis.source_width,
            height: analysis.source_height,
        })
        .map_err(|e| anyhow::anyhow!(e))?;
    let mut out = vec![0.0f32; gw * gh * 2];
    out.par_chunks_exact_mut(gw * 2)
        .enumerate()
        .for_each(|(gy_i, row)| {
            let v = (gy_i as f64 + 0.5) / gh as f64;
            for gx_i in 0..gw {
                let u = (gx_i as f64 + 0.5) / gw as f64;
                let src_xy = crop.output_to_source([u, v]);
                let sx = src_xy[0] as f32;
                let sy = src_xy[1] as f32;
                let (ldx, ldy) = eval_mode_b_inverse_warp(&live_tables, sx, sy, sw, sh);
                let tx = sx + ldx;
                let ty = sy + ldy;
                let (bx, by) = if base_tables.is_empty() {
                    (tx, ty)
                } else {
                    // 2-step fixed-point inversion: find `b` in base-warped image such that
                    // `b + base_warp(b) == sx + live_warp(sx)`.
                    let (bdx0, bdy0) = eval_mode_b_inverse_warp(&base_tables, sx, sy, sw, sh);
                    let b0x = (tx - bdx0).clamp(0.0, sw - 1.0);
                    let b0y = (ty - bdy0).clamp(0.0, sh - 1.0);
                    let (bdx1, bdy1) = eval_mode_b_inverse_warp(&base_tables, b0x, b0y, sw, sh);
                    ((tx - bdx1).clamp(0.0, sw - 1.0), (ty - bdy1).clamp(0.0, sh - 1.0))
                };
                let uv_from = crop.source_to_output([bx as f64, by as f64]);
                let du = (uv_from[0] - u) as f32;
                let dv = (uv_from[1] - v) as f32;
                row[gx_i * 2] = if du.is_finite() { du } else { 0.0 };
                row[gx_i * 2 + 1] = if dv.is_finite() { dv } else { 0.0 };
            }
        });
    Ok(out)
}

pub fn histogram_rgba_bins(
    rgba: &[u8],
    width: u32,
    height: u32,
) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut r = vec![0u32; 256];
    let mut g = vec![0u32; 256];
    let mut b = vec![0u32; 256];
    let mut luma = vec![0u32; 256];
    let step = if width.max(height) > 1024 { 4 } else { 2 };
    let w = width as usize;
    let h = height as usize;
    for y in (0..h).step_by(step) {
        for x in (0..w).step_by(step) {
            let offset = (y * w + x) * 4;
            if let Some(px) = rgba.get(offset..offset + 3) {
                r[px[0] as usize] += 1;
                g[px[1] as usize] += 1;
                b[px[2] as usize] += 1;
                let lum = ((px[0] as u32 * 54 + px[1] as u32 * 183 + px[2] as u32 * 19) >> 8)
                    .min(255) as usize;
                luma[lum] += 1;
            }
        }
    }
    (r, g, b, luma)
}
