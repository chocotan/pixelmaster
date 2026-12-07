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

/// Build single-channel `0..255` alpha mask covering facial organs (brows, eyes, lips, teeth)
/// so users can freely sculpt cheeks/jawline without accidentally warping eyes or mouth.
pub fn build_organs_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 || bank.len() != w * h * BANK_STRIDE {
        return None;
    }
    let mut mask = vec![0u8; w * h];
    for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
        let mut v = 0u8;
        for slot in 0..PERSON_SLOTS {
            let base = slot * SEMANTICS_PER_SLOT;
            for sem in semantic::FACE_PROTECTION {
                v = v.max(pixel[base + sem]);
            }
        }
        mask[i] = v;
    }
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

/// Build single-channel `0..255` alpha mask covering the whole person silhouette (`WholePerson`).
pub fn build_person_freeze_mask(analysis: &PhotoAnalysis) -> Option<(u32, u32, Vec<u8>)> {
    let bank = analysis.local_tone_bank.as_deref()?;
    let w = analysis.proxy_width as usize;
    let h = analysis.proxy_height as usize;
    if w == 0 || h == 0 || bank.len() != w * h * BANK_STRIDE {
        return None;
    }
    let mut mask = vec![0u8; w * h];
    for (i, pixel) in bank.chunks_exact(BANK_STRIDE).enumerate() {
        let mut v = 0u8;
        for slot in 0..PERSON_SLOTS {
            v = v.max(pixel[slot * SEMANTICS_PER_SLOT]);
        }
        mask[i] = v;
    }
    if mask.iter().any(|&v| v > 8) {
        Some((analysis.proxy_width, analysis.proxy_height, mask))
    } else {
        None
    }
}

pub fn liquify_params_from_adjust(params: &AdjustParams) -> LiquifyParams {
    LiquifyParams {
        face_slim: params.face_slim,
        face_slim_left: params.face_slim_left,
        face_slim_right: params.face_slim_right,
        face_fluency: params.face_fluency,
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
        hair_volume: params.hair_volume,
        hair_volume_left: params.hair_volume_left,
        hair_volume_right: params.hair_volume_right,
        body_slim_inc: params.body_slim_inc,
        body_height: params.body_height,
        long_legs: params.long_legs,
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
        // Keep submental double-chin removal (`retouch_sxb` / `retouch_sxb_cd`) strictly
        // in the AI retouch model (`sxb.onnx`) instead of pushing the chin geometry upward.
        double_chin: 0.0,
        v_face_left: params.v_face_left,
        v_face_right: params.v_face_right,
        temple_left: params.temple_left,
        temple_right: params.temple_right,
        face_width_left: params.face_width_left,
        face_width_right: params.face_width_right,
        quangu_left: params.quangu_left,
        quangu_right: params.quangu_right,
        hegu_left: params.hegu_left,
        hegu_right: params.hegu_right,
        chin_sharp_left: params.chin_sharp_left,
        chin_sharp_right: params.chin_sharp_right,
        short_face: params.short_face,
        chin_tuck: params.chin_tuck,
        philtrum: params.philtrum,
        mid_face: params.mid_face,
        lower_face: params.lower_face,
        forehead_width: params.forehead_width,
        forehead_height: params.forehead_height,
        pupil_size: params.pupil_size,
        eye_pos: params.eye_pos,
        nose_shift: params.nose_shift,
        mouth_shift: params.mouth_shift,
        mouth_m: params.mouth_m,
        mouth_tilt: params.mouth_tilt,
        brow_dist: params.brow_dist,
        brow_shape: params.brow_shape,
        body_fluency: params.body_fluency,
        chest_enlarge: params.chest_enlarge,
        chest_lift: params.chest_lift,
        shoulder_width: params.shoulder_width,
        waist_len: params.waist_len,
        upper_body_len: params.upper_body_len,
        long_legs_thigh: params.long_legs_thigh,
        long_legs_calf: params.long_legs_calf,
        eye_size_left: params.eye_size_left,
        eye_size_right: params.eye_size_right,
        pupil_size_left: params.pupil_size_left,
        pupil_size_right: params.pupil_size_right,
        eye_height_left: params.eye_height_left,
        eye_height_right: params.eye_height_right,
        eye_width_left: params.eye_width_left,
        eye_width_right: params.eye_width_right,
        eye_pos_left: params.eye_pos_left,
        eye_pos_right: params.eye_pos_right,
        eye_corner_in_left: params.eye_corner_in_left,
        eye_corner_in_right: params.eye_corner_in_right,
        eye_corner_out_left: params.eye_corner_out_left,
        eye_corner_out_right: params.eye_corner_out_right,
        eye_lid_down_left: params.eye_lid_down_left,
        eye_lid_down_right: params.eye_lid_down_right,
        eye_tilt_left: params.eye_tilt_left,
        eye_tilt_right: params.eye_tilt_right,
        brow_thick_left: params.brow_thick_left,
        brow_thick_right: params.brow_thick_right,
        brow_tilt_left: params.brow_tilt_left,
        brow_tilt_right: params.brow_tilt_right,
        brow_height_left: params.brow_height_left,
        brow_height_right: params.brow_height_right,
        brow_shape_left: params.brow_shape_left,
        brow_shape_right: params.brow_shape_right,
        brow_len_left: params.brow_len_left,
        brow_len_right: params.brow_len_right,
        brow_tail_left: params.brow_tail_left,
        brow_tail_right: params.brow_tail_right,
        gum_reduce: params.gum_reduce,
        gum_reduce_left: params.gum_reduce_left,
        gum_reduce_right: params.gum_reduce_right,
        eye_sym: params.eye_sym,
        eye_sym_hori: params.eye_sym_hori,
        eye_sym_size: params.eye_sym_size,
        eye_sym_ref: params.eye_sym_ref,
        face3d_pitch: params.face3d_pitch,
        face3d_yaw: params.face3d_yaw,
        face3d_roll: params.face3d_roll,
        smile_3d: params.smile_3d,
    }
}

#[allow(dead_code)]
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

#[derive(Clone, PartialEq, Eq)]
struct WarpFieldCacheKey {
    analysis_ptr: usize,
    source_w: u32,
    source_h: u32,
    max_edge: u32,
    active_face: Option<usize>,
    sig_bits: Vec<u32>,
}

fn build_dense_warp_cached(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
    max_edge: u32,
) -> std::sync::Arc<pm_ai::warp::DenseWarpField> {
    use std::sync::{Arc, Mutex, OnceLock};
    let liquify = liquify_params_from_adjust(params);
    if !liquify.any_active() {
        return Arc::new(pm_ai::warp::DenseWarpField::identity(
            analysis.source_width,
            analysis.source_height,
        ));
    }
    let active_face = if params.active_face >= 0.0 {
        Some(params.active_face as usize)
    } else {
        None
    };
    let sig_bits: Vec<u32> = liquify.as_sig_vec().into_iter().map(f32::to_bits).collect();
    let key = WarpFieldCacheKey {
        analysis_ptr: (analysis as *const PhotoAnalysis) as usize,
        source_w: analysis.source_width,
        source_h: analysis.source_height,
        max_edge,
        active_face,
        sig_bits,
    };
    static CACHE: OnceLock<Mutex<Vec<(WarpFieldCacheKey, Arc<pm_ai::warp::DenseWarpField>)>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(Vec::with_capacity(6)));
    if let Ok(mut guard) = cache.lock() {
        if let Some(pos) = guard.iter().position(|(k, _)| *k == key) {
            let item = guard.remove(pos);
            let out = item.1.clone();
            guard.push(item);
            return out;
        }
    }
    let built = Arc::new(pm_ai::warp::build_dense_warp_field_with_max_edge(
        analysis,
        &liquify,
        active_face,
        max_edge,
    ));
    if let Ok(mut guard) = cache.lock() {
        if guard.len() >= 6 {
            guard.remove(0);
        }
        guard.push((key, built.clone()));
    }
    built
}

pub fn build_dense_warp_for_params(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> pm_ai::warp::DenseWarpField {
    (*build_dense_warp_cached(analysis, params, 768)).clone()
}

pub fn upload_geometry_anchors(
    engine: &ProductHalideEngine,
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<()> {
    let field = build_dense_warp_cached(analysis, params, 768);
    if field.is_identity() {
        engine.set_warp_field(1, 1, &[0.0, 0.0])
    } else {
        engine.set_warp_field(field.width, field.height, &field.xy)
    }
}

/// Exact CPU mirror of Halide `warp_cache.cpp` Mode B (PixCake `OP_SCALE` + `OP_PUSH` with
/// two-sided organ protection) for generating real-time WebGL2 preview displacement grids.
#[allow(dead_code)]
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

/// Exact CPU mirror of Halide's `GlobalStretch.frag` cubic vertical stretch (`kLongLegs`).
/// Positive `leg_k` (+1.0 = +100) elongates the lower-body band `[0.48, 0.92]`.
pub(crate) fn eval_leg_stretch_y(sy: f32, sh: f32, leg_k: f32) -> f32 {
    if leg_k.abs() <= 1e-4 || sh <= 1.0 {
        return sy;
    }
    let v_norm = ((sy + 0.5) / sh).clamp(0.0, 1.0);
    const ORG_MIN: f32 = 0.48;
    const ORG_MAX: f32 = 0.92;
    const STRETCH_FACTOR: f32 = 0.65;
    let res_min = ORG_MIN + 0.045 * leg_k;
    let res_max = ORG_MAX - 0.030 * leg_k;
    let len_inv = (res_max - res_min) / (ORG_MAX - ORG_MIN);
    let start_inv = res_min / ORG_MIN;
    let end_inv = (1.0 - res_max) / (1.0 - ORG_MAX);
    let more_val = (end_inv - len_inv) - 0.25 * (len_inv - start_inv);
    let less_val = (len_inv - start_inv) - 0.25 * more_val;
    let ref_more = more_val;
    let ref_less = (STRETCH_FACTOR * 0.5 * less_val) / ORG_MAX;
    let get_cubic = |x_t: f32| (x_t * x_t - 1.0) * x_t;
    let mapped = if v_norm < ORG_MIN {
        let ratio_less = v_norm / ORG_MIN;
        ratio_less * res_min
            + (ORG_MIN * ORG_MIN / STRETCH_FACTOR) * get_cubic(ratio_less) * ref_less
    } else if v_norm > ORG_MAX {
        let pad_val = 1.0 - ORG_MAX;
        let ratio_more = (v_norm - ORG_MAX) / pad_val;
        let inv_more = 1.0 - ratio_more;
        inv_more * res_max
            + ratio_more
            + (pad_val * pad_val / STRETCH_FACTOR) * get_cubic(inv_more) * ref_more
    } else {
        let seg_len = ORG_MAX - ORG_MIN;
        let ratio_mid = (v_norm - ORG_MIN) / seg_len;
        let inv_mid = 1.0 - ratio_mid;
        inv_mid * res_min
            + ratio_mid * res_max
            + (seg_len * seg_len / STRETCH_FACTOR)
                * (get_cubic(inv_mid) * ref_less + get_cubic(ratio_mid) * ref_more)
    }
    .clamp(0.0, 1.0);
    sy + (mapped - v_norm) * sh
}

#[inline]
pub(crate) fn effective_leg_k(params: &AdjustParams) -> f32 {
    ((params.long_legs + params.body_height * 0.65).clamp(-100.0, 100.0)) / 100.0
}

/// True when `analysis` has valid COCO-17 lower-body pose keypoints so `DenseWarpField`
/// handles `long_legs` / `body_height` with pose-anchored C1 bands (`mid_hip->ankle` /
/// `mid_torso->ankle`) instead of Halide's hardcoded `[0.48, 0.92]` strip.
#[inline]
pub(crate) fn pose_handles_vertical_stretch(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> bool {
    let liquify = liquify_params_from_adjust(params);
    let active_face = (params.active_face >= 0.0).then_some(params.active_face as usize);
    pm_ai::warp::compute_pose_vertical_stretch(
        &analysis.context.poses,
        &liquify,
        active_face,
        analysis.source_height,
    )
    .is_some()
}

/// Zero out Halide's legacy `[0.48, 0.92]` vertical stretch uniform whenever `DenseWarpField`
/// already applies the pose-anchored C1 vertical stretch (zero double-stacking!).
#[inline]
pub(crate) fn strip_halide_vertical_stretch_if_pose(
    analysis: Option<&PhotoAnalysis>,
    params: &AdjustParams,
) -> AdjustParams {
    let mut out = *params;
    if let Some(a) = analysis {
        if pose_handles_vertical_stretch(a, params) {
            out.long_legs = 0.0;
            out.body_height = 0.0;
        }
    }
    out
}

/// Legacy `[0.48, 0.92]` vertical stretch strength (`0.0` when pose-driven `DenseWarpField`
/// already handles `long_legs` / `body_height`).
#[inline]
pub(crate) fn effective_leg_k_for_analysis(
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> f32 {
    if pose_handles_vertical_stretch(analysis, params) {
        0.0
    } else {
        effective_leg_k(params)
    }
}

#[inline]
fn eval_dense_inverse_warp(
    field: &pm_ai::warp::DenseWarpField,
    leg_k: f32,
    sx: f32,
    sy: f32,
    sh: f32,
) -> (f32, f32) {
    let sy_s = eval_leg_stretch_y(sy, sh, leg_k);
    if field.width <= 1 && field.height <= 1 {
        return (sx, sy_s);
    }
    let (dx, dy) = field.sample_at_source(sx, sy_s);
    (sx + dx, sy_s + dy)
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
    // Interactive WebGL2 drag grid only needs 256px resolution (~9x faster than 768px) and
    // caches `base_field` so repeated slider drag ticks skip rebuilding base completely!
    let drag_edge = (gw.max(gh) as u32).clamp(192, 256);
    let base_field = build_dense_warp_cached(analysis, base_params, drag_edge);
    let live_field = build_dense_warp_cached(analysis, live_params, drag_edge);
    let base_leg_k = effective_leg_k_for_analysis(analysis, base_params);
    let live_leg_k = effective_leg_k_for_analysis(analysis, live_params);
    let base_active = !base_field.is_identity() || base_leg_k.abs() > 1e-4;
    let live_active = !live_field.is_identity() || live_leg_k.abs() > 1e-4;
    if !base_active && !live_active {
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
                let (tx, ty) = eval_dense_inverse_warp(&live_field, live_leg_k, sx, sy, sh);
                let (bx, by) = if !base_active {
                    (tx, ty)
                } else {
                    // 5-step fixed-point Picard inversion: find `b` in base-warped image such
                    // that `base_warp(b) == live_warp(sx, sy)`. Converges to < 0.01 px even on
                    // full +100 -> -100 reversals.
                    let mut bx = sx;
                    let mut by = sy;
                    for _ in 0..5 {
                        let (fx, fy) =
                            eval_dense_inverse_warp(&base_field, base_leg_k, bx, by, sh);
                        bx = (bx + (tx - fx)).clamp(0.0, sw - 1.0);
                        by = (by + (ty - fy)).clamp(0.0, sh - 1.0);
                    }
                    (bx, by)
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

#[cfg(test)]
mod tests {
    use super::*;
    use pm_ai::{analyzer::PhotoAnalysis, AIContext};

    fn dummy_analysis_with_face() -> PhotoAnalysis {
        let mut landmarks = vec![[500.0f32, 560.0]; 106];
        for pt in &mut landmarks[33..=42] { *pt = [435.0, 470.0]; }
        for pt in &mut landmarks[43..=51] { *pt = [435.0, 428.0]; }
        for pt in &mut landmarks[52..=71] { *pt = [500.0, 645.0]; }
        for pt in &mut landmarks[72..=86] { *pt = [500.0, 565.0]; }
        for pt in &mut landmarks[87..=96] { *pt = [565.0, 470.0]; }
        for pt in &mut landmarks[97..=105] { *pt = [565.0, 428.0]; }
        landmarks[1] = [360.0, 460.0];
        landmarks[15] = [382.0, 610.0];
        landmarks[16] = [392.0, 635.0];
        landmarks[0] = [500.0, 752.0];
        landmarks[31] = [618.0, 610.0];
        landmarks[32] = [608.0, 635.0];
        landmarks[17] = [640.0, 460.0];
        landmarks[35] = [405.0, 470.0];
        landmarks[39] = [465.0, 470.0];
        landmarks[38] = [435.0, 470.0];
        landmarks[89] = [535.0, 470.0];
        landmarks[93] = [595.0, 470.0];
        landmarks[88] = [565.0, 470.0];
        landmarks[72] = [500.0, 465.0];
        landmarks[77] = [465.0, 580.0];
        landmarks[83] = [535.0, 580.0];
        landmarks[52] = [455.0, 645.0];
        landmarks[61] = [545.0, 645.0];
        let face = pm_ai::Face {
            bbox: [360.0, 380.0, 640.0, 760.0],
            score: 0.99,
            kps: [[435.0, 470.0], [565.0, 470.0], [500.0, 565.0], [455.0, 645.0], [545.0, 645.0]],
            landmarks,
            skin_tone: [0.55, 0.50, 0.45],
            regions: None,
            person_id: None,
            instance_id: None,
        };
        PhotoAnalysis {
            source_width: 1000,
            source_height: 1500,
            proxy_width: 0,
            proxy_height: 0,
            context: AIContext {
                faces: vec![face],
                poses: Vec::new(),
                ..AIContext::default()
            },
            local_tone_bank: None,
            face_mask_rgba: None,
            slot_faces: [-1; 4],
            person_count: 1,
            person_previews: [None, None, None, None],
            retouch_patches: Vec::new(),
            face_flows: Vec::new(),
            face_smooth_flows: Vec::new(),
            body_slim_flows: Vec::new(),
        }
    }

    #[test]
    fn long_legs_and_body_height_elongate_lower_body_with_positive_sign() {
        let sh = 1500.0f32;
        // Positive leg_k (+1.0 = +100) must map output band [0.48, 0.92] onto a narrower
        // source band (`mapped(0.48) > 0.48` and `mapped(0.92) < 0.92`) so legs elongate!
        let y_top = eval_leg_stretch_y(0.48 * sh - 0.5, sh, 1.0) / sh;
        let y_bot = eval_leg_stretch_y(0.92 * sh - 0.5, sh, 1.0) / sh;
        assert!(y_top > 0.51, "positive long_legs must shift top of leg band down in source: {y_top}");
        assert!(y_bot < 0.90, "positive long_legs must shift bottom of leg band up in source: {y_bot}");
        assert!(
            (y_bot - y_top) < (0.92 - 0.48) * 0.86,
            "narrower source interval elongates legs in output: span={}",
            y_bot - y_top
        );

        let analysis = dummy_analysis_with_face();
        let base = AdjustParams::default();
        let mut live_legs = AdjustParams::default();
        live_legs.long_legs = 100.0;
        let grid = compute_relative_warp_grid(&analysis, &base, &live_legs, 64, 64).unwrap();
        let nonzero = grid.iter().filter(|v| v.abs() > 1e-4).count();
        assert!(nonzero > 1000, "long_legs must produce non-zero relative warp grid");

        let mut live_h = AdjustParams::default();
        live_h.body_height = 100.0;
        let grid_h = compute_relative_warp_grid(&analysis, &base, &live_h, 64, 64).unwrap();
        let nonzero_h = grid_h.iter().filter(|v| v.abs() > 1e-4).count();
        assert!(nonzero_h > 1000, "body_height must produce non-zero relative warp grid");

        // Identity check: base == live must return exact zero everywhere.
        let grid_id = compute_relative_warp_grid(&analysis, &live_legs, &live_legs, 64, 64).unwrap();
        let max_err = grid_id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "identical base & live leg stretch must invert to ~0, got {max_err}");

        // Pose-anchored vertical stretch: when a standing COCO-17 pose is detected (hips at 0.58H,
        // ankles at 0.90H), `DenseWarpField` takes over dynamically and Halide's hardcoded
        // `[0.48, 0.92]` uniform is stripped to 0.0 (zero double-stacking!).
        let mut analysis_pose = dummy_analysis_with_face();
        let mut kps = [[0.0f32; 3]; 17];
        kps[5] = [420.0, 520.0, 0.95]; // LShoulder (0.347H)
        kps[6] = [580.0, 520.0, 0.95]; // RShoulder
        kps[11] = [440.0, 870.0, 0.95]; // LHip (0.580H)
        kps[12] = [560.0, 870.0, 0.95]; // RHip
        kps[13] = [445.0, 1110.0, 0.95]; // LKnee (0.740H)
        kps[14] = [555.0, 1110.0, 0.95]; // RKnee
        kps[15] = [450.0, 1350.0, 0.95]; // LAnkle (0.900H)
        kps[16] = [550.0, 1350.0, 0.95]; // RAnkle
        analysis_pose.context.poses.push(pm_ai::pose::PoseInstance {
            bbox: [360.0, 380.0, 640.0, 1420.0],
            score: 0.98,
            keypoints: kps,
            person_id: 0,
            face_index: Some(0),
            instance_id: None,
            reliability: 0.95,
        });
        assert!(pose_handles_vertical_stretch(&analysis_pose, &live_legs));
        let stripped = strip_halide_vertical_stretch_if_pose(Some(&analysis_pose), &live_legs);
        assert_eq!(stripped.long_legs, 0.0, "Halide legacy band must be zeroed when pose handles stretch");
        assert_eq!(effective_leg_k_for_analysis(&analysis_pose, &live_legs), 0.0);

        let wf = build_dense_warp_for_params(&analysis_pose, &live_legs);
        assert!(!wf.is_identity(), "pose-anchored long_legs must populate DenseWarpField");
        // Verify source span mapped to [hip=0.58H, ankle=0.90H] narrows (elongating legs in output)
        let (_, dy_hip) = wf.sample_at_source(500.0, 870.0);
        let (_, dy_ank) = wf.sample_at_source(500.0, 1350.0);
        assert!(dy_hip > 20.0, "hip should shift down in source to elongate legs: dy_hip={dy_hip}");
        assert!(dy_ank < -12.0, "ankle should shift up in source to elongate legs: dy_ank={dy_ank}");

        let grid_pose_id = compute_relative_warp_grid(&analysis_pose, &live_legs, &live_legs, 64, 64).unwrap();
        let pose_err = grid_pose_id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(pose_err < 1e-4, "pose-anchored leg stretch must invert cleanly, got {pose_err}");
    }

    #[test]
    fn relative_warp_grid_inversion_handles_full_face_slim_reversal() {
        let analysis = dummy_analysis_with_face();
        let mut pos = AdjustParams::default();
        pos.face_slim = 100.0;
        let mut neg = AdjustParams::default();
        neg.face_slim = -100.0;

        let id = compute_relative_warp_grid(&analysis, &pos, &pos, 64, 64).unwrap();
        let max_id = id.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        assert!(max_id < 5e-4, "5-step Picard inversion must keep base==live near zero: {max_id}");

        let rev = compute_relative_warp_grid(&analysis, &pos, &neg, 64, 64).unwrap();
        assert!(rev.iter().all(|v| v.is_finite()));
        assert!(rev.iter().any(|v| v.abs() > 0.005));
    }

    #[test]
    fn retouch_sxb_never_triggers_geometric_chin_lifting() {
        let mut p = AdjustParams::default();
        p.retouch_sxb = 100.0;
        p.retouch_sxb_cd = 100.0;
        let lp = liquify_params_from_adjust(&p);
        assert_eq!(lp.double_chin, 0.0);
        assert!(!lp.contour_active());
    }
}
