use anyhow::Result;
use pm_ai::analyzer::PhotoAnalysis;
use pm_ai::warp::{build_body_geometry_tables, LiquifyParams};
use pm_engine::{AdjustParams, ProductHalideEngine};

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
    if bank.len() != width.checked_mul(height)?.checked_mul(68)? {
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
            let base = (y * width + x) * 68;
            let mut coverage = 0u8;
            let mut body = 0u8;
            let mut protection = 0u8;
            for slot in 0..4 {
                if active_face >= 0.0 && selected_slot != Some(slot) {
                    continue;
                }
                coverage = coverage
                    .max(bank[base + slot * 17 + 3])
                    .max(bank[base + slot * 17 + 13]);
                body = body.max(bank[base + slot * 17 + 4]);
                for semantic in [6, 7, 8, 9, 10, 14, 15, 16] {
                    protection = protection.max(bank[base + slot * 17 + semantic]);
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
    if mask >= 6 || semantic >= 17 || bank.len() % 68 != 0 {
        return None;
    }
    let mut rgba = Vec::with_capacity(bank.len() / 17);
    for pixel in bank.chunks_exact(68) {
        let coverage = match mask {
            0 => (0..4)
                .map(|slot| pixel[slot * 17 + semantic as usize])
                .max()
                .unwrap_or(0),
            1 => pixel[11],
            _ => pixel[(mask as usize - 2) * 17 + semantic as usize],
        };
        let alpha = ((coverage as u16 * 140) / 255) as u8;
        rgba.extend_from_slice(&[255, 64, 96, alpha]);
    }
    Some((analysis.proxy_width, analysis.proxy_height, rgba))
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
    }
}

pub fn upload_geometry_anchors(
    engine: &ProductHalideEngine,
    analysis: &PhotoAnalysis,
    params: &AdjustParams,
) -> Result<()> {
    let liquify = liquify_params_from_adjust(params);
    if !liquify.any_active() {
        return engine.set_geometry_anchors(&[]);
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
        return engine.set_geometry_anchors(&[]);
    }
    engine.set_geometry_anchors(&faces)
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
